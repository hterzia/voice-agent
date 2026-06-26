"""PhoneOrchestrator — composes Orchestrator with phone-specific PipelineHooks.

Orchestrator stays generic (VAD/ASR/LLM/TTS only). Phone-specific collaborators
(HoldDetector, CompletionSignalFilter, CallTimeoutManager, ConversationManager,
per-call LLM sampling overrides) live here and reach the pipeline through the
extended PipelineHooks surface introduced in Task 6.2 and expanded in Task 6.6:

  * gate_audio(vad_prob) -> bool          (hold detection, call-ended, etc.)
  * sampling_overrides() -> dict          (phone stop seq/penalties + temp/max)
  * on_transcript(role, text) -> None     (timeout heartbeat)
  * filter_token(token) -> str|None       (DONE/FAILED signal suppression)
  * on_tick() -> str|None                 (max-duration / idle / loop detection)
  * transform_response(text) -> str       (DTMF tone-injection for bare digits)
  * on_state_change(state) -> None        (signal-filter reset on LISTENING)
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy

from src.pipeline.hooks import CompositeHooks, PipelineHooks
from src.pipeline.orchestrator import Orchestrator

log = logging.getLogger(__name__)


def _phone_config_overrides(config):
    """Return a deep-copy of *config* with phone-specific overrides on shared
    sub-models.

    Adjustments (when ``config.phone`` is set):
      * ``vad.min_silence_duration_ms`` <- ``phone.min_silence_duration_ms``
        (phone calls use longer silence to avoid splitting sentences)
      * ``streaming.first_flush_words`` is bumped to at least 8
        (keeps the latency cap at the same level as web; clause-boundary
        flushes fire earlier when natural punctuation arrives first)

    The original config is never mutated.
    """
    phone_cfg = getattr(config, "phone", None)
    if phone_cfg is None:
        return config  # web mode or test mode — no overrides
    modified = deepcopy(config)
    phone_silence = getattr(phone_cfg, "min_silence_duration_ms", None)
    if phone_silence:
        modified.vad.min_silence_duration_ms = phone_silence
    if getattr(modified, "streaming", None) and modified.streaming.first_flush_words < 8:
        modified.streaming.first_flush_words = 8
    return modified


class PhonePipelineHooks(PipelineHooks):
    """Phone-specific implementation of the pipeline hook interface."""

    def __init__(
        self,
        *,
        hold_detector=None,
        signal_filter=None,
        timeout_manager=None,
        conversation=None,
        llm_temperature: float | None = None,
        llm_max_tokens: int | None = None,
        playback_q=None,
    ):
        self._hold = hold_detector
        self._signal = signal_filter
        self._timeout = timeout_manager
        self._conv = conversation
        self._temp = llm_temperature
        self._max_toks = llm_max_tokens
        self._playback_q = playback_q

    async def gate_audio(self, vad_prob: float) -> bool:
        """Hold-detector-aware audio gating.

        HoldDetector.feed() returns one of: 'normal', 'hold_start', 'hold',
        'hold_end'. Drop audio on 'hold_start' + 'hold' (still-on-hold);
        allow on 'normal' + 'hold_end' (back from hold).
        """
        if self._hold is None:
            return True
        status = self._hold.feed(vad_prob)
        return status not in ("hold_start", "hold")

    async def sampling_overrides(self) -> dict:
        """Phone-specific LLM sampling kwargs.

        Always includes stop sequences + repetition/top_p/frequency penalties
        (previously hardcoded inside Orchestrator's phone_mode branch). Adds
        per-call temperature / max_tokens when set on the hook.
        """
        overrides: dict = {}
        if self._temp is not None:
            overrides["temperature"] = self._temp
        if self._max_toks is not None:
            overrides["max_tokens"] = self._max_toks
        # Phone-specific sampling defaults (hardcoded from legacy
        # orchestrator.py _extra block — see docs/llm-sampling-params.md).
        overrides["stop"] = ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
        overrides["repetition_penalty"] = 1.15
        overrides["top_p"] = 0.85
        overrides["frequency_penalty"] = 0.3
        return overrides

    # NOTE: `timeout_manager.on_transcript` is fed by CallManager's
    # `_TranscriptLogger` hook. Don't feed it here too — turns would count
    # double and loop-detection trips after half the real turns.
    # PhonePipelineHooks owns only the `on_tick -> timeout_manager.check()`
    # side of the timeout manager.

    async def filter_token(self, token: str) -> str | None:
        """Delegate per-token filtering to the CompletionSignalFilter.

        Returns the (possibly modified) token, or ``None`` when the filter
        wants the token dropped (e.g. during DONE/FAILED signal buffering).
        """
        if self._signal is None:
            return token
        return self._signal.feed(token)

    async def on_tick(self) -> str | None:
        """Report max-duration / idle / loop-detection timeouts for this call."""
        if self._timeout is None:
            return None
        return self._timeout.check()

    async def transform_response(self, text: str) -> str:
        """DTMF handling: pure digit responses get tone-injected.

        Returns the spoken-digit replacement (e.g. "one two three") so the
        operator monitoring the call hears what was dialed, and pushes a DTMF
        tone ndarray into the playback queue as a side-effect.
        """
        stripped = text.strip()
        if not re.match(r"^[0-9*#]+$", stripped):
            return text
        # Local import — dtmf depends on numpy which shouldn't load for web mode
        from src.telephony.dtmf import DIGIT_WORDS, generate_dtmf_sequence

        log.info("Sending DTMF: %s", stripped)
        tone = generate_dtmf_sequence(stripped)
        if len(tone) > 0 and self._playback_q is not None:
            await self._playback_q.async_q.put(tone)
        return " ".join(DIGIT_WORDS.get(d, d) for d in stripped)

    async def on_state_change(self, state: str) -> None:
        """Reset the completion-signal filter when the pipeline enters LISTENING."""
        if state == "listening" and self._signal is not None:
            self._signal.reset()


class PhoneOrchestrator:
    """Composes an Orchestrator with PhonePipelineHooks.

    Composition (not inheritance) so Orchestrator's public surface stays narrow.
    Adding a WhatsAppOrchestrator / SIPOrchestrator in future is a sibling
    wrapper, not a subclass explosion.
    """

    def __init__(
        self,
        config,
        state,
        providers,  # tuple: (vad, asr, llm, tts)
        capture_q,
        playback_q,
        *,
        hold_detector=None,
        signal_filter=None,
        timeout_manager=None,
        conversation=None,
        hooks: PipelineHooks | None = None,
    ):
        phone_cfg = getattr(config, "phone", None)
        phone_temperature = getattr(phone_cfg, "llm_temperature", None)
        phone_max_tokens = getattr(phone_cfg, "llm_max_tokens", None)

        # Deep-copy config with phone overrides applied to shared sub-models
        # (vad.min_silence_duration_ms, streaming.first_flush_words) — these
        # are what a product-agnostic Orchestrator reads unconditionally now
        # that its phone_mode branch has been stripped.
        modified_config = _phone_config_overrides(config)

        self._phone_hooks = PhonePipelineHooks(
            hold_detector=hold_detector,
            signal_filter=signal_filter,
            timeout_manager=timeout_manager,
            conversation=conversation,
            llm_temperature=phone_temperature,
            llm_max_tokens=phone_max_tokens,
            playback_q=playback_q,
        )
        combined = (
            CompositeHooks([self._phone_hooks, hooks]) if hooks is not None else self._phone_hooks
        )
        vad, asr, llm, tts = providers
        # Orchestrator is product-agnostic: phone-specific behavior is
        # delivered entirely through combined (PhonePipelineHooks). The only
        # generic collaborator still passed through is the ConversationManager.
        self._inner = Orchestrator(
            modified_config,
            state,
            vad,
            asr,
            llm,
            tts,
            capture_q,
            playback_q,
            hooks=combined,
            conversation=conversation,
            surface="phone",
        )

    # Pass-through helpers — add more as CallManager needs them (Task 6.5).

    def run(self):
        return self._inner.run()

    def set_tts(self, tts):
        return self._inner.set_tts(tts)
