"""Pipeline orchestrator wiring VAD -> ASR -> LLM -> TTS -> playback."""

from __future__ import annotations

import asyncio
import logging

import janus
import numpy as np

from src.asr.base import ASRProvider
from src.config import AppConfig
from src.diagnostics import TurnMetrics, analyze, get_metrics_sink
from src.llm.base import LLMProvider
from src.pipeline.hooks import PipelineHooks
from src.pipeline.interruption import InterruptionClassifier
from src.pipeline.latency_tracker import LatencyTracker
from src.pipeline.streaming import TextFlusher, is_predominantly_non_latin
from src.pipeline.vad_fsm import VADEvent, VADStateMachine
from src.state import AgentState, AgentStateManager, InterruptMode
from src.tts.base import TTSProvider
from src.vad.base import VADProvider

log = logging.getLogger(__name__)

# Bound on the rolling <no_interrupt> tag accumulator: once it grows past
# TAG_ACCUMULATOR_MAX chars we keep only the trailing TAG_ACCUMULATOR_TRIM so a
# tag split across token boundaries can still be matched without unbounded growth.
TAG_ACCUMULATOR_MAX = 30
TAG_ACCUMULATOR_TRIM = 15

# How long to block on the ASR queue while draining transcripts during operator
# control before re-checking whether the operator has handed the call back.
OPERATOR_DRAIN_TIMEOUT_S = 0.2

# After an interruption, how long to keep batching follow-on ASR segments into a
# single transcript so we respond once to the whole thought instead of stuttering.
INTERRUPTION_BATCH_TIMEOUT_S = 0.8


class Orchestrator:
    """Coordinates audio capture, VAD, ASR, LLM, and TTS into a single
    streaming voice-agent pipeline.

    Two concurrent loops run via :meth:`run`:

    * **_vad_asr_loop** -- reads audio chunks from the capture queue, runs
      voice-activity detection, streams speech segments to ASR, and emits
      final transcripts on an internal ``asyncio.Queue``.

    * **_pipeline_loop** -- consumes transcripts, drives the LLM to generate
      a streamed response, flushes text segments through TTS, and pushes
      PCM audio onto the playback queue.
    """

    def __init__(
        self,
        config: AppConfig,
        state: AgentStateManager,
        vad: VADProvider,
        asr: ASRProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        capture_queue: janus.Queue,
        playback_queue: janus.Queue,
        hooks: PipelineHooks | None = None,
        conversation=None,
        surface: str = "web",
    ) -> None:
        self._config = config
        self._surface = surface
        self._state = state
        self._vad = vad
        self._asr = asr
        self._llm = llm
        self._tts = tts
        self._capture_q = capture_queue
        self._playback_q = playback_queue
        self._hooks = hooks or PipelineHooks()
        self._conversation = conversation
        self._llm_temperature = config.llm.temperature
        self._llm_max_tokens = config.llm.max_tokens

        self._asr_output_q: asyncio.Queue[str] = asyncio.Queue(
            maxsize=config.queues.asr_output_maxsize,
        )
        self._tracker = LatencyTracker()
        self._classifier = InterruptionClassifier(config.interruption)
        # Tracks accumulated response for no_interrupt tag detection across tokens
        self._tag_accumulator = ""
        # Per-turn TTS chunks (shallow refs to the numpy arrays already flowing
        # to playback) for OFF-hot-path audio-quality analysis. Reset each turn.
        self._turn_tts_chunks: list[np.ndarray] = []
        self._turn_synth_calls = 0
        # Observability: monotonic per-turn id counter (deterministic, no clock).
        # Bumped once per recorded turn — including empty/drop turns — so every
        # TurnMetrics row carries a unique, ordered turn_id.
        self._turn_seq = 0
        # Per-turn interruption tallies, populated by the VAD/ASR loop's
        # classify_text() calls during SPEAKING/INTERRUPTED and read at turn end.
        # Interrupts flow into the resulting turn (no standalone drop row), so we
        # tally them onto that turn's record. Backchannels are dropped and get
        # their own drop row instead — no per-turn tally, to avoid double-counting.
        self._turn_interrupt_count = 0
        # Per-turn flush stats, read off the TextFlusher at turn end.
        self._turn_flush_count: int | None = None
        self._turn_first_flush_trigger: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_tts(self, tts: TTSProvider) -> None:
        """Swap the TTS provider at runtime (takes effect on next turn)."""
        self._tts = tts
        log.info("Orchestrator TTS switched to %s", type(tts).__name__)

    async def run(self) -> None:
        """Start the VAD/ASR and pipeline loops concurrently."""
        await asyncio.gather(
            self._vad_asr_loop(),
            self._pipeline_loop(),
        )

    # ------------------------------------------------------------------
    # VAD + ASR loop
    # ------------------------------------------------------------------

    async def _vad_asr_loop(self) -> None:
        """Read audio from the capture queue, run VAD, stream speech to ASR.

        Speech onset requires ``min_speech_chunks`` (at least 3) consecutive
        above-threshold frames to avoid triggering on transient noise.  Once
        speech is active, a silence window of ``min_silence_duration_ms``
        (default 640 ms) finalises the ASR and emits the transcript.

        If speech is detected while the agent is SPEAKING, triggers the
        interruption classification pipeline.
        """
        speech_threshold = self._config.vad.threshold
        chunk_duration_ms = 32
        silence_ms = self._config.vad.min_silence_duration_ms
        silence_chunks_needed = silence_ms // chunk_duration_ms
        min_speech_chunks = max(3, self._config.vad.min_speech_duration_ms // chunk_duration_ms)

        fsm = VADStateMachine(
            threshold=speech_threshold,
            min_onset_chunks=min_speech_chunks,
            silence_chunks_needed=silence_chunks_needed,
        )

        pending_chunks: list[np.ndarray] = []
        loop = asyncio.get_running_loop()

        log.debug(
            "VAD/ASR loop started (threshold=%.2f, min_onset=%d, silence_chunks=%d)",
            speech_threshold,
            min_speech_chunks,
            silence_chunks_needed,
        )

        while True:
            chunk: np.ndarray = await self._capture_q.async_q.get()

            # Run VAD in executor to avoid blocking asyncio loop (FIX #6)
            prob = await loop.run_in_executor(None, self._vad.process_chunk, chunk)
            await self._hooks.on_vad_level(prob)

            # Audio gating (e.g. hold detection in phone mode) — delegated
            # to hooks.  Default PipelineHooks.gate_audio always returns True.
            if not await self._hooks.gate_audio(prob):
                continue

            event = fsm.feed(prob)

            if event == VADEvent.SPEECH_START:
                # FIX #1: Check if agent is speaking — trigger interruption
                if self._state.state == AgentState.SPEAKING:
                    await self._handle_interruption_onset()

                log.info("SPEECH_START after %d onset chunks", len(pending_chunks))
                await self._asr.start_stream()
                for buffered in pending_chunks:
                    await self._asr.feed_audio(buffered)
                # Feed the current chunk that triggered onset
                await self._asr.feed_audio(chunk)
                pending_chunks.clear()
            elif event == VADEvent.SPEECH_END:
                self._tracker.mark("vad_end")
                log.info("SPEECH_END — finalizing ASR")
                transcript = await self._asr.finalize()
                self._tracker.mark("asr_done")
                log.info("ASR result: '%s'", transcript)
                self._vad.reset()
                fsm.reset()

                if transcript.strip():
                    # ENGLISH-ONLY GUARD: silently drop non-Latin-script utterances.
                    # Decision is script-based (not the ASR lang tag) so mis-tagged
                    # English audio (which stays in Latin range) is never dropped.
                    # Applies in all agent states — non-English must not interrupt.
                    if self._config.asr.english_only and is_predominantly_non_latin(transcript):
                        log.info(
                            "Non-English speech ignored (English-only mode): %r",
                            transcript[:40],
                        )
                        self._record_dropped_non_english_metric()
                        continue  # Don't enqueue — keep listening

                    # If we're in SPEAKING state, classify the interruption
                    if self._state.state in (AgentState.SPEAKING, AgentState.INTERRUPTED):
                        classification = self._classifier.classify_text(transcript)
                        if classification == "interrupt":
                            self._turn_interrupt_count += 1
                        elif classification == "backchannel":
                            log.info("Backchannel ignored: %s", transcript)
                            self._record_dropped_backchannel_metric()
                            continue  # Don't enqueue — ignore backchannel

                    await self._asr_output_q.put(transcript)
                else:
                    # EMPTY-ASR GUARD: Qwen3-ASR can return an empty string when
                    # it mis-detects the language (e.g. on short/ambiguous audio).
                    # Without this guard the agent used to start a turn on nothing
                    # and go dead. Don't enqueue — just log it, record a metric,
                    # and keep listening. (See docs/audio-debugging.md §3.)
                    log.info("ASR returned empty transcript — skipping LLM turn, still listening")
                    self._record_empty_asr_metric()
            elif not fsm.speech_active:
                # Pre-onset: buffer chunks for feeding to ASR on speech start
                pending_chunks.append(chunk)
                if len(pending_chunks) > min_speech_chunks:
                    pending_chunks.pop(0)
            else:
                # Speech active, feed to ASR
                await self._asr.feed_audio(chunk)

    async def _handle_interruption_onset(self) -> None:
        """Handle the onset of user speech during agent playback.

        Checks the current interrupt mode and either triggers a full
        interruption or ignores the speech.
        """
        mode = self._state.interrupt_mode
        if mode == InterruptMode.NEVER:
            log.debug("Interrupt suppressed (NEVER mode)")
            return
        if mode == InterruptMode.ALWAYS or mode == InterruptMode.SMART:
            log.info("Interruption detected — stopping playback")
            self._state.transition(AgentState.INTERRUPTED)
            self._state.request_stop_playback()
            # Cancel in-flight LLM and TTS
            try:
                await self._llm.cancel()
            except Exception:
                pass
            try:
                await self._tts.cancel()
            except Exception:
                pass
            # Drain playback queue (FIX #7)
            self._drain_playback_queue()

    def _drain_playback_queue(self) -> None:
        """Discard all buffered audio in the playback queue."""
        try:
            while True:
                self._playback_q.async_q.get_nowait()
        except asyncio.QueueEmpty:
            pass

    def _next_turn_id(self) -> str:
        """Allocate the next deterministic, monotonic per-turn id.

        Uses a plain integer counter (NOT a clock/random) so metrics stay
        reproducible in tests.  Bumped once per recorded turn — including
        empty/drop turns.
        """
        self._turn_seq += 1
        return f"{self._turn_seq}"

    @staticmethod
    def _qsize(queue) -> int | None:
        """Best-effort queue depth for janus/asyncio queues.

        janus queues expose ``.sync_q.qsize()`` / ``.async_q.qsize()``;
        asyncio.Queue exposes ``.qsize()`` directly.  Returns None on any
        queue type that doesn't support it — never raises.
        """
        try:
            if hasattr(queue, "async_q"):  # janus.Queue
                return int(queue.async_q.qsize())
            if hasattr(queue, "qsize"):  # asyncio.Queue
                return int(queue.qsize())
        except Exception:
            return None
        return None

    def _record_metrics_safe(self, metrics: TurnMetrics, context: str) -> None:
        """Record one TurnMetrics row, swallowing any failure.

        Shared by the per-drop factories below. ``context`` is used only in the
        debug log so a failed record can never break the VAD/ASR loop.
        """
        try:
            get_metrics_sink().record(metrics)
        except Exception:
            log.debug("%s metric record failed", context, exc_info=True)

    def _record_empty_asr_metric(self) -> None:
        """Record a best-effort TurnMetrics row for an empty-ASR (dead) turn.

        Wrapped so metrics can never break the VAD/ASR loop.
        """
        self._record_metrics_safe(
            TurnMetrics(
                turn_id=self._next_turn_id(),
                surface=self._surface,
                asr_empty=True,
                asr_dropped_reason="empty",
            ),
            "empty-ASR",
        )

    def _record_dropped_non_english_metric(self, lang_hint: str = "non-english") -> None:
        """Record a best-effort TurnMetrics row for a silently dropped non-English turn.

        Mirrors :meth:`_record_empty_asr_metric`.  Wrapped so metrics can never
        break the VAD/ASR loop.
        """
        self._record_metrics_safe(
            TurnMetrics(
                turn_id=self._next_turn_id(),
                surface=self._surface,
                asr_detected_lang=lang_hint,
                asr_dropped_reason="non_english",
            ),
            "non-english drop",
        )

    def _record_dropped_backchannel_metric(self) -> None:
        """Record a best-effort TurnMetrics row for a backchannel dropped during playback.

        Mirrors :meth:`_record_empty_asr_metric`.  Wrapped so metrics can never
        break the VAD/ASR loop.
        """
        self._record_metrics_safe(
            TurnMetrics(
                turn_id=self._next_turn_id(),
                surface=self._surface,
                asr_dropped_reason="backchannel",
                backchannel_count=1,
            ),
            "backchannel drop",
        )

    def _record_turn_metrics(
        self,
        *,
        transcript: str,
        full_response: str,
        report: dict,
        ttfa_s: float | None,
        llm_ft_s: float | None,
    ) -> None:
        """Build one TurnMetrics from the just-finished turn and record it.

        Runs AFTER playback for the turn has been produced (the TTS chunks were
        captured by reference during ``_speak``); the audio-quality analysis
        here is pure-numpy and adds no latency to the hot path. The ENTIRE body
        is wrapped in try/except so metrics can never break a turn.
        """
        try:
            metrics = TurnMetrics(turn_id=self._next_turn_id(), surface=self._surface)

            # --- ASR (what we heard) ---
            metrics.asr_empty = not bool(transcript.strip())
            self._enrich_asr_metrics(metrics)

            # --- LLM (how it streamed) ---
            if llm_ft_s is not None:
                metrics.llm_first_token_ms = llm_ft_s * 1000.0
            if report:
                # No explicit llm-end mark exists; approximate llm_total as the
                # span from llm_start through the turn's last mark.
                llm_total_s = self._tracker_history_llm_total(report)
                if llm_total_s is not None:
                    metrics.llm_total_ms = llm_total_s * 1000.0
            metrics.llm_chars = len(full_response)
            self._enrich_llm_metrics(metrics)

            # --- TTS (what we produced) ---
            # Chunk/sample counts are accumulated ACROSS the turn's flush
            # segments from self._turn_tts_chunks (the same per-turn buffer the
            # audio-quality analysis below uses), NOT from get_timings(): the
            # provider reassigns its timings wholesale per synthesize_stream
            # call, so get_timings() reflects only the LAST segment. Deriving
            # from the buffer keeps tts_chunks/tts_total_samples consistent with
            # tts_audio_s and yields the invariant tts_chunks >= tts_synth_calls
            # (each _speak() appends >=1 chunk).
            metrics.tts_synth_calls = self._turn_synth_calls or None
            chunks = self._turn_tts_chunks
            if chunks:
                metrics.tts_chunks = len(chunks)
                metrics.tts_total_samples = sum(int(np.size(c)) for c in chunks)
                try:
                    audio = np.concatenate(
                        [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]
                    )
                    rate = int(self._tts.output_sample_rate())
                    q = analyze(audio, rate)
                    metrics.tts_audio_s = q.duration_s
                    metrics.tts_gap_count = q.gap_count
                    metrics.tts_gap_pct = q.gap_pct
                    metrics.tts_peak = q.peak
                    metrics.tts_clip_pct = q.clip_pct
                except Exception:
                    log.debug("TTS quality analysis failed", exc_info=True)
            self._enrich_tts_metrics(metrics)

            # --- Flushing (TTS chunking) ---
            metrics.flush_count = self._turn_flush_count
            metrics.first_flush_trigger = self._turn_first_flush_trigger

            # --- Interruption tally (from the VAD/ASR loop this turn) ---
            # Cross-loop: incremented in _vad_asr_loop, read here in _pipeline_loop,
            # so the count is approximate near turn boundaries (no lock — kept off
            # the hot path deliberately). Backchannels are not tallied here; each
            # is recorded as its own drop row (see _record_dropped_backchannel_metric).
            metrics.interrupt_count = self._turn_interrupt_count or None

            # --- Queue depth snapshot at turn end (best-effort) ---
            metrics.q_capture_depth = self._qsize(self._capture_q)
            metrics.q_asr_depth = self._qsize(self._asr_output_q)
            metrics.q_playback_depth = self._qsize(self._playback_q)

            # --- Playback / end-to-end ---
            # playback_underruns: no clean accessor on the playback sink today
            # (Task 5 adds the source). Left None until then.
            if ttfa_s is not None:
                metrics.ttfa_ms = ttfa_s * 1000.0
            if report and "total" in report:
                metrics.total_ms = report["total"] * 1000.0

            get_metrics_sink().record(metrics)
        except Exception:
            log.debug("turn metrics record failed", exc_info=True)
        finally:
            # Drop the chunk refs so we don't pin a turn's audio in memory.
            self._turn_tts_chunks = []

    def _enrich_asr_metrics(self, metrics: TurnMetrics) -> None:
        """Fold the ASR provider's get_timings() into ``metrics`` (Task 2).

        Pure telemetry enrichment: duration/level/clip/lang. Read with .get so a
        provider returning {} leaves every field None. A provider that raises is
        treated as no timings.
        """
        try:
            asr_t = self._asr.get_timings() or {}
        except Exception:
            asr_t = {}
        if asr_t:
            dur = asr_t.get("duration_s")
            if dur is not None:
                metrics.asr_duration_s = dur
            metrics.asr_rms = asr_t.get("rms")
            metrics.asr_peak = asr_t.get("peak")
            metrics.asr_clip_pct = asr_t.get("clip_pct")
            lang = asr_t.get("detected_lang")
            if lang:
                metrics.asr_detected_lang = lang

    def _enrich_llm_metrics(self, metrics: TurnMetrics) -> None:
        """Fold the LLM provider's get_timings() into ``metrics`` (Task 2).

        Pure telemetry enrichment: token counts, rate, finish reason, and the
        sampling params actually used for this turn. A provider that raises is
        treated as no timings.
        """
        try:
            llm_t = self._llm.get_timings() or {}
        except Exception:
            llm_t = {}
        if llm_t:
            metrics.llm_prompt_tokens = llm_t.get("prompt_tokens")
            metrics.llm_completion_tokens = llm_t.get("completion_tokens")
            metrics.llm_cached_tokens = llm_t.get("cached_tokens")
            metrics.llm_tokens_per_sec = llm_t.get("tokens_per_sec")
            metrics.llm_finish_reason = llm_t.get("finish_reason")
            metrics.llm_temperature = llm_t.get("temperature")
            metrics.llm_max_tokens = llm_t.get("max_tokens")
            metrics.llm_top_p = llm_t.get("top_p")
            metrics.llm_repetition_penalty = llm_t.get("repetition_penalty")

    def _enrich_tts_metrics(self, metrics: TurnMetrics) -> None:
        """Fold the TTS provider's get_timings() into ``metrics`` (Task 2).

        voice/sample_rate are turn-invariant (one provider/voice per turn), so
        reading them off the last get_timings() is correct. The turn's
        time-to-first-audio is captured by ttfa_ms (the FIRST tts_first_audio
        mark); the provider's per-call first_audio_s is only the last segment's,
        so it is intentionally not recorded here. A provider that raises is
        treated as no timings.
        """
        try:
            tts_t = self._tts.get_timings() or {}
        except Exception:
            tts_t = {}
        if tts_t:
            metrics.tts_voice = tts_t.get("voice")
            metrics.tts_sample_rate = tts_t.get("sample_rate")

    @staticmethod
    def _tracker_history_llm_total(report: dict) -> float | None:
        """Approximate LLM total from the latency report.

        There is no explicit llm-end mark, so we sum the contiguous post-LLM
        intervals present in the report (llm_start -> first TTS audio is the
        closest proxy for "LLM produced enough text to start speaking").
        """
        keys = (
            "llm_start_to_llm_first_token",
            "llm_first_token_to_tts_start",
            "tts_start_to_tts_first_audio",
        )
        present = [report[k] for k in keys if k in report]
        if not present:
            return None
        return float(sum(present))

    # ------------------------------------------------------------------
    # LLM + TTS pipeline loop
    # ------------------------------------------------------------------

    async def _drain_operator_transcripts(self) -> None:
        """Consume ASR transcripts while the call is under operator control.

        Blocks on the ASR queue (re-checking OPERATOR state every
        ``OPERATOR_DRAIN_TIMEOUT_S``) until control is handed back, then drains
        any remaining queued transcripts so the AI starts fresh after handback.
        Transcripts pulled here are discarded — never fed to the LLM.
        """
        while self._state.state == AgentState.OPERATOR:
            try:
                _ = await asyncio.wait_for(
                    self._asr_output_q.get(), timeout=OPERATOR_DRAIN_TIMEOUT_S
                )
            except TimeoutError:
                pass
        # Drain any remaining transcripts from operator period
        while not self._asr_output_q.empty():
            try:
                self._asr_output_q.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def _batch_interruption_segments(self, transcript: str) -> str:
        """Join follow-on ASR segments after an interruption into one transcript.

        After an interruption the caller may still be talking, producing
        multiple short ASR segments. Batch them (within
        ``INTERRUPTION_BATCH_TIMEOUT_S`` of each other) so we respond once to the
        complete thought instead of stuttering. Returns the space-joined
        transcript. (See issue #15 in docs/ISSUES-AND-LESSONS.md.)
        """
        parts = [transcript]
        while True:
            try:
                extra = await asyncio.wait_for(
                    self._asr_output_q.get(), timeout=INTERRUPTION_BATCH_TIMEOUT_S
                )
                parts.append(extra)
            except TimeoutError:
                break
        return " ".join(parts)

    async def _pipeline_loop(self) -> None:
        """Wait for transcripts, generate LLM responses, speak via TTS."""
        conversation = self._conversation
        if conversation is None:
            raise RuntimeError(
                "Orchestrator requires a `conversation` argument. Callers must "
                "construct their own ConversationManager (web, native) or use "
                "PhoneOrchestrator."
            )

        was_interrupted = False
        while True:
            # Discard any stale marks from a prior interrupted turn.
            # The VAD loop's fresh marks (vad_end, asr_done) will be placed
            # while we block on _asr_output_q.get() below, so they're safe.
            self._tracker.reset()

            # ---- Wait for next user utterance ----
            self._state.transition(AgentState.LISTENING)
            # Fires before the turn begins — PhonePipelineHooks.on_state_change
            # uses this to reset the CompletionSignalFilter for the new turn.
            await self._hooks.on_state_change(AgentState.LISTENING.value)
            self._state.clear_stop_playback()

            # Operator mode: wait until control is returned.
            # ASR still runs (transcripts logged via hooks), but we don't
            # feed them to the LLM.  Drain queued transcripts so the AI
            # starts fresh after handback.
            if self._state.state == AgentState.OPERATOR:
                await self._drain_operator_transcripts()

            transcript: str = await self._asr_output_q.get()

            # Operator takeover may have been requested while we were
            # blocking on the ASR queue.  If so, discard this transcript
            # and enter the operator drain loop.
            if self._state.state == AgentState.OPERATOR:
                log.info("Operator takeover — discarding transcript: %s", transcript)
                await self._drain_operator_transcripts()
                continue

            # Check timeout / loop detection via hooks (phone mode plugs in a
            # CallTimeoutManager via PhonePipelineHooks.on_tick).
            timeout_reason = await self._hooks.on_tick()
            if timeout_reason:
                log.warning("Call timeout: %s", timeout_reason)
                self._state.call_complete.set()
                await self._speak(
                    f"I need to end this call. {timeout_reason.split('(')[0].strip().replace('_', ' ')}."
                )
                break

            # If a DONE/FAILED signal has been emitted, stop processing
            # new transcripts so the call can wind down cleanly.
            if self._state.call_complete.is_set():
                log.info("Call complete — ignoring transcript: %s", transcript)
                continue

            # After an interruption the caller may still be talking,
            # producing multiple short ASR segments.  Batch them so we
            # respond once to the complete thought instead of stuttering.
            # Only apply this wait after an actual interruption to avoid
            # adding latency to clean turns.  (See issue #15 in
            # docs/ISSUES-AND-LESSONS.md)
            if was_interrupted:
                transcript = await self._batch_interruption_segments(transcript)

            # Operator whisper proactive trigger — don't log as user speech
            # or add to conversation. The whisper guidance is already in
            # pending_whisper and will be consumed by get_messages().
            _is_proactive = transcript == "[operator requested proactive response]"

            if _is_proactive:
                log.info("Operator whisper triggered proactive response")
            else:
                log.info("User: %s", transcript)
                await self._hooks.on_transcript("user", transcript)

            was_interrupted = await self._run_turn(transcript, _is_proactive, conversation)

    async def _run_turn(self, transcript: str, _is_proactive: bool, conversation) -> bool:
        """Run one full agent turn: LLM stream -> TextFlusher -> TTS -> playback.

        Verbatim extraction of the per-turn body of :meth:`_pipeline_loop`. The
        await ordering, interruption/cancellation flow, state transitions, and
        per-turn bookkeeping are unchanged. Returns ``was_interrupted`` so the
        caller can drive interruption batching on the next iteration.
        """
        self._state.transition(AgentState.PROCESSING)
        await self._hooks.on_state_change(AgentState.PROCESSING.value)
        if not _is_proactive:
            conversation.add_user(transcript)

        self._state.transition(AgentState.THINKING)
        await self._hooks.on_state_change(AgentState.THINKING.value)
        self._tracker.mark("llm_start")

        # Caller supplies first_flush_words in config (PhoneOrchestrator
        # bumps this to >=3 for its callers to reduce inter-segment TTS
        # gaps over the phone line).
        flush_words = self._config.streaming.first_flush_words
        flusher = TextFlusher(first_flush_words=flush_words)
        full_response = ""
        self._tag_accumulator = ""
        was_interrupted = False
        # Reset per-turn TTS capture (off-hot-path quality analysis below).
        self._turn_tts_chunks = []
        self._turn_synth_calls = 0
        # Reset the per-turn interrupt tally (the VAD/ASR loop increments it
        # via classify_text while we stream this turn's response).
        self._turn_interrupt_count = 0
        self._turn_flush_count = None
        self._turn_first_flush_trigger = None

        # ---- Stream LLM tokens (FIX #10: wrap in try/except) ----
        try:
            # Sampling overrides + any extra kwargs (stop seq, repetition
            # penalty, etc.) come entirely from hooks — PhonePipelineHooks
            # supplies phone-specific values; default hooks return {}.
            overrides = await self._hooks.sampling_overrides()
            sampling = {
                "temperature": overrides.get("temperature", self._llm_temperature),
                "max_tokens": overrides.get("max_tokens", self._llm_max_tokens),
            }
            extra_keys = {
                k: v for k, v in overrides.items() if k not in ("temperature", "max_tokens")
            }
            async for token in self._llm.chat_stream(
                messages=conversation.get_messages(),
                **sampling,
                **extra_keys,
            ):
                if self._state.is_interrupted():
                    was_interrupted = True
                    await self._llm.cancel()  # FIX #2: cancel LLM on interrupt
                    break

                # Per-token filter (phone mode plugs in CompletionSignalFilter
                # via PhonePipelineHooks.filter_token). Default hooks pass
                # tokens through unchanged.
                filtered = await self._hooks.filter_token(token)
                if filtered is None:
                    continue
                token = filtered

                full_response += token

                # FIX #9: Detect <no_interrupt> tags on accumulated response
                self._tag_accumulator += token
                if "<no_interrupt>" in self._tag_accumulator:
                    self._state.interrupt_mode = InterruptMode.NEVER
                    self._tag_accumulator = ""
                if "</no_interrupt>" in self._tag_accumulator:
                    self._state.interrupt_mode = InterruptMode.SMART
                    self._tag_accumulator = ""
                # Keep accumulator bounded
                if len(self._tag_accumulator) > TAG_ACCUMULATOR_MAX:
                    self._tag_accumulator = self._tag_accumulator[-TAG_ACCUMULATOR_TRIM:]

                flush_text = flusher.feed(token)
                if flush_text:
                    if self._state.state == AgentState.THINKING:
                        self._tracker.mark("llm_first_token")
                        self._state.transition(AgentState.SPEAKING)
                        await self._hooks.on_state_change(AgentState.SPEAKING.value)
                    await self._speak(flush_text)
        except Exception:
            log.exception("LLM streaming error")
            was_interrupted = True

        # ---- Flush any remaining buffered text ----
        if not was_interrupted:
            remaining = flusher.flush_remaining()
            if remaining:
                # Transform is applied to the final flush only — mid-stream
                # flush_text segments above bypass it. Today the only
                # transform_response consumer (phone DTMF) only fires on
                # short digit-only responses that never split across flushes,
                # so the asymmetry is safe. If a future transform needs to
                # apply to every segment, route flush_text above through
                # transform_response too.
                transformed = await self._hooks.transform_response(remaining)
                await self._speak(transformed)

        # ---- Book-keeping (FIX #5: handle interrupted responses) ----
        if was_interrupted:
            if full_response.strip():
                conversation.add_assistant(full_response + " [interrupted]")
                await self._hooks.on_transcript("agent", full_response)
        else:
            if full_response.strip():
                conversation.add_assistant(full_response)
                await self._hooks.on_transcript("agent", full_response)

        # Reset interrupt mode back to default for the next turn.
        self._state.interrupt_mode = InterruptMode.SMART

        # Capture ttfa / llm-first-token from the marks BEFORE finish()
        # consumes them (finish keeps only the last of any repeated label).
        ttfa_s = self._tracker.elapsed_between("asr_done", "tts_first_audio")
        llm_ft_s = self._tracker.elapsed_between("llm_start", "llm_first_token")

        report = self._tracker.finish()
        if report:
            log.info("Latency: %s", report)
            await self._hooks.on_latency(report)

        # Read flush stats off this turn's flusher (fresh per turn, so the
        # counters reflect only this turn). Best-effort — never break a turn.
        try:
            self._turn_flush_count = flusher.flush_count
            self._turn_first_flush_trigger = flusher.first_flush_trigger
        except Exception:
            self._turn_flush_count = None
            self._turn_first_flush_trigger = None

        # ---- Per-turn metrics (best-effort, OFF the hot path) ----
        # Everything here runs AFTER the turn's audio has been produced and
        # is wrapped so it can never break a turn.
        self._record_turn_metrics(
            transcript=transcript,
            full_response=full_response,
            report=report,
            ttfa_s=ttfa_s,
            llm_ft_s=llm_ft_s,
        )

        return was_interrupted

    # ------------------------------------------------------------------
    # TTS helper
    # ------------------------------------------------------------------

    async def _speak(self, text: str) -> None:
        """Stream *text* through TTS and push PCM chunks to the playback queue.

        Checks for interruption on every chunk and cancels the TTS
        generation early when interrupted.
        """
        self._tracker.mark("tts_start")
        first_chunk = True
        self._turn_synth_calls += 1

        # FIX #10: wrap TTS in try/except
        try:
            async for pcm_chunk in self._tts.synthesize_stream(text):
                if self._state.is_interrupted():
                    await self._tts.cancel()
                    return

                if first_chunk:
                    self._tracker.mark("tts_first_audio")
                    first_chunk = False

                # Capture a shallow ref for off-hot-path quality analysis.
                # Best-effort — never let metrics bookkeeping affect playback.
                try:
                    self._turn_tts_chunks.append(pcm_chunk)
                except Exception:
                    pass

                await self._playback_q.async_q.put(pcm_chunk)
        except Exception:
            log.exception("TTS streaming error for text: %s", text[:50])
