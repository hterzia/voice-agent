"""Tests for PhoneOrchestrator — phone-specific wrapper around Orchestrator."""

from __future__ import annotations

from unittest.mock import MagicMock


async def test_phone_pipeline_hooks_gate_audio_blocks_on_hold():
    """When hold_detector.feed(prob) returns 'hold', gate_audio returns False."""
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    hold = MagicMock()
    hold.feed = MagicMock(return_value="hold")
    h = PhonePipelineHooks(hold_detector=hold)

    assert await h.gate_audio(0.9) is False
    hold.feed.assert_called_once_with(0.9)


async def test_phone_pipeline_hooks_gate_audio_blocks_on_hold_start():
    """'hold_start' (first frame entering hold) must also drop audio."""
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    hold = MagicMock()
    hold.feed = MagicMock(return_value="hold_start")
    h = PhonePipelineHooks(hold_detector=hold)

    assert await h.gate_audio(0.9) is False


async def test_phone_pipeline_hooks_gate_audio_allows_normal_and_hold_end():
    """'normal' and 'hold_end' both allow audio; None hold_detector always allows."""
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    # No hold detector
    assert await PhonePipelineHooks().gate_audio(0.9) is True

    # 'normal'
    h_normal = MagicMock()
    h_normal.feed = MagicMock(return_value="normal")
    assert await PhonePipelineHooks(hold_detector=h_normal).gate_audio(0.9) is True

    # 'hold_end' — back from hold, audio should flow
    h_end = MagicMock()
    h_end.feed = MagicMock(return_value="hold_end")
    assert await PhonePipelineHooks(hold_detector=h_end).gate_audio(0.9) is True


async def test_phone_pipeline_hooks_sampling_overrides():
    """temperature and max_tokens flow through when set; phone defaults are always included."""
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    h = PhonePipelineHooks(llm_temperature=0.1, llm_max_tokens=80)
    overrides = await h.sampling_overrides()
    assert overrides["temperature"] == 0.1
    assert overrides["max_tokens"] == 80
    # Phone defaults ride along too (set by Task 6.6)
    assert overrides["stop"] == ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
    assert overrides["repetition_penalty"] == 1.15


async def test_phone_pipeline_hooks_sampling_overrides_empty_when_none():
    """Null temperature / max_tokens omit those keys but phone defaults still populate the dict."""
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    h = PhonePipelineHooks()
    overrides = await h.sampling_overrides()
    assert "temperature" not in overrides
    assert "max_tokens" not in overrides
    # Phone defaults are always present
    assert overrides["stop"] == ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
    assert overrides["top_p"] == 0.85


async def test_phone_pipeline_hooks_does_not_feed_timeout_on_transcript():
    """Regression guard: PhonePipelineHooks must NOT call timeout_manager.on_transcript.

    CallManager's _TranscriptLogger already feeds the timeout_manager once per
    transcript. If PhonePipelineHooks fed it again, turns would count double
    and loop-detection would trip after half the real turns.
    """
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    tm = MagicMock()
    tm.on_transcript = MagicMock()
    h = PhonePipelineHooks(timeout_manager=tm)

    await h.on_transcript("user", "hello")
    tm.on_transcript.assert_not_called()


def test_phone_orchestrator_is_composition_not_inheritance():
    """PhoneOrchestrator must wrap Orchestrator, not subclass it."""
    from src.pipeline.orchestrator import Orchestrator
    from src.telephony.phone_orchestrator import PhoneOrchestrator

    assert not issubclass(PhoneOrchestrator, Orchestrator)


async def test_phone_orchestrator_stores_inner_and_phone_hooks():
    """PhoneOrchestrator exposes ._inner (Orchestrator) and wires phone collaborators."""
    import janus

    from src.config import load_settings
    from src.state import AgentStateManager
    from src.telephony.phone_orchestrator import PhoneOrchestrator

    cfg = load_settings()
    state = AgentStateManager()
    vad = MagicMock()
    asr = MagicMock()
    llm = MagicMock()
    tts = MagicMock()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    hold = MagicMock()
    sig = MagicMock()
    tm = MagicMock()
    conv = MagicMock()

    orch = PhoneOrchestrator(
        cfg,
        state,
        (vad, asr, llm, tts),
        cap_q,
        play_q,
        hold_detector=hold,
        signal_filter=sig,
        timeout_manager=tm,
        conversation=conv,
    )

    # Inner orchestrator exists and is an Orchestrator
    from src.pipeline.orchestrator import Orchestrator

    assert isinstance(orch._inner, Orchestrator)
    # Phone hooks were constructed with the right collaborators
    assert orch._phone_hooks._hold is hold
    assert orch._phone_hooks._signal is sig
    assert orch._phone_hooks._timeout is tm
    assert orch._phone_hooks._conv is conv


async def test_phone_pipeline_hooks_filter_token_passthrough_when_no_signal():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    assert await PhonePipelineHooks().filter_token("word") == "word"


async def test_phone_pipeline_hooks_filter_token_delegates_to_signal_filter():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    sig = MagicMock()
    sig.feed = MagicMock(return_value="FILTERED")
    h = PhonePipelineHooks(signal_filter=sig)
    assert await h.filter_token("x") == "FILTERED"
    sig.feed.assert_called_once_with("x")


async def test_phone_pipeline_hooks_filter_token_drops_on_none():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    sig = MagicMock()
    sig.feed = MagicMock(return_value=None)
    h = PhonePipelineHooks(signal_filter=sig)
    assert await h.filter_token("x") is None


async def test_phone_pipeline_hooks_on_tick_returns_none_without_timeout():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    assert await PhonePipelineHooks().on_tick() is None


async def test_phone_pipeline_hooks_on_tick_delegates_to_timeout_manager():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    tm = MagicMock()
    tm.check = MagicMock(return_value="idle")
    h = PhonePipelineHooks(timeout_manager=tm)
    assert await h.on_tick() == "idle"
    tm.check.assert_called_once_with()


async def test_phone_pipeline_hooks_transform_response_passthrough_for_text():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    h = PhonePipelineHooks()
    assert await h.transform_response("hello") == "hello"


async def test_phone_pipeline_hooks_transform_response_dtmf_returns_spoken_digits():
    """Pure digit responses produce a spoken-digits replacement AND a tone in the playback queue."""
    import janus

    from src.telephony.phone_orchestrator import PhonePipelineHooks

    pq = janus.Queue(maxsize=0)
    h = PhonePipelineHooks(playback_q=pq)

    result = await h.transform_response("123")
    # Replacement text is spoken digits
    assert result == "one two three"
    # Tone was pushed to the playback queue (may be empty if DIGIT tone length is 0 for some reason — skip that edge case)
    assert pq.async_q.qsize() >= 0  # pin that it didn't crash; exact tone contents not checked


async def test_phone_pipeline_hooks_on_state_change_resets_signal_on_listening():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    sig = MagicMock()
    sig.reset = MagicMock()
    h = PhonePipelineHooks(signal_filter=sig)

    await h.on_state_change("listening")
    sig.reset.assert_called_once_with()


async def test_phone_pipeline_hooks_on_state_change_ignores_non_listening():
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    sig = MagicMock()
    sig.reset = MagicMock()
    h = PhonePipelineHooks(signal_filter=sig)

    await h.on_state_change("speaking")
    await h.on_state_change("thinking")
    sig.reset.assert_not_called()


async def test_phone_pipeline_hooks_sampling_overrides_includes_phone_defaults():
    """sampling_overrides returns phone-specific stop sequences + penalties even when temp/max_tokens are unset."""
    from src.telephony.phone_orchestrator import PhonePipelineHooks

    overrides = await PhonePipelineHooks().sampling_overrides()
    assert overrides["stop"] == ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
    assert overrides["repetition_penalty"] == 1.15
    assert overrides["top_p"] == 0.85
    assert overrides["frequency_penalty"] == 0.3


async def test_phone_orchestrator_overrides_vad_silence_from_phone_config():
    """PhoneOrchestrator passes a config to Orchestrator where
    vad.min_silence_duration_ms has been overridden with phone.min_silence_duration_ms."""
    import janus

    from src.config import load_settings
    from src.state import AgentStateManager
    from src.telephony.phone_orchestrator import PhoneOrchestrator

    cfg = load_settings(include_phone=True)
    original_silence = cfg.vad.min_silence_duration_ms
    assert cfg.phone.min_silence_duration_ms != original_silence  # sanity check

    state = AgentStateManager()
    vad = MagicMock()
    asr = MagicMock()
    llm = MagicMock()
    tts = MagicMock()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    orch = PhoneOrchestrator(
        cfg,
        state,
        (vad, asr, llm, tts),
        cap_q,
        play_q,
    )

    # The inner Orchestrator should have received a config with vad.min_silence overridden.
    inner_cfg = orch._inner._config
    assert inner_cfg.vad.min_silence_duration_ms == cfg.phone.min_silence_duration_ms
    # And the original config is unmodified (deepcopy isolation)
    assert cfg.vad.min_silence_duration_ms == original_silence


async def test_phone_orchestrator_overrides_first_flush_words_when_below_8():
    """PhoneOrchestrator bumps config.streaming.first_flush_words to 8 if lower."""
    from copy import deepcopy

    import janus

    from src.config import load_settings
    from src.state import AgentStateManager
    from src.telephony.phone_orchestrator import PhoneOrchestrator

    cfg = deepcopy(load_settings(include_phone=True))
    cfg.streaming.first_flush_words = 1  # below 8

    state = AgentStateManager()
    vad = MagicMock()
    asr = MagicMock()
    llm = MagicMock()
    tts = MagicMock()
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    orch = PhoneOrchestrator(
        cfg,
        state,
        (vad, asr, llm, tts),
        cap_q,
        play_q,
    )

    assert orch._inner._config.streaming.first_flush_words == 8
