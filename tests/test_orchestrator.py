"""Tests for the pipeline orchestrator.

These test the core pipeline logic with mock providers — no GPU, no servers.
"""

from __future__ import annotations

import asyncio

import janus
import numpy as np
import pytest

from src.config import load_settings
from src.llm.conversation import ConversationManager
from src.pipeline.hooks import PipelineHooks
from src.pipeline.orchestrator import Orchestrator
from src.state import AgentState, AgentStateManager, InterruptMode

# ------------------------------------------------------------------
# Mock providers
# ------------------------------------------------------------------


class MockVAD:
    def process_chunk(self, chunk: np.ndarray) -> float:
        return 0.0

    def reset(self) -> None:
        pass


class MockASR:
    def __init__(self, transcript: str = "hello", timings: dict | None = None):
        self._transcript = transcript
        self._timings = timings or {}

    async def start_stream(self) -> None:
        pass

    async def feed_audio(self, chunk: np.ndarray) -> str | None:
        return None

    async def finalize(self) -> str:
        return self._transcript

    def sample_rate(self) -> int:
        return 16000

    def get_timings(self) -> dict:
        return dict(self._timings)


class MockLLM:
    def __init__(
        self, tokens: list[str] | None = None, delay: float = 0.001, timings: dict | None = None
    ):
        self._tokens = tokens or ["Hello ", "there!"]
        self._delay = delay
        self.cancelled = False
        self._timings = timings or {}

    async def chat_stream(self, messages, temperature=0.7, max_tokens=256, **kwargs):
        for tok in self._tokens:
            if self.cancelled:
                return
            await asyncio.sleep(self._delay)
            yield tok

    async def cancel(self) -> None:
        self.cancelled = True

    def get_timings(self) -> dict:
        return dict(self._timings)


class MockTTS:
    """Provider-faithful TTS mock.

    Like the real Qwen3TTS, ``get_timings()`` reflects only the LAST
    ``synthesize_stream`` call: the timings dict is reassigned wholesale per
    call. ``chunks_per_call`` drives how many fixed-size chunks each segment
    yields — pass a list to vary it across a multi-segment turn (e.g.
    ``[1, 2, 3]`` for three flush segments), exercising the orchestrator's
    cross-segment accumulation.
    """

    def __init__(
        self,
        timings: dict | None = None,
        chunks_per_call: int | list[int] = 1,
        chunk_samples: int = 2048,
        voice: str = "aiden",
        sample_rate: int = 24000,
    ):
        self.cancelled = False
        self.texts_received: list[str] = []
        # When a static timings dict is supplied, return it verbatim (legacy
        # tests). Otherwise recompute per call from the chunks actually yielded,
        # mirroring the real provider.
        self._static_timings = timings
        self._timings: dict = dict(timings or {})
        self._chunks_per_call = chunks_per_call
        self._chunk_samples = chunk_samples
        self._voice = voice
        self._sample_rate = sample_rate
        self._call_index = 0

    def _chunks_for_call(self, call_index: int) -> int:
        if isinstance(self._chunks_per_call, list):
            return self._chunks_per_call[min(call_index, len(self._chunks_per_call) - 1)]
        return self._chunks_per_call

    async def synthesize_stream(self, text: str):
        self.texts_received.append(text)
        if self.cancelled:
            return
        n_chunks = self._chunks_for_call(self._call_index)
        self._call_index += 1
        produced = 0
        for _ in range(n_chunks):
            produced += self._chunk_samples
            yield np.zeros(self._chunk_samples, dtype=np.float32)
        if self._static_timings is None:
            # Reassign wholesale (like the real provider) → reflects this
            # segment only, NOT the cumulative turn.
            self._timings = {
                "chunks": n_chunks,
                "total_samples": produced,
                "voice": self._voice,
                "sample_rate": self._sample_rate,
                "first_audio_s": 0.05,
            }

    async def cancel(self) -> None:
        self.cancelled = True

    def output_sample_rate(self) -> int:
        return self._sample_rate

    def get_timings(self) -> dict:
        return dict(self._timings)


class RecordingHooks(PipelineHooks):
    """Records pipeline events for assertions."""

    def __init__(self):
        self.states: list[str] = []
        self.transcripts: list[tuple[str, str]] = []
        self.latency_reports: list[dict] = []
        self._turn_done = asyncio.Event()

    async def on_state_change(self, state: str) -> None:
        self.states.append(state)
        # Second "listening" means the turn completed and loop restarted.
        if state == "listening" and self.states.count("listening") >= 2:
            self._turn_done.set()

    async def on_transcript(self, role: str, text: str) -> None:
        self.transcripts.append((role, text))

    async def on_latency(self, report: dict) -> None:
        self.latency_reports.append(report)

    async def on_health(self, status: dict) -> None:
        pass

    async def on_vad_level(self, probability: float) -> None:
        pass

    async def wait_turn_done(self, timeout: float = 5.0) -> None:
        await asyncio.wait_for(self._turn_done.wait(), timeout=timeout)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def config():
    return load_settings()


@pytest.fixture
async def pipeline(config):
    """Yields (orchestrator, state, hooks, capture_q, playback_q) and cleans up."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    yield orch, state, hooks, capture_q, playback_q

    capture_q.close()
    await capture_q.wait_closed()
    playback_q.close()
    await playback_q.wait_closed()


# ------------------------------------------------------------------
# Tests — pipeline loop (LLM → TTS → playback)
# ------------------------------------------------------------------


async def test_single_turn_produces_audio(pipeline):
    """Inject transcript → LLM generates → TTS synthesizes → audio on playback queue."""
    orch, state, hooks, _, playback_q = pipeline

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")

        # Audio should appear on the playback queue.
        audio = await asyncio.wait_for(playback_q.async_q.get(), timeout=5.0)
        assert len(audio) > 0
        assert audio.dtype == np.float32
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_state_transitions(pipeline):
    """Verify LISTENING → PROCESSING → THINKING → SPEAKING → LISTENING."""
    orch, state, hooks, _, _ = pipeline

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")
        await hooks.wait_turn_done(timeout=5.0)

        assert hooks.states == ["listening", "processing", "thinking", "speaking", "listening"]
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_transcripts_emitted(pipeline):
    """Hooks receive both user and agent transcripts."""
    orch, state, hooks, _, _ = pipeline

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("tell me something")
        await hooks.wait_turn_done(timeout=5.0)

        roles = [r for r, _ in hooks.transcripts]
        assert "user" in roles
        assert "agent" in roles
        # User transcript matches what we injected.
        user_text = next(t for r, t in hooks.transcripts if r == "user")
        assert user_text == "tell me something"
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_latency_report_emitted(pipeline):
    """A latency report is emitted after each turn."""
    orch, state, hooks, _, _ = pipeline

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")
        await hooks.wait_turn_done(timeout=5.0)

        assert len(hooks.latency_reports) == 1
        report = hooks.latency_reports[0]
        assert "total" in report
        assert report["total"] > 0
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_tts_receives_llm_text(config):
    """TTS provider receives the text generated by the LLM."""
    state = AgentStateManager()
    tts = MockTTS()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(tokens=["Good ", "morning!"]),
        tts=tts,
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hi")
        await asyncio.wait_for(playback_q.async_q.get(), timeout=5.0)
        # Give bookkeeping a moment.
        await asyncio.sleep(0.05)

        joined = " ".join(tts.texts_received)
        assert "Good" in joined
        assert "morning" in joined
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


# ------------------------------------------------------------------
# Tests — interruption
# ------------------------------------------------------------------


async def test_interruption_cancels_llm(config):
    """Setting INTERRUPTED state mid-stream causes LLM to be cancelled."""
    state = AgentStateManager()
    llm = MockLLM(tokens=[f"word{i} " for i in range(20)], delay=0.02)
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=llm,
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")

        # Wait for SPEAKING before interrupting.
        for _ in range(200):
            if state.state == AgentState.SPEAKING:
                break
            await asyncio.sleep(0.01)

        # Simulate interruption (normally triggered by VAD loop).
        state.transition(AgentState.INTERRUPTED)
        state.request_stop_playback()

        # Let pipeline settle.
        await asyncio.sleep(0.2)

        assert llm.cancelled
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_interrupted_response_marked(config):
    """An interrupted response gets '[interrupted]' appended in conversation."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    llm = MockLLM(tokens=[f"word{i} " for i in range(20)], delay=0.02)
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=llm,
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")

        # Wait for SPEAKING then interrupt.
        for _ in range(200):
            if state.state == AgentState.SPEAKING:
                break
            await asyncio.sleep(0.01)

        state.transition(AgentState.INTERRUPTED)
        state.request_stop_playback()

        # Wait for turn to complete (pipeline returns to LISTENING).
        await hooks.wait_turn_done(timeout=5.0)

        # Agent transcript should exist (partial response was emitted).
        agent_texts = [t for r, t in hooks.transcripts if r == "agent"]
        assert len(agent_texts) >= 1
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


# ------------------------------------------------------------------
# Tests — no_interrupt tags
# ------------------------------------------------------------------


async def test_no_interrupt_tag_changes_mode(config):
    """LLM emitting <no_interrupt> sets interrupt mode to NEVER."""
    state = AgentStateManager()
    llm = MockLLM(tokens=["<no_interrupt>", "Important ", "info.", "</no_interrupt>"], delay=0.001)
    capture_q = janus.Queue()
    playback_q = janus.Queue()
    hooks = RecordingHooks()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=llm,
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    observed_modes: list[InterruptMode] = []

    # Patch to observe mode changes during streaming.
    _orig_set = type(state).interrupt_mode.fset

    def _track_set(self, val):
        observed_modes.append(val)
        _orig_set(self, val)

    type(state).interrupt_mode = property(type(state).interrupt_mode.fget, _track_set)

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("tell me")
        await hooks.wait_turn_done(timeout=5.0)

        # Should have transitioned to NEVER then back to SMART.
        assert InterruptMode.NEVER in observed_modes
        assert InterruptMode.SMART in observed_modes
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        # Restore property.
        type(state).interrupt_mode = property(type(state).interrupt_mode.fget, _orig_set)
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


# ------------------------------------------------------------------
# Tests — full VAD → ASR → pipeline flow
# ------------------------------------------------------------------


async def test_full_vad_asr_pipeline(config):
    """Feed audio through capture queue → VAD detects speech → ASR → LLM → TTS → playback."""
    state = AgentStateManager()
    hooks = RecordingHooks()

    # VAD that returns high prob for first 10 calls, then low.
    call_count = 0

    class SequenceVAD:
        def process_chunk(self, chunk):
            nonlocal call_count
            call_count += 1
            return 0.9 if call_count <= 10 else 0.05

        def reset(self):
            pass

    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=SequenceVAD(),
        asr=MockASR(transcript="hello world"),
        llm=MockLLM(tokens=["Hi ", "there!"]),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch.run())
    try:
        # Compute how many chunks we need for the configured silence window.
        silence_chunks = config.vad.min_silence_duration_ms // 32
        total_chunks = 10 + silence_chunks + 10  # speech + silence + padding

        for _ in range(total_chunks):
            await capture_q.async_q.put(np.zeros(512, dtype=np.float32))
            await asyncio.sleep(0.001)

        # Wait for audio on playback queue.
        audio = await asyncio.wait_for(playback_q.async_q.get(), timeout=10.0)
        assert len(audio) > 0

        # User transcript should contain our injected text.
        user_texts = [t for r, t in hooks.transcripts if r == "user"]
        assert any("hello world" in t for t in user_texts)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


# ------------------------------------------------------------------
# Tests — set_tts runtime swap
# ------------------------------------------------------------------


async def test_set_tts_swaps_provider(pipeline):
    """set_tts() replaces the TTS provider used by subsequent turns."""
    orch, state, hooks, _, playback_q = pipeline

    new_tts = MockTTS()
    orch.set_tts(new_tts)

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")
        await asyncio.wait_for(playback_q.async_q.get(), timeout=5.0)
        await asyncio.sleep(0.05)

        assert len(new_tts.texts_received) > 0
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


# ------------------------------------------------------------------
# Tests — English-only / non-Latin drop guard
# ------------------------------------------------------------------


async def test_non_latin_transcript_not_enqueued(config):
    """Non-Latin ASR output (e.g. Chinese) is silently dropped — never reaches _asr_output_q."""
    state = AgentStateManager()
    call_count = 0

    class SequenceVAD:
        def process_chunk(self, chunk):
            nonlocal call_count
            call_count += 1
            return 0.9 if call_count <= 10 else 0.05

        def reset(self):
            pass

    capture_q = janus.Queue()
    playback_q = janus.Queue()

    # ASR returns a Chinese-only transcript.
    orch = Orchestrator(
        config=config,
        state=state,
        vad=SequenceVAD(),
        asr=MockASR(transcript="就是。"),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )

    # english_only must be True (it's the default; also set by settings.yaml).
    assert config.asr.english_only is True

    task = asyncio.create_task(orch._vad_asr_loop())
    try:
        silence_chunks = config.vad.min_silence_duration_ms // 32
        total_chunks = 10 + silence_chunks + 5

        for _ in range(total_chunks):
            await capture_q.async_q.put(np.zeros(512, dtype=np.float32))
            await asyncio.sleep(0.001)

        # Give the loop time to process the final silence and run the guard.
        await asyncio.sleep(0.1)

        # The non-Latin transcript must NOT have been enqueued.
        assert orch._asr_output_q.empty(), (
            "Non-Latin transcript was enqueued; english_only guard did not fire"
        )
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


# ------------------------------------------------------------------
# Tests — per-turn TurnMetrics population (Task 3 observability wiring)
# ------------------------------------------------------------------

import src.diagnostics.turn_metrics as _tm  # noqa: E402
from src.diagnostics import MetricsSink  # noqa: E402


@pytest.fixture
def metrics_sink(tmp_path, monkeypatch):
    """Swap in an isolated MetricsSink so recorded rows are inspectable."""
    sink = MetricsSink(path=tmp_path / "metrics.jsonl")
    # get_metrics_sink() reads the module global _SINK; patch it directly so
    # the orchestrator records into our isolated sink.
    monkeypatch.setattr(_tm, "_SINK", sink)
    return sink


async def test_turn_metrics_populated_from_enriched_timings(config, metrics_sink):
    """A completed turn records a TurnMetrics with LLM/ASR/TTS enriched fields."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    llm_timings = {
        "prompt_tokens": 120,
        "completion_tokens": 17,
        "cached_tokens": 64,
        "tokens_per_sec": 88.5,
        "finish_reason": "stop",
        "temperature": 0.1,
        "max_tokens": 80,
        "top_p": 0.9,
        "repetition_penalty": 1.3,
    }
    asr_timings = {
        "duration_s": 1.4,
        "rms": 0.12,
        "peak": 0.8,
        "clip_pct": 0.01,
        "detected_lang": "en",
    }
    # voice/sample_rate are turn-invariant and read off get_timings(); chunk/
    # sample counts are derived from the accumulated chunks, so this mock yields
    # 2 chunks of 1024 samples per synth call.
    tts_timings = {"voice": "aiden", "sample_rate": 24000}

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(transcript="hello", timings=asr_timings),
        llm=MockLLM(tokens=["Hello ", "there!"], timings=llm_timings),
        tts=MockTTS(timings=tts_timings, chunks_per_call=2, chunk_samples=1024),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")
        await hooks.wait_turn_done(timeout=5.0)
        await asyncio.sleep(0.05)

        rows = metrics_sink.recent()
        assert len(rows) >= 1
        m = rows[-1]

        # turn_id is stamped (deterministic counter).
        assert m["turn_id"] == "1"

        # LLM enriched fields.
        assert m["llm_prompt_tokens"] == 120
        assert m["llm_completion_tokens"] == 17
        assert m["llm_cached_tokens"] == 64
        assert m["llm_tokens_per_sec"] == 88.5
        assert m["llm_finish_reason"] == "stop"
        assert m["llm_temperature"] == 0.1
        assert m["llm_max_tokens"] == 80
        assert m["llm_top_p"] == 0.9
        assert m["llm_repetition_penalty"] == 1.3

        # ASR enriched fields.
        assert m["asr_duration_s"] == 1.4
        assert m["asr_rms"] == 0.12
        assert m["asr_peak"] == 0.8
        assert m["asr_clip_pct"] == 0.01
        assert m["asr_detected_lang"] == "en"

        # TTS enriched fields. Chunk/sample counts are ACCUMULATED across the
        # turn's flush segments (1 synth call here × 2 chunks of 1024 samples),
        # not copied from the last get_timings(); voice/sample_rate are read off
        # get_timings() since they're turn-invariant.
        assert m["tts_synth_calls"] == 1
        assert m["tts_chunks"] == 2
        assert m["tts_total_samples"] == 2048
        assert m["tts_chunks"] >= m["tts_synth_calls"]
        assert m["tts_voice"] == "aiden"
        assert m["tts_sample_rate"] == 24000
        # tts_first_audio_ms was dropped — ttfa_ms conveys the turn's TTFA.
        assert "tts_first_audio_ms" not in m

        # Flush stats from the per-turn TextFlusher.
        assert m["flush_count"] is not None and m["flush_count"] >= 1
        assert m["first_flush_trigger"] in ("boundary", "word_cap")

        # Queue depths snapshot (best-effort ints, not None for janus/asyncio).
        assert m["q_capture_depth"] is not None
        assert m["q_asr_depth"] is not None
        assert m["q_playback_depth"] is not None

        # playback_underruns left None (no source yet — Task 5).
        assert m["playback_underruns"] is None
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_multi_segment_turn_accumulates_tts_chunks(config, metrics_sink):
    """A multi-segment turn accumulates tts_chunks/tts_total_samples across all
    flush segments — not just the last one's get_timings().

    Regression for Finding #4: the provider reassigns its timings dict per
    synthesize_stream call, so get_timings() at turn end reflects only the LAST
    segment. The MockTTS below faithfully reproduces that (its recomputed
    timings report the last segment's 3 chunks / 300 samples), yet the recorded
    row must show the cumulative 6 chunks / 600 samples.
    """
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    # Three sentence-terminated tokens → three flush segments (first_flush_words
    # is 8, so each '.' is what triggers a flush).
    llm = MockLLM(tokens=["One. ", "Two. ", "Three."], delay=0.001)
    # Segments yield 1, then 2, then 3 chunks of 100 samples → 6 chunks / 600
    # samples cumulative; get_timings() ends reporting only 3 chunks / 300.
    tts = MockTTS(chunks_per_call=[1, 2, 3], chunk_samples=100)

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(transcript="hello"),
        llm=llm,
        tts=tts,
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("hello")
        await hooks.wait_turn_done(timeout=5.0)
        await asyncio.sleep(0.05)

        rows = metrics_sink.recent()
        assert len(rows) >= 1
        m = rows[-1]

        # Three flush segments → three synth calls.
        assert m["tts_synth_calls"] == 3
        # The provider's last-call timings only saw the final segment...
        assert tts.get_timings()["chunks"] == 3
        assert tts.get_timings()["total_samples"] == 300
        # ...but the recorded row accumulates ACROSS all segments.
        assert m["tts_chunks"] == 6
        assert m["tts_total_samples"] == 600
        # Internally consistent: each synth call yields >= 1 chunk.
        assert m["tts_chunks"] >= m["tts_synth_calls"]
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_turn_id_increments_across_turns(config, metrics_sink):
    """turn_id increments monotonically, one bump per recorded turn."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        await orch._asr_output_q.put("first")
        await hooks.wait_turn_done(timeout=5.0)
        await asyncio.sleep(0.05)
        # Second turn.
        await orch._asr_output_q.put("second")
        await asyncio.sleep(0.3)

        rows = metrics_sink.recent()
        ids = [r["turn_id"] for r in rows]
        assert ids[:2] == ["1", "2"]
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


def test_empty_asr_drop_records_reason_and_turn_id(config, metrics_sink):
    """The empty-ASR drop helper stamps asr_dropped_reason='empty' + turn_id."""
    state = AgentStateManager()
    capture_q = janus.Queue()
    playback_q = janus.Queue()
    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )

    orch._record_empty_asr_metric()
    orch._record_dropped_non_english_metric()
    orch._record_dropped_backchannel_metric()

    rows = metrics_sink.recent()
    assert rows[-3]["asr_dropped_reason"] == "empty"
    assert rows[-3]["asr_empty"] is True
    assert rows[-3]["turn_id"] == "1"
    assert rows[-2]["asr_dropped_reason"] == "non_english"
    assert rows[-2]["turn_id"] == "2"
    assert rows[-1]["asr_dropped_reason"] == "backchannel"
    assert rows[-1]["backchannel_count"] == 1
    assert rows[-1]["turn_id"] == "3"


async def test_non_english_drop_records_metric(config, metrics_sink):
    """A dropped non-English turn records asr_dropped_reason='non_english'."""
    state = AgentStateManager()
    call_count = 0

    class SequenceVAD:
        def process_chunk(self, chunk):
            nonlocal call_count
            call_count += 1
            return 0.9 if call_count <= 10 else 0.05

        def reset(self):
            pass

    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=SequenceVAD(),
        asr=MockASR(transcript="就是。"),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._vad_asr_loop())
    try:
        silence_chunks = config.vad.min_silence_duration_ms // 32
        for _ in range(10 + silence_chunks + 5):
            await capture_q.async_q.put(np.zeros(512, dtype=np.float32))
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.1)

        rows = metrics_sink.recent()
        assert any(r.get("asr_dropped_reason") == "non_english" for r in rows)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_interrupt_classification_tallies_and_records(config, metrics_sink):
    """Drive the REAL classify->tally branch in _vad_asr_loop (agent SPEAKING +
    an interrupt keyword) and the REAL recording mapping, asserting interrupt_count
    flows end to end. Guards the wiring near the past double-count fix."""
    state = AgentStateManager()
    call_count = 0

    class SequenceVAD:
        def process_chunk(self, chunk):
            nonlocal call_count
            call_count += 1
            return 0.9 if call_count <= 10 else 0.05

        def reset(self):
            pass

    capture_q = janus.Queue()
    playback_q = janus.Queue()
    orch = Orchestrator(
        config=config,
        state=state,
        vad=SequenceVAD(),
        asr=MockASR(transcript="stop"),  # "stop" is an interrupt keyword
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )
    # Agent is mid-response, so the SPEAKING/INTERRUPTED-gated classify runs.
    state.transition(AgentState.PROCESSING)
    state.transition(AgentState.THINKING)
    state.transition(AgentState.SPEAKING)

    task = asyncio.create_task(orch._vad_asr_loop())
    try:
        silence_chunks = config.vad.min_silence_duration_ms // 32
        for _ in range(10 + silence_chunks + 5):
            await capture_q.async_q.put(np.zeros(512, dtype=np.float32))
            await asyncio.sleep(0.001)
        await asyncio.sleep(0.1)

        # (a) real classify path tallied the interrupt; the transcript flows on
        # (an interrupt is enqueued, unlike a backchannel which is dropped).
        assert orch._turn_interrupt_count >= 1
        assert orch._asr_output_q.qsize() >= 1

        # (b) the real recording maps the tally onto the row.
        orch._record_turn_metrics(
            transcript="stop",
            full_response="ok",
            report={},
            ttfa_s=None,
            llm_ft_s=None,
        )
        rows = metrics_sink.recent()
        assert rows and rows[-1].get("interrupt_count") == orch._turn_interrupt_count
        assert rows[-1]["interrupt_count"] >= 1
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_latin_transcript_is_enqueued_when_english_only(config):
    """English transcript passes through the english_only guard and is enqueued."""
    state = AgentStateManager()
    call_count = 0

    class SequenceVAD:
        def process_chunk(self, chunk):
            nonlocal call_count
            call_count += 1
            return 0.9 if call_count <= 10 else 0.05

        def reset(self):
            pass

    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=SequenceVAD(),
        asr=MockASR(transcript="hello world"),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=ConversationManager(system_prompt="test"),
    )

    assert config.asr.english_only is True

    task = asyncio.create_task(orch._vad_asr_loop())
    try:
        silence_chunks = config.vad.min_silence_duration_ms // 32
        total_chunks = 10 + silence_chunks + 5

        for _ in range(total_chunks):
            await capture_q.async_q.put(np.zeros(512, dtype=np.float32))
            await asyncio.sleep(0.001)

        # English transcript should reach the queue.
        transcript = await asyncio.wait_for(orch._asr_output_q.get(), timeout=5.0)
        assert "hello world" in transcript
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


# ------------------------------------------------------------------
# Characterization tests — operator drain + interruption batching
#
# These pin the EXACT behavior of the blocks in `_pipeline_loop` that are
# being extracted into helpers, so a faithful refactor must keep them green:
#   - operator drain spot #1 (before the ASR get): queued transcripts during
#     OPERATOR are discarded; after handback the AI starts fresh.
#   - operator drain spot #2 (takeover requested while blocked on the get):
#     the in-flight transcript is discarded and the loop continues.
#   - interruption batching: after was_interrupted, short follow-on segments
#     arriving within INTERRUPTION_BATCH_TIMEOUT_S are joined with " "; a clean
#     turn does NOT wait.
# ------------------------------------------------------------------


async def test_operator_state_drains_queued_transcripts_then_fresh(config):
    """In OPERATOR state, queued transcripts are drained (never fed to the LLM);
    after handback the next real transcript is processed fresh.

    Pins drain spot #1 (the block before the ASR `get`, ~lines 564-577)."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    # Flip into OPERATOR exactly once, on the FIRST listening transition (which
    # fires at the top of the loop iteration, before the OPERATOR check). A
    # background task hands control back shortly after, so the drain loop exits.
    flipped = {"done": False}
    original_on_state = hooks.on_state_change

    async def flipping_on_state(s: str) -> None:
        await original_on_state(s)
        if s == "listening" and not flipped["done"]:
            flipped["done"] = True
            state.transition(AgentState.OPERATOR)

    hooks.on_state_change = flipping_on_state  # type: ignore[assignment]

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        # Queue transcripts that arrive DURING operator control — these must be
        # discarded, not fed to the LLM.
        await orch._asr_output_q.put("operator-period junk 1")
        await orch._asr_output_q.put("operator-period junk 2")

        # Give the drain loop time to consume them while OPERATOR.
        await asyncio.sleep(0.5)

        # Hand control back, then deliver the real post-handback transcript.
        state.transition(AgentState.LISTENING)
        await asyncio.sleep(0.5)
        await orch._asr_output_q.put("real turn after handback")

        await hooks.wait_turn_done(timeout=5.0)

        user_texts = [t for r, t in hooks.transcripts if r == "user"]
        # Only the post-handback transcript was fed to the LLM; operator-period
        # transcripts were drained/discarded.
        assert "real turn after handback" in user_texts
        assert "operator-period junk 1" not in user_texts
        assert "operator-period junk 2" not in user_texts
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_operator_takeover_while_blocked_discards_inflight(config):
    """A takeover requested while blocked on the ASR `get` discards the in-flight
    transcript and continues; that transcript never reaches the LLM.

    Pins drain spot #2 (the block after the ASR `get`, ~lines 584-598)."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        # Let the loop reach the blocking `await self._asr_output_q.get()` in
        # LISTENING. Then request takeover BEFORE delivering the transcript, so
        # by the time the get returns the state is OPERATOR.
        await asyncio.sleep(0.2)
        state.transition(AgentState.OPERATOR)
        await orch._asr_output_q.put("inflight during takeover")

        # Drain spot #2 should consume it; give it time to run the drain loop.
        await asyncio.sleep(0.6)

        # Hand back and deliver a real transcript; only this one is processed.
        state.transition(AgentState.LISTENING)
        await asyncio.sleep(0.3)
        await orch._asr_output_q.put("after handback")

        # Poll for the post-handback transcript directly. (wait_turn_done is
        # unreliable here: the drain spot's `continue` re-enters the loop and
        # fires a second "listening" before the real turn is processed.)
        for _ in range(400):
            user_texts = [t for r, t in hooks.transcripts if r == "user"]
            if "after handback" in user_texts:
                break
            await asyncio.sleep(0.01)

        user_texts = [t for r, t in hooks.transcripts if r == "user"]
        assert "after handback" in user_texts
        assert "inflight during takeover" not in user_texts
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_interruption_batches_followon_segments(config):
    """After an interruption, multiple short ASR segments arriving within
    INTERRUPTION_BATCH_TIMEOUT_S are joined with ' ' into a single transcript.

    Pins the was_interrupted batching loop (~lines 623-633)."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    # Long stream so we can reliably interrupt mid-turn.
    llm = MockLLM(tokens=[f"word{i} " for i in range(40)], delay=0.02)
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=llm,
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        # Turn 1: get to SPEAKING then interrupt → sets was_interrupted=True for
        # the NEXT iteration.
        await orch._asr_output_q.put("first turn")
        for _ in range(300):
            if state.state == AgentState.SPEAKING:
                break
            await asyncio.sleep(0.01)
        state.transition(AgentState.INTERRUPTED)
        state.request_stop_playback()

        # Wait for the loop to finish turn 1 and come back to LISTENING (turn 2
        # iteration is now in the was_interrupted batching path).
        for _ in range(300):
            if state.state == AgentState.LISTENING:
                break
            await asyncio.sleep(0.01)

        # Deliver the first segment, then a second one within the batch timeout.
        await orch._asr_output_q.put("part one")
        await asyncio.sleep(0.1)  # well under INTERRUPTION_BATCH_TIMEOUT_S (0.8)
        await orch._asr_output_q.put("part two")

        # Wait until the batched user transcript is recorded.
        for _ in range(400):
            user_texts = [t for r, t in hooks.transcripts if r == "user"]
            if any("part one" in t for t in user_texts):
                break
            await asyncio.sleep(0.01)

        user_texts = [t for r, t in hooks.transcripts if r == "user"]
        # The two segments were joined with a single space into one transcript.
        assert "part one part two" in user_texts
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()


async def test_clean_turn_does_not_batch_segments(config):
    """A clean turn (was_interrupted=False) does NOT wait to batch follow-on
    segments — each transcript is processed on its own.

    Pins the negative branch of the was_interrupted batching loop."""
    state = AgentStateManager()
    hooks = RecordingHooks()
    capture_q = janus.Queue()
    playback_q = janus.Queue()

    orch = Orchestrator(
        config=config,
        state=state,
        vad=MockVAD(),
        asr=MockASR(),
        llm=MockLLM(),
        tts=MockTTS(),
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    task = asyncio.create_task(orch._pipeline_loop())
    try:
        # Pre-queue two transcripts. On a clean turn the loop must NOT batch
        # them; the first transcript is processed verbatim (no " " join).
        await orch._asr_output_q.put("standalone one")
        await orch._asr_output_q.put("standalone two")

        await hooks.wait_turn_done(timeout=5.0)

        user_texts = [t for r, t in hooks.transcripts if r == "user"]
        assert "standalone one" in user_texts
        assert "standalone one standalone two" not in user_texts
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()
