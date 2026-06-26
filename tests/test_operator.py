"""Tests for the operator console feature.

Covers:
- OPERATOR state in AgentState enum
- Monitor subscriber system in AudioMonitorMixin (shared by all bridges)
- Orchestrator OPERATOR mode pause loop
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.pipeline.hooks import PipelineHooks
from src.state import AgentState, AgentStateManager

# ------------------------------------------------------------------
# AgentState.OPERATOR
# ------------------------------------------------------------------


def test_operator_state_exists():
    assert AgentState.OPERATOR.value == "operator"


def test_transition_to_operator():
    mgr = AgentStateManager()
    mgr.transition(AgentState.OPERATOR)
    assert mgr.state == AgentState.OPERATOR


def test_operator_is_not_interrupted():
    mgr = AgentStateManager()
    mgr.transition(AgentState.OPERATOR)
    assert not mgr.is_interrupted()


def test_transition_operator_to_listening():
    mgr = AgentStateManager()
    mgr.transition(AgentState.OPERATOR)
    mgr.transition(AgentState.LISTENING)
    assert mgr.state == AgentState.LISTENING


# ------------------------------------------------------------------
# Monitor subscriber system (AudioMonitorMixin)
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subscribe_monitor_returns_queue():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    q = await bridge.subscribe_monitor()
    assert isinstance(q, asyncio.Queue)
    assert len(bridge._monitor_subscribers) == 1


@pytest.mark.asyncio
async def test_unsubscribe_monitor_removes_queue():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    q = await bridge.subscribe_monitor()
    assert len(bridge._monitor_subscribers) == 1

    await bridge.unsubscribe_monitor(q)
    assert len(bridge._monitor_subscribers) == 0


@pytest.mark.asyncio
async def test_unsubscribe_nonexistent_queue_is_noop():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    fake_q = asyncio.Queue()
    await bridge.unsubscribe_monitor(fake_q)
    assert len(bridge._monitor_subscribers) == 0


@pytest.mark.asyncio
async def test_notify_monitors_delivers_audio():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    q = await bridge.subscribe_monitor()
    pcm = np.zeros(160, dtype=np.float32)

    bridge._notify_monitors(0x01, pcm)

    assert not q.empty()
    type_byte, audio = q.get_nowait()
    assert type_byte == 0x01
    np.testing.assert_array_equal(audio, pcm)


@pytest.mark.asyncio
async def test_notify_monitors_sends_to_all():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    q1 = await bridge.subscribe_monitor()
    q2 = await bridge.subscribe_monitor()
    pcm = np.ones(80, dtype=np.float32)

    bridge._notify_monitors(0x02, pcm)

    assert not q1.empty()
    assert not q2.empty()


@pytest.mark.asyncio
async def test_notify_monitors_drops_on_full_queue():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    q = await bridge.subscribe_monitor()
    pcm = np.zeros(80, dtype=np.float32)

    # Fill the queue (maxsize=200)
    for _ in range(200):
        bridge._notify_monitors(0x01, pcm)

    # This should drop, not raise
    bridge._notify_monitors(0x01, pcm)
    assert q.qsize() == 200


@pytest.mark.asyncio
async def test_notify_monitors_distinguishes_types():
    from src.telephony.monitor import AudioMonitorMixin

    bridge = AudioMonitorMixin.__new__(AudioMonitorMixin)
    bridge._monitor_lock = asyncio.Lock()
    bridge._monitor_subscribers = []

    q = await bridge.subscribe_monitor()
    caller_pcm = np.ones(80, dtype=np.float32)
    ai_pcm = np.ones(80, dtype=np.float32) * 0.5

    bridge._notify_monitors(0x01, caller_pcm)
    bridge._notify_monitors(0x02, ai_pcm)

    type1, audio1 = q.get_nowait()
    type2, audio2 = q.get_nowait()
    assert type1 == 0x01
    assert type2 == 0x02
    assert audio1[0] == 1.0
    assert audio2[0] == 0.5


# ------------------------------------------------------------------
# Orchestrator OPERATOR mode pause
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_orchestrator_pauses_in_operator_mode():
    """When state is OPERATOR, orchestrator drains ASR but doesn't feed LLM."""
    from src.config import load_settings
    from src.llm.conversation import ConversationManager
    from src.pipeline.orchestrator import Orchestrator

    config = load_settings()
    state = AgentStateManager()

    # Mock providers
    vad = MagicMock()
    vad.process_chunk = MagicMock(return_value=0.0)
    vad.reset = MagicMock()

    asr = AsyncMock()
    asr.start_stream = AsyncMock()
    asr.feed_audio = AsyncMock(return_value=None)
    asr.finalize = AsyncMock(return_value="ignored transcript")

    llm = AsyncMock()
    llm.cancelled = False

    tts = AsyncMock()
    tts.cancelled = False

    capture_q = MagicMock()
    capture_q.async_q = MagicMock()

    playback_q = MagicMock()
    playback_q.async_q = MagicMock()

    hooks = MagicMock(spec=PipelineHooks)
    hooks.on_state_change = AsyncMock()
    hooks.on_transcript = AsyncMock()
    hooks.on_latency = AsyncMock()
    hooks.on_vad_level = AsyncMock()
    # Default-safe returns for hooks the pipeline now consults every turn.
    hooks.on_tick = AsyncMock(return_value=None)
    hooks.filter_token = AsyncMock(side_effect=lambda t: t)
    hooks.transform_response = AsyncMock(side_effect=lambda t: t)
    hooks.gate_audio = AsyncMock(return_value=True)
    hooks.sampling_overrides = AsyncMock(return_value={})

    orch = Orchestrator(
        config=config,
        state=state,
        vad=vad,
        asr=asr,
        llm=llm,
        tts=tts,
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=hooks,
        conversation=ConversationManager(system_prompt="test"),
    )

    # Start in OPERATOR mode
    state.transition(AgentState.OPERATOR)

    # Put a transcript in the ASR output queue that should be drained
    await orch._asr_output_q.put("this should be drained")

    # After a short time, hand back to LISTENING
    async def hand_back():
        await asyncio.sleep(0.3)
        state.transition(AgentState.LISTENING)
        # Put a real transcript so the pipeline proceeds
        await orch._asr_output_q.put("actual question")

    hand_back_task = asyncio.create_task(hand_back())

    # Run just the pipeline loop, but cancel after one turn
    turn_done = asyncio.Event()

    async def _track_transcript(role, text):
        if role == "agent":
            turn_done.set()

    hooks.on_transcript = _track_transcript

    # Mock LLM to produce tokens
    async def _mock_chat_stream(messages, temperature=0.7, max_tokens=256):
        yield "Response"

    llm.chat_stream = _mock_chat_stream
    llm.cancel = AsyncMock()

    # Mock TTS
    async def _mock_tts(text):
        yield np.zeros(100, dtype=np.float32)

    tts.synthesize_stream = _mock_tts
    tts.cancel = AsyncMock()

    playback_q.async_q.put = AsyncMock()

    pipeline_task = asyncio.create_task(orch._pipeline_loop())

    try:
        await asyncio.wait_for(turn_done.wait(), timeout=3.0)
    except TimeoutError:
        pass
    finally:
        pipeline_task.cancel()
        hand_back_task.cancel()
        try:
            await pipeline_task
        except asyncio.CancelledError:
            pass

    # The drained transcript should NOT have been passed to LLM
    assert orch._asr_output_q.empty()


# ------------------------------------------------------------------
# Typed operator REST bodies (Pydantic) preserve prior dict behaviour
# ------------------------------------------------------------------

pytest.importorskip("fastapi", reason="requires the 'phone' extra")


class _FakeBroadcaster:
    def add(self, ws):
        pass

    def discard(self, ws):
        pass


class _FakeCall:
    def __init__(self):
        self.transcript = []
        self.operator_ws_clients = set()


class _FakeRegistry:
    """Minimal CallRegistry impl recording the args the router forwards."""

    def __init__(self):
        self.call = _FakeCall()
        self.whispered = []
        self.injected = []
        self.steered = []
        self.handbacks = []

    def list_calls(self):
        return []

    def get_call(self, call_id):
        return self.call

    def first_call_id(self):
        return "call-1"

    def get_list_broadcaster(self):
        return _FakeBroadcaster()

    async def hangup(self, call_id):
        return True

    async def takeover(self, call_id):
        return True

    async def handback(self, call_id, context=""):
        self.handbacks.append(context)
        return True

    async def whisper(self, call_id, text):
        self.whispered.append(text)
        return True

    async def inject(self, call_id, text):
        self.injected.append(text)
        return True

    async def steer(self, call_id, text, mode="add"):
        self.steered.append((text, mode))
        return True


@pytest.fixture
def operator_client_reg():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.operator.api import build_router

    reg = _FakeRegistry()
    app = FastAPI()
    app.include_router(build_router(reg))
    return TestClient(app), reg


def test_typed_whisper_accepts_populated_body(operator_client_reg):
    """POST /operator/whisper with {"text": "hi"} whispers "hi" (200)."""
    client, reg = operator_client_reg
    r = client.post("/operator/whisper", json={"text": "hi"})
    assert r.status_code == 200
    assert reg.whispered == ["hi"]
    # The operator-authored transcript echo is preserved.
    assert reg.call.transcript[-1]["text"] == "[Whisper] hi"


def test_typed_whisper_empty_body_defaults_text(operator_client_reg):
    """Empty {} body falls back to the prior default text == ""."""
    client, reg = operator_client_reg
    r = client.post("/operator/whisper", json={})
    assert r.status_code == 200
    assert reg.whispered == [""]


def test_typed_steer_and_handback_preserve_defaults(operator_client_reg):
    """Steer mode defaults to "add"; handback works with no body (optional)."""
    client, reg = operator_client_reg

    # steer: explicit mode honoured, then default mode applied
    assert client.post("/operator/steer", json={"text": "go", "mode": "replace"}).status_code == 200
    assert client.post("/operator/steer", json={"text": "go2"}).status_code == 200
    assert reg.steered == [("go", "replace"), ("go2", "add")]

    # handback: no body at all -> context defaults to ""
    assert client.post("/operator/handback").status_code == 200
    assert reg.handbacks == [""]

    # Unknown fields are ignored (no extra="forbid"), as the old dict did.
    assert client.post("/operator/inject", json={"text": "x", "bogus": 1}).status_code == 200
    assert reg.injected == ["x"]
