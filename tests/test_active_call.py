# tests/test_active_call.py
"""Tests for ActiveCall lifecycle and operator methods."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.state import AgentState


@pytest.fixture
def mock_call():
    """Create an ActiveCall with all-mock dependencies."""
    from src.telephony.active_call import ActiveCall, CallDirection

    bridge = MagicMock()
    bridge.stop = AsyncMock()
    bridge.subscribe_monitor = AsyncMock(return_value=asyncio.Queue())
    bridge.unsubscribe_monitor = AsyncMock()

    state = MagicMock()
    state.state = AgentState.LISTENING
    state.transition = MagicMock()
    state.request_stop_playback = MagicMock()
    state.stop_playback = MagicMock()
    state.stop_playback.is_set.return_value = False
    state.clear_stop_playback = MagicMock()

    tts = MagicMock()
    tts.cancel = AsyncMock()
    tts.synthesize_stream = MagicMock(return_value=AsyncMock().__aiter__())
    llm = MagicMock()
    llm.cancel = AsyncMock()
    vad = MagicMock()
    asr = MagicMock()

    conversation = MagicMock()
    conversation.set_pending_whisper = MagicMock()
    conversation.add_assistant = MagicMock()
    conversation.add_steer = MagicMock()
    conversation.replace_steers = MagicMock()
    conversation.remove_steer = MagicMock()
    conversation.clear_steers = MagicMock()

    capture_q = MagicMock()
    capture_q.close = MagicMock()
    playback_q = MagicMock()
    playback_q.close = MagicMock()
    playback_q.async_q = MagicMock()
    playback_q.async_q.empty.return_value = True

    resources = MagicMock()
    resources.capture_q = capture_q
    resources.playback_q = playback_q
    resources.state = state
    resources.recorder = MagicMock()

    call = ActiveCall(
        call_id="test-001",
        transport_name="adb",
        direction=CallDirection.INBOUND,
        remote_number="+15551234567",
        metadata={},
        bridge=bridge,
        orchestrator_task=MagicMock(),
        state=state,
        resources=resources,
        conversation=conversation,
        providers=(vad, asr, llm, tts),
        recorder=resources.recorder,
        tts=tts,
        llm=llm,
    )
    return call


def test_active_call_fields(mock_call):
    assert mock_call.call_id == "test-001"
    assert mock_call.transport_name == "adb"
    assert mock_call.remote_number == "+15551234567"
    assert mock_call.transcript == []
    assert len(mock_call.operator_ws_clients) == 0


@pytest.mark.asyncio
async def test_takeover(mock_call):
    await mock_call.takeover()
    mock_call.state.request_stop_playback.assert_called_once()
    mock_call.state.transition.assert_called_with(AgentState.OPERATOR)


@pytest.mark.asyncio
async def test_handback(mock_call):
    await mock_call.handback("caller wants a refund")
    mock_call.conversation.add_assistant.assert_called_once()
    mock_call.state.transition.assert_called_with(AgentState.LISTENING)


@pytest.mark.asyncio
async def test_whisper(mock_call):
    await mock_call.whisper("ask about their budget")
    mock_call.conversation.set_pending_whisper.assert_called_once_with("ask about their budget")


@pytest.mark.asyncio
async def test_steer_add(mock_call):
    mock_call._steers = []
    await mock_call.steer("focus on upselling", mode="add")
    assert "focus on upselling" in mock_call._steers
    mock_call.conversation.add_steer.assert_called_once_with("focus on upselling")


@pytest.mark.asyncio
async def test_steer_clear(mock_call):
    mock_call._steers = ["old directive"]
    await mock_call.steer_clear()
    assert mock_call._steers == []
    mock_call.conversation.clear_steers.assert_called_once()


def test_duration(mock_call):
    import time

    mock_call.start_time = time.monotonic() - 10.0
    assert mock_call.duration_s >= 9


def test_summary(mock_call):
    s = mock_call.summary()
    assert s["call_id"] == "test-001"
    assert s["transport"] == "adb"
    assert s["direction"] == "inbound"
    assert "duration_s" in s
    assert "agent_state" in s
