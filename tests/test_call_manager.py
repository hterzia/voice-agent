"""Tests for CallManager — call registry, capacity, wait queue."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.conftest import _make_config, _make_mock_transport


@pytest.mark.asyncio
async def test_register_transport():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)
    assert "mock" in cm._transports
    assert transport.on_incoming_call is not None


@pytest.mark.asyncio
async def test_place_call_returns_call_id():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())
    call_id = await cm.place_call("+15551234567", transport_name="mock")
    assert call_id is not None
    assert len(cm._calls) == 1


@pytest.mark.asyncio
async def test_capacity_enforcement():
    from src.telephony.call_manager import CallManager
    from src.telephony.protocols import ResourceError

    cm = CallManager(_make_config(max_concurrent=1))
    cm.register_transport(_make_mock_transport())
    await cm.place_call("+15551234567", transport_name="mock")
    with pytest.raises(ResourceError):
        await cm.place_call("+15559876543", transport_name="mock")


@pytest.mark.asyncio
async def test_end_call_frees_capacity():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config(max_concurrent=1))
    cm.register_transport(_make_mock_transport())
    call_id = await cm.place_call("+15551234567", transport_name="mock")
    await cm.end_call(call_id)
    assert len(cm._calls) == 0
    call_id2 = await cm.place_call("+15559876543", transport_name="mock")
    assert call_id2 is not None


@pytest.mark.asyncio
async def test_end_call_cleanup_order():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)

    call_order = []
    bridge = transport.place_call.return_value
    bridge.stop = AsyncMock(side_effect=lambda: call_order.append("bridge.stop"))
    transport.hang_up = AsyncMock(side_effect=lambda cid: call_order.append("hang_up"))

    call_id = await cm.place_call("+15551234567", transport_name="mock")
    await cm.end_call(call_id)

    assert call_order[0] == "bridge.stop"
    assert "hang_up" in call_order


@pytest.mark.asyncio
async def test_list_calls():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())
    await cm.place_call("+15551234567", transport_name="mock")

    calls = cm.list_calls()
    assert len(calls) == 1
    assert calls[0]["transport"] == "mock"
    assert calls[0]["direction"] == "outbound"


@pytest.mark.asyncio
async def test_inbound_call_via_callback():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)
    await transport.on_incoming_call("mock", "+15551234567", {"ring": True})

    assert len(cm._calls) == 1
    transport.accept_call.assert_called_once()


@pytest.mark.asyncio
async def test_inbound_queued_when_at_capacity():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config(max_concurrent=1))
    transport = _make_mock_transport()
    cm.register_transport(transport)
    await cm.place_call("+15551234567", transport_name="mock")
    await transport.on_incoming_call("mock", "+15559876543", {})

    assert len(cm._calls) == 1
    assert len(cm._wait_queue) == 1


@pytest.mark.asyncio
async def test_wait_queue_drains_on_end_call():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config(max_concurrent=1))
    transport = _make_mock_transport()
    cm.register_transport(transport)
    call_id = await cm.place_call("+15551234567", transport_name="mock")
    await transport.on_incoming_call("mock", "+15559876543", {})
    assert len(cm._wait_queue) == 1

    await cm.end_call(call_id)
    assert len(cm._wait_queue) == 0
    assert len(cm._calls) == 1


@pytest.mark.asyncio
async def test_wait_queue_ttl_expiry():
    from src.telephony.call_manager import CallManager, PendingCall

    cm = CallManager(_make_config(max_concurrent=0))
    cm._wait_queue.append(
        PendingCall(
            transport_name="mock",
            caller_id="+15551234567",
            metadata={},
            created_at=time.monotonic() - 300,
            ttl_s=120,
        )
    )
    cm.register_transport(_make_mock_transport())
    await cm._drain_wait_queue()
    assert len(cm._wait_queue) == 0


@pytest.mark.asyncio
async def test_get_call():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())
    call_id = await cm.place_call("+15551234567", transport_name="mock")

    call = cm.get_call(call_id)
    assert call is not None
    assert call.call_id == call_id
    assert cm.get_call("nonexistent") is None


# ---------------------------------------------------------------------------
# Characterization tests — pin the EXACT ordered teardown sequence of end_call
# and the collaborator wiring of _build_pipeline_for_call before refactoring.
# These lock down behavior so a faithful (organization-only) extraction cannot
# silently reorder cancel/close/save/hangup steps or change constructor args.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_call_full_teardown_order():
    """Records every teardown step into one shared list and asserts the exact
    documented order: cancel pipeline_task → bridge.stop → cancel orchestrator
    task → close providers → transport.hang_up → recorder.save → close janus
    queues → broadcast call_ended → drain wait queue.
    """
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)

    order: list[str] = []

    # --- bridge ---
    bridge = MagicMock()
    bridge.stop = AsyncMock(side_effect=lambda: order.append("bridge.stop"))

    # --- pipeline_task / orchestrator_task: real tasks we can observe cancel on ---
    async def _runner(label):
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            order.append(f"cancel:{label}")
            raise

    pipeline_task = asyncio.create_task(_runner("pipeline_task"))
    orchestrator_task = asyncio.create_task(_runner("orchestrator_task"))
    await asyncio.sleep(0)  # let them start so .done() is False

    # --- providers: two closeable (one sync, one async) + Nones ---
    p_sync = MagicMock()
    p_sync.close = MagicMock(side_effect=lambda: order.append("close:provider_sync"))

    async def _aclose():
        order.append("close:provider_async")

    p_async = MagicMock()
    p_async.close = _aclose

    # --- transport.hang_up ---
    transport.hang_up = AsyncMock(side_effect=lambda cid: order.append("hang_up"))

    # --- recorder.save (sync, runs in executor; return None so no transcript IO) ---
    recorder = MagicMock()
    recorder.save = MagicMock(side_effect=lambda: order.append("recorder.save") or None)

    # --- janus queues ---
    capture_q = MagicMock()
    capture_q.close = MagicMock(side_effect=lambda: order.append("capture_q.close"))
    playback_q = MagicMock()
    playback_q.close = MagicMock(side_effect=lambda: order.append("playback_q.close"))
    resources = MagicMock(capture_q=capture_q, playback_q=playback_q)

    # --- broadcast call_ended ---
    async def _fire(msg):
        if msg.get("type") == "call_ended":
            order.append("broadcast:call_ended")

    cm._list_broadcaster.fire = _fire

    call = ActiveCall(
        call_id="cid",
        transport_name="mock",
        direction=CallDirection.OUTBOUND,
        remote_number="+15551234567",
        metadata={},
        bridge=bridge,
        orchestrator_task=orchestrator_task,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=resources,
        conversation=None,
        providers=(p_sync, p_async, None, None),
        recorder=recorder,
        tts=None,
        llm=None,
    )
    call.pipeline_task = pipeline_task
    cm._calls["cid"] = call

    await cm.end_call("cid")

    assert order == [
        "cancel:pipeline_task",
        "bridge.stop",
        "cancel:orchestrator_task",
        "close:provider_sync",
        "close:provider_async",
        "hang_up",
        "recorder.save",
        "capture_q.close",
        "playback_q.close",
        "broadcast:call_ended",
    ]
    assert "cid" not in cm._calls


@pytest.mark.asyncio
async def test_end_call_double_teardown_is_noop():
    """Second end_call on the same id pops None and returns without re-running
    any teardown step (registry pop is atomic under the lock)."""
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)

    call_id = await cm.place_call("+15551234567", transport_name="mock")
    await cm.end_call(call_id)
    transport.hang_up.reset_mock()
    await cm.end_call(call_id)  # second call — must be a no-op
    transport.hang_up.assert_not_called()


@pytest.mark.asyncio
async def test_build_pipeline_test_mode_only_starts_bridge():
    """With app_config=None (test mode) _build_pipeline_for_call wires the
    bridge + disconnect callback and returns before building providers."""
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())  # app_config defaults to None
    cm.register_transport(_make_mock_transport())

    bridge = MagicMock()
    bridge.start = AsyncMock()
    resources = MagicMock(
        capture_q=MagicMock(), playback_q=MagicMock(), state=MagicMock(), recorder=None
    )
    call = ActiveCall(
        call_id="cid",
        transport_name="mock",
        direction=CallDirection.INBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(),
        resources=resources,
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
    )

    await cm._build_pipeline_for_call(call, bridge)

    bridge.start.assert_awaited_once_with(capture_enabled=False)
    assert call.bridge is bridge
    assert callable(bridge.on_disconnect)
    # Test mode short-circuits — orchestrator never built.
    assert call.orchestrator_task is None
    assert call.conversation is None


@pytest.mark.asyncio
async def test_build_pipeline_wires_orchestrator_and_collaborators(monkeypatch):
    """Production path (app_config set): assert PhoneOrchestrator is constructed
    with the exact collaborators (providers tuple, capture/playback queues,
    hold_detector, signal_filter, timeout_manager, conversation, hooks) and that
    the orchestrator task + provider/conversation/tts/llm refs are attached.
    """
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    # --- app_config with the attributes _build_pipeline_for_call reads ---
    app_config = MagicMock()

    # --- providers ---
    vad, asr, llm, tts = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    # vad has no `_threshold` attr branch unless present; give it one to exercise.
    vad._threshold = 0.0

    async def _synth(_text):
        # Empty async generator (yields nothing) — no unreachable/dead code.
        for _ in []:
            yield

    tts.synthesize_stream = MagicMock(side_effect=_synth)
    # create_providers is imported into the call_manager module namespace.
    monkeypatch.setattr(
        "src.telephony.call_manager.create_providers", lambda cfg: (vad, asr, llm, tts)
    )

    # --- collaborator captors ---
    captured = {}

    hold = MagicMock()
    monkeypatch.setattr(
        "src.telephony.hold_detector.HoldDetector",
        lambda **kw: captured.setdefault("hold", hold),
    )

    sig = MagicMock()
    monkeypatch.setattr(
        "src.telephony.prompts.CompletionSignalFilter",
        lambda **kw: captured.setdefault("signal_filter", sig),
    )
    monkeypatch.setattr(
        "src.telephony.prompts.GoalWatcher",
        lambda *a, **kw: MagicMock(),
    )

    tmgr = MagicMock()
    monkeypatch.setattr(
        "src.telephony.timeout.CallTimeoutManager",
        lambda **kw: captured.setdefault("timeout", tmgr),
    )

    conv = MagicMock()
    monkeypatch.setattr(
        "src.telephony.conversation.PhoneCallConversationManager",
        lambda **kw: captured.setdefault("conv", conv),
    )

    orch_task_holder = {}
    orch = MagicMock()

    def _run():
        async def _coro():
            return None

        return _coro()

    orch.run = _run

    def _make_orch(**kwargs):
        captured["orch_kwargs"] = kwargs
        return orch

    monkeypatch.setattr("src.telephony.phone_orchestrator.PhoneOrchestrator", _make_orch)

    cm = CallManager(_make_config(), app_config=app_config)
    cm.register_transport(_make_mock_transport())

    bridge = MagicMock()
    bridge.start = AsyncMock()
    bridge.enable_capture = MagicMock()
    capture_q, playback_q = MagicMock(), MagicMock()
    playback_q.async_q = MagicMock()
    resources = MagicMock(
        capture_q=capture_q, playback_q=playback_q, state=MagicMock(), recorder=None
    )
    call = ActiveCall(
        call_id="cid",
        transport_name="mock",
        direction=CallDirection.OUTBOUND,
        remote_number="+15551234567",
        metadata={"goal": "g", "context": "c"},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(),
        resources=resources,
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
    )

    await cm._build_pipeline_for_call(call, bridge)
    orch_task_holder["t"] = call.orchestrator_task
    if call.orchestrator_task is not None:
        await asyncio.gather(call.orchestrator_task, return_exceptions=True)

    kw = captured["orch_kwargs"]
    assert kw["config"] is app_config
    assert kw["state"] is call.state
    assert kw["providers"] == (vad, asr, llm, tts)
    assert kw["capture_q"] is capture_q
    assert kw["playback_q"] is playback_q
    assert kw["hold_detector"] is hold
    assert kw["signal_filter"] is sig
    assert kw["timeout_manager"] is tmgr
    assert kw["conversation"] is conv
    assert kw["hooks"] is not None

    # refs attached back onto the call
    assert call.providers == (vad, asr, llm, tts)
    assert call.conversation is conv
    assert call.tts is tts
    assert call.llm is llm
    assert call.orchestrator_task is not None
    bridge.enable_capture.assert_called_once()
