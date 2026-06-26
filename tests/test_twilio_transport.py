"""Tests for TwilioTransport — webhook rendezvous, accept/place/hang_up."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytest.importorskip("torch", reason="requires the 'phone' extra")


def _make_twilio_config():
    cfg = MagicMock()
    cfg.account_sid = "ACtest"
    cfg.auth_token = "token123"
    cfg.phone_number = "+15551234567"
    cfg.public_url = "https://test.example.com"
    cfg.tunnel_provider = "none"
    cfg.validate_signatures = False
    cfg.mute_capture_during_playback = True
    return cfg


# ---------------------------------------------------------------------------
# Webhook / Future creation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_webhook_creates_future():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t.on_incoming_call = AsyncMock()
    call_sid = "CA1234567890"

    twiml = await t._handle_voice_webhook(call_sid, "+15559876543", {})

    assert call_sid in t._pending
    assert isinstance(t._pending[call_sid], asyncio.Future)
    assert "<Response>" in twiml


@pytest.mark.asyncio
async def test_webhook_fires_on_incoming_call():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t.on_incoming_call = AsyncMock()
    call_sid = "CA1234567890"

    await t._handle_voice_webhook(call_sid, "+15559876543", {"extra": "data"})

    # Give background task a tick to fire
    await asyncio.sleep(0.05)
    t.on_incoming_call.assert_awaited_once()


@pytest.mark.asyncio
async def test_webhook_returns_hold_twiml():
    """TwiML should tell caller to wait (Play or Pause) while we connect."""
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t.on_incoming_call = AsyncMock()

    twiml = await t._handle_voice_webhook("CA_hold", "+15550001111", {})
    assert "<Response>" in twiml
    # Should contain something to keep the caller waiting
    assert "<Play" in twiml or "<Pause" in twiml


# ---------------------------------------------------------------------------
# Rendezvous — resolve_stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rendezvous_resolves_future():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    ws = MagicMock()
    bridge_done = asyncio.Event()
    t._resolve_stream(call_sid, ws, "MZ9876543210", bridge_done)

    result = await fut
    assert result == (ws, "MZ9876543210", bridge_done)
    assert call_sid not in t._pending


@pytest.mark.asyncio
async def test_resolve_stream_unknown_call_sid_is_noop():
    """Resolving an unknown call_sid does not raise."""
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    ws = MagicMock()
    bridge_done = asyncio.Event()

    # Should not raise
    t._resolve_stream("CA_unknown", ws, "MZ_unknown", bridge_done)


# ---------------------------------------------------------------------------
# accept_call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_accept_call_waits_for_websocket():
    from src.telephony.protocols import CallResources
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    t._twilio_client.calls = MagicMock()

    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    ws = MagicMock()
    bridge_done = asyncio.Event()

    async def resolve_later():
        await asyncio.sleep(0.1)
        fut.set_result((ws, "MZ123", bridge_done))

    asyncio.create_task(resolve_later())

    with patch("src.telephony.transports.twilio.transport.TwilioCallBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge

        bridge = await t.accept_call("call-001", resources, metadata={"call_sid": call_sid})

    assert bridge is mock_bridge


@pytest.mark.asyncio
async def test_accept_call_redirects_via_rest_api():
    """accept_call should redirect the Twilio call to a <Stream> TwiML."""
    from src.telephony.protocols import CallResources
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    mock_call_resource = MagicMock()
    t._twilio_client = MagicMock()
    t._twilio_client.calls.return_value = mock_call_resource

    call_sid = "CA_redirect"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    ws = MagicMock()
    bridge_done = asyncio.Event()

    async def resolve_later():
        await asyncio.sleep(0.05)
        fut.set_result((ws, "MZ_redir", bridge_done))

    asyncio.create_task(resolve_later())

    with patch("src.telephony.transports.twilio.transport.TwilioCallBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge

        await t.accept_call("call-r1", resources, metadata={"call_sid": call_sid})

    # Verify the REST redirect happened
    t._twilio_client.calls.assert_called_with(call_sid)
    mock_call_resource.update.assert_called_once()
    twiml_arg = mock_call_resource.update.call_args[1].get("twiml", "")
    assert "<Connect>" in twiml_arg
    assert "<Stream" in twiml_arg


@pytest.mark.asyncio
async def test_accept_call_timeout():
    from src.telephony.protocols import CallResources, TransportError
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    t._twilio_client.calls = MagicMock()
    t._accept_timeout = 0.1

    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    with pytest.raises(TransportError):
        await t.accept_call("call-001", resources, metadata={"call_sid": call_sid})


@pytest.mark.asyncio
async def test_accept_call_stores_call_sid_map():
    """After accepting, call_id -> call_sid mapping should be stored."""
    from src.telephony.protocols import CallResources
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    t._twilio_client.calls = MagicMock()

    call_sid = "CA_map_test"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    ws = MagicMock()
    bridge_done = asyncio.Event()

    async def resolve_later():
        await asyncio.sleep(0.05)
        fut.set_result((ws, "MZ_map", bridge_done))

    asyncio.create_task(resolve_later())

    with patch("src.telephony.transports.twilio.transport.TwilioCallBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge

        await t.accept_call("call-map", resources, metadata={"call_sid": call_sid})

    assert t._call_sid_map["call-map"] == call_sid


# ---------------------------------------------------------------------------
# place_call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_place_call_creates_outbound():
    """place_call should create a Twilio call and wait for the WS rendezvous."""
    from src.telephony.protocols import CallResources
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    mock_twilio_call = MagicMock()
    mock_twilio_call.sid = "CA_outbound_123"
    t._twilio_client = MagicMock()
    t._twilio_client.calls.create.return_value = mock_twilio_call

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    ws = MagicMock()
    bridge_done = asyncio.Event()

    async def resolve_later():
        await asyncio.sleep(0.05)
        # The future is created inside place_call, so grab it
        while "CA_outbound_123" not in t._pending:
            await asyncio.sleep(0.01)
        t._pending["CA_outbound_123"].set_result((ws, "MZ_out", bridge_done))

    asyncio.create_task(resolve_later())

    with patch("src.telephony.transports.twilio.transport.TwilioCallBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge

        bridge = await t.place_call("+15559999999", "call-out-1", resources)

    assert bridge is mock_bridge
    t._twilio_client.calls.create.assert_called_once()
    assert t._call_sid_map["call-out-1"] == "CA_outbound_123"


# ---------------------------------------------------------------------------
# place_call_initiate (non-blocking outbound)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_place_call_initiate_fast_path_returns_immediately():
    """place_call_initiate creates the Twilio call, registers the rendezvous
    Future + maps, and returns (call_sid, bridge_future) WITHOUT waiting for the
    stream. The bridge future is still pending; resolving the stream future later
    completes it with a TwilioCallBridge."""
    from src.telephony.protocols import CallResources
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    mock_twilio_call = MagicMock()
    mock_twilio_call.sid = "CA_initiate_123"
    t._twilio_client = MagicMock()
    t._twilio_client.calls.create.return_value = mock_twilio_call

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    with patch("src.telephony.transports.twilio.transport.TwilioCallBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge

        call_sid, bridge_fut = await t.place_call_initiate("+15559999999", "call-init-1", resources)

        # Fast path: REST call placed, maps + pending future registered, returned now.
        assert call_sid == "CA_initiate_123"
        t._twilio_client.calls.create.assert_called_once()
        assert t._call_sid_map["call-init-1"] == "CA_initiate_123"
        assert t._sid_to_call_id["CA_initiate_123"] == "call-init-1"
        assert "CA_initiate_123" in t._pending
        assert isinstance(bridge_fut, asyncio.Future)
        assert not bridge_fut.done()  # background task still awaiting the stream

        # Resolve the stream rendezvous -> background task builds the bridge.
        ws = MagicMock()
        bridge_done = asyncio.Event()
        t._pending["CA_initiate_123"].set_result((ws, "MZ_init", bridge_done))
        result_bridge = await asyncio.wait_for(bridge_fut, timeout=2.0)

    assert result_bridge is mock_bridge


@pytest.mark.asyncio
async def test_place_call_initiate_requires_client():
    """No Twilio client -> TransportError before any call is created."""
    from src.telephony.protocols import CallResources, TransportError
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = None

    resources = MagicMock(spec=CallResources)
    with pytest.raises(TransportError, match="not initialized"):
        await t.place_call_initiate("+15559999999", "call-x", resources)


# ---------------------------------------------------------------------------
# hang_up
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hang_up_calls_twilio_api():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    mock_call = MagicMock()
    mock_call.update = MagicMock()
    t._twilio_client.calls.return_value = mock_call
    t._call_sid_map = {"call-001": "CA1234567890"}

    await t.hang_up("call-001")

    t._twilio_client.calls.assert_called_with("CA1234567890")
    mock_call.update.assert_called_with(status="completed")


@pytest.mark.asyncio
async def test_hang_up_unknown_call_id_is_noop():
    """Hanging up an unknown call_id should not raise."""
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()

    await t.hang_up("call-nonexistent")
    # Should not have called the Twilio API
    t._twilio_client.calls.assert_not_called()


# ---------------------------------------------------------------------------
# Status callback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_callback_cleans_orphaned_future():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    # "completed" during dial phase (Future still pending — stream never
    # connected) DOES cancel the Future so _complete_outbound_pipeline can
    # unblock and transition the card to no_answer instead of hanging 30s.
    await t._handle_status_callback(call_sid, "completed")
    assert call_sid not in t._pending
    assert fut.cancelled()

    # Re-seed and verify terminal failure states also cancel.
    fut2 = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut2
    await t._handle_status_callback(call_sid, "failed")
    assert call_sid not in t._pending
    assert fut2.cancelled()


@pytest.mark.asyncio
async def test_status_callback_fires_on_call_ended():
    """Completed status with a mapped call_id fires on_call_ended."""
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t.on_call_ended = AsyncMock()
    t._call_sid_map["call-ended-1"] = "CA_ended"
    # Reverse map for lookup
    t._sid_to_call_id = {"CA_ended": "call-ended-1"}

    await t._handle_status_callback("CA_ended", "completed")

    await asyncio.sleep(0.05)
    t.on_call_ended.assert_awaited_once()


@pytest.mark.asyncio
async def test_status_callback_unknown_sid_is_noop():
    """Status callback for an unknown call_sid should not raise."""
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    await t._handle_status_callback("CA_unknown", "completed")


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_marks_available():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    assert not t.is_available
    await t.start()
    assert t.is_available
    await t.stop()


@pytest.mark.asyncio
async def test_stop_cancels_pending_futures():
    from src.telephony.transports.twilio.transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    await t.start()

    fut = asyncio.get_event_loop().create_future()
    t._pending["CA_pending"] = fut

    await t.stop()

    assert fut.cancelled()
    assert len(t._pending) == 0


# ---------------------------------------------------------------------------
# CallManager integration — transport routing characterization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_call_manager_routes_to_registered_transport_by_name():
    """Characterization: register_transport + place_call(transport_name=X) routes
    to the transport whose .name == X. This is the observable behavior the
    transport-registry refactor must preserve.
    """
    from src.telephony.call_manager import CallManager

    # Minimal MagicMock phone config (matches pattern in tests/test_call_manager.py;
    # load_settings() returns AppConfig with phone=None when no YAML is loaded).
    phone_cfg = MagicMock()
    phone_cfg.max_concurrent_calls = 2
    phone_cfg.default_outbound_transport = "fake-xport"
    phone_cfg.recording_enabled = False
    phone_cfg.recording_dir = "/tmp/test-recordings"
    phone_cfg.max_call_duration_s = 900
    phone_cfg.idle_timeout_s = 60
    phone_cfg.loop_detection_window = 6

    # app_config=None puts CallManager in test mode — _build_pipeline_for_call
    # returns early without wiring providers/orchestrator.
    mgr = CallManager(phone_cfg)

    class FakeBridge:
        is_healthy = True
        on_disconnect = None

        async def start(self, capture_enabled=False):
            pass

        async def stop(self):
            pass

        def enable_capture(self):
            pass

        async def subscribe_monitor(self):
            return asyncio.Queue()

        async def unsubscribe_monitor(self, q):
            pass

    class FakeTransport:
        name = "fake-xport"
        on_incoming_call = None
        on_call_ended = None
        on_call_status = None
        is_available = True

        def __init__(self):
            self.placed_numbers: list[str] = []

        async def start(self):
            pass

        async def stop(self):
            pass

        async def accept_call(self, call_id, resources, metadata=None):
            return FakeBridge()

        async def place_call(self, number, call_id, resources):
            self.placed_numbers.append(number)
            return FakeBridge()

    fake = FakeTransport()
    mgr.register_transport(fake)

    # (a) register_transport stores under transport.name
    assert "fake-xport" in mgr._transports
    assert mgr._transports["fake-xport"] is fake

    # (b) place_call(transport_name=X) routes to the transport with .name == X
    call_id = await mgr.place_call("+15555551212", transport_name="fake-xport")
    assert isinstance(call_id, str) and call_id
    assert fake.placed_numbers == ["+15555551212"]

    # Cleanup to avoid leaked asyncio resources.
    await mgr.shutdown() if hasattr(mgr, "shutdown") else None


# ---------------------------------------------------------------------------
# Config wiring — the transport must hand bridges the full PhoneConfig
# ---------------------------------------------------------------------------


def test_twilio_transport_config_has_no_comfort_field():
    """Documents the trap behind the comfort-noise regression: comfort_* live on
    PhoneConfig, NOT on the twilio sub-config. If the bridge is given the twilio
    sub-config, ``getattr(cfg, "comfort_noise", True)`` falls through to the
    True default and comfort noise can never be turned off from settings.yaml."""
    from src.config import TwilioTransportConfig

    assert not hasattr(TwilioTransportConfig(), "comfort_noise")
    assert not hasattr(TwilioTransportConfig(), "comfort_noise_level")


def test_transport_hands_bridge_the_phone_config():
    """Regression (audio static after every AI utterance): the transport must
    expose the full PhoneConfig to each per-call bridge so phone-level knobs
    (comfort_noise, mute_capture_during_playback, …) actually take effect.

    The bug: ``__main__`` built the transport with ``config.phone.twilio`` (a
    TwilioTransportConfig with no comfort_noise field), which the bridge then
    read via ``getattr(..., True)`` — so ``phone.comfort_noise: false`` in YAML
    was silently ignored and comfort noise streamed at the default 0.004."""
    from src.config import PhoneConfig, TwilioTransportConfig
    from src.telephony.transports.twilio.transport import TwilioTransport

    phone = PhoneConfig(
        comfort_noise=False,
        comfort_noise_level=0.0,
        twilio=TwilioTransportConfig(
            account_sid="ACtest", auth_token="tok", phone_number="+15551234567"
        ),
    )
    t = TwilioTransport(phone)

    # Bridge-facing view carries phone-level settings…
    assert t._phone is phone
    assert t._phone.comfort_noise is False
    # …and the transport still resolves Twilio creds from its own view.
    assert t._config.account_sid == "ACtest"
    assert t._config.phone_number == "+15551234567"


def test_transport_tolerates_bare_twilio_config():
    """Back-compat: a transport constructed from a bare TwilioTransportConfig
    (older callers / mocks) must still resolve creds without raising."""
    from src.config import TwilioTransportConfig
    from src.telephony.transports.twilio.transport import TwilioTransport

    tc = TwilioTransportConfig(account_sid="ACx", auth_token="t", phone_number="+1")
    t = TwilioTransport(tc)
    assert t._config.account_sid == "ACx"
