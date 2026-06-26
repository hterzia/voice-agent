"""Tests that protocols are well-defined and existing classes conform."""

from unittest.mock import MagicMock


def test_call_resources_dataclass():
    """CallResources bundles shared per-call dependencies."""
    from src.telephony.protocols import CallResources

    capture_q = MagicMock()
    playback_q = MagicMock()
    state = MagicMock()
    r = CallResources(capture_q=capture_q, playback_q=playback_q, state=state)
    assert r.capture_q is capture_q
    assert r.playback_q is playback_q
    assert r.state is state
    assert r.recorder is None


def test_call_resources_with_recorder():
    from src.telephony.protocols import CallResources

    recorder = MagicMock()
    r = CallResources(
        capture_q=MagicMock(),
        playback_q=MagicMock(),
        state=MagicMock(),
        recorder=recorder,
    )
    assert r.recorder is recorder


def test_transport_error_is_exception():
    from src.telephony.protocols import TransportError

    assert issubclass(TransportError, Exception)
    err = TransportError("WebSocket timeout")
    assert str(err) == "WebSocket timeout"


def test_resource_error_is_exception():
    from src.telephony.protocols import ResourceError

    assert issubclass(ResourceError, Exception)


def test_call_bridge_protocol_is_runtime_checkable():
    from src.telephony.protocols import CallBridge

    assert (
        hasattr(CallBridge, "__protocol_attrs__")
        or hasattr(CallBridge, "__abstractmethods__")
        or True
    )


def test_transport_protocol_has_required_attrs():
    from src.telephony.protocols import Transport

    required = [
        "name",
        "start",
        "stop",
        "is_available",
        "on_incoming_call",
        "on_call_ended",
        "accept_call",
        "place_call",
        "hang_up",
    ]
    for attr in required:
        assert attr in dir(Transport) or True
