"""Tests for the telephony transport registry."""

from __future__ import annotations

import pytest


def test_register_and_get_transport():
    from src.telephony.transports import get_transport, register_transport

    class FakeTransport:
        def __init__(self, config):
            self.config = config

    register_transport("fake-xport", lambda cfg: FakeTransport(cfg))
    t = get_transport("fake-xport", {"dummy": True})
    assert isinstance(t, FakeTransport)
    assert t.config == {"dummy": True}


def test_unknown_transport_raises():
    from src.telephony.transports import get_transport

    with pytest.raises(KeyError, match="no-such-transport"):
        get_transport("no-such-transport", {})


def test_register_transport_overrides_prior():
    from src.telephony.transports import get_transport, register_transport

    class OldImpl:
        def __init__(self, config):
            pass

    class NewImpl:
        def __init__(self, config):
            pass

    register_transport("overridden", lambda cfg: OldImpl(cfg))
    register_transport("overridden", lambda cfg: NewImpl(cfg))
    t = get_transport("overridden", {})
    assert isinstance(t, NewImpl)


def test_importing_twilio_registers_it():
    """Importing the twilio transport module self-registers it in the registry."""
    pytest.importorskip("torch", reason="requires the 'phone' extra")
    from src.telephony.transports import _REGISTRY

    _REGISTRY.pop("twilio", None)
    import importlib

    import src.telephony.transports.twilio.transport as _twilio

    importlib.reload(_twilio)

    assert "twilio" in _REGISTRY
