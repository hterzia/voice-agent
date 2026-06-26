"""Telephony transport registry.

A transport is a telephony provider implementation (Twilio, SIP, WhatsApp, etc.)
that satisfies the `Transport` protocol defined in `src.telephony.protocols`.

Adding a new transport:
  1. Implement a class satisfying the Transport protocol.
  2. Call `register_transport("name", lambda phone_cfg: YourTransport(phone_cfg))`
     at the bottom of the implementation module.
  3. Set `phone.default_outbound_transport: "name"` in config/settings.yaml
     (or pass an explicit `transport_name=` to CallManager.place_call).

CallManager consults this module-level registry alongside its own
`register_transport(transport)` injection point — transports can self-register
at import time, or be injected externally, or both.
"""

from __future__ import annotations

from collections.abc import Callable

TransportFactory = Callable[[object], object]

_REGISTRY: dict[str, TransportFactory] = {}


def register_transport(name: str, factory: TransportFactory) -> None:
    """Register *factory* under *name*. Later registrations override earlier ones."""
    _REGISTRY[name] = factory


def get_transport(name: str, phone_config) -> object:
    """Build a Transport for *name* using *phone_config*.

    Raises:
        KeyError: if no transport is registered under that name.
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"No telephony transport registered for {name!r}. "
            f"Known transports: {sorted(_REGISTRY)}."
        )
    return _REGISTRY[name](phone_config)
