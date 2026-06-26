"""Transport protocols for the multi-call phone system.

CallBridge: per-call audio channel (implemented by TwilioCallBridge)
Transport: telephony provider lifecycle (implemented by TwilioTransport)
CallResources: shared dependencies created by CallManager, passed to bridges
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import janus

    from src.state import AgentStateManager
    from src.telephony.recorder import CallRecorder


class TransportError(Exception):
    """Raised by Transport.accept_call/place_call on failure."""


class ResourceError(Exception):
    """Raised by CallManager when at capacity."""


@dataclass
class CallResources:
    """Dependencies created by CallManager, passed to Transport for bridge construction."""

    capture_q: janus.Queue
    playback_q: janus.Queue
    state: AgentStateManager
    recorder: CallRecorder | None = None


@runtime_checkable
class CallBridge(Protocol):
    """Per-call audio channel between telephony and pipeline."""

    on_disconnect: Callable[[str], Awaitable[None]] | None

    async def start(self, capture_enabled: bool = False) -> None: ...

    async def stop(self) -> None: ...

    def enable_capture(self) -> None: ...

    @property
    def is_healthy(self) -> bool: ...

    async def subscribe_monitor(self) -> asyncio.Queue: ...

    async def unsubscribe_monitor(self, q: asyncio.Queue) -> None: ...


class Transport(Protocol):
    """Telephony provider lifecycle manager."""

    name: str

    on_incoming_call: Callable[[str, str | None, dict], Awaitable[None]] | None
    on_call_ended: Callable[[str, str], Awaitable[None]] | None

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    @property
    def is_available(self) -> bool: ...

    async def accept_call(
        self,
        call_id: str,
        resources: CallResources,
        metadata: dict | None = None,
    ) -> CallBridge: ...

    async def place_call(
        self,
        number: str,
        call_id: str,
        resources: CallResources,
    ) -> CallBridge: ...

    async def hang_up(self, call_id: str) -> None: ...
