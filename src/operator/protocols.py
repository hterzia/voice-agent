"""CallRegistry protocol — what the operator console consumes.

The operator router holds a reference to anything satisfying this protocol,
so in principle it could be backed by a CallManager (today) or something
else entirely (tomorrow). The operator package knows nothing about Twilio,
ADB, CallManager internals, or the pipeline.
"""

from __future__ import annotations

from typing import Protocol


class CallRegistry(Protocol):
    # --- Call list / state access ---

    def list_calls(self) -> list[dict]:
        """Return call summaries for the /calls endpoint."""
        ...

    def get_call(self, call_id: str) -> object | None:
        """Return the ActiveCall-like object, or None."""
        ...

    def first_call_id(self) -> str | None:
        """Return the id of the first active call, or None.

        Used by the backward-compat /operator/* endpoints that act on the
        "current" call without requiring an explicit call_id.
        """
        ...

    # --- WebSocket broadcaster for /ws/calls ---

    def get_list_broadcaster(self) -> object:
        """Return the CallListBroadcaster — has .add(ws), .discard(ws)."""
        ...

    # --- Operator actions ---

    async def hangup(self, call_id: str) -> bool: ...
    async def takeover(self, call_id: str) -> bool: ...
    async def handback(self, call_id: str, context: str = "") -> bool: ...
    async def whisper(self, call_id: str, text: str) -> bool: ...
    async def inject(self, call_id: str, text: str) -> bool: ...
    async def steer(self, call_id: str, text: str, mode: str = "add") -> bool: ...
