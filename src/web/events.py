"""WebSocket event broadcaster that relays pipeline events to connected clients."""

from __future__ import annotations

import logging

from fastapi import WebSocket

from src.pipeline.hooks import PipelineHooks

log = logging.getLogger(__name__)


class WebEventBroadcaster(PipelineHooks):
    """Broadcasts pipeline events to connected WebSocket clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._last_state: str | None = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)
        log.info("WebSocket client connected (%d total)", len(self._clients))
        # Send current state so new clients don't show DISCONNECTED
        if self._last_state:
            await ws.send_json({"type": "state", "value": self._last_state})

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)
        log.info("WebSocket client disconnected (%d remaining)", len(self._clients))

    async def _broadcast(self, message: dict) -> None:
        dead: set[WebSocket] = set()
        for ws in list(self._clients):  # snapshot to avoid set-changed-during-iteration
            try:
                await ws.send_json(message)
            except Exception:
                dead.add(ws)
        self._clients -= dead

    async def on_state_change(self, state: str) -> None:
        self._last_state = state
        await self._broadcast({"type": "state", "value": state})

    async def on_transcript(self, role: str, text: str) -> None:
        await self._broadcast({"type": "transcript", "role": role, "text": text})

    async def on_latency(self, report: dict) -> None:
        await self._broadcast({"type": "latency", "data": report})

    async def on_health(self, status: dict) -> None:
        await self._broadcast({"type": "health", **status})

    async def on_vad_level(self, probability: float) -> None:
        await self._broadcast({"type": "vad_level", "value": probability})
