"""Shared audio monitor subscriber system for bridge implementations.

Provides subscribe/unsubscribe/notify for operator console audio streams.
TwilioCallBridge (and any future CallBridge) uses this mixin.
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np

log = logging.getLogger(__name__)

# Audio type bytes for operator monitoring
AUDIO_TYPE_CALLER = 0x01  # caller capture (16kHz)
AUDIO_TYPE_AI = 0x02  # AI playback (24kHz)


class AudioMonitorMixin:
    """Mixin providing monitor subscriber system for audio bridges.

    Operator WebSocket clients subscribe to receive real-time audio
    from both the caller and the AI as (type_byte, pcm_ndarray) tuples.
    """

    def _init_monitor(self) -> None:
        """Call from __init__ to set up monitor state."""
        self._monitor_lock = asyncio.Lock()
        self._monitor_subscribers: list[asyncio.Queue] = []

    async def subscribe_monitor(self) -> asyncio.Queue:
        """Add a monitor subscriber. Returns a queue receiving
        (type_byte, pcm_ndarray) tuples."""
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        async with self._monitor_lock:
            self._monitor_subscribers.append(q)
        log.info("Monitor subscriber added (total=%d)", len(self._monitor_subscribers))
        return q

    async def unsubscribe_monitor(self, q: asyncio.Queue) -> None:
        """Remove a monitor subscriber."""
        async with self._monitor_lock:
            try:
                self._monitor_subscribers.remove(q)
            except ValueError:
                pass
        log.info("Monitor subscriber removed (total=%d)", len(self._monitor_subscribers))

    def _notify_monitors(self, type_byte: int, pcm: np.ndarray) -> None:
        """Push audio to all monitor subscribers (non-blocking, drops on full)."""
        for q in self._monitor_subscribers:
            try:
                q.put_nowait((type_byte, pcm))
            except asyncio.QueueFull:
                pass  # drop rather than block
