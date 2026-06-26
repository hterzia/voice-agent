"""Shared streaming utilities for vLLM-compatible SSE providers.

Provides:
- ``iter_sse_chunks``: Parse SSE lines into JSON chunks.
- ``CancellableStreamMixin``: Shared ``cancel()``/``close()`` for httpx-based
  streaming providers (VLLMClient, Qwen3TTS).
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx

log = logging.getLogger(__name__)


async def iter_sse_chunks(response: httpx.Response) -> AsyncIterator[dict]:
    """Yield parsed JSON chunks from an SSE (Server-Sent Events) stream.

    Handles the ``data: `` prefix and ``[DONE]`` terminator used by
    vLLM and OpenAI-compatible APIs.
    """
    async for line in response.aiter_lines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: ") :]
        if data.strip() == "[DONE]":
            break
        try:
            yield json.loads(data)
        except json.JSONDecodeError:
            continue


class CancellableStreamMixin:
    """Mixin for httpx-based streaming providers.

    Manages ``_active_response`` lifecycle and provides thread-safe
    ``cancel()`` and ``close()`` methods.

    Subclasses must set ``self._client`` (httpx.AsyncClient) and may
    set ``self._active_response`` during streaming.
    """

    _active_response: httpx.Response | None
    _client: httpx.AsyncClient
    _timings: dict

    def get_timings(self) -> dict:
        """Return detailed timing breakdown from the last streaming call."""
        return self._timings

    async def cancel(self) -> None:
        """Cancel the currently active streaming response, if any.

        Safe to call concurrently — guards against double-close.
        """
        resp = self._active_response
        if resp is not None:
            self._active_response = None
            try:
                await resp.aclose()
            except Exception:
                # Already closed by the generator's finally block — benign race.
                log.debug("cancel(): response already closed", exc_info=True)

    async def close(self) -> None:
        """Shut down the underlying httpx client."""
        await self._client.aclose()
