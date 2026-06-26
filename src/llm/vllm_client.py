from __future__ import annotations

import time
from collections.abc import AsyncIterator

import httpx

from src.common.streaming import CancellableStreamMixin, iter_sse_chunks

# Connect/write timeout (seconds) for the vLLM HTTP client. ``read`` is left
# unbounded so long-running streamed completions are not cut off mid-stream.
_DEFAULT_TIMEOUT_S = 30.0


class VLLMClient(CancellableStreamMixin):
    """Async streaming client for a vLLM-compatible OpenAI-style API."""

    def __init__(self, base_url: str, model: str, timeout_s: float = _DEFAULT_TIMEOUT_S) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, read=None))
        self._active_response: httpx.Response | None = None
        self._timings: dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
        stop: list[str] | None = None,
        repetition_penalty: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream chat completion tokens from the vLLM server.

        Yields content-delta strings as they arrive over SSE.

        After iteration completes, call :meth:`get_timings` to retrieve
        detailed timing information.
        """
        t_start = time.monotonic()

        # Per-stream accumulators updated in-place by ``_stream_tokens`` so the
        # timing dict can be assembled here once the stream is fully consumed.
        acc: dict = {
            "t_first_token": None,
            "token_count": 0,
            # Usage / finish-reason captured from the stream (None if absent).
            "prompt_tokens": None,
            "completion_tokens": None,
            "cached_tokens": None,
            "finish_reason": None,
        }

        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if stop:
            payload["stop"] = stop
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if top_p is not None:
            payload["top_p"] = top_p
        if frequency_penalty is not None:
            payload["frequency_penalty"] = frequency_penalty

        req = self._client.build_request(
            "POST",
            f"{self._base_url}/v1/chat/completions",
            json=payload,
        )
        response = await self._client.send(req, stream=True)
        self._active_response = response
        try:
            response.raise_for_status()
            async for content in self._stream_tokens(response, acc):
                yield content
        finally:
            t_end = time.monotonic()
            await response.aclose()
            self._active_response = None

            t_first_token = acc["t_first_token"]
            token_count = acc["token_count"]
            total_s = t_end - t_start
            gen_s = (t_end - t_first_token) if t_first_token else None
            self._timings = {
                "total_s": total_s,
                "first_token_s": (t_first_token - t_start) if t_first_token else None,
                "generation_s": gen_s,
                "tokens": token_count,
                "tokens_per_sec": (token_count / gen_s) if gen_s and gen_s > 0 else None,
                "prompt_tokens": acc["prompt_tokens"],
                "completion_tokens": acc["completion_tokens"],
                "cached_tokens": acc["cached_tokens"],
                "finish_reason": acc["finish_reason"],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
            }

    async def _stream_tokens(self, response: httpx.Response, acc: dict) -> AsyncIterator[str]:
        """Yield content-delta tokens from an open SSE *response*.

        Parses each SSE chunk, yields non-empty content deltas, and records
        stream-derived state into *acc* in place (first-token time, token
        count, usage tokens, finish reason) so the caller can assemble the
        timing dict after the stream completes. Behavior — yielded tokens,
        captured timings, and cancellation — is identical to inlining this
        loop in :meth:`chat_stream`.
        """
        async for chunk in iter_sse_chunks(response):
            # The usage chunk (stream_options.include_usage) has an empty
            # choices list — capture usage and keep going without miscounting.
            usage = chunk.get("usage")
            if usage:
                acc["prompt_tokens"] = usage.get("prompt_tokens")
                acc["completion_tokens"] = usage.get("completion_tokens")
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    acc["cached_tokens"] = details.get("cached_tokens")
                elif usage.get("cached_tokens") is not None:
                    acc["cached_tokens"] = usage.get("cached_tokens")

            choices = chunk.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                acc["finish_reason"] = choice.get("finish_reason")
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                acc["token_count"] += 1
                if acc["t_first_token"] is None:
                    acc["t_first_token"] = time.monotonic()
                yield content


# Self-register with the factory
from src.llm.factory import register_llm  # noqa: E402

register_llm("vllm", VLLMClient)
