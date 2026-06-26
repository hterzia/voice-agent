"""Anthropic Claude client matching VLLMClient interface."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator


def _extract_system_and_messages(
    messages: list[dict[str, str]],
) -> tuple[str, list[dict[str, str]]]:
    """Split a chat-style message list into Anthropic's request shape.

    Anthropic's Messages API takes the system prompt as a top-level
    ``system`` string and only ``user``/``assistant`` turns in
    ``messages``. This collects every ``system`` message (joined with
    blank lines, in order) and returns the remaining turns unchanged.

    Returns ``(system, conversation_messages)``.
    """
    system_parts = []
    conv_messages = []
    for m in messages:
        if m["role"] == "system":
            system_parts.append(m["content"])
        else:
            conv_messages.append(m)
    return "\n\n".join(system_parts), conv_messages


class AnthropicClient:
    """Async streaming client for Anthropic's Claude API.

    Matches VLLMClient interface so the pipeline can swap providers.
    """

    def __init__(self, base_url: str, model: str) -> None:
        # base_url unused — Anthropic uses its own endpoint
        self._model = model
        self._active_stream = None
        self._timings: dict = {}
        try:
            import anthropic

            self._client = anthropic.AsyncAnthropic()
        except ImportError:
            raise RuntimeError("anthropic package not installed") from None

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
        stop: list[str] | None = None,
        repetition_penalty: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
    ) -> AsyncIterator[str]:
        """Stream chat completion tokens from Anthropic."""
        t_start = time.monotonic()
        t_first_token = None
        token_count = 0

        # Anthropic needs system messages separated from conversation
        system, conv_messages = _extract_system_and_messages(messages)

        # Build request kwargs (Anthropic supports top_p and stop_sequences)
        kwargs = {
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": conv_messages,
        }
        if top_p is not None:
            kwargs["top_p"] = top_p
        if stop:
            kwargs["stop_sequences"] = stop

        try:
            async with self._client.messages.stream(**kwargs) as stream:
                self._active_stream = stream
                async for text_chunk in stream.text_stream:
                    token_count += 1
                    if t_first_token is None:
                        t_first_token = time.monotonic()
                    yield text_chunk
        finally:
            self._active_stream = None
            t_end = time.monotonic()
            gen_s = (t_end - t_first_token) if t_first_token else None
            self._timings = {
                "total_s": t_end - t_start,
                "first_token_s": (t_first_token - t_start) if t_first_token else None,
                "generation_s": gen_s,
                "tokens": token_count,
                "tokens_per_sec": (token_count / gen_s) if gen_s and gen_s > 0 else None,
            }

    def get_timings(self) -> dict:
        return self._timings

    async def cancel(self) -> None:
        """Streaming cancels automatically when the async context exits."""
        self._active_stream = None

    async def close(self) -> None:
        await self._client.close()


# Self-register with the factory
from src.llm.factory import register_llm  # noqa: E402

register_llm("anthropic", AnthropicClient)
