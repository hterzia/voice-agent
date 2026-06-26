from collections.abc import AsyncIterator
from typing import Protocol


class LLMProvider(Protocol):
    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> AsyncIterator[str]:
        """Stream response tokens."""
        ...

    async def cancel(self) -> None:
        """Cancel in-flight generation."""
        ...

    def get_timings(self) -> dict:
        """Return timing breakdown from the last chat_stream call."""
        ...

    async def close(self) -> None:
        """Release underlying resources."""
        ...
