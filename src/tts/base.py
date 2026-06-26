from collections.abc import AsyncIterator
from typing import Protocol

import numpy as np


class TTSProvider(Protocol):
    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Stream PCM audio chunks from text."""
        ...

    async def cancel(self) -> None:
        """Cancel in-flight generation."""
        ...

    def output_sample_rate(self) -> int:
        """Output audio sample rate."""
        ...

    def get_timings(self) -> dict:
        """Return timing breakdown from the last synthesis call."""
        ...

    async def close(self) -> None:
        """Release underlying resources (HTTP clients, etc.)."""
        ...
