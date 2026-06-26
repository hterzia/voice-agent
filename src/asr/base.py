from typing import Protocol

import numpy as np


class ASRProvider(Protocol):
    async def start_stream(self) -> None:
        """Initialize streaming state (caches, buffers)."""
        ...

    async def feed_audio(self, chunk: np.ndarray) -> str | None:
        """Feed audio chunk. Returns partial transcript or None."""
        ...

    async def finalize(self) -> str:
        """End of speech — return final transcript and reset."""
        ...

    def sample_rate(self) -> int:
        """Expected input sample rate."""
        ...

    def get_timings(self) -> dict:
        """Return timing breakdown from the last finalize call."""
        ...

    async def close(self) -> None:
        """Release underlying resources."""
        ...
