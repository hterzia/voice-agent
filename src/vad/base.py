from typing import Protocol

import numpy as np


class VADProvider(Protocol):
    def process_chunk(self, chunk: np.ndarray) -> float:
        """Return speech probability [0, 1] for a single audio chunk."""
        ...

    def reset(self) -> None:
        """Reset internal state."""
        ...
