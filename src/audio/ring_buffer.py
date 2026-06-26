import threading
from collections import deque

import numpy as np


class RingBuffer:
    """Thread-safe ring buffer for fixed-size audio chunks.

    Uses ``collections.deque(maxlen=N)`` so the oldest chunk is
    silently dropped when the buffer is full.  Every public method
    is protected by a ``threading.Lock``.
    """

    def __init__(self, max_chunks: int) -> None:
        self._buf: deque[np.ndarray] = deque(maxlen=max_chunks)
        self._lock = threading.Lock()

    def push(self, chunk: np.ndarray) -> None:
        """Append a *copy* of *chunk* to the buffer."""
        with self._lock:
            self._buf.append(chunk.copy())

    def get_all(self) -> list[np.ndarray]:
        """Return a shallow list copy of all buffered chunks."""
        with self._lock:
            return list(self._buf)

    def clear(self) -> None:
        """Remove every chunk from the buffer."""
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)
