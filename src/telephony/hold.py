"""Hold audio providers for playing audio to callers during model loading."""

from __future__ import annotations

import asyncio
import logging
import wave
from collections.abc import AsyncIterator
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class HoldAudioProvider(Protocol):
    """Protocol for hold audio sources."""

    async def stream(self) -> AsyncIterator[np.ndarray]:
        """Yield 24kHz float32 PCM chunks. Loops until cancelled."""
        ...


class SilenceHoldAudio:
    """Outputs silence. Useful for testing."""

    async def stream(self) -> AsyncIterator[np.ndarray]:
        while True:
            yield np.zeros(2400, dtype=np.float32)  # 100ms at 24kHz
            await asyncio.sleep(0.1)


class WavFileHoldAudio:
    """Plays a WAV file on loop."""

    def __init__(self, path: str = "assets/hold.wav", chunk_ms: int = 100) -> None:
        self._path = path
        self._chunk_samples = int(24000 * chunk_ms / 1000)
        self._audio: np.ndarray | None = None

    def _load(self) -> None:
        """Load and resample the WAV file to 24kHz float32."""
        with wave.open(self._path, "r") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            from src.audio.codec import int16_to_float32

            pcm = int16_to_float32(np.frombuffer(raw, dtype=np.int16))

        # Simple resample if needed (linear interpolation)
        if sr != 24000:
            duration = len(pcm) / sr
            new_len = int(duration * 24000)
            x_old = np.linspace(0, 1, len(pcm))
            x_new = np.linspace(0, 1, new_len)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)

        self._audio = pcm

    async def stream(self) -> AsyncIterator[np.ndarray]:
        if self._audio is None:
            self._load()

        while True:
            for i in range(0, len(self._audio), self._chunk_samples):
                chunk = self._audio[i : i + self._chunk_samples]
                if len(chunk) < self._chunk_samples:
                    # Pad last chunk with silence
                    chunk = np.pad(chunk, (0, self._chunk_samples - len(chunk)))
                yield chunk.astype(np.float32)
                await asyncio.sleep(self._chunk_samples / 24000)
