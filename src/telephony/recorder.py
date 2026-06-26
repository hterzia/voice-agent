"""Call recorder — captures both sides of a phone call to WAV files.

Produces three files per call:
  - *_caller.wav   — what the remote party said (capture side)
  - *_ai.wav       — what the AI said (playback side)
  - *_mixed.wav    — both sides mixed into one track

All files are 16kHz mono PCM for consistent analysis.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from src.audio.codec import write_wav

log = logging.getLogger(__name__)


@dataclass
class RecordingResult:
    """Paths and metadata for a completed recording."""

    caller_path: str
    ai_path: str
    mixed_path: str
    duration_s: float
    direction: str
    timestamp: str


class CallRecorder:
    """Accumulates audio from both sides of a call and saves to WAV files.

    Thread-safe: feed methods are called from async loops but only append
    to lists (GIL-protected).
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        output_dir: str,
        direction: str,
        caller_id: str = "unknown",
    ) -> None:
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe_caller = caller_id.replace("+", "").replace(" ", "_")[:20]
        self._subdir = Path(output_dir) / f"{ts}_{direction}_{safe_caller}"

        self._capture_chunks: list[np.ndarray] = []
        self._playback_chunks: list[np.ndarray] = []

        # Track timing for alignment
        self._start_time: float | None = None
        self._capture_offsets: list[float] = []  # seconds from start
        self._playback_offsets: list[float] = []

        self._direction = direction
        self._caller_id = caller_id

    def start(self) -> None:
        """Mark recording start time."""
        self._start_time = time.monotonic()
        log.info("Recording started → %s", self._subdir)

    def feed_capture(self, chunk: np.ndarray) -> None:
        """Add a chunk of caller audio (16kHz float32)."""
        if self._start_time is None:
            return
        self._capture_offsets.append(time.monotonic() - self._start_time)
        self._capture_chunks.append(chunk.copy())

    def feed_playback(self, chunk: np.ndarray) -> None:
        """Add a chunk of AI audio (16kHz float32)."""
        if self._start_time is None:
            return
        self._playback_offsets.append(time.monotonic() - self._start_time)
        self._playback_chunks.append(chunk.copy())

    def save(self) -> RecordingResult | None:
        """Write all three WAV files. Returns paths or None if no audio."""
        if not self._capture_chunks and not self._playback_chunks:
            log.warning("No audio captured — skipping save")
            return None

        self._subdir.mkdir(parents=True, exist_ok=True)

        # Build time-aligned tracks using per-chunk offsets so that
        # silence during the other party's speech is preserved.
        caller_pcm = self._render_track(self._capture_chunks, self._capture_offsets)
        ai_pcm = self._render_track(self._playback_chunks, self._playback_offsets)

        # Save separate tracks
        caller_path = str(self._subdir / "caller.wav")
        ai_path = str(self._subdir / "ai.wav")
        mixed_path = str(self._subdir / "mixed.wav")

        self._write_wav(caller_path, caller_pcm)
        self._write_wav(ai_path, ai_pcm)

        # Mix: combine both time-aligned tracks
        max_len = max(len(caller_pcm), len(ai_pcm))
        mixed = np.zeros(max_len, dtype=np.float32)
        mixed[: len(caller_pcm)] += caller_pcm
        mixed[: len(ai_pcm)] += ai_pcm
        mixed = np.clip(mixed, -1.0, 1.0)
        self._write_wav(mixed_path, mixed)

        duration = max_len / self.SAMPLE_RATE
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        result = RecordingResult(
            caller_path=caller_path,
            ai_path=ai_path,
            mixed_path=mixed_path,
            duration_s=duration,
            direction=self._direction,
            timestamp=ts,
        )
        log.info(
            "Recording saved: %.1fs — %s",
            duration,
            self._subdir,
        )
        return result

    def _render_track(
        self,
        chunks: list[np.ndarray],
        offsets: list[float],
    ) -> np.ndarray:
        """Place each chunk at its recorded offset, filling gaps with silence."""
        if not chunks:
            return np.array([], dtype=np.float32)

        # Compute total length from last chunk's end position
        last_offset = offsets[-1]
        last_end = int(last_offset * self.SAMPLE_RATE) + len(chunks[-1])
        buf = np.zeros(last_end, dtype=np.float32)

        for chunk, offset in zip(chunks, offsets, strict=False):
            start = int(offset * self.SAMPLE_RATE)
            end = start + len(chunk)
            if end > len(buf):
                # Extend if rounding pushes past the end
                buf = np.concatenate([buf, np.zeros(end - len(buf), dtype=np.float32)])
            buf[start:end] += chunk

        return buf

    @staticmethod
    def _write_wav(path: str, pcm: np.ndarray) -> None:
        """Write float32 PCM to 16-bit WAV."""
        if len(pcm) == 0:
            # Write a minimal silent WAV (100ms)
            pcm = np.zeros(1600, dtype=np.float32)
        write_wav(path, pcm, CallRecorder.SAMPLE_RATE)
