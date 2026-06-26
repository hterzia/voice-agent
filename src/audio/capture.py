"""Microphone capture via sounddevice InputStream."""

from __future__ import annotations

import logging

import janus
import numpy as np
import sounddevice as sd

from src.preprocessing.agc import AutomaticGainControl

log = logging.getLogger(__name__)


class AudioCapture:
    """Streams microphone audio into a janus queue as float32 chunks.

    Parameters
    ----------
    sample_rate : int
        Capture sample rate in Hz (default 16 000 for ASR/VAD).
    channels : int
        Number of input channels (1 = mono).
    chunk_samples : int
        Samples per callback frame (512 ~ 32 ms at 16 kHz).
    queue : janus.Queue | None
        Janus queue whose ``sync_q`` receives numpy chunks.
        When *None* the caller must set ``.queue`` before starting.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        channels: int = 1,
        chunk_samples: int = 512,
        queue: janus.Queue[np.ndarray] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_samples = chunk_samples
        self.queue = queue
        self._stream: sd.InputStream | None = None
        self._agc = AutomaticGainControl(target_rms=0.1, smoothing=0.95)

    # ------------------------------------------------------------------
    # sounddevice callback (called from a C-level audio thread)
    # ------------------------------------------------------------------
    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        _time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            log.warning("capture callback status: %s", status)
        if self.queue is None:
            return
        # Extract mono channel and copy — indata buffer is reused by portaudio.
        chunk = indata[:, 0].copy()
        # Normalize volume so quiet/loud speakers get consistent ASR input.
        chunk = self._agc.process(chunk)
        try:
            self.queue.sync_q.put_nowait(chunk)
        except janus.SyncQueueFull:
            pass  # drop oldest-policy is handled by bounded queue

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Open the microphone and begin streaming."""
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.chunk_samples,
            callback=self._callback,
        )
        self._stream.start()
        log.info(
            "AudioCapture started  rate=%d  channels=%d  blocksize=%d",
            self.sample_rate,
            self.channels,
            self.chunk_samples,
        )

    def stop(self) -> None:
        """Stop and close the audio stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            log.info("AudioCapture stopped")
