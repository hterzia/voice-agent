"""Speaker playback via sounddevice OutputStream."""

from __future__ import annotations

import logging
import threading

import janus
import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)


class AudioPlayback:
    """Drains a janus queue and plays audio through the default output device.

    Parameters
    ----------
    sample_rate : int
        Playback sample rate in Hz (default 24 000 to match the TTS output rate).
    channels : int
        Number of output channels (1 = mono).
    queue : janus.Queue | None
        Janus queue whose ``sync_q`` supplies float32 numpy chunks.
        When *None* the caller must set ``.queue`` before starting.
    stop_event : threading.Event | None
        When set, the callback outputs silence (used for barge-in).
    """

    def __init__(
        self,
        sample_rate: int = 24_000,
        channels: int = 1,
        queue: janus.Queue[np.ndarray] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.queue = queue
        self.stop_event = stop_event
        self._stream: sd.OutputStream | None = None

    # ------------------------------------------------------------------
    # sounddevice callback (called from a C-level audio thread)
    # ------------------------------------------------------------------
    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            log.warning("playback callback status: %s", status)

        # Barge-in: when stop_event is set, output silence.
        if self.stop_event is not None and self.stop_event.is_set():
            outdata[:] = 0.0
            return

        if self.queue is None:
            outdata[:] = 0.0
            return

        try:
            chunk = self.queue.sync_q.get_nowait()
            # Fill the output buffer.  If chunk is shorter than the
            # frame, pad the remainder with zeros; if longer, truncate.
            n = min(len(chunk), frames)
            outdata[:n, 0] = chunk[:n]
            if n < frames:
                outdata[n:, 0] = 0.0
        except Exception:
            # Queue empty or any other error — output silence.
            outdata[:] = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Open the speaker and begin playback."""
        blocksize = 2400  # 100 ms at 24 kHz
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=blocksize,
            callback=self._callback,
        )
        self._stream.start()
        log.info(
            "AudioPlayback started  rate=%d  channels=%d  blocksize=%d",
            self.sample_rate,
            self.channels,
            blocksize,
        )

    def stop(self) -> None:
        """Stop and close the audio stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            log.info("AudioPlayback stopped")
