"""Automatic gain control for normalising input audio levels.

Tracks a smoothed per-chunk gain so quiet speech is boosted and loud
speech attenuated toward a target RMS, while limiting how aggressively
the gain can swing between chunks.
"""

import numpy as np

# Silence floor: chunks with RMS below this are passed through untouched
# to avoid amplifying near-silence into noise (also prevents divide-by-zero).
_RMS_EPSILON = 1e-8

# Bounds on the instantaneous per-chunk gain. Capping at 10x prevents
# blowing up near-silent frames; flooring at 0.1x prevents over-attenuating
# loud frames. The smoothed gain is a moving average of values in this range.
_MIN_GAIN = 0.1
_MAX_GAIN = 10.0


class AutomaticGainControl:
    def __init__(self, target_rms: float = 0.1, smoothing: float = 0.95) -> None:
        self.target_rms = target_rms
        self.smoothing = smoothing
        self._gain = 1.0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(chunk**2))
        if rms < _RMS_EPSILON:
            return chunk

        desired_gain = self.target_rms / rms
        desired_gain = np.clip(desired_gain, _MIN_GAIN, _MAX_GAIN)
        self._gain = self.smoothing * self._gain + (1 - self.smoothing) * desired_gain

        result = chunk * self._gain
        return np.clip(result, -1.0, 1.0).astype(np.float32)
