import logging

import numpy as np

log = logging.getLogger(__name__)

try:
    import rnnoise

    RNNOISE_AVAILABLE = True
    log.info("rnnoise-python available — noise suppression enabled")
except ImportError:
    RNNOISE_AVAILABLE = False
    log.info("rnnoise-python not installed — noise suppression disabled (passthrough)")


class NoiseSuppressor:
    """Wraps RNNoise for real-time noise suppression. Falls back to passthrough if unavailable."""

    def __init__(self) -> None:
        if RNNOISE_AVAILABLE:
            self._denoiser = rnnoise.RNNoise()
        else:
            self._denoiser = None

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Denoise audio chunk if RNNoise is available, otherwise return unchanged."""
        if self._denoiser is None:
            return chunk
        return self._denoiser.process_frame(chunk)

    @property
    def available(self) -> bool:
        """Whether RNNoise denoising is active."""
        return self._denoiser is not None
