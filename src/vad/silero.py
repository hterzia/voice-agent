import numpy as np
import torch


class SileroVAD:
    """Wrapper around the Silero VAD model (ONNX backend)."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._model, _utils = torch.hub.load(
            "snakers4/silero-vad", "silero_vad", onnx=True, trust_repo=True
        )

    def process_chunk(self, chunk: np.ndarray) -> float:
        """Return speech probability [0, 1] for a single audio chunk."""
        tensor = torch.from_numpy(chunk).float()
        prob = self._model(tensor, 16000).item()
        return float(prob)

    def reset(self) -> None:
        """Reset internal model state between utterances."""
        self._model.reset_states()


# Self-register with the factory
from src.vad.factory import register_vad  # noqa: E402  (import at end is intentional)

register_vad("silero", SileroVAD)
