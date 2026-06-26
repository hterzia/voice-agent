import numpy as np
import pytest

pytest.importorskip("torch", reason="requires the 'phone' extra")
from src.vad.silero import SileroVAD


@pytest.fixture(scope="module")
def vad():
    """Shared SileroVAD instance (model download is expensive)."""
    return SileroVAD(threshold=0.5)


def test_silence_returns_low_probability(vad: SileroVAD):
    silence = np.zeros(512, dtype=np.float32)
    prob = vad.process_chunk(silence)
    assert prob <= 0.3, f"Expected silence prob <= 0.3, got {prob}"


def test_returns_float(vad: SileroVAD):
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(512).astype(np.float32)
    prob = vad.process_chunk(noise)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0, f"Probability {prob} out of [0, 1] range"


def test_reset_does_not_crash(vad: SileroVAD):
    chunk = np.zeros(512, dtype=np.float32)
    vad.process_chunk(chunk)
    vad.reset()
    prob = vad.process_chunk(chunk)
    assert isinstance(prob, float)
