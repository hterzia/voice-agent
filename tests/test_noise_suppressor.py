"""Tests for the RNNoise noise suppressor wrapper."""

import numpy as np

from src.preprocessing.rnnoise import RNNOISE_AVAILABLE, NoiseSuppressor


def test_available_matches_import():
    """available property reflects whether rnnoise-python was imported."""
    ns = NoiseSuppressor()
    assert ns.available == RNNOISE_AVAILABLE


def test_passthrough_when_unavailable():
    """When rnnoise is not installed, process() returns input unchanged."""
    ns = NoiseSuppressor()
    if not ns.available:
        audio = np.random.randn(480).astype(np.float32)
        result = ns.process(audio)
        assert np.array_equal(result, audio)


def test_process_preserves_dtype():
    """Output is float32 regardless of backend."""
    ns = NoiseSuppressor()
    audio = np.random.randn(480).astype(np.float32)
    result = ns.process(audio)
    assert result.dtype == np.float32


def test_process_various_sizes():
    """process() works on common frame sizes without crashing."""
    ns = NoiseSuppressor()
    for size in [160, 320, 480, 960]:
        audio = np.random.randn(size).astype(np.float32) * 0.1
        result = ns.process(audio)
        assert len(result) == size
