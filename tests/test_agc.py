import numpy as np

from src.preprocessing.agc import AutomaticGainControl


def test_quiet_signal_boosted():
    agc = AutomaticGainControl(target_rms=0.1)
    quiet = np.full(512, 0.01, dtype=np.float32)
    result = agc.process(quiet)
    assert np.abs(result).mean() > np.abs(quiet).mean()


def test_loud_signal_attenuated():
    agc = AutomaticGainControl(target_rms=0.1)
    loud = np.full(512, 0.8, dtype=np.float32)
    result = agc.process(loud)
    assert np.abs(result).mean() < np.abs(loud).mean()


def test_silence_stays_silent():
    agc = AutomaticGainControl(target_rms=0.1)
    silence = np.zeros(512, dtype=np.float32)
    result = agc.process(silence)
    assert np.allclose(result, 0.0)


def test_no_clipping():
    agc = AutomaticGainControl(target_rms=0.1)
    signal = np.random.randn(512).astype(np.float32) * 0.5
    result = agc.process(signal)
    assert np.all(np.abs(result) <= 1.0)
