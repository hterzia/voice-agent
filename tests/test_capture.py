"""Tests for the AudioCapture class and its AGC integration."""

from unittest.mock import MagicMock

import numpy as np
import pytest

try:
    from src.audio.capture import AudioCapture

    HAS_PORTAUDIO = True
except OSError:
    HAS_PORTAUDIO = False

pytestmark = pytest.mark.skipif(not HAS_PORTAUDIO, reason="PortAudio not installed")


def test_has_agc():
    """AudioCapture creates an AGC instance on init."""
    cap = AudioCapture()
    assert hasattr(cap, "_agc")
    assert cap._agc is not None


def _make_status():
    """Create a falsy mock for sounddevice CallbackFlags."""
    return MagicMock(return_value=False, __bool__=lambda _: False)


def test_callback_applies_agc():
    """The capture callback normalizes audio volume via AGC."""
    mock_q = MagicMock()
    mock_q.sync_q.put_nowait = MagicMock()

    cap = AudioCapture(queue=mock_q)

    # Quiet 2D input (shape: (512, 1) as sounddevice provides).
    quiet = np.full((512, 1), 0.01, dtype=np.float32)
    cap._callback(quiet, 512, None, _make_status())

    assert mock_q.sync_q.put_nowait.called
    chunk = mock_q.sync_q.put_nowait.call_args[0][0]

    # AGC should have boosted the signal above the raw 0.01 level.
    assert np.abs(chunk).mean() > 0.01


def test_callback_loud_signal_attenuated():
    """AGC in the callback attenuates loud signals."""
    mock_q = MagicMock()
    mock_q.sync_q.put_nowait = MagicMock()

    cap = AudioCapture(queue=mock_q)

    loud = np.full((512, 1), 0.9, dtype=np.float32)
    cap._callback(loud, 512, None, _make_status())

    chunk = mock_q.sync_q.put_nowait.call_args[0][0]
    assert np.abs(chunk).mean() < 0.9


def test_callback_no_queue_no_crash():
    """Callback with queue=None does not crash."""
    cap = AudioCapture(queue=None)
    audio = np.zeros((512, 1), dtype=np.float32)
    cap._callback(audio, 512, None, _make_status())


def test_callback_output_is_float32():
    """Callback output preserves float32 dtype."""
    mock_q = MagicMock()
    mock_q.sync_q.put_nowait = MagicMock()

    cap = AudioCapture(queue=mock_q)
    audio = np.random.randn(512, 1).astype(np.float32) * 0.3
    cap._callback(audio, 512, None, _make_status())

    chunk = mock_q.sync_q.put_nowait.call_args[0][0]
    assert chunk.dtype == np.float32
