"""Tests for CallRecorder."""

import time
import wave
from pathlib import Path

import numpy as np
import pytest

from src.telephony.recorder import CallRecorder


@pytest.fixture
def recorder(tmp_path):
    rec = CallRecorder(
        output_dir=str(tmp_path),
        direction="outbound",
        caller_id="+15551234567",
    )
    rec.start()
    return rec


# -- Basic functionality --


def test_save_creates_three_files(recorder, tmp_path):
    recorder.feed_capture(np.random.randn(1600).astype(np.float32))
    recorder.feed_playback(np.random.randn(1600).astype(np.float32))
    result = recorder.save()

    assert result is not None
    assert Path(result.caller_path).exists()
    assert Path(result.ai_path).exists()
    assert Path(result.mixed_path).exists()


def test_wav_format_is_16khz_mono(recorder):
    recorder.feed_capture(np.random.randn(16000).astype(np.float32))
    result = recorder.save()

    with wave.open(result.caller_path) as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2


def test_no_audio_returns_none(recorder):
    result = recorder.save()
    assert result is None


def test_capture_only_still_saves(recorder):
    recorder.feed_capture(np.random.randn(8000).astype(np.float32))
    result = recorder.save()
    assert result is not None
    assert Path(result.ai_path).exists()  # minimal silent wav


def test_playback_only_still_saves(recorder):
    recorder.feed_playback(np.random.randn(8000).astype(np.float32))
    result = recorder.save()
    assert result is not None
    assert Path(result.caller_path).exists()  # minimal silent wav


def test_feed_before_start_ignored():
    rec = CallRecorder(output_dir="/tmp", direction="inbound", caller_id="test")
    # Not started — feeds should be silently ignored
    rec.feed_capture(np.zeros(1600, dtype=np.float32))
    rec.feed_playback(np.zeros(1600, dtype=np.float32))
    assert len(rec._capture_chunks) == 0
    assert len(rec._playback_chunks) == 0


def test_caller_id_sanitized(tmp_path):
    rec = CallRecorder(
        output_dir=str(tmp_path),
        direction="inbound",
        caller_id="+1 555 123 4567",
    )
    assert "+" not in rec._subdir.name
    assert " " not in rec._subdir.name


# -- Time alignment tests --


def _read_wav(path: str) -> np.ndarray:
    with wave.open(path) as w:
        return (
            np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        )


def _rms(pcm: np.ndarray) -> float:
    if len(pcm) == 0:
        return 0.0
    return float(np.sqrt(np.mean(pcm**2)))


def _make_tone(duration_s: float, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    """Generate a sine tone at 16kHz."""
    t = np.arange(int(16000 * duration_s), dtype=np.float32) / 16000
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_ai_track_preserves_silence_gaps(tmp_path):
    """AI speaks at 0s and 2s with a 1s gap — the gap must be silence, not
    collapsed out."""
    rec = CallRecorder(output_dir=str(tmp_path), direction="outbound")
    start = time.monotonic()
    rec._start_time = start

    tone = _make_tone(0.5)  # 0.5s tone = 8000 samples

    # AI speaks at t=0.0
    rec._playback_offsets.append(0.0)
    rec._playback_chunks.append(tone.copy())

    # AI speaks at t=2.0 (1.5s gap)
    rec._playback_offsets.append(2.0)
    rec._playback_chunks.append(tone.copy())

    result = rec.save()
    ai = _read_wav(result.ai_path)

    # Track should be ~2.5s (0-0.5s tone, 0.5-2.0s silence, 2.0-2.5s tone)
    expected_samples = int(2.5 * 16000)
    assert abs(len(ai) - expected_samples) < 100, (
        f"AI track should be ~2.5s ({expected_samples} samples), got {len(ai)}"
    )

    # 0-0.5s: should have audio
    assert _rms(ai[:8000]) > 0.1, "First tone missing"

    # 0.75-1.75s: should be silence (middle of gap)
    gap_start = int(0.75 * 16000)
    gap_end = int(1.75 * 16000)
    assert _rms(ai[gap_start:gap_end]) < 0.01, (
        f"Gap should be silent, got rms={_rms(ai[gap_start:gap_end]):.4f}"
    )

    # 2.0-2.5s: should have audio
    second_start = int(2.0 * 16000)
    assert _rms(ai[second_start : second_start + 8000]) > 0.1, "Second tone missing"


def test_tracks_same_length_when_both_present(tmp_path):
    """Caller and AI tracks + mixed should all have the same length when
    both sides have audio spanning the full call."""
    rec = CallRecorder(output_dir=str(tmp_path), direction="inbound")
    rec._start_time = time.monotonic()

    tone_500ms = _make_tone(0.5)

    # Caller at t=0
    rec._capture_offsets.append(0.0)
    rec._capture_chunks.append(tone_500ms.copy())
    # Caller at t=3
    rec._capture_offsets.append(3.0)
    rec._capture_chunks.append(tone_500ms.copy())

    # AI at t=1
    rec._playback_offsets.append(1.0)
    rec._playback_chunks.append(tone_500ms.copy())
    # AI at t=2
    rec._playback_offsets.append(2.0)
    rec._playback_chunks.append(tone_500ms.copy())

    result = rec.save()
    caller = _read_wav(result.caller_path)
    ai = _read_wav(result.ai_path)
    mixed = _read_wav(result.mixed_path)

    # All three should be 3.5s (caller goes from 0 to 3.5)
    expected = int(3.5 * 16000)
    assert abs(len(caller) - expected) < 100
    assert abs(len(mixed) - expected) < 100

    # AI track ends at 2.5s
    ai_expected = int(2.5 * 16000)
    assert abs(len(ai) - ai_expected) < 100

    # Mixed length = max(caller, ai)
    assert len(mixed) == max(len(caller), len(ai))


def test_mixed_has_both_tracks_at_correct_times(tmp_path):
    """Verify the mixed track has audio from both sides at the right offsets."""
    rec = CallRecorder(output_dir=str(tmp_path), direction="outbound")
    rec._start_time = time.monotonic()

    # Caller tone at t=0 (440Hz)
    caller_tone = _make_tone(0.5, freq=440, amp=0.5)
    rec._capture_offsets.append(0.0)
    rec._capture_chunks.append(caller_tone)

    # AI tone at t=1.0 (880Hz)
    ai_tone = _make_tone(0.5, freq=880, amp=0.5)
    rec._playback_offsets.append(1.0)
    rec._playback_chunks.append(ai_tone)

    result = rec.save()
    mixed = _read_wav(result.mixed_path)

    # 0-0.5s: caller audio (loud)
    assert _rms(mixed[:8000]) > 0.1, "Caller tone missing in mix at 0s"

    # 0.6-0.9s: silence (gap between caller and AI)
    gap = mixed[int(0.6 * 16000) : int(0.9 * 16000)]
    assert _rms(gap) < 0.01, f"Gap should be silent, got rms={_rms(gap):.4f}"

    # 1.0-1.5s: AI audio (loud)
    ai_section = mixed[int(1.0 * 16000) : int(1.5 * 16000)]
    assert _rms(ai_section) > 0.1, "AI tone missing in mix at 1.0s"


def test_mixed_overlap_sums_correctly(tmp_path):
    """When caller and AI overlap, the mixed track should be louder than either."""
    rec = CallRecorder(output_dir=str(tmp_path), direction="outbound")
    rec._start_time = time.monotonic()

    # Both speak at t=0
    caller_tone = _make_tone(0.5, freq=440, amp=0.3)
    ai_tone = _make_tone(0.5, freq=880, amp=0.3)

    rec._capture_offsets.append(0.0)
    rec._capture_chunks.append(caller_tone)
    rec._playback_offsets.append(0.0)
    rec._playback_chunks.append(ai_tone)

    result = rec.save()
    caller = _read_wav(result.caller_path)
    ai = _read_wav(result.ai_path)
    mixed = _read_wav(result.mixed_path)

    # Mixed RMS should be greater than either individual track
    assert _rms(mixed[:8000]) > _rms(caller[:8000])
    assert _rms(mixed[:8000]) > _rms(ai[:8000])


def test_duration_reflects_full_timeline(tmp_path):
    """Duration should reflect the actual call timeline, not just total audio."""
    rec = CallRecorder(output_dir=str(tmp_path), direction="outbound")
    rec._start_time = time.monotonic()

    tone = _make_tone(0.5)

    # Caller at t=0
    rec._capture_offsets.append(0.0)
    rec._capture_chunks.append(tone.copy())

    # AI at t=5.0 (big gap)
    rec._playback_offsets.append(5.0)
    rec._playback_chunks.append(tone.copy())

    result = rec.save()

    # Duration should be ~5.5s (not 1.0s)
    assert result.duration_s > 5.0, f"Duration should be ~5.5s, got {result.duration_s:.1f}s"


def test_many_small_chunks_aligned(tmp_path):
    """Simulate realistic call: many small chunks at 20ms intervals."""
    rec = CallRecorder(output_dir=str(tmp_path), direction="outbound")
    rec._start_time = time.monotonic()

    # Caller speaks continuously for 1s (50 chunks at 20ms intervals)
    for i in range(50):
        offset = i * 0.02
        chunk = _make_tone(0.02, freq=440, amp=0.3)
        rec._capture_offsets.append(offset)
        rec._capture_chunks.append(chunk)

    # AI speaks from t=1.5 to t=2.5 (50 chunks)
    for i in range(50):
        offset = 1.5 + i * 0.02
        chunk = _make_tone(0.02, freq=880, amp=0.3)
        rec._playback_offsets.append(offset)
        rec._playback_chunks.append(chunk)

    result = rec.save()
    caller = _read_wav(result.caller_path)
    ai = _read_wav(result.ai_path)
    mixed = _read_wav(result.mixed_path)

    # Caller: ~1.0s
    assert abs(len(caller) / 16000 - 1.0) < 0.05

    # AI: ~2.5s (starts at 1.5, ends at 2.5)
    assert abs(len(ai) / 16000 - 2.5) < 0.05

    # AI at t=0.5: should be silence (before AI started)
    ai_early = ai[int(0.5 * 16000) : int(0.7 * 16000)]
    assert _rms(ai_early) < 0.01, "AI track should be silent at 0.5s"

    # AI at t=2.0: should have audio
    ai_mid = ai[int(2.0 * 16000) : int(2.2 * 16000)]
    assert _rms(ai_mid) > 0.05, "AI track should have audio at 2.0s"

    # Mixed at t=0.5: should have caller only
    mixed_early = mixed[int(0.5 * 16000) : int(0.7 * 16000)]
    assert _rms(mixed_early) > 0.05, "Mixed should have caller audio at 0.5s"

    # Mixed at t=1.2: should be silence (gap between caller and AI)
    mixed_gap = mixed[int(1.1 * 16000) : int(1.4 * 16000)]
    assert _rms(mixed_gap) < 0.01, "Mixed should be silent in gap at 1.2s"

    # Mixed at t=2.0: should have AI audio
    mixed_late = mixed[int(2.0 * 16000) : int(2.2 * 16000)]
    assert _rms(mixed_late) > 0.05, "Mixed should have AI audio at 2.0s"
