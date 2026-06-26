"""Tests for src.diagnostics.audio_quality — pure, no servers or GPU."""

from __future__ import annotations

import wave

import numpy as np
import pytest

from src.diagnostics.audio_quality import AudioQuality, analyze, load_audio


def _sine(freq: float, seconds: float, rate: int, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_detects_inserted_mid_speech_gap():
    rate = 16000
    tone = _sine(220.0, 0.6, rate)  # plenty of speech on each side
    gap = np.zeros(int(0.15 * rate), dtype=np.float32)  # 150 ms silence
    audio = np.concatenate([tone, gap, tone])

    q = analyze(audio, rate)

    assert q.gap_count == 1, f"expected exactly one gap, got {q.gaps}"
    start, dur = q.gaps[0]
    # The gap begins right after the first 0.6 s tone.
    assert abs(start - 0.6) < 0.05
    # And lasts roughly 150 ms (windowing rounds to 20 ms granularity).
    assert abs(dur - 0.15) < 0.04
    assert q.gap_total_s == pytest.approx(dur)
    assert q.gap_pct > 0.0
    assert q.gaps_per_second == pytest.approx(q.gap_count / q.duration_s)


def test_detects_clipping_on_over_unity_signal():
    rate = 16000
    audio = _sine(330.0, 0.2, rate, amp=2.0)  # amplitude 2.0 -> heavy clipping

    q = analyze(audio, rate)

    assert q.clip_count > 0
    assert q.clip_pct > 0.0
    assert q.peak > 1.0
    # Roughly half of a 2.0-amplitude sine exceeds |1.0|.
    assert 30.0 < q.clip_pct < 70.0


def test_continuous_tone_has_no_gaps_and_no_clipping():
    rate = 16000
    audio = _sine(440.0, 1.0, rate, amp=0.5)

    q = analyze(audio, rate)

    assert q.gap_count == 0
    assert q.gap_total_s == 0.0
    assert q.gap_pct == 0.0
    assert q.clip_count == 0
    assert q.peak <= 1.0
    assert q.rms > 0.0
    assert q.duration_s == pytest.approx(1.0, abs=0.01)


def test_leading_and_trailing_silence_not_counted_as_gap():
    """Silence around speech (not flanked on both sides) is not a gap."""
    rate = 16000
    lead = np.zeros(int(0.3 * rate), dtype=np.float32)
    tone = _sine(440.0, 0.5, rate)
    trail = np.zeros(int(0.3 * rate), dtype=np.float32)
    audio = np.concatenate([lead, tone, trail])

    q = analyze(audio, rate)

    assert q.gap_count == 0, f"edge silence wrongly counted: {q.gaps}"


def test_empty_audio_is_all_zero():
    q = analyze(np.zeros(0, dtype=np.float32), 16000)

    assert isinstance(q, AudioQuality)
    assert q.duration_s == 0.0
    assert q.gap_count == 0
    assert q.clip_count == 0
    assert q.gaps_per_second == 0.0


def test_load_audio_wav_int16_roundtrip(tmp_path):
    rate = 16000
    audio = _sine(440.0, 0.25, rate, amp=0.5)
    path = tmp_path / "tone.wav"

    pcm = (audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())

    loaded, loaded_rate = load_audio(path)

    assert loaded_rate == rate
    assert loaded.dtype == np.float32
    assert loaded.shape == audio.shape
    # int16 quantisation tolerance.
    assert np.max(np.abs(loaded - audio)) < 1e-3


def test_load_audio_wav_float32_roundtrip(tmp_path):
    rate = 24000
    audio = _sine(330.0, 0.2, rate, amp=0.5)
    path = tmp_path / "tone_f32.wav"

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(4)
        wf.setframerate(rate)
        wf.writeframes(audio.astype("<f4").tobytes())

    loaded, loaded_rate = load_audio(path)

    assert loaded_rate == rate
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, audio, atol=1e-6)


def test_load_audio_raw_f32_roundtrip(tmp_path):
    rate = 24000
    audio = _sine(550.0, 0.2, rate, amp=0.5)
    path = tmp_path / "tone.f32"
    audio.astype("<f4").tofile(path)

    loaded, loaded_rate = load_audio(path, rate=rate)

    assert loaded_rate == rate
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, audio, atol=1e-6)


def test_load_audio_f32_requires_rate(tmp_path):
    path = tmp_path / "x.f32"
    np.zeros(10, dtype="<f4").tofile(path)
    with pytest.raises(ValueError, match="rate is required"):
        load_audio(path)


def test_load_audio_rejects_unknown_extension(tmp_path):
    path = tmp_path / "x.mp3"
    path.write_bytes(b"\x00\x00")
    with pytest.raises(ValueError, match="unsupported audio extension"):
        load_audio(path)


def test_analyze_after_load_roundtrip_finds_gap(tmp_path):
    """End-to-end: write a gapped tone, load it, analyse it."""
    rate = 16000
    tone = _sine(220.0, 0.6, rate)
    gap = np.zeros(int(0.15 * rate), dtype=np.float32)
    audio = np.concatenate([tone, gap, tone])

    path = tmp_path / "gapped.f32"
    audio.astype("<f4").tofile(path)

    loaded, loaded_rate = load_audio(path, rate=rate)
    q = analyze(loaded, loaded_rate)

    assert q.gap_count == 1
