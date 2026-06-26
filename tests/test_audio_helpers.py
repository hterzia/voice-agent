"""Unit tests for new shared audio helpers: write_wav and mulaw codec."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from src.audio.codec import write_wav

# ---------------------------------------------------------------------------
# write_wav
# ---------------------------------------------------------------------------


class TestWriteWav:
    def test_float32_round_trip(self, tmp_path: Path) -> None:
        """float32 audio written by write_wav reads back as expected int16."""
        path = tmp_path / "out.wav"
        audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        write_wav(path, audio, sample_rate=16000)

        with wave.open(str(path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            raw = wf.readframes(wf.getnframes())

        recovered = np.frombuffer(raw, dtype=np.int16)
        assert len(recovered) == len(audio)
        # 0.5 * 32767 = 16383.5 → 16383
        assert recovered[1] == 16383
        assert recovered[2] == -16383
        # 1.0 clipped to 32767
        assert recovered[3] == 32767
        assert recovered[4] == -32767

    def test_int16_round_trip(self, tmp_path: Path) -> None:
        """int16 audio written by write_wav reads back byte-identical."""
        path = tmp_path / "int16.wav"
        audio = np.array([0, 100, -200, 32767, -32768], dtype=np.int16)
        write_wav(path, audio, sample_rate=8000)

        with wave.open(str(path), "rb") as wf:
            assert wf.getframerate() == 8000
            raw = wf.readframes(wf.getnframes())

        recovered = np.frombuffer(raw, dtype=np.int16)
        np.testing.assert_array_equal(recovered, audio)

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        """write_wav creates missing parent directories."""
        path = tmp_path / "deep" / "nested" / "audio.wav"
        audio = np.zeros(160, dtype=np.float32)
        write_wav(path, audio, sample_rate=16000)
        assert path.exists()

    def test_sample_rate_preserved(self, tmp_path: Path) -> None:
        """The sample rate written to the WAV header matches the argument."""
        path = tmp_path / "rate.wav"
        audio = np.zeros(100, dtype=np.float32)
        write_wav(path, audio, sample_rate=24000)
        with wave.open(str(path), "rb") as wf:
            assert wf.getframerate() == 24000

    def test_accepts_path_object(self, tmp_path: Path) -> None:
        """write_wav accepts a pathlib.Path argument (not just str)."""
        dest = tmp_path / "path_obj.wav"
        write_wav(dest, np.zeros(10, dtype=np.float32), 16000)
        assert dest.exists()

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        """write_wav accepts a string path."""
        dest = str(tmp_path / "str_path.wav")
        write_wav(dest, np.zeros(10, dtype=np.float32), 16000)
        assert Path(dest).exists()


# ---------------------------------------------------------------------------
# mulaw codec
# ---------------------------------------------------------------------------


class TestMulawCodec:
    def test_round_trip_all_zeros(self) -> None:
        """Silent PCM encodes and decodes back to silent PCM."""
        from src.audio.mulaw import pcm16_to_ulaw, ulaw_to_pcm16

        pcm = np.zeros(160, dtype=np.int16)
        ulaw = pcm16_to_ulaw(pcm)
        recovered = ulaw_to_pcm16(ulaw)
        assert recovered.dtype == np.int16
        # Mulaw is lossy near zero but silence decodes to near-silence
        assert np.all(np.abs(recovered.astype(np.int32)) < 10)

    def test_round_trip_signal(self) -> None:
        """A non-trivial signal survives a mulaw encode→decode round-trip."""
        from src.audio.mulaw import pcm16_to_ulaw, ulaw_to_pcm16

        # 1 kHz sine at 8 kHz, 20 ms (160 samples)
        t = np.arange(160, dtype=np.float32) / 8000.0
        sine_f32 = np.sin(2 * np.pi * 1000 * t)
        pcm = (sine_f32 * 16000).astype(np.int16)

        ulaw = pcm16_to_ulaw(pcm)
        assert isinstance(ulaw, bytes)
        assert len(ulaw) == len(pcm)  # 1 byte per sample

        recovered = ulaw_to_pcm16(ulaw)
        assert recovered.dtype == np.int16
        assert len(recovered) == len(pcm)

        # Mulaw preserves rough amplitude — correlation should be high
        corr = np.corrcoef(pcm.astype(np.float32), recovered.astype(np.float32))[0, 1]
        assert corr > 0.99

        # Amplitude fidelity: peak amplitude must be within 5 % of the original
        ratio = recovered.astype(np.float64).max() / pcm.astype(np.float64).max()
        assert abs(ratio - 1.0) < 0.05

    def test_ulaw_to_pcm16_returns_int16(self) -> None:
        """ulaw_to_pcm16 always returns int16 ndarray."""
        from src.audio.mulaw import pcm16_to_ulaw, ulaw_to_pcm16

        pcm = np.array([0, 1000, -1000], dtype=np.int16)
        ulaw = pcm16_to_ulaw(pcm)
        result = ulaw_to_pcm16(ulaw)
        assert result.dtype == np.int16

    def test_pcm16_to_ulaw_output_length(self) -> None:
        """pcm16_to_ulaw produces 1 byte per int16 sample."""
        from src.audio.mulaw import pcm16_to_ulaw

        n = 320
        pcm = np.zeros(n, dtype=np.int16)
        ulaw = pcm16_to_ulaw(pcm)
        assert len(ulaw) == n
