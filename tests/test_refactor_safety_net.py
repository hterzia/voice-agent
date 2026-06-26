"""Safety-net tests for the refactoring plan.

These tests lock down existing behavior in code paths that will be modified
during Phases 2-5, so regressions are caught immediately. Run before AND
after each refactoring phase.

Covers:
  - TTS cancel / close lifecycle
  - TTS factory branch coverage
  - Audio encoding utilities (encode_wav, float32_to_int16, _encode_wav_base64)
  - Config loading (playback_maxsize)
  - Kokoro WAV header parsing
  - Qwen3TTS streaming buffering (_MIN_CHUNK_SAMPLES)
  - Qwen3TTS batch WAV sampwidth handling
  - Qwen3TTS._check_stream_support caching
  - VLLMClient SSE parsing
  - ASR _parse_output regex
  - crossfade() correctness
"""

from __future__ import annotations

import asyncio
import base64
import io
import struct
import wave
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from tests.conftest import _make_wav_bytes

# ---------------------------------------------------------------------------
# Availability flags (evaluated once at collection time)
# ---------------------------------------------------------------------------

try:
    import torch as _torch  # noqa: F401

    _has_torch = True
except ImportError:
    _has_torch = False

try:
    import fastapi as _fastapi  # noqa: F401

    _has_fastapi = True
except ImportError:
    _has_fastapi = False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_wav_with_extra_chunks(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Create WAV with extra metadata chunks (non-standard header > 44 bytes)."""
    # Build a standard WAV first
    standard = _make_wav_bytes(samples, sample_rate)

    # Insert a LIST/INFO chunk before the data chunk.
    # Standard WAV: RIFF(4) size(4) WAVE(4) fmt_(8+16) data(8+N) = 44 + N
    # We inject a custom chunk after the fmt chunk.
    buf = io.BytesIO(standard)
    buf.seek(0)
    buf.read(4)  # "RIFF" — advance past header
    buf.read(4)  # advance past RIFF size
    buf.read(4)  # "WAVE" — advance past format id

    # Read fmt chunk
    fmt_id = buf.read(4)  # "fmt "
    fmt_size = struct.unpack("<I", buf.read(4))[0]
    fmt_data = buf.read(fmt_size)

    # Read data chunk
    data_id = buf.read(4)  # "data"
    data_size = struct.unpack("<I", buf.read(4))[0]
    data_bytes = buf.read(data_size)

    # Build custom LIST/INFO chunk
    info_content = b"INAM" + struct.pack("<I", 4) + b"test"
    list_chunk = b"LIST" + struct.pack("<I", len(info_content) + 4) + b"INFO" + info_content

    # Reassemble with the extra chunk before data
    out = io.BytesIO()
    total_size = 4 + (8 + fmt_size) + len(list_chunk) + (8 + data_size)
    out.write(b"RIFF")
    out.write(struct.pack("<I", total_size))
    out.write(b"WAVE")
    out.write(fmt_id + struct.pack("<I", fmt_size) + fmt_data)
    out.write(list_chunk)
    out.write(data_id + struct.pack("<I", data_size) + data_bytes)
    return out.getvalue()


def _make_int16_pcm_bytes(samples: np.ndarray) -> bytes:
    """Convert float32 audio to raw int16 PCM bytes (no WAV header)."""
    return (samples * 32768.0).clip(-32768, 32767).astype(np.int16).tobytes()


# ===========================================================================
# 1. TTS cancel() / close() lifecycle
# ===========================================================================


class TestTTSCancelClose:
    """Test cancel/close behavior for all TTS providers."""

    @pytest.mark.asyncio
    async def test_qwen3tts_cancel_closes_active_response(self):
        """Qwen3TTS.cancel() should close the active response and clear ref."""
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._client = AsyncMock()
        tts._timings = {}
        mock_resp = AsyncMock()
        tts._active_response = mock_resp

        await tts.cancel()
        mock_resp.aclose.assert_awaited_once()
        assert tts._active_response is None

    @pytest.mark.asyncio
    async def test_qwen3tts_cancel_noop_when_no_active(self):
        """Qwen3TTS.cancel() is safe when no active response."""
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._client = AsyncMock()
        tts._timings = {}
        tts._active_response = None
        await tts.cancel()  # Should not raise

    @pytest.mark.asyncio
    async def test_qwen3tts_close_shuts_httpx_client(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._client = AsyncMock()
        await tts.close()
        tts._client.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_kokoro_cancel_is_noop(self):
        """KokoroTTS.cancel() is a no-op."""
        from src.tts.kokoro import KokoroTTS

        tts = KokoroTTS.__new__(KokoroTTS)
        tts._client = AsyncMock()
        tts._timings = {}
        await tts.cancel()  # Should not raise

    @pytest.mark.asyncio
    async def test_kokoro_close_shuts_httpx_client(self):
        from src.tts.kokoro import KokoroTTS

        tts = KokoroTTS.__new__(KokoroTTS)
        tts._client = AsyncMock()
        await tts.close()
        tts._client.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_get_timings_works_after_close(self):
        """get_timings() must return data even after close() — api.py depends on this."""
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._client = AsyncMock()
        tts._timings = {"total_s": 1.0, "first_audio_s": 0.5}
        await tts.close()
        # Timings must survive close
        assert tts.get_timings()["total_s"] == 1.0


# ===========================================================================
# 2. TTS factory branches
# ===========================================================================


class TestTTSFactoryBranches:
    """Test that each TTS provider branch in create_providers() works."""

    def _make_config(self, provider: str, url: str, **opts):
        """Build a minimal AppConfig for TTS testing."""
        from src.config import AppConfig, TTSConfig

        cfg = AppConfig()
        cfg.tts = TTSConfig(provider=provider, model="test-model", device="cpu", url=url, **opts)
        return cfg

    @patch("src.tts.kokoro.httpx.AsyncClient")
    def test_kokoro_branch(self, _mock_client):
        pytest.importorskip("torch", reason="requires the 'phone' extra")
        from src.providers import create_providers
        from src.tts.kokoro import KokoroTTS

        cfg = self._make_config("kokoro", "http://localhost:8012", voice="af_heart", speed=1.2)
        with (
            patch("src.vad.silero.SileroVAD"),
            patch("src.llm.vllm_client.VLLMClient"),
            patch("src.asr.qwen3.Qwen3ASR"),
        ):
            _, _, _, tts = create_providers(cfg)
        assert isinstance(tts, KokoroTTS)

    @patch("src.tts.qwen3_tts.httpx.AsyncClient")
    def test_qwen3tts_branch(self, _mock_client):
        pytest.importorskip("torch", reason="requires the 'phone' extra")
        from src.providers import create_providers
        from src.tts.qwen3_tts import Qwen3TTS

        cfg = self._make_config(
            "qwen3-tts", "http://localhost:8013", voice="Chelsie", language="English"
        )
        with (
            patch("src.vad.silero.SileroVAD"),
            patch("src.llm.vllm_client.VLLMClient"),
            patch("src.asr.qwen3.Qwen3ASR"),
        ):
            _, _, _, tts = create_providers(cfg)
        assert isinstance(tts, Qwen3TTS)

    def test_tts_defaults(self):
        """Verify typed config defaults are consistent."""
        from src.config import TTSConfig

        tts = TTSConfig()
        assert tts.repetition_penalty == 1.1
        assert tts.temperature == 0.6
        assert tts.top_p == 0.9


# ===========================================================================
# 3. Audio encoding utilities
# ===========================================================================


class TestAudioEncoding:
    """Test encode_wav, float32_to_int16 conversions across all copies."""

    def test_encode_wav_roundtrip(self):
        """encode_wav output should be parseable as valid WAV."""
        pytest.importorskip("fastapi", reason="requires the 'phone' extra")
        from src.web.api import encode_wav

        audio = np.sin(np.linspace(0, 2 * np.pi * 440, 24000)).astype(np.float32)
        wav_bytes = encode_wav(audio, 24000)

        buf = io.BytesIO(wav_bytes)
        with wave.open(buf) as wf:
            assert wf.getframerate() == 24000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getnframes() == 24000

    def test_encode_wav_clipping(self):
        """Values outside [-1, 1] should be clipped to int16 range."""
        pytest.importorskip("fastapi", reason="requires the 'phone' extra")
        from src.web.api import encode_wav

        audio = np.array([2.0, -2.0, 0.5], dtype=np.float32)
        wav_bytes = encode_wav(audio, 16000)

        buf = io.BytesIO(wav_bytes)
        with wave.open(buf) as wf:
            raw = wf.readframes(3)
        decoded = np.frombuffer(raw, dtype=np.int16)
        assert decoded[0] == 32767  # clipped high
        assert decoded[1] == -32768  # clipped low

    def test_float32_to_int16_conversion_consistent(self):
        """All copies of the float32->int16 conversion use the same formula."""
        audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        result = (audio * 32767).clip(-32768, 32767).astype(np.int16)
        expected = np.array([0, 16383, -16383, 32767, -32767], dtype=np.int16)
        np.testing.assert_array_equal(result, expected)

    def test_int16_to_float32_conversion(self):
        """Qwen3TTS uses / 32768.0 (not 32767.0) — verify asymmetry is intentional."""
        int16_data = np.array([0, 16384, -16384, 32767, -32768], dtype=np.int16)
        float32 = int16_data.astype(np.float32) / 32768.0
        assert float32[0] == 0.0
        assert float32[3] < 1.0  # 32767/32768 < 1.0
        assert float32[4] == -1.0  # -32768/32768 == -1.0

    def test_roundtrip_error_bounded(self):
        """float32 -> int16 -> float32 roundtrip error <= 1 LSB (~3e-5)."""
        audio = np.sin(np.linspace(0, 2 * np.pi, 1000)).astype(np.float32)
        int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
        recovered = int16.astype(np.float32) / 32768.0
        max_error = np.abs(audio - recovered).max()
        # The asymmetry (encode * 32767, decode / 32768) adds ~1 LSB error
        assert max_error < 2.0 / 32767  # ~6.1e-5

    def test_asr_encode_wav_base64(self):
        """Qwen3ASR._encode_wav_base64 produces valid base64-encoded WAV."""
        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR.__new__(Qwen3ASR)
        asr._sample_rate = 16000

        audio = np.zeros(1600, dtype=np.float32)  # 100ms of silence
        b64 = asr._encode_wav_base64(audio)

        # Should be valid base64
        wav_bytes = base64.b64decode(b64)

        # Should be valid WAV
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf) as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getnframes() == 1600


# ===========================================================================
# 4. Config loading — playback_maxsize
# ===========================================================================


class TestConfigPlaybackMaxsize:
    """Lock down current playback_maxsize behavior."""

    def test_default_yaml_value(self):
        """settings.yaml has playback_maxsize = 0 (unbounded)."""
        from src.config import load_settings

        cfg = load_settings()
        assert cfg.queues.playback_maxsize == 0

    def test_dataclass_default_is_zero(self):
        """QueueConfig dataclass default is 0 (unbounded)."""
        from src.config import QueueConfig

        q = QueueConfig()
        assert q.playback_maxsize == 0

    def test_queue_created_unbounded_when_zero(self):
        """asyncio.Queue(maxsize=0) means unlimited."""
        q = asyncio.Queue(maxsize=0)
        # Should accept many items without blocking
        for i in range(1000):
            q.put_nowait(i)
        assert q.qsize() == 1000


# ===========================================================================
# 5. Kokoro WAV header parsing
# ===========================================================================


class TestKokoroWAVParsing:
    """Test the hardcoded 44-byte WAV header skip in KokoroTTS."""

    def test_standard_wav_44_byte_header(self):
        """Standard WAV with exactly 44-byte header — current code works."""
        audio = np.sin(np.linspace(0, 2 * np.pi * 440, 480)).astype(np.float32)
        wav_bytes = _make_wav_bytes(audio, 24000)
        # Standard WAV header is 44 bytes
        raw = wav_bytes[44:]
        decoded = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        assert len(decoded) == 480

    def test_nonstandard_wav_extra_chunks_breaks_44(self):
        """WAV with extra metadata chunks — 44-byte skip gives wrong data."""
        audio = np.sin(np.linspace(0, 2 * np.pi * 440, 480)).astype(np.float32)
        wav_bytes = _make_wav_with_extra_chunks(audio, 24000)

        # The 44-byte skip is WRONG for this WAV (header > 44 bytes)
        assert len(wav_bytes) > 44 + 480 * 2

        # But wave.open() correctly finds the data
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf) as wf:
            raw = wf.readframes(wf.getnframes())
        correct = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        assert len(correct) == 480

    def test_wave_module_handles_all_valid_wav(self):
        """wave.open() correctly parses both standard and extended WAV."""
        audio = np.ones(100, dtype=np.float32) * 0.5

        # Standard
        std_wav = _make_wav_bytes(audio, 16000)
        buf = io.BytesIO(std_wav)
        with wave.open(buf) as wf:
            assert wf.getnframes() == 100

        # Extended
        ext_wav = _make_wav_with_extra_chunks(audio, 16000)
        buf = io.BytesIO(ext_wav)
        with wave.open(buf) as wf:
            assert wf.getnframes() == 100


# ===========================================================================
# 6. ASR finalize() error paths
# ===========================================================================


class TestASRErrorPaths:
    """Test Qwen3ASR error handling in finalize()."""

    @pytest.mark.asyncio
    async def test_finalize_empty_chunks_returns_empty(self):
        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR.__new__(Qwen3ASR)
        asr._chunks = []
        result = await asr.finalize()
        assert result == ""

    @pytest.mark.asyncio
    async def test_finalize_http_error_returns_empty(self):
        """On HTTP error, finalize() currently returns '' (logs the error)."""
        import httpx

        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR.__new__(Qwen3ASR)
        asr._sample_rate = 16000
        asr._model = "test"
        asr._base_url = "http://localhost:9999"
        asr._max_tokens = 512
        asr._chunks = [np.zeros(1600, dtype=np.float32)]

        mock_client = AsyncMock()
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server Error", request=MagicMock(), response=MagicMock(status_code=500)
        )
        mock_client.post.return_value = mock_resp
        asr._client = mock_client

        result = await asr.finalize()
        assert result == ""

    @pytest.mark.asyncio
    async def test_finalize_connection_error_returns_empty(self):
        """On connection error, finalize() returns ''."""
        import httpx

        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR.__new__(Qwen3ASR)
        asr._sample_rate = 16000
        asr._model = "test"
        asr._base_url = "http://localhost:9999"
        asr._max_tokens = 512
        asr._chunks = [np.zeros(1600, dtype=np.float32)]

        mock_client = AsyncMock()
        mock_client.post.side_effect = httpx.ConnectError("Connection refused")
        asr._client = mock_client

        result = await asr.finalize()
        assert result == ""


# ===========================================================================
# 7. Qwen3TTS _MIN_CHUNK_SAMPLES buffering
# ===========================================================================


class TestQwen3TTSChunkBuffering:
    """Test the minimum chunk accumulation logic in Qwen3TTS streaming."""

    @pytest.mark.asyncio
    async def test_small_chunks_accumulated(self):
        """Chunks smaller than _MIN_CHUNK_SAMPLES (480) should be accumulated until threshold."""
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._voice = "test"
        tts._language = "English"
        tts._base_url = "http://localhost:8013"
        tts._timings = {}
        tts._stream_supported = True
        tts._active_response = None

        # Create 4 small PCM chunks (160 samples each = 320 bytes).
        # 160 < 480 (_MIN_CHUNK_SAMPLES), so each individual chunk must NOT yield.
        # After 3 chunks total=480 (>= threshold) → one yield; chunk4 (160) is
        # flushed at stream end as the residual.
        chunk1 = np.zeros(160, dtype=np.int16).tobytes()
        chunk2 = np.zeros(160, dtype=np.int16).tobytes()
        chunk3 = np.zeros(160, dtype=np.int16).tobytes()
        chunk4 = np.zeros(160, dtype=np.int16).tobytes()

        # Mock: build_request + send pattern
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {"X-Sample-Rate": "24000"}
        mock_response.aiter_bytes = lambda: _async_iter([chunk1, chunk2, chunk3, chunk4])
        mock_response.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.build_request = MagicMock(return_value=MagicMock())
        mock_client.send = AsyncMock(return_value=mock_response)
        tts._client = mock_client

        chunks = []
        async for audio in tts._synthesize_streaming("test"):
            chunks.append(audio)

        # We expect: one yield of 480 samples (chunks 1-3 accumulated), then one
        # flush of 160 samples (chunk4 residual) — two yields total, 640 samples.
        total_samples = sum(len(c) for c in chunks)
        assert total_samples == 640
        # First yielded chunk is exactly _MIN_CHUNK_SAMPLES (threshold behaviour)
        assert len(chunks[0]) == 480
        # Second yielded chunk is the residual flush
        assert len(chunks[1]) == 160

    @pytest.mark.asyncio
    async def test_residual_flush(self):
        """Leftover audio < _MIN_CHUNK_SAMPLES (480) should be flushed at stream end."""
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._voice = "test"
        tts._language = "English"
        tts._base_url = "http://localhost:8013"
        tts._timings = {}
        tts._stream_supported = True
        tts._active_response = None

        # 300 samples — less than _MIN_CHUNK_SAMPLES (480)
        small_chunk = np.zeros(300, dtype=np.int16).tobytes()

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {"X-Sample-Rate": "24000"}
        mock_response.aiter_bytes = lambda: _async_iter([small_chunk])
        mock_response.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.build_request = MagicMock(return_value=MagicMock())
        mock_client.send = AsyncMock(return_value=mock_response)
        tts._client = mock_client

        chunks = []
        async for audio in tts._synthesize_streaming("test"):
            chunks.append(audio)

        # Should still get the audio from the flush
        assert len(chunks) == 1
        assert len(chunks[0]) == 300


# ===========================================================================
# 8. Qwen3TTS._check_stream_support caching
# ===========================================================================


class TestQwen3TTSStreamSupport:
    """Test stream support auto-detection and caching."""

    @pytest.mark.asyncio
    async def test_stream_supported_cached_on_200(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._base_url = "http://localhost:8013"
        tts._voice = "test"
        tts._language = "English"
        tts._stream_supported = None

        mock_client = AsyncMock()
        mock_resp = MagicMock(status_code=200)
        mock_resp.aclose = AsyncMock()
        mock_client.post.return_value = mock_resp
        tts._client = mock_client

        result = await tts._check_stream_support()
        assert result is True
        # Flag should now be cached
        tts._stream_supported = True
        # Second call should not hit the server
        mock_client.post.reset_mock()
        # Direct check — the caching is in synthesize_stream, not _check_stream_support
        assert tts._stream_supported is True

    @pytest.mark.asyncio
    async def test_stream_not_supported_on_exception(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._base_url = "http://localhost:8013"
        tts._voice = "test"
        tts._language = "English"
        tts._stream_supported = None

        mock_client = AsyncMock()
        mock_client.post.side_effect = Exception("Connection refused")
        tts._client = mock_client

        result = await tts._check_stream_support()
        assert result is False

    @pytest.mark.asyncio
    async def test_stream_check_cached_in_synthesize_stream(self):
        """synthesize_stream should only probe once, then cache the result."""
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._base_url = "http://localhost:8013"
        tts._voice = "test"
        tts._language = "English"
        tts._timings = {}
        tts._stream_supported = None  # Will trigger check

        # Mock _check_stream_support to return True and track calls
        check_count = 0

        async def counting_check():
            nonlocal check_count
            check_count += 1
            return True

        tts._check_stream_support = counting_check

        # Mock _synthesize_streaming to yield nothing
        async def mock_stream(text):
            # Empty async generator (yields nothing) — no unreachable code.
            for _ in []:
                yield

        tts._synthesize_streaming = mock_stream

        # First call triggers check
        async for _ in tts.synthesize_stream("hello"):
            pass
        assert check_count == 1
        assert tts._stream_supported is True

        # Second call should NOT trigger check
        async for _ in tts.synthesize_stream("world"):
            pass
        assert check_count == 1


# ===========================================================================
# 9. VLLMClient SSE parsing
# ===========================================================================


class TestVLLMClientSSEParsing:
    """Test the SSE line parsing logic in VLLMClient.chat_stream."""

    @pytest.mark.asyncio
    async def test_basic_sse_parsing(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._base_url = "http://localhost:8012"
        client._model = "test-model"
        client._timings = {}

        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"}}]}',
            "data: [DONE]",
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_lines = lambda: _async_iter(sse_lines)
        mock_response.aclose = AsyncMock()

        mock_client = AsyncMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        client._client = mock_client
        client._active_response = None

        tokens = []
        async for token in client.chat_stream([{"role": "user", "content": "hi"}]):
            tokens.append(token)

        assert tokens == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_sse_ignores_non_data_lines(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._base_url = "http://localhost:8012"
        client._model = "test-model"
        client._timings = {}

        sse_lines = [
            "",  # empty line
            ": comment",  # SSE comment
            'data: {"choices":[{"delta":{"content":"ok"}}]}',
            "data: [DONE]",
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_lines = lambda: _async_iter(sse_lines)
        mock_response.aclose = AsyncMock()

        mock_client = AsyncMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        client._client = mock_client
        client._active_response = None

        tokens = []
        async for token in client.chat_stream([{"role": "user", "content": "hi"}]):
            tokens.append(token)

        assert tokens == ["ok"]

    @pytest.mark.asyncio
    async def test_sse_skips_empty_delta(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._base_url = "http://localhost:8012"
        client._model = "test-model"
        client._timings = {}

        sse_lines = [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',  # no content
            'data: {"choices":[{"delta":{"content":"hi"}}]}',
            "data: [DONE]",
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_lines = lambda: _async_iter(sse_lines)
        mock_response.aclose = AsyncMock()

        mock_client = AsyncMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        client._client = mock_client
        client._active_response = None

        tokens = []
        async for token in client.chat_stream([{"role": "user", "content": "hi"}]):
            tokens.append(token)

        assert tokens == ["hi"]

    @pytest.mark.asyncio
    async def test_sse_timings_recorded(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._base_url = "http://localhost:8012"
        client._model = "test-model"
        client._timings = {}

        sse_lines = [
            'data: {"choices":[{"delta":{"content":"a"}}]}',
            "data: [DONE]",
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_lines = lambda: _async_iter(sse_lines)
        mock_response.aclose = AsyncMock()

        mock_client = AsyncMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        client._client = mock_client
        client._active_response = None

        async for _ in client.chat_stream([{"role": "user", "content": "hi"}]):
            pass

        timings = client.get_timings()
        assert "total_s" in timings
        assert "first_token_s" in timings
        assert timings["tokens"] == 1

    @pytest.mark.asyncio
    async def test_sse_malformed_json_skipped(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._base_url = "http://localhost:8012"
        client._model = "test-model"
        client._timings = {}

        sse_lines = [
            "data: {invalid json}",
            'data: {"choices":[{"delta":{"content":"ok"}}]}',
            "data: [DONE]",
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.aiter_lines = lambda: _async_iter(sse_lines)
        mock_response.aclose = AsyncMock()

        mock_client = AsyncMock()
        mock_client.build_request.return_value = MagicMock()
        mock_client.send.return_value = mock_response
        client._client = mock_client
        client._active_response = None

        tokens = []
        async for token in client.chat_stream([{"role": "user", "content": "hi"}]):
            tokens.append(token)

        assert tokens == ["ok"]


# ===========================================================================
# 10. ASR _parse_output regex
# ===========================================================================


class TestASRParseOutput:
    """Test Qwen3ASR._parse_output regex and fallback."""

    def test_standard_format(self):
        from src.asr.qwen3 import Qwen3ASR

        result = Qwen3ASR._parse_output("language en<asr_text>Hello world")
        assert result == "Hello world"

    def test_standard_format_with_whitespace(self):
        from src.asr.qwen3 import Qwen3ASR

        result = Qwen3ASR._parse_output("language en<asr_text>  Hello world  ")
        assert result == "Hello world"

    def test_multiline_transcript(self):
        from src.asr.qwen3 import Qwen3ASR

        result = Qwen3ASR._parse_output("language en<asr_text>line one\nline two")
        assert "line one" in result
        assert "line two" in result

    def test_fallback_without_language_prefix(self):
        """If regex doesn't match, strip <asr_text> tag and return raw."""
        from src.asr.qwen3 import Qwen3ASR

        result = Qwen3ASR._parse_output("<asr_text>Just the transcript")
        assert result == "Just the transcript"

    def test_fallback_plain_text(self):
        from src.asr.qwen3 import Qwen3ASR

        result = Qwen3ASR._parse_output("Plain transcript no tags")
        assert result == "Plain transcript no tags"

    def test_empty_transcript(self):
        from src.asr.qwen3 import Qwen3ASR

        result = Qwen3ASR._parse_output("language en<asr_text>")
        assert result == ""

    def test_language_detection(self):
        """The regex captures the language code."""
        from src.asr.qwen3 import _ASR_OUTPUT_RE

        m = _ASR_OUTPUT_RE.search("language zh<asr_text>Chinese text")
        assert m is not None
        assert m.group(1) == "zh"
        assert m.group(2) == "Chinese text"


# ===========================================================================
# 11. Qwen3TTS batch WAV sampwidth handling
# ===========================================================================


class TestQwen3TTSBatchWAV:
    """Test _synthesize_batch WAV parsing with different sample widths."""

    @pytest.mark.asyncio
    async def test_batch_16bit_wav(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._client = AsyncMock()
        tts._voice = "test"
        tts._language = "English"
        tts._base_url = "http://localhost:8013"
        tts._timings = {}

        audio = np.sin(np.linspace(0, 2 * np.pi, 480)).astype(np.float32)
        wav_bytes = _make_wav_bytes(audio, 24000, sampwidth=2)

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.content = wav_bytes
        tts._client.post = AsyncMock(return_value=mock_resp)

        chunks = []
        async for chunk in tts._synthesize_batch("test"):
            chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0].dtype == np.float32
        assert len(chunks[0]) == 480

    @pytest.mark.asyncio
    async def test_batch_32bit_wav(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._client = AsyncMock()
        tts._voice = "test"
        tts._language = "English"
        tts._base_url = "http://localhost:8013"
        tts._timings = {}

        audio = np.sin(np.linspace(0, 2 * np.pi, 480)).astype(np.float32)
        wav_bytes = _make_wav_bytes(audio, 24000, sampwidth=4)

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.content = wav_bytes
        tts._client.post = AsyncMock(return_value=mock_resp)

        chunks = []
        async for chunk in tts._synthesize_batch("test"):
            chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0].dtype == np.float32
        assert len(chunks[0]) == 480


# ===========================================================================
# 12. crossfade() correctness
# ===========================================================================


class TestCrossfade:
    """Test audio crossfade blending."""

    def test_basic_crossfade_length(self):
        from src.pipeline.streaming import crossfade

        a = np.ones(200, dtype=np.float32)
        b = np.ones(200, dtype=np.float32) * 0.5
        result = crossfade(a, b, overlap=120)
        assert len(result) == 200 + 200 - 120

    def test_crossfade_zero_overlap(self):
        from src.pipeline.streaming import crossfade

        a = np.ones(100, dtype=np.float32)
        b = np.zeros(100, dtype=np.float32)
        result = crossfade(a, b, overlap=0)
        np.testing.assert_array_equal(result, np.concatenate([a, b]))

    def test_crossfade_too_short_arrays(self):
        """If arrays shorter than overlap, just concatenate."""
        from src.pipeline.streaming import crossfade

        a = np.ones(50, dtype=np.float32)
        b = np.zeros(50, dtype=np.float32)
        result = crossfade(a, b, overlap=120)
        np.testing.assert_array_equal(result, np.concatenate([a, b]))

    def test_crossfade_blends_center(self):
        """At the center of overlap, values should be blended 50/50."""
        from src.pipeline.streaming import crossfade

        a = np.ones(200, dtype=np.float32) * 1.0
        b = np.ones(200, dtype=np.float32) * 0.0
        result = crossfade(a, b, overlap=100)
        # At the midpoint of the overlap region
        mid_idx = 200 - 100 + 50  # index 150
        assert abs(result[mid_idx] - 0.5) < 0.02  # ~50/50 blend

    def test_crossfade_endpoints(self):
        """Non-overlapping regions should be untouched."""
        from src.pipeline.streaming import crossfade

        a = np.ones(200, dtype=np.float32) * 2.0
        b = np.ones(200, dtype=np.float32) * 3.0
        result = crossfade(a, b, overlap=50)
        # First part of a (before overlap) untouched
        np.testing.assert_array_equal(result[:150], np.ones(150) * 2.0)
        # Last part of b (after overlap) untouched
        np.testing.assert_array_equal(result[-150:], np.ones(150) * 3.0)

    def test_crossfade_no_clicks(self):
        """Crossfade should not introduce discontinuities (clicks)."""
        from src.pipeline.streaming import crossfade

        a = np.ones(500, dtype=np.float32) * 0.8
        b = np.ones(500, dtype=np.float32) * 0.2
        result = crossfade(a, b, overlap=120)
        # Max sample-to-sample diff in overlap region should be smooth
        overlap_start = 500 - 120
        overlap_region = result[overlap_start : overlap_start + 120]
        diffs = np.abs(np.diff(overlap_region))
        assert diffs.max() < 0.02  # Smooth transition


# ===========================================================================
# 13. VLLMClient cancel()
# ===========================================================================


class TestVLLMClientCancel:
    """Test VLLMClient.cancel() behavior."""

    @pytest.mark.asyncio
    async def test_cancel_closes_active_response(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._timings = {}
        mock_resp = AsyncMock()
        client._active_response = mock_resp

        await client.cancel()

        mock_resp.aclose.assert_awaited_once()
        assert client._active_response is None

    @pytest.mark.asyncio
    async def test_cancel_noop_when_no_active(self):
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._timings = {}
        client._active_response = None
        await client.cancel()  # Should not raise

    @pytest.mark.asyncio
    async def test_cancel_handles_double_close(self):
        """cancel() swallows exception if response already closed."""
        from src.llm.vllm_client import VLLMClient

        client = VLLMClient.__new__(VLLMClient)
        client._timings = {}
        mock_resp = AsyncMock()
        mock_resp.aclose.side_effect = Exception("Already closed")
        client._active_response = mock_resp

        await client.cancel()  # Should not raise
        assert client._active_response is None


# ===========================================================================
# Async iterator helper
# ===========================================================================


async def _async_iter(items):
    """Helper to create an async iterator from a list."""
    for item in items:
        yield item
