"""Task 2 observability: enriched get_timings() for LLM / ASR / TTS providers.

These tests are ADDITIVE — they assert the new keys appear and are correct.
All network access is mocked; no GPU or live servers required.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tests.conftest import _make_vllm


async def _async_iter(items):
    for item in items:
        yield item


# ===========================================================================
# 1. VLLMClient — usage / sampling params in get_timings()
# ===========================================================================


def _wire_response(client, sse_lines):
    mock_response = AsyncMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.aiter_lines = lambda: _async_iter(sse_lines)
    mock_response.aclose = AsyncMock()

    mock_client = AsyncMock()
    mock_client.build_request = MagicMock(return_value=MagicMock())
    mock_client.send.return_value = mock_response
    client._client = mock_client
    return mock_client


class TestVLLMUsageTimings:
    @pytest.mark.asyncio
    async def test_usage_chunk_surfaces_tokens_and_params(self):
        client = _make_vllm()
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":7,'
            '"prompt_tokens_details":{"cached_tokens":30}}}',
            "data: [DONE]",
        ]
        mock_client = _wire_response(client, sse_lines)

        tokens = []
        async for tok in client.chat_stream(
            [{"role": "user", "content": "hi"}],
            temperature=0.1,
            max_tokens=80,
            top_p=0.9,
            repetition_penalty=1.2,
        ):
            tokens.append(tok)

        assert tokens == ["Hello", " world"]

        # stream_options requested in the request body
        sent_payload = mock_client.build_request.call_args.kwargs["json"]
        assert sent_payload["stream_options"] == {"include_usage": True}

        t = client.get_timings()
        # existing keys preserved
        assert t["tokens"] == 2
        assert "total_s" in t and "first_token_s" in t
        # new keys
        assert t["prompt_tokens"] == 42
        assert t["completion_tokens"] == 7
        assert t["cached_tokens"] == 30
        assert t["finish_reason"] == "stop"
        assert t["temperature"] == 0.1
        assert t["max_tokens"] == 80
        assert t["top_p"] == 0.9
        assert t["repetition_penalty"] == 1.2

    @pytest.mark.asyncio
    async def test_cached_tokens_top_level_fallback(self):
        client = _make_vllm()
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"x"}}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,'
            '"cached_tokens":2}}',
            "data: [DONE]",
        ]
        _wire_response(client, sse_lines)
        async for _ in client.chat_stream([{"role": "user", "content": "hi"}]):
            pass
        t = client.get_timings()
        assert t["cached_tokens"] == 2
        assert t["prompt_tokens"] == 5
        assert t["completion_tokens"] == 1

    @pytest.mark.asyncio
    async def test_no_usage_chunk_yields_none_no_crash(self):
        client = _make_vllm()
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" again"}}]}',
            "data: [DONE]",
        ]
        _wire_response(client, sse_lines)

        tokens = []
        async for tok in client.chat_stream(
            [{"role": "user", "content": "hi"}], temperature=0.5, max_tokens=32
        ):
            tokens.append(tok)

        assert tokens == ["Hello", " again"]
        t = client.get_timings()
        assert t["tokens"] == 2
        assert t["prompt_tokens"] is None
        assert t["completion_tokens"] is None
        assert t["cached_tokens"] is None
        assert t["finish_reason"] is None
        # sampling params still captured from the call args
        assert t["temperature"] == 0.5
        assert t["max_tokens"] == 32


# ===========================================================================
# 2. Qwen3ASR — audio quality + detected_lang in get_timings()
# ===========================================================================


class TestQwen3ASRTimings:
    def _make_asr(self):
        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR.__new__(Qwen3ASR)
        asr._base_url = "http://localhost:8003"
        asr._model = "test"
        asr._sample_rate = 16000
        asr._max_tokens = 512
        asr._chunks = []
        return asr

    def test_timings_empty_before_finalize(self):
        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR(base_url="http://x", sample_rate_hz=16000)
        t = asr.get_timings()
        for k in ("duration_s", "rms", "peak", "clip_pct", "detected_lang"):
            assert k in t
            assert t[k] is None

    @pytest.mark.asyncio
    async def test_finalize_computes_quality_and_lang(self):
        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR(base_url="http://x", sample_rate_hz=16000)

        # Synthetic audio: 8000 samples (0.5s @ 16kHz). Half at +0.5, some clipped.
        n = 8000
        audio = np.full(n, 0.5, dtype=np.float32)
        # 80 samples clipped at >= 0.99 → clip_pct = 80/8000 = 0.01
        audio[:80] = 1.0
        peak_expected = 1.0
        rms_expected = float(np.sqrt(np.mean(audio**2)))

        await asr.start_stream()
        await asr.feed_audio(audio)

        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json = MagicMock(
            return_value={"choices": [{"message": {"content": "language <fr><asr_text>bonjour"}}]}
        )
        asr._client = MagicMock()
        asr._client.post = AsyncMock(return_value=mock_resp)

        transcript = await asr.finalize()
        assert transcript == "bonjour"

        t = asr.get_timings()
        assert t["duration_s"] == pytest.approx(n / 16000, rel=1e-6)
        assert t["rms"] == pytest.approx(rms_expected, rel=1e-4)
        assert t["peak"] == pytest.approx(peak_expected, rel=1e-6)
        assert t["clip_pct"] == pytest.approx(0.01, rel=1e-6)
        assert t["detected_lang"] == "fr"

    @pytest.mark.asyncio
    async def test_finalize_no_audio_safe(self):
        from src.asr.qwen3 import Qwen3ASR

        asr = Qwen3ASR(base_url="http://x", sample_rate_hz=16000)
        await asr.start_stream()
        out = await asr.finalize()
        assert out == ""
        # still callable, returns Nones
        t = asr.get_timings()
        assert t["duration_s"] is None


# ===========================================================================
# 3. Qwen3TTS — voice + sample_rate in get_timings()
# ===========================================================================


class TestQwen3TTSTimings:
    @pytest.mark.asyncio
    async def test_voice_and_sample_rate_surfaced(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._voice = "hrag"
        tts._language = "English"
        tts._base_url = "http://localhost:8013"
        tts._timings = {}
        tts._stream_supported = True
        tts._active_response = None

        chunk = np.zeros(600, dtype=np.int16).tobytes()
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {"X-Sample-Rate": "24000"}
        mock_response.aiter_bytes = lambda: _async_iter([chunk])
        mock_response.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.build_request = MagicMock(return_value=MagicMock())
        mock_client.send = AsyncMock(return_value=mock_response)
        tts._client = mock_client

        async for _ in tts._synthesize_streaming("hi"):
            pass

        t = tts.get_timings()
        # existing keys preserved
        assert "chunks" in t and "total_samples" in t
        # first_audio_s is the key the orchestrator reads for per-turn TTFA;
        # assert it's surfaced (numeric) so a rename can't silently break it.
        assert t.get("first_audio_s") is not None
        assert isinstance(t["first_audio_s"], (int, float))
        # new keys
        assert t["voice"] == "hrag"
        assert t["sample_rate"] == 24000

    @pytest.mark.asyncio
    async def test_sample_rate_defaults_to_24000(self):
        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._voice = "aiden"
        tts._language = "English"
        tts._base_url = "http://localhost:8014"
        tts._timings = {}
        tts._stream_supported = True
        tts._active_response = None

        chunk = np.zeros(600, dtype=np.int16).tobytes()
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.headers = {}  # no X-Sample-Rate
        mock_response.aiter_bytes = lambda: _async_iter([chunk])
        mock_response.aclose = AsyncMock()

        mock_client = MagicMock()
        mock_client.build_request = MagicMock(return_value=MagicMock())
        mock_client.send = AsyncMock(return_value=mock_response)
        tts._client = mock_client

        async for _ in tts._synthesize_streaming("hi"):
            pass

        t = tts.get_timings()
        assert t["voice"] == "aiden"
        assert t["sample_rate"] == 24000

    @pytest.mark.asyncio
    async def test_batch_fallback_surfaces_voice_and_sample_rate(self):
        """The batch/fallback path reports voice + sample_rate like streaming."""
        import io
        import wave

        from src.tts.qwen3_tts import Qwen3TTS

        tts = Qwen3TTS.__new__(Qwen3TTS)
        tts._voice = "hrag"
        tts._language = "English"
        tts._base_url = "http://localhost:8013"
        tts._timings = {}
        tts._stream_supported = False
        tts._active_response = None

        # Build a minimal 16kHz int16 mono WAV so the header sets sr != 24000
        # and the resample branch runs.
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(1600, dtype=np.int16).tobytes())
        wav_bytes = buf.getvalue()

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.content = wav_bytes

        mock_client = MagicMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        tts._client = mock_client

        async for _ in tts._synthesize_batch("hi"):
            pass

        t = tts.get_timings()
        assert t["voice"] == "hrag"
        assert t["sample_rate"] == 16000
