"""Characterization tests for the providers-stream-timings refactor.

These tests pin the *current observable output* of two soon-to-be-refactored
seams so the refactor can be proven byte-identical:

  1. VLLMClient.chat_stream — yielded tokens, captured timings, and
     cancellation behavior (the inner token-yielding loop is being extracted
     into a private async-generator helper).

  2. TTS provider get_timings() key sets — kokoro, qwen3_tts (streaming +
     batch) each build their timing dict from a shared builder. The timing
     dict is a metrics CONTRACT. These tests freeze each provider's exact
     key set.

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
# 1. VLLMClient.chat_stream — tokens / timings / cancellation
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
    return mock_client, mock_response


# Exact key set chat_stream writes into self._timings.
_VLLM_TIMING_KEYS = {
    "total_s",
    "first_token_s",
    "generation_s",
    "tokens",
    "tokens_per_sec",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "finish_reason",
    "temperature",
    "max_tokens",
    "top_p",
    "repetition_penalty",
}


class TestVLLMChatStreamCharacterization:
    @pytest.mark.asyncio
    async def test_tokens_timings_and_keyset(self):
        client = _make_vllm()
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}',
            'data: {"choices":[],"usage":{"prompt_tokens":42,"completion_tokens":7,'
            '"prompt_tokens_details":{"cached_tokens":30}}}',
            "data: [DONE]",
        ]
        _wire_response(client, sse_lines)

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

        t = client.get_timings()
        # Exact contract: no key added/removed/renamed.
        assert set(t.keys()) == _VLLM_TIMING_KEYS
        assert t["tokens"] == 2
        assert t["prompt_tokens"] == 42
        assert t["completion_tokens"] == 7
        assert t["cached_tokens"] == 30
        assert t["finish_reason"] == "stop"
        assert t["temperature"] == 0.1
        assert t["max_tokens"] == 80
        assert t["top_p"] == 0.9
        assert t["repetition_penalty"] == 1.2
        assert t["first_token_s"] is not None
        assert t["generation_s"] is not None
        assert t["tokens_per_sec"] is not None

    @pytest.mark.asyncio
    async def test_no_tokens_yields_none_generation_and_keyset(self):
        client = _make_vllm()
        sse_lines = [
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',  # no content
            "data: [DONE]",
        ]
        _wire_response(client, sse_lines)

        tokens = []
        async for tok in client.chat_stream([{"role": "user", "content": "hi"}]):
            tokens.append(tok)

        assert tokens == []
        t = client.get_timings()
        assert set(t.keys()) == _VLLM_TIMING_KEYS
        assert t["tokens"] == 0
        assert t["first_token_s"] is None
        assert t["generation_s"] is None
        assert t["tokens_per_sec"] is None

    @pytest.mark.asyncio
    async def test_aclose_called_and_active_cleared(self):
        client = _make_vllm()
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"x"}}]}',
            "data: [DONE]",
        ]
        _, mock_response = _wire_response(client, sse_lines)

        async for _ in client.chat_stream([{"role": "user", "content": "hi"}]):
            pass

        mock_response.aclose.assert_awaited()
        assert client._active_response is None

    @pytest.mark.asyncio
    async def test_cancel_during_stream_closes_active_response(self):
        """cancel() mid-iteration aborts the in-flight response (mixin behavior)."""
        client = _make_vllm()
        # Many content lines so the stream is "in flight" when we cancel.
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"a"}}]}',
            'data: {"choices":[{"delta":{"content":"b"}}]}',
            'data: {"choices":[{"delta":{"content":"c"}}]}',
            "data: [DONE]",
        ]
        _, mock_response = _wire_response(client, sse_lines)

        agen = client.chat_stream([{"role": "user", "content": "hi"}])
        first = await agen.__anext__()
        assert first == "a"
        assert client._active_response is mock_response

        await client.cancel()
        mock_response.aclose.assert_awaited()
        await agen.aclose()


# ===========================================================================
# 2. TTS provider get_timings() key sets — the metrics CONTRACT
# ===========================================================================

# Frozen key sets captured from the CURRENT code. The refactor must not
# change any of these.
_KOKORO_KEYS = {
    "total_s",
    "first_token_s",
    "first_audio_s",
    "model_generation_s",
    "model_tokens",
}

_QWEN3_STREAMING_KEYS = {
    "total_s",
    "first_audio_s",
    "first_token_s",
    "model_generation_s",
    "model_tokens",
    "chunks",
    "total_samples",
    "voice",
    "sample_rate",
}

_QWEN3_BATCH_KEYS = {
    "total_s",
    "first_token_s",
    "first_audio_s",
    "model_generation_s",
    "model_tokens",
    "voice",
    "sample_rate",
}


class TestKokoroTimingKeyset:
    @pytest.mark.asyncio
    async def test_keyset_frozen(self):
        import io
        import wave

        from src.tts.kokoro import KokoroTTS

        tts = KokoroTTS.__new__(KokoroTTS)
        tts._voice = "af_heart"
        tts._speed = 1.0
        tts._base_url = "http://localhost:8012"
        tts._timings = {}

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(np.zeros(2400, dtype=np.int16).tobytes())
        wav_bytes = buf.getvalue()

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.content = wav_bytes

        mock_client = MagicMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        tts._client = mock_client

        async for _ in tts.synthesize_stream("hi"):
            pass

        assert set(tts.get_timings().keys()) == _KOKORO_KEYS


class TestQwen3TimingKeysets:
    @pytest.mark.asyncio
    async def test_streaming_keyset_frozen(self):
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

        assert set(tts.get_timings().keys()) == _QWEN3_STREAMING_KEYS

    @pytest.mark.asyncio
    async def test_batch_keyset_frozen(self):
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

        assert set(tts.get_timings().keys()) == _QWEN3_BATCH_KEYS
