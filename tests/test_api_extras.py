"""Additional API endpoint tests — provider switching, edge cases."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.web.api import create_api_router
from tests.conftest import _make_wav_bytes


@pytest.fixture
def model_config():
    return {
        "asr_url": "http://localhost:8003",
        "asr_model": "Qwen/Qwen3-ASR-1.7B",
        "llm_url": "http://localhost:8012",
        "llm_model": "gemma-4-e4b",
        "tts_url": "http://localhost:8013",
        "tts_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "tts_voice": "hrag",
        "tts_device": "cpu",
        "tts_provider": "qwen3-tts",
    }


@pytest.fixture
def client(model_config):
    app = FastAPI()
    app.include_router(create_api_router(model_config))
    return TestClient(app)


# ------------------------------------------------------------------
# TTS provider endpoints
# ------------------------------------------------------------------


def test_get_tts_provider(client, model_config):
    """GET /api/tts-provider returns current provider and available list."""
    resp = client.get("/api/tts-provider")
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "qwen3-tts"
    assert isinstance(data["available"], list)
    ids = [p["id"] for p in data["available"]]
    assert "kokoro" in ids
    assert "qwen3-tts" in ids


def test_set_tts_provider_valid(client, model_config):
    """POST /api/tts-provider with valid provider updates config."""
    resp = client.post("/api/tts-provider", json={"provider": "kokoro"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["provider"] == "kokoro"
    # Config should be updated.
    assert model_config["tts_provider"] == "kokoro"


def test_set_tts_provider_with_voice(client, model_config):
    """POST /api/tts-provider with custom voice."""
    resp = client.post("/api/tts-provider", json={"provider": "kokoro", "voice": "af_bella"})
    assert resp.status_code == 200
    assert resp.json()["voice"] == "af_bella"
    assert model_config["tts_voice"] == "af_bella"


def test_set_tts_provider_invalid(client):
    """POST /api/tts-provider with unknown provider returns 400."""
    resp = client.post("/api/tts-provider", json={"provider": "nonexistent"})
    assert resp.status_code == 400
    assert "Unknown provider" in resp.json()["error"]


# ------------------------------------------------------------------
# ASR edge cases
# ------------------------------------------------------------------


@patch("src.web.api.Qwen3ASR")
def test_asr_empty_wav(MockASR, client):
    """ASR on a very short WAV (near-zero duration) returns empty transcript."""
    instance = AsyncMock()
    instance.finalize = AsyncMock(return_value="")
    instance.close = AsyncMock()
    MockASR.return_value = instance

    # 100 samples at 16kHz = 6ms of audio.
    wav = _make_wav_bytes(np.zeros(100, dtype=np.float32), sample_rate=16000)
    resp = client.post("/api/asr", files={"audio": ("short.wav", wav, "audio/wav")})
    assert resp.status_code == 200
    assert resp.json()["transcript"] == ""


# ------------------------------------------------------------------
# TTS edge cases
# ------------------------------------------------------------------


@patch("src.web.api.create_tts_provider")
def test_tts_short_text(MockTTS, client, model_config):
    """TTS on a single word generates audio."""
    instance = AsyncMock()
    audio = np.random.randn(4800).astype(np.float32) * 0.1

    async def mock_stream(text):
        yield audio

    instance.synthesize_stream = MagicMock(side_effect=lambda t: mock_stream(t))
    instance.output_sample_rate = MagicMock(return_value=24000)
    instance.get_timings = MagicMock(return_value={})
    instance.close = AsyncMock()
    MockTTS.return_value = instance

    resp = client.post("/api/tts", json={"text": "Hi"})
    assert resp.status_code == 200
    assert len(resp.content) > 44  # WAV header + some audio


# ------------------------------------------------------------------
# Chat edge cases
# ------------------------------------------------------------------


@patch("src.web.api.create_tts_provider")
@patch("src.web.api.VLLMClient")
@patch("src.web.api.Qwen3ASR")
def test_chat_empty_history(MockASR, MockLLM, MockTTS, client):
    """Chat with no history field uses empty list."""
    # Mock ASR
    asr = AsyncMock()
    asr.finalize = AsyncMock(return_value="hello")
    asr.close = AsyncMock()
    MockASR.return_value = asr

    # Mock LLM
    llm = AsyncMock()

    async def mock_chat(messages, **kwargs):
        yield "Hi!"

    llm.chat_stream = MagicMock(side_effect=lambda *a, **kw: mock_chat(*a, **kw))
    llm.get_timings = MagicMock(return_value={})
    llm.close = AsyncMock()
    MockLLM.return_value = llm

    # Mock TTS
    tts = AsyncMock()
    audio = np.random.randn(2400).astype(np.float32) * 0.1

    async def mock_synth(text):
        yield audio

    tts.synthesize_stream = MagicMock(side_effect=lambda t: mock_synth(t))
    tts.output_sample_rate = MagicMock(return_value=24000)
    tts.get_timings = MagicMock(return_value={})
    tts.close = AsyncMock()
    MockTTS.return_value = tts

    wav = _make_wav_bytes(np.random.randn(16000).astype(np.float32) * 0.1, sample_rate=16000)
    # Send without explicit history field.
    resp = client.post("/api/chat", files={"audio": ("test.wav", wav, "audio/wav")})
    assert resp.status_code == 200
    data = resp.json()
    assert "response" in data


@patch("src.web.api.create_tts_provider")
@patch("src.web.api.VLLMClient")
@patch("src.web.api.Qwen3ASR")
def test_chat_preserves_history(MockASR, MockLLM, MockTTS, client):
    """Chat passes conversation history to LLM."""
    asr = AsyncMock()
    asr.finalize = AsyncMock(return_value="what color?")
    asr.close = AsyncMock()
    MockASR.return_value = asr

    captured_messages = []

    llm = AsyncMock()

    async def mock_chat(messages, **kwargs):
        captured_messages.extend(messages)
        yield "Blue!"

    llm.chat_stream = MagicMock(side_effect=lambda *a, **kw: mock_chat(*a, **kw))
    llm.get_timings = MagicMock(return_value={})
    llm.close = AsyncMock()
    MockLLM.return_value = llm

    tts = AsyncMock()
    audio = np.random.randn(2400).astype(np.float32) * 0.1

    async def mock_synth(text):
        yield audio

    tts.synthesize_stream = MagicMock(side_effect=lambda t: mock_synth(t))
    tts.output_sample_rate = MagicMock(return_value=24000)
    tts.get_timings = MagicMock(return_value={})
    tts.close = AsyncMock()
    MockTTS.return_value = tts

    wav = _make_wav_bytes(np.random.randn(16000).astype(np.float32) * 0.1, sample_rate=16000)
    history = '[{"role": "user", "content": "pick a color"}, {"role": "assistant", "content": "I like blue"}]'
    resp = client.post(
        "/api/chat",
        files={"audio": ("test.wav", wav, "audio/wav")},
        data={"history": history},
    )
    assert resp.status_code == 200

    # LLM should have received the history messages.
    roles = [m["role"] for m in captured_messages]
    assert "user" in roles
    assert "assistant" in roles
