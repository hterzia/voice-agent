"""Tests for src/web/api.py — HTTP API endpoints for the voice pipeline.

Run with:
    PYTHONPATH=/mnt/nvme_fast/workspace/stt .venv/bin/pytest tests/test_api.py -v
"""

from __future__ import annotations

import base64
import io
import json
import wave
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.web.api import create_api_router, decode_wav, encode_wav
from tests.conftest import _make_wav_bytes

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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
    }


@pytest.fixture
def app(model_config):
    application = FastAPI()
    application.include_router(create_api_router(model_config))
    return application


@pytest.fixture
def client(app):
    return TestClient(app)


# ---------------------------------------------------------------------------
# Unit tests: decode_wav / encode_wav
# ---------------------------------------------------------------------------


def test_decode_wav_16k():
    """16kHz WAV should pass through without resampling."""
    samples = np.zeros(16000, dtype=np.float32)  # 1 second of silence
    wav_bytes = _make_wav_bytes(samples, sample_rate=16000)
    audio, sr = decode_wav(wav_bytes)
    assert sr == 16000
    assert audio.dtype == np.float32
    assert len(audio) == pytest.approx(16000, rel=0.05)


def test_decode_wav_48k_resamples():
    """48kHz WAV should be resampled to 16kHz (3x downsample)."""
    samples = np.zeros(48000, dtype=np.float32)  # 1 second of silence at 48kHz
    wav_bytes = _make_wav_bytes(samples, sample_rate=48000)
    audio, sr = decode_wav(wav_bytes)
    assert sr == 16000
    assert audio.dtype == np.float32
    # ~1 second worth of 16kHz samples
    assert len(audio) == pytest.approx(16000, rel=0.05)


def test_decode_wav_rejects_too_long():
    """Audio longer than 30 seconds should raise ValueError."""
    # 31 seconds at 16kHz
    samples = np.zeros(16000 * 31, dtype=np.float32)
    wav_bytes = _make_wav_bytes(samples, sample_rate=16000)
    with pytest.raises(ValueError, match="30"):
        decode_wav(wav_bytes)


def test_encode_wav():
    """encode_wav should produce valid WAV bytes for float32 audio."""
    audio = np.random.uniform(-0.5, 0.5, 8000).astype(np.float32)
    wav_bytes = encode_wav(audio, sample_rate=16000)
    assert isinstance(wav_bytes, bytes)
    # Parse back and verify
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf) as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == len(audio)


# ---------------------------------------------------------------------------
# Endpoint tests: POST /api/asr
# ---------------------------------------------------------------------------


def test_api_asr(client):
    """POST /api/asr with a WAV file should return a transcript."""
    samples = np.zeros(8000, dtype=np.float32)
    wav_bytes = _make_wav_bytes(samples, sample_rate=16000)

    mock_asr = AsyncMock()
    mock_asr.start_stream = AsyncMock()
    mock_asr.feed_audio = AsyncMock(return_value=None)
    mock_asr.finalize = AsyncMock(return_value="hello world")
    mock_asr.close = AsyncMock()

    with patch("src.web.api.Qwen3ASR", return_value=mock_asr):
        response = client.post(
            "/api/asr",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "hello world"


def test_api_asr_rejects_long_audio(client):
    """POST /api/asr with audio > 30s should return 413."""
    samples = np.zeros(16000 * 31, dtype=np.float32)  # 31 seconds
    wav_bytes = _make_wav_bytes(samples, sample_rate=16000)

    response = client.post(
        "/api/asr",
        files={"audio": ("long.wav", wav_bytes, "audio/wav")},
    )

    assert response.status_code == 413
    data = response.json()
    assert data["code"] == "AUDIO_TOO_LONG"


# ---------------------------------------------------------------------------
# Endpoint tests: POST /api/tts
# ---------------------------------------------------------------------------


def test_api_tts(client):
    """POST /api/tts with text should return WAV bytes."""
    # Produce a small audio chunk to yield from the mock
    chunk = np.zeros(240, dtype=np.float32)

    async def mock_synthesize_stream(text):
        yield chunk

    mock_tts = MagicMock()
    mock_tts.synthesize_stream = mock_synthesize_stream
    mock_tts.output_sample_rate = MagicMock(return_value=24000)
    mock_tts.close = AsyncMock()

    with patch("src.web.api.create_tts_provider", return_value=mock_tts):
        response = client.post(
            "/api/tts",
            json={"text": "Hello there", "voice": "tara"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    # Should be valid WAV bytes
    buf = io.BytesIO(response.content)
    with wave.open(buf) as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2


# ---------------------------------------------------------------------------
# Endpoint tests: POST /api/chat
# ---------------------------------------------------------------------------


def test_api_chat(client):
    """POST /api/chat should run ASR→LLM→TTS and return full result."""
    samples = np.zeros(8000, dtype=np.float32)
    wav_bytes = _make_wav_bytes(samples, sample_rate=16000)

    # ASR mock
    mock_asr = AsyncMock()
    mock_asr.start_stream = AsyncMock()
    mock_asr.feed_audio = AsyncMock(return_value=None)
    mock_asr.finalize = AsyncMock(return_value="what time is it")
    mock_asr.close = AsyncMock()

    # LLM mock — streaming
    async def mock_chat_stream(messages, **kwargs):
        yield "It is "
        yield "noon."

    mock_llm = MagicMock()
    mock_llm.chat_stream = mock_chat_stream
    mock_llm.close = AsyncMock()

    # TTS mock — streaming
    chunk = np.zeros(240, dtype=np.float32)

    async def mock_synthesize_stream(text):
        yield chunk

    mock_tts = MagicMock()
    mock_tts.synthesize_stream = mock_synthesize_stream
    mock_tts.output_sample_rate = MagicMock(return_value=24000)
    mock_tts.close = AsyncMock()

    with (
        patch("src.web.api.Qwen3ASR", return_value=mock_asr),
        patch("src.web.api.VLLMClient", return_value=mock_llm),
        patch("src.web.api.create_tts_provider", return_value=mock_tts),
    ):
        response = client.post(
            "/api/chat",
            data={
                "history": json.dumps([]),
                "voice": "tara",
            },
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "what time is it"
    assert data["response"] == "It is noon."
    assert "audio_base64" in data
    # Verify audio_base64 is valid base64-encoded WAV
    wav_decoded = base64.b64decode(data["audio_base64"])
    buf = io.BytesIO(wav_decoded)
    with wave.open(buf) as wf:
        assert wf.getnchannels() == 1
    # Verify latency keys
    assert "latency" in data
    latency = data["latency"]
    assert "asr_ms" in latency
    assert "llm_ms" in latency
    assert "tts_ms" in latency
    assert "total_ms" in latency


def test_api_chat_with_history(client):
    """POST /api/chat should include conversation history + system prompt in LLM call."""
    samples = np.zeros(8000, dtype=np.float32)
    wav_bytes = _make_wav_bytes(samples, sample_rate=16000)

    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]

    # ASR mock
    mock_asr = AsyncMock()
    mock_asr.start_stream = AsyncMock()
    mock_asr.feed_audio = AsyncMock(return_value=None)
    mock_asr.finalize = AsyncMock(return_value="tell me more")
    mock_asr.close = AsyncMock()

    # LLM mock — capture messages passed to it
    captured_messages: list[dict] = []

    async def mock_chat_stream(messages, **kwargs):
        captured_messages.extend(messages)
        yield "Sure thing."

    mock_llm = MagicMock()
    mock_llm.chat_stream = mock_chat_stream
    mock_llm.close = AsyncMock()

    # TTS mock
    chunk = np.zeros(240, dtype=np.float32)

    async def mock_synthesize_stream(text):
        yield chunk

    mock_tts = MagicMock()
    mock_tts.synthesize_stream = mock_synthesize_stream
    mock_tts.output_sample_rate = MagicMock(return_value=24000)
    mock_tts.close = AsyncMock()

    with (
        patch("src.web.api.Qwen3ASR", return_value=mock_asr),
        patch("src.web.api.VLLMClient", return_value=mock_llm),
        patch("src.web.api.create_tts_provider", return_value=mock_tts),
    ):
        response = client.post(
            "/api/chat",
            data={
                "history": json.dumps(history),
                "voice": "tara",
            },
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "tell me more"
    assert data["response"] == "Sure thing."

    # Verify messages passed to LLM: system + history + new user turn
    assert len(captured_messages) >= 4
    assert captured_messages[0]["role"] == "system"
    # System prompt content
    from src.llm.prompts import SYSTEM_PROMPT

    assert captured_messages[0]["content"] == SYSTEM_PROMPT
    # History preserved
    assert captured_messages[1]["role"] == "user"
    assert captured_messages[1]["content"] == "Hi"
    assert captured_messages[2]["role"] == "assistant"
    assert captured_messages[2]["content"] == "Hello!"
    # New user turn appended
    assert captured_messages[3]["role"] == "user"
    assert captured_messages[3]["content"] == "tell me more"


# ---------------------------------------------------------------------------
# Debug routes (src/web/server.py)
# ---------------------------------------------------------------------------


def _web_app():
    from src.web.server import create_app

    return create_app(
        rtc_handler=MagicMock(),
        broadcaster=MagicMock(),
        model_ports={},
        model_config=None,
    )


def test_debug_metrics_summary_route(monkeypatch):
    """GET /debug/metrics/summary returns the MetricsSink summary dict when authorized."""
    monkeypatch.setenv("VA_DEBUG_TOKEN", "secret")
    client = TestClient(_web_app())

    resp = client.get("/debug/metrics/summary", headers={"X-Debug-Token": "secret"})
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, dict)
    assert "n_turns" in data
    assert isinstance(data["n_turns"], int)


def test_debug_endpoints_denied_without_token(monkeypatch):
    """Without VA_DEBUG_TOKEN, a non-loopback (TestClient) request is rejected (403)."""
    monkeypatch.delenv("VA_DEBUG_TOKEN", raising=False)
    client = TestClient(_web_app())
    for path in ("/debug/metrics", "/debug/metrics/summary", "/debug/infra"):
        assert client.get(path).status_code == 403, path


def test_debug_endpoint_rejects_bad_token(monkeypatch):
    monkeypatch.setenv("VA_DEBUG_TOKEN", "secret")
    client = TestClient(_web_app())
    assert client.get("/debug/infra", headers={"X-Debug-Token": "wrong"}).status_code == 403


def test_debug_infra_route_returns_list(monkeypatch):
    """Web /debug/infra returns a JSON list when authorized (parity with phone)."""
    monkeypatch.setenv("VA_DEBUG_TOKEN", "secret")
    client = TestClient(_web_app())
    resp = client.get("/debug/infra", headers={"X-Debug-Token": "secret"})
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


# ---------------------------------------------------------------------------
# /api/chat tool-calling parity (issue #3)
# ---------------------------------------------------------------------------


class _RecordingLLM:
    """Fake VLLMClient that records the messages it receives and emits a reply."""

    def __init__(self, seen, reply=("Hi", " there"), **kwargs):
        self._seen = seen
        self._reply = reply

    async def chat_stream(self, messages, **kwargs):
        self._seen["messages"] = messages
        for tok in self._reply:
            yield tok

    def get_timings(self):
        return {}

    async def close(self):
        self._seen["closed"] = True


async def test_chat_path_wraps_llm_with_tools(monkeypatch):
    """The HTTP /api/chat path must route its LLM through the tool-calling seam
    (parity with Orb WebRTC + phone) — issue #3. Proven by the inner LLM seeing
    the tool-protocol instruction folded into its system prompt."""
    import src.web.api as api
    from src.config import load_settings
    from src.providers import build_tool_registry

    seen: dict = {}
    monkeypatch.setattr(api, "VLLMClient", lambda **kw: _RecordingLLM(seen, **kw))

    cfg = load_settings()
    cfg.tools.enabled = True
    cfg.tools.names = ["weather"]  # constructs without network; won't fire here
    registry = build_tool_registry(cfg)
    assert registry is not None and "weather" in registry.names()

    model_config = {"llm_url": "http://x", "llm_model": "m"}
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
    ]
    resp, _timings = await api._run_llm(
        model_config, messages, tool_registry=registry, tools_cfg=cfg.tools
    )
    assert resp == "Hi there"
    assert seen.get("closed") is True  # per-request inner client was closed
    sys_msg = next(m["content"] for m in seen["messages"] if m["role"] == "system")
    assert "TOOL_CALL:" in sys_msg  # tool protocol injected → wrapped


async def test_chat_path_without_tools_is_bare_passthrough(monkeypatch):
    """With no registry the chat path stays a plain pass-through — no tool
    instruction is injected (backward compatible)."""
    import src.web.api as api

    seen: dict = {}
    monkeypatch.setattr(
        api, "VLLMClient", lambda **kw: _RecordingLLM(seen, reply=("ok",), **kw)
    )

    model_config = {"llm_url": "http://x", "llm_model": "m"}
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "u"}]
    resp, _ = await api._run_llm(model_config, messages)  # no tool_registry
    assert resp == "ok"
    sys_msg = next(m["content"] for m in seen["messages"] if m["role"] == "system")
    assert "TOOL_CALL:" not in sys_msg  # unwrapped — no injection
