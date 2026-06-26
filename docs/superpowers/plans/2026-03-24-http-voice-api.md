# HTTP Voice API + Thin Client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add HTTP endpoints (`/api/chat`, `/api/asr`, `/api/tts`) to the voice agent server and a push-to-talk client script, enabling any device to use the full speech-to-speech pipeline over plain HTTP without WebRTC.

**Architecture:** Three new FastAPI endpoints on the existing server create per-request provider instances (ASR, LLM, TTS) to avoid shared mutable state with the WebRTC orchestrator. A thin client script records mic audio, POSTs to `/api/chat`, and plays back the response. Server does all ML work; client only needs `sounddevice`, `httpx`, `numpy`.

**Tech Stack:** FastAPI (existing), httpx, numpy, torchaudio (server-side resampling), sounddevice (client-side audio I/O)

**Spec:** `docs/superpowers/specs/2026-03-24-http-voice-api-design.md`

---

## File Structure

| File | Responsibility |
|------|---------------|
| `src/web/api.py` | **New.** HTTP API endpoint handlers (`/api/chat`, `/api/asr`, `/api/tts`) + audio helpers (WAV decode, resample, encode) |
| `src/web/server.py` | **Modify.** Mount the API router, pass `model_config` |
| `src/main.py` | **Modify.** Build `model_config` dict from config, pass to `create_app()` |
| `tests/test_api.py` | **New.** Unit tests for the HTTP API endpoints using FastAPI TestClient |
| `scripts/talk.py` | **New.** Push-to-talk client for Mac/Linux |

The API endpoints go in a separate `src/web/api.py` module rather than crowding `server.py`. The server just mounts the router.

---

### Task 1: Audio helper functions

Build the WAV decode/encode/resample utilities that all three endpoints need.

**Files:**
- Create: `src/web/api.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: Write failing tests for audio helpers**

```python
# tests/test_api.py
import io
import wave
import numpy as np
import pytest


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Helper: encode float32 samples to WAV bytes."""
    buf = io.BytesIO()
    pcm = (samples * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_decode_wav_16k():
    """Decode a 16kHz WAV — should return float32 array at 16kHz."""
    from src.web.api import decode_wav
    audio = np.random.randn(16000).astype(np.float32) * 0.5
    wav_bytes = _make_wav_bytes(audio, 16000)
    result, sr = decode_wav(wav_bytes)
    assert sr == 16000
    assert result.dtype == np.float32
    assert len(result) == 16000


def test_decode_wav_48k_resamples():
    """Decode a 48kHz WAV — should resample to 16kHz."""
    from src.web.api import decode_wav
    audio = np.random.randn(48000).astype(np.float32) * 0.5
    wav_bytes = _make_wav_bytes(audio, 48000)
    result, sr = decode_wav(wav_bytes)
    assert sr == 16000
    assert abs(len(result) - 16000) < 100  # approximately 1s at 16kHz


def test_decode_wav_rejects_too_long():
    """Audio longer than 30s should raise ValueError."""
    from src.web.api import decode_wav
    audio = np.zeros(16000 * 31, dtype=np.float32)  # 31 seconds
    wav_bytes = _make_wav_bytes(audio, 16000)
    with pytest.raises(ValueError, match="30"):
        decode_wav(wav_bytes)


def test_encode_wav():
    """Encode float32 PCM to WAV bytes."""
    from src.web.api import encode_wav
    audio = np.random.randn(24000).astype(np.float32) * 0.5
    wav_bytes = encode_wav(audio, sample_rate=24000)
    # Verify it's a valid WAV
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == 24000
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.web.api'`

- [ ] **Step 3: Implement audio helpers**

```python
# src/web/api.py
"""HTTP API endpoints for the voice agent pipeline.

Provides /api/chat, /api/asr, /api/tts — stateless endpoints that create
per-request provider instances so they can run safely alongside the
WebRTC orchestrator pipeline.
"""

from __future__ import annotations

import base64
import io
import logging
import time
import wave

import numpy as np

log = logging.getLogger(__name__)

MAX_AUDIO_SECONDS = 30
TARGET_SAMPLE_RATE = 16000


def decode_wav(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to float32 numpy array, resample to 16kHz.

    Returns (audio_16k_float32, 16000).
    Raises ValueError if audio exceeds MAX_AUDIO_SECONDS.
    """
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        n_channels = wf.getnchannels()
        raw = wf.readframes(n_frames)

    duration = n_frames / sr
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio too long: {duration:.1f}s (max {MAX_AUDIO_SECONDS}s)")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    # Stereo to mono
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    # Resample to 16kHz if needed
    if sr != TARGET_SAMPLE_RATE:
        import torch
        import torchaudio
        tensor = torch.from_numpy(audio).unsqueeze(0)
        audio = torchaudio.transforms.Resample(sr, TARGET_SAMPLE_RATE)(tensor).squeeze(0).numpy()

    return audio, TARGET_SAMPLE_RATE


def encode_wav(audio: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encode float32 audio to 16-bit PCM WAV bytes."""
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/api.py tests/test_api.py
git commit -m "feat(api): add WAV decode/encode/resample helpers"
```

---

### Task 2: `/api/asr` endpoint

The simplest endpoint — accepts WAV audio, returns transcript.

**Files:**
- Modify: `src/web/api.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing test for /api/asr**

Append to `tests/test_api.py`:

```python
from unittest.mock import AsyncMock, patch


@pytest.fixture
def model_config():
    return {
        "asr_url": "http://localhost:8003",
        "asr_model": "Qwen/Qwen3-ASR-1.7B",
        "llm_url": "http://localhost:8011",
        "llm_model": "Qwen/Qwen3-32B-AWQ",
        "tts_url": "http://localhost:8010",
        "tts_model": "canopylabs/orpheus-3b-0.1-ft",
        "tts_voice": "tara",
        "tts_device": "cpu",
    }


@pytest.fixture
def app(model_config):
    from src.web.api import create_api_router
    from fastapi import FastAPI
    app = FastAPI()
    app.include_router(create_api_router(model_config))
    return app


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient
    return TestClient(app)


def test_api_asr(client, model_config):
    """POST /api/asr with audio returns transcript."""
    audio = np.random.randn(16000).astype(np.float32) * 0.1
    wav_bytes = _make_wav_bytes(audio, 16000)

    with patch("src.web.api.Qwen3ASR") as MockASR:
        mock_asr = AsyncMock()
        mock_asr.finalize.return_value = "hello world"
        MockASR.return_value = mock_asr

        resp = client.post("/api/asr", files={"audio": ("test.wav", wav_bytes, "audio/wav")})

    assert resp.status_code == 200
    data = resp.json()
    assert data["transcript"] == "hello world"
    mock_asr.start_stream.assert_called_once()
    mock_asr.feed_audio.assert_called_once()
    mock_asr.finalize.assert_called_once()
    mock_asr.close.assert_called_once()


def test_api_asr_rejects_long_audio(client):
    """POST /api/asr rejects audio > 30s."""
    audio = np.zeros(16000 * 31, dtype=np.float32)
    wav_bytes = _make_wav_bytes(audio, 16000)

    resp = client.post("/api/asr", files={"audio": ("test.wav", wav_bytes, "audio/wav")})
    assert resp.status_code == 413
    assert resp.json()["code"] == "AUDIO_TOO_LONG"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py::test_api_asr -v`
Expected: FAIL — `ImportError` or `AttributeError` (router not defined yet)

- [ ] **Step 3: Implement /api/asr endpoint and router factory**

Add to `src/web/api.py`:

```python
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from src.asr.qwen3 import Qwen3ASR


def create_api_router(model_config: dict) -> APIRouter:
    """Create the /api router with per-request provider instances."""
    router = APIRouter(prefix="/api")

    @router.post("/asr")
    async def api_asr(audio: UploadFile = File(...)):
        """Transcribe uploaded audio via ASR."""
        wav_bytes = await audio.read()
        try:
            audio_np, sr = decode_wav(wav_bytes)
        except ValueError as e:
            return JSONResponse({"error": str(e), "code": "AUDIO_TOO_LONG"}, status_code=413)
        except Exception as e:
            return JSONResponse({"error": f"Invalid audio: {e}", "code": "AUDIO_INVALID"}, status_code=400)

        asr = Qwen3ASR(
            base_url=model_config["asr_url"],
            model=model_config["asr_model"],
        )
        try:
            await asr.start_stream()
            await asr.feed_audio(audio_np)
            transcript = await asr.finalize()
        except Exception as e:
            return JSONResponse({"error": f"ASR failed: {e}", "code": "ASR_FAILED"}, status_code=502)
        finally:
            await asr.close()

        return {"transcript": transcript}

    return router
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/api.py tests/test_api.py
git commit -m "feat(api): add POST /api/asr endpoint"
```

---

### Task 3: `/api/tts` endpoint

Accepts JSON text, returns WAV audio bytes.

**Files:**
- Modify: `src/web/api.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing test for /api/tts**

Append to `tests/test_api.py`:

```python
def test_api_tts(client, model_config):
    """POST /api/tts with text returns WAV audio."""

    async def fake_synth(text):
        yield np.random.randn(2400).astype(np.float32) * 0.1
        yield np.random.randn(2400).astype(np.float32) * 0.1

    with patch("src.web.api.OrpheusTTS") as MockTTS:
        mock_tts = AsyncMock()
        mock_tts.synthesize_stream = fake_synth
        mock_tts.output_sample_rate.return_value = 24000
        MockTTS.return_value = mock_tts

        resp = client.post("/api/tts", json={"text": "hello", "voice": "tara"})

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    # Verify valid WAV
    buf = io.BytesIO(resp.content)
    with wave.open(buf, "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 4800  # 2 chunks of 2400
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py::test_api_tts -v`
Expected: FAIL

- [ ] **Step 3: Implement /api/tts endpoint**

Add to the `create_api_router` function in `src/web/api.py`:

```python
from fastapi import Response
from pydantic import BaseModel
from src.tts.orpheus import OrpheusTTS


class TTSRequest(BaseModel):
    text: str
    voice: str | None = None


# Inside create_api_router():

    @router.post("/tts")
    async def api_tts(req: TTSRequest):
        """Synthesize text to speech, return WAV audio."""
        voice = req.voice or model_config.get("tts_voice", "tara")

        tts = OrpheusTTS(
            base_url=model_config["tts_url"],
            model=model_config["tts_model"],
            voice=voice,
            device=model_config.get("tts_device", "cpu"),
        )
        try:
            chunks = []
            async for pcm in tts.synthesize_stream(req.text):
                chunks.append(pcm)
            if not chunks:
                return JSONResponse({"error": "TTS produced no audio", "code": "TTS_FAILED"}, status_code=502)
            audio = np.concatenate(chunks)
            wav_bytes = encode_wav(audio, sample_rate=24000)
            return Response(content=wav_bytes, media_type="audio/wav")
        except Exception as e:
            return JSONResponse({"error": f"TTS failed: {e}", "code": "TTS_FAILED"}, status_code=502)
        finally:
            await tts.close()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/api.py tests/test_api.py
git commit -m "feat(api): add POST /api/tts endpoint"
```

---

### Task 4: `/api/chat` endpoint

The main endpoint — full pipeline: audio -> ASR -> LLM -> TTS -> audio.

**Files:**
- Modify: `src/web/api.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing test for /api/chat**

Append to `tests/test_api.py`:

```python
def test_api_chat(client, model_config):
    """POST /api/chat runs full pipeline: audio -> ASR -> LLM -> TTS -> audio."""
    audio = np.random.randn(16000).astype(np.float32) * 0.1
    wav_bytes = _make_wav_bytes(audio, 16000)

    async def fake_chat_stream(messages, **kwargs):
        for token in ["Hello", " there", "!"]:
            yield token

    async def fake_synth(text):
        yield np.random.randn(2400).astype(np.float32) * 0.1

    with patch("src.web.api.Qwen3ASR") as MockASR, \
         patch("src.web.api.VLLMClient") as MockLLM, \
         patch("src.web.api.OrpheusTTS") as MockTTS:

        mock_asr = AsyncMock()
        mock_asr.finalize.return_value = "test input"
        MockASR.return_value = mock_asr

        mock_llm = AsyncMock()
        mock_llm.chat_stream = fake_chat_stream
        MockLLM.return_value = mock_llm

        mock_tts = AsyncMock()
        mock_tts.synthesize_stream = fake_synth
        mock_tts.output_sample_rate.return_value = 24000
        MockTTS.return_value = mock_tts

        resp = client.post(
            "/api/chat",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
            data={"history": "[]"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["transcript"] == "test input"
    assert data["response"] == "Hello there!"
    assert "audio_base64" in data
    assert "latency" in data
    assert data["latency"]["total_ms"] > 0

    # Verify base64 decodes to valid WAV
    wav = base64.b64decode(data["audio_base64"])
    buf = io.BytesIO(wav)
    with wave.open(buf, "rb") as wf:
        assert wf.getframerate() == 24000


def test_api_chat_with_history(client, model_config):
    """Conversation history is passed to LLM."""
    audio = np.random.randn(16000).astype(np.float32) * 0.1
    wav_bytes = _make_wav_bytes(audio, 16000)
    history = json.dumps([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])

    captured_messages = []

    async def capture_chat_stream(messages, **kwargs):
        captured_messages.extend(messages)
        yield "ok"

    async def fake_synth(text):
        yield np.random.randn(2400).astype(np.float32) * 0.1

    with patch("src.web.api.Qwen3ASR") as MockASR, \
         patch("src.web.api.VLLMClient") as MockLLM, \
         patch("src.web.api.OrpheusTTS") as MockTTS:

        mock_asr = AsyncMock()
        mock_asr.finalize.return_value = "what is 2+2"
        MockASR.return_value = mock_asr

        mock_llm = AsyncMock()
        mock_llm.chat_stream = capture_chat_stream
        MockLLM.return_value = mock_llm

        mock_tts = AsyncMock()
        mock_tts.synthesize_stream = fake_synth
        MockTTS.return_value = mock_tts

        resp = client.post(
            "/api/chat",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
            data={"history": history},
        )

    assert resp.status_code == 200
    # Should have: system prompt + history (2) + new user message = 4 messages
    assert len(captured_messages) == 4
    assert captured_messages[0]["role"] == "system"
    assert captured_messages[-1] == {"role": "user", "content": "what is 2+2"}
```

Add `import base64, json` to the test file imports.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py::test_api_chat -v`
Expected: FAIL

- [ ] **Step 3: Implement /api/chat endpoint**

Add to the `create_api_router` function in `src/web/api.py`:

```python
from src.llm.vllm_client import VLLMClient
from src.llm.prompts import SYSTEM_PROMPT


# Inside create_api_router():

    @router.post("/chat")
    async def api_chat(
        audio: UploadFile = File(...),
        history: str | None = None,
        voice: str | None = None,
    ):
        """Full pipeline: audio -> ASR -> LLM -> TTS -> audio + text."""
        # Decode audio
        wav_bytes = await audio.read()
        try:
            audio_np, sr = decode_wav(wav_bytes)
        except ValueError as e:
            return JSONResponse({"error": str(e), "code": "AUDIO_TOO_LONG"}, status_code=413)
        except Exception as e:
            return JSONResponse({"error": f"Invalid audio: {e}", "code": "AUDIO_INVALID"}, status_code=400)

        t_start = time.perf_counter()

        # ASR
        asr = Qwen3ASR(base_url=model_config["asr_url"], model=model_config["asr_model"])
        try:
            t0 = time.perf_counter()
            await asr.start_stream()
            await asr.feed_audio(audio_np)
            transcript = await asr.finalize()
            asr_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            return JSONResponse({"error": f"ASR failed: {e}", "code": "ASR_FAILED"}, status_code=502)
        finally:
            await asr.close()

        if not transcript.strip():
            return {"transcript": "", "response": "", "audio_base64": "", "latency": {"asr_ms": round(asr_ms), "total_ms": round(asr_ms)}}

        # Build messages
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            try:
                messages.extend(json.loads(history))
            except (json.JSONDecodeError, TypeError):
                pass
        messages.append({"role": "user", "content": transcript})

        # LLM
        llm = VLLMClient(base_url=model_config["llm_url"], model=model_config["llm_model"])
        try:
            t0 = time.perf_counter()
            tokens = []
            async for token in llm.chat_stream(messages):
                tokens.append(token)
            response_text = "".join(tokens)
            llm_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            return JSONResponse({"error": f"LLM failed: {e}", "code": "LLM_FAILED"}, status_code=502)
        finally:
            await llm.close()

        # TTS
        tts_voice = voice or model_config.get("tts_voice", "tara")
        tts = OrpheusTTS(
            base_url=model_config["tts_url"],
            model=model_config["tts_model"],
            voice=tts_voice,
            device=model_config.get("tts_device", "cpu"),
        )
        try:
            t0 = time.perf_counter()
            chunks = []
            async for pcm in tts.synthesize_stream(response_text):
                chunks.append(pcm)
            tts_ms = (time.perf_counter() - t0) * 1000
        except Exception as e:
            return JSONResponse({"error": f"TTS failed: {e}", "code": "TTS_FAILED"}, status_code=502)
        finally:
            await tts.close()

        audio_b64 = ""
        if chunks:
            audio_out = np.concatenate(chunks)
            wav_bytes_out = encode_wav(audio_out, sample_rate=24000)
            audio_b64 = base64.b64encode(wav_bytes_out).decode("ascii")

        total_ms = (time.perf_counter() - t_start) * 1000

        return {
            "transcript": transcript,
            "response": response_text,
            "audio_base64": audio_b64,
            "latency": {
                "asr_ms": round(asr_ms),
                "llm_ms": round(llm_ms),
                "tts_ms": round(tts_ms),
                "total_ms": round(total_ms),
            },
        }
```

Add `import json` to the top of `src/web/api.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/web/api.py tests/test_api.py
git commit -m "feat(api): add POST /api/chat full pipeline endpoint"
```

---

### Task 5: Wire API into the server

Mount the API router in the existing FastAPI app and pass config from `main.py`.

**Files:**
- Modify: `src/web/server.py`
- Modify: `src/main.py`

- [ ] **Step 1: Update `create_app()` to accept and mount the API router**

In `src/web/server.py`, add the `model_config` parameter and mount the router:

```python
# Add import at top
from src.web.api import create_api_router

# Update create_app signature:
def create_app(
    rtc_handler: WebRTCAudioHandler,
    broadcaster: WebEventBroadcaster,
    model_ports: dict[str, int] | None = None,
    model_config: dict | None = None,
) -> FastAPI:
    app = FastAPI(title="Voice Agent")
    _model_ports = model_ports or {}

    # Mount HTTP API if config provided
    if model_config:
        app.include_router(create_api_router(model_config))

    # ... rest of existing routes unchanged ...
```

- [ ] **Step 2: Update `run_web()` in `main.py` to build and pass `model_config`**

In `src/main.py`, add after `model_ports` dict (around line 170):

```python
    model_config = {
        "asr_url": f"http://localhost:{config.asr.options.get('port', 8003)}",
        "asr_model": config.asr.model,
        "llm_url": f"http://localhost:{config.llm.options.get('port', 8011)}",
        "llm_model": config.llm.model,
        "tts_url": f"http://localhost:{config.tts.options.get('port', 8010)}",
        "tts_model": config.tts.model,
        "tts_voice": config.tts.options.get("voice", "tara"),
        "tts_device": config.tts.device,
    }
    app = create_app(rtc_handler, broadcaster, model_ports, model_config)
```

- [ ] **Step 3: Run existing tests to verify nothing broke**

Run: `pytest tests/ -v`
Expected: All existing tests PASS

- [ ] **Step 4: Commit**

```bash
git add src/web/server.py src/main.py
git commit -m "feat(api): wire HTTP API router into server and main"
```

---

### Task 6: Push-to-talk client

The thin Mac/Linux client. Only deps: `sounddevice`, `httpx`, `numpy`.

**Files:**
- Create: `scripts/talk.py`

- [ ] **Step 1: Write the client script**

```python
#!/usr/bin/env python3
"""Push-to-talk voice agent client.

Records audio from your microphone, sends it to the voice agent server,
prints the transcript and response, and plays back the agent's audio.

Dependencies: pip install sounddevice httpx numpy

Usage:
    python scripts/talk.py --server 192.168.1.100:8088
    python scripts/talk.py --server localhost:8088 --no-audio
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import wave
import threading

import httpx
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000


def record_until_enter() -> np.ndarray:
    """Record from mic until Enter is pressed. Returns float32 16kHz mono."""
    chunks = []
    stop = threading.Event()

    def callback(indata, frames, time_info, status):
        if not stop.is_set():
            chunks.append(indata[:, 0].copy())

    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=1024, callback=callback)
    stream.start()
    input()  # Block until Enter
    stop.set()
    stream.stop()
    stream.close()

    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks)


def audio_to_wav(audio: np.ndarray) -> bytes:
    """Encode float32 audio to WAV bytes."""
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_wav_b64(audio_b64: str):
    """Decode base64 WAV and play through speakers."""
    if not audio_b64:
        return
    wav_bytes = base64.b64decode(audio_b64)
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    sd.play(audio, samplerate=sr)
    sd.wait()


def main():
    parser = argparse.ArgumentParser(description="Push-to-talk voice agent client")
    parser.add_argument("--server", default="localhost:8088", help="Server host:port")
    parser.add_argument("--voice", default=None, help="TTS voice (default: server config)")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio playback")
    parser.add_argument("--no-tls", action="store_true", help="Use http instead of https")
    args = parser.parse_args()

    scheme = "http" if args.no_tls else "https"
    base_url = f"{scheme}://{args.server}"
    history: list[dict] = []

    print(f"Voice Agent — Push to Talk")
    print(f"Server: {base_url}")
    print(f"Press Enter to start recording, Enter again to send.")
    print(f"Type 'q' + Enter to quit.\n")

    client = httpx.Client(verify=False, timeout=httpx.Timeout(60.0, read=None))

    while True:
        line = input("[Press ENTER to talk] ")
        if line.strip().lower() == "q":
            break

        print("Recording... (press ENTER to stop)")
        audio = record_until_enter()
        duration = len(audio) / SAMPLE_RATE
        if duration < 0.3:
            print("Too short, try again.\n")
            continue
        print(f"Recorded {duration:.1f}s, sending...")

        wav_bytes = audio_to_wav(audio)
        data = {"history": json.dumps(history[-20:])}  # Truncate to last 20 messages
        if args.voice:
            data["voice"] = args.voice

        try:
            resp = client.post(
                f"{base_url}/api/chat",
                files={"audio": ("recording.wav", wav_bytes, "audio/wav")},
                data=data,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            print(f"Error: {e}\n")
            continue

        result = resp.json()
        transcript = result.get("transcript", "")
        response = result.get("response", "")
        latency = result.get("latency", {})

        print(f"\nYou:   {transcript}")
        print(f"Agent: {response}")
        if latency:
            print(f"       [ASR {latency.get('asr_ms', '?')}ms | LLM {latency.get('llm_ms', '?')}ms | TTS {latency.get('tts_ms', '?')}ms | Total {latency.get('total_ms', '?')}ms]")

        if transcript:
            history.append({"role": "user", "content": transcript})
        if response:
            history.append({"role": "assistant", "content": response})

        if not args.no_audio and result.get("audio_base64"):
            play_wav_b64(result["audio_base64"])

        print()

    client.close()
    print("Bye!")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify script syntax and help**

Run: `python scripts/talk.py --help`
Expected: Shows usage with `--server`, `--voice`, `--no-audio`, `--no-tls` options

- [ ] **Step 3: Commit**

```bash
git add scripts/talk.py
git commit -m "feat: add push-to-talk client script (scripts/talk.py)"
```

---

### Task 7: Integration smoke test

Verify everything works end-to-end with the real servers (requires Docker containers running).

**Files:**
- None (manual test)

- [ ] **Step 1: Test /api/asr with curl**

```bash
# Generate a test WAV (1s of silence)
python -c "
import numpy as np, wave, io
pcm = np.zeros(16000, dtype=np.int16)
with wave.open('/tmp/test.wav', 'wb') as wf:
    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
    wf.writeframes(pcm.tobytes())
"
curl -k -X POST https://localhost:8088/api/asr -F audio=@/tmp/test.wav
```

Expected: `{"transcript": ""}` (silence produces empty transcript)

- [ ] **Step 2: Test /api/tts with curl**

```bash
curl -k -X POST https://localhost:8088/api/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you?"}' \
  -o /tmp/tts_output.wav
file /tmp/tts_output.wav
```

Expected: `RIFF (little-endian) data, WAVE audio, Microsoft PCM, 16 bit, mono 24000 Hz`

- [ ] **Step 3: Test /api/chat with curl**

```bash
# Use the TTS output as input (feed agent's voice back through the pipeline)
curl -k -X POST https://localhost:8088/api/chat \
  -F audio=@/tmp/tts_output.wav \
  -F 'history=[]' | python -m json.tool
```

Expected: JSON with non-empty `transcript`, `response`, `audio_base64`, and `latency`

- [ ] **Step 4: Test push-to-talk client (from Mac)**

```bash
python scripts/talk.py --server <gpu-server-ip>:8088
```

Expected: Record audio, see transcript + response, hear agent speak

- [ ] **Step 5: Commit any fixes discovered during smoke testing**
