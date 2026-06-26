# HTTP Voice API + Thin Client

**Date:** 2026-03-24
**Status:** Draft (rev 2 — post architecture review)

## Problem

The current voice agent only works through WebRTC (browser) or native mic/speakers on the GPU server. We need a way to test and use the full speech-to-speech pipeline from any device (Mac, phone, webapp) over plain HTTP. WebRTC is unstable with aiortc and adds unnecessary complexity for testing.

## Design

### Server: Three HTTP endpoints on the existing FastAPI app

All endpoints are added to `src/web/server.py` alongside the existing WebRTC/WebSocket routes. No new ML code.

#### Concurrency model: per-request provider instances

The ASR, LLM, and TTS providers are **stateful** — `Qwen3ASR` buffers audio chunks in `self._chunks`, `OrpheusTTS` and `VLLMClient` track `self._active_response`. These cannot be shared across concurrent requests or with the running orchestrator (which uses the same providers for the WebRTC flow).

**Solution:** Each HTTP request creates fresh provider instances. These are lightweight HTTP clients — the heavy state (models, GPUs) lives in the vLLM Docker containers, not in these Python objects.

To avoid creating a new TCP connection pool per request, `create_app()` receives a **config dict** with model URLs/names, and each endpoint instantiates providers using a shared `httpx.AsyncClient`:

```python
def create_app(
    rtc_handler: WebRTCAudioHandler,
    broadcaster: WebEventBroadcaster,
    model_ports: dict[str, int] | None = None,
    model_config: dict | None = None,  # {asr_url, asr_model, llm_url, llm_model, tts_url, tts_model, tts_voice}
) -> FastAPI:
```

Inside each endpoint handler:
```python
asr = Qwen3ASR(base_url=model_config["asr_url"], model=model_config["asr_model"])
# ... use asr ... asr is garbage collected after request
```

This keeps the HTTP API completely isolated from the WebRTC orchestrator pipeline.

#### `POST /api/chat` — Full pipeline

Accepts user audio, runs ASR -> LLM -> TTS, returns agent text + audio.

```
Request:
  Content-Type: multipart/form-data
  Fields:
    audio: WAV file (16kHz mono preferred; server resamples if needed via torchaudio)
    history: JSON string — conversation history array (optional)
             [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    voice: TTS voice name (optional, default: server config)

  Limits:
    Max audio duration: 30 seconds (rejects with 413 if longer)

Response (success):
  Content-Type: application/json
  {
    "transcript": "what the user said",
    "response": "what the agent said",
    "audio_base64": "<base64-encoded 24kHz mono PCM16 WAV>",
    "latency": {
      "asr_ms": 83,
      "llm_ms": 670,
      "tts_ms": 164,
      "total_ms": 917
    }
  }

Response (error):
  Content-Type: application/json
  Status: 4xx/5xx
  {"error": "description", "code": "ERROR_CODE"}

Error codes:
  AUDIO_TOO_LONG    — audio exceeds 30s (413)
  AUDIO_INVALID     — cannot decode WAV (400)
  ASR_EMPTY         — ASR returned empty transcript (200, with empty transcript)
  ASR_FAILED        — ASR server error (502)
  LLM_FAILED        — LLM server error (502)
  TTS_FAILED        — TTS server error (502)
  LLM_TIMEOUT       — LLM took >30s (504)
```

The response includes `audio_base64` — the full TTS audio as a base64-encoded WAV. This keeps it a single request/response with no streaming complexity. For a short agent response (~2-5s audio), the base64 payload is ~100-300KB.

**Why base64 in JSON here but raw WAV on `/api/tts`?** `/api/chat` must return both text metadata (transcript, response, latency) and audio in one response. JSON is the natural envelope. `/api/tts` only returns audio, so raw WAV with `Content-Type: audio/wav` is simpler and avoids 33% base64 overhead.

**Why not stream the audio?** Streaming would reduce time-to-first-audio, but adds client complexity. For the initial use case (test tool, push-to-talk) this is unnecessary. Streaming can be added later.

**Implementation:** The endpoint creates a one-shot pipeline:
1. Decode the uploaded WAV, validate duration <= 30s
2. Resample to 16kHz if needed (using `torchaudio`, already a server dependency)
3. Create fresh `Qwen3ASR` instance, call `start_stream()` / `feed_audio()` / `finalize()`
4. Build message history from `history` field, append user transcript
5. Create fresh `VLLMClient`, call `chat_stream()`, collect full response (timeout: 30s)
6. Create fresh `OrpheusTTS`, call `synthesize_stream()`, collect all PCM chunks
7. Encode PCM to 24kHz mono PCM16 WAV, base64 encode
8. Return JSON with transcript, response text, audio, and latency

#### `POST /api/asr` — Transcription only

```
Request:
  Content-Type: multipart/form-data
  Fields:
    audio: WAV file (max 30s)

Response:
  Content-Type: application/json
  {"transcript": "what the user said"}
```

#### `POST /api/tts` — Text-to-speech only

```
Request:
  Content-Type: application/json
  {"text": "Hello world", "voice": "tara"}

Response:
  Content-Type: audio/wav
  <WAV bytes — 24kHz mono PCM16>
```

### Client: `scripts/talk.py`

A ~100-line Python script that runs on any machine with a mic and speakers.

**Dependencies:** `sounddevice`, `httpx`, `numpy` (no PyTorch, no ML libs)

**Flow:**
```
loop:
  1. Wait for user to press Enter
  2. Record mic audio (16kHz mono) until Enter pressed again
  3. Encode as WAV bytes in memory
  4. POST to /api/chat with audio + conversation history
  5. Print: "You: {transcript}"
  6. Print: "Agent: {response}"
  7. Decode audio_base64, play through speakers via sounddevice
  8. Append user/assistant messages to history
  9. Print latency breakdown
```

**Conversation state:** Kept entirely client-side as a list of message dicts. Sent with each `/api/chat` request. Server is stateless — no sessions. History is truncated client-side to last 20 messages to keep payloads bounded.

**Usage:**
```bash
pip install sounddevice httpx numpy
python scripts/talk.py --server 192.168.1.100:8088

# Options:
#   --server HOST:PORT   GPU server address (default: localhost:8088)
#   --voice tara         TTS voice (default: tara)
#   --no-audio           Skip audio playback (text only)
```

### Integration with existing code

```
src/main.py:create_providers() → providers for orchestrator (unchanged)
src/main.py:run_web()          → passes model_config dict to create_app()
src/web/server.py:create_app() → /api/* endpoints create per-request providers from config
```

The orchestrator continues using its own provider instances for the WebRTC flow. The HTTP endpoints are fully isolated — no shared mutable state.

### File changes

| File | Change |
|------|--------|
| `src/web/server.py` | Add `/api/chat`, `/api/asr`, `/api/tts` endpoints with per-request providers |
| `src/main.py` | Build `model_config` dict from config, pass to `create_app()` |
| `scripts/talk.py` | New file — push-to-talk client (Mac/Linux/any) |

### What this enables

- Test the full pipeline from any device with `curl` + `aplay`
- Push-to-talk from Mac with zero ML dependencies
- Phone/webapp clients — just HTTP + JSON + WAV
- Automated testing without WebRTC instability
- Multiple concurrent clients (per-request provider isolation)
- CI/CD pipeline testing (send WAV, validate response text)

### What this does NOT change

- The existing WebRTC browser flow is untouched
- The orchestrator/VAD/interruption system is not involved (these endpoints are one-shot, not streaming)
- No new model loading or GPU changes
