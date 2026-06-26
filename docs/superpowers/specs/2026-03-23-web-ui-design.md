# Voice Agent Web UI — Design Spec

## Goal

Add a browser-based interface to the voice agent so it can be tested and demoed without local audio hardware. Uses WebRTC for audio transport (browser-native echo cancellation) and WebSocket for real-time pipeline events.

## Architecture

Single FastAPI server serves a vanilla HTML/JS/CSS page. Browser connects via WebRTC for bidirectional audio and WebSocket for event streaming.

```
Browser                           Python Backend (FastAPI)
──────                           ──────────────────────────
getUserMedia() ──WebRTC──→   aiortc extracts PCM frames
                               → feeds into existing janus capture queue
                               → VAD → ASR → LLM → TTS (unchanged)

             ←──WebRTC──    TTS PCM chunks → aiortc audio track → browser speaker

             ←──WebSocket── Real-time events:
                               {type: "state", value: "LISTENING"}
                               {type: "transcript", role: "user", text: "..."}
                               {type: "transcript", role: "agent", text: "..."}
                               {type: "latency", data: {vad_to_asr: 142, ...}}
                               {type: "health", asr: true, llm: true, tts: true}
```

## Backend

### New files

- `src/web/__init__.py`
- `src/web/server.py` — FastAPI app
  - `GET /` — serves index.html
  - `POST /rtc/offer` — WebRTC SDP offer/answer exchange
  - `WS /ws` — WebSocket for real-time events
  - `GET /health` — server health + model server status
- `src/web/rtc.py` — aiortc peer connection management
  - Receives browser audio track, extracts 16kHz PCM frames
  - Pushes frames into janus capture queue (same as sounddevice callback)
  - Creates outbound audio track fed from janus playback queue
  - Handles ICE candidates, connection lifecycle
- `src/web/events.py` — Event broadcaster
  - Holds set of connected WebSocket clients
  - Methods: broadcast_state(), broadcast_transcript(), broadcast_latency(), broadcast_health()
  - Called from orchestrator hooks (no orchestrator changes — uses logging/callback pattern)

### Integration with existing pipeline

The orchestrator already reads from `capture_queue` and writes to `playback_queue`. The web server just provides a different producer/consumer for those queues:

- **sounddevice mode** (`python -m src.main`): capture.py → queue → orchestrator → queue → playback.py
- **web mode** (`python -m src.main --web`): aiortc audio track → queue → orchestrator → queue → aiortc audio track

The `--web` flag in main.py:
- Skips sounddevice AudioCapture/AudioPlayback
- Starts FastAPI + uvicorn instead
- Creates the same janus queues and passes them to both the orchestrator and the WebRTC handler

### Event hooks

To send real-time events without modifying the orchestrator, we add a callback interface:

```python
# src/pipeline/hooks.py
class PipelineHooks:
    async def on_state_change(self, state: AgentState): ...
    async def on_transcript(self, role: str, text: str): ...
    async def on_latency(self, report: dict): ...
```

The orchestrator accepts an optional `hooks` parameter. The web event broadcaster implements this interface.

## Frontend

Single file: `src/web/static/index.html`

### Layout

Split layout with collapsible debug panel:
- **Left/main pane**: Status bar (server health dots), animated orb (state indicator), scrolling transcript
- **Right pane** (collapsible): Latency breakdown, session percentiles, pipeline state, audio level meter
- Dark theme (#0f0f1a background)

### Orb states

| State | Color | Animation |
|-------|-------|-----------|
| LISTENING | Blue (#6366f1) | Gentle pulse |
| PROCESSING | Cyan (#06b6d4) | Faster pulse |
| THINKING | Green (#4ade80) | Ripple outward |
| SPEAKING | Purple (#a855f7) | Wave/breathe |
| INTERRUPTED | Red (#ef4444) | Brief flash, return to LISTENING |
| Disconnected | Gray (#6b7280) | No animation |

### WebRTC setup (JS)

1. `getUserMedia({audio: true})` — get mic stream
2. Create `RTCPeerConnection`
3. Add mic track to peer connection
4. Create SDP offer, POST to `/rtc/offer`
5. Set remote description from server's SDP answer
6. `ontrack` event — play received audio track through `<audio>` element

### WebSocket events (JS)

Connect to `ws://host/ws`, parse JSON messages, update UI:
- `state` → update orb color/animation + state label
- `transcript` → append to chat log, auto-scroll
- `latency` → update debug panel numbers
- `health` → update status dots (green/red)

## Dependencies added

```
fastapi>=0.115
uvicorn>=0.34
aiortc>=1.12
```

## What does NOT change

- Orchestrator pipeline logic
- Model clients (ASR, LLM, TTS)
- Config system
- Existing tests
- Docker Compose (web server runs on host alongside or inside app container)
