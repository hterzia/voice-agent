# Phone Gateway Design Spec

**Date:** 2026-03-27
**Status:** Draft
**Scope:** Android phone telephony integration — inbound/outbound calls via ADB over USB

---

## 1. Overview

Add phone call capability to the voice agent. A rooted Android phone connected via USB acts as the telephony modem. The server controls the phone entirely through ADB — answering/placing calls, capturing/injecting audio, and managing the call lifecycle.

**Two modes:**

- **Inbound:** Phone rings → server starts models → answers after 10s → AI converses with caller
- **Outbound:** Agent or user triggers `POST /call` → server starts models → places call → AI pursues a goal on behalf of the user

The entire system runs containerized via Docker Compose. The phone gateway is a lightweight container with USB passthrough. Model servers (ASR/LLM/TTS) are existing GPU containers managed on-demand by the gateway.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  Docker Compose                                                      │
│                                                                      │
│  ┌─────────────────────────┐    ┌──────────────────────────────┐    │
│  │  phone-gateway           │    │  GPU Model Servers           │    │
│  │  (Dockerfile.phone)      │    │                              │    │
│  │                          │    │  ASR  Qwen3-ASR-1.7B (GPU 0) ──► :8003        │    │
│  │  PhoneGateway daemon     │    │  LLM  Qwen3-14B-AWQ  (GPU 0) ──► :8011        │    │
│  │  • ADB call control      │    │  TTS  Qwen3-TTS-1.7B (GPU 0) ──► :8013        │    │
│  │  • Model lifecycle       │    │                              │    │
│  │  • REST API :8089        │    │  (started/stopped on-demand  │    │
│  │                          │    │   by gateway via docker sock) │    │
│  │  PhoneAudioBridge        │    │                              │    │
│  │  • tinycap/tinyplay      │    └──────────────────────────────┘    │
│  │  • Resample + AGC        │                                        │
│  │  • janus queues          │                                        │
│  │                          │                                        │
│  │  Orchestrator (existing) │                                        │
│  │  • VAD → ASR → LLM → TTS│                                        │
│  └────────────┬─────────────┘                                        │
│               │ USB passthrough (/dev/bus/usb)                       │
└───────────────┼──────────────────────────────────────────────────────┘
                │
        ┌───────┴───────┐
        │  Android Phone │
        │  (rooted, SIM) │
        └───────────────┘
```

---

## 3. New Files

```
src/telephony/
├── __init__.py
├── adb.py                 # ADBController
├── bridge.py              # PhoneAudioBridge
├── gateway.py             # PhoneGateway daemon + REST API
├── prompts.py             # Prompt templates + GoalWatcher + CompletionSignalFilter
├── hold.py                # HoldAudioProvider protocol + WavFileHoldAudio
├── dtmf.py                # DTMF tone generation
├── hold_detector.py       # HoldDetector (suppresses pipeline during hold music)
├── timeout.py             # CallTimeoutManager (max duration, idle, loop detection)
├── call_classifier.py     # CallStateClassifier (voicemail/error/IVR/human detection)
config/
└── phone.yaml             # Phone-specific configuration
assets/
└── hold.wav               # Default hold audio
Dockerfile.phone           # Lightweight container (no GPU)
```

**Modified files (minimal, additive changes only):**

```
src/main.py                    # Add --phone flag + run_phone() entrypoint
src/pipeline/orchestrator.py   # Add HoldDetector feed in VAD loop
                               # Add CompletionSignalFilter in LLM token loop
                               # Add DTMF detection before TTS
docker-compose.yml             # Add phone-gateway service
pyproject.toml                 # Add [phone] optional dependency group
```

---

## 4. ADBController (`src/telephony/adb.py`)

Async wrapper over ADB shell commands. All phone interaction goes through this single class.

```python
class ADBController:
    def __init__(self, device_id: str | None = None)

    # Call control
    async def get_call_state(self) -> CallState     # IDLE / RINGING / OFFHOOK / UNKNOWN
    async def get_caller_id(self) -> str
    async def answer_call(self) -> None              # keyevent 5
    async def place_call(self, number: str) -> None  # am start ACTION_CALL
    async def hang_up(self) -> None                  # keyevent 6

    # Device management
    async def keep_awake(self, enabled: bool) -> None
    async def is_connected(self) -> bool
    async def is_rooted(self) -> bool

    # Audio (long-running subprocesses)
    async def start_capture(self, card, device, rate, channels) -> Process
    async def start_playback(self, card, device, rate, channels) -> Process

    # ALSA discovery
    async def list_sound_cards(self) -> str
    async def list_pcm_devices(self) -> str
    async def dump_mixer(self, card: int) -> str

    # Low-level
    async def shell(self, cmd: str, timeout: float = 5.0) -> str
```

### Design decisions

- **Every `shell()` call has a 5-second timeout** via `asyncio.wait_for`. If ADB hangs (common after USB reconnect), the gateway doesn't freeze.
- **Defensive parsing** of `dumpsys telephony.registry` — regex with fallback string matching. Returns `UNKNOWN` on parse failure rather than crashing.
- **`keep_awake(True)`** runs `svc power stayon true` + `settings put global stay_on_while_plugged_in 3` to prevent Android from suspending USB audio processes mid-call.
- `start_capture` / `start_playback` return long-running `asyncio.subprocess.Process` objects. Timeouts are handled by the bridge's read/write loops, not on the process itself.

### Error types

```python
class ADBTimeoutError(Exception): ...
class ADBCommandError(Exception): ...
```

The gateway uses consecutive failure counting (3 failures = "disconnected") with 5-second backoff to avoid spamming a dead ADB connection.

---

## 5. PhoneAudioBridge (`src/telephony/bridge.py`)

Bridges ADB audio streams to the existing janus queues the Orchestrator reads/writes.

```python
class PhoneAudioBridge:
    def __init__(self, adb, capture_queue, playback_queue, phone_config, state_manager)
    async def start(self, capture_enabled: bool = False) -> None
    async def stop(self) -> None
    def enable_capture(self) -> None

    @property
    def is_healthy(self) -> bool
        # Both subprocesses alive AND both async tasks running

    on_disconnect: Callable | None   # callback to gateway
```

### Capture loop (phone → pipeline)

```
tinycap stdout
  → skip 44-byte WAV header (tinycap emits WAV header before PCM data)
  → read 320 bytes per frame (20ms @ 8kHz s16le mono)
  → if not capture_enabled: discard but keep reading (prevent pipe backup)
  → if state == SPEAKING: discard (echo prevention)
  → DC offset removal
  → torchaudio.transforms.Resample(8000, 16000)
  → AutomaticGainControl normalization (reuse from src/preprocessing/agc.py)
  → convert to float32 numpy
  → accumulate into 512-sample chunks (matching config.audio.chunk_samples)
  → capture_queue.async_q.put()
```

### Playback loop (pipeline → phone)

```
playback_queue.async_q.get()
  → if state.stop_playback is set: drain queue, write silence
  → torchaudio.transforms.Resample(24000, 8000)
  → convert float32 → int16 bytes
  → chunk into 320-byte frames
  → write to tinyplay stdin
  → absolute-time pacing: next_send = start_time + frames_written * (frame_duration_ms / 1000)
```

### Design decisions

- **torchaudio for resampling** (not audioop). `audioop.ratecv` has no anti-aliasing filter — 24kHz→8kHz decimation causes destructive aliasing. `torchaudio.transforms.Resample` uses Kaiser-windowed sinc filtering. Already a project dependency, same pattern as `src/web/rtc.py`.
- **Pipe buffer reduction** via `fcntl.F_SETPIPE_SZ` to 4096 bytes (~256ms) on tinyplay's stdin. Default 64KB pipe buffer = 4 seconds of audio that defeats barge-in.
- **Echo prevention**: capture loop discards frames when `state == SPEAKING`. This makes phone calls half-duplex (no barge-in during AI speech). Full-duplex requires hardware AEC verification per phone model — deferred to v2.
- **Subprocess death detection**: both loops have `finally` blocks that set `self._running = False` and call `self.on_disconnect()`. The gateway decides whether to restart or tear down.

### Shutdown sequence

```python
async def stop(self):
    self._running = False
    # 1. Kill remote processes on phone FIRST
    await self.adb.shell("pkill -f tinycap; pkill -f tinyplay")
    # 2. Kill local ADB client processes with 2s timeout
    for proc in [self._capture_proc, self._playback_proc]:
        if proc and proc.returncode is None:
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=2.0)
    # 3. Drain queues to prevent orchestrator processing stale audio
    self._drain_queues()
```

Remote `pkill` first because killing the local `adb` process does NOT kill the remote `tinycap`/`tinyplay` — they become zombies holding the audio HAL, blocking the next call.

---

## 6. PhoneGateway (`src/telephony/gateway.py`)

The always-running daemon. Monitors phone call state, manages model lifecycle, orchestrates call setup/teardown, exposes REST API.

```python
class PhoneGateway:
    def __init__(self, adb, phone_config, app_config)

    async def run(self) -> None          # start monitor loop + REST API
    async def shutdown(self) -> None     # graceful cleanup + signal handlers

    # REST API
    # POST /call          → place outbound call
    # GET  /call/status   → current state
    # GET  /call/result   → outcome of last outbound call
    # POST /hangup        → end active call
    # GET  /health        → gateway + phone + models status
```

### Monitor loop (500ms polling)

```python
async def _monitor_loop(self):
    while self._running:
        async with self._call_lock:    # asyncio.Lock guards all state transitions
            try:
                state = await self.adb.get_call_state()
                self._consecutive_adb_failures = 0
            except ADBTimeoutError:
                self._consecutive_adb_failures += 1
                if self._consecutive_adb_failures >= 3:
                    if self._active_bridge:
                        await self._end_call()
                    await asyncio.sleep(5)  # back off
                continue

            if state == RINGING and self._call_direction == NONE:
                await self._handle_inbound()
            elif state == IDLE and self._call_direction != NONE:
                await self._end_call()
            elif self._active_bridge and not self._active_bridge.is_healthy:
                await self._end_call()

        await asyncio.sleep(0.5)
```

### Inbound call flow

```
t=0s     RINGING detected
         keep_awake(True)
         docker compose up -d (background, non-blocking)

t=0-10s  Wait for models, max 10 seconds
         Check if caller still ringing each second

t=10s    answer_call() regardless of model status
         Start bridge

         If models ready:
           enable_capture() immediately
           Start Orchestrator with inbound prompt
           AI speaks immediately

         If models NOT ready:
           capture_enabled=False (discard audio, prevent stale burst)
           Play hold audio via HoldAudioProvider
           Wait for models to finish
           Cancel hold audio
           Drain queues
           enable_capture()
           Start Orchestrator
```

### Outbound call flow

```
POST /call received
  → reject if call active (409 Conflict)
  → docker compose up --wait (blocking, full model warmup)
  → verify model endpoints respond (health check probe)
  → place_call(number)
  → poll for OFFHOOK (30s timeout, check each second)
     → if timeout: report FAILED "no answer", hang up
  → Start bridge with capture_enabled=True
  → CallStateClassifier scans first transcript
     → if voicemail: FAILED "reached voicemail", hang up
     → if carrier error: FAILED "number not in service", hang up
     → if IVR or human: proceed
  → Create providers with phone overrides (temp=0.3, max_tokens=512)
  → PhoneCallConversationManager with goal-preserving pruning
  → GoalWatcher + CallTimeoutManager registered as hooks
  → Orchestrator.run()
  → Call ends via: goal signal / timeout / other party hangs up / POST /hangup
  → Result stored, available at GET /call/result
```

### Concurrent call rejection

Single phone + single GPU set = one call at a time. Any second inbound call during an active call is hung up immediately. `POST /call` during an active call returns 409. Inbound call during outbound model spin-up is also rejected (tracked via `_call_direction`).

### Model lifecycle management

The gateway controls model containers via Docker socket:

```python
async def _start_models(self):
    proc = await asyncio.create_subprocess_exec(
        "docker", "compose", "up", "-d", "--wait", "asr", "llm", "tts", ...)
    await proc.wait()
    # Verify endpoints actually respond (health check may pass before model loads)
    # Probe all model endpoints (ports read from config, not hardcoded)
    await self._probe_endpoint(f"http://localhost:{config.asr.options['port']}/health", "ASR")
    await self._probe_endpoint(f"http://localhost:{config.llm.options['port']}/health", "LLM")
    await self._probe_endpoint(f"http://localhost:{config.tts.options['port']}/health", "TTS")
```

Configurable auto-stop: after a call ends, models stay running for `auto_stop_delay_s` (default 300s). If no new call arrives, models are stopped to free GPU memory.

### Signal handlers

SIGTERM/SIGINT trigger `shutdown()` which stops the bridge (including remote pkill), stops the orchestrator, and optionally stops models. Prevents zombie tinycap/tinyplay processes when the container is stopped.

---

## 7. Outbound Task Mode

### Prompt template (`src/telephony/prompts.py`)

**Inbound:**

```
You are answering a phone call. Be helpful, concise, and natural.
Keep responses short — this is a phone conversation, not a chat.
```

**Outbound:**

```
You are making a phone call to {company} at {number},
calling on behalf of {caller_name}.

## Your Goal
{goal}

## How to Respond
- Every response must be ONE sentence. Never more.
- For phone menus, respond with ONLY the digit: "1" or "2". Nothing else.
- When you reach a human, say: "Hi, I'm calling on behalf of {caller_name}."
  Then state your goal in one sentence.
- If asked to hold: "Okay." Then say nothing until someone returns.
- When you hear a date, time, or name, repeat it back to confirm.

## Examples
Menu: "Press 1 for appointments, press 2 for billing."
You: "1"

Menu: "Please hold while I transfer you."
You: "Okay."

Receptionist: "Dr. Smith's office, how can I help you?"
You: "Hi, I'm calling on behalf of {caller_name} to check on claim number ABC123."

Receptionist: "Your appointment is March 30th at 2pm."
You: "March 30th at 2pm, got it. Thank you."

## What You Know (use ONLY this information)
{context}

## What You Do NOT Know
If asked for information not listed above, say:
"I don't have that on hand, I'll need to call back with it."
NEVER guess or make up information.

## Ending the Call
When done, say a natural goodbye. Then on a new line write:
DONE: [what was accomplished]
Or if the goal cannot be achieved:
FAILED: [why]
This line will not be spoken — it is a control signal only.
```

### CompletionSignalFilter

Sits in the LLM token streaming loop, before TextFlusher. Buffers the first ~5 tokens of each response to detect if it starts with `DONE:` or `FAILED:`. If detected, suppresses the marker from reaching TTS — the caller never hears it. Uses fuzzy regex matching (case-insensitive, tolerates bracket variations).

```python
class CompletionSignalFilter:
    SIGNAL_RE = re.compile(r"^(DONE|FAILED):\s*(.+)", re.IGNORECASE)
    PARTIAL_RE = re.compile(r"^(D|DO|DON|DONE|F|FA|FAI|FAIL|FAILE|FAILED):?\s*$", re.IGNORECASE)

    def feed(self, token: str) -> str | None:
        """Returns text to pass to TTS, or None to suppress."""
```

Integration point: `orchestrator.py` in the token streaming loop, before `flusher.feed(token)`. When a signal is detected, `CompletionSignalFilter` calls `goal_watcher.on_goal_signal(signal_type, reason)` directly. The DONE/FAILED line is stripped from `full_response` before it goes to conversation history — the LLM should not see its own control signals in context.

### GoalWatcher

Receives goal signal callbacks from `CompletionSignalFilter`. Waits for TTS playback to finish (max 10s), then triggers hangup.

```python
class GoalWatcher:
    def __init__(self, gateway, state_manager):
        self._gateway = gateway
        self._state = state_manager

    async def on_goal_signal(self, signal_type: str, reason: str):
        # Wait for state to return to LISTENING (TTS finished)
        async with asyncio.timeout(10):
            while self._state.state == AgentState.SPEAKING:
                await asyncio.sleep(0.2)
        # Then trigger gateway.hangup()
        await self._gateway.hangup()
```

Callback chain: `CompletionSignalFilter.feed()` detects marker → calls `goal_watcher.on_goal_signal()` → GoalWatcher waits for TTS drain → calls `gateway.hangup()`.

### DTMF Generation (`src/telephony/dtmf.py`)

When the LLM outputs a bare digit (regex `^[0-9*#]$`), generate a DTMF tone and inject it into the playback queue alongside the spoken word. Covers both DTMF-only and speech-enabled IVR systems.

```python
DTMF_FREQS = {
    "1": (697, 1209), "2": (697, 1336), "3": (697, 1477),
    "4": (770, 1209), "5": (770, 1336), "6": (770, 1477),
    "7": (852, 1209), "8": (852, 1336), "9": (852, 1477),
    "0": (941, 1336), "*": (941, 1209), "#": (941, 1477),
}

def generate_dtmf(digit: str, duration_ms=250, sample_rate=24000) -> np.ndarray:
    """Generate a DTMF tone as 24kHz float32 PCM."""
```

Integration point: `orchestrator.py` at `flusher.flush_remaining()`. Single-digit responses don't meet TextFlusher's minimum word threshold (`first_flush_words=2`), so they naturally flow through `flush_remaining()` after the LLM stream ends. The DTMF check is placed at this call site — if the full response is a bare digit, inject the DTMF tone + spoken word ("one", "two") into the playback queue instead of running TTS.

---

## 8. Hold Detection (`src/telephony/hold_detector.py`)

Detects hold music/silence by tracking VAD speech ratio over a rolling window. Hold music fires the VAD continuously (>70% activity over 15+ seconds) — unlike conversational speech which has clear on/off turn patterns.

```python
class HoldDetector:
    def __init__(self, hold_onset_seconds=15.0, speech_ratio_threshold=0.7,
                 hold_exit_silence_seconds=3.0)

    def feed(self, vad_prob: float) -> str:
        """Returns 'hold_start', 'hold_end', 'hold', or 'normal'."""
```

**Integration:** In `orchestrator._vad_asr_loop`, after getting VAD probability:

- `hold_start`: log, record timestamp, suppress ASR/LLM processing
- `hold`: skip all pipeline processing (don't feed ASR, don't trigger speech events)
- `hold_end`: log duration, inject context note into next LLM turn:
  `"[You were on hold for {N} seconds. Someone may be back on the line now.]"`

---

## 9. Call Timeout Manager (`src/telephony/timeout.py`)

Three timeout conditions for outbound calls:

```python
class CallTimeoutManager:
    def __init__(self, max_duration_s=900, idle_timeout_s=60,
                 loop_detection_window=6, loop_similarity_threshold=0.7)

    def on_transcript(self, role: str, text: str) -> None
    def check(self) -> str | None   # returns reason or None
```

- **Absolute max duration** (default 15 min) — hard safety limit
- **Idle timeout** (60s no meaningful exchange) — catches dead air
- **Loop detection** — Jaccard similarity on last 4+ transcripts. Catches "I didn't understand, please try again" loops

On timeout, injects a forced-goodbye system message into the LLM context, allows one more turn for a natural goodbye, then hangs up.

---

## 10. Call State Classifier (`src/telephony/call_classifier.py`)

Scans the first transcript of an outbound call to detect voicemail, carrier errors, or IVR menus.

```python
class CallStateClassifier:
    VOICEMAIL_PHRASES = ["leave a message", "voicemail", "after the tone", ...]
    ERROR_PHRASES = ["not in service", "has been disconnected", ...]

    def classify(self, transcript: str) -> str:
        """Returns 'voicemail', 'error', 'ivr', or 'human'."""
```

On voicemail or error detection, the gateway reports failure immediately and hangs up without engaging the LLM.

---

## 11. Phone-Aware Conversation Management

Separate implementation (not a subclass) because the pruning strategy is fundamentally different from the base `ConversationManager`. The base class drops oldest pairs; phone calls need to preserve the goal (system prompt + first exchange) while compressing the middle. Composition, not inheritance — wraps message list management internally.

```python
class PhoneCallConversationManager:
    def __init__(self, system_prompt: str, max_tokens: int = 3072)
    def add_user(self, content: str) -> None
    def add_assistant(self, content: str) -> None
    def get_messages(self) -> list[dict]
```

- **Never prunes the system prompt** (which contains the goal)
- **Compresses middle turns** every 10 exchanges into a bracketed summary
- **Preserves last 3 turns** (recent context) and first pair (goal context)
- **max_tokens set to `max_model_len - max_tokens - 256` safety margin** (e.g., 4096 - 512 - 256 = 3328)

The Orchestrator receives a `ConversationManager`-compatible object (duck typed, same interface). No changes needed to the Orchestrator — it calls `add_user()`, `add_assistant()`, `get_messages()` which both implementations provide.

---

## 12. Hold Audio (`src/telephony/hold.py`)

Protocol-based, swappable.

```python
class HoldAudioProvider(Protocol):
    async def stream(self) -> AsyncIterator[np.ndarray]:
        """Yield 24kHz float32 PCM chunks. Loops until cancelled."""

class WavFileHoldAudio:
    def __init__(self, path: str = "assets/hold.wav")

class SilenceHoldAudio:
    ...
```

Configurable in `phone.yaml` via `hold.provider` and `hold.wav_path`. Adding new providers (TTS-generated, music stream) requires only implementing the `stream()` method.

---

## 13. Configuration (`config/phone.yaml`)

```yaml
phone:
  # ADB connection
  device_id: null
  poll_interval_ms: 500
  adb_timeout_s: 5
  adb_max_failures: 3

  # Audio format (validated against tinycap WAV header on startup)
  capture_rate: 8000
  capture_channels: 1
  capture_bits: 16
  playback_rate: 8000
  playback_channels: 1
  playback_bits: 16
  frame_duration_ms: 20

  # ALSA (phone-model-specific, discovered via --discover)
  alsa_card: 0
  alsa_capture_device: null
  alsa_playback_device: null

  # VAD tuning for narrowband phone audio
  vad_threshold: 0.50
  min_silence_duration_ms: 1200

  # Echo prevention
  mute_capture_during_playback: true

  # Call behavior
  inbound_answer_delay_s: 10
  outbound_connect_timeout_s: 30
  max_call_duration_s: 900

  # Timeouts (outbound)
  idle_timeout_s: 60
  loop_detection_window: 6

  # Hold audio
  hold:
    provider: "wav"
    wav_path: "assets/hold.wav"

  # Model lifecycle
  models:
    auto_start: true
    auto_stop: false
    auto_stop_delay_s: 300

  # LLM overrides for phone calls
  llm:
    temperature: 0.3
    max_tokens: 512

  # API
  api_port: 8089

  # Device management
  keep_awake: true
```

### Config loading strategy

A `PhoneConfig` dataclass is added to `src/config.py`. `AppConfig` gains an optional `phone: PhoneConfig | None` field (defaults to `None`). `load_config()` gains a third optional parameter for the phone config path. When `--phone` mode is active, `phone.yaml` is loaded; otherwise `phone` remains `None` and no phone-related code is touched.

```python
# src/config.py additions
@dataclass
class PhoneConfig:
    device_id: str | None = None
    poll_interval_ms: int = 500
    adb_timeout_s: int = 5
    capture_rate: int = 8000
    # ... all fields from phone.yaml

@dataclass
class AppConfig:
    audio: AudioConfig
    vad: VADConfig
    # ... existing fields ...
    phone: PhoneConfig | None = None  # only populated in --phone mode
```

---

## 14. Docker Compose Integration

**Note:** The current `docker-compose.yml` has no TTS service — TTS runs as part of the app process or via a separate vLLM instance. For phone mode, a TTS service must be added to docker-compose so the gateway can manage its lifecycle. The service definition depends on which TTS provider is active (Qwen3-TTS, Orpheus, Kokoro). This should be added during implementation based on the active `config/models.yaml`.

```yaml
# Added to docker-compose.yml

  # TTS service (required for phone gateway model lifecycle management)
  tts:
    image: vllm/vllm-openai:v0.18.0
    container_name: voice-agent-tts
    # ... model-specific config from models.yaml
    # ... GPU assignment, health check, etc.

  phone-gateway:
    build:
      context: .
      dockerfile: Dockerfile.phone
    devices:
      - /dev/bus/usb:/dev/bus/usb
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - ./config:/app/config
      - ./assets:/app/assets
    network_mode: host  # exposes all ports including 8089 (gateway API)
    # No depends_on — gateway manages model lifecycle on-demand via docker socket
    restart: unless-stopped
```

```dockerfile
# Dockerfile.phone
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    adb docker-compose-plugin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
COPY src/ src/
RUN pip install ".[phone]"
COPY config/ config/
COPY assets/ assets/

CMD ["python", "-m", "src.main", "--phone"]
```

---

## 15. Entry Point (`src/main.py`)

New `--phone` flag. Providers created per-call (not at startup) because models may not be running yet.

```
python -m src.main --phone              # inbound monitor + REST API
python -m src.main --phone --discover   # ALSA device discovery mode
```

ALSA discovery mode probes the phone, identifies voice call PCM devices, and writes results to `phone.yaml`. Run once per phone model.

### Per-call object lifecycle

A **fresh Orchestrator, AgentStateManager, janus queues, and provider instances** are created for each call. When the call ends, they are all discarded. This avoids stale state between calls and matches the existing pattern where `run_native()` and `run_web()` each create their own Orchestrator.

```python
# Inside PhoneGateway._handle_inbound() or _handle_outbound():
state = AgentStateManager()
capture_q = janus.Queue()
playback_q = janus.Queue(maxsize=0)  # MUST be unbounded — bounded queue deadlocks orchestrator
vad, asr, llm, tts = await self._create_call_providers()

# Phone-specific conversation manager
if direction == CallDirection.OUTBOUND:
    conversation = PhoneCallConversationManager(
        system_prompt=build_outbound_prompt(number, goal, ...),
        max_tokens=config.llm.options["max_model_len"] - 512 - 256,
    )
else:
    conversation = ConversationManager(system_prompt=INBOUND_PROMPT)

# Phone-specific orchestrator extensions
hold_detector = HoldDetector(...)
signal_filter = CompletionSignalFilter(goal_watcher)
timeout_mgr = CallTimeoutManager(...)

orchestrator = Orchestrator(
    config=self._app_config,
    state=state,
    vad=vad, asr=asr, llm=llm, tts=tts,
    capture_queue=capture_q,
    playback_queue=playback_q,
    hooks=CompositeHooks([goal_watcher, timeout_mgr]),  # hook multiplexer
    conversation=conversation,             # NEW optional param (default: None = create internally)
    hold_detector=hold_detector,           # None in native/web (new optional param)
    signal_filter=signal_filter,           # None in native/web (new optional param)
)

bridge = PhoneAudioBridge(adb, capture_q, playback_q, phone_config, state)
```

**Required Orchestrator change:** The current `_pipeline_loop()` creates `ConversationManager` internally (line ~215). This must be refactored so the Orchestrator accepts an optional `conversation` parameter in its constructor. When provided, it uses the passed-in instance; when `None` (native/web modes), it creates one internally as before. This is the only behavioral change to the Orchestrator's initialization — the loop logic stays the same.

### Hook composition

The existing `PipelineHooks` interface supports a single hooks object. Phone mode needs multiple listeners (GoalWatcher, CallTimeoutManager, transcript logger). A `CompositeHooks` class fans out each hook call to all registered listeners:

```python
class CompositeHooks(PipelineHooks):
    def __init__(self, listeners: list[PipelineHooks]): ...
    async def on_transcript(self, role, text):
        for listener in self._listeners:
            await listener.on_transcript(role, text)
    # ... same for on_state_change, on_latency, etc.
```

### Prompt injection

The system prompt is passed to the phone-specific `ConversationManager` (or `PhoneCallConversationManager` for outbound). The Orchestrator receives the conversation manager as a constructor parameter — same pattern as existing modes where `ConversationManager` is created before the Orchestrator and passed in.

---

## 16. Orchestrator Modifications

Three additive changes to `src/pipeline/orchestrator.py`. No existing logic modified.

### 16a. HoldDetector in VAD loop

In `_vad_asr_loop`, after computing VAD probability:

```python
if self._hold_detector is not None:
    hold_status = self._hold_detector.feed(prob)
    if hold_status in ("hold_start", "hold"):
        continue  # suppress ASR/LLM processing during hold
    if hold_status == "hold_end":
        # inject hold-duration context note for next turn
```

`hold_detector` is an optional Orchestrator constructor parameter, defaulting to `None`. The guard ensures zero behavior change in native/web modes. Same pattern applies to `signal_filter` in Section 16b.

### 16b. CompletionSignalFilter in LLM token loop

In `_pipeline_loop`, inside the token streaming loop:

```python
filtered = self._signal_filter.feed(token)
if filtered is None:
    full_response += token
    continue  # suppress from TTS
flush_text = flusher.feed(filtered)
```

CompletionSignalFilter is `None` in native/web modes — no behavior change.

### 16c. DTMF detection before TTS

After full LLM response is assembled, before TTS:

```python
if DTMF_PATTERN.match(full_response.strip()):
    tone = generate_dtmf(full_response.strip())
    await self._playback_q.async_q.put(tone)
    await self._speak(DIGIT_WORDS[full_response.strip()])
else:
    # normal TTS path (existing code)
```

DTMF detection only active when `self._phone_mode` is set.

---

## 17. REST API

Mounted on the gateway container at `:8089`.

### POST /call

```json
Request:
{
    "number": "+18009971654",
    "company": "Cigna",
    "goal": "Check status of claim #ABC123",
    "caller_name": "John Smith",
    "context": "Policy number: XYZ-789. Claim filed March 15.",
    "voice": "tara"
}

Response (202):
{
    "call_id": "uuid-...",
    "status": "placing_call",
    "number": "+18009971654"
}

Response (409 — call already active):
{
    "error": "call_active",
    "current_direction": "inbound"
}
```

### GET /call/status

```json
{
    "call_id": "uuid-...",
    "state": "OFFHOOK",
    "direction": "outbound",
    "duration_seconds": 45,
    "models_running": true,
    "on_hold": false
}
```

### GET /call/result

```json
{
    "call_id": "uuid-...",
    "direction": "outbound",
    "number": "+18009971654",
    "duration_seconds": 184,
    "outcome": "DONE",
    "reason": "Claim approved, payment in 5-7 business days.",
    "transcript": [
        {"role": "user", "text": "Press 1 for claims, press 2 for billing."},
        {"role": "assistant", "text": "1"},
        {"role": "user", "text": "Please hold while I transfer you."},
        {"role": "assistant", "text": "Okay."},
        {"role": "user", "text": "Claims department, how can I help?"},
        {"role": "assistant", "text": "Hi, I'm calling on behalf of John Smith to check on claim ABC123."}
    ]
}
```

### POST /hangup

```json
Response: {"status": "hung_up"}
```

### GET /health

```json
{
    "gateway": "ok",
    "phone": "connected",
    "phone_rooted": true,
    "models": "running",
    "call_state": "IDLE"
}
```

---

## 18. Error Handling Summary

| Scenario | Handling |
|----------|----------|
| ADB hangs | 5s timeout on every command. 3 consecutive failures = "disconnected", back off 5s |
| USB disconnect mid-call | Both bridge loops detect EOF/BrokenPipe, trigger coordinated shutdown |
| Phone goes to sleep | `keep_awake(True)` before every call |
| tinycap/tinyplay dies mid-call | `is_healthy` check in monitor loop, tear down call |
| Caller hangs up during model load | Check call state after model startup, abort if IDLE |
| Models fail to start | Report error, don't answer/place call |
| Stale audio after model spin-up | capture_enabled=False during hold, drain queues before enabling |
| Concurrent call attempt | Reject (hang up inbound, 409 on outbound API) |
| Gateway container stops | SIGTERM handler: pkill remote processes, stop bridge, stop orchestrator |
| Call exceeds max duration | CallTimeoutManager forces goodbye + hangup |
| AI stuck in IVR loop | Loop detection (Jaccard similarity) forces exit |
| Voicemail reached | CallStateClassifier detects, reports FAILED |
| Hold music | HoldDetector suppresses ASR/LLM, injects context note on resume |
| Goal markers in speech | CompletionSignalFilter strips before TTS |

---

## 19. What Stays Unchanged

- All existing providers (VAD, ASR, LLM, TTS implementations)
- Orchestrator core loops (additive changes only, gated by phone_mode flag)
- State machine (AgentStateManager)
- Native mode and Web mode
- All existing tests (179 tests)
- Existing Docker services (ASR, LLM, TTS containers)
- Configuration system (phone.yaml is additive)

---

## 20. Deferred to v2

| Feature | Reason |
|---------|--------|
| TCP socket fallback (BCR-style) | ALSA-only for v1. Fully spec socket protocol before building. |
| Full-duplex phone calls (barge-in) | Requires per-phone hardware AEC verification. Half-duplex is reliable. |
| ASR confidence scoring | Qwen3-ASR doesn't expose logprobs through current integration. |
| Phone audio spectral enhancement | Needs scipy dependency + empirical testing. AGC is sufficient for v1. |
| Multiple concurrent calls | Requires multi-phone support + model server capacity planning. |
| Call recording to file | Privacy/legal complexity. Transcript logging covers the use case. |
| Outbound call scheduling | Can be built on top of the REST API externally. |
