# Phone Call Test Harness — Design Spec

## Context

We have a working bidirectional VoLTE phone call pipeline (VAD→ASR→LLM→TTS) connected to a rooted Android phone via ADB. We need automated testing to iteratively optimize call quality without requiring a human to answer calls.

## Architecture

### Four Test Modes

**1. `bench`** — Offline pipeline benchmark (already exists)
- Feeds corpus WAVs directly into pipeline via existing `BenchmarkHarness`
- No phone, no network, deterministic
- Use: fast regression on every change

**2. `loopback`** — Pipeline + bridge preprocessing (no real call, no phone needed)
- Applies the same preprocessing as `PhoneAudioBridge._capture_loop()` (resample, DC removal, AGC, 512-sample chunking) to corpus audio, then feeds into `capture_queue`
- Captures TTS output from `playback_queue` and applies playback resampling (24k→48k)
- Does NOT start VoLTE processes or place a call — runs entirely on the server
- Tests: full pipeline + the phone bridge's audio preprocessing chain
- Use: frequent regression testing, validates that preprocessing doesn't degrade quality

**3. `twilio-outbound`** — Phone calls Twilio (real VoLTE)
- Gateway places outbound call to Twilio number via REST API (`POST /call`)
- Twilio auto-answers with `<Connect><Stream>` TwiML
- Server receives AI greeting on WebSocket, sends scripted corpus audio back
- Captures AI responses, measures real e2e latency including cellular
- Use: validates production outbound flow end-to-end

**4. `twilio-inbound`** — Twilio calls phone (real VoLTE)
- Twilio REST API calls the phone's cell number
- Phone auto-answers via ADB (`input keyevent 5`)
- Server sends test audio via WebSocket, captures AI responses
- Use: validates inbound call handling

### Files

```
src/benchmark/phone_runner.py    — PhoneTestRunner: call lifecycle, turn management, result collection
src/benchmark/twilio_bridge.py   — TwilioBridge: WebSocket handler, mulaw codec, audio send/receive
scripts/test_phone_e2e.py        — CLI entry point for all phone test modes
config/twilio.yaml               — Twilio credentials (gitignored)
```

### Reused Components (no changes needed)
- `src/benchmark/harness.py` — BenchmarkHarness (bench mode)
- `src/benchmark/store.py` — BenchmarkStore (SQLite persistence)
- `src/benchmark/corpus.py` — Corpus loading from manifest.yaml
- `src/telephony/gateway.py` — PhoneGateway REST API for call control
- `src/telephony/bridge.py` — PhoneAudioBridge with VoLTE mode
- `src/pipeline/orchestrator.py` — Pipeline (unchanged)

## Detailed Design

### PhoneTestRunner (`src/benchmark/phone_runner.py`)

Orchestrates the full test session across all modes.

```python
class PhoneTestRunner:
    async def run_session(mode, corpus, repeat, config) -> SessionResult
    async def run_bench(corpus, repeat) -> list[CaseResult]     # delegates to BenchmarkHarness
    async def run_loopback(corpus, repeat) -> list[TurnResult]  # ADB bridge inject
    async def run_twilio(mode, corpus, repeat) -> list[TurnResult]  # outbound or inbound
```

**Pre-flight checks** (before any phone mode):
- ADB connected + rooted
- Phone has cellular signal (parse telephony.registry)
- No active call
- VoLTE active
- DEX deployed

**Call state machine** (for twilio modes):
```
IDLE → SETUP → DIALING → CONNECTED → STREAMING → TURN_N → HANGUP → ANALYZING
```
Each state has a timeout. Infra failures (call drop, WebSocket disconnect, ADB loss) are classified separately from test failures.

**Per-turn flow:**
1. Wait for `LISTENING` state (via BenchmarkHooks or WebSocket silence)
2. Send test audio + 1.5× `min_silence_duration_ms` trailing silence
3. Wait for `PROCESSING` state (VAD triggered)
4. Wait for `SPEAKING` state (AI responding)
5. Wait for `LISTENING` state (response complete)
6. Capture response transcript + timing
7. ASR the captured TTS audio for round-trip legibility check

### TwilioBridge (`src/benchmark/twilio_bridge.py`)

Handles Twilio Media Streams WebSocket protocol.

```python
class TwilioBridge:
    async def start_webhook_server(port) -> str  # returns tunnel URL
    async def place_inbound_call(to_number)       # Twilio calls the phone
    async def wait_for_media_stream() -> str       # waits for Twilio WebSocket after call connects
    async def send_audio(pcm_16k: np.ndarray)     # resample→mulaw→base64→WS
    async def receive_audio(timeout) -> np.ndarray # WS→base64→mulaw→resample→PCM
    async def hangup()
    async def stop()
```

**Audio codec chain:**
- Send: 16kHz PCM → resample to 8kHz → encode mulaw → base64 → JSON → WebSocket
- Receive: WebSocket → JSON → base64 → decode mulaw → 8kHz PCM → resample to 16kHz
- Send in 20ms chunks (160 mulaw samples per message) to avoid Twilio buffering artifacts

**Webhook server:**
- FastAPI app on configurable port (default 8765)
- Cloudflare Tunnel exposes it publicly
- TwiML endpoint: returns `<Connect><Stream url="wss://..." /></Connect>` for bidirectional
- WebSocket endpoint: handles `connected`, `start`, `media`, `stop` events
- Tunnel lifecycle managed as async context manager

**Per-call calibration:**
- After WebSocket connects, send a 200ms 1kHz tone burst
- Measure round-trip time when tone appears in received stream
- Store as `twilio_rtt_ms` per call
- Report both raw e2e latency and calibrated (Twilio RTT subtracted)

### Conversation Script Format

Extends the existing `test_webui_e2e.py` pattern:

```yaml
# benchmarks/phone_scenarios/greeting_test.yaml
name: greeting_test
turns:
  - audio: "corpus/short/hello.wav"     # or inline text for TTS generation
    expect_transcript: ["hello", "hi"]   # ASR keywords to validate
    expect_response: ["help", "assist"]  # AI response keywords
    max_latency_ms: 3000
  - audio: "What's the weather like?"
    expect_response: ["weather", "temperature", "forecast"]
    max_latency_ms: 2500
```

### Metrics (stored in existing SQLite)

**Existing metrics** (all modes): TTFA, WER, per-stage timing, total_latency

**Phone-specific metrics in separate `phone_measurements` table** (joined by measurement_id):
- `test_mode` — "bench", "loopback", "twilio-outbound", "twilio-inbound"
- `bridge_startup_ms` — VoLTE process initialization time
- `cellular_rtt_ms` — calibrated Twilio round-trip (null for bench/loopback)
- `carrier_signal_dbm` — phone signal strength at test time
- `tts_round_trip_wer` — WER of ASR(captured_tts) vs original LLM response

This avoids adding nullable columns to the existing measurements table. Existing bench-only workflows are unaffected.

**Separate baselines per mode.** Never compare bench WER to Twilio WER — mulaw 8kHz degrades quality. Each mode has its own baseline identified by `test_mode` in the joined table.

### Flakiness Handling

- Classify failures: `infra_failure` (call drop, WS disconnect, ADB loss) vs `test_failure` (wrong response, high latency)
- Retry infra failures up to 2× with 15-30s random jitter
- Rate-limit Twilio calls: minimum 30s between calls (carrier spam detection)
- Full Twilio suite takes ~25min (22 cases × 30s + gaps). Accept this.
- Run Twilio modes on-demand/nightly, not on every commit

### Audio Logging

Every call produces:
- `{run_id}_{case_id}_sent.wav` — audio sent to phone
- `{run_id}_{case_id}_received.wav` — audio captured from phone
- Stored in `benchmarks/results/audio/` for debugging failed tests

### Config (`config/twilio.yaml`)

```yaml
twilio:
  account_sid: ${TWILIO_ACCOUNT_SID}
  auth_token: ${TWILIO_AUTH_TOKEN}
  phone_number: "+13135550188"
  target_phone: "+13135550177"
  webhook_port: 8765
  tunnel_domain: null  # auto-generated if null
```

Env vars override YAML values.

### CLI

```bash
# Offline pipeline
python scripts/test_phone_e2e.py bench

# Phone bridge loopback
python scripts/test_phone_e2e.py loopback

# Real calls via Twilio
python scripts/test_phone_e2e.py twilio-outbound
python scripts/test_phone_e2e.py twilio-inbound

# Options
python scripts/test_phone_e2e.py twilio-outbound --repeat 3 --suite basic --scenario greeting_test
```

## Integration with optimize.py

Add `mode` field to experiment YAML:

```yaml
name: phone-vad-threshold-sweep
mode: loopback  # or twilio-outbound
params:
  phone.vad_threshold:
    values: [0.3, 0.4, 0.5, 0.6]
constraints:
  time_to_first_audio:
    max: 2.0
    action: fail
```

## Implementation Order

1. SQLite schema extension (`phone_measurements` table) + config/twilio.yaml + credential loading
2. `PhoneTestRunner` — session orchestration, pre-flight, turn management, loopback mode
3. `TwilioBridge` — WebSocket handler, mulaw codec, tunnel management
4. `test_phone_e2e.py` — CLI with all four modes
5. Phone scenario YAML files
6. Integration with optimize.py experiment format
7. End-to-end validation: run all four modes

## Verification

1. `bench` mode: run against existing corpus, compare results to existing benchmark baseline
2. `loopback` mode: start bridge, inject hello.wav, verify ASR transcript + TTS response
3. `twilio-outbound`: gateway calls Twilio number, verify greeting captured, send response, verify AI reply
4. `twilio-inbound`: Twilio calls phone, auto-answer, verify bidirectional conversation
5. All modes: results appear in SQLite, `benchmark analyze` works on them
6. `pytest tests/` still passes (no regressions)
