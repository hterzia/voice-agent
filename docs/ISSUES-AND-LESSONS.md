# Issues Encountered During Development

A chronological record of bugs, root causes, and fixes encountered while building the voice agent. Each entry documents what happened, why, and what was learned.

---

## 1. Orpheus Prompt Format

*Legacy TTS path — the Orpheus provider has been removed from the codebase (prod TTS is Qwen3-TTS).*

**What happened**: Orpheus TTS generated `<|eot_id|>` immediately and produced no audio tokens. Every request returned an empty response.

**Root cause**: The prompt was sent as raw text (e.g., `"tara: Hello world"`), but Orpheus expects a specific sequence of special tokens wrapping the text. The model's vocabulary includes `custom_token_0` through `custom_token_N` as control tokens with specific semantic roles.

**Fix**: Discovered the correct prompt format by using vLLM's `/tokenize` and `/detokenize` endpoints to inspect how the model's tokenizer handles special tokens. The correct format is:

```
<custom_token_3>{voice}: {text}<|eot_id|><custom_token_4><custom_token_5><custom_token_1>
```

**Lesson**: When a model produces unexpected output, inspect its tokenizer directly. Special tokens are not always documented -- the tokenize/detokenize API endpoints are the source of truth.

---

## 2. SNAC Token Mapping

*Legacy TTS path — SNAC was used only by the now-removed Orpheus provider (prod TTS is Qwen3-TTS).*

**What happened**: `IndexError` in the SNAC decoder. The codebook lookup was receiving index values in the thousands (e.g., 8234) when each codebook layer only has 4096 entries.

**Root cause**: Orpheus produces `custom_token_N` values where N spans across all 3 SNAC layers (0-4095 for layer 0, 4096-8191 for layer 1, 8192-12287 for layer 2). The initial code passed the raw `N - 10` value directly as a codebook index without accounting for the layer structure.

**Fix**: Modular arithmetic. After subtracting the offset (10), compute `flat_idx % 4096` to get the code within its layer:

```python
flat_idx = custom_n - SNAC_CUSTOM_TOKEN_OFFSET  # e.g., 8234 - 10 = 8224
layer = flat_idx // SNAC_CODEBOOK_SIZE           # 8224 // 4096 = 2 (layer 2)
code_in_layer = flat_idx % SNAC_CODEBOOK_SIZE    # 8224 % 4096 = 32
```

**Lesson**: When a model outputs indices into a multi-layer codebook, always verify whether the indices are global (flat across all layers) or local (within a single layer). The SNAC decoder expects local indices.

---

## 3. vLLM max_tokens vs max_model_len

**What happened**: 400 error from the Orpheus vLLM server when requesting `max_tokens=4096`. The error message indicated the request exceeded the model's maximum context length.

**Root cause**: `max_model_len` in the vLLM server config sets the total context window (prompt + completion). If the prompt uses some of that budget (e.g., 200+ tokens for the Orpheus prompt format), requesting `max_tokens=4096` exceeds the 4096 `max_model_len`.

**Fix**: Reduced `max_tokens` to 3800, leaving ~300 tokens of headroom for the prompt.

**Lesson**: `max_tokens` (requested completion length) + prompt length must be <= `max_model_len` (server-side total context). Always leave headroom.

---

## 4. Qwen3 Thinking Mode

**What happened**: The LLM burned all its tokens generating `<think>...</think>` blocks with internal reasoning. The actual response content was empty or truncated because the token budget was exhausted on thinking.

**Root cause**: Qwen3 has a built-in "thinking" mode that is enabled by default. Without explicitly disabling it, the model produces verbose chain-of-thought reasoning wrapped in `<think>` tags before generating the actual response.

**Fix**: Pass `chat_template_kwargs: {"enable_thinking": false}` in the request payload to the vLLM server.

**Lesson**: Check model-specific features and defaults. Qwen3's thinking mode is useful for complex reasoning but catastrophic for a voice assistant where you need concise, fast responses.

---

## 5. WebRTC SDP Negotiation

**What happened**: `ValueError` in aiortc when attempting to add the playback audio track before setting the remote description.

**Root cause**: The initial code called `pc.addTrack()` before `pc.setRemoteDescription()`. The WebRTC spec requires knowing the remote offer before adding local tracks, because the SDP answer must reference the media descriptions from the offer.

**Fix**: Reordered the operations:

```python
# Before (broken):
pc.addTrack(playback_track)
await pc.setRemoteDescription(offer)
answer = await pc.createAnswer()

# After (correct):
await pc.setRemoteDescription(offer)
pc.addTrack(playback_track)
answer = await pc.createAnswer()
```

**Lesson**: WebRTC has strict ordering requirements. Always set the remote description first, then add local tracks, then create the answer.

---

## 6. HTTPS Required for Mobile

**What happened**: `getUserMedia` (microphone access) was blocked by the browser on mobile devices. The mic permission prompt never appeared.

**Root cause**: Browsers enforce a secure context requirement for `getUserMedia`. On non-localhost origins, HTTPS is mandatory. The server was running plain HTTP.

**Fix**: Generated a self-signed SSL certificate with a Subject Alternative Name (SAN) for the server's IP address. The `certs/` directory contains `cert.pem` and `key.pem`. The server detects their presence and switches to HTTPS automatically.

**Lesson**: Any web feature that accesses hardware (mic, camera, GPS) requires HTTPS. For local development with mobile devices, self-signed certs with SAN are the simplest path. Users must accept the certificate warning once.

---

## 7. WebSocket Set Mutation Crash

**What happened**: `RuntimeError: Set changed size during iteration` in the WebSocket event broadcaster. The server crashed intermittently when broadcasting state updates.

**Root cause**: The broadcaster iterated over `self._clients` (a `set`) to send messages. If a client disconnected during iteration (triggering `self._clients.discard(ws)`), the set mutated mid-loop.

**Fix**: Iterate over a snapshot: `list(self._clients)` instead of `self._clients`.

```python
# Before:
for ws in self._clients:  # RuntimeError if client disconnects here
    await ws.send_json(event)

# After:
for ws in list(self._clients):  # Safe — iterating over a copy
    await ws.send_json(event)
```

**Lesson**: Never iterate over a mutable collection that can be modified by concurrent operations. Always snapshot first. This is a classic concurrency bug.

---

## 8. Orb Stuck on DISCONNECTED

**What happened**: The web UI's animated orb showed "DISCONNECTED" even after the WebSocket connected successfully. It never updated to "LISTENING".

**Root cause**: The server broadcast the current agent state (LISTENING) at startup, but the WebSocket client hadn't connected yet. By the time the client connected, the state broadcast had already been sent and missed.

**Fix**: Send the last known agent state to each new client immediately upon WebSocket connection.

**Lesson**: Push-based event systems need to handle late-joining clients. Always send the current state on connect, not just state transitions.

---

## 9. Audio Resampling (Decimation Aliasing)

**What happened**: ASR returned Chinese text when the user spoke English. The transcripts were completely wrong, not just inaccurate.

**Root cause**: The initial resampler took every 3rd sample to go from 48kHz to 16kHz (`audio[::3]`). This simple decimation has no anti-aliasing filter, so frequencies above 8kHz in the 48kHz signal alias back into the 0-8kHz range. The aliased artifacts confused the ASR model into detecting the wrong language.

**Fix**: Replaced with `torchaudio.transforms.Resample(48000, 16000)`, which applies a proper low-pass anti-aliasing filter before decimation.

**Lesson**: Never decimate a signal by just taking every Nth sample. You must low-pass filter first to prevent aliasing. This is signal processing 101, but easy to overlook when "it seems to work" on clean test audio. Aliasing artifacts are particularly destructive for ASR because they create phantom spectral features.

---

## 10. WebRTC Chunk Size Mismatch

**What happened**: Zero audio chunks were produced after resampling. The VAD never triggered because it received no data.

**Root cause**: WebRTC sends 960 samples at 48kHz per frame (20ms). After resampling to 16kHz, that's only 320 samples. But the VAD expects 512-sample chunks (32ms). The code checked `if len(resampled) >= 512` per frame and discarded anything smaller. Since 320 < 512, every single frame was discarded.

**Fix**: Added a carryover buffer that accumulates resampled samples across frames and emits 512-sample chunks as they fill:

```python
carryover = np.concatenate([carryover, audio])
while len(carryover) >= 512:
    chunk = carryover[:512]
    carryover = carryover[512:]
    queue.put(chunk)
```

**Lesson**: When resampling changes the chunk size, you need a carryover buffer to bridge the gap. Don't assume input and output chunk sizes will be compatible.

---

## 11. Stereo De-interleave

**What happened**: Mono channel selection from stereo WebRTC audio produced distorted, garbled audio. The ASR couldn't make sense of it.

**Root cause**: The `av` library's `to_ndarray()` returns packed stereo s16 audio as shape `(1, N*2)` with interleaved L,R,L,R samples -- not as `(2, N)` with separate channels. The code assumed `audio[0]` was the left channel and `audio[1]` was the right channel, but both indexing operations returned wrong data.

**Fix**: Flatten the array and de-interleave manually. Select the channel with more energy:

```python
flat = audio.flatten()
ch0 = flat[0::2]  # Even indices = left
ch1 = flat[1::2]  # Odd indices = right
audio = ch0 if np.mean(ch0**2) >= np.mean(ch1**2) else ch1
```

**Lesson**: Audio frame layout assumptions are dangerous. Always check the actual shape and format (`packed` vs `planar`, `s16` vs `flt`) before indexing. The `av` library documentation is sparse -- print the shape on the first frame.

---

## 12. DC Offset in WebRTC Audio

**What happened**: Low-frequency rumble from the phone microphone drowned out speech. The ASR model produced poor transcriptions or silence.

**Root cause**: Phone microphones often have a DC offset (a constant voltage bias). This manifests as a non-zero mean in the audio signal, which creates low-frequency energy that masks speech in the ASR model's frequency analysis.

**Fix**: Subtract the mean from each audio frame:

```python
audio = audio - np.mean(audio)
```

This is a simple high-pass filter that removes the DC component.

**Lesson**: Always remove DC offset from microphone input, especially from mobile devices. It's a one-liner that prevents a class of hard-to-diagnose audio quality issues.

---

## 13. WebRTC Playback 4x Fast-Forward

**What happened**: TTS audio played through the browser at roughly 4x speed. The agent's voice sounded like a chipmunk on fast-forward.

**Root cause**: `PlaybackAudioTrack.recv()` treated each TTS chunk as a single WebRTC frame. TTS chunks from SNAC are ~2048 samples at 24kHz (85ms of audio), but `recv()` crammed them into a single 960-sample frame (20ms at 48kHz) using `np.interp`. This compressed 85ms of speech into 20ms.

**Fix**: Properly resample each chunk from 24kHz to 48kHz (2x upsample), accumulate in a buffer, and emit fixed 960-sample frames:

```python
# Resample 24kHz → 48kHz
n_out = len(pcm_24k) * 2
pcm_48k = np.interp(np.linspace(0, len(pcm_24k)-1, n_out), np.arange(len(pcm_24k)), pcm_24k)
self._buffer = np.concatenate([self._buffer, pcm_48k])
# Emit 960-sample frames from buffer
```

**Lesson**: When bridging audio between different sample rates and chunk sizes, always resample first, then buffer into the target frame size. Never assume input chunks match the output frame size.

---

## 14. Pipeline Deadlock on Bounded Playback Queue

**What happened**: After one conversational turn, the pipeline completely froze. No new speech could be processed. The orchestrator was stuck and unresponsive.

**Root cause**: The playback queue had `maxsize=50`. When the WebRTC connection dropped (aiortc instability), the `PlaybackAudioTrack` stopped consuming from the queue. The orchestrator's `_speak()` method called `await playback_q.put(chunk)`, which blocked forever once the queue was full. Since the orchestrator is a single async task, this deadlocked the entire pipeline.

**Fix**: Set `playback_maxsize: 0` (unbounded) in `src/config.py`. The queue accumulates at most a few seconds of audio (agent responses are short), so memory impact is negligible. The orchestrator never blocks on `put()`.

**Lesson**: Bounded queues between a producer and a consumer that can disappear (WebRTC connections) will deadlock. Either use unbounded queues or implement non-blocking `put()` with overflow handling. This is especially dangerous in async pipelines where a single blocked `await` stops all processing.

---

## 15. WebRTC Audio Speed-Up at End of Response

**What happened**: Agent audio started playing at normal speed but accelerated towards the end, like a tape speeding up. The last few words were rushed and garbled.

**Root cause**: aiortc calls `PlaybackAudioTrack.recv()` in a tight loop with no pacing. When TTS is still generating, the queue has few items, so `recv()` returns silence or one frame at a time (normal speed). But once TTS finishes, the buffer is full of audio. `recv()` returns frames as fast as they're requested — no sleep, no pacing. The browser receives a burst of RTP packets and plays them back-to-back.

**Fix**: Add real-time pacing in `recv()` based on the presentation timestamp:

```python
expected_time = self._pts / 48000
elapsed = asyncio.get_event_loop().time() - self._start_time
if expected_time > elapsed:
    await asyncio.sleep(expected_time - elapsed)
```

Each 20ms frame is delivered at the correct wall-clock time regardless of buffer fullness.

**Lesson**: WebRTC audio tracks must pace their output to real-time. The aiortc `AudioStreamTrack` base class does NOT provide pacing when you override `recv()`. You must implement it yourself using `asyncio.sleep` aligned to the sample clock.

---

## 16. Orpheus TTS Voice Name Bleed

*Legacy TTS path — the Orpheus provider has been removed from the codebase (prod TTS is Qwen3-TTS).*

**What happened**: ASR round-trip tests picked up "Tara"/"Teria" at the beginning or end of TTS-generated audio, even though the text didn't contain those words.

**Root cause**: The Orpheus prompt format embeds the voice name as plain text: `<custom_token_3>tara: {text}<|eot_id|>...`. The model doesn't fully isolate the conditioning prefix from the generated audio — the voice name semantics leak into the first and last few audio tokens.

**Fix**: None (model-level artifact). Direct TTS→ASR round-trip testing shows ~100% word overlap on core content despite the edge artifacts. The voice name bleed is cosmetic and doesn't affect intelligibility.

**Lesson**: When using voice-conditioned TTS models, the conditioning mechanism may not be perfectly orthogonal to the output. Test intelligibility with round-trip ASR to verify. If voice bleed is unacceptable, evaluate alternative TTS models rather than trying to post-process the audio.

---

## 17. aiortc WebRTC Connections Drop After 10-25 Seconds

**What happened**: Both automated tests (using aiortc as client) and browser sessions experienced WebRTC disconnections after 10-25 seconds. Server logs showed "Browser audio track ended" and "WebRTC state: closed". Successive connections died faster.

**Root cause**: Unknown. Possibly DTLS timeout, ICE keepalive failure, or an aiortc bug on Linux. The browser's native WebRTC stack (Chrome) is more stable (~70s) but still drops eventually.

**Fix**: No fix for the root cause. Workarounds:
- **HTTP API** (`/api/chat`, `/api/asr`, `/api/tts`): Bypasses WebRTC entirely. Best for testing and device-agnostic access.
- **Autonomous E2E test**: Fresh connection per turn + auto-reconnect + 20s post-silence padding.
- **Unbounded playback queue**: Prevents deadlock when connection drops mid-response.

**Lesson**: aiortc is suitable for prototyping but not reliable for production WebRTC. For production, consider a media server (Janus, mediasoup) or move to the HTTP API model. Always design the pipeline to handle WebRTC drops gracefully (unbounded queues, no shared mutable state between connections).

---

# Known Issues / Future Work

## 1. TTS Latency

*Legacy TTS path — this describes the now-removed Orpheus provider (prod TTS is Qwen3-TTS).*

Orpheus TTS takes 8-12 seconds to generate a response. The `TextFlusher` exists to send partial text to TTS while the LLM continues generating, but it isn't being fully exercised -- the current flow waits for enough LLM tokens before flushing to TTS.

**Ideal fix**: Implement word-level streaming that flushes the first 2-3 words to TTS immediately, so the user hears audio within 2-3 seconds while the LLM continues generating. This requires overlapping LLM generation with TTS synthesis.

## 2. No Echo Cancellation in Native Mode

If using speakers (not headphones), the microphone picks up the agent's voice, creating a feedback loop. WebRTC mode has browser-side acoustic echo cancellation (AEC), but native mode doesn't.

**Potential fix**: Add a PipeWire AEC module, or implement mic muting during playback.

## 3. Phone WebRTC Disconnects After ~30s

If the pipeline takes too long (>20s for ASR+LLM+TTS), the phone browser drops the WebRTC connection before the user hears a response.

**Potential fix**: Reduce pipeline latency (see issue 1), or send a "processing" audio tone to keep the connection alive while waiting.

## 4. Interruption System Not Fully Tested End-to-End

The `InterruptionClassifier` and state machine are implemented, but the full barge-in flow (user speaks while agent is talking) hasn't been tested through the WebRTC path. The state transitions and queue draining work in unit tests but may have edge cases in production.

## 5. ~~ASR Accuracy Depends on Audio Quality~~ (Fixed)

AGC and RNNoise are now integrated into both audio paths:
- **WebRTC** (`src/web/rtc.py`): AGC + RNNoise run at 48kHz before resampling to 16kHz. RNNoise is processed in 480-sample frames (its native 10ms window). Falls back to passthrough if `rnnoise-python` is not installed.
- **Native** (`src/audio/capture.py`): AGC runs in the sounddevice callback at 16kHz. RNNoise is not applied here (it's trained on 48kHz data).

## 6. Voice Fine-tuning Not Implemented

The `finetune/` directory structure is defined in `pyproject.toml` (with dependencies for unsloth, trl, etc.) but the actual training pipeline (`collect_audio.py`, `train_lora.py`, `evaluate.py`) hasn't been built yet.

## 7. No Conversation Persistence

Chat history is held in memory and lost on server restart. Could add SQLite or file-based storage to maintain conversation context across sessions.

## 8. Single User Only

The orchestrator runs one pipeline instance. Multiple concurrent WebRTC connections would conflict on the shared capture/playback queues and conversation state. Needs session management with per-user pipeline instances for multi-user support.

## 9. ~~Latency Tracker Has Stale Marks~~ (Fixed)

Added `LatencyTracker.reset()` and call it at the top of each `_pipeline_loop` iteration, before blocking on the transcript queue. The `_asr_output_q.get()` acts as a synchronization barrier — the VAD loop's fresh marks (`vad_end`, `asr_done`) are placed while the pipeline blocks, so they land after the reset and before `llm_start`.

## 10. Health Dots Poll from Client

The web UI polls `/health` every 5 seconds from the client side, adding unnecessary HTTP requests. The health status could be pushed through the existing WebSocket connection instead. The plumbing is already built: `events.py:on_health()` broadcasts `{"type": "health", ...}` and `index.html` has a WebSocket handler for `"health"` events — but `on_health()` is never called. Also, `pollHealth()` is defined twice in `index.html` (dead code).

**Fix**: Add a background `asyncio.create_task` in `server.py` startup that checks model servers every 10s and calls `broadcaster.on_health(status)`. Remove the duplicate JS `pollHealth`. Keep `/health` endpoint for Docker healthchecks.

## 11. No Filler Audio During LLM Thinking

There's ~418ms of dead silence between the user finishing speech and the first TTS audio arriving. Human speakers don't go silent while thinking — they vocalize ("hmm", "well") or there's an audible acknowledgment. This silence feels like lag even though the pipeline is working.

**Fix**: In `orchestrator.py`, immediately after `transition(THINKING)`, push a pre-generated short audio clip (100-200ms) to the playback queue. Options from simplest to most natural:
- Synthesized tone: soft Hanning-windowed sine in numpy (5 lines, no files)
- Static WAV: pre-recorded chime loaded at startup
- TTS filler: pre-generate "hmm" via TTS at startup and cache it

## 12. No Function Calling / Tool Use

The agent can only chat — it can't perform actions, look up information, or control external systems. This is the biggest gap between "demo" and "useful daily tool." The local deployment advantage (private, always-on, LAN access) only matters if the agent can actually do things a cloud assistant can't.

Qwen3-14B-AWQ supports OpenAI-compatible function calling via vLLM. The orchestrator's streaming loop already detects special tokens (`<no_interrupt>` tags) — the same pattern can detect tool calls mid-stream.

**Implementation**: Add `src/tools/` with a `ToolProvider` protocol, registry, async executor, and built-in tools (system commands, health checks, web fetch, memory/recall). Modify `_pipeline_loop` to detect tool calls, pause TTS, execute the tool, feed the result back to the LLM, and resume. ~400-500 new lines, ~50 modified.

## 13. Telephony Integration Not Implemented

Research is complete in `docs/archive/TELEPHONY-RESEARCH.md`. Top recommendation: Telnyx Media Streaming (L16 16kHz native, ~$15/mo for 1000 min). Second option: Asterisk + AudioSocket (fully self-hosted, zero per-minute fees). The existing HTTP API architecture maps cleanly to a WebSocket-based telephony endpoint.

**Depends on**: Pipeline latency being acceptable for phone users (~1-2s total).

## 14. Production WebRTC Not Implemented

aiortc drops connections after 10-25 seconds (documented in issue #17). The HTTP API works as a reliable alternative, but real-time browser audio requires a production WebRTC solution.

**Options**: LiveKit SFU, Janus media server, or mediasoup. All support Python/WebSocket signaling with proper DTLS/ICE handling that aiortc lacks.

## 15. Barge-In Stutter Loop (Phone Calls)

**What happened**: During an outbound phone call, the caller started talking while the AI was speaking. The AI stuttered for ~8 seconds — rapidly stopping and restarting its response — and couldn't recover until the caller went silent.

**Root cause**: Three interacting mechanisms created a tight interrupt/restart cycle:

1. **Capture mute fragments caller speech.** `mute_capture_during_playback` discards captured audio while the AI is in SPEAKING state. When the caller talks over the AI, their speech only reaches the VAD in the brief gaps between TTS audio chunks. This produces multiple short, fragmented ASR segments instead of one continuous transcript.

2. **Pipeline responds to each fragment individually.** The orchestrator grabs the first transcript from the queue and immediately starts LLM → TTS → playback. But the remaining fragments are still queued. As soon as the AI starts speaking, the next fragment triggers a new SPEECH_START, which triggers a new interruption.

3. **Cycle time is ~1-2 seconds.** Each cycle (interrupt → ASR finalize → LLM start → TTS first chunk → interrupted again) completes in 1-2 seconds, creating audible stutter: short bursts of AI speech separated by gaps.

**Fix**: After receiving a transcript, the pipeline now waits up to 0.8s for additional transcripts and merges them before responding (`orchestrator.py`, transcript batching loop). This collapses all the fragments from a single caller utterance into one combined transcript, so the AI responds once to the complete thought.

```python
# After getting the first transcript, collect any rapid follow-ups
parts = [transcript]
while True:
    try:
        extra = await asyncio.wait_for(asr_output_q.get(), timeout=0.8)
        parts.append(extra)
    except asyncio.TimeoutError:
        break
transcript = " ".join(parts)
```

The 0.8s timeout adds no perceptible delay in normal conversation (users naturally pause after speaking), but prevents the stutter cascade during overlapping speech.

**Lesson**: In a streaming voice pipeline, barge-in interruption is only half the problem — you also need to handle the *recovery* after interruption. If the caller is still talking when the AI tries to resume, you get a feedback loop. Always batch/debounce user input after an interruption before generating a new response.

---

## Dead Config: Phone LLM Overrides Never Applied

**What happened**: Every phone call ran at the wrong temperature (0.7 instead of 0.3) and wrong max_tokens (60 instead of 512). The symptoms were severe: hallucinated dialogue, role confusion (agent thinking it's the business), truncated responses, imaginary multi-turn conversations generated in a single response.

**Root cause**: The `PhoneConfig` class defined `llm_temperature: 0.3` and `llm_max_tokens: 512` fields, and `settings.yaml` set these values. But **nothing ever read them**. The orchestrator at `src/pipeline/orchestrator.py:347-348` used `self._config.llm.temperature` (0.7) and `self._config.llm.max_tokens` (60) — the top-level LLMConfig, not the phone section. The phone-specific fields existed, were populated from YAML, but never reached the code that made LLM requests.

**How we caught it**: Four parallel agent code reviews (Senior Dev, AI Engineer, Code Reviewer, Reality Checker) all independently flagged it as the #1 critical finding. `grep -rn "llm_temperature\|llm_max_tokens" src/` returned only the two definition lines in `config.py`.

**Fix**: Added `phone_llm_temperature` and `phone_llm_max_tokens` parameters to the Orchestrator constructor. When `phone_mode=True`, these override the global config values. The `call_manager.py` and `gateway.py` now pass `self._phone_config.llm_temperature` and `self._phone_config.llm_max_tokens` when constructing the orchestrator.

**Lesson**: **Config that exists is not config that runs.** When adding new config fields, always grep the codebase to verify the fields are actually read somewhere. Better yet, add a startup log line that prints the effective values being used:

```python
log.info("Phone LLM params: temp=%.2f max_tokens=%d", temp, max_tokens)
```

This pattern (config defined but never wired) is especially common when:
- Adding phone-specific overrides on top of a general config
- Refactoring from a monolithic config to structured subsections
- Copying config patterns from other projects without verifying all the wiring

**Related**: The same codebase had `CallTimeoutManager.check()` as dead code — the class was instantiated, fed transcript data, but `check()` was never called. Calls could run forever without hitting timeouts. Fixed by wiring it into the pipeline loop.

---

## Role Confusion: LLM Thinks It's the Business

**What happened**: Making outbound calls, the agent would say things like "Hello, thank you for calling Spirit Airlines. How can I assist you today?" — acting as if it were the business being called, not the caller. This happened despite explicit prompt instructions like "You are the customer, not the business."

**Root cause**: Base LLMs (including the 30B-A3B we use) are trained on helpful-assistant data. Their default behavior is to answer questions, not ask them. When there's ambiguity ("is this the business or the customer?"), the model's strong prior is to be the one helping — which on a phone call means being the business. High temperature (0.7) amplified this tendency.

**Failed fixes**:
- "You are the CALLER, not the business." — model ignored it
- "Never say 'how can I help you?'" — negative steering increased the behavior
- "You are the CUSTOMER." — didn't work
- Lengthy role descriptions — too much prompt text, model ignored it

**Working fix**: Reframe the goal to align with the assistant instinct:

```
Your job is to help {caller_name} by handling this phone call to {company}.
```

The model is still being "helpful" — just helpful to the user it's calling on behalf of, not to the business on the other end. Combined with temperature 0.2 and stop sequences, role confusion dropped to near-zero.

**Lesson**: **Work with the model's instincts, not against them.** When an LLM has a strong default behavior (being helpful), redirect it rather than suppress it. "Be helpful to person X" beats "stop being helpful to person Y."

Also: negative instructions ("don't say X") often backfire because they draw attention to the forbidden phrase. Replace with positive alternatives ("when they ask Y, respond Z").

See `docs/prompt-engineering.md` for the full 15-iteration prompt history.

---

## Hallucinated Dialogue: LLM Plays Both Sides

**What happened**: On some turns, the LLM generated 15-20 back-and-forth exchanges in a single response — playing both the caller and the business, making up an entire fake conversation.

**Root cause**: Two factors combined:
1. `max_tokens: 256` was high enough to fit a long fake conversation
2. No stop sequences, so the model kept generating after its own turn

**Fix**: Added stop sequences to vLLM requests:
```python
"stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
```

And dropped max_tokens to 60 initially (too low — cut off real responses), then raised to 512 with the stop sequences in place.

**Lesson**: LLMs trained on chat data know the conversation format. They'll gladly generate the other person's turns if you don't stop them. Stop sequences are mandatory for streaming chat pipelines — don't rely on max_tokens alone.

---

## Vast.ai Cloud Training Issues (2026-04-08)

### Qwen3-8B Has No Instruct Variant

**What happened**: Training script referenced `Qwen/Qwen3-8B-Instruct-2507` which doesn't exist on HuggingFace. Unsloth error: "No config file found — are you sure the model_name is correct?"

**Root cause**: Unlike the 4B (`Qwen/Qwen3-4B-Instruct-2507`), the Qwen3 8B model is only available as a base model: `Qwen/Qwen3-8B`. No instruction-tuned variant exists.

**Fix**: Use `Qwen/Qwen3-8B` for all 8B training. This has a major implication: LoRA on a base model (only 1.65% trainable params) can't teach instruction-following well. The 8B LoRA scored 0.420 vs 4B Instruct LoRA's 0.601. Full fine-tune (92.4% trainable) is required for the 8B to be competitive.

**Lesson**: Always verify model IDs on HuggingFace before building training configs. Not all model sizes have Instruct variants. Base models need full FT or very high LoRA rank + more data to learn instruction-following.

### Vast.ai 50GB Disk Insufficient for Full Fine-Tune

**What happened**: Both B200 instances ran out of disk space at the epoch 1 checkpoint save. Training completed successfully but `safetensors` raised `No space left on device (os error 28)` during save. Checkpoints lost.

**Root cause**: The 50GB default disk fills up with: HuggingFace model cache (~16GB for 8B bf16 base), training checkpoint at epoch 1 (~16GB for 8B, ~8GB for 4B), merged LoRA outputs from previous runs (~16GB), plus pip packages and OS. Total exceeds 50GB.

**Fix**: Rent instances with 100GB+ disk for full fine-tune runs. Also: delete merged LoRA checkpoints immediately after confirming adapter transfer (`vastai copy`), and avoid saving intermediate epoch checkpoints — use `save_strategy="no"` or `save_steps` with very high interval and only save at the end.

**Lesson**: Always calculate disk budget before renting cloud instances: `model_bf16 + checkpoint + HF_cache + packages + headroom`. For 8B full FT: ~16GB model + ~16GB checkpoint + ~16GB cache + 5GB packages = ~53GB minimum → need 100GB disk.

### Vast.ai SSH Nohup/Background Processes Don't Persist

**What happened**: Commands started with `nohup cmd &` through SSH would die immediately after the SSH session closed. Wrapper scripts with `nohup` also failed. Processes started but produced no output and disappeared.

**Root cause**: Vast.ai's SSH proxy terminates all child processes when the SSH connection closes, regardless of `nohup` or `disown`. The `screen` package works but must be installed first (`apt-get install screen`).

**Fix**: Three approaches that work:
1. `screen -dmS name bash -c "cmd"` — detached screen session (requires `apt install screen`)
2. Keep SSH connection alive locally: `ssh user@host 'cmd' > local.log 2>&1 &` — the process runs as long as the local SSH stays open
3. Write a wrapper script, `chmod +x`, then `nohup /path/to/wrapper.sh > log 2>&1 &` — sometimes works depending on the host

**Lesson**: Test background process persistence on cloud instances before relying on it for long-running training. Always verify with `ps aux` from a second SSH session.

### Vast.ai Instance-to-Instance Transfer

**What happened**: Needed to transfer checkpoints (500MB-16GB) between training instances (B200) and benchmark instance (3090). Initially downloaded to local machine then re-uploaded — slow and wasteful.

**Fix**: Use `vastai copy SRC DST` command — native rsync-based transfer between instances. Zero egress cost if instances are in the same datacenter. Much faster than local relay.

```bash
vastai copy 12345:/workspace/stt/training/checkpoints/4b-lora-30k/ \
            67890:/workspace/stt/training/checkpoints/4b-lora-30k/
```

**Lesson**: Check cloud provider CLI tools for native transfer features before building manual SCP pipelines.

### CUDA Driver Mismatch on Vast.ai

**What happened**: RTX 3090 instance with NVIDIA driver 535 + Docker image with CUDA 12.8 resulted in `forward compatibility was attempted on non supported HW`. PyTorch's `torch.cuda.is_available()` returned False despite `nvidia-smi` showing the GPU.

**Fix**: Filter Vast.ai search with `cuda_vers>=13.0` to ensure the host driver is new enough for the CUDA 12.8 Docker image. Driver 580+ works.

**Lesson**: Docker CUDA version must be ≤ host driver's supported CUDA version. When renting GPU instances, match the Docker image CUDA version to the host's driver capability.

### Anthropic API Key in .env Had Two Entries

**What happened**: `grep ANTHROPIC_API_KEY .env | cut -d= -f2` returned two keys joined by a newline. Passing this to `httpx` caused `Illegal header value` error. First key was also expired/invalid.

**Fix**: Use `grep ... | tail -1` to get the active key. Keep only one `ANTHROPIC_API_KEY` in `.env`.

**Lesson**: `.env` files can accumulate duplicate keys over time. Always use `tail -1` or validate when extracting values programmatically. Better yet, deduplicate the file.

---

## OPEN BUG: `<no_interrupt>` single-burst tag pair leaves interruption suppressed for the rest of the turn

*Status: **not fixed** (pre-existing). Surfaced by the 2026-06-16 code review of `refactor/deep-cleanup`. The refactor only moved this block verbatim into `_run_turn`; the fix is deliberately deferred because it changes interruption behavior and the refactor was behavior-preserving. Grep `no_interrupt` to find it.*

**Where**: `src/pipeline/orchestrator.py`, the token-streaming loop inside `_run_turn` (the two consecutive `<no_interrupt>` / `</no_interrupt>` checks against `self._tag_accumulator`).

**The feature**: the LLM can wrap text it wants spoken un-interruptibly in `<no_interrupt>…</no_interrupt>`. The orchestrator watches the streamed tokens and flips `interrupt_mode` to `NEVER` on the opening tag and back to `SMART` on the closing tag.

**The bug**: the open and close are checked by two *independent* `if`s, and the opening branch **empties the accumulator**:

```python
self._tag_accumulator += token
if "<no_interrupt>" in self._tag_accumulator:
    self._state.interrupt_mode = InterruptMode.NEVER
    self._tag_accumulator = ""          # ← clears the buffer
if "</no_interrupt>" in self._tag_accumulator:
    self._state.interrupt_mode = InterruptMode.SMART
    self._tag_accumulator = ""
```

If both tags arrive in the same token, or within the ~30-char accumulator window, the open `if` matches and wipes the buffer, so the close `if` checks `""` and never fires. The mode stays `NEVER`, so the user **cannot barge in for the rest of that turn**.

**Trigger**: LLM emits `<no_interrupt>short text</no_interrupt>` within one streamed token / one buffer window.

**Blast radius**: bounded — `interrupt_mode` is unconditionally reset to `SMART` at end-of-turn (~`orchestrator.py:773`), so it self-corrects on the next turn. It is *not* a permanently stuck state.

**Fix options** (any changes interruption behavior → verify on a live call before merging):
- Check `</no_interrupt>` **before** clearing the accumulator on the open, or
- Make the two checks order-independent (e.g. handle close in an `elif`, or detect close-then-open in one pass), or
- Don't clear the accumulator on the open tag at all — only trim it via the existing bound — so the close can still be seen.

---

## OPEN BUG: `_drain_wait_queue` holds the call-admission lock across an async Twilio API call

*Status: **not fixed** (pre-existing). Surfaced by the 2026-06-16 final review. The refactor only
extracted this block into `_cancel_expired_pending()`; the lock scope is unchanged from the base.
Deferred because the fix changes call-admission concurrency on the live-call path.*

**Where**: `src/telephony/call_manager.py`, `_drain_wait_queue()` — the second (race-window) phase.

**What happens**: the first phase deliberately collects expired pending callers and hangs them up
*outside* `self._lock` (comment: "so we can await hang_up"). But the second phase, inside
`async with self._lock:`, re-checks TTL and calls `await self._cancel_expired_pending(pending, race=True)`
— which `await`s `transport.cancel_pending_call(...)` (a Twilio REST call, ~100–500 ms) **while holding
the lock**. `_handle_incoming()` acquires the same `self._lock`, so a new inbound call blocks for the
duration of that API call.

**Trigger**: a queued caller's TTL expires exactly during a drain/admit pass (rare race window).

**Blast radius**: a new incoming call is delayed by one Twilio API round-trip in that rare window. Not
a deadlock; not data corruption.

**Fix** (changes admission concurrency → verify on live calls): mirror phase 1 — inside the lock,
*collect* the race-expired entries and `pop` them from the queue, then release the lock and `await`
the cancellations outside it.
