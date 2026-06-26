# Testing Plan — Current & Future

## Current Testing

### Unit Tests (179 tests, all passing)

| Test File | What It Tests | Count |
|-----------|--------------|-------|
| `test_config.py` | Config loading, StreamingConfig | 8 |
| `test_vad_fsm.py` | VAD state machine (onset, silence, reset, hysteresis) | 6 |
| `test_state.py` | Agent state transitions, thread safety | 6 |
| `test_streaming.py` | TextFlusher word/sentence flushing, crossfade | 9 |
| `test_latency_tracker.py` | Timestamp recording, percentiles | 4 |
| `test_conversation.py` | Conversation history management | 5 |
| `test_interruption.py` | Backchannel vs interrupt classification | 5 |
| `test_ring_buffer.py` | Audio ring buffer operations | 5 |
| `test_agc.py` | Automatic gain control | - |
| `test_vad_silero.py` | Silero VAD integration | 3 |
| `test_api.py` | HTTP API endpoints (/api/chat, /api/asr, /api/tts) | 9 |
| `test_benchmark_metrics.py` | WER computation, normalization, aggregation | 13 |
| `test_benchmark_config_override.py` | Config patching, type coercion, whitelist | 8 |
| `test_benchmark_store.py` | SQLite schema, CRUD, summaries, constraints | 11+ |
| `test_benchmark_corpus.py` | Corpus loading, validation, WAV format | 6 |
| `test_benchmark_harness.py` | Pipeline harness with mock providers | 3 |
| `test_benchmark_experiment.py` | YAML parsing, param grid, constraints | 11 |
| `test_benchmark_analysis.py` | Bottleneck breakdown, comparison, ranking | 6 |
| `test_benchmark_additional.py` | Edge cases: WER, store schema, corpus, overrides | 60 |

Run all tests:
```bash
pytest tests/ -v
```

### Integration & E2E Tests (require running servers)

| Script | What It Tests | How to Run |
|--------|--------------|------------|
| `scripts/e2e/test_pipeline_e2e.py` | ASR, LLM, TTS providers directly via HTTP | `python scripts/e2e/test_pipeline_e2e.py` |
| `scripts/e2e/test_webui_e2e.py --autonomous` | Full WebUI flow: WebRTC → VAD → ASR → LLM → TTS → WebRTC. 3-turn conversation with response validation and TTS legibility round-trip. | `PYTHONPATH=. python scripts/e2e/test_webui_e2e.py --autonomous` |
| `scripts/e2e/test_webui_e2e.py` (no flags) | Monitor mode: connects WebSocket, shows real-time pipeline events while you talk through browser | `PYTHONPATH=. python scripts/e2e/test_webui_e2e.py` |

### HTTP API Smoke Tests (require running servers)

Test each pipeline stage independently without WebRTC:

```bash
# Health check
curl -sk https://localhost:8088/health

# ASR only
curl -sk -X POST https://localhost:8088/api/asr -F audio=@test.wav

# TTS only (returns WAV)
curl -sk -X POST https://localhost:8088/api/tts \
  -H "Content-Type: application/json" -d '{"text":"Hello"}' -o out.wav

# Full pipeline (returns JSON with transcript, response, audio_base64, latency)
curl -sk -X POST https://localhost:8088/api/chat \
  -F audio=@test.wav -F 'history=[]' | python -m json.tool
```

### Debugging & Monitoring

**WebSocket pipeline monitor** — real-time view of all events while someone uses the browser:
```bash
PYTHONPATH=. python scripts/e2e/test_webui_e2e.py  # monitor mode
```

**Server log filtering** — extract useful events from noisy logs:
```bash
# Pipeline events only (no health check noise)
strings /tmp/voice-agent-web.log | grep -E "SPEECH|ASR|User:|Latency|Error|WebRTC state"

# Just errors
grep -E "Error|Exception|Traceback" /tmp/voice-agent-web.log
```

**Push-to-talk from Mac** — manual testing via HTTP API:
```bash
pip install sounddevice httpx numpy
python scripts/talk.py --server <gpu-server-ip>:8088
```

### WebUI E2E Test Checks (per turn)

The autonomous test validates these for each conversational turn:
- State flow: PROCESSING → THINKING → SPEAKING → LISTENING
- VAD speech detection (peak > 0.5)
- ASR transcript accuracy (keyword matching against expected phrases)
- LLM response content relevance (keyword matching)
- TTS audio received (non-silent WebRTC frames)
- TTS legibility — WebRTC round-trip (captured audio → ASR → word overlap ≥ 40%)
- TTS legibility — direct (TTS server → ASR → word overlap, bypasses WebRTC)
- Latency breakdown (ASR, LLM TTFT, TTS TTFA, total)

### Benchmark Corpus (22 cases)

| Category | Count | Examples |
|----------|-------|---------|
| Short | 10 | "Hello", "Stop", "Thank you", "Never mind" |
| Medium | 12 | "What's the weather?", "Tell me about Mars", "Can you explain gravity?" |
| Long | 0 | Not yet populated |
| Noisy | 0 | Not yet populated |

Suites:
- `basic` = short + medium (22 cases, used for optimization)
- `full` = all categories (22 cases currently, will grow)

### Automated Optimization (scripts/optimize.py)

6-round parameter sweep completed (rounds 1-3 fully, 4-6 partially):
- Sweeps one parameter at a time against the corpus
- Enforces WER < 20% constraint
- Locks in gains and moves to next bottleneck
- Full results in `docs/benchmark-results.md`

---

## Future Testing Needed

### Priority 1: Complete Optimization Rounds

**What:** Resume rounds 4-6 (TTS temperature, VAD silence, VAD threshold)
**Why:** May find additional 2-5% TTFA improvements
**How:** `python scripts/optimize.py --resume`
**Effort:** ~4 hours (automated)

### Priority 2: Live Mic Validation

**What:** Test the optimized config with real speech through the WebUI
**Why:** File-based benchmarks don't capture real-world conditions (background noise, natural pauses, varying speech patterns)
**How:**
```bash
python -m src.benchmark apply sweep-20260324-103115-02
python -m src.main --web --port 8088
# Open browser, talk for 5-10 minutes
python -m src.benchmark live
python -m src.benchmark compare <file-run> <live-run>
```
**What to look for:**
- Does 0.418s TTFA feel responsive in practice?
- Any audio glitches with `flush_words=1`? (single-word TTS input)
- Does barge-in work correctly?
- WebUI orb/transcripts/latency panel working?

### Priority 3: Expand Corpus

**What:** Add long utterances and noisy variants
**Why:** Current corpus only tests short/medium — long inputs stress different bottlenecks (ASR processing time, LLM context length)
**How:** Add entries to `benchmarks/corpus/manifest.yaml`, run `python -m src.benchmark corpus generate`

Suggested additions:
- **Long (5-10 cases):** Multi-sentence prompts, paragraphs, complex instructions
- **Noisy (5-10 cases):** Same utterances mixed with background noise at various SNR levels
- **Real recordings (5-10 cases):** Record actual human speech instead of TTS-generated audio

### Priority 4: Real Speech Corpus

**What:** Replace TTS-generated test audio with real human recordings
**Why:** TTS-generated audio has perfect clarity and consistent prosody. Real speech has mumbling, hesitation, accent variation, mic quality differences. ASR accuracy on real speech may differ significantly from synthetic.
**How:** Record test utterances with a real microphone, save as 16kHz mono WAV, add to manifest with ground truth

### Priority 5: Stress & Reliability Testing

**What:** Run 50+ consecutive turns and monitor for degradation
**Why:** Memory leaks, queue buildup, and vLLM KV cache pressure could cause issues over long sessions
**How:** Create a stress test script that feeds corpus cases in a loop and monitors system metrics (memory, GPU util, latency drift)
**What to measure:**
- Latency trend over time (does it get slower?)
- Memory usage (Python RSS, GPU memory)
- Error rate over time
- Queue depths

### Priority 6: Multi-Turn Conversation Benchmark

**What:** Test with conversation history (not just single-turn)
**Why:** The harness uses single-turn (system + user). Real conversations accumulate context, making LLM prompts longer → slower first-token latency. This gap between benchmark and production grows with conversation length.
**How:** Add a multi-turn mode to the harness that maintains ConversationManager state across cases

### Priority 7: Mobile Browser Testing

**What:** Test WebRTC on mobile browsers (iOS Safari, Android Chrome)
**Why:** HTTPS + self-signed certs required for `getUserMedia`. Audio format may differ. Latency may be higher on mobile networks.
**How:** Access `https://<host>:8088` from phone on same network. Need HTTPS certs in `certs/` directory.

### Priority 8: Cross-Model Comparison

**What:** Benchmark with different ASR/LLM/TTS models to find the best stack
**Why:** Other models may be faster (Parakeet TDT for ASR, Kokoro for TTS) or higher quality
**How:** Write experiment YAMLs that swap model paths in the config
**Candidates:**
- ASR: Parakeet TDT (claims sub-100ms), faster-whisper
- TTS: Kokoro (175MB ONNX, CPU), Piper
- LLM: Smaller quantized models for faster TTFT
