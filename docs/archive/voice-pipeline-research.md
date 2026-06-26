# Voice Pipeline Research — Findings & Recommendations

Research conducted 2026-03-24 to evaluate existing open source voice pipeline frameworks and identify improvements for our pipeline.

## Our Architecture

```
Mic/Browser → VAD (Silero, CPU) → ASR (Qwen3-ASR via vLLM, GPU)
            → LLM (Qwen3-32B-AWQ via vLLM, GPU) → TTS (Orpheus via vLLM + SNAC, GPU)
            → Speaker/Browser
```

Key characteristics: fully local GPU inference, asyncio + janus queues, WebRTC via aiortc, smart interruption with backchannel filtering, 6-state state machine.

## Frameworks Evaluated

### Tier 1: Full Pipeline Frameworks

#### Pipecat (pipecat-ai/pipecat)
- **Stars:** 10,836 | **License:** BSD-2 | **Activity:** Very active (100+ commits/week)
- **Architecture:** Frame-based bidirectional pipeline. Components are `FrameProcessor` subclasses.
- **Integrations:** 60+ providers (18 STT, 19 LLM, 25 TTS). Mostly cloud APIs.
- **Local support:** Whisper STT (batch, not streaming), Piper/Kokoro/XTTS TTS, Ollama LLM, Silero VAD
- **Self-hosted WebRTC:** `SmallWebRTCTransport` uses aiortc (same as us)
- **Missing for us:** No Orpheus TTS, no Qwen3-ASR, no SNAC codec. Local Whisper is batch not streaming.
- **Verdict:** Most mature framework. If starting from scratch, best foundation. But migration cost for our existing pipeline outweighs benefits since our specific providers aren't supported.

#### LiveKit Agents (livekit/agents)
- **Stars:** 9,822 | **License:** Apache-2.0 | **Activity:** Active
- **Architecture:** Agent-based with plugins. Requires LiveKit Go media server for WebRTC.
- **Standout feature:** Transformer-based turn detection — trained model predicts end-of-turn, much better than VAD silence detection.
- **Local support:** Limited. LLM via OpenAI-compat (can point at vLLM). No local STT or TTS plugins.
- **Missing for us:** Requires LiveKit server infrastructure. Cloud-only STT/TTS.
- **Verdict:** Best for production WebRTC and turn detection. Poor fit for fully local inference.

#### HuggingFace speech-to-speech (huggingface/speech-to-speech)
- **Stars:** 4,611 | **License:** Apache-2.0 | **Maintainer:** 1 primary
- **Architecture:** Thread-per-handler + queues — almost identical to our design.
- **Local-first:** All models run locally. Whisper, Parakeet, Kokoro, any HF model.
- **Recently added:** Qwen3 TTS, Kokoro support
- **Missing for us:** No WebRTC, no interruption/barge-in handling, no state machine.
- **Verdict:** Most architecturally similar. Our pipeline is already more sophisticated (asyncio, smart interruption, state machine, WebRTC).

### Tier 2: End-to-End Speech Models

| Model | Stars | Description | Latency | Swappable Components? |
|-------|-------|-------------|---------|----------------------|
| Moshi (kyutai-labs/moshi) | 9,911 | 7B full-duplex speech-to-speech | 200ms | No — single model |
| Ultravox (fixie-ai/ultravox) | 4,380 | Audio-in → text-out LLM (skips ASR) | Fast | No TTS output |
| mini-omni (gpt-omni/mini-omni) | 3,538 | Qwen2 + Whisper + SNAC | Research | Stale project |

These are interesting future directions but cannot swap individual components or control conversation logic.

### Tier 3: Component Libraries

| Library | Stars | What It Does | Notable |
|---------|-------|-------------|---------|
| RealtimeTTS (KoljaB) | 3,815 | Streaming TTS with 18 engines | **Already has Orpheus + SNAC integration** |
| RealtimeSTT (KoljaB) | 9,601 | Streaming Whisper + dual VAD | Good ASR component |
| FastRTC (gradio-app) | 4,554 | WebRTC transport | Built-in turn-taking |

### Tier 4: Not Relevant

- **Vocode** — abandoned (no commits in 16+ months)
- **Bolna** — telephony-focused, cloud ASR/TTS only
- **GLaDOS** — novelty project
- **Open Voice OS** — smart home, not LLM-based

## Key Finding

**No existing open source project combines:**
1. Full pipeline per-stage latency measurement
2. Automated parameter sweeps
3. Persistent experiment storage
4. Constraint enforcement
5. Self-improving optimization loop

Our benchmark system is novel in this space. The industry uses LiveKit/Pipecat metrics for observability and manually tunes based on blog-post wisdom.

## Recommendations

### Recommendation 1: Transformer Turn Detection
**From:** LiveKit Agents (`livekit-plugins-turn-detector`)
**What:** Replace our VAD silence + keyword matching interruption system with a trained transformer model that predicts end-of-turn.
**Why:** Our current approach uses a fixed silence duration (640ms default, optimized to 320ms) plus regex backchannel patterns. A transformer model can understand conversational context — knowing the difference between a pause mid-sentence and a genuine end-of-turn.
**Impact:** Better barge-in accuracy, fewer false interruptions, more natural conversation flow.
**Effort:** Medium. The model is small (runs on CPU). Need to integrate it into the `InterruptionClassifier` or replace it.
**Priority:** High — directly improves user experience.

### Recommendation 2: Check RealtimeTTS Orpheus Implementation
**From:** KoljaB/RealtimeTTS
**What:** Compare their Orpheus + SNAC decoding implementation with ours.
**Why:** They may have solved edge cases we haven't hit yet — partial frame handling, error recovery, token ID mapping edge cases. Our SNAC implementation (documented in ISSUES-AND-LESSONS.md) was non-trivial to get right.
**Impact:** Potential reliability improvement.
**Effort:** Low — just a code review.
**Priority:** Medium.

### Recommendation 3: Evaluate Parakeet TDT as ASR Alternative
**From:** HuggingFace speech-to-speech pipeline
**What:** Benchmark NVIDIA's Parakeet TDT model against our Qwen3-ASR.
**Why:** Parakeet claims sub-100ms latency on Apple Silicon. Our ASR is already fast (43ms) but Parakeet may be more accurate on real speech (vs our TTS-generated corpus). It also supports true streaming (token-by-token), unlike our batch-per-utterance approach.
**Impact:** Potentially better accuracy on real speech + streaming capability.
**Effort:** Medium. Need to set up Parakeet, write an ASR provider, benchmark with our corpus.
**Priority:** Medium — ASR is only 5.6% of TTFA, so latency gain is small.

### Recommendation 4: Add Kokoro TTS as Fast Fallback
**From:** Pipecat + HuggingFace speech-to-speech
**What:** Add Kokoro-82M as a CPU-based TTS fallback alongside Orpheus.
**Why:** Kokoro is a 175MB ONNX model that runs on CPU in real-time. When Orpheus (GPU via vLLM) times out or is overloaded, falling back to Kokoro prevents failed cases entirely. We observed TTS timeouts on short words ("Stop") during benchmarking.
**Impact:** Eliminates TTS timeout failures. Slightly lower audio quality but always available.
**Effort:** Low-Medium. Kokoro is already in Pipecat and HF speech-to-speech, so implementations exist to reference.
**Priority:** Medium — improves reliability.

### Recommendation 5: Telephony Integration (Future)
**From:** Pipecat, Bolna
**What:** If phone call support is ever needed, use Pipecat or Bolna rather than building SIP/Twilio integration from scratch.
**Why:** Telephony (SIP, PSTN, Twilio, Plivo) is complex infrastructure. Both frameworks have mature telephony transports.
**Impact:** Enables phone-based voice agent.
**Effort:** High if built from scratch, low if using existing framework.
**Priority:** Low — only if telephony is needed.

### Recommendation 6: Multi-Provider Support (Future)
**From:** Pipecat
**What:** If we ever need to support multiple ASR/LLM/TTS providers (cloud + local), Pipecat would be the migration target.
**Why:** 60+ provider integrations out of the box. We'd write custom services for Orpheus and Qwen3-ASR, and get all cloud providers for free.
**Impact:** Enables hybrid cloud/local deployments.
**Effort:** High — full pipeline migration.
**Priority:** Low — only if multi-provider support is needed.

## Industry Benchmarks for Reference

These numbers from published benchmarks give context for our results:

| Source | Stack | Reported Latency |
|--------|-------|-----------------|
| CloudX (30-stack benchmark) | GPT-4 Nano + Cartesia Sonic-Turbo | 0.73s |
| Modal blog | Parakeet + Qwen3-4B + Kokoro | 1.0s median |
| Our pipeline (optimized) | Qwen3-ASR + Qwen3-32B-AWQ + Orpheus | **0.418s** |

Our optimized TTFA of 0.418s is competitive with or better than published benchmarks, despite running entirely on local GPUs with no cloud APIs.
