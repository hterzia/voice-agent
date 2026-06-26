# Local Voice-to-Voice AI Agent: System Architecture

## Document Metadata

- **Status**: Proposed
- **Hardware**: 4x NVIDIA RTX 5090 (32GB VRAM each, 128GB total), Linux
- **Scope**: MVP -- Mic input to speaker output, English only
- **Latency Target**: < 500ms end-to-end (speech-end to first-audio-out)

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Component Selection](#2-component-selection)
3. [GPU Memory Budget](#3-gpu-memory-budget)
4. [Latency Budget](#4-latency-budget)
5. [Project Structure](#5-project-structure)
6. [Data Pipeline Design](#6-data-pipeline-design)
7. [Fine-tuning Pipeline](#7-fine-tuning-pipeline)
8. [MVP Implementation Plan](#8-mvp-implementation-plan)
9. [Architecture Decision Records](#9-architecture-decision-records)

---

## 1. System Architecture

### 1.1 High-Level Data Flow

```
                          GPU 0 (RTX 5090 #0)                    GPU 1 (RTX 5090 #1)
                    +---------------------------+          +-----------------------------+
                    |                           |          |                             |
  Microphone        |  Nemotron Speech Stream    |          |  Qwen3-32B (AWQ 4-bit)     |
     |              |  0.6B (ASR)               |          |  via vLLM                   |
     v              |  ~2 GB VRAM               |          |  ~20 GB VRAM                |
 +--------+        |                           |          |                             |
 | Audio   |------->|  SNAC Decoder             |          +-----------------------------+
 | Capture |        |  ~1 GB VRAM               |                    ^    |
 +--------+        |                           |                    |    |
     |              +---------------------------+                    |    |
     v                    |                                          |    |
 +--------+              |  transcript chunks                       |    |  token stream
 | Silero  |              +------------------------------------------+    |
 | VAD     |                                                              |
 | (CPU)   |              +-----------------------------------------------+
 +--------+              |
                          v
                    +---------------------------+
                    |  GPU 0 (RTX 5090 #0)      |
                    |                           |
                    |  Orpheus TTS 3B           |
                    |  (LoRA fine-tuned, FP16)   |
                    |  via vLLM                 |
                    |  ~8 GB VRAM               |
                    |                           |
                    |  SNAC Decoder             |
                    |  ~1 GB VRAM               |
                    +---------------------------+
                          |
                          v  PCM audio chunks
                    +----------+
                    | Speaker  |
                    | Playback |
                    +----------+
```

### 1.2 GPU Allocation Strategy

**GPU 0 -- "I/O GPU" (ASR + TTS):**
- Nemotron Speech Streaming 0.6B: ~2 GB
- Orpheus TTS 3B (FP16): ~9 GB weights + ~3 GB KV cache
- SNAC decoder (24kHz): ~1 GB
- Total: ~15 GB of 32 GB (17 GB headroom for KV cache growth and safety)

**GPU 1 -- "Brain GPU" (LLM):**
- Qwen3-32B AWQ 4-bit: ~18 GB weights + ~6-8 GB KV cache
- Total: ~24-26 GB of 32 GB

**Rationale:** ASR and TTS never run simultaneously at peak load (turn-based
conversation). They share GPU 0 with no contention. The LLM gets a dedicated
GPU because it is the most memory-hungry and latency-sensitive component.
Separating the LLM onto GPU 1 also means ASR can begin processing the next
utterance while TTS finishes playing from the previous turn -- important for
interruption handling.

### 1.3 Concurrency Model

The system uses a **hybrid async + threaded** architecture:

- **Main event loop**: asyncio (Python 3.11+) -- orchestrates the pipeline
- **Audio I/O**: Dedicated threads via `sounddevice` callback API (real-time audio
  cannot tolerate GIL contention or event-loop blocking)
- **VAD**: Runs in the audio callback thread (Silero VAD processes one 32ms chunk
  in < 1ms on CPU)
- **ASR / LLM / TTS**: Communicate via `janus` queues (thread-safe on both
  sync and async sides); each model server exposes an async HTTP streaming API
- **SNAC decoder**: Loaded in the same process as Nemotron ASR (shared CUDA
  context on GPU 0, saves ~200-500 MB). Runs as a synchronous call within an
  asyncio executor (< 5ms per decode, non-blocking relative to audio playback)

### 1.4 Voice Activity Detection Strategy

```
Audio Stream (16kHz, 512 samples = 32ms chunks)
       |
       v
  Silero VAD v5 (CPU, < 1ms per chunk)
       |
       +--- speech_prob > 0.5 for 3+ consecutive chunks ---> SPEECH_START
       |                                                        |
       |                                                        v
       |                                              Accumulate audio
       |                                              Stream to ASR
       |
       +--- speech_prob < 0.3 for 20 consecutive     ---> SPEECH_END
            chunks (~640ms silence)                         |
                                                            v
                                                    Finalize ASR
                                                    Send to LLM
```

**Key parameters:**
- `threshold`: 0.5 (speech detection sensitivity)
- `min_speech_duration_ms`: 100 (ignore clicks/pops shorter than 100ms)
- `min_silence_duration_ms`: 640 (wait ~640ms of silence before finalizing)
- `speech_pad_ms`: 30 (pad speech boundaries for ASR accuracy)

### 1.5 Smart Interruption Handling

Naive approach: any detected speech during agent playback = interrupt. This is
wrong. Real conversations include backchannels ("uh-huh", "yeah"), background
noise, and situations where the agent should hold the floor.

#### Interruption Modes

```python
class InterruptMode(Enum):
    ALWAYS = "always"       # Any speech stops the agent
    SMART = "smart"         # Backchannel filtering + keyword detection (DEFAULT)
    RESISTANT = "resistant" # Only stops on explicit interrupt keywords
    NEVER = "never"         # Agent always finishes (for critical info delivery)
```

The mode can change **mid-response** based on inline tags from the LLM:

```
LLM output: "Your confirmation number is <no_interrupt>7-4-2-9-8-3</no_interrupt>.
             Anything else?"
```

When the orchestrator parses `<no_interrupt>`, it switches to `NEVER` mode until
`</no_interrupt>` is reached. The tags are stripped before sending to TTS.

#### Classification Pipeline (SMART mode) — Parallelized

All layers run concurrently, not sequentially. This cuts classification time
from ~700ms (sequential) to ~200-300ms.

```
VAD detects speech during agent playback
        |
        +---> Start duration timer
        +---> Immediately begin streaming audio to ASR
        |
        |  (ASR emits first partial transcript after ~200-300ms)
        |
        v
  On each ASR partial transcript:
        |
        +---> Keyword/pattern match (< 1ms)
        |     |-- matches interrupt pattern?   --> IMMEDIATE INTERRUPT
        |     |   ("stop|wait|hold on|actually|no no|but|let me")
        |     |-- matches backchannel pattern? --> IGNORE (reset timer)
        |     |   ("uh-huh|yeah|okay|right|mm-hmm|hmm|got it|sure")
        |     |-- no match?                    --> continue monitoring
        |
        +---> Heuristics (checked continuously)
              |-- speech duration > 1.5s AND still ongoing? --> INTERRUPT
              |-- speech volume > threshold?                --> weight toward INTERRUPT
              |-- speech duration < 200ms?                  --> too short, keep waiting
              v
        Decision: INTERRUPT or IGNORE
```

Key difference from sequential: ASR starts immediately when VAD fires (no
waiting for duration filter). Interrupt keywords like "stop" or "wait" trigger
an immediate interrupt even if the speech is only 200ms old.

#### Agent-Side Floor Control

The LLM system prompt instructs it to use `<no_interrupt>` tags sparingly:

```
When generating responses, you may wrap critical segments with <no_interrupt>
tags to signal that this part should not be interrupted. Use sparingly:
- Delivering numbers, addresses, or instructions the user asked for
- Making a critical point in a debate/argument that you need to finish
- Correcting a dangerous misunderstanding

Do NOT overuse this. Most of your response should be interruptible.
```

#### Interruption Configuration

```yaml
interruption:
  default_mode: "smart"
  min_speech_duration_ms: 200       # Reduced from 500ms — parallel pipeline handles false positives
  volume_threshold_db: -20

  backchannel_patterns:
    - "uh[ -]?huh"
    - "yeah|yep|yea"
    - "okay|ok"
    - "right"
    - "mm[ -]?hmm|hmm"
    - "got it"
    - "sure"
    - "I see"
    - "go on"

  interrupt_patterns:
    - "stop"
    - "wait"
    - "hold on"
    - "actually"
    - "no,? no"
    - "let me"
    - "hang on"

  # Optional: LLM-based classification for ambiguous cases (adds ~100ms)
  use_llm_classification: false
```

#### State Machine

```
AgentState transitions:

  LISTENING ──(VAD: speech start)──> PROCESSING
  PROCESSING ──(ASR done)──────────> THINKING
  THINKING ──(LLM first token)────> SPEAKING
  SPEAKING ──(response done)───────> LISTENING

  SPEAKING ──(interrupt detected)──> INTERRUPTED
  INTERRUPTED ──(cleanup done)─────> PROCESSING  (new utterance)
```

Required shared state:
- `AgentState` enum with thread-safe transitions
- `InterruptMode` (can change mid-response via LLM tags)
- Cancellation tokens / `asyncio.Event` flags per pipeline stage
- The audio playback thread monitors a `stop_playback` event

### 1.6 Buffer Management

```
                    Ring Buffer          Async Queue         Async Queue         Ring Buffer
  Mic Callback  --> (audio chunks) --> [ASR Input Q]  --> [LLM Input Q]  --> [TTS Output Q] --> Playback Callback
   (thread)        32ms chunks          text chunks         token stream        PCM chunks       (thread)
                   capacity: 5s        maxsize: 100        maxsize: 500       capacity: 2s
```

- **Audio capture ring buffer**: 5 seconds of 16kHz mono audio. Allows VAD to
  look back for speech onset. Implemented as `collections.deque(maxlen=156)`
  where each element is a 32ms (512-sample) chunk.

- **ASR input queue**: `asyncio.Queue(maxsize=100)`. VAD pushes speech chunks;
  ASR consumer processes them. Backpressure is unlikely (ASR is faster than
  real-time) but the bound prevents unbounded memory growth on pathological
  inputs.

- **LLM input queue**: `asyncio.Queue(maxsize=10)`. Holds finalized transcripts
  waiting for LLM processing. Small bound -- we only need one pending utterance
  (newer utterances supersede older ones if the user re-speaks).

- **TTS output queue**: `asyncio.Queue(maxsize=50)`. Holds PCM audio chunks
  (~100ms each at 24kHz) ready for playback. Provides ~5 seconds of playback
  buffer to absorb TTS generation jitter.

---

## 1.8 Modular Interface Design

Every pipeline component implements a Python Protocol (structural typing). This
means swapping models requires zero changes to the orchestrator — just implement
the interface and update `config/models.yaml`.

### ASR Interface

```python
# src/asr/base.py
from typing import Protocol, AsyncIterator
import numpy as np

class ASRProvider(Protocol):
    async def start_stream(self) -> None:
        """Initialize streaming state (caches, buffers)."""
        ...

    async def feed_audio(self, chunk: np.ndarray) -> str | None:
        """Feed a 32ms audio chunk. Returns partial transcript or None."""
        ...

    async def finalize(self) -> str:
        """End of speech — return final transcript and reset state."""
        ...

    def sample_rate(self) -> int:
        """Expected input sample rate (e.g., 16000)."""
        ...

# Implementations: NemotronASR, ParakeetASR, FasterWhisperASR, MoonshineASR
```

### LLM Interface

```python
# src/llm/base.py
from typing import Protocol, AsyncIterator

class LLMProvider(Protocol):
    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> AsyncIterator[str]:
        """Stream response tokens given conversation history."""
        ...

    async def cancel(self) -> None:
        """Cancel in-flight generation (for interruptions)."""
        ...

# Implementations: VLLMClient, APIClient (Claude/OpenAI)
```

### TTS Interface

```python
# src/tts/base.py
from typing import Protocol, AsyncIterator
import numpy as np

class TTSProvider(Protocol):
    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Stream PCM audio chunks (24kHz int16) from text.
        Each yielded chunk is playable immediately."""
        ...

    async def cancel(self) -> None:
        """Cancel in-flight generation."""
        ...

    def output_sample_rate(self) -> int:
        """Output audio sample rate (e.g., 24000)."""
        ...

# Implementations: OrpheusTTS (includes SNAC decode), ChatterboxTTS, XTTSTTS
```

### Configuration-Driven Model Selection

```yaml
# config/models.yaml
asr:
  provider: "nemotron"          # nemotron | parakeet | faster_whisper | moonshine
  model: "nvidia/nemotron-speech-streaming-en-0.6b"
  device: "cuda:0"
  options:
    chunk_ms: 560               # provider-specific options

llm:
  provider: "vllm"              # vllm | api
  model: "Qwen/Qwen3-32B-AWQ"
  device: "cuda:1"
  options:
    quantization: "awq"
    max_model_len: 8192
    port: 8001

tts:
  provider: "orpheus"           # orpheus | chatterbox | xtts
  model: "canopylabs/orpheus-3b-0.1-ft"
  device: "cuda:0"
  options:
    quantization: "fp8"
    voice: "user_voice"
    port: 8002
```

### Factory Pattern

```python
# src/main.py (simplified)
from src.asr import NemotronASR, ParakeetASR, FasterWhisperASR, MoonshineASR
from src.llm import VLLMClient, APIClient
from src.tts import OrpheusTTS, ChatterboxTTS, XTTSTTS

ASR_PROVIDERS = {
    "nemotron": NemotronASR,
    "parakeet": ParakeetASR,
    "faster_whisper": FasterWhisperASR,
    "moonshine": MoonshineASR,
}
LLM_PROVIDERS = {"vllm": VLLMClient, "api": APIClient}
TTS_PROVIDERS = {"orpheus": OrpheusTTS, "chatterbox": ChatterboxTTS, "xtts": XTTSTTS}

config = load_config("config/models.yaml")
asr = ASR_PROVIDERS[config.asr.provider](config.asr)
llm = LLM_PROVIDERS[config.llm.provider](config.llm)
tts = TTS_PROVIDERS[config.tts.provider](config.tts)

pipeline = Orchestrator(asr=asr, llm=llm, tts=tts)
```

Swapping models = change `config/models.yaml` + restart. No code changes.

---

## 2. Component Selection

### 2.1 Audio Capture and Playback

| Aspect | Choice | Rationale |
|--------|--------|-----------|
| Library | `sounddevice` 0.5.x | Low-latency callback API, PortAudio backend, numpy integration |
| Capture format | 16kHz, mono, int16 | ASR input standard; minimal bandwidth |
| Playback format | 24kHz, mono, int16 | Matches Orpheus TTS / SNAC output natively |
| Buffer size | 512 samples (32ms at 16kHz) | Matches Silero VAD v5 window requirement |

**Why not PyAudio**: `sounddevice` has a cleaner API, better maintained, and
supports the same PortAudio backend. PyAudio's callback model is more error-prone.

### 2.1b Audio Preprocessing

| Aspect | Choice | Rationale |
|--------|--------|-----------|
| Noise suppression | RNNoise (C library, `rnnoise-python` bindings) | Neural noise suppressor, < 1ms per chunk on CPU. Dramatically improves ASR accuracy in non-quiet environments. |
| Gain control | Simple running-average AGC | Normalize mic levels across different speakers/distances. Without AGC, quiet speech produces low-confidence VAD and poor ASR. |

**Pipeline position:** Raw mic audio → RNNoise → AGC → VAD → ASR

```python
# Applied in the audio capture callback before VAD
import rnnoise

denoiser = rnnoise.RNNoise()
clean_chunk = denoiser.process_frame(raw_chunk)  # < 1ms on CPU
```

### 2.2 Voice Activity Detection

| Aspect | Choice | Rationale |
|--------|--------|-----------|
| Model | Silero VAD v5 (ONNX) | < 1ms/chunk on CPU, 6000+ languages, battle-tested |
| Runtime | ONNX Runtime CPU | Avoids GPU contention; latency is negligible |
| Package | `silero-vad` 6.2.x (PyPI) | Official package with Python API |

**Configuration:**
```python
model = silero_vad.load_silero_vad(onnx=True)
# Process in 512-sample chunks at 16kHz (32ms)
# Returns speech probability float [0, 1]
```

### 2.3 Speech-to-Text (ASR)

**Primary recommendation: Nemotron Speech Streaming 0.6B**

| Aspect | Detail |
|--------|--------|
| Model | `nvidia/nemotron-speech-streaming-en-0.6b` |
| Architecture | Cache-Aware FastConformer-RNNT (600M params) |
| Framework | NVIDIA NeMo 25.11+ |
| VRAM | ~2 GB on GPU 0 |
| Chunk config | `att_context_size=[70, 6]` (560ms chunks, 7.07% WER) |
| Input | 16kHz mono WAV |
| Output | Punctuated, capitalized English text |

**Why Nemotron over Parakeet TDT v3:**
- Nemotron is purpose-built for streaming with cache-aware architecture
  (each frame encoded once; no overlapping recomputation)
- Configurable latency-accuracy tradeoff at inference time without retraining
- Parakeet TDT v3 can stream, but its TDT decoder was designed for batch/offline
  and streaming requires workarounds (see HuggingFace discussion threads)
- Nemotron at 560ms chunks achieves 7.07% average WER -- excellent for
  conversational use

**Why not Moonshine v2:**
- Moonshine v2 achieves remarkable CPU latency (50-148ms) but has higher WER
  than Nemotron on standard benchmarks
- We have dual 5090s with plenty of VRAM; using GPU-based ASR is the right call
- Moonshine is the fallback option if GPU memory becomes constrained

**Streaming approach:**
```python
# NeMo cache-aware streaming inference
# Audio chunks arrive from VAD -> fed to ASR in 560ms windows
# ASR emits partial transcripts as each chunk is processed
# Final transcript emitted when VAD signals SPEECH_END
```

### 2.4 Large Language Model

**Primary recommendation: Qwen3-32B (AWQ 4-bit)**

| Aspect | Detail |
|--------|--------|
| Model | `Qwen/Qwen3-32B-AWQ` |
| Parameters | 32B (dense) |
| Quantization | AWQ 4-bit (preserves quality, ~1% MMLU drop) |
| Inference | vLLM v0.8+ with `--quantization awq` |
| GPU | GPU 1, dedicated |
| VRAM | ~18 GB weights + 6-8 GB KV cache |
| Context | 8192 tokens (sufficient for conversation history) |

**Why Qwen3-32B over smaller models:**
- 32B at 4-bit fits in a single 32GB GPU with room for KV cache
- Significantly better reasoning, instruction following, and conversational
  quality compared to 7B/14B models
- Qwen3's "thinking mode" MUST be explicitly disabled (`enable_thinking=False`
  or equivalent chat template parameter). If thinking mode activates, the model
  emits `<think>...</think>` blocks before the actual response, adding hundreds
  of milliseconds of silence — a latency killer for voice.
- AWQ 4-bit quantization has only ~1% quality degradation on benchmarks
- Consider testing GPTQ or Marlin kernel-backed quantization on Blackwell —
  vLLM's Marlin kernels may give 10-15% faster decode throughput vs AWQ on SM120

**Why not Llama 3.x:**
- Qwen3-32B outperforms Llama 3.1 70B on many benchmarks while being half the
  size -- it fits on one GPU without tensor parallelism
- Llama 3.3 70B would require tensor parallelism across both GPUs, stealing
  VRAM from ASR/TTS

**vLLM server configuration:**
```bash
vllm serve Qwen/Qwen3-32B-AWQ \
  --quantization awq \
  --dtype float16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --tensor-parallel-size 1 \
  --device cuda:1 \
  --port 8001 \
  --enable-chunked-prefill \
  --max-num-seqs 1
```

**System prompt design:**
```
You are a helpful voice assistant. You speak naturally and conversationally.
Keep responses concise (1-3 sentences) unless the user explicitly asks for
detail. Never use markdown, bullet points, or formatting -- your output will
be spoken aloud. Avoid saying "as an AI" or similar disclaimers.

When generating responses, you may wrap critical segments with <no_interrupt>
tags to signal that this part should not be interrupted. Use sparingly:
- Delivering numbers, addresses, or instructions the user asked for
- Making a critical point in a debate/argument that you need to finish
- Correcting a dangerous misunderstanding
Do NOT overuse this. Most of your response should be interruptible.
```

**Generation parameters:**
```python
{
    "temperature": 0.7,
    "max_tokens": 256,      # Hard ceiling to prevent runaway responses
    "extra_body": {
        "chat_template_kwargs": {"enable_thinking": False}  # CRITICAL: disable thinking mode
    }
}
```

### 2.5 Text-to-Speech

**Primary recommendation: Orpheus TTS 3B (FP16, LoRA fine-tuned on user's voice)**

| Aspect | Detail |
|--------|--------|
| Model | `canopylabs/orpheus-3b-0.1-ft` (base for fine-tuning) |
| Architecture | Llama-3B backbone + SNAC audio tokenizer |
| Fine-tuning | LoRA (rank 64) on user's voice recordings |
| Quantization | FP16 (not FP8 — preserves prosody/voice quality for fine-tuned voices) |
| Inference | vLLM v0.8+ with streaming (validate word-skipping bug first — see Phase 0) |
| Audio codec | SNAC (24kHz, 3-layer hierarchical VQ) |
| GPU | GPU 0 |
| VRAM | ~9 GB weights + ~3 GB KV cache (FP16) |

**Why FP16 over FP8:** FP8 on a 3B model is aggressive and may degrade prosody,
especially for fine-tuned voices where the LoRA adapter was trained in BF16.
The VRAM difference is only ~3 GB (9 GB vs 6 GB), and we have 21 GB of
headroom on GPU 0. Only switch to FP8 if side-by-side testing shows no
perceptual quality loss.

**SNAC token architecture:**
- Orpheus generates a flat sequence of audio tokens with offset 128266
- Every 7 consecutive tokens form one audio frame:
  - Token 0: Layer 0 (coarse, 1 code)
  - Token 1: Layer 1a (medium, 1 code)
  - Token 2-3: Layer 2a-2b (fine, 2 codes)
  - Token 4: Layer 1b (medium, 1 code)
  - Token 5-6: Layer 2c-2d (fine, 2 codes)
- Total per frame: 1 coarse + 2 medium + 4 fine = 7 tokens
- SNAC decoder reconstructs 24kHz audio from these 3 layers

**Streaming TTS approach (word-level flushing):**
1. Text arrives token-by-token from LLM
2. Flush to TTS after the first 2-3 words (not a full sentence). This
   eliminates 100-300ms of text accumulation delay. Orpheus handles short
   inputs well. Subsequent flushes happen at sentence boundaries for
   better prosody.
3. Send to Orpheus server with `stream=True`
4. Collect audio tokens in groups of 7
5. Decode each group through SNAC immediately (~2-5ms per decode)
6. Apply crossfade on PCM chunk boundaries (5ms overlap — fade-out of
   chunk N overlaps with fade-in of chunk N+1, not simple concatenation
   which produces volume dips)
7. Push PCM chunk to playback queue

**vLLM server configuration:**
```bash
# NOTE: gpu-memory-utilization is calculated dynamically at startup.
# See scripts/start_all.sh — it measures ASR + SNAC VRAM usage first,
# then allocates remaining budget to vLLM TTS.
vllm serve canopylabs/orpheus-3b-0.1-ft \
  --dtype float16 \
  --gpu-memory-utilization ${TTS_GPU_UTIL} \
  --max-model-len 4096 \
  --device cuda:0 \
  --port 8002 \
  --enable-chunked-prefill \
  --max-num-seqs 1
```

**CRITICAL: Validate vLLM + Orpheus before building TTS integration.**
vLLM has a known word-skipping bug with Orpheus (Issue #251). Phase 0 of the
implementation plan includes a go/no-go test. If vLLM fails, switch to
orpheus-cpp (llama.cpp backend) or SGLang.

**Prompt format:**
```
<custom_voice>: Hello, how can I help you today?
```
Where `<custom_voice>` is the speaker tag from fine-tuning (e.g., "user_voice").

### 2.6 Audio Codec (SNAC Decoder)

| Aspect | Detail |
|--------|--------|
| Model | `hubertsiuzdak/snac_24khz` |
| Package | `snac` (PyPI) |
| Output | 24kHz, mono, float32 -> convert to int16 PCM |
| VRAM | ~1 GB on GPU 0 |
| Latency | 2-5ms per 7-token frame decode |

```python
from snac import SNAC

snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to("cuda:0")
```

---

## 3. GPU Memory Budget

### GPU 0 -- I/O GPU (ASR + TTS)

| Component | Weights | KV Cache / Buffers | Total |
|-----------|---------|--------------------|-------|
| Qwen3-ASR-1.7B (BF16, vLLM 20% util) | 3.9 GB | 2.5 GB KV cache (max_model_len=2048) | 6.4 GB |
| Qwen3-TTS-1.7B (BF16, custom server) | 4.3 GB | -- | 4.3 GB |
| PyTorch / CUDA overhead (2 processes) | -- | 1.0 GB | 1.0 GB |
| **Total** | **8.2 GB** | **3.5 GB** | **11.7 GB** |
| **Available** | | | **32.0 GB** |
| **Headroom** | | | **20.3 GB** |

ASR and TTS never run simultaneously at peak load (turn-based conversation).
They share GPU 0 with no contention. ASR uses only 20% GPU memory utilization
since it processes short audio clips (~1-2K tokens).

### GPU 1 -- Brain GPU (LLM, dedicated)

| Component | Weights | KV Cache / Buffers | Total |
|-----------|---------|--------------------|-------|
| Qwen3-14B-AWQ (4-bit Marlin, vLLM 90% util) | 9.4 GB | ~19.4 GB KV cache (FP8, max_model_len=8192) | 28.8 GB |
| PyTorch / CUDA overhead | -- | 1.0 GB | 1.0 GB |
| **Total** | **9.4 GB** | **20.4 GB** | **29.8 GB** |
| **Available** | | | **32.0 GB** |
| **Headroom** | | | **2.2 GB** |

FP8 KV cache (`--kv-cache-dtype fp8`) halves KV memory per token vs FP16,
effectively doubling context capacity. With 90% GPU utilization on a dedicated
GPU, the LLM has ample KV cache for long multi-turn conversations.

### GPUs 2-3 -- Free

Reserved for future use (second LLM for A/B testing, larger model upgrades,
ComfyUI/ai-toolkit workloads).

### Memory Safety Analysis

- GPU 0 has 20 GB of headroom. This is intentionally generous because:
  - ASR and TTS may briefly overlap during interruption transitions
  - LoRA adapter weights add ~100-200 MB
  - Future expansion (larger ASR model, additional TTS voices)

- GPU 1 has ~2 GB of headroom. This is adequate because:
  - Single-user system with `max-num-seqs=1`
  - 8192 context window covers long conversations with room for RAG context
  - No other models compete for this GPU
  - FP8 KV cache keeps memory efficient

---

## 4. Latency Budget

### Target: < 500ms from end-of-speech to first audible TTS output

| Stage | Component | Latency | Cumulative | Notes |
|-------|-----------|---------|------------|-------|
| 1 | VAD: detect speech end | ~32ms | 32ms | One chunk processing time (actual silence detection threshold is configurable separately) |
| 2 | ASR: finalize last chunk | ~80-160ms | 192ms | Nemotron 160ms chunk (att_context_size=[70,1]) for lowest latency; partial transcripts already streamed during speech |
| 3 | LLM: time to first token | ~100-200ms | 392ms | Qwen3-32B AWQ on RTX 5090; prompt is short (conversation history); vLLM prefill is fast with chunked prefill |
| 4 | LLM: first ~5 tokens | ~25-50ms | 442ms | Need enough text to form a TTS-worthy fragment (~1 word) |
| 5 | TTS: first audio frame | ~50-100ms | 542ms | Orpheus prefill + first 7 SNAC tokens generated |
| 6 | SNAC: decode first frame | ~3ms | 545ms | Decode 7 tokens to PCM |
| 7 | Audio: playback buffer fill | ~10ms | 555ms | Minimal buffering before playback starts |

**Estimated total: ~400-555ms**

### Latency Optimization Strategies

**If over 500ms:**

1. **Reduce ASR latency**: Use Nemotron 80ms chunk config (`[70, 0]`). WER
   increases from 7.07% to 8.43% but saves 80ms. Net: ~320ms for stages 1-2.

2. **Speculative LLM prefill**: While ASR is processing the final chunk, begin
   prefilling the LLM with conversation history + partial transcript. When the
   final transcript arrives, only the last few tokens need prefilling.

3. **Reduce TTS startup**: Begin TTS generation after the first complete word
   from LLM (not a full sentence). Orpheus handles short inputs well.

4. **Sentence-level pipelining**: While TTS speaks the first sentence, the LLM
   continues generating the next sentence. The user perceives zero inter-sentence
   gap.

**If well under 500ms (likely):**
- Increase Nemotron chunk size to 560ms for better WER (7.07%)
- The extra ASR accuracy is worth the latency when we have budget to spare
- Use the headroom for more natural pause detection (longer silence threshold)

### Throughput Considerations

- LLM token generation: ~40-60 tok/s for Qwen3-32B AWQ on RTX 5090
- At average speaking rate of 150 words/min = 2.5 words/sec = ~3.3 tokens/sec
- LLM generates tokens ~15x faster than speech rate -- no throughput bottleneck
- TTS generates audio faster than real-time playback -- no throughput bottleneck

---

## 5. Project Structure

```
stt/
|-- README.md
|-- ARCHITECTURE.md                  # This document
|-- pyproject.toml                   # Project metadata and dependencies
|-- requirements.txt                 # Pinned dependencies
|
|-- config/
|   |-- default.yaml                 # Default configuration
|   |-- models.yaml                  # Model paths, GPU assignments, quantization
|   +-- voices/                      # Voice-specific configs
|       +-- user_voice.yaml          # LoRA adapter path, speaker tag
|
|-- src/
|   |-- __init__.py
|   |-- main.py                      # Entry point: starts all services, runs event loop
|   |-- state.py                     # AgentState enum, shared state management
|   |
|   |-- audio/
|   |   |-- __init__.py
|   |   |-- capture.py               # Microphone input via sounddevice
|   |   |-- playback.py              # Speaker output via sounddevice
|   |   +-- ring_buffer.py           # Thread-safe ring buffer for audio chunks
|   |
|   |-- vad/
|   |   |-- __init__.py
|   |   |-- base.py                  # Abstract VAD interface (Protocol)
|   |   +-- silero.py                # Silero VAD implementation
|   |
|   |-- asr/
|   |   |-- __init__.py
|   |   |-- base.py                  # Abstract ASR interface (Protocol)
|   |   |-- nemotron.py              # Nemotron cache-aware streaming implementation
|   |   |-- parakeet.py              # Parakeet TDT implementation (swap-in)
|   |   |-- faster_whisper.py        # Faster-Whisper implementation (swap-in)
|   |   +-- moonshine.py             # Moonshine CPU implementation (swap-in)
|   |
|   |-- llm/
|   |   |-- __init__.py
|   |   |-- base.py                  # Abstract LLM interface (Protocol)
|   |   |-- vllm_client.py           # vLLM OpenAI-compatible streaming client
|   |   |-- api_client.py            # External API client (Claude, OpenAI — swap-in)
|   |   |-- conversation.py          # Conversation history management
|   |   +-- prompts.py               # System prompt, formatting
|   |
|   |-- tts/
|   |   |-- __init__.py
|   |   |-- base.py                  # Abstract TTS interface (Protocol)
|   |   |-- orpheus.py               # Orpheus + SNAC implementation
|   |   |-- chatterbox.py            # Chatterbox implementation (swap-in)
|   |   |-- xtts.py                  # Coqui XTTS implementation (swap-in)
|   |   +-- codecs/
|   |       |-- __init__.py
|   |       +-- snac.py              # SNAC token -> PCM audio conversion
|   |
|   |-- preprocessing/
|   |   |-- __init__.py
|   |   |-- rnnoise.py                # RNNoise neural noise suppression wrapper
|   |   +-- agc.py                    # Automatic gain control
|   |
|   +-- pipeline/
|       |-- __init__.py
|       |-- orchestrator.py           # Main pipeline: connects all stages
|       |-- interruption.py           # Smart interruption detection and classification
|       |-- streaming.py              # Streaming helpers (async generators, backpressure)
|       +-- latency_tracker.py        # Per-stage timestamps, P50/P90/P99 histograms
|
|-- scripts/
|   |-- start_llm_server.sh          # Launch vLLM for Qwen3-32B on GPU 1
|   |-- start_tts_server.sh          # Launch vLLM for Orpheus on GPU 0
|   |-- start_all.sh                 # Launch everything
|   |-- test_audio.py                # Test mic/speaker round-trip
|   |-- test_asr.py                  # Test ASR standalone
|   |-- test_tts.py                  # Test TTS standalone
|   +-- benchmark_latency.py         # End-to-end latency measurement
|
|-- finetune/
|   |-- README.md                    # Fine-tuning instructions
|   |-- collect_audio.py             # Record training audio from microphone
|   |-- preprocess.py                # Resample, normalize, segment audio
|   |-- prepare_dataset.py           # Format dataset for Orpheus/Unsloth
|   |-- train_lora.py                # LoRA fine-tuning script
|   |-- evaluate.py                  # MOS / similarity evaluation
|   +-- config/
|       +-- lora_config.yaml         # LoRA hyperparameters
|
+-- tests/
    |-- test_vad.py
    |-- test_asr_streaming.py
    |-- test_llm_streaming.py
    |-- test_tts_streaming.py
    |-- test_snac_decoder.py
    |-- test_pipeline.py
    +-- test_interruption.py
```

---

## 6. Data Pipeline Design

### 6.1 Concurrency Architecture: Hybrid Async + Threads

```
Thread 1: Audio Capture          Thread 2: Audio Playback
  (sounddevice callback)           (sounddevice callback)
         |                                  ^
         | audio chunks (32ms)              | PCM chunks (100ms)
         v                                  |
  +----- Main asyncio Event Loop (Thread 0) -----+
  |                                               |
  |   VAD Task          ASR Task                  |
  |     |                 |                       |
  |     | speech chunks   | transcript            |
  |     v                 v                       |
  |   ASR Queue  --->  LLM Task                   |
  |                      |                        |
  |                      | token stream            |
  |                      v                        |
  |                   TTS Task                    |
  |                      |                        |
  |                      | audio tokens           |
  |                      v                        |
  |                SNAC Decode Task               |
  |                      |                        |
  |                      | PCM chunks             |
  |                      v                        |
  |               Playback Queue                  |
  +-----------------------------------------------+
```

### 6.2 Why Hybrid (Not Pure Threads, Not Pure Multiprocessing)

**asyncio for orchestration** because:
- All model servers expose HTTP streaming APIs (vLLM OpenAI-compatible)
- `aiohttp` / `httpx` async clients handle streaming responses naturally
- asyncio queues provide clean backpressure between pipeline stages
- Cancellation (for interruption handling) is straightforward with asyncio tasks

**Threads for audio I/O** because:
- `sounddevice` uses a C callback that must return within the audio buffer period
- Audio callbacks cannot `await` -- they must be synchronous and fast
- The GIL is not a concern: audio callbacks do minimal Python work (copy buffer
  to deque), and the heavy computation happens in C/CUDA (vLLM, NeMo, SNAC)

**Not multiprocessing** because:
- All GPU models run as separate vLLM server processes anyway
- The orchestrator is I/O-bound (waiting on HTTP streams), not CPU-bound
- Shared state (AgentState, conversation history) is simpler with threads + asyncio
  than with multiprocessing IPC

### 6.3 End-to-End Streaming Flow (Detailed)

```python
# Pseudocode for the main pipeline

async def pipeline_loop():
    while True:
        # Stage 1: Wait for speech
        transcript = await asr_output_queue.get()  # Blocks until VAD -> ASR completes

        # Stage 2: Stream LLM response
        state.set(AgentState.THINKING)
        llm_stream = llm_client.chat_stream(
            messages=conversation.format(transcript),
            temperature=0.7,
            max_tokens=256,
        )

        # Stage 3: Stream LLM tokens -> TTS -> SNAC -> Playback
        state.set(AgentState.SPEAKING)
        text_buffer = ""
        async for token in llm_stream:
            if state.is_interrupted():
                break

            text_buffer += token
            # Flush to TTS on sentence boundary or buffer threshold
            if should_flush(text_buffer):
                await tts_and_play(text_buffer)
                text_buffer = ""

        # Flush remaining text
        if text_buffer and not state.is_interrupted():
            await tts_and_play(text_buffer)

        state.set(AgentState.LISTENING)


async def tts_and_play(text: str):
    """Stream text through TTS -> SNAC -> playback."""
    token_buffer = []
    async for audio_token in tts_client.generate_stream(text):
        if state.is_interrupted():
            return
        token_buffer.append(audio_token)
        if len(token_buffer) >= 7:  # One SNAC frame
            pcm = snac_decoder.decode(token_buffer[:7])
            token_buffer = token_buffer[7:]
            await playback_queue.put(pcm)
```

### 6.4 Streaming ASR Detail

The ASR component uses Nemotron's cache-aware streaming mode:

```python
# Pseudocode for ASR streaming

async def asr_task():
    """Continuously process audio from VAD, emit transcripts."""
    while True:
        # Wait for VAD to signal speech start
        speech_chunks = []
        async for chunk in vad_speech_stream():
            speech_chunks.append(chunk)

            # Stream chunks to Nemotron in 560ms windows
            if len(speech_chunks) * 32 >= 560:  # 560ms worth of chunks
                partial = await nemotron.process_chunk(speech_chunks)
                speech_chunks = []
                # Optionally emit partial transcript for speculative LLM prefill

        # VAD signaled speech end -- get final transcript
        final_transcript = await nemotron.finalize()
        nemotron.reset_cache()  # Clear encoder cache for next utterance
        await asr_output_queue.put(final_transcript)
```

### 6.5 Queue Specifications

All queues that cross thread/asyncio boundaries use `janus>=1.0`. This provides
a sync side for threads and an async side for coroutines in a single queue.
Do NOT mix `janus`, `queue.Queue`, and `asyncio.Queue` in different parts of
the codebase — standardize on `janus`.

| Queue | Type | Max Size | Element Type | Producer | Consumer |
|-------|------|----------|-------------|----------|----------|
| `vad_audio_queue` | `janus.Queue` | 200 | `np.ndarray` (512 samples) | Audio capture thread (sync put) | VAD task (async get) |
| `asr_output_queue` | `asyncio.Queue` | 10 | `str` (transcript) | ASR task (async) | Orchestrator (async) |
| `playback_queue` | `janus.Queue` | 50 | `np.ndarray` (PCM chunk) | SNAC decode (async put) | Audio playback thread (sync get with timeout) |

**Playback queue draining during interruption:** The playback callback uses
`sync_q.get(timeout=0.01)` — non-blocking with timeout. When interrupted,
the asyncio side calls `drain()` to discard all buffered audio. The playback
callback checks a `threading.Event` (`stop_playback`) on each invocation and
outputs silence (zeros) when set.

### 6.6 Error Handling and Recovery

| Failure Mode | Detection | Recovery |
|-------------|-----------|----------|
| vLLM LLM server crash | HTTP connection error | systemd auto-restarts; retry 3x with backoff; announce "I'm having trouble thinking right now" via pre-recorded audio |
| vLLM TTS server crash | HTTP connection error | systemd auto-restarts; retry 3x; fall back to pre-recorded error message |
| ASR returns empty transcript | Empty string check | Ignore; return to LISTENING state |
| Audio device disconnected | sounddevice exception | Attempt reconnection every 2s; log error |
| GPU OOM | CUDA error propagated via vLLM | Reduce max_model_len dynamically; restart affected vLLM server |
| GPU memory fragmentation | Monitor `torch.cuda.memory_stats()` fragmentation | Schedule graceful vLLM restart during conversation pause. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` mitigates this. |
| LLM repetition loop | Detect same 10-token sequence 3x in a row | Abort generation; respond with "Let me try that again" |
| TTS garbled output | Monitor SNAC token entropy for out-of-distribution | Abort current TTS; retry with same text |
| Context window overflow | Token count approaching 8192 | Sliding window: drop oldest turns, keep last N. Summarize if needed. |

---

## 7. Fine-tuning Pipeline

### 7.1 Overview

Fine-tune Qwen3-TTS 1.7B with LoRA to clone the user's voice. Qwen3-TTS uses a
custom multi-component architecture (Talker + CodePredictor + SpeakerEncoder)
with a proprietary 16-codebook codec at 12.5 Hz — not SNAC. Training requires
the `qwen-tts` package and a custom training loop.

The training pipeline lives in `training/` and includes three critical bug fixes
for the official Qwen3-TTS training code (see Section 7.6).

### 7.2 Data Collection Requirements

| Parameter | Requirement |
|-----------|-------------|
| Total audio | 10-30 minutes (30-100 clips). Quality matters more than quantity. |
| Quality | Clean, quiet room, consistent microphone placement |
| Format | 24kHz, mono, WAV |
| Content | Diverse: conversational, questions, short responses, technical |
| Reference clip | One clean 3-10s clip designated as `ref_audio` for all samples |
| Transcript | Exact text for each recording (from `recording_script.md`) |

**Recording tool (`training/record.py`):**
- Runs on Mac, records 24kHz mono WAV clips
- Interactive: shows sentence, press Enter to start/stop
- Auto-trims silence, supports playback/redo/skip
- Outputs `training/clips/clip_NNNN.wav`

**Recommended clips (110 total, ~12-18 minutes):**
- Batch 1 (Conversational): ALL 50 — core voice agent usage
- Batch 12 (Short Responses): ALL 40 — frequent agent output
- Batch 5 (Questions): first 10 — intonation variety
- Batch 3 (Technical): first 10 — agent explaining things

### 7.3 Pipeline Workflow

```bash
# 1. Record clips on Mac
python training/record.py                              # → training/clips/

# 2. Transfer to GPU server
scp -r training/clips/ user@gpu-server:/path/to/voice-agent/training/clips/

# 3. Validate clips + generate manifest (designate clip 1 as reference)
python training/preprocess.py --ref-clip 1             # → manifest_train.jsonl, manifest_val.jsonl

# 4. Encode audio with Qwen3-TTS tokenizer (16 codebooks × 12.5 Hz)
python training/prepare_data.py --input training/manifest_train.jsonl --output training/data_train.jsonl
python training/prepare_data.py --input training/manifest_val.jsonl --output training/data_val.jsonl

# 5. Train (LoRA, ~30-60 min on RTX 5090)
python training/train.py --train training/data_train.jsonl --val training/data_val.jsonl --speaker hrag

# 6. Test inference
python training/infer.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --text "Hello world"

# 7. Evaluate
python training/evaluate.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --val training/data_val.jsonl
```

### 7.4 Audio Preprocessing (`training/preprocess.py`)

Validates recorded clips and generates JSONL manifests:
1. Matches clips to transcripts from `recording_script.md`
2. Validates: 24kHz sample rate, mono, no clipping, reasonable duration
3. Assigns the designated reference clip as `ref_audio` for all entries
4. Splits into train (90%) and validation (10%) sets
5. Outputs `manifest_train.jsonl` and `manifest_val.jsonl`

### 7.5 Dataset Preparation (`training/prepare_data.py`)

Encodes audio using `Qwen3TTSTokenizer` (the Qwen3-TTS-Tokenizer-12Hz codec):

- Input: JSONL with `audio`, `text`, `ref_audio` fields
- Output: JSONL with added `audio_codes` field (shape `[T, 16]`)
- Codec: 16 parallel codebooks, 12.5 frames/second, 2048 codes per codebook
- Codebook 0: semantic (WavLM-guided), codebooks 1-15: acoustic (RVQ)
- Batched encoding (~16 clips at once) on GPU

### 7.6 Training — Bug Fixes

The official `sft_12hz.py` has three confirmed bugs. Our `training/train.py`
includes all fixes:

**Bug 1: Missing `text_projection` (GitHub #188)**
Official code passes raw text embeddings without the projection layer. During
inference, `text_projection()` is always called. Fix: wrap text embedding with
`model.talker.text_projection(...)`.

**Bug 2: Double label-shift (GitHub #179)**
Official code manually shifts inputs `[:,:-1]` and labels `[:,1:]`, then
HuggingFace's `ForCausalLMLoss` shifts labels again internally. Result: model
predicts 2 positions ahead → speech accelerates each epoch. Fix: pass full
sequences, let `ForCausalLMLoss` shift once.

Verified impact (community measurement):
| Version | Start Loss | End Loss | Audio Quality |
|---------|-----------|----------|---------------|
| Buggy | 22 | 13 | "very fast speech" |
| Fixed | 8.3 | 7.8 | correct speed |

**Bug 3: Sub-talker loss uses wrong loss function**
The code predictor predicts codebooks 1-15 at specific positions (not
next-token). `ForCausalLMLoss`'s internal shift is incorrect here. Fix: use
direct `F.cross_entropy` instead.

### 7.7 LoRA Training Configuration

```yaml
# training/config/train_config.yaml

# LoRA parameters
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

# Training — CRITICAL: lr=2e-6, NOT the official default 2e-5
learning_rate: 2.0e-6        # 2e-5 causes noise/divergence
num_epochs: 10
batch_size: 4
gradient_accumulation_steps: 8  # effective batch = 32
mixed_precision: bf16
attn_implementation: sdpa     # flash_attention_2 not supported on RTX 5090

# Loss
sub_talker_loss_weight: 0.3   # loss = talker_loss + 0.3 * sub_talker_loss
```

**VRAM estimates (1.7B model, bf16):**
| Method | VRAM | Training Time (100 clips) |
|--------|------|--------------------------|
| LoRA (r=16) | ~8-12 GB | ~30-60 min |
| Full SFT | ~18-22 GB | ~2-4 hours |

### 7.8 Inference with Fine-tuned Model

```python
# training/infer.py handles the full flow:
# 1. Load base model (Qwen/Qwen3-TTS-12Hz-1.7B-Base)
# 2. Load LoRA adapter and merge
# 3. Apply speaker config (spk_id mapping)
# 4. Inject speaker embedding into codec_embedding.weight[3000]
# 5. Generate via tts.generate_custom_voice(text=..., speaker="hrag")
```

**CRITICAL: Use `lora_scale=0.3` at inference (not 1.0)**. Scale 1.0 over-steers
and produces noisy/distorted output. Safe range: 0.25-0.35.

### 7.9 Evaluation

**Objective metrics (`training/evaluate.py`):**
- Speaker Embedding Cosine Similarity (SECS): target > 0.85
- Character Error Rate (CER): re-transcribe with ASR, target < 5%
- Generation RTF: should be < 0.5 on RTX 5090

**Subjective evaluation:**
- Listen to generated samples in `training/output/eval_samples/`
- Compare fine-tuned voice vs zero-shot clone vs ground truth

### 7.10 Deploying the Fine-tuned Model

After training:

1. Merge LoRA adapter into base model (done automatically by `infer.py`)
2. Point the Qwen3-TTS FastAPI server at the merged checkpoint
3. Update `config/voices/` with the new voice profile
4. Restart TTS server

---

## 8. MVP Implementation Plan

### Phase 0: Validation Gate (Week 1, Day 1)

**Goal:** Go/no-go decision on Orpheus + vLLM before building anything.

**Tasks:**
1. Install vLLM, download Orpheus 3B
2. Launch Orpheus via vLLM on GPU 0 with `--dtype float16`
3. Generate 100 test utterances across varied sentence types
4. Transcribe all generated audio with Whisper/Nemotron
5. Measure CER (Character Error Rate) of generated vs input text
6. Listen to 20 random samples for audible word-skipping or artifacts

**Decision:**
- CER < 10% AND no audible word-skipping → proceed with vLLM
- CER > 10% OR frequent word-skipping → test orpheus-cpp (llama.cpp GGUF)
- If orpheus-cpp also fails → evaluate Chatterbox or Dia as TTS replacement

**Validation:** Concrete TTS backend decision documented before writing any
integration code.

### Phase 1: Audio Foundation (Week 1, Days 1-2)

**Goal:** Capture microphone audio and play it back through speakers.

**Tasks:**
1. Set up Python project with `pyproject.toml`, install `sounddevice`, `numpy`
2. Implement `src/audio/capture.py`: callback-based mic capture at 16kHz mono
3. Implement `src/audio/playback.py`: callback-based speaker output at 24kHz mono
4. Implement `src/audio/ring_buffer.py`: thread-safe deque-based buffer
5. Write `scripts/test_audio.py`: loopback test (mic -> resample 16k->24k -> speaker)

**Validation:** Hear your own voice through speakers with < 100ms perceived delay.

**Key risk:** Audio device configuration (ALSA/PulseAudio/PipeWire). Verify with
`python -c "import sounddevice; print(sounddevice.query_devices())"` first.

### Phase 2: VAD Integration (Week 1, Days 3-4)

**Goal:** Detect when the user starts and stops speaking.

**Tasks:**
1. Install `silero-vad`
2. Implement `src/vad/silero.py`: wrap Silero model, emit SPEECH_START/SPEECH_END events
3. Integrate VAD into the audio capture callback
4. Implement state machine: IDLE -> SPEECH_ACTIVE -> SPEECH_END -> IDLE
5. Test: print detected speech segments with timestamps

**Validation:** VAD correctly detects speech boundaries in real-time.

### Phase 3: ASR Integration (Week 1, Days 5-7)

**Goal:** Transcribe detected speech segments to text.

**Tasks:**
1. Install NeMo toolkit (`pip install nemo_toolkit[asr]`)
2. Download Nemotron Speech Streaming 0.6B
3. Implement `src/asr/nemotron.py`: cache-aware streaming inference wrapper
4. Implement `src/asr/client.py`: receives audio chunks from VAD, streams to ASR
5. Connect: VAD speech chunks -> ASR -> print transcript
6. Write `scripts/test_asr.py`: standalone ASR test with file and live audio

**Validation:** Speak into mic, see accurate transcript printed in real-time.

### Phase 4: LLM Integration (Week 2, Days 1-3)

**Goal:** Generate intelligent responses to transcribed speech.

**Tasks:**
1. Install vLLM (`pip install vllm`)
2. Write `scripts/start_llm_server.sh`: launch Qwen3-32B on GPU 1
3. Implement `src/llm/client.py`: async streaming client using `httpx`
4. Implement `src/llm/conversation.py`: manage message history with sliding
   window pruning (keep last N turns, summarize older context when approaching
   8192 token limit — ~40 turns before pruning needed)
5. Implement `src/llm/prompts.py`: system prompt for voice assistant behavior
   (include `<no_interrupt>` tag instructions, disable thinking mode)
6. Connect: ASR transcript -> LLM stream -> print response tokens
7. Test: speak a question, see LLM response stream to terminal

**Validation:** Natural conversational responses appearing within ~300ms of
speech end. Verify GPU 1 memory usage matches budget.

### Phase 5: TTS Integration -- Pre-trained Voice (Week 2, Days 4-7)

**Goal:** Speak LLM responses aloud using Orpheus TTS (default voice first).

**Tasks:**
1. Download Orpheus TTS 3B fine-tuned model
2. Write `scripts/start_tts_server.sh`: launch vLLM for Orpheus on GPU 0
3. Install `snac` package, implement `src/tts/snac_decoder.py`
4. Implement `src/tts/orpheus.py`: prompt formatting, speaker tag
5. Implement `src/tts/client.py`: async streaming client, token accumulation
6. Connect: LLM tokens -> accumulate sentence -> TTS stream -> SNAC decode -> playback
7. Test full loop: speak -> hear AI respond in Orpheus default voice

**Validation:** Full voice-to-voice loop working. Measure end-to-end latency.
Should be under 1 second even without optimization. Default voice sounds natural.

### Phase 6: Voice Fine-tuning (Week 3)

**Goal:** Fine-tune Orpheus TTS to speak in the user's voice.

**Tasks:**
1. Record training data using `finetune/collect_audio.py` (target: 300+ utterances)
2. Preprocess with `finetune/preprocess.py` (resample, normalize, segment)
3. Prepare dataset with `finetune/prepare_dataset.py`
4. Run LoRA training with `finetune/train_lora.py`
5. Evaluate with `finetune/evaluate.py` (SECS, CER, subjective listening)
6. Iterate: adjust LoRA rank, learning rate, data quantity if needed
7. Deploy fine-tuned model to vLLM TTS server
8. Test full loop with cloned voice

**Validation:** AI responses sound like the user. SECS > 0.85. No obvious
artifacts or monotone issues.

### Phase 7: Streaming Optimization (Week 4, Days 1-4)

**Goal:** Achieve < 500ms end-to-end latency with smooth streaming.

**Tasks:**
1. Implement sentence-level streaming: flush to TTS on sentence boundaries
   while LLM continues generating
2. Implement speculative ASR-to-LLM prefill: begin LLM prefill with partial
   transcript, update when final arrives
3. Tune Nemotron chunk size for optimal latency/accuracy tradeoff
4. Tune TTS initial chunk size (fewer SNAC groups for first chunk, larger for
   subsequent)
5. Implement fade-in/out on PCM chunk boundaries to eliminate clicks
6. Write `scripts/benchmark_latency.py`: measure each stage independently
7. Profile and optimize any Python-side bottlenecks

**Validation:** Measured end-to-end latency consistently under 500ms. No audio
artifacts (clicks, pops, gaps between chunks).

### Phase 8: Interruption Handling + Polish (Week 4, Days 5-7)

**Goal:** Handle user interruptions gracefully. Production-quality error handling.

**Tasks:**
1. Implement `src/state.py`: AgentState with thread-safe transitions
2. Implement `src/pipeline/interruption.py`: detect speech during playback,
   cancel in-flight requests, transition state
3. Test interruption scenarios:
   - User interrupts mid-sentence -> agent stops, listens, responds
   - User interrupts near end of response -> agent finishes naturally
   - Rapid back-and-forth (stress test)
4. Implement error recovery for each failure mode (see section 6.6)
5. Add logging (structured, with latency measurements per stage)
6. Add graceful shutdown (Ctrl+C cleans up audio devices, vLLM connections)
7. End-to-end testing with extended conversations

**Validation:** Interruptions feel natural. No zombie audio playing after
interruption. System recovers from model server crashes. Can run for 30+ minutes
without degradation.

---

## 9. Architecture Decision Records

### ADR-001: GPU Split Strategy -- ASR+TTS on GPU 0, LLM on GPU 1

**Status:** Accepted

**Context:**
We have 2x RTX 5090 (32GB each) and need to run ASR (0.6B), LLM (32B quantized),
and TTS (3B). These models have very different sizes and usage patterns.

**Decision:**
Place the LLM alone on GPU 1 (it is the largest model at ~24GB with KV cache).
Co-locate ASR, TTS, and SNAC decoder on GPU 0 (~11GB total). ASR and TTS have
complementary usage patterns -- ASR runs while the user speaks, TTS runs while
the agent speaks -- so they rarely compete for GPU compute simultaneously.

**Consequences:**
- Positive: LLM gets a full dedicated GPU with maximum KV cache capacity
- Positive: No tensor parallelism overhead (simpler setup, no NVLink needed)
- Positive: ASR and TTS share GPU 0 efficiently due to turn-based pattern
- Negative: During interruption transitions, ASR and TTS briefly overlap on GPU 0
  (mitigated by 21GB headroom)
- Negative: Cannot upgrade to a larger LLM without rearchitecting GPU split

---

### ADR-002: Nemotron Speech Streaming over Parakeet TDT v3 for ASR

**Status:** Accepted

**Context:**
Both Parakeet TDT v3 0.6B and Nemotron Speech Streaming 0.6B are NVIDIA 600M
parameter ASR models. Parakeet has the highest benchmark accuracy overall.
Nemotron is specifically designed for streaming with a cache-aware architecture.

**Decision:**
Use Nemotron Speech Streaming 0.6B as the primary ASR model.

**Consequences:**
- Positive: Native streaming design -- each audio frame encoded once, no
  overlapping recomputation
- Positive: Configurable latency/accuracy tradeoff at runtime (80ms to 1.12s chunks)
- Positive: Purpose-built for voice agent use cases
- Negative: English-only (Parakeet v3 supports 25 languages -- irrelevant for
  this MVP but matters for future expansion)
- Negative: Requires NeMo framework (heavier dependency than a simple
  HuggingFace model)

**Alternatives considered:**
- Parakeet TDT v3: Better offline accuracy but streaming is a workaround, not
  native. Multiple open issues on HuggingFace about streaming behavior.
- Moonshine v2: Best CPU latency (50ms) but we have GPU budget; WER is higher.
  Good fallback if GPU memory becomes constrained.

---

### ADR-003: Qwen3-32B over Llama 3.x 70B for LLM

**Status:** Accepted

**Context:**
We need the most capable LLM that fits on a single RTX 5090 (32GB). Options
include Qwen3-32B (AWQ 4-bit, ~24GB), Qwen3-14B (AWQ 4-bit, ~14GB), and
Llama 3.3 70B (which would require tensor parallelism across both GPUs).

**Decision:**
Use Qwen3-32B with AWQ 4-bit quantization on GPU 1.

**Consequences:**
- Positive: Fits on a single GPU -- no tensor parallelism complexity
- Positive: Competitive with Llama 3.1 70B on many benchmarks at half the size
- Positive: Leaves GPU 0 entirely for ASR + TTS
- Positive: AWQ 4-bit has only ~1% quality degradation
- Negative: 32B model has slower prefill than 14B (mitigated by short conversation
  context and chunked prefill)
- Negative: Less community tooling/fine-tuning ecosystem compared to Llama
  (acceptable since we are not fine-tuning the LLM)

---

### ADR-004: vLLM as Inference Server (Conditional on Phase 0 Validation)

**Status:** Conditional — depends on Phase 0 go/no-go test

**Context:**
Orpheus TTS is a Llama-3B model that generates SNAC tokens. It can be served by
any LLM inference engine (vLLM, llama.cpp, SGLang, TensorRT-LLM). The main LLM
also needs an inference server. However, vLLM has a known word-skipping bug with
Orpheus (GitHub Issue #251) where 60-70% of utterances have dropped tokens.

**Decision:**
Use vLLM for the LLM (Qwen3-32B) unconditionally. For TTS (Orpheus 3B), use
vLLM only if Phase 0 validation passes (CER < 10%, no audible word-skipping).
If validation fails, use orpheus-cpp (llama.cpp with GGUF) for TTS.

**Consequences:**
- Positive: One dependency, one API pattern (OpenAI-compatible) if vLLM works
- Positive: vLLM v0.8+ has explicit RTX 5090 (Blackwell) SM120 optimizations
- Positive: Streaming token generation works identically for both use cases
- Risk: vLLM may corrupt Orpheus token generation — validated in Phase 0
- Fallback: orpheus-cpp provides reliable GGUF inference with streaming support
  via FastRTC/WebRTC, at the cost of a second inference stack

**Alternatives (tested in Phase 0 if needed):**
- orpheus-cpp (llama.cpp): Lighter weight, GGUF support, simpler token path.
  Primary fallback if vLLM fails validation.
- SGLang: Comparable to vLLM, may not have the same bug. Secondary fallback.

---

### ADR-005: Hybrid Async + Threads over Pure Multiprocessing

**Status:** Accepted

**Context:**
The pipeline has real-time audio I/O (requires threads), GPU model inference
(happens in separate vLLM processes), and orchestration logic (I/O-bound
HTTP streaming). We need to choose a concurrency model.

**Decision:**
Use asyncio for the main event loop and orchestration, with dedicated threads
for audio capture and playback callbacks. Model inference runs in separate
vLLM processes accessed via async HTTP.

**Consequences:**
- Positive: asyncio naturally handles streaming HTTP responses from vLLM
- Positive: asyncio.Queue provides clean backpressure between pipeline stages
- Positive: Task cancellation (for interruptions) is straightforward
- Positive: Shared state (conversation history, agent state) is simpler than IPC
- Negative: Audio callbacks and asyncio queues require a thread-safe bridge
  (solved by `janus>=1.0` queues — standardized across all thread/async boundaries)
- Negative: Debugging async + threaded code can be harder than pure synchronous

---

### ADR-006: LoRA Fine-tuning over Full Fine-tuning for Voice Cloning

**Status:** Accepted (updated: switched from Orpheus to Qwen3-TTS)

**Context:**
Qwen3-TTS 1.7B supports both LoRA and full fine-tuning for voice cloning.
The model has a custom multi-component architecture (Talker + CodePredictor +
SpeakerEncoder) that requires the `qwen-tts` package — standard tools like
Unsloth/TRL do not support it.

**Decision:**
Use LoRA fine-tuning (rank 16, all projections) via HuggingFace PEFT. LoRA is
applied to both the Talker and CodePredictor transformers. The SpeakerEncoder
is frozen and provides the voice embedding.

**Consequences:**
- Positive: Trains in ~30-60 min on RTX 5090 (vs 2-4 hours for FFT)
- Positive: Uses only ~8-12 GB VRAM — can share GPU
- Positive: LoRA adapter is ~50-100 MB (easy to swap and version)
- Positive: Base model weights untouched — can load multiple voice adapters
- Positive: Lower data requirements than Orpheus (30-100 clips vs 300+)
- Negative: Requires lora_scale=0.3 at inference (1.0 over-steers)
- Negative: No Unsloth/TRL support due to custom architecture

---

## Appendix A: Key Dependencies

```
# requirements.txt (core)
sounddevice>=0.5.0
numpy>=1.26
torch>=2.4
torchaudio>=2.4
silero-vad>=6.2.0
snac>=1.0
httpx>=0.27
pyyaml>=6.0
janus>=1.0                    # Thread-safe queues for async/sync bridge
rnnoise-python>=1.0           # Neural noise suppression (< 1ms per chunk)

# ASR (install in separate venv or container to avoid dependency conflicts)
nemo_toolkit[asr]>=25.11

# LLM + TTS inference
vllm>=0.8.0

# Fine-tuning
unsloth>=2025.3               # Validate Orpheus compatibility first — see Phase 0
trl>=0.14
datasets>=3.0
accelerate>=1.0
bitsandbytes>=0.45
peft>=0.14                    # Fallback if Unsloth doesn't handle SNAC tokens

# Evaluation
speechbrain>=1.0              # ECAPA-TDNN speaker embeddings (replaces resemblyzer)
utmos>=0.1                    # Neural MOS predictor for naturalness scoring
```

## Appendix B: Hardware Verification Commands

```bash
# Verify GPU detection
nvidia-smi

# Verify CUDA version (need 12.x for Blackwell)
nvcc --version

# Verify both GPUs are visible
python -c "import torch; print(torch.cuda.device_count()); [print(torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"

# Verify audio devices
python -c "import sounddevice; print(sounddevice.query_devices())"

# Verify vLLM Blackwell support
python -c "from vllm import LLM; print('vLLM imported successfully')"
```

## Appendix C: Startup Sequence

### Recommended: systemd units (production)

Use systemd for process supervision with automatic restart on failure.

```ini
# /etc/systemd/system/voice-agent-llm.service
[Unit]
Description=Voice Agent LLM Server (Qwen3-32B on GPU 1)
After=network.target

[Service]
Type=simple
Environment=CUDA_VISIBLE_DEVICES=1
Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ExecStart=/usr/bin/vllm serve Qwen/Qwen3-32B-AWQ \
  --quantization awq \
  --dtype float16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --port 8001 \
  --enable-chunked-prefill \
  --max-num-seqs 1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```ini
# /etc/systemd/system/voice-agent-tts.service
[Unit]
Description=Voice Agent TTS Server (Orpheus on GPU 0)
After=network.target

[Service]
Type=simple
Environment=CUDA_VISIBLE_DEVICES=0
Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ExecStart=/usr/bin/vllm serve models/orpheus-user-voice \
  --dtype float16 \
  --gpu-memory-utilization 0.40 \
  --max-model-len 4096 \
  --port 8002 \
  --enable-chunked-prefill \
  --max-num-seqs 1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

### Development: start_all.sh (with warm-up)

```bash
#!/bin/bash
# scripts/start_all.sh

set -e

# Start LLM and TTS servers in parallel (different GPUs)
echo "Starting LLM server on GPU 1..."
CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm serve Qwen/Qwen3-32B-AWQ \
  --quantization awq \
  --dtype float16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --port 8001 \
  --enable-chunked-prefill \
  --max-num-seqs 1 &
LLM_PID=$!

echo "Starting TTS server on GPU 0..."
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm serve models/orpheus-user-voice \
  --dtype float16 \
  --gpu-memory-utilization 0.40 \
  --max-model-len 4096 \
  --port 8002 \
  --enable-chunked-prefill \
  --max-num-seqs 1 &
TTS_PID=$!

# Cleanup on exit
trap "kill $LLM_PID $TTS_PID 2>/dev/null" EXIT

# Wait for both servers (parallel polling)
echo "Waiting for servers..."
until curl -s http://localhost:8001/health > /dev/null 2>&1; do sleep 1; done
echo "LLM server ready."
until curl -s http://localhost:8002/health > /dev/null 2>&1; do sleep 1; done
echo "TTS server ready."

# Warm-up: send dummy requests to JIT-compile CUDA kernels.
# Without this, the first real turn is 2-3x slower.
echo "Warming up LLM..."
curl -s http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-32B-AWQ","messages":[{"role":"user","content":"Hello"}],"max_tokens":10}' \
  > /dev/null 2>&1

echo "Warming up TTS..."
curl -s http://localhost:8002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"models/orpheus-user-voice","prompt":"user_voice: Hello.","max_tokens":50}' \
  > /dev/null 2>&1

echo "Warm-up complete. Starting voice agent..."
python -m src.main
```

---

## Sources

Architecture and component research drawn from:
- [Orpheus TTS GitHub](https://github.com/canopyai/Orpheus-TTS)
- [Unsloth TTS Fine-tuning Guide](https://unsloth.ai/docs/basics/text-to-speech-tts-fine-tuning)
- [Orpheus Streaming with SNAC (bitbasti)](https://bitbasti.com/blog/audio-streaming-with-orpheus)
- [Nemotron Speech Streaming 0.6B Model Card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
- [Parakeet TDT v3 Model Card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- [Moonshine v2 Paper](https://arxiv.org/abs/2602.12241)
- [Pipecat Voice Agent Framework](https://github.com/pipecat-ai/pipecat)
- [The Voice AI Stack for Building Agents (AssemblyAI)](https://www.assemblyai.com/blog/the-voice-ai-stack-for-building-agents)
- [Qwen3 GitHub](https://github.com/QwenLM/Qwen3)
- [vLLM Multi-GPU Production Deployment](https://www.spheron.network/blog/vllm-production-deployment-2026/)
- [Silero VAD GitHub](https://github.com/snakers4/silero-vad)
- [GPU Requirements Cheat Sheet 2026 (Spheron)](https://www.spheron.network/blog/gpu-requirements-cheat-sheet-2026/)
