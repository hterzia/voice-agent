# Benchmark & Performance Optimization System — Design Spec

## Overview

A config-driven experiment framework for systematically benchmarking and optimizing the voice agent pipeline. Pre-recorded audio files are fed through the real providers (VAD, ASR, LLM, TTS) with instrumented timing, and results are stored in SQLite for comparison across runs. An AI agent (Claude Code) writes experiment YAML files, runs them, analyzes results, and iterates — creating a self-improving optimization loop.

### Goals

1. **Measure** time-to-first-audio (TTFA), total turn latency, and ASR accuracy (WER) with per-stage granularity
2. **Automate** parameter sweeps and hypothesis-driven tuning via declarative experiment files
3. **Enforce** constraints (e.g., WER must stay below threshold) so optimization doesn't trade accuracy for speed
4. **Chain** experiments so the best config from one feeds the next
5. **Store** all results in SQLite for structured querying, comparison, and export

### Optimization Targets

| Priority | Metric | Description |
|----------|--------|-------------|
| Primary | `time_to_first_audio` | User-perceived responsiveness (speech-end → first audio out) |
| Primary | `total_latency` | Full turn time (speech-end → agent done speaking) |
| Primary | `wer` | ASR accuracy (Word Error Rate vs ground truth) |
| Constraint | TTS quality | Must produce valid audio (non-zero samples, no crashes) |
| Constraint | Stability | No queue overflows, no crashes |
| Phase 2 | LLM response quality | Correct/relevant answers (deferred) |

### Non-Goals

- Real-time dashboard (existing web UI already shows latency)
- vLLM server parameter tuning (requires docker restart — separate concern)
- Multi-user load testing

---

## Architecture

### Directory Layout

```
benchmarks/
├── corpus/                      # Test audio + ground truth
│   ├── manifest.yaml            # Lists all test cases with metadata
│   ├── short/                   # 1-5 word utterances
│   ├── medium/                  # 1-2 sentence questions
│   ├── long/                    # Multi-sentence / complex prompts
│   └── noisy/                   # Utterances with background noise
├── experiments/                 # Experiment YAML definitions
│   └── *.yaml
└── results/
    ├── benchmark.db             # SQLite store
    └── exports/                 # CSV/JSON exports

src/benchmark/
├── __init__.py
├── cli.py                       # CLI entry point (argparse subparsers)
├── corpus.py                    # Corpus loading & validation (no TTS dependency)
├── corpus_gen.py                # Corpus generation via TTS (heavy, separate)
├── harness.py                   # Pipeline harness (file audio injection)
├── metrics.py                   # WER computation (jiwer), latency stats
├── store.py                     # SQLite read/write, schema migration
├── experiment.py                # Experiment YAML schema & runner
├── analysis.py                  # Bottleneck detection, comparison, ranking
└── config_override.py           # Dot-notation config patching

src/pipeline/
└── vad_fsm.py                   # VAD state machine (shared by orchestrator + harness)
```

### Component Responsibilities

| Component | Purpose |
|-----------|---------|
| `corpus.py` | Load manifest, validate audio files exist and match format (no TTS dependency) |
| `corpus_gen.py` | Generate test audio via TTS + noise mixing (heavy, imported only by `corpus generate` CLI) |
| `harness.py` | Feed audio through real providers with per-stage timing. Two modes: file-based (controlled) and live (real orchestrator + hooks) |
| `metrics.py` | WER via `jiwer`, latency aggregation (mean, stddev, percentiles), throughput calculation |
| `store.py` | SQLite CRUD, schema creation, summary computation, export to CSV/JSON |
| `experiment.py` | Parse experiment YAML, generate config combinations for sweeps, enforce constraints, chain via `inherit` |
| `analysis.py` | Bottleneck breakdown (% of TTFA per stage), run comparison, best-config ranking |
| `config_override.py` | Apply dot-notation overrides to `AppConfig` without modifying YAML files |
| `cli.py` | Thin CLI wrapper dispatching to the above components |

---

## Test Corpus

### Manifest Format

```yaml
# benchmarks/corpus/manifest.yaml
corpus_version: 1

categories:
  short:
    description: "1-5 word utterances"
  medium:
    description: "1-2 sentence questions"
  long:
    description: "Multi-sentence / complex prompts"
  noisy:
    description: "Utterances with background noise"

suites:
  basic: [short, medium]            # Fast iteration (~10 cases)
  full: [short, medium, long, noisy] # Thorough validation (~30+ cases)

cases:
  - id: short-001
    audio: short/hello.wav
    ground_truth: "Hello"
    category: short

  - id: medium-001
    audio: medium/whats_the_weather.wav
    ground_truth: "What's the weather like today?"
    category: medium

  - id: noisy-001
    audio: noisy/tell_me_a_joke_cafe.wav
    ground_truth: "Tell me a joke"
    category: noisy
    noise_type: cafe

  # Phase 2: LLM response quality
  # - id: medium-002
  #   audio: medium/whats_two_plus_two.wav
  #   ground_truth: "What's two plus two?"
  #   category: medium
  #   expected_response:
  #     contains: ["4", "four"]
```

### Audio Format

- 16kHz mono float32 WAV (matches `capture_sample_rate`)
- Files stored under `benchmarks/corpus/<category>/`

### Corpus Generation

A CLI command generates test audio using the project's own TTS:

```bash
python -m src.benchmark corpus generate
```

1. Takes ground truth text from the manifest
2. Synthesizes speech via Orpheus TTS
3. Saves as 16kHz mono WAV (downsampled from 24kHz TTS output)
4. For noisy variants: mixes in noise samples at configurable SNR levels

### Corpus Validation

```bash
python -m src.benchmark corpus validate
```

Checks: all referenced audio files exist, correct format (16kHz mono), durations are reasonable, ground truth is non-empty.

---

## Experiment Schema

### Hypothesis Mode (Strategy B — Intelligent, Targeted)

```yaml
name: test-single-word-flush
description: |
  Hypothesis: Flushing TTS at 1 word instead of 2 should reduce
  time-to-first-audio by ~50-100ms (one fewer LLM token wait).
  Risk: single-word TTS input may produce choppy audio.
strategy: hypothesis
suite: [short, medium]
repeat: 5

overrides:
  streaming.first_flush_words: 1

baseline: auto    # Measure current config first, then compare
```

- **`strategy: hypothesis`** — single config override, auto-baseline, compare.
- **`overrides`** — dot-notation config changes applied on top of current config.
- **`baseline: auto`** (default) — system runs current config first, then overrides, then compares.
- **`baseline: <run-id>`** — compare against a specific previous run.

### Sweep Mode (Strategy C — Bottleneck-Focused Grid)

```yaml
name: sweep-vad-silence
description: |
  Bottleneck analysis shows VAD silence detection adds 640ms minimum
  to every turn. Sweep to find the lowest value that doesn't degrade WER.
strategy: sweep
suite: [short, medium]
repeat: 3

targets:
  primary: time_to_first_audio
  secondary: total_latency

constraints:
  wer:
    max: 0.15
    action: fail    # Exclude config from ranking
  time_to_first_audio:
    max: 5.0
    action: warn    # Flag but don't exclude

params:
  vad.min_silence_duration_ms:
    range: [320, 800]
    step: 80
    # Generates: [320, 400, 480, 560, 640, 720, 800]

  # Explicit values also supported:
  # vad.threshold:
  #   values: [0.3, 0.4, 0.5, 0.6]
```

- **`strategy: sweep`** — generates all parameter combinations, tests each, ranks by primary target.
- **`constraints`** with `action: fail` are hard gates — configs that violate them are excluded from "best" ranking.
- **`params`** support `range`+`step` (generates evenly spaced values) or explicit `values` list.
- Multi-param sweeps produce a Cartesian product of all param values.

**Combinatorial explosion warning:** A sweep with 3 parameters at 7 values each produces 343 configs. At ~30 cases x 5 repeats x 4s per measurement, that is **~57 hours**. Multi-parameter sweeps should be kept small (2-3 values per param) or parameters should be swept independently and chained via `inherit`. Sweep one bottleneck at a time, lock in the best value, then move to the next — this is far more efficient than a large grid. Bayesian optimization (e.g., Optuna) is a Phase 2 consideration for cases where grid search is impractical.

### Chained Experiments

```yaml
name: optimize-ttfa-phase2
description: |
  Phase 1 found vad.min_silence_duration_ms=480 optimal.
  Now sweep TextFlusher settings on top of that result.
strategy: sweep
suite: [short, medium]
repeat: 3

inherit: sweep-vad-silence    # Start from best config of this experiment

params:
  streaming.first_flush_words:
    values: [1, 2, 3]
```

- **`inherit: <experiment-name>`** — loads the best-performing config from a previous experiment as the starting point, then sweeps additional params on top.

### Full Experiment YAML Schema

```yaml
# Required
name: string                     # Unique experiment identifier
strategy: hypothesis | sweep     # Tuning strategy

# Optional
description: string              # Hypothesis / reasoning (preserved as log)
suite: string | list[string]     # Category names or predefined suite
repeat: int (default: 5)         # Runs per config × case. Minimum 5 for reliable stddev.
warmup: int (default: 2)         # Warmup runs before recording (see Warmup section)

# Strategy-specific
overrides: dict                  # hypothesis mode: dot-notation config changes
params: dict                     # sweep mode: parameter grid
targets:                         # sweep mode: optimization targets
  primary: string
  secondary: string
constraints: dict                # Hard/soft gates on metrics

# Chaining
baseline: auto | <run-id>        # What to compare against
inherit: <experiment-name>       # Start from previous best config
```

### Tunable Parameter Paths

```
# VAD
vad.threshold                      # float 0.0-1.0 (default: 0.5)
vad.min_speech_duration_ms         # int (default: 100)
vad.min_silence_duration_ms        # int (default: 640)

# ASR
asr.options.max_tokens             # int (default: 512, currently hardcoded)

# LLM
llm.options.temperature            # float (default: 0.7)
llm.options.max_tokens             # int (default: 256)

# TTS
tts.options.temperature            # float (default: 0.6, currently hardcoded)
tts.options.max_tokens             # int (default: 3800, currently hardcoded)

# Streaming (NEW config section)
streaming.first_flush_words        # int (default: 2, currently hardcoded)

# Queues
queues.vad_audio_maxsize           # int (default: 200)
queues.asr_output_maxsize          # int (default: 10)
queues.playback_maxsize            # int (default: 50)
```

### Prerequisite Code Changes

Before the benchmark system works, these hardcoded values must be made configurable:

1. **Add `StreamingConfig`** to `src/config.py` with `first_flush_words: int = 2`. This must be done FIRST — the harness and experiment schema depend on this path existing.
2. **Wire `first_flush_words`** into the orchestrator (line 237: `TextFlusher(first_flush_words=2)` → use config)
3. **Make TTS `temperature` and `max_tokens` configurable** in `src/tts/orpheus.py` (currently hardcoded 0.6 and 3800)
4. **Make ASR `max_tokens` configurable** in `src/asr/qwen3.py` (currently hardcoded 512)
5. **Wire `llm.options.temperature` and `llm.options.max_tokens` through the orchestrator** to `chat_stream()`. Currently the orchestrator (line 244) calls `chat_stream(messages=...)` without passing temperature or max_tokens, relying on VLLMClient defaults. The orchestrator must read these from config so that benchmark overrides and `live` mode both respect them.
6. **Extract `VADStateMachine`** into `src/pipeline/vad_fsm.py` — a standalone class that both the orchestrator and the benchmark harness consume (see Pipeline Harness section for details). This eliminates duplicated VAD logic and prevents silent drift.

---

## Pipeline Harness

### Approach: Real Providers, Controlled Orchestration

The harness calls the real providers (VAD, ASR, LLM, TTS) directly in a controlled sequence rather than using the full Orchestrator (which runs two infinite loops). This gives precise per-stage timing while exercising the actual code paths that hit the vLLM servers.

### BenchmarkHarness Class

```python
class BenchmarkHarness:
    """Runs test cases through the real providers with instrumented timing."""

    def __init__(self, config: AppConfig, vad, asr, llm, tts):
        self.config = config
        self.vad = vad
        self.asr = asr
        self.llm = llm
        self.tts = tts

    async def run_case(self, case: TestCase) -> CaseResult:
        """Run a single test case through the full pipeline."""
        timings = {}

        # ---- Stage 1: VAD → ASR ----
        t0 = perf_counter()
        vad_result = await self._run_vad(case.audio)
        timings["vad_onset"] = vad_result.onset_time
        timings["vad_duration"] = vad_result.speech_duration

        if vad_result.status == "no_speech":
            return CaseResult(
                case_id=case.id, timings=timings,
                transcript_raw="", transcript_norm="",
                wer=1.0, wer_details={"S": 0, "I": 0, "D": len(case.ground_truth.split()), "N": len(case.ground_truth.split())},
                response="", audio_samples=0, audio_duration=0,
                status="no_speech",
            )

        asr_start = perf_counter()
        transcript = await self._run_asr(vad_result.speech_audio)
        timings["asr_latency"] = perf_counter() - asr_start

        # ---- Stage 2: LLM streaming + TextFlusher ----
        t1 = perf_counter()
        llm_result = await self._run_llm(transcript)
        timings["llm_first_token"] = llm_result.first_token_time - t1
        timings["llm_total"] = llm_result.end_time - t1
        timings["llm_tokens_generated"] = llm_result.token_count
        timings["llm_tokens_per_second"] = (
            llm_result.token_count / timings["llm_total"]
        )
        timings["flusher_first_flush"] = llm_result.first_flush_time - t1
        timings["flusher_wait"] = (
            llm_result.first_flush_time - llm_result.first_token_time
        )
        timings["flusher_flush_count"] = llm_result.flush_count

        # ---- Stage 3: TTS ----
        t2 = perf_counter()
        tts_result = await self._run_tts(llm_result.flush_segments)
        timings["tts_first_audio"] = tts_result.first_audio_time - t2
        timings["tts_total"] = tts_result.end_time - t2
        timings["tts_rtf"] = (
            tts_result.audio_duration / timings["tts_total"]
            if timings["tts_total"] > 0 else 0
        )

        # ---- Derived metrics ----
        # TTFA excludes vad_onset because in file-based mode it measures
        # audio position (leading silence), not processing cost. vad_onset
        # is stored separately as metadata for corpus analysis.
        timings["time_to_first_audio"] = (
            timings["asr_latency"]
            + timings["llm_first_token"]
            + (llm_result.first_flush_time - llm_result.first_token_time)
            + timings["tts_first_audio"]
        )
        # NOTE: total_latency is an UPPER BOUND in file-based mode because
        # LLM and TTS stages are serialized here. In production, the
        # orchestrator pipelines them (TTS starts on first flush while LLM
        # continues generating). TTFA is accurate because the critical path
        # is identical in both modes.
        timings["total_latency"] = perf_counter() - t0

        wer, wer_details = compute_wer(case.ground_truth, transcript)

        return CaseResult(
            case_id=case.id,
            timings=timings,
            transcript_raw=transcript,
            transcript_norm=normalize(transcript),
            wer=wer,
            wer_details=wer_details,
            response=llm_result.full_text,
            audio_samples=tts_result.total_samples,
            audio_duration=tts_result.audio_duration,
        )
```

### VAD State Machine (shared code: `src/pipeline/vad_fsm.py`)

To eliminate logic duplication between the orchestrator and the harness, the VAD onset/silence detection is extracted into a standalone state machine:

```python
class VADEvent(Enum):
    NONE = "none"
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"

class VADStateMachine:
    """Stateful VAD classifier. Feed probabilities, get events.

    Used by both the orchestrator (async loop over capture queue)
    and the benchmark harness (sync loop over audio buffer).
    """

    def __init__(self, threshold: float, min_onset_chunks: int,
                 silence_chunks_needed: int, silence_threshold: float = 0.3):
        self.threshold = threshold
        self.min_onset_chunks = min_onset_chunks
        self.silence_chunks_needed = silence_chunks_needed
        self.silence_threshold = silence_threshold
        self._speech_active = False
        self._onset_count = 0
        self._silence_count = 0

    def feed(self, prob: float) -> VADEvent:
        """Process one chunk's probability. Returns the event, if any."""
        if not self._speech_active:
            if prob > self.threshold:
                self._onset_count += 1
                if self._onset_count >= self.min_onset_chunks:
                    self._speech_active = True
                    self._silence_count = 0
                    self._onset_count = 0
                    return VADEvent.SPEECH_START
            else:
                self._onset_count = 0
            return VADEvent.NONE
        else:
            if prob < self.silence_threshold:
                self._silence_count += 1
                if self._silence_count >= self.silence_chunks_needed:
                    self._speech_active = False
                    return VADEvent.SPEECH_END
            else:
                self._silence_count = 0
            return VADEvent.NONE

    def reset(self):
        self._speech_active = False
        self._onset_count = 0
        self._silence_count = 0
```

The orchestrator's `_vad_asr_loop` and the harness's `_run_vad` both use this class, keeping the detection logic in one place.

### VAD Stage Detail

```python
async def _run_vad(self, audio: np.ndarray) -> VADResult:
    """Run VAD over audio buffer using the shared VADStateMachine."""
    chunk_size = self.config.audio.chunk_samples
    sample_rate = self.config.audio.capture_sample_rate
    silence_chunks = self.config.vad.min_silence_duration_ms // 32
    min_onset = max(3, self.config.vad.min_speech_duration_ms // 32)

    fsm = VADStateMachine(
        threshold=self.config.vad.threshold,
        min_onset_chunks=min_onset,
        silence_chunks_needed=silence_chunks,
    )
    pending = []
    speech_chunks = []
    onset_chunk_index = 0

    for i in range(0, len(audio), chunk_size):
        chunk = audio[i : i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))

        prob = self.vad.process_chunk(chunk)
        event = fsm.feed(prob)

        if event == VADEvent.SPEECH_START:
            onset_chunk_index = i // chunk_size
            speech_chunks.extend(pending)
            pending.clear()
        elif event == VADEvent.SPEECH_END:
            break
        elif not fsm._speech_active:
            # Pre-onset: buffer chunks in case speech starts
            pending.append(chunk)
            if len(pending) > min_onset:
                pending.pop(0)
        else:
            speech_chunks.append(chunk)

    self.vad.reset()

    if not speech_chunks:
        return VADResult(
            onset_time=0, speech_duration=0,
            speech_audio=np.array([], dtype=np.float32),
            status="no_speech",
        )

    speech_audio = np.concatenate(speech_chunks)
    onset_time = (onset_chunk_index * chunk_size) / sample_rate

    return VADResult(
        onset_time=onset_time,
        speech_duration=len(speech_audio) / sample_rate,
        speech_audio=speech_audio,
        status="ok",
    )
```

### ASR Stage Detail

```python
async def _run_asr(self, speech_audio: np.ndarray) -> str:
    """Feed speech audio through ASR in chunks, then finalize."""
    chunk_size = self.config.audio.chunk_samples
    await self.asr.start_stream()
    for i in range(0, len(speech_audio), chunk_size):
        chunk = speech_audio[i : i + chunk_size]
        await self.asr.feed_audio(chunk)
    return await self.asr.finalize()
```

### LLM Stage with TextFlusher Instrumentation

```python
async def _run_llm(self, transcript: str) -> LLMResult:
    """Stream LLM tokens through TextFlusher, recording flush points.

    NOTE: Uses single-turn conversation (system + user) for isolation.
    The real orchestrator uses ConversationManager with multi-turn history,
    which means longer prompts and more KV cache usage. Benchmark latency
    will be slightly lower than multi-turn production latency.
    """
    flusher = TextFlusher(
        first_flush_words=self.config.streaming.first_flush_words
    )
    tokens = []
    flush_segments = []
    first_token_time = None
    first_flush_time = None
    t0 = perf_counter()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": transcript},
    ]

    # Pass both temperature and max_tokens from config so sweeps work
    async for token in self.llm.chat_stream(
        messages=messages,
        temperature=self.config.llm.options.get("temperature", 0.7),
        max_tokens=self.config.llm.options.get("max_tokens", 256),
    ):
        now = perf_counter()
        if first_token_time is None:
            first_token_time = now
        tokens.append(token)

        flush_text = flusher.feed(token)
        if flush_text:
            if first_flush_time is None:
                first_flush_time = now
            flush_segments.append(flush_text)

    remaining = flusher.flush_remaining()
    if remaining:
        if first_flush_time is None:
            first_flush_time = perf_counter()
        flush_segments.append(remaining)

    return LLMResult(
        full_text="".join(tokens),
        token_count=len(tokens),
        first_token_time=first_token_time or t0,
        first_flush_time=first_flush_time or t0,
        end_time=perf_counter(),
        flush_segments=flush_segments,
        flush_count=len(flush_segments),
    )
```

### TTS Stage

```python
async def _run_tts(self, flush_segments: list[str]) -> TTSResult:
    """Process each flush segment through TTS, recording timing."""
    all_chunks = []
    first_audio_time = None
    t0 = perf_counter()

    for text in flush_segments:
        async for pcm_chunk in self.tts.synthesize_stream(text):
            if first_audio_time is None:
                first_audio_time = perf_counter()
            all_chunks.append(pcm_chunk)

    total_samples = sum(len(c) for c in all_chunks)

    return TTSResult(
        first_audio_time=first_audio_time or t0,
        end_time=perf_counter(),
        total_samples=total_samples,
        audio_duration=total_samples / 24000.0,
    )
```

### Why Not the Real Orchestrator

The Orchestrator runs two infinite `while True` loops with async queues. Using it for benchmarking would require sentinel values, timeout-based completion detection, and complex teardown. The harness is simpler, deterministic, and exercises the same provider code paths. The orchestrator's async scheduling overhead is negligible (~microseconds) compared to model server latencies (~hundreds of milliseconds).

### Live Mic Mode

For real-world validation, the real orchestrator runs with benchmark hooks:

```python
class BenchmarkHooks(PipelineHooks):
    """Records all pipeline events for live benchmarking."""

    def __init__(self, store: BenchmarkStore):
        self.store = store
        self._turn_start = None
        self._marks = {}

    async def on_state_change(self, state: str) -> None:
        if state == "processing":       # AgentState.PROCESSING.value
            self._turn_start = perf_counter()
        elif state == "speaking":       # AgentState.SPEAKING.value
            self._marks["first_speech"] = perf_counter()

    async def on_transcript(self, role: str, text: str) -> None:
        # Record per-turn data
        ...

    async def on_latency(self, report: dict) -> None:
        # Store the orchestrator's own latency report
        self.store.insert_live_measurement(report, self._marks)
```

Invoked via `python -m src.benchmark live`, records every turn's metrics to the same SQLite store.

---

## Metrics & WER

### Per-Case Metrics

**Timing (seconds):**

| Metric | Description | Stage |
|--------|-------------|-------|
| `vad_onset` | Audio position where speech is detected (seconds into recording). Metadata only — NOT included in TTFA because it measures leading silence in the file, not processing cost. | VAD |
| `vad_duration` | Length of detected speech segment | VAD |
| `asr_latency` | HTTP round-trip to ASR vLLM server | ASR |
| `llm_first_token` | Time to first LLM token | LLM |
| `llm_total` | Full LLM generation time | LLM |
| `flusher_first_flush` | Time from LLM start to first text dispatched to TTS (overlaps with `llm_first_token`) | TextFlusher |
| `flusher_wait` | Time from first LLM token to first flush (the non-overlapping flusher delay). This is the additive TTFA component. | TextFlusher |
| `tts_first_audio` | Time to first TTS audio chunk | TTS |
| `tts_total` | Full TTS synthesis time | TTS |
| `time_to_first_audio` | `asr_latency + llm_first_token + flusher_wait + tts_first_audio`. Does NOT include `vad_onset`. | Derived |
| `total_latency` | End-to-end wall time. **Upper bound** in file-based mode (LLM/TTS serialized; production pipelines them). | Derived |

**Throughput:**

| Metric | Description |
|--------|-------------|
| `llm_tokens_generated` | Number of LLM tokens in response |
| `llm_tokens_per_second` | LLM generation rate |
| `flusher_flush_count` | Number of text flushes to TTS |
| `tts_rtf` | Real-time factor (audio_duration / tts_total). Must be > 1.0 for real-time playback |

**Accuracy:**

| Metric | Description |
|--------|-------------|
| `wer` | Word Error Rate (0.0 = perfect, can exceed 1.0 if ASR hallucinates) |
| `wer_details` | JSON with S (substitutions), I (insertions), D (deletions), N (reference words) |
| `transcript_raw` | Exact ASR output |
| `transcript_norm` | Normalized transcript (used for WER computation) |

### WER Computation

Uses the `jiwer` library (standard Python WER implementation).

**Normalization pipeline:**
1. Lowercase
2. Unicode normalize (NFKC)
3. Strip punctuation (except apostrophes in contractions)
4. Collapse whitespace
5. Do NOT normalize numbers ("42" and "forty-two" are treated as different)
6. Do NOT strip filler words (these indicate ASR errors worth measuring)

**WER formula:** `(S + I + D) / N` where S = substitutions, I = insertions, D = deletions, N = reference word count. WER > 1.0 is valid and should not be clamped.

### Aggregation

Each config x case runs `repeat` times. Aggregated per case and per run:

- **Timing**: mean, stddev, p50, p90, p99, min, max
- **WER**: mean across repeats
- **Throughput**: mean

Warmup runs (`is_warmup = TRUE`) are stored but excluded from aggregation.

---

## Results Store (SQLite)

### Schema

```sql
-- store.py must execute on every connection:
--   PRAGMA foreign_keys = ON;
--   PRAGMA journal_mode = WAL;

-- Experiment runs
CREATE TABLE runs (
    run_id        TEXT PRIMARY KEY,    -- "run-20260323-143022"
    experiment    TEXT,                 -- experiment YAML name
    strategy      TEXT,                 -- "hypothesis" | "sweep" | "baseline" | "live"
    config_json   TEXT,                 -- full AppConfig snapshot as JSON
    overrides     TEXT,                 -- just the overrides applied (JSON)
    started_at    REAL,                 -- Unix epoch with fractional seconds
    finished_at   REAL,
    status        TEXT,                 -- "completed" | "failed" | "constraint_violated"
    git_commit    TEXT,                 -- repo commit hash for reproducibility
    gpu_info      TEXT,                 -- GPU model/memory info
    vllm_version  TEXT                  -- vLLM version
);

-- Exploded parameter key-value pairs for efficient querying
CREATE TABLE run_params (
    run_id    TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    param     TEXT,                     -- "vad.min_silence_duration_ms"
    value     TEXT,                     -- "400"
    PRIMARY KEY (run_id, param)
);

-- Test case metadata (populated from manifest)
CREATE TABLE test_cases (
    case_id        TEXT PRIMARY KEY,
    audio_path     TEXT,
    reference_text TEXT,
    duration_s     REAL,
    category       TEXT,
    noise_type     TEXT
);

-- Raw measurements: one row per case x repeat
CREATE TABLE measurements (
    id                    INTEGER PRIMARY KEY,
    run_id                TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    case_id               TEXT REFERENCES test_cases(case_id),  -- NOT cascaded; test cases are stable
    repeat_num            INTEGER,
    is_warmup             BOOLEAN DEFAULT FALSE,
    -- VAD + ASR (split)
    vad_onset             REAL,
    vad_duration          REAL,
    asr_latency           REAL,
    -- LLM
    llm_first_token       REAL,
    llm_total             REAL,
    llm_tokens_generated  INTEGER,
    llm_tokens_per_second REAL,
    -- TextFlusher
    flusher_first_flush   REAL,         -- time from LLM start to first flush
    flusher_wait          REAL,         -- time from first LLM token to first flush (non-overlapping)
    flusher_flush_count   INTEGER,
    -- TTS
    tts_first_audio       REAL,
    tts_total             REAL,
    tts_rtf               REAL,
    -- Derived
    time_to_first_audio   REAL,
    total_latency         REAL,
    -- Accuracy
    wer                   REAL,
    wer_details           TEXT,          -- JSON: {"S": 2, "I": 1, "D": 0, "N": 15}
    transcript_raw        TEXT,
    transcript_norm       TEXT,
    -- Output
    response              TEXT,
    audio_samples         INTEGER,
    audio_duration        REAL,
    UNIQUE(run_id, case_id, repeat_num)
);

-- Aggregated per run. Computed by store.compute_run_summary(run_id) after all
-- measurements are inserted. The method is idempotent: it DELETEs existing
-- summaries for the run_id then INSERTs fresh aggregates, so it is safe to
-- re-run after a crash/resume. The experiment runner calls this at completion.
CREATE TABLE run_summary (
    run_id  TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    metric  TEXT,
    mean    REAL,
    stddev  REAL,
    p50     REAL,
    p90     REAL,
    p99     REAL,
    min     REAL,
    max     REAL,
    PRIMARY KEY (run_id, metric)
);

-- Aggregated per case within a run. Omits p90/p99 because with only 3-5
-- repeats per case, high percentiles are not statistically meaningful.
CREATE TABLE case_summary (
    run_id  TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    case_id TEXT,
    metric  TEXT,
    mean    REAL,
    stddev  REAL,
    p50     REAL,
    min     REAL,
    max     REAL,
    n       INTEGER,
    PRIMARY KEY (run_id, case_id, metric)
);

-- Constraint evaluation results
CREATE TABLE constraint_checks (
    id        INTEGER PRIMARY KEY,
    run_id    TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    case_id   TEXT,                    -- NULL = run-level check
    metric    TEXT,
    threshold REAL,
    actual    REAL,
    action    TEXT,                    -- "fail" | "warn"
    passed    BOOLEAN
);

-- Indexes for common query patterns
CREATE INDEX idx_measurements_run_case ON measurements(run_id, case_id);
CREATE INDEX idx_measurements_run_wer ON measurements(run_id, wer);
CREATE INDEX idx_runs_started ON runs(started_at);
CREATE INDEX idx_runs_experiment ON runs(experiment);
-- idx_run_summary_metric omitted: duplicates the run_summary PRIMARY KEY index
CREATE INDEX idx_case_summary_lookup ON case_summary(run_id, metric);
CREATE INDEX idx_constraint_passed ON constraint_checks(run_id, passed);
```

### Key Queries

```sql
-- Best TTFA across all passing runs
SELECT r.run_id, rs.mean, r.overrides
FROM run_summary rs
JOIN runs r ON r.run_id = rs.run_id
WHERE rs.metric = 'time_to_first_audio'
  AND NOT EXISTS (
    SELECT 1 FROM constraint_checks cc
    WHERE cc.run_id = r.run_id AND cc.action = 'fail' AND NOT cc.passed
  )
ORDER BY rs.mean ASC LIMIT 5;

-- Compare two runs
SELECT rs_a.metric,
       rs_a.mean AS run_a, rs_b.mean AS run_b,
       rs_b.mean - rs_a.mean AS delta
FROM run_summary rs_a
JOIN run_summary rs_b ON rs_a.metric = rs_b.metric
WHERE rs_a.run_id = ? AND rs_b.run_id = ?;

-- Worst WER cases in a run
SELECT m.case_id, AVG(m.wer) as mean_wer, m.transcript_raw
FROM measurements m
WHERE m.run_id = ? AND NOT m.is_warmup
GROUP BY m.case_id
ORDER BY mean_wer DESC LIMIT 10;

-- Bottleneck: which stage takes most of TTFA (uses flusher_wait, not flusher_first_flush)
SELECT 'vad_onset' AS stage, AVG(vad_onset) AS mean_s FROM measurements WHERE run_id = ? AND NOT is_warmup
UNION ALL
SELECT 'asr_latency', AVG(asr_latency) FROM measurements WHERE run_id = ? AND NOT is_warmup
UNION ALL
SELECT 'llm_first_token', AVG(llm_first_token) FROM measurements WHERE run_id = ? AND NOT is_warmup
UNION ALL
SELECT 'flusher_wait', AVG(flusher_wait) FROM measurements WHERE run_id = ? AND NOT is_warmup
UNION ALL
SELECT 'tts_first_audio', AVG(tts_first_audio) FROM measurements WHERE run_id = ? AND NOT is_warmup
ORDER BY mean_s DESC;

-- Parameter impact analysis
SELECT rp.param, rp.value, rs.mean AS ttfa
FROM run_params rp
JOIN run_summary rs ON rp.run_id = rs.run_id
WHERE rs.metric = 'time_to_first_audio'
  AND rp.param = 'vad.min_silence_duration_ms'
ORDER BY rs.mean ASC;
```

### Export

```bash
python -m src.benchmark export <run-id> --format csv   # measurements table
python -m src.benchmark export <run-id> --format json  # full run + measurements + summary
```

---

## CLI Interface

```bash
# ---- Core workflow ----
python -m src.benchmark baseline --suite basic
python -m src.benchmark baseline --suite full --repeat 5
python -m src.benchmark run experiments/<name>.yaml
python -m src.benchmark live
python -m src.benchmark live --config-override vad.min_silence_duration_ms=400

# ---- Analysis ----
python -m src.benchmark analyze <run-id>
python -m src.benchmark compare <run-id-a> <run-id-b>
python -m src.benchmark compare --experiment <name>
python -m src.benchmark best --metric time_to_first_audio --top 5
python -m src.benchmark history
python -m src.benchmark history --last 10

# ---- Utilities ----
python -m src.benchmark export <run-id> --format csv
python -m src.benchmark export <run-id> --format json
python -m src.benchmark corpus list
python -m src.benchmark corpus generate
python -m src.benchmark corpus validate
python -m src.benchmark apply <run-id>
python -m src.benchmark apply --experiment <name>
```

### Output Formats

Designed for both human reading and AI parsing.

**`analyze` output:**

```
Run: run-20260323-143022
Experiment: sweep-vad-silence
Config overrides: vad.min_silence_duration_ms=400

Bottleneck: llm_first_token (48.2% of time_to_first_audio)

Stage Breakdown (mean +/- stddev):
  vad_onset:           0.096s +/- 0.003
  asr_latency:         0.142s +/- 0.018
  llm_first_token:     0.623s +/- 0.041
  flusher_wait:        0.089s +/- 0.022
  tts_first_audio:     0.342s +/- 0.031
  ----------------------------------------
  time_to_first_audio: 1.292s +/- 0.058
  total_latency:       3.841s +/- 0.294

Accuracy: WER mean=0.043, p90=0.087
Throughput: LLM 24.3 tok/s, TTS RTF 1.82x

Constraints: ALL PASSED
  wer <= 0.15: PASS (actual: 0.043)
```

**`compare` output:**

```
Comparing: run-001 (baseline) vs run-002 (vad.min_silence_duration_ms=400)

Metric                 run-001    run-002    Delta      Delta%
----------------------------------------------------------------
time_to_first_audio    1.532s     1.292s     -0.240s    -15.7%  BETTER
total_latency          4.210s     3.841s     -0.369s    -8.8%   BETTER
wer                    0.041      0.043      +0.002     +4.9%   WORSE (in constraint)
llm_first_token        0.618s     0.623s     +0.005s    +0.8%   NEUTRAL
asr_latency            0.379s     0.142s     -0.237s    -62.5%  BETTER  <-- biggest

Constraints: ALL PASSED
Winner: run-002 (primary: time_to_first_audio -15.7%)
```

**`best` output:**

```
Top 5 configs for time_to_first_audio (constraint-passing only):

Rank  Run ID              TTFA     WER    Config Delta (vs default)
--------------------------------------------------------------------
1     run-20260323-152011 1.089s   0.048  vad.min_silence=320, flush_words=1
2     run-20260323-151544 1.182s   0.044  vad.min_silence=400, flush_words=1
3     run-20260323-150903 1.292s   0.043  vad.min_silence=400
4     run-20260323-150201 1.341s   0.041  vad.min_silence=480
5     run-20260323-143022 1.532s   0.041  (baseline)
```

---

## Self-Improving Workflow

### Phase 1: Establish Baseline

```bash
python -m src.benchmark baseline --suite full --repeat 5
python -m src.benchmark analyze <baseline-id>
```

Read the bottleneck breakdown. Identify which stage consumes the largest fraction of TTFA.

### Phase 2: Attack the Biggest Bottleneck

Write an experiment YAML targeting the bottleneck stage. Use sweep mode to explore the parameter space.

```bash
python -m src.benchmark run experiments/001-sweep-llm-params.yaml
python -m src.benchmark compare --experiment 001-sweep-llm-params
```

### Phase 3: Lock in Gains, Move to Next Bottleneck

```bash
python -m src.benchmark apply --experiment 001-sweep-llm-params
python -m src.benchmark baseline --suite full --repeat 5
python -m src.benchmark analyze <new-baseline-id>
```

The bottleneck breakdown shifts. The next-largest stage becomes the target.

### Phase 4: Fine-Tune with Hypothesis Mode

After sweeps narrow the range, switch to targeted hypotheses for final tuning.

### Phase 5: Validate with Live Mic

```bash
python -m src.benchmark live
python -m src.benchmark compare <best-file-run> <live-session-id>
```

Catches things file-based testing misses: real speech patterns, natural pauses, background noise.

### Experiment Chain

```
baseline
  -> 001-sweep-llm-params
  -> 002-sweep-vad-silence (inherits 001)
  -> 003-hypothesis-flush (inherits 002)
  -> 004-sweep-tts-params (inherits 003)
  -> live validation
  -> final config
```

Each experiment YAML documents the hypothesis and reasoning. The `experiments/` directory becomes a complete optimization log.

---

## Config Override Mechanism

### `config_override.py`

```python
# Allowed override paths. Prevents accidentally setting structural params
# like provider, model, or device that would cause hard failures.
TUNABLE_PARAMS = {
    "vad.threshold", "vad.min_speech_duration_ms", "vad.min_silence_duration_ms",
    "asr.options.max_tokens",
    "llm.options.temperature", "llm.options.max_tokens",
    "tts.options.temperature", "tts.options.max_tokens",
    "streaming.first_flush_words",
    "queues.vad_audio_maxsize", "queues.asr_output_maxsize", "queues.playback_maxsize",
}

def apply_overrides(config: AppConfig, overrides: dict[str, Any]) -> AppConfig:
    """Apply dot-notation parameter overrides to a config.

    - Validates that paths are in the TUNABLE_PARAMS whitelist.
    - Coerces values to match the target field's type (important for
      CLI-sourced string values like "400" that must become int 400).

    Example: apply_overrides(config, {"vad.threshold": 0.4})
    """
    import copy
    import dataclasses

    config = copy.deepcopy(config)
    for key, value in overrides.items():
        if key not in TUNABLE_PARAMS:
            raise ValueError(
                f"Parameter '{key}' is not tunable. "
                f"Allowed: {sorted(TUNABLE_PARAMS)}"
            )

        parts = key.split(".")
        obj = config
        for part in parts[:-1]:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            elif isinstance(obj, dict):
                obj = obj[part]
            else:
                raise ValueError(f"Invalid config path: {key}")

        final = parts[-1]
        if hasattr(obj, final):
            # Type coercion: inspect the dataclass field type and cast
            existing = getattr(obj, final)
            if existing is not None and not isinstance(value, type(existing)):
                try:
                    value = type(existing)(value)
                except (ValueError, TypeError) as e:
                    raise ValueError(
                        f"Cannot coerce '{value}' to {type(existing).__name__} "
                        f"for {key}: {e}"
                    )
            setattr(obj, final, value)
        elif isinstance(obj, dict):
            obj[final] = value
        else:
            raise ValueError(f"Invalid config path: {key}")
    return config
```

Supports both dataclass attributes (`vad.threshold`) and dict keys (`llm.options.max_tokens`). CLI string values are automatically coerced to the correct type. The experiment runner validates that all parameter paths in an experiment YAML exist in `TUNABLE_PARAMS` before starting the run, failing with a clear error if not.

---

## Warmup

Before recording measurements, each benchmark run executes `warmup` (default: 2) full pipeline runs. Warmup is critical because:

- **vLLM CUDA kernel compilation**: First requests trigger CUDA graph compilation at specific sequence lengths
- **KV cache allocation**: First requests allocate GPU memory
- **SNAC decoder init**: The TTS SNAC model loads on first use

**Warmup specification:**
- Warmup runs use randomly selected corpus cases from the active suite, exercising the full pipeline (VAD → ASR → LLM → TTS) including SNAC decoding
- Warmup measurements are stored with `is_warmup = TRUE` and excluded from all aggregation and constraint checks
- Warmup failures are logged but do not count toward the 50% abort threshold
- Case order within each config run is randomized to avoid systematic bias from KV cache state

---

## Dependencies

New dependencies required (add as optional group in `pyproject.toml`):

```toml
[project.optional-dependencies]
benchmark = ["jiwer>=3.0", "ruamel.yaml>=0.18"]
```

- `jiwer` — WER computation (standard Python library)
- `ruamel.yaml` — Round-trip YAML editing for the `apply` command (preserves comments)

No other new dependencies. The benchmark system uses `sqlite3` (stdlib), `argparse` (stdlib), and existing project dependencies (`numpy`, `httpx`, etc.).

---

## Testing

Unit tests for each benchmark component (no GPU/servers needed):

- `tests/test_benchmark_metrics.py` — WER computation, normalization, aggregation
- `tests/test_benchmark_store.py` — SQLite operations, schema, queries
- `tests/test_benchmark_experiment.py` — YAML parsing, param grid generation, constraint checking
- `tests/test_benchmark_config_override.py` — Dot-notation override application
- `tests/test_benchmark_harness.py` — Harness with mock providers (verify timing capture, stage sequencing)

Integration tests (require running vLLM servers):

- `tests/test_benchmark_e2e.py` — Full benchmark run with real providers and a small corpus

---

## Data Classes

```python
@dataclass
class TestCase:
    id: str
    audio: np.ndarray          # 16kHz mono float32
    ground_truth: str
    category: str

@dataclass
class VADResult:
    onset_time: float          # Audio position of speech onset (seconds)
    speech_duration: float     # Duration of detected speech (seconds)
    speech_audio: np.ndarray   # Extracted speech audio
    status: str = "ok"         # "ok" | "no_speech"

@dataclass
class LLMResult:
    full_text: str
    token_count: int
    first_token_time: float    # perf_counter timestamp
    first_flush_time: float    # perf_counter timestamp
    end_time: float            # perf_counter timestamp
    flush_segments: list[str]
    flush_count: int

@dataclass
class TTSResult:
    first_audio_time: float    # perf_counter timestamp
    end_time: float            # perf_counter timestamp
    total_samples: int
    audio_duration: float      # seconds

@dataclass
class CaseResult:
    case_id: str
    timings: dict[str, float]
    transcript_raw: str
    transcript_norm: str
    wer: float
    wer_details: dict          # {"S": int, "I": int, "D": int, "N": int}
    response: str
    audio_samples: int
    audio_duration: float
    status: str = "completed"  # "completed" | "error" | "empty_response"
```

---

## Error Handling

### Provider Failures During Benchmark

Providers can fail (network timeout, vLLM OOM, malformed response). Policy:

1. **Failed cases** are recorded with `status = "error"` and excluded from aggregation
2. **The run continues** — one failed case does not abort the experiment
3. **If > 50% of non-warmup cases fail**, the entire run is marked as `status = "failed"`
4. **Empty LLM responses** (zero tokens): marked as `status = "empty_response"`, TTS stage is skipped, `time_to_first_audio` and TTS metrics are recorded as `NULL`
5. **No speech detected in audio**: marked as `status = "no_speech"`, all downstream stages skipped, WER = 1.0
6. **Warmup failures** are logged but do NOT count toward the 50% failure threshold. Warmups fail most often due to cold-start conditions, which is exactly what they exist to absorb.

### Per-Case Timeout

Each test case has a configurable timeout (default: 60 seconds). If any provider call exceeds this, the case is cancelled, recorded with `status = "error"`, and the run continues. This prevents a hung vLLM server from blocking an entire experiment.

### Concurrent Run Safety

Concurrent benchmark runs are NOT supported. The CLI acquires a file lock on `benchmarks/results/benchmark.lock` before starting any run. If the lock is held, the CLI prints an error and exits. The CLI ensures `benchmarks/results/` exists before acquiring the lock.

---

## The `baseline` Command

```bash
python -m src.benchmark baseline --suite basic
python -m src.benchmark baseline --suite full --repeat 5
```

`baseline` is sugar for `run` with an implicit experiment definition. It generates an experiment with `strategy: baseline`, no overrides, and the specified suite/repeat, then delegates to the same run codepath. The resulting run is stored with `strategy = "baseline"` in the `runs` table. This makes baselines queryable alongside other runs.

---

## The `apply` Command

```bash
python -m src.benchmark apply <run-id>
python -m src.benchmark apply --experiment <name>
```

When `--experiment` is used, "best config" means: lowest primary target metric among runs with no failing constraints.

**Behavior:**

1. Loads the config from the specified run (or best config from the experiment)
2. Computes the diff against current `config/default.yaml` and `config/models.yaml`
3. Shows the diff and asks for confirmation before writing
4. Creates a backup: `config/default.yaml.bak.<timestamp>`
5. Uses `ruamel.yaml` (round-trip mode) to perform a deep merge that preserves comments and formatting in the existing YAML files. Changed values are updated in-place; the rest of the file is untouched.
6. Routes overrides to the appropriate config file:
   - `vad.*`, `queues.*`, `streaming.*` → `config/default.yaml`
   - `asr.options.*`, `llm.options.*`, `tts.options.*` → `config/models.yaml`
7. Does NOT modify hardcoded values in Python source files — those must be changed via the prerequisite code changes

---

## Corpus Generation Notes

The `corpus generate` command uses the project's own TTS (Orpheus) to synthesize test audio. This creates a circular dependency: the system under test generates its own test inputs.

**Mitigation:** Generated corpus files should be committed to the repository so they remain stable across TTS changes. The corpus is generated once and treated as a fixed artifact. Regeneration is explicit (`corpus generate --force`) and should be followed by re-running the baseline.

For higher-fidelity testing, real recorded speech can be added to the corpus alongside synthetic files. The manifest supports both — just add the WAV file and ground truth.
