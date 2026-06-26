# Benchmark System — User Guide

A config-driven framework for measuring and optimizing the voice pipeline's latency, throughput, and ASR accuracy.

## Related Documentation

- **[Benchmark Results](benchmark-results.md)** — Optimization log with per-round results and final config
- **[Testing Plan](testing-plan.md)** — Current test coverage and future testing roadmap
- **[Voice Pipeline Research](archive/voice-pipeline-research.md)** — Open source landscape analysis and recommendations
- **[Design Spec](superpowers/specs/2026-03-23-benchmark-system-design.md)** — Full technical specification

## Quick Start

```bash
# Install benchmark dependencies
pip install -e ".[benchmark]"

# Start vLLM servers (required for benchmarks)
docker compose up -d
watch docker compose ps   # wait for healthy

# Generate test corpus audio
python -m src.benchmark corpus generate

# Validate corpus
python -m src.benchmark corpus validate

# Run a baseline measurement
python -m src.benchmark baseline --suite basic --repeat 5

# Analyze results
python -m src.benchmark analyze <run-id>
```

## Commands

### Core Workflow

```bash
# Baseline — measure current config
python -m src.benchmark baseline --suite basic
python -m src.benchmark baseline --suite full --repeat 5

# Run an experiment from YAML
python -m src.benchmark run benchmarks/experiments/<name>.yaml

# Live mic session (records real interactions)
python -m src.benchmark live
python -m src.benchmark live --config-override vad.min_silence_duration_ms=400
```

### Analysis

```bash
# Analyze a single run (bottleneck breakdown, per-stage timing)
python -m src.benchmark analyze <run-id>

# Compare two runs side-by-side
python -m src.benchmark compare <run-id-a> <run-id-b>

# Compare all runs within an experiment
python -m src.benchmark compare --experiment <name>

# Show best configs for a metric
python -m src.benchmark best --metric time_to_first_audio --top 5

# List recent runs
python -m src.benchmark history
python -m src.benchmark history --last 10
```

### Utilities

```bash
# Export run data
python -m src.benchmark export <run-id> --format json
python -m src.benchmark export <run-id> --format csv

# Corpus management
python -m src.benchmark corpus list
python -m src.benchmark corpus generate    # Synthesize test audio via TTS
python -m src.benchmark corpus validate    # Verify files exist and format correct

# Apply best config to YAML files
python -m src.benchmark apply <run-id>
python -m src.benchmark apply --experiment <name>
```

## Metrics

### Primary Targets

| Metric | Description |
|--------|-------------|
| `time_to_first_audio` | Responsiveness: ASR + LLM first token + flusher wait + TTS first audio |
| `total_latency` | Full turn time (upper bound in file-based mode due to serialized LLM/TTS) |
| `wer` | Word Error Rate — ASR accuracy vs ground truth (0.0 = perfect) |

### Per-Stage Timing

| Metric | Stage | What It Measures |
|--------|-------|------------------|
| `vad_onset` | VAD | Audio position where speech detected (metadata, not in TTFA) |
| `asr_latency` | ASR | HTTP round-trip to ASR server |
| `llm_first_token` | LLM | Time to first LLM token |
| `llm_total` | LLM | Full generation time |
| `flusher_wait` | TextFlusher | Gap between first token and first flush to TTS |
| `tts_first_audio` | TTS | Time to first audio chunk from TTS |
| `tts_total` | TTS | Full synthesis time |

### Throughput

| Metric | Description |
|--------|-------------|
| `llm_tokens_per_second` | LLM generation rate |
| `tts_rtf` | TTS real-time factor (>1.0 means faster than real-time) |

## Writing Experiments

### Hypothesis Mode — Test One Idea

```yaml
# benchmarks/experiments/test-single-word-flush.yaml
name: test-single-word-flush
description: |
  Hypothesis: Flushing TTS at 1 word instead of 2 should reduce
  time-to-first-audio by ~50-100ms.
strategy: hypothesis
suite: [short, medium]
repeat: 5
overrides:
  streaming.first_flush_words: 1
baseline: auto
```

Run: `python -m src.benchmark run benchmarks/experiments/test-single-word-flush.yaml`

### Sweep Mode — Search a Parameter Space

```yaml
# benchmarks/experiments/sweep-vad-silence.yaml
name: sweep-vad-silence
description: |
  Find optimal silence duration. Lower = faster turns, but may cut off speech.
strategy: sweep
suite: [short, medium]
repeat: 5
targets:
  primary: time_to_first_audio
constraints:
  wer:
    max: 0.15
    action: fail    # Exclude configs that degrade accuracy
params:
  vad.min_silence_duration_ms:
    range: [320, 800]
    step: 80
```

Run: `python -m src.benchmark run benchmarks/experiments/sweep-vad-silence.yaml`

### Chained Experiments

Build on previous results with `inherit`:

```yaml
name: optimize-ttfa-phase2
description: |
  Phase 1 found vad.min_silence_duration_ms=480 optimal.
  Now sweep TextFlusher on top of that.
strategy: sweep
suite: [short, medium]
repeat: 5
inherit: sweep-vad-silence    # Start from best config of this experiment
params:
  streaming.first_flush_words:
    values: [1, 2, 3]
```

### Experiment Schema Reference

```yaml
# Required
name: string                     # Unique experiment name
strategy: hypothesis | sweep     # Tuning strategy

# Optional
description: string              # Hypothesis / reasoning
suite: string | [string]         # Category names or predefined suite
repeat: int (default: 5)         # Runs per config x case
warmup: int (default: 2)         # Warmup runs before recording

# Hypothesis mode
overrides:                       # Dot-notation config changes
  param.path: value

# Sweep mode
params:                          # Parameter grid
  param.path:
    values: [v1, v2, v3]         # Explicit values
    # OR
    range: [start, end]          # Range with step
    step: step_size
targets:
  primary: metric_name           # Optimize this
  secondary: metric_name         # Also report
constraints:
  metric_name:
    max: threshold               # Maximum allowed value
    action: fail | warn          # fail = exclude, warn = flag

# Chaining
baseline: auto | <run-id>       # Compare against
inherit: <experiment-name>      # Start from previous best
```

## Tunable Parameters

```
# VAD
vad.threshold                    # float 0.0-1.0 (default: 0.5)
vad.min_speech_duration_ms       # int (default: 100)
vad.min_silence_duration_ms      # int (default: 640)

# ASR
asr.options.max_tokens           # int (default: 512)

# LLM
llm.options.temperature          # float (default: 0.7)
llm.options.max_tokens           # int (default: 256)

# TTS
tts.options.temperature          # float (default: 0.6)
tts.options.max_tokens           # int (default: 3800)

# Streaming
streaming.first_flush_words      # int (default: 2)

# Queues
queues.vad_audio_maxsize         # int (default: 200)
queues.asr_output_maxsize        # int (default: 10)
queues.playback_maxsize          # int (default: 50)
```

## Optimization Workflow

The recommended workflow for systematic optimization:

### Phase 1: Establish Baseline

```bash
python -m src.benchmark baseline --suite full --repeat 5
python -m src.benchmark analyze <run-id>
```

Read the bottleneck breakdown. Identify which stage consumes the most of TTFA.

### Phase 2: Attack the Biggest Bottleneck

Write a sweep experiment targeting that stage:

```bash
python -m src.benchmark run benchmarks/experiments/sweep-<stage>.yaml
python -m src.benchmark compare --experiment sweep-<stage>
```

### Phase 3: Lock in Gains

```bash
python -m src.benchmark apply --experiment sweep-<stage>
python -m src.benchmark baseline --suite full --repeat 5
python -m src.benchmark analyze <new-run-id>
```

The bottleneck shifts. Target the next one.

### Phase 4: Fine-Tune

Switch to hypothesis mode for targeted single-variable tests.

### Phase 5: Validate with Live Mic

```bash
python -m src.benchmark live
python -m src.benchmark compare <best-file-run> <live-session-id>
```

### Experiment Chain

```
baseline
  -> 001-sweep-llm-params
  -> 002-sweep-vad-silence (inherits 001)
  -> 003-hypothesis-flush (inherits 002)
  -> live validation
  -> final config
```

## Test Corpus

### Adding Test Cases

Edit `benchmarks/corpus/manifest.yaml`:

```yaml
cases:
  - id: short-004
    audio: short/goodbye.wav
    ground_truth: "Goodbye"
    category: short
```

Then generate the audio: `python -m src.benchmark corpus generate`

### Categories and Suites

| Category | Description |
|----------|-------------|
| `short` | 1-5 word utterances |
| `medium` | 1-2 sentence questions |
| `long` | Multi-sentence prompts |
| `noisy` | Utterances with background noise |

| Suite | Categories |
|-------|-----------|
| `basic` | short, medium |
| `full` | short, medium, long, noisy |

### Audio Format

All corpus audio must be: **16kHz, mono, float32 WAV**

## Data Storage

Results are stored in SQLite at `benchmarks/results/benchmark.db`.

### Key Tables

| Table | Purpose |
|-------|---------|
| `runs` | One row per experiment run |
| `measurements` | Raw per-case timing data |
| `run_summary` | Aggregated stats per run (mean, stddev, percentiles) |
| `case_summary` | Aggregated stats per case within a run |
| `constraint_checks` | Pass/fail results for experiment constraints |
| `run_params` | Parameter overrides for each run |

### Querying Directly

```bash
sqlite3 benchmarks/results/benchmark.db

-- Best TTFA configs
SELECT r.run_id, rs.mean, r.overrides
FROM run_summary rs JOIN runs r ON r.run_id = rs.run_id
WHERE rs.metric = 'time_to_first_audio'
ORDER BY rs.mean ASC LIMIT 5;

-- Bottleneck for a run
SELECT 'asr_latency', AVG(asr_latency) FROM measurements WHERE run_id = 'run-xxx' AND NOT is_warmup
UNION ALL
SELECT 'llm_first_token', AVG(llm_first_token) FROM measurements WHERE run_id = 'run-xxx' AND NOT is_warmup
UNION ALL
SELECT 'tts_first_audio', AVG(tts_first_audio) FROM measurements WHERE run_id = 'run-xxx' AND NOT is_warmup
ORDER BY 2 DESC;
```

## Constraints

Constraints prevent optimization from trading accuracy for speed:

```yaml
constraints:
  wer:
    max: 0.15        # WER must stay below 15%
    action: fail     # Exclude from "best" ranking
  time_to_first_audio:
    max: 5.0         # Flag but don't exclude
    action: warn
```

- `action: fail` — config is excluded from rankings
- `action: warn` — config is flagged but still ranked

## Combinatorial Warning

Multi-parameter sweeps grow exponentially:

| Params | Values Each | Configs | Time (est.) |
|--------|-------------|---------|-------------|
| 1 | 7 | 7 | ~2 hours |
| 2 | 7 | 49 | ~14 hours |
| 3 | 7 | 343 | ~4 days |

Sweep one parameter at a time and chain with `inherit` for efficient optimization.

## File Structure

```
benchmarks/
├── corpus/
│   ├── manifest.yaml        # Test case definitions
│   ├── short/               # Short utterance WAVs
│   ├── medium/              # Medium utterance WAVs
│   ├── long/                # Long utterance WAVs
│   └── noisy/               # Noisy utterance WAVs
├── experiments/
│   └── *.yaml               # Experiment definitions
└── results/
    └── benchmark.db          # SQLite results (gitignored)

src/benchmark/
├── cli.py                   # CLI entry point
├── corpus.py                # Corpus loading/validation
├── corpus_gen.py            # Audio generation via TTS
├── harness.py               # Pipeline harness + BenchmarkHooks
├── metrics.py               # WER, normalization, aggregation
├── store.py                 # SQLite storage
├── experiment.py            # YAML parsing, param grid, constraints
├── analysis.py              # Bottleneck, comparison, ranking
└── config_override.py       # Dot-notation config patching
```
