# Benchmark & Performance Optimization System — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a config-driven experiment framework that lets an AI agent systematically benchmark and optimize the voice pipeline through automated parameter sweeps and hypothesis-driven tuning.

**Architecture:** The system has 6 phases: prerequisite code changes (make hardcoded values configurable), core infrastructure (metrics, config overrides, SQLite store, corpus), pipeline harness, experiment engine, analysis + CLI, and integration (corpus generation, live mode, apply command). Each phase produces independently testable components.

**Tech Stack:** Python 3.11+, SQLite (stdlib), jiwer (WER), ruamel.yaml (round-trip YAML editing), pytest + pytest-asyncio (testing)

**Spec:** `docs/superpowers/specs/2026-03-23-benchmark-system-design.md`

---

## File Map

### New files
| File | Responsibility |
|------|---------------|
| `src/pipeline/vad_fsm.py` | VAD state machine (shared by orchestrator + harness) |
| `src/benchmark/__init__.py` | Package init |
| `src/benchmark/metrics.py` | WER via jiwer, text normalization, latency aggregation |
| `src/benchmark/config_override.py` | Dot-notation config patching with type coercion + whitelist |
| `src/benchmark/store.py` | SQLite schema, CRUD, summary computation, export |
| `src/benchmark/corpus.py` | Manifest loading, validation, TestCase dataclass |
| `src/benchmark/corpus_gen.py` | Audio generation via TTS (heavy, separate import) |
| `src/benchmark/harness.py` | Pipeline harness: data classes + run_case logic |
| `src/benchmark/experiment.py` | Experiment YAML parsing, param grid, constraint checking, runner |
| `src/benchmark/analysis.py` | Bottleneck breakdown, run comparison, best-config ranking |
| `src/benchmark/cli.py` | CLI entry point with argparse subparsers |
| `src/benchmark/__main__.py` | `python -m src.benchmark` entry |
| `tests/test_vad_fsm.py` | VAD state machine unit tests |
| `tests/test_benchmark_metrics.py` | WER, normalization, aggregation tests |
| `tests/test_benchmark_config_override.py` | Config override tests |
| `tests/test_benchmark_store.py` | SQLite store tests |
| `tests/test_benchmark_corpus.py` | Corpus loading/validation tests |
| `tests/test_benchmark_experiment.py` | Experiment YAML parsing, param grid tests |
| `tests/test_benchmark_harness.py` | Harness with mock providers |
| `tests/test_benchmark_analysis.py` | Analysis module tests |
| `benchmarks/corpus/manifest.yaml` | Initial test corpus manifest |

### Modified files
| File | Change |
|------|--------|
| `src/config.py` | Add `StreamingConfig` dataclass, wire into `AppConfig` |
| `config/default.yaml` | Add `streaming:` section |
| `src/pipeline/orchestrator.py` | Use `VADStateMachine`, read `streaming`/`llm` config values |
| `src/tts/orpheus.py` | Read `temperature`/`max_tokens` from constructor args |
| `src/asr/qwen3.py` | Read `max_tokens` from constructor arg |
| `src/main.py` | Pass new config values to provider constructors |
| `pyproject.toml` | Add `benchmark` optional dependency group |

---

## Phase 1: Prerequisites

### Task 1: Add StreamingConfig to config system

**Files:**
- Modify: `src/config.py`
- Modify: `config/default.yaml`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py — add this test
def test_streaming_config_loads():
    config = load_config("config/default.yaml", "config/models.yaml")
    assert config.streaming.first_flush_words == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_streaming_config_loads -v`
Expected: FAIL with `AttributeError: 'AppConfig' has no attribute 'streaming'`

- [ ] **Step 3: Add StreamingConfig dataclass and wire into AppConfig**

In `src/config.py`, add after `QueueConfig`:

```python
@dataclass
class StreamingConfig:
    first_flush_words: int = 2
```

Update `AppConfig`:

```python
@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    interruption: InterruptionConfig = field(default_factory=InterruptionConfig)
    queues: QueueConfig = field(default_factory=QueueConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    asr: ModelConfig = field(default_factory=ModelConfig)
    llm: ModelConfig = field(default_factory=ModelConfig)
    tts: ModelConfig = field(default_factory=ModelConfig)
```

Update `load_config()`:

```python
return AppConfig(
    audio=_dict_to_dataclass(AudioConfig, defaults.get("audio")),
    vad=_dict_to_dataclass(VADConfig, defaults.get("vad")),
    interruption=_dict_to_dataclass(InterruptionConfig, defaults.get("interruption")),
    queues=_dict_to_dataclass(QueueConfig, defaults.get("queues")),
    streaming=_dict_to_dataclass(StreamingConfig, defaults.get("streaming")),
    asr=_dict_to_dataclass(ModelConfig, models.get("asr")),
    llm=_dict_to_dataclass(ModelConfig, models.get("llm")),
    tts=_dict_to_dataclass(ModelConfig, models.get("tts")),
)
```

- [ ] **Step 4: Add streaming section to default.yaml**

Append to `config/default.yaml`:

```yaml
streaming:
  first_flush_words: 2
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/config.py config/default.yaml tests/test_config.py
git commit -m "feat: add StreamingConfig to config system"
```

---

### Task 2: Extract VADStateMachine

**Files:**
- Create: `src/pipeline/vad_fsm.py`
- Test: `tests/test_vad_fsm.py`
- Modify: `src/pipeline/orchestrator.py`

- [ ] **Step 1: Write failing tests for VADStateMachine**

```python
# tests/test_vad_fsm.py
from src.pipeline.vad_fsm import VADStateMachine, VADEvent

def test_speech_start_after_onset_chunks():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=5)
    assert fsm.feed(0.8) == VADEvent.NONE
    assert fsm.feed(0.8) == VADEvent.NONE
    assert fsm.feed(0.8) == VADEvent.SPEECH_START

def test_no_speech_start_if_interrupted():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=5)
    fsm.feed(0.8)
    fsm.feed(0.8)
    assert fsm.feed(0.2) == VADEvent.NONE  # Reset onset count
    assert fsm.feed(0.8) == VADEvent.NONE  # Only 1 now

def test_speech_end_after_silence():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3)
    fsm.feed(0.8); fsm.feed(0.8); fsm.feed(0.8)  # SPEECH_START
    assert fsm.feed(0.1) == VADEvent.NONE
    assert fsm.feed(0.1) == VADEvent.NONE
    assert fsm.feed(0.1) == VADEvent.SPEECH_END

def test_silence_count_resets_on_speech():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3)
    fsm.feed(0.8); fsm.feed(0.8); fsm.feed(0.8)  # SPEECH_START
    fsm.feed(0.1)
    fsm.feed(0.1)
    assert fsm.feed(0.8) == VADEvent.NONE  # Silence reset
    assert fsm.feed(0.1) == VADEvent.NONE  # Count starts over

def test_mid_range_prob_does_not_end_speech():
    """Prob between silence_threshold and threshold should NOT trigger SPEECH_END."""
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3, silence_threshold=0.3)
    fsm.feed(0.8); fsm.feed(0.8); fsm.feed(0.8)  # SPEECH_START
    # 0.4 is below onset threshold but above silence_threshold — should NOT end speech
    assert fsm.feed(0.4) == VADEvent.NONE
    assert fsm.feed(0.4) == VADEvent.NONE
    assert fsm.feed(0.4) == VADEvent.NONE
    assert fsm.speech_active  # Still in speech

def test_reset():
    fsm = VADStateMachine(threshold=0.5, min_onset_chunks=3, silence_chunks_needed=3)
    fsm.feed(0.8); fsm.feed(0.8); fsm.feed(0.8)  # SPEECH_START
    fsm.reset()
    # Should need 3 more onset chunks
    assert fsm.feed(0.8) == VADEvent.NONE
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vad_fsm.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement VADStateMachine**

Create `src/pipeline/vad_fsm.py`:

```python
"""VAD state machine for speech onset/offset detection.

Shared by the pipeline orchestrator and the benchmark harness.
Feed speech probabilities one chunk at a time; receive events.
"""

from __future__ import annotations

from enum import Enum


class VADEvent(Enum):
    NONE = "none"
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


class VADStateMachine:
    """Stateful VAD classifier. Feed probabilities, get events."""

    def __init__(
        self,
        threshold: float,
        min_onset_chunks: int,
        silence_chunks_needed: int,
        silence_threshold: float = 0.3,
    ) -> None:
        self.threshold = threshold
        self.min_onset_chunks = min_onset_chunks
        self.silence_chunks_needed = silence_chunks_needed
        self.silence_threshold = silence_threshold
        self._speech_active = False
        self._onset_count = 0
        self._silence_count = 0

    @property
    def speech_active(self) -> bool:
        return self._speech_active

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

    def reset(self) -> None:
        self._speech_active = False
        self._onset_count = 0
        self._silence_count = 0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vad_fsm.py -v`
Expected: ALL PASS

- [ ] **Step 5: Refactor orchestrator to use VADStateMachine**

In `src/pipeline/orchestrator.py`, update `_vad_asr_loop` to use `VADStateMachine` instead of inline logic. The behavioral change is zero — same thresholds, same logic, just delegated to the FSM. The `speech_onset_count`, `silence_count`, and the `if prob > threshold` / `if prob < 0.3` logic blocks are replaced with `fsm.feed(prob)` calls.

Import at top:
```python
from src.pipeline.vad_fsm import VADStateMachine, VADEvent
```

Replace the inline state variables and logic in `_vad_asr_loop` with:
```python
fsm = VADStateMachine(
    threshold=speech_threshold,
    min_onset_chunks=min_speech_chunks,
    silence_chunks_needed=silence_chunks_needed,
)
```

And replace the `if not speech_active:` / `else:` block with `event = fsm.feed(prob)` + event handling.

- [ ] **Step 6: Run all existing tests to verify no regression**

Run: `pytest tests/ -v`
Expected: ALL PASS

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/vad_fsm.py tests/test_vad_fsm.py src/pipeline/orchestrator.py
git commit -m "refactor: extract VADStateMachine from orchestrator"
```

---

### Task 3: Wire config values through orchestrator and providers

**Files:**
- Modify: `src/pipeline/orchestrator.py` (TextFlusher init + chat_stream call in `_pipeline_loop`)
- Modify: `src/tts/orpheus.py` (`__init__` + `synthesize_stream` payload)
- Modify: `src/asr/qwen3.py` (`__init__` + `finalize` payload)
- Modify: `src/main.py` (`create_providers` function)

- [ ] **Step 1: Wire first_flush_words from config in orchestrator**

In `src/pipeline/orchestrator.py`, in `_pipeline_loop`, find `TextFlusher(first_flush_words=2)` and change:
```python
flusher = TextFlusher(first_flush_words=2)
```
to:
```python
flusher = TextFlusher(first_flush_words=self._config.streaming.first_flush_words)
```

- [ ] **Step 2: Wire LLM temperature/max_tokens from config in orchestrator**

In `src/pipeline/orchestrator.py`, in `_pipeline_loop`, find `self._llm.chat_stream(` and change:
```python
async for token in self._llm.chat_stream(
    messages=conversation.get_messages(),
):
```
to:
```python
async for token in self._llm.chat_stream(
    messages=conversation.get_messages(),
    temperature=self._config.llm.options.get("temperature", 0.7),
    max_tokens=self._config.llm.options.get("max_tokens", 256),
):
```

- [ ] **Step 3: Make TTS temperature/max_tokens configurable**

In `src/tts/orpheus.py`, add constructor parameters:

```python
def __init__(
    self,
    base_url: str,
    model: str,
    voice: str = "tara",
    device: str = "cuda:0",
    temperature: float = 0.6,
    max_tokens: int = 3800,
) -> None:
    ...
    self._temperature = temperature
    self._max_tokens = max_tokens
```

And use them in `synthesize_stream` payload (line 74-75):
```python
"max_tokens": self._max_tokens,
"temperature": self._temperature,
```

- [ ] **Step 4: Make ASR max_tokens configurable**

In `src/asr/qwen3.py`, add constructor parameter:

```python
def __init__(
    self,
    base_url: str = "http://localhost:8003",
    model: str = "Qwen/Qwen3-ASR-1.7B",
    sample_rate_hz: int = 16000,
    max_tokens: int = 512,
) -> None:
    ...
    self._max_tokens = max_tokens
```

And use it in `finalize()` payload (line 98):
```python
"max_tokens": self._max_tokens,
```

- [ ] **Step 5: Update provider factory in main.py to pass config values**

In `src/main.py` `create_providers()`, update TTS creation:

```python
tts = OrpheusTTS(
    base_url=tts_url,
    model=config.tts.model,
    voice=config.tts.options.get("voice", "tara"),
    device=config.tts.device,
    temperature=config.tts.options.get("temperature", 0.6),
    max_tokens=config.tts.options.get("max_tokens", 3800),
)
```

Update ASR creation:
```python
asr = Qwen3ASR(
    base_url=asr_url,
    model=config.asr.model,
    max_tokens=config.asr.options.get("max_tokens", 512),
)
```

- [ ] **Step 6: Run all existing tests**

Run: `pytest tests/ -v`
Expected: ALL PASS

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/orchestrator.py src/tts/orpheus.py src/asr/qwen3.py src/main.py
git commit -m "feat: wire configurable params through orchestrator and providers"
```

---

### Task 4: Update pyproject.toml

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add benchmark optional dependency group**

After the `finetune` group, add:

```toml
benchmark = ["jiwer>=3.0", "ruamel.yaml>=0.18"]
```

- [ ] **Step 2: Install benchmark deps**

Run: `pip install -e ".[benchmark]"`

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "feat: add benchmark optional dependencies (jiwer, ruamel.yaml)"
```

---

## Phase 2: Core Benchmark Infrastructure

### Task 5: Metrics module (WER + normalization)

**Files:**
- Create: `src/benchmark/__init__.py`
- Create: `src/benchmark/metrics.py`
- Test: `tests/test_benchmark_metrics.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_benchmark_metrics.py
from src.benchmark.metrics import compute_wer, normalize_text, aggregate_stats

def test_normalize_lowercases():
    assert normalize_text("Hello World") == "hello world"

def test_normalize_strips_punctuation():
    assert normalize_text("What's the weather?") == "what's the weather"

def test_normalize_preserves_contractions():
    assert "don't" in normalize_text("I don't know.")

def test_normalize_collapses_whitespace():
    assert normalize_text("too   many   spaces") == "too many spaces"

def test_wer_perfect():
    wer, details = compute_wer("hello world", "hello world")
    assert wer == 0.0
    assert details["S"] == 0
    assert details["I"] == 0
    assert details["D"] == 0

def test_wer_substitution():
    wer, details = compute_wer("hello world", "hello earth")
    assert details["S"] == 1
    assert details["N"] == 2

def test_wer_insertion():
    wer, details = compute_wer("hello", "hello world")
    assert details["I"] == 1

def test_wer_deletion():
    wer, details = compute_wer("hello world", "hello")
    assert details["D"] == 1

def test_wer_empty_hypothesis():
    wer, details = compute_wer("hello world", "")
    assert wer == 1.0
    assert details["D"] == 2

def test_wer_can_exceed_one():
    wer, _ = compute_wer("hi", "one two three four")
    assert wer > 1.0

def test_aggregate_stats_basic():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = aggregate_stats(values)
    assert stats["mean"] == 3.0
    assert stats["min"] == 1.0
    assert stats["max"] == 5.0
    assert "stddev" in stats
    assert "p50" in stats
    assert "p90" in stats
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Create package init and implement metrics**

Create `src/benchmark/__init__.py` (empty file).

Create `src/benchmark/metrics.py`:

```python
"""WER computation, text normalization, and latency aggregation."""

from __future__ import annotations

import re
import statistics
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text for WER comparison.

    1. Lowercase
    2. Unicode normalize (NFKC)
    3. Strip punctuation (keep apostrophes in contractions)
    4. Collapse whitespace
    """
    text = text.lower()
    text = unicodedata.normalize("NFKC", text)
    # Remove punctuation except apostrophes within words
    text = re.sub(r"(?<!\w)['\u2019]|['\u2019](?!\w)", "", text)
    text = re.sub(r"[^\w\s'\u2019]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer(reference: str, hypothesis: str) -> tuple[float, dict]:
    """Compute Word Error Rate using jiwer.

    Returns (wer_value, {"S": int, "I": int, "D": int, "N": int}).
    WER > 1.0 is valid and not clamped.
    """
    import jiwer

    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)

    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0, {"S": 0, "I": len(hyp_norm.split()), "D": 0, "N": 0}

    output = jiwer.process_words(ref_norm, hyp_norm)
    details = {
        "S": output.substitutions,
        "I": output.insertions,
        "D": output.deletions,
        "N": len(ref_norm.split()),
    }
    return output.wer, details


def aggregate_stats(values: list[float]) -> dict[str, float]:
    """Compute mean, stddev, p50, p90, p99, min, max from a list of values."""
    if not values:
        return {}
    n = len(values)
    sorted_vals = sorted(values)
    result = {
        "mean": statistics.mean(values),
        "stddev": statistics.stdev(values) if n > 1 else 0.0,
        "p50": sorted_vals[int(0.50 * (n - 1))],
        "p90": sorted_vals[int(0.90 * (n - 1))],
        "p99": sorted_vals[int(0.99 * (n - 1))],
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
    }
    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_metrics.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/benchmark/__init__.py src/benchmark/metrics.py tests/test_benchmark_metrics.py
git commit -m "feat(benchmark): add metrics module with WER and aggregation"
```

---

### Task 6: Config override module

**Files:**
- Create: `src/benchmark/config_override.py`
- Test: `tests/test_benchmark_config_override.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_benchmark_config_override.py
import pytest
from src.config import load_config
from src.benchmark.config_override import apply_overrides, TUNABLE_PARAMS

@pytest.fixture
def config():
    return load_config("config/default.yaml", "config/models.yaml")

def test_override_vad_threshold(config):
    updated = apply_overrides(config, {"vad.threshold": 0.3})
    assert updated.vad.threshold == 0.3
    assert config.vad.threshold == 0.5  # Original unchanged

def test_override_dict_option(config):
    updated = apply_overrides(config, {"llm.options.temperature": 0.9})
    assert updated.llm.options["temperature"] == 0.9

def test_override_streaming(config):
    updated = apply_overrides(config, {"streaming.first_flush_words": 1})
    assert updated.streaming.first_flush_words == 1

def test_type_coercion_string_to_int(config):
    updated = apply_overrides(config, {"vad.min_silence_duration_ms": "400"})
    assert updated.vad.min_silence_duration_ms == 400
    assert isinstance(updated.vad.min_silence_duration_ms, int)

def test_type_coercion_string_to_float(config):
    updated = apply_overrides(config, {"vad.threshold": "0.3"})
    assert updated.vad.threshold == 0.3
    assert isinstance(updated.vad.threshold, float)

def test_invalid_path_raises():
    config = load_config("config/default.yaml", "config/models.yaml")
    with pytest.raises(ValueError, match="not tunable"):
        apply_overrides(config, {"audio.capture_sample_rate": 44100})

def test_nonexistent_path_raises():
    config = load_config("config/default.yaml", "config/models.yaml")
    with pytest.raises(ValueError):
        apply_overrides(config, {"vad.nonexistent_field": 42})

def test_multiple_overrides(config):
    updated = apply_overrides(config, {
        "vad.threshold": 0.4,
        "vad.min_silence_duration_ms": 400,
        "streaming.first_flush_words": 1,
    })
    assert updated.vad.threshold == 0.4
    assert updated.vad.min_silence_duration_ms == 400
    assert updated.streaming.first_flush_words == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_config_override.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement config_override.py**

Create `src/benchmark/config_override.py` with the `TUNABLE_PARAMS` whitelist, `apply_overrides()` function with type coercion, exactly as specified in the design spec (Config Override Mechanism section).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_config_override.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/benchmark/config_override.py tests/test_benchmark_config_override.py
git commit -m "feat(benchmark): add config override with type coercion and whitelist"
```

---

### Task 7: SQLite store

**Files:**
- Create: `src/benchmark/store.py`
- Test: `tests/test_benchmark_store.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_benchmark_store.py
import pytest
from src.benchmark.store import BenchmarkStore

@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "test.db"
    return BenchmarkStore(str(db_path))

def test_create_tables(store):
    """All spec-defined tables exist after init."""
    tables = store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    names = {t[0] for t in tables}
    for table in ["runs", "measurements", "run_summary", "run_params",
                  "test_cases", "case_summary", "constraint_checks"]:
        assert table in names, f"Missing table: {table}"

def test_insert_and_get_run(store):
    store.insert_run(
        run_id="run-001", experiment="test-exp", strategy="baseline",
        config_json='{}', overrides='{}', git_commit="abc123",
    )
    run = store.get_run("run-001")
    assert run["experiment"] == "test-exp"
    assert run["strategy"] == "baseline"

def test_insert_measurement(store):
    store.insert_run(
        run_id="run-001", experiment="test", strategy="baseline",
        config_json='{}', overrides='{}',
    )
    store.insert_measurement(
        run_id="run-001", case_id="short-001", repeat_num=1,
        timings={"asr_latency": 0.15, "llm_first_token": 0.6,
                 "time_to_first_audio": 1.2, "total_latency": 3.5},
        wer=0.05, wer_details={"S": 1, "I": 0, "D": 0, "N": 20},
        transcript_raw="hello", transcript_norm="hello",
        response="hi there", audio_samples=24000, audio_duration=1.0,
    )
    rows = store.get_measurements("run-001")
    assert len(rows) == 1
    assert rows[0]["asr_latency"] == 0.15

def test_compute_run_summary_idempotent(store):
    store.insert_run(run_id="run-001", experiment="t", strategy="baseline",
                     config_json='{}', overrides='{}')
    for i in range(5):
        store.insert_measurement(
            run_id="run-001", case_id="s-001", repeat_num=i + 1,
            timings={"time_to_first_audio": 1.0 + i * 0.1, "total_latency": 3.0},
            wer=0.05,
        )
    store.compute_run_summary("run-001")
    s1 = store.get_run_summary("run-001")
    store.compute_run_summary("run-001")  # Idempotent
    s2 = store.get_run_summary("run-001")
    assert s1 == s2

def test_foreign_keys_enforced(store):
    """Insert measurement for non-existent run should fail."""
    with pytest.raises(Exception):
        store.insert_measurement(
            run_id="nonexistent", case_id="s-001", repeat_num=1,
            timings={}, wer=0.0,
        )

def test_unique_measurement_constraint(store):
    store.insert_run(run_id="run-001", experiment="t", strategy="baseline",
                     config_json='{}', overrides='{}')
    store.insert_measurement(run_id="run-001", case_id="s-001", repeat_num=1,
                            timings={}, wer=0.0)
    with pytest.raises(Exception):
        store.insert_measurement(run_id="run-001", case_id="s-001", repeat_num=1,
                                timings={}, wer=0.0)

def test_warmup_excluded_from_summary(store):
    """Warmup measurements should not affect run_summary aggregation."""
    store.insert_run(run_id="run-001", experiment="t", strategy="baseline",
                     config_json='{}', overrides='{}')
    # Insert warmup with inflated latency
    store.insert_measurement(run_id="run-001", case_id="s-001", repeat_num=0,
                            timings={"time_to_first_audio": 99.0}, wer=0.0,
                            is_warmup=True)
    # Insert real measurements
    for i in range(3):
        store.insert_measurement(run_id="run-001", case_id="s-001", repeat_num=i + 1,
                                timings={"time_to_first_audio": 1.0}, wer=0.05)
    store.compute_run_summary("run-001")
    summary = store.get_run_summary("run-001")
    assert summary["time_to_first_audio"]["mean"] == pytest.approx(1.0)  # Warmup excluded

def test_insert_test_cases(store):
    store.upsert_test_cases([
        {"case_id": "s-001", "audio_path": "short/hello.wav",
         "reference_text": "Hello", "duration_s": 1.0, "category": "short"},
    ])
    row = store._conn.execute("SELECT * FROM test_cases WHERE case_id='s-001'").fetchone()
    assert row is not None

def test_insert_constraint_check(store):
    store.insert_run(run_id="run-001", experiment="t", strategy="baseline",
                     config_json='{}', overrides='{}')
    store.insert_constraint_check(
        run_id="run-001", case_id=None, metric="wer",
        threshold=0.15, actual=0.043, action="fail", passed=True,
    )
    checks = store.get_constraint_checks("run-001")
    assert len(checks) == 1
    assert checks[0]["passed"] is True

def test_case_summary_computed(store):
    store.insert_run(run_id="run-001", experiment="t", strategy="baseline",
                     config_json='{}', overrides='{}')
    for i in range(5):
        store.insert_measurement(run_id="run-001", case_id="s-001", repeat_num=i + 1,
                                timings={"time_to_first_audio": 1.0 + i * 0.1}, wer=0.05)
    store.compute_run_summary("run-001")
    case_summary = store.get_case_summary("run-001", "s-001")
    assert "time_to_first_audio" in case_summary
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_store.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement store.py**

Create `src/benchmark/store.py` with:
- `BenchmarkStore.__init__(db_path)` — opens SQLite, runs `PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;`, creates all tables and indexes from the spec schema.
- `insert_run()`, `get_run()`, `finish_run()`
- `insert_run_params()`
- `upsert_test_cases(cases)` — populate `test_cases` table from corpus manifest (idempotent, called before inserting measurements)
- `insert_measurement(is_warmup=False)` — accepts `timings` dict, `is_warmup` flag, unpacks into columns, stores `wer_details` as JSON string
- `get_measurements(run_id)` — returns list of dicts
- `compute_run_summary(run_id)` — DELETE existing summaries for both `run_summary` and `case_summary`, then INSERT fresh aggregates from non-warmup measurements (idempotent)
- `get_run_summary(run_id)` — returns dict of metric → stats
- `get_case_summary(run_id, case_id)` — returns per-case stats
- `insert_constraint_check()`, `get_constraint_checks(run_id)`
- `export_json(run_id)`, `export_csv(run_id, path)`

All column names match the spec schema exactly.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_store.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/benchmark/store.py tests/test_benchmark_store.py
git commit -m "feat(benchmark): add SQLite store with schema and CRUD"
```

---

### Task 8: Corpus loading and validation

**Files:**
- Create: `src/benchmark/corpus.py`
- Create: `benchmarks/corpus/manifest.yaml`
- Test: `tests/test_benchmark_corpus.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_benchmark_corpus.py
import pytest
import numpy as np
from pathlib import Path
from src.benchmark.corpus import load_corpus, validate_corpus, TestCase

@pytest.fixture
def corpus_dir(tmp_path):
    """Create a minimal test corpus."""
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("""
corpus_version: 1
categories:
  short:
    description: "Short utterances"
suites:
  basic: [short]
cases:
  - id: short-001
    audio: short/hello.wav
    ground_truth: "Hello"
    category: short
""")
    # Create a dummy WAV file
    short_dir = tmp_path / "short"
    short_dir.mkdir()
    _write_dummy_wav(short_dir / "hello.wav", num_samples=16000)
    return tmp_path

def _write_dummy_wav(path, num_samples=16000, sample_rate=16000):
    import wave
    audio = (np.random.randn(num_samples) * 0.1).astype(np.float32)
    int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())

def test_load_corpus(corpus_dir):
    cases = load_corpus(corpus_dir, suite="basic")
    assert len(cases) == 1
    assert cases[0].id == "short-001"
    assert cases[0].ground_truth == "Hello"
    assert isinstance(cases[0].audio, np.ndarray)

def test_load_corpus_filters_by_suite(corpus_dir):
    cases = load_corpus(corpus_dir, suite="basic")
    assert all(c.category == "short" for c in cases)

def test_validate_corpus(corpus_dir):
    errors = validate_corpus(corpus_dir)
    assert len(errors) == 0

def test_validate_missing_audio(corpus_dir):
    (corpus_dir / "short" / "hello.wav").unlink()
    errors = validate_corpus(corpus_dir)
    assert len(errors) > 0
    assert "hello.wav" in errors[0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_corpus.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement corpus.py**

Create `src/benchmark/corpus.py` with:
- `TestCase` dataclass (id, audio, ground_truth, category)
- `load_corpus(corpus_dir, suite=None, categories=None)` — reads manifest.yaml, resolves suite to categories, loads WAV files as float32 numpy arrays, returns list of TestCase
- `validate_corpus(corpus_dir)` — checks all audio paths exist, correct format (16kHz mono), non-empty ground truth, returns list of error strings

- [ ] **Step 4: Create initial manifest**

Create `benchmarks/corpus/manifest.yaml` with the initial corpus definition from the spec. Audio files will be generated later by Task 14 (corpus generation).

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_corpus.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/benchmark/corpus.py benchmarks/corpus/manifest.yaml tests/test_benchmark_corpus.py
git commit -m "feat(benchmark): add corpus loading and validation"
```

---

## Phase 3: Pipeline Harness

### Task 9: Benchmark harness

**Files:**
- Create: `src/benchmark/harness.py`
- Test: `tests/test_benchmark_harness.py`

- [ ] **Step 1: Write failing tests with mock providers**

```python
# tests/test_benchmark_harness.py
import asyncio
import pytest
import numpy as np
from unittest.mock import AsyncMock, MagicMock
from src.benchmark.harness import BenchmarkHarness, CaseResult, VADResult, LLMResult, TTSResult
from src.benchmark.corpus import TestCase
from src.config import load_config

@pytest.fixture
def config():
    return load_config("config/default.yaml", "config/models.yaml")

@pytest.fixture
def mock_providers():
    vad = MagicMock()
    # Simulate: 3 silence chunks, then 3 speech chunks, then silence
    probs = [0.1, 0.1, 0.1, 0.8, 0.8, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    vad.process_chunk = MagicMock(side_effect=probs)
    vad.reset = MagicMock()

    asr = AsyncMock()
    asr.start_stream = AsyncMock()
    asr.feed_audio = AsyncMock()
    asr.finalize = AsyncMock(return_value="hello world")

    llm = AsyncMock()
    async def mock_stream(**kwargs):
        for token in ["Hello", " there", "!"]:
            await asyncio.sleep(0.01)
            yield token
    llm.chat_stream = MagicMock(side_effect=lambda **kwargs: mock_stream(**kwargs))

    tts = AsyncMock()
    async def mock_tts(text):
        await asyncio.sleep(0.01)
        yield np.zeros(2400, dtype=np.float32)
    tts.synthesize_stream = MagicMock(side_effect=lambda text: mock_tts(text))

    return vad, asr, llm, tts

async def test_harness_run_case(config, mock_providers):
    vad, asr, llm, tts = mock_providers
    harness = BenchmarkHarness(config, vad, asr, llm, tts)

    # Create test audio: silence + speech + silence (enough samples)
    audio = np.random.randn(16000).astype(np.float32) * 0.1
    case = TestCase(id="test-001", audio=audio, ground_truth="hello world", category="short")

    result = await harness.run_case(case)

    assert isinstance(result, CaseResult)
    assert result.case_id == "test-001"
    assert result.wer is not None
    assert "time_to_first_audio" in result.timings
    assert "total_latency" in result.timings
    assert result.timings["time_to_first_audio"] > 0

async def test_harness_no_speech(config, mock_providers):
    vad, asr, llm, tts = mock_providers
    # All chunks below threshold
    vad.process_chunk = MagicMock(return_value=0.1)
    harness = BenchmarkHarness(config, vad, asr, llm, tts)

    audio = np.zeros(8000, dtype=np.float32)
    case = TestCase(id="test-002", audio=audio, ground_truth="hello", category="short")

    result = await harness.run_case(case)
    assert result.status == "no_speech"
    assert result.wer == 1.0

async def test_harness_provider_error(config, mock_providers):
    """Provider exception produces status='error', does not crash."""
    vad, asr, llm, tts = mock_providers
    asr.finalize = AsyncMock(side_effect=RuntimeError("ASR server down"))
    harness = BenchmarkHarness(config, vad, asr, llm, tts)

    audio = np.random.randn(16000).astype(np.float32) * 0.1
    case = TestCase(id="test-003", audio=audio, ground_truth="hello", category="short")

    result = await harness.run_case(case)
    assert result.status == "error"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_harness.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement harness.py**

Create `src/benchmark/harness.py` with:
- Data classes: `VADResult`, `LLMResult`, `TTSResult`, `CaseResult` (from spec Data Classes section)
- `BenchmarkHarness` class with `run_case()`, `_run_vad()`, `_run_asr()`, `_run_llm()`, `_run_tts()` (from spec Pipeline Harness section)
- Uses `VADStateMachine` from `src/pipeline/vad_fsm.py`
- Uses `TextFlusher` from `src/pipeline/streaming.py`
- Uses `compute_wer`, `normalize_text` from `src/benchmark/metrics.py`

All timing uses `time.perf_counter()`. Error handling wraps each stage in try/except, returning `CaseResult(status="error")` on failure. Each case is wrapped in `asyncio.wait_for(timeout=self.case_timeout)` (default 60s) — if exceeded, returns `CaseResult(status="error")`. The experiment runner calls `store.upsert_test_cases()` before inserting measurements to satisfy the foreign key constraint.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_harness.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/benchmark/harness.py tests/test_benchmark_harness.py
git commit -m "feat(benchmark): add pipeline harness with per-stage timing"
```

---

## Phase 4: Experiment Engine

### Task 10: Experiment YAML parsing and runner

**Files:**
- Create: `src/benchmark/experiment.py`
- Test: `tests/test_benchmark_experiment.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_benchmark_experiment.py
import pytest
from pathlib import Path
from src.benchmark.experiment import (
    load_experiment, generate_param_grid, ExperimentConfig,
)

@pytest.fixture
def sweep_yaml(tmp_path):
    p = tmp_path / "sweep.yaml"
    p.write_text("""
name: sweep-vad
strategy: sweep
suite: [short, medium]
repeat: 5
targets:
  primary: time_to_first_audio
constraints:
  wer:
    max: 0.15
    action: fail
params:
  vad.min_silence_duration_ms:
    values: [400, 500, 640]
  vad.threshold:
    values: [0.4, 0.5]
""")
    return p

@pytest.fixture
def hypothesis_yaml(tmp_path):
    p = tmp_path / "hyp.yaml"
    p.write_text("""
name: test-flush
strategy: hypothesis
suite: basic
repeat: 5
overrides:
  streaming.first_flush_words: 1
baseline: auto
""")
    return p

def test_load_sweep(sweep_yaml):
    exp = load_experiment(sweep_yaml)
    assert exp.name == "sweep-vad"
    assert exp.strategy == "sweep"
    assert exp.repeat == 5

def test_load_hypothesis(hypothesis_yaml):
    exp = load_experiment(hypothesis_yaml)
    assert exp.strategy == "hypothesis"
    assert exp.overrides == {"streaming.first_flush_words": 1}

def test_param_grid_cartesian(sweep_yaml):
    exp = load_experiment(sweep_yaml)
    grid = generate_param_grid(exp.params)
    # 3 x 2 = 6 combinations
    assert len(grid) == 6
    assert {"vad.min_silence_duration_ms": 400, "vad.threshold": 0.4} in grid

def test_param_grid_range():
    params = {
        "vad.min_silence_duration_ms": {"range": [320, 640], "step": 160}
    }
    grid = generate_param_grid(params)
    assert len(grid) == 3  # 320, 480, 640
    assert grid[0] == {"vad.min_silence_duration_ms": 320}
    assert grid[2] == {"vad.min_silence_duration_ms": 640}

def test_default_repeat():
    from src.benchmark.experiment import ExperimentConfig
    exp = ExperimentConfig(name="t", strategy="sweep")
    assert exp.repeat == 5

def test_default_warmup():
    from src.benchmark.experiment import ExperimentConfig
    exp = ExperimentConfig(name="t", strategy="sweep")
    assert exp.warmup == 2

def test_constraints_parsed(sweep_yaml):
    exp = load_experiment(sweep_yaml)
    assert "wer" in exp.constraints
    assert exp.constraints["wer"]["max"] == 0.15
    assert exp.constraints["wer"]["action"] == "fail"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_experiment.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement experiment.py**

Create `src/benchmark/experiment.py` with:
- `ExperimentConfig` dataclass (name, strategy, description, suite, repeat, warmup, overrides, params, targets, constraints, baseline, inherit)
- `load_experiment(path)` — parse YAML, validate required fields, return `ExperimentConfig`
- `generate_param_grid(params)` — handle `values` list and `range`+`step`, produce Cartesian product of all params, return list of override dicts
- `check_constraints(summary, constraints)` — compare metric values against thresholds, return list of constraint check results
- `ExperimentRunner` class that ties harness + store + corpus together:
  - `run(experiment_path, config, corpus_dir, db_path)` — loads experiment, generates grid, runs warmup, runs each config x case x repeat, stores results, computes summaries, checks constraints

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_experiment.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/benchmark/experiment.py tests/test_benchmark_experiment.py
git commit -m "feat(benchmark): add experiment YAML parser and runner"
```

---

## Phase 5: Analysis & CLI

### Task 11: Analysis module

**Files:**
- Create: `src/benchmark/analysis.py`
- Test: `tests/test_benchmark_analysis.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_benchmark_analysis.py
import pytest
from src.benchmark.analysis import (
    bottleneck_breakdown, compare_runs, rank_configs,
    format_analyze_output, format_compare_output, format_best_output,
)

def test_bottleneck_breakdown():
    stage_means = {
        "vad_onset": 0.096,
        "asr_latency": 0.142,
        "llm_first_token": 0.623,
        "flusher_wait": 0.089,
        "tts_first_audio": 0.342,
    }
    result = bottleneck_breakdown(stage_means)
    assert result[0][0] == "llm_first_token"  # Biggest
    # Percentages should sum to ~100
    total_pct = sum(r[2] for r in result)
    assert abs(total_pct - 100.0) < 1.0

def test_compare_runs():
    summary_a = {"time_to_first_audio": {"mean": 1.5}, "wer": {"mean": 0.04}}
    summary_b = {"time_to_first_audio": {"mean": 1.2}, "wer": {"mean": 0.05}}
    comparison = compare_runs(summary_a, summary_b)
    assert comparison["time_to_first_audio"]["delta"] == pytest.approx(-0.3)
    assert comparison["time_to_first_audio"]["delta_pct"] == pytest.approx(-20.0)

def test_rank_configs():
    runs = [
        {"run_id": "r1", "ttfa_mean": 1.5, "constraints_passed": True},
        {"run_id": "r2", "ttfa_mean": 1.2, "constraints_passed": True},
        {"run_id": "r3", "ttfa_mean": 1.0, "constraints_passed": False},
    ]
    ranked = rank_configs(runs, metric="ttfa_mean", top=5)
    assert ranked[0]["run_id"] == "r2"  # r3 excluded (constraint failed)
    assert len(ranked) == 2

def test_format_analyze_output():
    output = format_analyze_output(
        run_id="run-001", experiment="test",
        overrides={"vad.min_silence_duration_ms": 400},
        stage_breakdown=[("llm_first_token", 0.623, 48.2)],
        ttfa_mean=1.292, ttfa_stddev=0.058,
        total_mean=3.841, total_stddev=0.294,
        wer_mean=0.043,
        constraints_passed=True,
    )
    assert "run-001" in output
    assert "llm_first_token" in output
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_benchmark_analysis.py -v`
Expected: FAIL

- [ ] **Step 3: Implement analysis.py**

Create `src/benchmark/analysis.py` with:
- `bottleneck_breakdown(stage_means)` — sort stages by mean time, compute % of total
- `compare_runs(summary_a, summary_b)` — compute delta and delta% for each metric
- `rank_configs(runs, metric, top)` — filter by constraints_passed, sort by metric, return top N
- `format_analyze_output(...)` — produce the text output format from the spec
- `format_compare_output(...)` — produce the comparison table
- `format_best_output(...)` — produce the ranking table

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_benchmark_analysis.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/benchmark/analysis.py tests/test_benchmark_analysis.py
git commit -m "feat(benchmark): add analysis module with bottleneck and comparison"
```

---

### Task 12: CLI module

**Files:**
- Create: `src/benchmark/cli.py`
- Create: `src/benchmark/__main__.py`

- [ ] **Step 1: Implement cli.py**

Create `src/benchmark/cli.py` with argparse subparsers:
- `baseline` — generates implicit experiment with `strategy: baseline`, delegates to run logic
- `run <experiment.yaml>` — loads experiment, creates providers, runs harness
- `analyze <run-id>` — queries store, formats output via analysis module
- `compare <run-a> <run-b>` or `compare --experiment <name>` — comparison
- `best --metric <name> --top N` — ranking
- `history [--last N]` — list runs
- `export <run-id> --format csv|json`
- `corpus list|generate|validate`
- `apply <run-id>` or `apply --experiment <name>`
- `live [--config-override key=val]`

Each subcommand is a thin function that calls the appropriate module.

The `baseline`, `run`, and `live` commands acquire a file lock on `benchmarks/results/benchmark.lock` before starting. If the lock is held, print an error and exit. Ensure `benchmarks/results/` exists before acquiring the lock.

- [ ] **Step 2: Create __main__.py**

```python
# src/benchmark/__main__.py
from src.benchmark.cli import main

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify CLI help works**

Run: `python -m src.benchmark --help`
Expected: Shows subcommands (baseline, run, analyze, compare, best, history, export, corpus, apply, live)

Run: `python -m src.benchmark baseline --help`
Expected: Shows --suite, --repeat options

- [ ] **Step 4: Commit**

```bash
git add src/benchmark/cli.py src/benchmark/__main__.py
git commit -m "feat(benchmark): add CLI with all subcommands"
```

---

## Phase 6: Integration

### Task 13: Corpus generation

**Files:**
- Create: `src/benchmark/corpus_gen.py`

- [ ] **Step 1: Implement corpus_gen.py**

Create `src/benchmark/corpus_gen.py` with:
- `generate_corpus(corpus_dir, config)` — reads manifest, for each case without an existing WAV:
  - Creates TTS provider from config
  - Synthesizes ground_truth text → 24kHz PCM
  - Resamples to 16kHz using torchaudio (or simple decimation with anti-alias filter)
  - Saves as 16kHz mono WAV
  - Creates category directories as needed
- Only imported by `python -m src.benchmark corpus generate`

- [ ] **Step 2: Test manually (requires TTS server running)**

Run: `python -m src.benchmark corpus generate`
Expected: WAV files created under `benchmarks/corpus/short/`, `benchmarks/corpus/medium/`, etc.

Run: `python -m src.benchmark corpus validate`
Expected: All validation checks pass

- [ ] **Step 3: Commit**

```bash
git add src/benchmark/corpus_gen.py
git commit -m "feat(benchmark): add corpus generation via TTS"
```

---

### Task 14: Live mic mode (BenchmarkHooks)

**Files:**
- Modify: `src/benchmark/harness.py`
- Modify: `src/benchmark/cli.py`

- [ ] **Step 1: Add BenchmarkHooks to harness.py**

```python
class BenchmarkHooks(PipelineHooks):
    """Records pipeline events during live sessions."""

    def __init__(self, store: BenchmarkStore, run_id: str):
        self.store = store
        self.run_id = run_id
        self._turn_start = None
        self._marks = {}
        self._turn_count = 0

    async def on_state_change(self, state: str) -> None:
        if state == "processing":
            self._turn_start = perf_counter()
        elif state == "speaking":
            self._marks["first_speech"] = perf_counter()

    async def on_transcript(self, role: str, text: str) -> None:
        if role == "agent" and self._turn_start:
            self._turn_count += 1
            # Store timing from this turn

    async def on_latency(self, report: dict) -> None:
        self.store.insert_measurement(
            run_id=self.run_id,
            case_id=f"live-{self._turn_count:03d}",
            repeat_num=1,
            timings=report,
            wer=0.0,  # No ground truth in live mode
        )
```

- [ ] **Step 2: Wire live subcommand in CLI**

The `live` subcommand:
1. Creates a run with `strategy = "live"`
2. Instantiates `BenchmarkHooks`
3. Starts the real orchestrator (reusing `run_web` or `run_native` from `src/main.py`) with the benchmark hooks
4. On shutdown, computes and prints session summary

- [ ] **Step 3: Commit**

```bash
git add src/benchmark/harness.py src/benchmark/cli.py
git commit -m "feat(benchmark): add live mic mode with BenchmarkHooks"
```

---

### Task 15: Apply command

**Files:**
- Modify: `src/benchmark/cli.py`

- [ ] **Step 1: Implement apply subcommand**

Uses `ruamel.yaml` for round-trip YAML editing:
1. Load best config from run_id or experiment name
2. Compute diff against current config files
3. Print diff and ask for confirmation
4. Create backup: `config/default.yaml.bak.<timestamp>`
5. Deep-merge changed values into YAML files preserving comments
6. Route: `vad.*`, `queues.*`, `streaming.*` → `config/default.yaml`; `asr.options.*`, `llm.options.*`, `tts.options.*` → `config/models.yaml`

- [ ] **Step 2: Test manually**

Run: `python -m src.benchmark apply --experiment sweep-vad-silence`
Expected: Shows diff, asks confirmation, updates config files

- [ ] **Step 3: Commit**

```bash
git add src/benchmark/cli.py
git commit -m "feat(benchmark): add apply command with round-trip YAML editing"
```

---

## Phase 7: Final Integration

### Task 16: End-to-end smoke test

**Files:**
- Create: `benchmarks/experiments/baseline.yaml`

- [ ] **Step 1: Create baseline experiment file**

```yaml
# benchmarks/experiments/baseline.yaml
name: baseline
description: "Baseline measurement with default config"
strategy: hypothesis
suite: basic
repeat: 5
overrides: {}
baseline: auto
```

- [ ] **Step 2: Run full flow (requires servers)**

```bash
# Generate corpus
python -m src.benchmark corpus generate

# Validate corpus
python -m src.benchmark corpus validate

# Run baseline
python -m src.benchmark baseline --suite basic --repeat 3

# Analyze
python -m src.benchmark analyze <run-id>

# Export
python -m src.benchmark export <run-id> --format json
```

Verify each command produces expected output.

- [ ] **Step 3: Commit baseline experiment**

```bash
git add benchmarks/experiments/baseline.yaml
git commit -m "feat(benchmark): add baseline experiment and complete integration"
```

---

## Task Dependency Graph

```
Task 1 (StreamingConfig) ──┐
Task 2 (VADStateMachine) ──┼── Task 3 (Wire config) ── Task 4 (pyproject.toml)
                           │
                           ├── Task 5 (Metrics) ──┐
                           ├── Task 6 (Config Override) ──┤
                           ├── Task 7 (Store) ──┤
                           ├── Task 8 (Corpus) ──┤
                           │                     │
                           │                     ├── Task 9 (Harness) ── Task 10 (Experiment) ──┐
                           │                     │                                              │
                           │                     ├── Task 11 (Analysis) ── Task 12 (CLI) ───────┤
                           │                     │                                              │
                           │                     └── Task 13 (Corpus Gen)                       │
                           │                                                                    │
                           └── Task 14 (Live) depends on Tasks 9 + 12 ──────────────────────────┤
                                                                                                │
                              Task 15 (Apply) depends on Task 12 ──── Task 16 (Smoke Test) ─────┘
```

Tasks 5, 6, 7, 8 are independent and can be parallelized. Tasks 1-3 must be sequential. Tasks 14-16 depend on both the harness (Task 9) and CLI (Task 12) being complete.
