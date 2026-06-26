# Benchmark Results — Optimization Log

## Baseline (2026-03-24)

**Configuration:** Default values from `config/default.yaml` and `config/models.yaml` (since folded into `config/settings.yaml`)

**Corpus:** 22 test cases (10 short, 12 medium), TTS-generated audio at 16kHz mono

| Metric | Value |
|--------|-------|
| Time to First Audio (TTFA) | 0.831s |
| WER | 1.7% |
| Total Latency | ~14s (upper bound, serialized LLM/TTS) |

**Bottleneck Breakdown:**

| Stage | Time | % of TTFA |
|-------|------|-----------|
| flusher_wait | 0.315s | 41.1% |
| llm_first_token | 0.227s | 29.6% |
| tts_first_audio | 0.182s | 23.8% |
| asr_latency | 0.043s | 5.6% |

## Optimization Round 1: TextFlusher (flush words)

**Parameter:** `streaming.first_flush_words`

**Hypothesis:** Flushing TTS at 1 word instead of 2 should reduce TTFA by eliminating the flusher wait (41% of TTFA).

| Value | TTFA | WER | Status |
|-------|------|-----|--------|
| 1 | **0.442s** | 1.7% | PASS — Winner |
| 2 (default) | 0.798s | 1.6% | PASS |
| 3 | 1.075s | 5.3% | PASS |

**Result:** `first_flush_words=1` accepted. **TTFA 0.831s → 0.442s (46.8% improvement)**

**Why it works:** The default waits for 2 words before sending anything to TTS. With `flush_words=1`, TTS starts synthesizing on the very first word the LLM generates, eliminating ~300ms of idle waiting.

**Phone mode caveat:** `first_flush_words=1` is optimal for browser/WebRTC but causes audible stuttering on phone calls. Each flush boundary triggers a separate HTTP POST to the TTS server, and the ~130ms first-chunk latency per segment creates gaps in the audio stream. Over VoLTE (where audio passes through resample → pipe → phone inject), these gaps are perceptible as micro-stutters. Phone mode overrides to `first_flush_words=3` in the orchestrator — fewer segment boundaries at the cost of ~1s TTFA for turns 2+. Turn 1 uses a pre-generated greeting with zero latency. The benchmark does not currently measure inter-segment stutter, only TTFA.

## Optimization Round 2: LLM max_tokens

**Parameter:** `llm.options.max_tokens`

**Hypothesis:** Lower max_tokens reduces LLM prefill overhead, improving first-token latency.

| Value | TTFA | WER | Status |
|-------|------|-----|--------|
| 64 | 0.437s | 3.7% | PASS |
| **128** | **0.418s** | **1.7%** | **PASS — Winner** |
| 256 (default) | 0.450s | 0.0% | PASS |
| 512 | 0.440s | 3.6% | PASS |

**Result:** `max_tokens=128` accepted. **TTFA 0.442s → 0.418s (5.4% improvement)**

**Why it works:** Lower max_tokens means the LLM allocates less KV cache upfront, slightly reducing first-token latency. 128 is enough for concise voice responses.

## Optimization Round 3: LLM temperature

**Parameter:** `llm.options.temperature`

| Value | TTFA | WER | Status |
|-------|------|-----|--------|
| 0.3 | 0.435s | 3.3% | PASS |
| 0.5 | 0.422s | 3.1% | PASS |
| 0.7 (default) | 0.443s | 3.3% | PASS |
| 0.9 | 0.425s | 1.6% | PASS |

**Result:** Skipped — best was 0.422s vs current 0.418s, improvement < 10ms threshold.

## Rounds 4-6: Incomplete

Rounds 4 (TTS temperature), 5 (VAD silence duration), and 6 (VAD threshold) were interrupted. They can be resumed with `python scripts/optimize.py --resume`.

In the first optimization run (6-case corpus), these rounds showed marginal gains (<2% each), so diminishing returns are expected.

## Final Optimized Configuration

| Parameter | Default | Optimized |
|-----------|---------|-----------|
| `streaming.first_flush_words` | 2 | **1** |
| `llm.options.max_tokens` | 256 | **128** |

**TTFA: 0.831s → 0.418s (50% reduction)**

**WER: 1.7% (unchanged)**

## Apply the Configuration

```bash
python -m src.benchmark apply sweep-20260324-103115-02
```

## Full Data

All raw measurements, summaries, and constraint checks are in `benchmarks/results/benchmark.db` (SQLite).

```bash
python scripts/optimize.py --report          # Summary table
python -m src.benchmark history              # All runs
python -m src.benchmark analyze <run-id>     # Per-run detail
```

---

## Phone Agent Quality Benchmark (2026-04-05)

Separate from the latency benchmark above, this measures conversational quality on phone-call scenarios.

**Corpus**: 27 scenarios across 6 categories, all with deterministic scripted human turns. See `training/scenarios/`.

**Scoring**: Claude Sonnet evaluates each conversation 0-1 across goal completion, naturalness, efficiency, error recovery, compliance.

### Baseline Results

| Model | Score | Cost/call | Latency |
|-------|-------|-----------|---------|
| **Qwen3-30B-A3B** (current, post-fix) | **0.732** | $0 | ~400ms/turn |
| Claude Sonnet | 0.796 | ~$0.01 | ~1700ms/turn |
| Qwen3-4B+8B supervised (legacy) | 0.740 | $0 | ~225ms/turn |

### 30B-A3B Per-Category Scores

| Category | Score | Strongest | Weakest |
|----------|-------|-----------|---------|
| Standard | 0.784 | Pharmacy 0.88 | Cable/Oil 0.72 |
| ASR-stress | 0.730 | Similar times 0.95 | Phone numbers 0.52 |
| Multi-step | 0.720 | Refund 0.82 | Insurance 0.62 |
| Adversarial | 0.719 | Upsell/Angry 0.92 | Off-topic 0.52 |
| Recovery | 0.717 | Wrong info 0.82 | Changed mind 0.55 |
| Edge cases | 0.685 | Wrong number 0.90 | Voicemail 0.30 |

### Where Sonnet Wins Big (gap > 0.15)

| Scenario | 30B | Sonnet | Gap |
|----------|-----|--------|-----|
| Voicemail | 0.30 | 0.90 | +0.60 |
| Phone numbers | 0.52 | 0.97 | +0.45 |
| Transferred twice | 0.62 | 0.92 | +0.30 |
| Extended hold | 0.62 | 0.88 | +0.26 |

### Pre-Fix vs Post-Fix (2026-04-05)

Before wiring phone config overrides (temperature 0.7, max_tokens 60, no stop sequences):
- Hallucinations on ~30% of turns
- Role confusion on ~20% of calls
- Responses truncated mid-sentence

After fix (temperature 0.2, max_tokens 512, stop sequences + repetition penalty):
- Near-zero hallucination in real calls
- No role confusion observed
- Complete responses

### How to Run

```bash
# All 27 scenarios against 30B
python -m training.eval_phone compare \
  --model-a-url http://localhost:8031/v1 \
  --model-a "Qwen/Qwen3-30B-A3B-GPTQ-Int4" \
  --model-b-url http://localhost:8031/v1 \
  --model-b "Qwen/Qwen3-30B-A3B-GPTQ-Int4" \
  --scenarios training/scenarios \
  --output training/evaluations/latest
```

### See Also

- `docs/model-comparison.md` — detailed Sonnet vs 30B analysis
- `docs/prompt-engineering.md` — prompt iteration history
- `docs/llm-sampling-params.md` — parameter reference
- `training/scenarios/` — scenario definitions
