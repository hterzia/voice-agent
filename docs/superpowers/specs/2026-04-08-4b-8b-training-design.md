# 4B & 8B Phone Agent Training Design

**Date:** 2026-04-08
**Status:** Draft
**Goal:** Train Qwen3-4B and Qwen3-8B as independent phone agents. Compare LoRA vs full fine-tune across 30K/60K/150K data sizes. Find the best model×method×data combination for production.

---

## Context

The 30B-A3B MoE model (LoRA SFT) scored 0.804 on our 27-scenario benchmark — only +0.003 over its untrained base (0.801). The 4B and 8B dense models scored 0.653 and 0.608 respectively with no phone-specific training. These smaller models have far more room to improve and could serve as cheaper, faster production alternatives if training closes the gap.

### What We Already Know

- **30B LoRA SFT results:** 1K→0.729, 30K→0.804 (best), 150K→0.795 (slight overfit)
- **Dataset:** 147,861 dual-role conversations (v5), 55% inbound / 45% outbound, quality-filtered
- **Sweet spot was 30K** for the 30B — but the 30B was already well-aligned. 4B/8B may benefit from more data.
- **LoRA gave marginal gains** on 30B — full fine-tune may unlock more for dense models starting lower.

---

## Models

| Model | HuggingFace ID | Params | Type | Role |
|-------|---------------|--------|------|------|
| 4B | `Qwen/Qwen3-4B-Instruct-2507` | 4B dense | Budget phone agent | Fastest, cheapest to serve |
| 8B | `Qwen/Qwen3-8B` | 8B dense | Mid-tier phone agent | Balance of quality and speed |
| 30B | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 30B MoE (3.3B active) | Premium (already trained) | Existing benchmark baseline |

All Qwen3 Instruct family — same tokenizer, same chat template, clean comparison. Only variable is parameter count.

---

## Infrastructure Rules

| Resource | GPU | Purpose | Notes |
|----------|-----|---------|-------|
| **Vast.ai B200** | NVIDIA B200 183GB HBM3e | Training ONLY | Rent per-round, shut down after |
| **Vast.ai RTX 6000 Pro** | RTX PRO 6000 | Benchmarking ONLY | Keep alive across rounds for consistency |
| **Local RTX 5090** | RTX 5090 32GB | Production serving ONLY | Never used for training or benchmarking |

**Why this split:**
- **B200 for training:** 183GB VRAM fits 8B full fine-tune (78GB needed). Blackwell architecture is fastest available per-GPU. Unsloth single-GPU training — no multi-GPU complexity.
- **RTX 6000 Pro for benchmarking:** All previous benchmarks (30B base, sft-1k, sft-30k, sft-150k, 4B-base, 8B-base) ran on this GPU. Using the same GPU ensures scores are directly comparable. Cheaper to keep alive (~$0.80/hr) while training runs on B200.
- **5090 for production:** Where the winning model actually runs. Training and benchmarking happen in the cloud; the 5090 serves real calls.

### Data & Checkpoint Transfer

**No git push needed.** SCP training code + data directly from local machine to Vast.ai instances. See `training/run_cloud_training.sh` header for exact commands.

| What | Direction | Size | Transfer time (~500 Mbps) |
|------|-----------|------|--------------------------|
| Training code (2 scripts) | Local → B200 | ~10 KB | instant |
| train_30k.jsonl + val.jsonl | Local → B200 | ~80 MB | ~2s |
| train_60k.jsonl | Local → B200 | ~140 MB | ~3s |
| train.jsonl (150K) | Local → B200 | ~330 MB | ~6s |
| 4B LoRA adapter | B200 → 6000 Pro | ~2-3 GB | ~30s |
| 8B LoRA adapter | B200 → 6000 Pro | ~3-4 GB | ~40s |
| 4B full FT merged (bf16) | B200 → 6000 Pro | ~8 GB | ~2 min |
| 8B full FT merged (bf16) | B200 → 6000 Pro | ~16 GB | ~4 min |

No intermediate storage (HuggingFace, S3) needed. All transfers via direct SCP between machines.

---

## Training Data

**Source:** `training/data/converted_v5/train.jsonl` — 147,861 dual-role conversations.

| Subset | File | Status |
|--------|------|--------|
| 30K | `training/data/converted_v5/train_30k.jsonl` | Exists |
| 60K | `training/data/converted_v5/train_60k.jsonl` | **Needs creation** (stratified sample, 55/45 in/out, no single source >14%) |
| 150K | `training/data/converted_v5/train.jsonl` (full) | Exists |

**Validation:** `training/data/converted_v5/val.jsonl` (4,330 conversations) — shared across all runs.

---

## Training Runs

### Execution Order

Two B200 instances run in parallel. Within each instance, runs are sequential. Each round completes fully (including benchmarks) before the next begins.

**Round 1 — 30K:**

| Step | B200 #1 | B200 #2 |
|------|---------|---------|
| 1 | 4B LoRA (r64) 30K | 8B LoRA (r32) 30K |
| 2 | 8B Full FT 30K | 4B Full FT 30K |

→ SCP 4 checkpoints to 6000 Pro → Benchmark all 4 → Review results → Decide on Round 2

**Round 2 — 60K:**

| Step | B200 #1 | B200 #2 |
|------|---------|---------|
| 3 | 4B LoRA (r64) 60K | 8B LoRA (r32) 60K |
| 4 | 8B Full FT 60K | 4B Full FT 60K |

→ Benchmark → Review → Decide on Round 3

**Round 3 — 150K (if warranted):**

Same pattern with full 147K dataset.

### VRAM Budget

| Run | Model bf16 | Optimizer (8-bit) | Gradients | Activations | Total | B200 headroom |
|-----|-----------|-------------------|-----------|-------------|-------|---------------|
| 4B LoRA | 3 GB (NF4) | ~1 GB | ~1 GB | ~8 GB | ~13 GB | 170 GB free |
| 4B Full FT | 8 GB | 8 GB | 8 GB | ~15 GB | ~39 GB | 144 GB free |
| 8B LoRA | 5 GB (NF4) | ~2 GB | ~2 GB | ~12 GB | ~21 GB | 162 GB free |
| 8B Full FT | 16 GB | 16 GB | 16 GB | ~30 GB | ~78 GB | 105 GB free |

All runs fit comfortably on B200. No OOM risk.

---

## Hyperparameters

### Shared (all runs)

```yaml
epochs: 2
learning_rate: 2e-4
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
optim: adamw_8bit
max_seq_length: 2048
packing: true
max_grad_norm: 0.3
gradient_checkpointing: true
seed: 42
save_strategy: epoch
save_total_limit: 2
report_to: none
```

### LoRA Runs

```yaml
# 4B LoRA
lora_rank: 64
lora_alpha: 64
lora_dropout: 0
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
batch_size: 4
grad_accum: 4          # effective batch 16
load_in_4bit: true     # BnB NF4

# 8B LoRA
lora_rank: 32
lora_alpha: 32
lora_dropout: 0
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
batch_size: 2
grad_accum: 8          # effective batch 16
load_in_4bit: true     # BnB NF4
```

### Full Fine-Tune Runs

```yaml
# 4B Full FT
batch_size: 4
grad_accum: 4          # effective batch 16
load_in_4bit: false    # full bf16

# 8B Full FT
batch_size: 2
grad_accum: 8          # effective batch 16
load_in_4bit: false    # full bf16
```

### Rationale

- **LoRA rank 64 (4B):** ~5% trainable params, similar ratio to 30B's validated 2.69% but higher because dense models have fewer total params.
- **LoRA rank 32 (8B):** ~2.5% trainable params, close to 30B's ratio.
- **Effective batch 16:** Matches 30B training. Large enough for stable gradients, small enough for fast iteration.
- **2 epochs:** Matches 30B. The 30B showed 150K (more data) slightly overfit — 2 epochs keeps it conservative.
- **lr 2e-4:** Standard for LoRA. Full FT typically uses lower lr (2e-5), but with `adamw_8bit` and gradient clipping at 0.3, 2e-4 has been stable. **Monitor first 50 steps — abort if loss spikes above initial value.**

---

## Benchmark Plan

### Framework

Same as existing 30B benchmarks:
- **Tool:** `training/eval_phone.py` — 27-scenario orchestrator
- **Scoring:** Claude Sonnet (tier-1), scripted human turns (deterministic)
- **Hardware:** RTX 6000 Pro on Vast.ai (consistent with all prior benchmarks)
- **Categories:** standard, adversarial, ASR-stress, multi-step, recovery, edge-cases

### Serving for Benchmark

Each checkpoint served via vLLM on the 6000 Pro:
- **LoRA checkpoints:** Load base model (bf16 or NF4) + LoRA adapter
- **Full FT checkpoints:** Load merged bf16 model directly
- One model at a time. Kill vLLM between swaps to avoid stale processes.

### Comparison Matrix

After all rounds, compare up to 16 models:

| Model | Base | LoRA 30K | LoRA 60K | LoRA 150K | FT 30K | FT 60K | FT 150K |
|-------|------|----------|----------|-----------|--------|--------|---------|
| 4B | 0.653 | ? | ? | ? | ? | ? | ? |
| 8B | 0.608 | ? | ? | ? | ? | ? | ? |
| 30B | 0.801 | 0.804 | — | 0.795 | N/A | N/A | N/A |

### Decision Criteria

- **Primary:** Highest average Sonnet score across 27 scenarios
- **Secondary:** Per-category breakdown — edge-cases and recovery categories matter most (currently weakest)
- **Tertiary:** Inference speed on 5090 (4B > 8B > 30B in latency)
- **Deploy threshold:** Must beat 30B-base (0.801) OR come within 0.05 with >2x latency advantage

---

## Time & Cost Estimates

### Per-Round Training Time (B200)

| Run | 30K | 60K | 150K |
|-----|-----|-----|------|
| 4B LoRA | ~10 min | ~20 min | ~50 min |
| 4B Full FT | ~20 min | ~40 min | ~1.5 hrs |
| 8B LoRA | ~25 min | ~50 min | ~2 hrs |
| 8B Full FT | ~50 min | ~1.5 hrs | ~4 hrs |

### Wall Time Per Round (2× B200 parallel)

| Round | B200 wall time | Benchmark time | Total |
|-------|---------------|----------------|-------|
| 30K | ~1 hr (longest: 8B FT) | ~1 hr (4 models × 15 min) | ~2 hrs |
| 60K | ~2 hrs | ~1 hr | ~3 hrs |
| 150K | ~4.5 hrs | ~1 hr | ~5.5 hrs |

### Cost

| Round | B200 ×2 | 6000 Pro | Total |
|-------|---------|----------|-------|
| 30K | $6.38 × 1h = ~$7 | $0.80 × 2h = ~$2 | **~$9** |
| 60K | $6.38 × 2h = ~$13 | $0.80 × 3h = ~$2 | **~$15** |
| 150K | $6.38 × 4.5h = ~$29 | $0.80 × 5.5h = ~$4 | **~$33** |
| **All 3 rounds** | | | **~$57** |

---

## What Needs Building

1. **`training/data/converted_v5/train_60k.jsonl`** — Stratified 60K sample from v5 (maintain 55/45 inbound/outbound ratio)
2. **`training/train_4b_8b.py`** — Unified training script supporting both LoRA and full FT, parameterized by model/method/data size
3. **`training/run_cloud_training.sh`** — Orchestration script: Vast.ai instance launch, environment setup, training, SCP checkpoints, teardown
4. **Update `docs/training-blueprint.md`** — Add infrastructure rules (B200=train, 6000 Pro=benchmark, 5090=production)

---

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| 8B full FT OOMs on B200 | Blocks half the runs | VRAM budget shows 105GB headroom — very unlikely. Fallback: reduce batch_size to 1 |
| Full FT lr too high | Divergence, wasted run | max_grad_norm=0.3 clips aggressively. Monitor first 50 steps, abort if loss spikes |
| 60K/150K overfit (like 30B) | Worse scores at larger data | Expected — that's why we gate rounds. Stop early if 60K < 30K |
| Vast.ai instance preemption | Lost training progress | SFTConfig saves per-epoch. Max 2 epochs, so at most 1 epoch lost. Resume from checkpoint |
| 6000 Pro insufficient VRAM for 8B bf16 | Can't benchmark 8B full FT | 6000 Pro has 48GB — 8B bf16 (16GB) fits easily |
| Qwen3-8B-Instruct-2507 not on HuggingFace | Wrong model ID | Verify model exists before renting instances. Fallback: `Qwen/Qwen3-8B` base + longer training |

---

## Future: DPO Round

If SFT results are promising, follow up with DPO:
- Use best SFT checkpoint per model as the reference policy
- DPO pairs from: 66 poor real-call recordings (rejected) + 9 good recordings (accepted) + self-play failures
- Same infrastructure: train on B200, benchmark on 6000 Pro
- Not in scope for this spec — separate design after SFT results are in.
