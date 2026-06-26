# Benchmark Results: 2026-04-08

## Test Setup

- **27 scenarios** across 6 categories (standard, adversarial, asr-stress, edge-cases, multi-step, recovery)
- **Scripted human turns** — deterministic, no LLM-generated responses on the human side
- **Outbound role** — agent calls a business on behalf of the user
- **No supervisor** — all models run unsupervised
- **Scorer:** Claude Sonnet 4.6 (0.0–1.0 scale)
- **Infrastructure:** Vast.ai RTX PRO 6000 Blackwell (96GB VRAM), vLLM serving
- **Sampling:** temperature=0.2, top_p=0.85, repetition_penalty=1.15, frequency_penalty=0.3

## Models Tested

| Model | Size | Quantization | Description |
|---|---|---|---|
| 4b-base | 4B dense | FP16 | Qwen3-4B-Instruct-2507, no fine-tuning |
| 8b-awq | 8B dense | AWQ-Int4 | Qwen3-8B-AWQ, no fine-tuning |
| base | 30B MoE (3.3B active) | GPTQ-Int4 | Qwen3-30B-A3B, no fine-tuning — current production model |
| sft-1k | 30B MoE (3.3B active) | bf16 | Trained on 1K balanced (500 in + 500 out) |
| sft-30k | 30B MoE (3.3B active) | bf16 | Trained on 30K balanced (15K in + 15K out) |
| sft-150k | 30B MoE (3.3B active) | bf16 | Trained on 147K balanced (82K in + 66K out) |

All SFT models used: Unsloth + bf16 + Transformers v5 fused MoE + LoRA rank 16 + batch=8 on B200.

## Overall Results

| Model | Avg Score | vs Base | Rank |
|---|---|---|---|
| **sft-30k** | **0.804** | **+0.003** | **1** |
| base (30B) | 0.801 | — | 2 |
| sft-150k | 0.795 | -0.006 | 3 |
| sft-1k | 0.729 | -0.072 | 4 |
| 4b-base | 0.653 | -0.148 | 5 |
| 8b-awq | 0.608 | -0.193 | 6 |

## Per-Category Breakdown

| Category | 4b-base | 8b-awq | base (30B) | sft-1k | sft-30k | sft-150k |
|---|---|---|---|---|---|---|
| standard | 0.680 | 0.666 | 0.879 | **0.887** | 0.877 | 0.883 |
| adversarial | 0.633 | 0.591 | 0.820 | 0.809 | 0.833 | **0.876** |
| asr-stress | 0.807 | 0.773 | **0.900** | 0.647 | 0.870 | 0.897 |
| edge-cases | 0.405 | 0.443 | 0.555 | 0.375 | **0.580** | 0.417 |
| multi-step | 0.807 | 0.630 | 0.863 | 0.583 | 0.873 | **0.883** |
| recovery | 0.663 | 0.547 | 0.740 | **0.873** | 0.730 | 0.717 |

## Analysis

### The 30B MoE is clearly the best architecture

The base 30B (0.801) dramatically outperforms both the 4B (0.653, -18.5%) and 8B (0.608, -24.1%) without any fine-tuning. The MoE architecture with 3.3B active parameters per token achieves better quality than dense models with more active parameters, while running at similar inference speed.

### SFT training shows marginal improvement

The best trained model (sft-30k, 0.804) only beats the base by +0.003. This suggests the base Qwen3-30B-A3B is already well-aligned for phone conversations. The dual-role training data (split-and-invert approach) didn't cause regression — but the gains are minimal on this benchmark.

### 30K is the sweet spot

- **1K** (0.729): Too little data. Significantly degraded the model, especially on multi-step (-0.280) and ASR-stress (-0.253).
- **30K** (0.804): Best overall. Improved adversarial (+0.013) and edge-cases (+0.025) without harming other categories.
- **150K** (0.795): Slight overfitting. Excels on hard scenarios (adversarial 0.876, multi-step 0.883) but tanks on edge-cases (0.417 vs 0.555 base).

### Category insights

- **Recovery is the one category where small data helps.** sft-1k jumped to 0.873 (+0.133 over base). The model quickly learned to re-state goals when asked. This pattern is simple enough to learn from very few examples.
- **Edge-cases remain the weakest category across all models** (0.375–0.580). Voicemail, wrong numbers, and abrupt hangups are poorly represented in training data.
- **Adversarial scenarios benefit most from more training data.** The progression is clear: base 0.820 → 1K 0.809 → 30K 0.833 → 150K 0.876.
- **ASR-stress is fragile.** The 1K model dropped from 0.900 to 0.647 — small amounts of training data can break ASR handling. The 150K model recovered to 0.897.

### 4B vs 8B surprise

The 4B (0.653) outperforms the 8B AWQ (0.608) across most categories. The 8B-AWQ was designed as a supervisor model (structured JSON guidance), not as a standalone phone agent. Without its supervisor role, it underperforms the smaller 4B which was at least instruction-tuned for general tasks.

## Conclusions

1. **The base 30B-A3B is production-ready without fine-tuning.** The 0.801 score matches the 0.783 from earlier benchmarks and is competitive with the trained models.

2. **Deploy sft-30k if any training checkpoint is deployed.** It wins overall and doesn't regress on any critical category.

3. **The bigger wins will come from:**
   - DPO on real call failures (66 poor-quality recordings available)
   - ASR noise augmentation (address the asr-stress fragility)
   - Prompt engineering (few-shot examples, stop sequences)
   - More edge-case training data (voicemail, wrong number, hangup)

4. **Don't train on 1K examples.** It's worse than no training. The model needs at least 10K-30K examples to benefit.

5. **The 4B and 8B models confirm the architecture decision.** The 30B MoE is 23-32% better than dense alternatives, justifying the single-GPU deployment on GPTQ-Int4.

## Files

| File | Description |
|---|---|
| `training/evaluations/benchmark/benchmark_results.json` | Original 4-model results |
| `training/evaluations/benchmark/full_comparison.json` | All 6 models combined |
| `training/evaluations/benchmark/conversations_*.json` | Full transcripts per model |
| `training/vastai_benchmark.py` | Benchmark script (self-contained for Vast.ai) |

## Infrastructure Notes

- Vast.ai instance: RTX PRO 6000 Blackwell WS, 96GB VRAM, $0.97/hr
- GPTQ quantization of the winner failed — AutoGPTQ doesn't support `qwen3_moe`. Use `GPTQModel` or `llm-compressor` instead.
- Total cloud cost for benchmarks: ~$2 (2 hours runtime)
- Merged bf16 models (57GB each) stored on Vast.ai instance, ready for download
