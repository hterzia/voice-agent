# Training Session Summary: 2026-04-06 to 2026-04-08

## What We Set Out To Do
Train the Qwen3-30B-A3B MoE model to handle phone calls better — both inbound (answering) and outbound (calling on behalf of a user). The base model scored 0.783 on benchmarks but failed on real calls.

---

## Decisions Made

### 1. One model for both roles, not two
**Decision:** Train a single model that switches behavior based on system prompt.
**Reason:** MoE architecture (128 experts, 8 active) naturally supports multi-task. Every commercial voice AI company (Vapi, Retell, Bland AI) does this. Two models wouldn't fit on one 32GB GPU anyway.
**Research:** DES-MoE (EMNLP 2025) showed 89% less catastrophic forgetting for MoE multi-task.

### 2. BnB NF4 quantization, not GPTQ
**Decision:** Train with Unsloth BnB NF4, serve with BnB NF4.
**Reason:** Unsloth can't load pre-quantized GPTQ models (GitHub issue #39). Training and serving with the same quantization eliminates mismatch risk.
**Validation:** Phase 0 proved this works — loss 3.15 → 1.36 in 10 steps on local 5090.

### 3. Split-and-invert for dual-role data, not role-swapping same conversations
**Decision:** Split 164K dataset in half. One half stays inbound. Other half gets role-inverted for outbound. Each conversation used exactly once.
**Reason:** Research ("Flipping the Dialogue", arXiv:2510.06552) showed that training on the same conversation with swapped roles causes the model to ignore system prompts. Splitting avoids contamination.
**Hrag's insight:** "If a human calls an airline to ask for a refund, the human's lines ARE what an outbound AI would say." This was correct — 98% of conversations had caller turns short enough to work as outbound AI responses.

### 4. 30B model extracts goals, not Claude API
**Decision:** Use the base 30B (already running on GPU 3) to extract goals from all 164K conversations, not claude -p.
**Reason:** Free, fast (41 req/s on 2 GPUs), accurate (100% success on 20-sample test, 99.9% at scale). Claude -p had 79% failure rate at scale.

### 5. No coach/manager injection
**Decision:** Remove all [Coach] messages from training data.
**Reason:** The 30B runs unsupervised in production — no 8B manager. Coach messages in training would teach the model to expect guidance that never arrives.

### 6. Transformers v5 with fused MoE kernels (final winning config)
**Decision:** Use Transformers v5 + Unsloth for fused MoE grouped GEMM kernels.
**Reason:** Benchmarked 5 configs on B200. TF4 processes 128 experts in a Python for-loop (57s/step). TF5 uses grouped GEMM (5.4s/step → 1.9s/step warm). **10-30x faster.**
**Earlier mistake:** We pinned transformers<5.0 early in the session to avoid module name changes. This accidentally blocked the single biggest performance optimization.

### 7. Cloud B200 for training, not local 5090
**Decision:** Rent a B200 (183GB, $3.19/hr) on Vast.ai for training.
**Reason:** Local 5090 (32GB) is too slow — 185s/step with TF4, OOMs at rank 32. B200 with TF5 fused kernels: 1.9-3.75s/step, bf16 (no quantization needed with 183GB).

---

## Successes

### Data pipeline works
- Split 164K into 87K inbound + 77K outbound candidates
- Inverted 77,176 conversations with proper role swap
- Extracted 144,406 goals (88% success rate) using 2x 30B on local GPUs
- Built quality-filtered v5 dataset: 147,861 conversations (55% inbound, 45% outbound)
- 16,533 conversations filtered for quality issues (consecutive roles, empty turns, placeholders)

### Three trained models, all checkpoints downloaded
| Model | Data | Steps | Time | Loss | Checkpoint |
|---|---|---|---|---|---|
| **1K** | 1K balanced | 37 | 1.2 min | 3.06 → 1.50 | `training/checkpoints/30b-sft-1k-cloud/` |
| **30K** | 30K balanced | 959 | ~30 min | 2.96 → 0.84 | `training/checkpoints/30b-sft-30k-cloud/` |
| **150K** | 147K balanced | 2,342 | 2.4 hrs | 2.63 → 0.63 | `training/checkpoints/30b-sft-150k-cloud/` |

All trained with: Unsloth + bf16 + TF5 fused MoE + LoRA rank 16 + batch=8 on B200.

### Benchmark discovered the optimal training config
5 configs tested, measured, documented:
- Unsloth + BnB NF4 + TF4: 57.3s/step (baseline)
- Unsloth + bf16 + TF4: 42.5s/step
- Vanilla PEFT + bf16 + TF4: 30.8s/step
- Vanilla PEFT + bf16 + TF5: 2.7s/step (INVALID — only 13M params trained)
- **Unsloth + bf16 + TF5: 1.9-3.75s/step (WINNER)**

### Real call annotations
75 real call recordings annotated via claude -p with goal, company, quality, issues. 9 usable for SFT, 66 failures perfect for DPO.

---

## Failures

### 1. claude -p for bulk data generation (79% failure rate)
810 batch prompts to generate outbound conversations → 639 returned empty/unparseable JSON. Only 1,699 usable conversations generated. Lesson: claude -p works for small batches (<100), fails at scale.

### 2. GPU driver crashes from 4x vLLM instances (twice)
Running 4 vLLM instances at 90-95% VRAM utilization caused NVIDIA UVM fatal error 0x60. Required full system reboot both times. Lesson: max 2 instances at 85% utilization on RTX 5090.

### 3. Transformers v4 pinning blocked 10-30x speedup
We pinned transformers<5.0 to avoid MoE module name changes. This forced the Python for-loop MoE path (57s/step) instead of TF5 fused grouped GEMM (1.9s/step). Only discovered after benchmarking 5 configs on cloud.

### 4. LoRA rank 32 OOMs on 5090
Phase 0 validation with rank 32: 1.7B trainable params + optimizer states exceeded 32GB. Had to drop to rank 16 (844M params, 26.4GB peak). On B200 (183GB), rank 32 would fit.

### 5. Unsloth CPU gradient offloading on large GPUs
Unsloth's `use_gradient_checkpointing="unsloth"` triggers CPU gradient offloading even on 183GB GPUs with 80GB free. This added unnecessary PCIe roundtrips. Fix: use `True` instead of `"unsloth"`.

### 6. PEFT can't target TF5 fused MoE experts
Transformers v5 fuses expert modules into 3D nn.Parameter tensors. Standard PEFT LoRA only matches nn.Module names, so it misses the experts entirely (13M vs 843M trainable params). Only Unsloth handles this correctly.

### 7. First B200 training run lost to disk full
200GB disk filled with model cache + checkpoints. Instance died during batch=32 test. All checkpoints from that session lost. Lesson: always use 500GB+ disk on cloud instances.

### 8. Vast.ai docker image failures
3 instance creation attempts failed on the Alabama B200 host with "docker_build() error writing dockerfile". Different hosts work fine. Lesson: use the `vastai/pytorch:@vastai-automatic-tag` image and try different hosts if one fails.

### 9. Local 1K training eval OOM
Local 5090 training completed 34/34 steps but OOM'd during the evaluation pass (val dataset too large for remaining VRAM). Checkpoint never saved. Fix: set `eval_strategy="no"`.

---

## Benchmarking Session (2026-04-08)

### What We Did
Benchmarked all 3 trained checkpoints (1K, 30K, 150K) against the base 30B, plus 4B and 8B models for comparison. 27 outbound scenarios with scripted human turns, scored by Sonnet.

### Infrastructure Challenges
- **GPU 2 dead (Xid 79)** — persistent from Apr 7 crash, poisoned entire CUDA subsystem, required reboot
- **GPTQ + MoE + LoRA serving broken** — vLLM (MarlinExperts assertion), SGLang (w13_qweight mismatch), BnB (not implemented). No framework supports this as of Apr 2026.
- **CUDA toolkit 12.0 too old for Blackwell** — SGLang JIT fails with `compute_120`. Fixed by installing CUDA 13.2.
- **Unsloth generate() too slow** — 20s/turn via BnB NF4 dequantization, unacceptable for benchmarks or production.

### Solution
Merged LoRA adapters into bf16 base on Vast.ai (RTX PRO 6000, 96GB, $0.97/hr), served merged models via vLLM at production speed.

### Results

| Model | Avg Score | vs Base |
|---|---|---|
| **sft-30k** | **0.804** | **+0.003** |
| base (30B) | 0.801 | — |
| sft-150k | 0.795 | -0.006 |
| sft-1k | 0.729 | -0.072 |
| 4b-base | 0.653 | -0.148 |
| 8b-awq | 0.608 | -0.193 |

**Winner: sft-30k** — marginal improvement over base. The 30B MoE is 23-32% better than 4B/8B dense models out of the box.

### New Failures
- **AutoGPTQ doesn't support qwen3_moe** — use llm-compressor instead
- **vLLM server management bug** — stale server processes caused 404s on model swap; need aggressive pkill + model name verification

---

## Total Costs

| Item | Cost |
|---|---|
| Vast.ai B200 session 1 (failed instances) | ~$2 |
| Vast.ai B200 session 2 (benchmarks lost) | ~$5 |
| Vast.ai B200 session 3 (1K + 30K + 150K training) | ~$10 |
| Vast.ai RTX PRO 6000 session 4 (benchmarking) | ~$2 |
| **Total cloud spend** | **~$19** |
| Local GPU time | Free (own hardware) |

---

## Files Created This Session

### New scripts
| File | Purpose |
|---|---|
| `training/validate_training_path.py` | Phase 0 validation (PASSED) |
| `training/train_30b.py` | SFT training for 30B with Unsloth |
| `training/train_30b_dpo.py` | DPO training on SFT checkpoint |
| `training/build_dual_role_dataset.py` | Split/invert/update-goals/merge pipeline |
| `training/extract_goals.py` | Batch goal extraction via vLLM |
| `training/generate_outbound_data.py` | claude -p outbound data gen (partially failed) |
| `training/annotate_real_calls.py` | Real call annotation via claude -p |
| `training/curate_dataset.py` | Quality scoring via claude -p (not used in final pipeline) |
| `training/start_extraction_servers.sh` | Launch vLLM extraction instances |
| `training/build_v4_and_train.sh` | Automated build + train pipeline |

### Modified scripts
| File | Changes |
|---|---|
| `training/convert_all_datasets.py` | Production-matching inbound prompts, coach injection disabled |
| `training/self_play.py` | --no-manager, --role outbound/inbound, production prompt templates |
| `training/eval_phone.py` | Propagated --no-manager, --role flags |
| `training/prepare_sft_dpo.py` | System prompt preservation, real call scoring fix |

### Data assets
| File | Size | Description |
|---|---|---|
| `training/data/dual_role/inbound_raw.jsonl` | ~150MB | 87K inbound conversations with fixed prompts |
| `training/data/dual_role/outbound_inverted.jsonl` | ~130MB | 77K inverted outbound conversations |
| `training/data/dual_role/extracted_goals.jsonl` | ~80MB | 144K extracted goals |
| `training/data/converted_v5/train.jsonl` | ~330MB | Final merged dataset (147K conversations) |
| `training/data/real_call_metadata.json` | ~200KB | 75 annotated real call recordings |

### Checkpoints
| Checkpoint | Size | Description |
|---|---|---|
| `training/checkpoints/30b-sft-1k-cloud/` | 2.4 GB | LoRA adapter, 1K examples |
| `training/checkpoints/30b-sft-30k-cloud/` | 2.5 GB | LoRA adapter, 30K examples |
| `training/checkpoints/30b-sft-150k-cloud/` | 2.4 GB | LoRA adapter, 150K examples |

### New scripts (2026-04-08)
| File | Purpose |
|---|---|
| `training/serve_benchmark.py` | Unsloth-based OpenAI-compatible inference server (slow path) |
| `training/run_benchmarks.py` | Orchestrator: start server per model, run scenarios, score, compare |
| `training/vastai_benchmark.py` | Self-contained Vast.ai benchmark: merge + serve + score + quantize |
| `training/vastai_launch.sh` | Package + launch helper for Vast.ai instances |

### Documentation
| File | Description |
|---|---|
| `docs/training-research-log.md` | Full research log with benchmarks and references |
| `docs/training-session-summary.md` | This document |
| `docs/benchmark-results-2026-04-08.md` | 6-model benchmark comparison with per-category breakdown |

---

## Next Steps Prompt

The following prompt can be given to another agent to continue the work:

```
You are continuing work on the Qwen3-30B-A3B phone agent training pipeline. 
The previous session trained 3 LoRA adapters (1K, 30K, 150K examples) for 
dual-role phone calls (inbound + outbound). The checkpoints are saved locally.

## What exists

### Checkpoints to benchmark
- Base model: Qwen/Qwen3-30B-A3B-Instruct-2507 (serving via docker on GPU 3, port 8031)
- training/checkpoints/30b-sft-1k-cloud/ (LoRA adapter, 1K examples, loss 1.50)
- training/checkpoints/30b-sft-30k-cloud/ (LoRA adapter, 30K examples, loss 0.84)
- training/checkpoints/30b-sft-150k-cloud/ (LoRA adapter, 150K examples, loss 0.63)

All adapters were trained with: Unsloth + bf16 + Transformers v5 fused MoE + LoRA rank 16.
The base model must be loaded with Unsloth (load_in_4bit=False, dtype=bfloat16) to apply 
these adapters, OR served via vLLM with BnB quantization + --enable-lora.

### Infrastructure
- 4x RTX 5090 (32GB each)
  - GPU 0: ASR + TTS (docker)
  - GPU 1: 4B LLM fallback (docker)
  - GPU 2: Free (training/eval)
  - GPU 3: 30B production LLM (docker, port 8031)
- Existing eval framework: training/eval_phone.py (compare mode + regression mode)
- 27 scenarios in training/scenarios/ (7 categories)
- 3 regression tests in training/regression/
- Self-play runner: training/self_play.py (--no-manager, --role outbound)
- Scoring: training/score.py (Sonnet tier-1, Opus tier-2)

### Training data
- training/data/converted_v5/train.jsonl (147,861 conversations, 55% inbound, 45% outbound)
- training/data/converted_v5/val.jsonl (4,330 conversations)
- training/data/real_call_metadata.json (75 annotated real calls, 66 poor quality = DPO gold)

## Tasks to do

### Task 1: Benchmark all 4 models
Run the 27-scenario eval on all 4 models (base, 1K, 30K, 150K). Each model needs
to be served and tested on both inbound and outbound scenarios.

Approach:
1. Serve each model on GPU 2 via vLLM with BnB quantization
2. Run: python -m training.eval_phone compare --model-a-url http://localhost:8031/v1 
   --model-a base --model-b-url http://localhost:PORT/v1 --model-b NAME 
   --scenarios training/scenarios --no-manager --role outbound
3. Also run regression tests: python -m training.eval_phone regression
4. Score with Sonnet
5. Produce comparison table: base vs 1K vs 30K vs 150K

Key metrics: overall score, goal completion, outbound vs inbound performance,
regression test pass/fail.

IMPORTANT: The adapters were trained with Transformers v5 + Unsloth. To serve them,
you may need to: (a) use Unsloth to merge the adapter into the base model, then 
serve the merged model, OR (b) serve via vLLM with --enable-lora. Test both paths.
The local venv has transformers 4.57 pinned — you may need to upgrade or use a 
separate environment.

### Task 2: Deploy the best model
Based on benchmark results, deploy the winning checkpoint to production:
- Update docker-compose.yml OR serve directly via vLLM
- Verify phone calls work (both inbound and outbound)
- Test with real calls if possible

### Task 3: DPO round (if benchmark shows improvement)
If the trained model beats the base:
1. Run self-play with the trained model (270 conversations)
2. Score with Sonnet/Opus
3. Extract DPO pairs from failures (training/prepare_sft_dpo.py)
4. Also use the 66 poor-quality real call recordings for DPO
5. Train DPO on the SFT checkpoint (training/train_30b_dpo.py)

### Task 4: Prompt improvements (quick wins, no training)
Regardless of training results, improve the production prompts:
- Add few-shot examples to OUTBOUND_PROMPT_TEMPLATE (IVR digit response, hold silence)
- Expand stop sequences (add \n\n, more role prefixes)
- Add word-count hard limit (40 words) in orchestrator for phone mode
- Reduce phone llm_max_tokens from 512 to 150

## Key technical notes
- Unsloth is single-GPU only
- Transformers v5 has fused MoE kernels (10-30x faster training) but changes module names
- Standard PEFT LoRA cannot target TF5 fused expert modules — only Unsloth handles this
- GPU driver crashes if 4 vLLM instances run at >90% VRAM — max 2 at 85%
- SFTConfig not TrainingArguments (latter silently ignores packing)
- eval_strategy="no" to avoid OOM during evaluation on 32GB GPUs
- Vast.ai API key saved at ~/.config/vastai/vast_api_key

## Reference docs
- docs/training-research-log.md — full research log with benchmarks
- docs/training-session-summary.md — session summary
- docs/training-blueprint.md — original training strategy
- CLAUDE.md — project conventions and known gotchas
```
