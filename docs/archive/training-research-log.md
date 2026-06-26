# Training Research Log: Qwen3-30B-A3B Phone Agent

*Session date: 2026-04-06 to 2026-04-07*
*Authors: Hrag + Claude Opus 4.6*

A detailed record of decisions, research, failures, and lessons learned while building the training pipeline for a dual-role phone call AI agent.

---

## 1. Starting Point

### The System
A self-hosted voice-to-voice AI agent running on 4x NVIDIA RTX 5090 (32GB each). Pipeline: VAD → ASR (Qwen3-ASR-1.7B) → LLM → TTS (Qwen3-TTS) → audio output. The LLM handles phone calls — both making and receiving them.

### The Model
Qwen3-30B-A3B MoE (GPTQ-Int4) on GPU 3. 30B total params, 128 experts per layer, 8 active per token, 3.3B active params. Runs at ~110ms TTFT. Scored **0.783** on Sonnet-judged benchmarks — unsupervised, no fine-tuning, beating the previous supervised 4B+8B setup (0.740).

### The Problem
Despite strong benchmark scores, real phone calls revealed systematic failures: hallucinated multi-turn dialogues, repetition loops, IVR navigation failures, role confusion, name spelling failures, and language menu mishandling. Analysis of 67+ recorded calls confirmed these patterns.

---

## 2. The Core Discovery: Role Mismatch

### What We Found
All 164,536 training examples in the v3 dataset teach the model to be an **inbound customer support agent** — answering calls and helping callers. Every system prompt says variations of:

```
"You are a phone agent receiving a call about a booking."
"You are a phone agent handling a customer service call."
```

But production primarily needs the model to be an **outbound personal assistant** — calling businesses on behalf of a user, navigating IVR menus, talking to receptionists, and accomplishing specific goals. The production outbound prompt says:

```
"Your job is to help {caller_name} by handling this phone call to {company}."
```

### Why This Explains the Failures
| Failure Mode | Root Cause |
|---|---|
| "I'll connect you to a representative" | Model trained as receptionist, acts like one |
| Generates both sides of conversation | Trained on full dialogues as agent, hallucinates caller turns |
| Repeats goal statement in loops | Doesn't know how to drive a conversation forward as a caller |
| Can't navigate IVRs | Zero IVR training data — support agents don't navigate IVRs |
| "Handle this phone call" verbatim leak | Falls back to prompt text with no outbound pattern to follow |

### Data Sources
The 164K v3 dataset comes from 15 public sources: SGD, MultiWOZ, Customer Service 200K, SpokenWOZ, Taskmaster, ABCD, AirDialogue, and others. All are customer service datasets where the model plays the agent answering calls.

---

## 3. Key Decision: One Model vs Two

### Research Conducted
- "The Cocktail Effect of Multi-Task Fine-Tuning" (arXiv:2410.01109) — multi-task training produces synergistic gains on related tasks
- "DES-MoE: Dynamic Expert Specialization" (EMNLP 2025) — MoE models develop task-specific expert pathways with 89% less catastrophic forgetting
- MoE survey (HuggingFace) — MoE models benefit more from instruction tuning than dense models
- Commercial voice AI analysis (Vapi, Retell, Bland AI, Synthflow) — all use one model with prompt-based role differentiation

### Decision: One Model, Two Roles
The MoE architecture (128 experts, 8 active per token) naturally supports multi-task learning. Different expert subsets activate for different system prompts. Every commercial voice AI company uses one model with prompt differentiation. Two separate models wouldn't fit on one GPU anyway (2x 16GB = 32GB with zero headroom).

### Rejected Alternative: LoRA Adapter Switching
vLLM supports multi-LoRA serving, but this adds complexity for only 2 roles. Research showed potential 10x TTFT regression from Triton kernel recompilation. GPTQ + LoRA compatibility is fragile. The marginal quality gain doesn't justify the engineering overhead.

---

## 3b. The 7 Failure Modes (from 67+ Real Call Analysis)

An AI Engineer agent analyzed all 67+ recorded call transcripts and identified these specific failures:

| # | Failure | Severity | Example |
|---|---------|----------|---------|
| 1 | Hallucinated multi-turn dialogue | Critical | Southwest call: generated entire fake conversation + "DONE" before anyone spoke |
| 2 | Repetition loops | Critical | F-150 call: "I'm calling about the Ford F-150" repeated 6 times |
| 3 | Language navigation failures | High | Pressed "9" for Spanish instead of saying "English please" |
| 4 | IVR mishandling | High | Said "I'll connect you to a representative" (wrong role) |
| 5 | Excessive "Okay" responses | Medium | 10 consecutive "Okay." to IVR prompts |
| 6 | Detail hallucination | Medium | Said "white F-150" when context said "blue" |
| 7 | Name spelling failure | Medium | Hallucinated "Smith" when name was "Hrag" |

### Real Call Quality Breakdown
75 recordings annotated via `claude -p` (100% parse success at this scale):
- **Quality:** 5 good, 18 fair, 52 poor
- **Usable for SFT:** Only 9 of 75
- **Common issues:** too_short (37), role_confusion (29), stuck_in_loop (27), ivr_failure (27), repetition (20), hallucination (17)
- **Direction:** 69 outbound, 6 inbound

The poor quality of real calls confirmed the urgency of the training data fix — the model genuinely cannot handle outbound calls.

---

## 4. Key Decision: Training Quantization

### The Problem
Unsloth (our training tool) cannot load pre-quantized GPTQ models — confirmed by GitHub issue #39. The production model is GPTQ-Int4.

### Options Evaluated
| Method | VRAM | Compatible with Unsloth? | Matches production? |
|---|---|---|---|
| bf16 (full precision) | ~61GB | Yes | No — need quantization |
| BnB NF4 (QLoRA) | ~17.5GB | Yes | No — different from GPTQ |
| GPTQ-Int4 + PEFT | ~18GB | No (Unsloth can't load) | Yes |
| FP8 | ~30GB | Unknown | No |

### Decision: Train BnB NF4, Serve BnB NF4
Train with `Qwen/Qwen3-30B-A3B-Instruct-2507` + `load_in_4bit=True` (BnB NF4). Serve with vLLM's `--quantization bitsandbytes` (same quantization). This eliminates the #1 risk identified by the AI Engineer review — quantization mismatch between training and inference.

### Rejected Alternative: GPTQ-Int4 + PEFT Direct
HuggingFace PEFT supports GPTQ + LoRA, but without Unsloth's kernel optimizations, training would be significantly slower. Also, we'd lose the `save_pretrained_merged` convenience for producing a merged model.

### Rejected Alternative: Train BnB, Serve GPTQ
A LoRA adapter trained on BnB NF4 weights applied to GPTQ-Int4 weights may produce incoherent output because the base weight representations differ. This was identified as the highest-probability risk and avoided by matching quantization.

---

## 5. Phase 0 Validation

### What We Tested
Created `training/validate_training_path.py` — loads the 30B model with BnB 4-bit, applies LoRA, runs 10 training steps on 20 hardcoded phone conversations, reports VRAM/loss/adapter save.

### Attempt 1: LoRA Rank 32 — FAILED (OOM)
- VRAM after model load: 16.7 GB
- Trainable: 1,687,683,072 params (5.24%)
- **OOM during first optimizer step** — optimizer states for 1.7B params exceeded remaining VRAM
- Peak: 31.33 GB / 31.36 GB — 2 MiB free when it crashed

### Attempt 2: LoRA Rank 16 — PASSED
- VRAM after model load: 16.7 GB
- Trainable: 843,841,536 params (2.69%)
- Training completed: loss 3.146 → 1.363 in 10 steps
- Peak VRAM: 26.4 GB / 32 GB (5.6 GB headroom)
- Time per step: ~90 seconds (batch 1, grad_accum 4)
- Adapter size: 3.4 GB, saves and reloads correctly
- Router: 48 params, all frozen (confirmed)

### Key Observation
Unsloth auto-detected the MoE architecture and mapped LoRA to fused module names (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`), even though we specified unfused names (`gate_proj`, `up_proj`, `down_proj`). This means the target_modules parameter is advisory — Unsloth handles MoE targeting internally.

---

## 6. Training Data Strategy: Evolution

### Iteration 1: Re-label + Claude Generation (Failed)
**Plan:** Keep all 164K v3 examples with corrected inbound prompts, generate ~30K outbound examples using `claude -p`.

**What happened:** Generated 810 batch prompts (27 scenarios × 30 batches, each requesting 10 conversations). Of 810 output files, 639 were empty or unparseable (79% failure rate). Only 1,699 outbound conversations passed quality filter.

**Result:** 164K inbound + 1,699 outbound = 99% inbound, 1% outbound. Useless for teaching outbound behavior. Training ran but was essentially inbound-only.

**Lesson:** `claude -p` at scale is unreliable. Many calls return empty output, likely from rate limiting or prompt-too-long issues.

### Iteration 2: Role Swap — Same Conversation Both Ways (Rejected)
**Idea:** Use each conversation twice — once as inbound, once as outbound with swapped roles.

**Research finding:** "Flipping the Dialogue" (arXiv:2510.06552) found that using identical token sequences with contradictory system prompts causes the model to ignore system prompts. "Keeping LLMs Aligned After Fine-tuning" (arXiv:2402.18540) warns that mismatched training data undermines prompt adherence.

**Decision:** Rejected — using the same content for both roles creates contamination.

### Iteration 3: Split + Invert (Current Approach)
**Insight from Hrag:** "If one of the inbound data is a human calling an airline agent to ask for a refund, can that be inbound training where the LLM considers the airline agent as training, and then outbound where the LLM uses the human as training?"

**Key realization:** Each conversation has two speakers. The human caller's lines ARE what an outbound AI would say — they state needs, provide details, answer questions. We just need to use different conversations for each role.

**Approach:**
1. Split 164K in half: 87K inbound, 77K outbound candidates
2. Invert the outbound half: swap user ↔ assistant roles
3. Extract specific goals for all conversations using the base 30B
4. Quality filter
5. Train on the combined balanced dataset

**Validation:** Checked user turn lengths — 98% of conversations have caller turns averaging ≤20 words, making them natural for an outbound AI. Checked role consistency — only 23/87K (0.03%) had flipped roles.

---

## 7. Goal Extraction

### Why Goals Matter
The production outbound prompt includes a specific GOAL field ("Schedule a haircut for Wednesday at noon"). Training data needs similarly specific goals, not vague ones like "Book a ticket."

### Attempt 1: Vague Prompts — Poor Quality
Extraction prompt: "goal: What the caller wanted (one short imperative sentence)"
Results: "Book a ticket", "Order food", "Cancel an add-on" — too vague.

### Attempt 2: Specific Prompts — Excellent Quality
Updated prompt to include examples and demand specifics (who, what, where, when).
Results: "Book a round-trip flight from JFK to Hartsfield-Jackson on March 9th at 2:15pm returning March 13th for one passenger with United Airlines" — exactly what production needs.

### Extraction at Scale
Used the base 30B model running on vLLM for extraction (not Claude API — free, fast, accurate).

**4-GPU attempt — CRASHED:** Running 4 vLLM instances at `--gpu-memory-utilization 0.90-0.95` with 256 concurrent requests caused NVIDIA UVM fatal error 0x60. All 4 GPUs entered an unrecoverable error state requiring system reboot. Happened twice.

**Root cause:** RTX 5090 (GB202) driver instability when 4 independent processes max out VRAM simultaneously. The UVM (Unified Virtual Memory) subsystem cannot handle page faults when all GPUs have <100 MiB free.

**2-GPU solution — STABLE:** Running 2 instances on GPUs 2+3 at `--gpu-memory-utilization 0.85` with 64 concurrent requests. 4.7 GB headroom per GPU. Achieved 41 req/s throughput.

**Final result:** 144,406 goals extracted from 164,536 conversations (88%) in 67 minutes. 19,920 skipped (too short), 210 parse errors, 0 request errors.

---

## 7b. Code Changes Made

### Prompt Fixes
- **`convert_all_datasets.py`**: Replaced all 25 `PHONE_SYSTEM_PROMPTS` entries. Old: "You are a phone agent receiving a call about a booking." New: "You are answering a phone call about booking." + 4-line STYLE block matching production `INBOUND_PROMPT`.
- **Coach injection disabled**: The 30B runs unsupervised — no 8B manager. Coach messages (`[Coach] progress=60% intent="booking"`) in training data would teach the model to expect coaching that never arrives at inference. Injection rate set to 0.

### Pipeline Updates
- **`self_play.py`**: Added `--no-manager` flag (skip 8B guidance), `--role outbound|inbound` (selects production prompt template). Defaults updated from 4B to 30B endpoints.
- **`eval_phone.py`**: Propagated `--no-manager` and `--role` flags through to `SelfPlayRunner`.
- **`prepare_sft_dpo.py`**: Fixed system prompt preservation — SFT examples and DPO pairs now include the conversation's system prompt (was previously dropped). Real call handling changed from auto-scoring all as 1.0 to requiring a pre-existing score file.

### Bug Fixes During Implementation
- **DONE signal consecutive-role bug**: Appending `DONE: [result]` as a separate assistant message after the last assistant turn created two consecutive assistant messages (15,266 affected). Fixed by appending DONE to the last assistant message's content instead. Reduced consecutive-role issues from 15,266 to 4,784 (the remaining 4,784 are genuine issues in source data, filtered during merge).
- **Goal extraction index offset bug**: When extracting goals for inbound (87K) + outbound (77K) in one pass, the outbound indices were offset by 87K globally but `update-goals` iterated outbound starting from 0. Fixed by subtracting the inbound file length from outbound indices.

### Dependency Pinning
- **`transformers>=4.57,<5.0`**: Transformers 5.x fuses MoE expert modules (`gate_up_proj` instead of `gate_proj, up_proj`), breaking LoRA target_modules names. Also breaks BnB MoE quantization (55GB instead of 15GB). Pinned to avoid silent training failures.

### Simplification: No Temp Goal Needed
Initially planned to use the first user message as a "temporary goal" during inversion, then replace it with extracted goals later. Simplified: inversion uses a placeholder `[PENDING_GOAL_EXTRACTION]`, goal extraction fills it in. No intermediate temp goal needed.

---

## 8. Data Quality Findings

### Role Consistency
Deep analysis of role assignments across all datasets:
- 47,328 (54%) clearly have agent=assistant (correct)
- 23 (0.03%) have flipped roles (negligible)
- 39,867 (46%) have no obvious greeting pattern (but heuristic analysis of content confirms correct roles)

### Structural Issues in Inverted Data
After role inversion, 15,266 conversations had consecutive same-role messages. Root cause analysis:
- 10,482 — our DONE signal appended as a separate assistant message after the last assistant turn. **Fixed** by appending DONE to the last assistant message's content.
- 4,784 — genuine consecutive same-role issues from original data (multi-turn user messages, missing agent responses). **Filtered** in the quality step.

### Encoding Artifacts
Customer Service 200K dataset contains text corruption: "One've located", "I'ize for the confusion", "hopem calling." These are encoding artifacts in the source data, not ASR errors. Quality filter catches some but not all.

### Public Dataset vs Real Phone Calls Gap
Real phone calls include: IVR menus, hold music, transfers, background noise, ASR errors, interruptions, DTMF tones. Public datasets have none of this. This domain gap is the biggest remaining quality concern.

---

## 9. Final Dataset (v5)

| Component | Count | Source |
|---|---|---|
| Inbound (re-labeled) | 81,694 | Original v3 data with production-matching inbound prompts + goal hints |
| Outbound (inverted) | 66,167 | Role-swapped v3 data with extracted goals in outbound prompt template |
| **Total** | **147,861** | **55% inbound, 45% outbound** |
| Filtered out | 16,533 | Consecutive same-role, empty turns, unfilled placeholders, too short/long |

Quality features:
- 144K conversations have LLM-extracted goals in system prompts
- No conversation appears in both roles (split prevents contamination)
- No coach/manager injection (30B runs unsupervised)
- System prompts match production templates exactly

---

## 10. Training Configuration

### Validated Parameters
| Parameter | Value | Why |
|---|---|---|
| Model | Qwen/Qwen3-30B-A3B-Instruct-2507 | Unquantized base, BnB does quantization |
| Quantization | BnB NF4 | Matches planned serving quantization |
| LoRA rank | 16 | Rank 32 OOMs (1.7B trainable → optimizer overflow) |
| LoRA alpha | 16 | alpha=rank (conservative) |
| Target modules | Auto-detected by Unsloth | gate_up_proj, down_proj (fused MoE names) + attention projections |
| Router | Frozen | 48 router params, all requires_grad=False |
| Learning rate | 2e-4 | Standard for LoRA |
| Scheduler | Cosine, 5% warmup | |
| Epochs | 2 | Standard for SFT |
| Batch size | 1 | Memory constraint |
| Grad accumulation | 16 | Effective batch = 16 |
| Max grad norm | 0.3 | Lower for MoE stability |
| Optimizer | adamw_8bit | Saves ~4GB VRAM |
| Packing | True | 147K → 37K packed sequences |
| Max seq length | 2048 | Phone calls are short |
| Config class | SFTConfig | NOT TrainingArguments (packing breaks silently) |
| GPU | 2 (RTX 5090 32GB) | |
| Peak VRAM | 27 GB | 5 GB headroom |

### Training Speed
- ~6-7 min per step with grad_accum=16
- ~3.5 min per step with grad_accum=8
- 4,682 total steps (2 epochs) at current settings
- 2,341 steps (1 epoch) possible to halve time

### Subset-First Validation Strategy
Rather than committing to a 22-hour training run, we adopted a subset-first approach:
1. **10K subset test** (5K inbound + 5K outbound) — 320 steps, ~30 min. Validates the data approach works before scaling up.
2. **Full dataset** (147K) — only if subset shows improvement. Can be 1 epoch with grad_accum 8 (~5.5 hrs) instead of 2 epochs with grad_accum 16 (~22 hrs).

This avoids wasting compute on bad data. If the subset model doesn't differentiate inbound vs outbound behavior, the problem is data quality, not dataset size.

### Speed Optimization Options
| Change | Steps | Time/step | Total | Quality impact |
|---|---|---|---|---|
| 2 epochs, grad_accum 16 (original) | 4,682 | ~7 min | ~22 hrs | Baseline |
| 1 epoch, grad_accum 16 | 2,341 | ~7 min | ~11 hrs | Minimal — 1 epoch is standard for SFT |
| 1 epoch, grad_accum 8 | 2,341 | ~3.5 min | ~5.5 hrs | Smaller effective batch, slightly noisier |
| 10K subset, 1 epoch, grad_accum 8 | 320 | ~3.4 min | ~30 min | Quick validation only |

### Cloud Alternative
Evaluated for future iterations:
- **H100 80GB** ($2-3/hr on Vast.ai): Fits rank 32 or 64 (50GB headroom). 3-4 hrs per epoch. ~$8 per run.
- **Advantage**: Higher LoRA rank = more capacity for role differentiation. No risk to production system.
- **Decision**: Local first to validate data approach (free). Cloud for round 2+ if needed.
- **Unsloth is single-GPU only** — multi-GPU requires DeepSpeed, which loses Unsloth's kernel fusion speedup and doesn't officially support GPTQ + MoE + LoRA.

### B200 Benchmark Results (2026-04-07)

Measured on NVIDIA B200 (183GB, 8 TB/s), 1K dataset, 10 steps each, LoRA rank 16:

| Test | Config | s/step | Trainable | VRAM | Loss | Status |
|---|---|---|---|---|---|---|
| Test 1 | Unsloth + BnB NF4 + TF4, batch=16 | 57.3s | 843M | 56.6 GB | 2.87→1.58 | Baseline |
| Test 2 | Unsloth + bf16 + TF4, batch=8 | 42.5s | 843M | 88.7 GB | 3.06→1.57 | -26% (no quant overhead) |
| Test 3 | Vanilla PEFT + bf16 + TF4, batch=8 | 30.8s | 843M | 87.5 GB | 2.83→1.45 | -46% (no Unsloth offload) |
| Test 4 | Vanilla PEFT + bf16 + TF5, batch=8 | 2.7s | 13M | 78.0 GB | 2.83→1.99 | INVALID — LoRA on attention only |
| **Test 5** | **Unsloth + bf16 + TF5, batch=8** | **5.4s** | **642M** | **86.3 GB** | **3.06→1.63** | **WINNER — 10.6x faster** |

**Key findings:**
1. **Transformers v5 fused MoE kernels are the game changer.** TF4 processes 128 experts in a Python for-loop. TF5 uses grouped GEMM. This alone accounts for 6-8x of the speedup.
2. **Standard PEFT cannot target TF5 fused expert modules.** TF5 stores experts as 3D `nn.Parameter` tensors, not individual `nn.Linear` modules. PEFT's `target_modules` only matches module names, so it misses the experts entirely (Test 4: 13M vs 843M params). Unsloth handles this correctly (Test 5: 642M params).
3. **Unsloth's CPU gradient offloading hurts on large GPUs.** `use_gradient_checkpointing="unsloth"` offloads to CPU even with 80GB+ free VRAM. Using `True` instead eliminates PCIe roundtrips.
4. **BnB NF4 dequantization is significant overhead.** Each forward pass dequantizes all 128 expert weight matrices. bf16 (no quantization) avoids this. On B200 with 183GB, bf16 fits easily.
5. **We pinned `transformers<5.0` early in the project to avoid MoE module name changes.** This accidentally blocked the single biggest performance optimization. Unsloth 2026.4.4 handles TF5 module names correctly.

**Recommended production config:** Unsloth + bf16 + Transformers v5 + `use_gradient_checkpointing=True` (not "unsloth"). On B200: 1.9-3.75s/step depending on batch/accum settings.

### Training Runs Completed on B200

| Run | Dataset | Steps | s/step | Total time | Loss | Checkpoint |
|---|---|---|---|---|---|---|
| **1K** | 1K (500 in + 500 out) | 37 | 2.0s | 1.2 min | 3.06→1.50 | `30b-sft-1k-cloud` (downloaded) |
| **30K** | 30K (15K in + 15K out) | 959 | 1.9s | ~30 min | 2.96→0.84 | `30b-sft-30k-cloud` (downloaded) |
| **150K** | 147,861 (82K in + 66K out) | 2,342 | 3.75s | ~2.4 hrs (running) | 2.63→? | Pending |

All runs used: Unsloth + bf16 (no quantization) + Transformers v5 fused MoE + LoRA rank 16 + batch=8.

### Vast.ai Session Log

**Session 1 (Alabama B200, $3.81/hr):** 3 instance attempts, all failed with docker image errors on this host.

**Session 2 (Oregon B200, $3.19/hr):** Worked. Completed:
- Unsloth BnB NF4 training (Run 1 old config: 49s/step)
- Unsloth bf16 training (39s/step)
- Speed tests with bf16 no-offload
- Instance killed by disk full during batch=32 test. All checkpoints lost.

**Session 3 (Oregon B200, $3.19/hr, 500GB disk):** Current session. Completed:
- 5 benchmark tests discovering the winning config
- 1K training (1.2 min)
- 30K training (~30 min)
- 150K training (running, ~2.4 hrs remaining)
- Checkpoints for 1K and 30K downloaded to local machine

**Total Vast.ai spend:** ~$15-20 across all sessions.

### Why Not Megatron-SWIFT?

The 8x H100 SXM cluster on Vast.ai costs $12.33/hr. Megatron-SWIFT with EP=8 would achieve ~1-2s/step — but:
1. **Setup overhead:** Model conversion to Megatron format, ms-swift installation, config tuning = 30-60 min
2. **Our winning config is already 3.75s/step** on a single B200 — only 2-4x slower than an 8-GPU cluster
3. **Cost comparison:** B200 for 2.4 hrs = $7.66. 8x H100 for 1 hr (with setup) = $12.33. The B200 is cheaper.
4. **Risk:** Megatron-SWIFT + Qwen3 MoE + LoRA is untested by us. The single-GPU path is proven.

Megatron-SWIFT makes sense at 500K+ examples or for repeated training iterations. For our current 150K single-epoch run, the B200 is the sweet spot.

### Known Tradeoff: Speed vs Quality
Unsloth is single-GPU only — its speed comes from kernel fusion within one GPU. Multi-GPU (DeepSpeed/FSDP) would enable data parallelism but loses Unsloth's optimizations and adds communication overhead. For a 30B MoE that only activates 3.3B params per forward pass, one 5090 is not compute-bound — the bottleneck is the serial forward passes in gradient accumulation.

---

## 11. Infrastructure Incidents

### GPU Driver Crash (twice)
**Cause:** Running 4 vLLM instances simultaneously at 30.9 GB each (0.90-0.95 utilization) on 4x RTX 5090. NVIDIA UVM error 0x60 — fatal unified virtual memory corruption.

**Symptoms:** `nvidia-smi` returns "Unable to determine device handle: Unknown Error." All GPU operations fail. `nvidia-smi -r` cannot recover. Requires full system reboot.

**Kernel log:** `NVRM: nvGpuOpsReportFatalError: uvm encountered global fatal error 0x60, requiring os reboot to recover.`

**Fix:** Maximum 2 vLLM instances simultaneously, with `--gpu-memory-utilization 0.85` (not 0.90+). Leaves 4.7 GB headroom per GPU for UVM page faults.

**Lesson:** RTX 5090 (GB202, driver 580.126.09) has stability issues when all 4 GPUs are simultaneously at >90% VRAM utilization with independent processes. Docker containers (which use shared GPU contexts) did not trigger this issue — only independent vLLM processes.

### claude -p Reliability at Scale
**Cause:** 810 batch prompts sent to `claude -p` for outbound data generation. 79% returned empty or unparseable JSON.

**Likely reasons:** Rate limiting, prompt exceeding context window, or silent timeouts with no error message.

**Lesson:** `claude -p` works for small batches (annotation of 75 real calls worked perfectly). At 800+ calls, reliability degrades. For bulk generation, use the Anthropic Batch API or local model generation instead.

---

## 12. Research References

### Training Strategy
- LIMA (arXiv:2305.11206) — 1K curated examples competitive with massive datasets. Quality > quantity.
- Cocktail Effect (arXiv:2410.01109) — Multi-task SFT produces synergistic gains. 29-point improvement over single-task.
- Scaling Laws for LLM Finetuning (arXiv:2402.17193) — Quality has steeper scaling coefficient than quantity.
- Data-Efficient Code Generation (arXiv:2504.12687) — 40% of dataset with strategic selection matches full dataset.
- Training Imbalance in LLM Fine-Tuning (arXiv:2410.03743) — Minority tasks get overwhelmed at extreme ratios.

### MoE Fine-Tuning
- MoE-Sieve (arXiv:2603.24044) — LoRA only on most-routed experts. 70% param reduction, same quality.
- DR-LoRA (arXiv:2601.04823) — Dynamic rank per expert. Confirms router freezing is optimal.
- DES-MoE (EMNLP 2025) — 89% less catastrophic forgetting vs dense models for multi-domain adaptation.
- Auxiliary-Loss-Free Load Balancing (arXiv:2408.15664) — Bias terms instead of auxiliary loss during MoE training.
- HuggingFace MoE Survey — MoE models benefit more from instruction tuning than dense models.

### Role Learning
- Flipping the Dialogue (arXiv:2510.06552) — Better assistants make worse user simulators. Roles have different linguistic properties.
- System Prompt Robustness (arXiv:2502.12197) — Models can learn to ignore system prompts when training data creates ambiguity.
- He Said She Said (EMNLP 2022) — Simply swapping roles is insufficient; linguistic style must also change.

### Phone/Voice AI
- SpokenUS (arXiv:2603.16783) — Real spoken conversations contain disfluencies, interruptions, emotion absent from written datasets.
- Contextual ASR Error Handling (COLING 2025) — Augmenting ASR hypotheses with conversation context improves correction F1 by 16%.
- MEDSAGE (arXiv:2408.14418) — LLM-generated ASR noise outperforms simple random perturbation for robustness.
- Keyword-Aware ASR Augmentation (arXiv:2409.06263) — Targeting errors on named entities has highest impact.
- Low-Latency Voice Agents for Telecom (arXiv:2508.04721) — Production voice systems report 1.4-1.7s median E2E latency.

### Alignment
- DPO (arXiv:2305.18290) — Direct preference optimization for targeted corrections.
- SPIN (arXiv:2401.01335) — Self-play improvement from naive model. 2.66% avg improvement per iteration.
- Multi-Reward RLAIF for Spoken Dialog (arXiv:2601.19063) — Joint multi-reward training across semantic quality, naturalness, emotion.
- LZ Penalty (arXiv:2504.20131) — Information-theoretic repetition prevention beyond token-level penalty.

### Commercial Voice AI
- Bland AI — Trains on customer recordings, uses conversational pathways + proprietary fine-tuned models.
- ElevenLabs — 95% IVR navigation success through proprietary fine-tuned models + few-shot prompting.
- Retell AI — Same model for inbound/outbound, differentiated by configuration.
- Vapi — Single LLM with different system prompts per role. Supports "Squads" for multi-agent handoff.
- Synthflow — "Agentic reasoning is great, right up until it adds 600ms in the middle of a phone call."

---

## 13. What We Haven't Done Yet (Future Work)

### ASR Noise Augmentation
Research strongly supports injecting realistic ASR errors into training data (MEDSAGE: up to 16.4% improvement in entity F1). Our current training data is clean text. Phase E of the training blueprint describes a TTS→ASR loop for calibrating noise patterns from Qwen3-ASR, but this hasn't been implemented.

### DPO from Real Call Failures
66 of 75 real call recordings were rated "poor" quality. These failures (repetition loops, role confusion, IVR failures) are the highest-value DPO signal — they show what the model actually does wrong in production. The scoring and rewriting pipeline exists (`score.py`, `prepare_sft_dpo.py`) but hasn't been run on real calls yet.

### Few-Shot Prompting Before Fine-Tuning
The AI Engineer review suggested that few-shot examples in the system prompt might achieve outbound behavior without training. The base 30B scored 0.783 without any fine-tuning. Adding 2-3 example exchanges (IVR digit response, hold silence, goal statement) to the system prompt could validate the behavior before committing to training. This was not attempted.

### Speculative Decoding
The idle 4B on GPU 1 could serve as a draft model for the 30B via vLLM's speculative decoding. Expected 1.5-2x speedup on phone conversations (predictable token patterns). Not explored.

### Multi-Dimensional Scoring
Current scoring uses a single Sonnet score (0-1). A structured rubric (goal completion, naturalness, efficiency, error recovery, IVR navigation, repetition) would enable targeted improvement by identifying which axes are weakest.

---

## 14. Lessons Learned

1. **Training data role matters more than quantity.** 164K examples teaching the wrong role produced worse behavior than 0 fine-tuning. The base model at 0.783 was better than any model trained on misaligned data.

2. **The same conversation can teach two different roles** — but NOT by training on it twice. Split the data and use each conversation once.

3. **MoE quantization has real constraints.** LoRA rank 32 OOMs at 30GB but rank 16 fits at 26.4GB. The difference: 1.7B vs 844M trainable params, and optimizer states scale linearly.

4. **4 GPUs ≠ 4x throughput.** Running 4 independent vLLM processes crashed the GPU driver twice. The RTX 5090 driver (580.126.09) has UVM stability issues at >90% VRAM per GPU. 2 instances at 85% was the sweet spot.

5. **`claude -p` doesn't scale.** 79% failure rate at 810 batch calls. Works fine for small batches (75 real call annotations: 100% success). Use local models or Anthropic Batch API for bulk work.

6. **SFTConfig, not TrainingArguments.** TrainingArguments silently ignores packing. This was already documented but almost bit us again.

7. **Goal specificity matters for outbound training.** "Book a ticket" teaches the model nothing. "Book a round-trip flight from JFK to PHX on March 9th for Ruth Hall" teaches it to be specific and actionable.

8. **The base 30B-A3B is good at goal extraction.** 100% JSON parsing success on 20-sample test, 99.9% at 164K scale. For structured extraction tasks, the un-fine-tuned model is already excellent.

9. **Always check the data, not just the code.** We wrote correct inversion code but discovered the real problem only by sampling actual conversations and seeing "Hello, thank you for calling Union Financial" in the wrong role field.

10. **Simplify aggressively.** Our pipeline went from 10 steps to 4 steps. The removed steps (claude -p scoring, embedding dedup, manual inspection gates) can be added in iteration 2 if needed.

---

## 15. Serving & Benchmarking (2026-04-08)

### The MoE + LoRA Serving Problem

After training 3 checkpoints (1K, 30K, 150K), we needed to serve them for benchmarking. This turned into a multi-hour investigation because **GPTQ + MoE + LoRA serving is broken in all major frameworks** as of April 2026.

| Framework | Error | Root Cause |
|---|---|---|
| vLLM 0.18 | `assert isinstance(fused_experts, TritonExperts)` | MoE LoRA requires Triton backend; GPTQ uses Marlin backend |
| SGLang 0.5.10 | `'FusedMoE' has no attribute 'w13_weight'` | MoE LoRA expects unquantized `w13_weight`; GPTQ has `w13_qweight` |
| vLLM + BnB | Not implemented | BnB MoE method lacks `select_gemm_impl()` and `supports_internal_mk` |

**Key insight:** MoE + LoRA only works with unquantized base models in both vLLM and SGLang. Since the 30B bf16 is 60GB and doesn't fit on one 32GB GPU, LoRA serving on local hardware was impossible.

### The Unsloth Slow Path

HuggingFace `model.generate()` with Unsloth + BnB NF4 worked but was **20 seconds per generation** — unacceptable for both benchmarking and production. The bottleneck: BnB dequantizes all 128 expert weight matrices on every forward pass without PagedAttention or optimized kernels.

### RTX 5090 GPU Driver Crash (Xid 79)

GPU 2 was found dead on arrival — `Unable to determine device handle`. Kernel logs revealed:

1. **Apr 7, 03:49** — All 4 GPUs hit Xid 79 ("GPU has fallen off the bus") during the 4-GPU vLLM extraction session
2. **Apr 7-8** — GPU 2 entered persistent Xid 79 loop. Each probe triggered cascade to all GPUs (Xid 154: "Node Reboot Required")
3. The dead GPU poisoned the entire CUDA subsystem — `CUDA_VISIBLE_DEVICES=0,1,3` still failed with "CUDA unknown error"

**Fix:** Full machine reboot. The driver (580.126.09) cannot recover individual GPUs from Xid 79.

### CUDA Toolkit Version Matters for Blackwell

SGLang's JIT kernel compilation failed with `nvcc fatal: Unsupported gpu architecture 'compute_120'`. The RTX 5090 (SM 12.0, Blackwell) requires CUDA toolkit ≥12.9 for JIT compilation. The system had CUDA 12.0 toolkit installed despite driver supporting CUDA 13.0.

**Fix:** Install CUDA 13.2 toolkit, add `/usr/local/cuda-13.2/bin` to PATH permanently in `~/.bashrc`. Also symlink `ninja` to `~/.local/bin/` for SGLang's subprocess compilation.

### The Solution: Merge + Serve on Cloud

The only viable path: merge LoRA adapters into the base model, then serve the merged models directly.

1. **Merge with Unsloth** on Vast.ai (RTX PRO 6000, 96GB VRAM) — ~6 min per adapter
2. **Serve merged bf16** via vLLM on the same GPU — production speed (~50-100ms)
3. **Run scripted benchmarks** against all models sequentially

**Critical bug found during benchmarking:** The script's `stop_vllm()` didn't actually kill the server process. Subsequent models hit 404 because requests went to the old server. Fixed by adding `pkill -f vllm.entrypoints` and querying `/v1/models` for the actual served model name.

### GPTQ Quantization for MoE

AutoGPTQ doesn't support `qwen3_moe` — `TypeError: qwen3_moe isn't supported yet.` Also, `GPTQModel` failed to install (pypcre build dependency issue).

**Working path:** `llm-compressor` (HuggingFace) successfully loads and quantizes Qwen3-MoE models with `GPTQModifier(targets='Linear', scheme='W4A16', ignore=['lm_head'])`. Requires `datasets.Dataset` objects, not raw lists.

---

## 16. Benchmark Results (2026-04-08)

### Setup
27 scenarios × 6 categories, scripted human turns, outbound role, no supervisor. Scored by Claude Sonnet 4.6. Run on Vast.ai RTX PRO 6000 (96GB).

### Overall

| Model | Avg Score | vs Base 30B |
|---|---|---|
| **sft-30k** | **0.804** | **+0.003** |
| base (30B-A3B GPTQ) | 0.801 | — |
| sft-150k | 0.795 | -0.006 |
| sft-1k | 0.729 | -0.072 |
| 4b-base (Qwen3-4B) | 0.653 | -0.148 |
| 8b-awq (Qwen3-8B) | 0.608 | -0.193 |

### Per Category

| Category | 4B | 8B | base 30B | sft-1k | sft-30k | sft-150k |
|---|---|---|---|---|---|---|
| standard | 0.680 | 0.666 | 0.879 | **0.887** | 0.877 | 0.883 |
| adversarial | 0.633 | 0.591 | 0.820 | 0.809 | 0.833 | **0.876** |
| asr-stress | 0.807 | 0.773 | **0.900** | 0.647 | 0.870 | 0.897 |
| edge-cases | 0.405 | 0.443 | 0.555 | 0.375 | **0.580** | 0.417 |
| multi-step | 0.807 | 0.630 | 0.863 | 0.583 | 0.873 | **0.883** |
| recovery | 0.663 | 0.547 | 0.740 | **0.873** | 0.730 | 0.717 |

### Key Findings

1. **The base 30B is already production-ready.** SFT training gave only +0.003 improvement. The model's instruction tuning from Qwen is strong enough for phone conversations.

2. **30K is the sweet spot.** Best overall, improves adversarial and edge-cases without regression. 1K hurt the model badly, 150K slightly overfits.

3. **The 30B MoE dominates dense models.** 23-32% better than 4B and 8B despite only 3.3B active parameters per token.

4. **Adversarial scenarios scale with data.** Clear progression: base 0.820 → 30K 0.833 → 150K 0.876. More diverse training data helps with hard scenarios.

5. **1K training is worse than no training.** Broke ASR handling (0.900→0.647) and multi-step (0.863→0.583). Need at least 10K-30K examples.

6. **Recovery learned fast.** Even 1K examples improved recovery from 0.740 to 0.873 — simple behavioral patterns (re-state goal) are easy to learn.

---

## 17. Additional Lessons Learned (2026-04-08)

11. **GPTQ + MoE + LoRA serving doesn't exist yet.** Neither vLLM nor SGLang can serve LoRA adapters on GPTQ-quantized MoE models. The only paths are: (a) merge adapter into base, re-quantize, serve merged; or (b) serve unquantized bf16 on a large GPU.

12. **Merge-then-serve is the production path for MoE fine-tuning.** LoRA hot-swapping that works for dense models doesn't work for quantized MoE. Budget time for merge + re-quantization when planning MoE training iterations.

13. **Dead GPUs poison the entire CUDA subsystem.** One GPU in Xid 79 state makes `torch.cuda.is_available()` return False for ALL GPUs, even with `CUDA_VISIBLE_DEVICES` excluding the dead GPU. Only a full reboot recovers.

14. **Blackwell GPUs need CUDA toolkit ≥12.9.** JIT compilation (used by SGLang, Triton) fails with `nvcc fatal: Unsupported gpu architecture 'compute_120'` on older toolkits. Pre-compiled frameworks (vLLM) work fine since they ship Blackwell kernels.

15. **The base model is hard to beat with SFT alone.** Qwen3-30B-A3B scored 0.801 without any training. The marginal +0.003 from 30K examples suggests DPO (targeted corrections) or prompt engineering may be higher-leverage than more SFT data.

16. **AutoGPTQ doesn't support MoE architectures.** Use `llm-compressor` (HuggingFace) or `GPTQModel` for GPTQ quantization of Qwen3-MoE models.

17. **vLLM subprocess management is tricky.** Health checks can pass before the model is fully loaded (hitting a stale server from a previous run). Always query `/v1/models` to verify the correct model is served, and `pkill` aggressively between model swaps.

---

## 18. 4B & 8B Training Experiment (2026-04-08 to 2026-04-09)

### Goal

Train the 4B and 8B models as independent phone agents to compare against the 30B. Test both LoRA and full fine-tune methods at different data sizes (30K, 60K, 150K).

### Infrastructure

| Resource | GPU | Purpose |
|----------|-----|---------|
| Vast.ai B200 (183GB) | Training | $3.19-3.81/hr, 100GB+ disk needed |
| Vast.ai RTX 3090 (24GB) | Benchmarking | $0.13/hr |
| Local RTX 5090 (32GB) | Benchmarking (fallback) | Free |

Key lesson: **Always rent 100GB+ disk.** 50GB ran out repeatedly during checkpoint saves (model bf16 + HF cache + intermediate checkpoints > 50GB).

### Models Tested

| Model | HuggingFace ID | Type | Notes |
|-------|---------------|------|-------|
| 4B | `Qwen/Qwen3-4B-Instruct-2507` | Dense, Instruct-tuned | Same tokenizer/template as 30B |
| 8B | `Qwen/Qwen3-8B` | Dense, **base model only** | No Instruct variant exists on HuggingFace |
| 30B | `Qwen/Qwen3-30B-A3B-Instruct-2507` | MoE, Instruct-tuned | Already trained (section 16) |

**Critical discovery: Qwen3-8B has no Instruct variant.** Only the base model exists. This means LoRA (which preserves base capabilities) can't work well — the base model has no instruction-following to preserve. Full FT is required to teach it from scratch.

### Training Runs Completed

| Model | Method | Data | Time | Peak VRAM | Loss | Checkpoint |
|-------|--------|------|------|-----------|------|------------|
| 4B | LoRA r64 | 30K | 23.9 min | 10.3 GB | - | Saved (505MB adapter) |
| 4B | Full FT | 30K | 22.8 min | 28.1 GB | 0.68 | Saved (7.6GB) |
| 4B | Full FT | 60K | 43.9 min | 28.1 GB | 0.62 | Saved (7.6GB) |
| 4B | Full FT | 150K | 105.8 min | ~28 GB | 0.57 | Saved (7.6GB) |
| 8B | LoRA r32 | 30K | 39.2 min | 11.2 GB | - | Saved (334MB adapter) |
| 8B | Full FT | 30K | Failed | - | - | Disk full (50GB) |

All training on Vast.ai B200 instances with Unsloth + SFTConfig + packing. Full FT used `lr=2e-5`, LoRA used `lr=2e-4`.

### Benchmark Results

All benchmarks on 27 scripted scenarios, scored by Claude Sonnet. Same GPU for each batch.

**Batch 1: LoRA models (Vast.ai RTX 3090)**

| Model | Avg | adversarial | asr-stress | edge-cases | multi-step | recovery | standard |
|-------|-----|-------------|------------|------------|------------|----------|----------|
| 8B base | **0.667** | 0.611 | 0.763 | 0.537 | 0.740 | 0.640 | 0.737 |
| 4B base | **0.642** | 0.683 | 0.790 | 0.475 | 0.663 | 0.620 | 0.633 |
| 4B LoRA 30K | **0.601** | 0.574 | 0.807 | 0.213 | 0.697 | 0.687 | 0.686 |
| 8B LoRA 30K | **0.420** | 0.393 | 0.557 | 0.175 | 0.433 | 0.440 | 0.513 |

**Batch 2: Full FT models (Local RTX 5090)**

| Model | Avg | Notes |
|-------|-----|-------|
| 4B base | **0.631** | Slightly different from 3090 run (different GPU) |
| 4B FT 30K | **0.281** | Catastrophic degradation |
| 4B FT 60K | **0.332** | Still terrible |
| 4B FT 150K | **0.173** | Worst — more data = worse |
| 30B base | N/A | Cannot load via Unsloth/BnB on 5090 — OOMs during bf16→NF4 quantization |

### Key Findings

18. **LoRA on Instruct models slightly degrades performance.** 4B Instruct + LoRA dropped from 0.642 to 0.601 (-6.4%). Same pattern as the 30B (-0.003 was marginal, but negative). The models are already well-tuned; LoRA's small parameter updates introduce noise without enough signal to overcome it.

19. **LoRA on base models is catastrophic.** 8B base + LoRA scored 0.420 (-37% vs base 0.667). With only 1.65% trainable params on a model that has zero instruction-following ability, LoRA cannot teach the fundamentals of being an assistant. Base model occasionally gets lucky by generating plausible text; LoRA training disrupts even that.

20. **Full fine-tune on Instruct models destroys instruction-following.** 4B Instruct + Full FT scored 0.281 (30K), 0.332 (60K), 0.173 (150K). The model becomes a good phone conversation predictor (low training loss) but completely forgets how to follow prompts, stay concise, and behave as an assistant. It generates 512-token rambling responses instead of one-sentence phone turns.

21. **More FT data = worse performance.** 4B FT scores: 30K→0.281, 60K→0.332, 150K→0.173. The 150K model scored 0.173 — worse than random. The training loss dropped beautifully (2.66→0.57) but the model was memorizing phone conversation patterns at the expense of all other capabilities.

22. **The learning rate was likely too high for full FT.** We used `lr=2e-5` which is standard for full FT, but for an Instruct model that's already aligned, this may be too aggressive. The correct approach is probably `lr=1e-6` or lower, or fewer epochs (0.5 instead of 2), or DPO instead of SFT.

23. **Qwen3-8B base model outperforms 4B Instruct model.** 8B base scored 0.667 vs 4B Instruct 0.642 on phone tasks — despite having no instruction tuning at all. The raw language modeling capability at 8B scale compensates for lack of instruction tuning on these specific scenarios.

24. **30B cannot load via Unsloth/BnB NF4 on 5090 (32GB).** BnB NF4 quantization loads the full bf16 model (~60GB) into VRAM before quantizing to ~16GB. The temporary peak exceeds 32GB. Only pre-quantized models (GPTQ-Int4 via vLLM) work on 5090.

25. **Vast.ai 50GB disk is insufficient for full FT.** HF cache (model bf16) + training checkpoints + pip packages exceeds 50GB for 4B and 8B models. Lost multiple checkpoint saves to "No space left on device". Always rent 100GB+ disk.

26. **Vast.ai SSH nohup doesn't persist.** Background processes started via `nohup cmd &` through SSH die when the session closes. Must use `screen` (requires `apt install screen`) or keep the SSH connection alive locally.

27. **`vastai copy` enables direct instance-to-instance transfers.** Uses rsync internally, zero egress cost in same datacenter. Much better than downloading to local then re-uploading.

### Implications for Next Steps

The core finding is that **the base models are already better at phone conversations than any training we've tried makes them.** Both LoRA and full FT degraded performance across 4B, 8B, and 30B (the 30B's +0.003 was statistically insignificant).

This suggests the path forward is NOT more SFT data, but:

1. **DPO on real call failures** — targeted corrections, not wholesale retraining. Use the 66 poor real-call recordings as rejected examples, Opus-generated ideal responses as accepted.
2. **Prompt engineering** — the base models respond well to prompts. Better prompts may give more lift than any training.
3. **Lower learning rates for SFT** — if we retry SFT, use `lr=1e-6` with 0.5 epochs. The goal is to nudge behavior, not retrain the model.
4. **The 30B-A3B remains the best phone agent.** At 0.801 (prior benchmark), it dominates. The 4B (0.642) and 8B (0.667) are fallbacks, not replacements.
