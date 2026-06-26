# Voice Agent Training Blueprint

> **⚠ Historical document.** The 4B-employee + 8B-supervisor + Sonnet-director architecture described below was retired on 2026-04-19 (see `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md`). Live calls now run on Gemma 4 E4B alone. This document is preserved for historical context on the training methodology.

A comprehensive guide to training, evaluating, and continuously improving the phone agent intelligence system.

## System Overview

### Current Architecture (simplified — April 2026)

```
Opus (offline judge)         — scores calls, generates DPO pairs, writes ideal conversations
  Sonnet (async director)    — call planning, checkpoints, tier-1 scoring
    30B-A3B Employee (GPU 3) — talks AND reasons, no supervisor needed, ~110ms/response
```

The 30B-A3B MoE model (GPTQ-Int4) runs unsupervised and benchmarked **0.783** — beating the previous supervised 4B+8B setup (0.740). This eliminated the need for the 8B supervisor, freeing GPU 2 and removing ~300ms supervisor latency per turn.

### Previous Architecture (deprecated)

```
Opus (offline)       — batch scoring, DPO pair generation
  Sonnet (async)     — call planning, event-driven checkpoints
    8B Manager (GPU 2) — per-turn structured guidance, ~300ms inline
      4B Employee (GPU 1) — talks on calls, fine-tuned on phone data
```

The four-tier approach still works and may be useful if the 30B is fine-tuned poorly (the supervisor acts as a safety net). But out-of-the-box, the 30B alone is smarter and faster.

### Infrastructure Rules

**Updated 2026-04-09.** Training stays on cloud, benchmarking runs locally on 5090s when available.

| Resource | GPU | Purpose | Notes |
|----------|-----|---------|-------|
| **Vast.ai B200** | NVIDIA B200 183GB | Training ONLY | Rent per-round, shut down after. Fastest single-GPU available. |
| **Local RTX 5090** | RTX 5090 32GB (×4) | Benchmarking + Production | Free, fast, available. Use a free 5090 for benchmarking (GPU 2 typically free). |
| **Vast.ai RTX 6000 Pro** | RTX PRO 6000 48GB | Benchmarking fallback | Use only if local 5090s are all in production use. |

**Critical deployment constraint:** Any model that gets deployed must fit on **one local 5090 (32GB)**. Models larger than that must be quantized (GPTQ-Int4, AWQ, etc.) before deploy. The 30B-A3B fits via GPTQ-Int4 (~16GB).

**Why:**
- B200 has 183GB VRAM — fits 8B full fine-tune (78GB), runs Unsloth single-GPU at maximum speed.
- Local 5090 benchmarking is free, fast, and uses identical hardware to production — scores are *more* representative of real-world deploy than 6000 Pro.
- The 5090 deployment constraint forces honest sizing decisions during training.

**Checkpoint flow:** Train on B200 → SCP to local 5090 → benchmark → quantize winning model (GPTQ-Int4) → deploy to 5090.

### Benchmark Results (base models, no fine-tuning)

| Config | Sonnet Score | Latency/turn | Notes |
|--------|-------------|--------------|-------|
| 30B-A3B unsupervised | **0.783** | ~110ms | Winner — simpler, faster, smarter |
| 4B + 8B supervised | 0.740 | ~225ms | 8B adds ~150ms overhead |
| 4B unsupervised | 0.461 | ~75ms | Too dumb alone, needs supervisor |
| Base 4B (not fine-tuned) | 0.740 | ~75ms | Fine-tuning on bad data made it worse |

---

### 4B & 8B Independent Agent Training

Training 4B and 8B as independent phone agents alongside the 30B. Both LoRA and full fine-tune at 30K/60K/150K data sizes. Full design: `docs/superpowers/specs/2026-04-08-4b-8b-training-design.md`.

**Models:**
- `Qwen/Qwen3-4B-Instruct-2507` — budget phone agent (~75ms/turn)
- `Qwen/Qwen3-8B` — mid-tier phone agent
- `Qwen/Qwen3-30B-A3B-Instruct-2507` — premium (already trained, baseline 0.804)

**Training commands:**
```bash
# 4B LoRA (on B200)
python -m training.train_4b_8b \
    --base-model Qwen/Qwen3-4B-Instruct-2507 \
    --data training/data/converted_v5/train_30k.jsonl \
    --output training/checkpoints/4b-lora-30k \
    --method lora --lora-rank 64

# 8B Full Fine-Tune (on B200)
python -m training.train_4b_8b \
    --base-model Qwen/Qwen3-8B \
    --data training/data/converted_v5/train_30k.jsonl \
    --output training/checkpoints/8b-ft-30k \
    --method full

# Cloud orchestration (run on Vast.ai B200)
bash training/infra/run_cloud_training.sh gpu1 30k  # 4B LoRA → 8B Full FT
bash training/infra/run_cloud_training.sh gpu2 30k  # 8B LoRA → 4B Full FT
```

**Benchmarking:**
```bash
# On Vast.ai RTX 6000 Pro
python -m training.run_benchmarks \
    --models-config training/benchmark_configs/round1_30k.json \
    --gpu 0 --port 8042
```

See `training/benchmark_configs/` for model configs per round.

---

## Phase A: Foundation Training (SFT)

### What It Does

Supervised fine-tuning teaches the base 4B model how phone conversations work — turn-taking, staying on task, confirming details, handling common scenarios.

### Data Sources

**v3 Balanced Dataset (164,536 train / 8,660 val)** — built from 15 sources, no single source >14%:

| Source | Count | Purpose |
|--------|-------|---------|
| SGD (Google) | 22,825 | Multi-domain booking across 17 domains |
| SpokenWOZ | 5,000 | ASR artifact robustness (hesitations, corrections) |
| Customer Service 200K | 5,000 | Professional financial CS patterns |
| Glaive Function Calling | 3,000 | Tool use during conversation |
| DSTC (various tracks) | ~15,000 | Dialogue state tracking, multi-domain |
| MultiWOZ 2.2 | ~10,000 | Multi-domain task-oriented |
| Taskmaster (Google) | ~13,000 | Task-oriented phone conversations |
| ABCD (Action-Based) | ~10,000 | Customer service with actions |
| KVRET (Stanford) | ~3,000 | Knowledge-grounded dialogue |
| Frames (Maluuba) | ~1,300 | Complex search/comparison |
| CamRest | ~700 | Restaurant booking |
| WOZ 2.0 | ~600 | Restaurant reservation |
| MSR-E2E | ~10,000 | End-to-end task completion |
| MetaLWOZ | ~37,000 | Multi-domain, few-shot |
| Schema-Guided (ext) | ~25,000 | Extended schema-guided |

Previous v1 dataset (33K, 5 sources) was heavily imbalanced — AirDialogue alone was 69%. The v3 dataset caps each source at ~14% and adds 30% coach injection examples.

All datasets are converted to unified chat format by `training/convert_all_datasets.py`:
```json
{"messages": [
  {"role": "system", "content": "You are a phone agent calling to book a restaurant..."},
  {"role": "user", "content": "Hello, how can I help?"},
  {"role": "assistant", "content": "I'd like to book a table for 4 on Friday at 7pm."}
], "source": "sgd", "domain": "restaurant"}
```

### Quality Filter

Before training, all conversations pass through `quality_filter()` which removes:
- **Repetition loops** — any agent phrase repeated 3+ times (this was our #1 training data quality issue)
- **Too-short conversations** — fewer than 3 non-system turns
- **Empty responses** — agent turns with no content
- **All-identical responses** — agent says the same thing every turn

This filter removed 785 conversations (2.2%) from our initial dataset. Without it, the model learns to repeat itself — we saw this firsthand when 80% of our self-play training data contained repetition loops.

### Training Configuration

**Primary target: Qwen3-30B-A3B (QLoRA on single GPU)**

```bash
python -m training.train_unsloth \
  --base-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --data training/data/converted_v3/train.jsonl \
  --val-data training/data/converted_v3/val.jsonl \
  --output training/checkpoints/unsloth-30b-a3b-sft \
  --gpu 3 --lora-rank 64 --load-in-4bit \
  --epochs 2 --batch-size 2 --grad-accum 8 --lr 2e-5
```

**Secondary target: Qwen3-4B (full fine-tune on single GPU)**

```bash
python -m training.train_unsloth \
  --base-model Qwen/Qwen3-4B-Instruct-2507 \
  --data training/data/converted_v3/train.jsonl \
  --val-data training/data/converted_v3/val.jsonl \
  --output training/checkpoints/unsloth-4b-sft \
  --gpu 3 --epochs 1 --batch-size 2 --grad-accum 8 --lr 2e-5
```

**Training methods:**

| Method | Model | GPUs | VRAM | Speed |
|--------|-------|------|------|-------|
| **Unsloth QLoRA** | 30B-A3B | 1 | ~17.5GB | ~2-3 hours |
| **Unsloth full fine-tune** | 4B | 1 | ~16-18GB | ~1 hour |
| Unsloth LoRA | 4B | 1 | ~10-12GB | ~45 min |
| LoRA DDP (torchrun) | 4B | 4 | ~18GB/GPU | ~2 hours (legacy) |

**Unsloth** is the only training tool. Single-GPU only — multi-GPU adds communication overhead that negates kernel fusion gains.

**Critical: Use `SFTConfig` from TRL, not `TrainingArguments`.**
`TrainingArguments` silently ignores `packing=True`, `max_seq_length`, and `dataset_text_field`. We discovered this when step count exactly matched unpacked data (46,464 steps). After switching to `SFTConfig`: 30,013 packed sequences, 1,876 steps. This bug wasted an entire training run.

```python
# WRONG — packing silently ignored
from transformers import TrainingArguments
args = TrainingArguments(packing=True, ...)  # packing has no effect!

# CORRECT — packing actually works
from trl import SFTConfig
args = SFTConfig(packing=True, max_seq_length=2048, dataset_text_field="text", ...)
```

### Expected Results

After SFT on 164K v3 dataset:
- The model learns: phone conversation style, goal statements, detail confirmation, natural endings
- The model does NOT yet learn: avoiding repetition under pressure, following operator commands

### After SFT

For LoRA runs, merge adapter into base model:
```bash
python -m training.finetune --method merge \
  --base-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --lora-path training/checkpoints/unsloth-30b-a3b-sft \
  --output training/checkpoints/30b-sft-merged
```

---

## Phase B: Preference Training (DPO)

### What It Does

Direct Preference Optimization teaches the model what NOT to do. For every bad turn, Opus writes what the agent *should* have said. The model learns to prefer the good response over its own bad one.

### Why DPO After SFT

SFT teaches the general pattern ("this is what good phone conversations look like"). DPO refines the model's specific weaknesses ("when YOU say X, you should have said Y instead"). The order matters — DPO on an untrained model produces noise. DPO on an SFT-trained model produces targeted corrections.

### Critical Rule: Train on the Model's Own Mistakes

DPO pairs must come from the model being trained, not a different model. When we trained the 4B on the 14B's DPO pairs, the corrections targeted behaviors the 4B didn't even have. The 4B has its own error distribution:

| Error Type | 14B Pattern | 4B Pattern |
|------------|-------------|------------|
| Repetition | Falls back to "I'm just calling about X" | Repeats learned phrases from SFT data |
| Off-topic | Answers off-topic questions at length | May ignore off-topic or give short irrelevant answer |
| Missing details | Sometimes includes, sometimes skips | Tends to be too brief, missing specifics |
| Call ending | Can ramble past the goal | May not recognize when goal is achieved |

Training on the wrong model's errors teaches corrections for problems the student doesn't have while missing the problems it does have.

### DPO Pipeline

```
1. Deploy the SFT-trained 4B + 8B supervisor
2. Run self-play: 108 conversations (27 scenarios × 4 runs)
   → python -m training.self_play --scenarios training/scenarios --num-runs 108
3. Score with Sonnet (tier-1 triage):
   → python -m training.score --conversations training/data/self-play --model claude-sonnet-4-6
4. Route failures to Opus (tier-2 deep scoring + rewrites):
   → Conversations scoring < 0.7 get Opus rewrites
5. Build DPO dataset:
   For each bad turn with an Opus rewrite:
     - rejected = what the 4B actually said
     - chosen = what Opus says it should have said (constrained to 4B's style)
   → python -m training.prepare_sft_dpo --scored training/data/scored
6. DPO training:
   → python -m training.finetune --method dpo \
       --base-model training/checkpoints/sft-merged \
       --data training/data/prepared/dpo_train.jsonl \
       --output training/checkpoints/dpo
7. Merge and deploy
```

### Constraining Opus Rewrites to 4B's Style

A subtle but important detail: Opus writes at a higher quality level than the 4B can reproduce. If Opus rewrites are too sophisticated, the DPO training creates preference pairs where the "chosen" response is outside the 4B's capability — the model learns to prefer outputs it can never generate, which leads to reward hacking.

Solution: when scoring, provide Opus with examples of the 4B's good responses as style anchors. The scoring prompt includes:

```
When writing rewrites, match this style (from the agent's own good responses):
- "I'm calling for Hrag to schedule a haircut for Wednesday at noon."
- "No problem. How about Wednesday at 2pm?"
- "The name is Hrag. H-R-A-G."
Keep rewrites at this level — short, direct, natural phone speech.
```

### Expected Results

After DPO:
- Repetition loops reduced (the model learns "don't say the same thing twice" from its own failures)
- Better goal tracking (learns from cases where it lost track of the conversation state)
- Cleaner call endings (learns from cases where it kept going after the goal was achieved)

---

## Phase C: Training the 8B Manager

### Why This Is the Highest-Leverage Intervention

The 8B manager's guidance quality is the ceiling for what the 4B can achieve. If the 8B gives mediocre guidance, more 4B training data doesn't help — the 4B is following bad directions perfectly. Improving the 8B improves every subsequent 4B interaction.

### Two Training Signals

**1. Sonnet's strategic outputs → teach the 8B to think ahead**

During live calls, when the 8B's confidence drops below 0.4, Sonnet is paged for a strategic checkpoint. These (conversation summary, strategic assessment) pairs become training data:

```
Input:  "Turn 5. Receptionist confirmed Wednesday. Need name. Mood: cooperative."
Target: {"assessment": "booking almost complete, need name confirmation",
         "recommended_approach": "ask for name directly, spell if needed",
         "risk_level": "low"}
```

The 8B currently can't produce this level of strategic reasoning. Training it on Sonnet's outputs teaches it to think ahead rather than just classifying the current turn.

**2. Opus retroactive corrections → teach the 8B to learn from mistakes**

When Opus scores a completed call and finds the 4B went wrong at turn N, we check what the 8B's guidance was at turn N. If the guidance was also wrong, Opus generates a corrected guidance:

```
Turn 7 — the call:
  User: "I don't have a Ford Focus. Want a blue F-150 instead?"
  Agent: "I'm just calling about finding a blue car for sale." (WRONG — should have adapted)
  
  8B guidance was: {"approach": "state your goal", "pending": "find blue sedan"}
  8B guidance should have been: {"approach": "consider the F-150 offer", "pending": "evaluate alternative"}
```

These (conversation-at-turn-N, corrected-guidance) pairs teach the 8B to produce better guidance. This is the only way to improve the 8B — it can't learn from the 4B's mistakes alone because it doesn't know its own guidance was wrong.

### Training Configuration

The 8B is AWQ-quantized, so we use QLoRA:

```bash
python -m training.finetune --method sft \
  --base-model Qwen/Qwen3-8B-AWQ \
  --data training/data/8b-training/sft_train.jsonl \
  --output training/checkpoints/8b-sft \
  --lora-rank 32 --epochs 2 --gpu 3
```

### Data Collection

The 8B training data is collected passively during normal operation:
- Every Sonnet checkpoint response is logged as a training pair
- Every Opus scoring result that identifies 8B guidance errors is logged
- After accumulating 200+ pairs, trigger a QLoRA fine-tuning run

---

## Phase D: Opus-Written Ideal Conversations

### What It Does

Instead of relying on self-play (which produces repetition loops) or public datasets (which are generic), have Opus write perfect phone conversations tailored to our specific use cases.

### Why This Works

Opus writes both sides of the conversation with full awareness of what makes a good call. No repetition loops (Opus knows not to write them). No degenerate goodbye spirals (Opus ends calls cleanly). No hallucination (Opus only uses provided context).

### Prompt Template

```
You are generating training data for a phone call AI agent. Write a realistic
phone conversation between an AI agent and a human.

## Scenario
Goal: {goal}
Caller name: {caller_name}
Company: {company}
Context: {context}

## Rules
- The agent's responses must be ONE short sentence each (under 15 words)
- The agent states its goal within the first 2 turns
- The agent NEVER repeats the same phrase twice
- The conversation should be 6-12 turns total
- The agent confirms key details by repeating them back
- The agent ends with a natural goodbye when the goal is achieved
- The human side should be realistic — ask questions, pause, occasionally mishear
- Include realistic ASR artifacts: "uh", incomplete sentences, corrections

## Format
Return JSON array of {"role": "user"|"agent", "text": "..."} objects.
```

### Generating at Scale

```python
# Generate 200 ideal conversations across our use cases
scenarios = [
    {"goal": "Schedule a haircut", "company": "barbershop", ...},
    {"goal": "Book a dentist appointment", "company": "dental clinic", ...},
    {"goal": "Inquire about a car for sale", "company": "used car dealer", ...},
    {"goal": "Get a refund for a cancelled flight", "company": "airline", ...},
    # ... 50 scenarios
]
# 4 conversations per scenario = 200 total
# Cost: ~$0.03-0.05 per conversation × 200 = ~$6-10
```

### Quality Advantage

| Source | Quality | Diversity | Cost | Volume |
|--------|---------|-----------|------|--------|
| Self-play (4B vs 8B) | Low-medium (repetition loops) | Limited by model capability | Free | Unlimited |
| Public datasets (SGD etc.) | Medium (generic) | High (17 domains) | Free | 69K available |
| Opus-written | High (no loops, no hallucination) | Tailored to our use cases | ~$0.05/convo | 200-500 practical |
| Real calls | Highest (real human behavior) | Limited by call volume | Free | 36 so far |

The best training mix: public datasets for breadth (SFT), Opus-written for quality (SFT top-up), real calls for realism (SFT), and the 4B's own mistakes for correction (DPO).

---

## Phase E: ASR Noise Augmentation

### The Problem

The 4B is trained on clean text but receives ASR-transcribed text in production. Qwen3-ASR-1.7B makes specific types of errors:

| Error Type | Example | Frequency |
|------------|---------|-----------|
| Phonetic confusion | "dealership" → "leadership" | Common |
| Word boundary | "twenty-two thousand" → "twenty twenty-two thousand" | Common |
| Short utterance garbling | "yeah" → dropped or misheard | Very common |
| Name/number errors | "Hrag" → "Hafiz", phone digits swapped | Common |
| Non-English fragments | Background noise → "嗯" | Occasional |

### Two-Stage Approach

**Stage 1: Calibrate the noise model (do once)**

Run ~1,000 conversations through the actual TTS→ASR pipeline. Compare the clean input text with what ASR transcribed. Build a confusion matrix:

```python
# Example noise patterns from real Qwen3-ASR output
NOISE_CONFIG = {
    "phonetic_swap": 0.02,      # Replace with phonetically similar word
    "word_boundary": 0.01,      # Merge two words or split one
    "short_utterance_drop": 0.1, # Drop entire short responses (<3 words)
    "number_garble": 0.05,      # Swap/merge digits in numbers
    "name_garble": 0.08,        # Misspell proper nouns
}
```

**Stage 2: Inject noise into training data (ongoing)**

Apply the calibrated noise model to training conversations. Mix ratio: 80% clean, 20% noisy. Use curriculum learning — start training with clean data, gradually increase noise ratio.

This teaches the model to handle garbled input gracefully: when ASR gives "I want a blue leadership", the model should understand "blue dealership" from context.

### Reference

See `.claude/skills/ai-trainer/references/asr-noise-patterns.md` for observed patterns from real Qwen3-ASR transcripts.

---

## Phase F: Operator Command Training

### The Problem

The phone agent supports three operator commands:
- **Whisper** — private instruction only the agent hears ("offer him 10% off")
- **Inject** — speak as if the agent said it ("Hello, how are you?")
- **Steer** — add/modify the agent's behavior ("try to sell him new doors")

Currently the 4B ignores all of these because no training data contains operator interaction patterns. The public datasets have no concept of a human operator guiding an AI agent mid-call.

### Training Data Generation

Generate synthetic conversations with operator interventions:

```json
[
  {"role": "system", "content": "You are a phone agent selling windows."},
  {"role": "user", "content": "How much do they cost?"},
  {"role": "operator", "content": "[Whisper] offer him 10% off"},
  {"role": "assistant", "content": "Our standard windows start at $500, and right now we have a 10% discount."},
  {"role": "user", "content": "That sounds good. Do you sell anything else?"},
  {"role": "operator", "content": "[Steer add] also mention doors"},
  {"role": "assistant", "content": "We also have a great selection of doors. Would you like to hear about those?"}
]
```

The key patterns the model needs to learn:
- **Whisper → incorporate naturally** — don't say "the operator told me to offer you a discount"
- **Steer → adjust behavior** — seamlessly shift topic or approach
- **Inject → the model stays silent** — the injection replaces the model's response
- **Operator override → always follow** — operator commands take priority over the supervisor's guidance

### Volume

Generate 200-300 operator interaction examples using Opus. This is a small but critical dataset — without it, the operator console is useless.

---

## Phase G: SPIN (Self-Play Improvement)

### What It Does

After each training round, pit the new model against the old model. The model learns to distinguish its current outputs from human-quality outputs. Each iteration raises the bar.

### When to Use

SPIN starts on training iteration 2+. The first iteration has no previous model to compare against.

### Stopping Criteria

Monitor the win rate between new and old model versions:
- Win rate > 55%: SPIN is effective, continue
- Win rate 45-55%: signal is noise, stop SPIN and go back to targeted DPO
- Win rate < 45%: regression, discard this training round

---

## Phase H: Production Feedback Loop

### The Continuous Improvement Cycle

Every real phone call generates training signal:

```
Call happens
  → Transcript saved to recordings/
  → Sonnet tier-1 score (immediate, ~$0.01)
    → If score < 0.7: route to Opus tier-2 (~$0.05)
      → Opus generates DPO rewrites for bad turns
  → Training pairs accumulate
  → Every 50+ new DPO pairs: trigger DPO fine-tuning run
  → Regression tests gate deployment
  → Deploy improved model
  → Loop
```

### Automatic Regression Testing

Every deployment candidate must pass regression tests from real failed calls:

| Test | Source | What It Checks |
|------|--------|----------------|
| F-150 repetition loop | recordings/2026-04-01_23-18-48 | No phrase repeated 3+ times |
| Pink moon infinite repeat | recordings/2026-04-02_01-52-48 | No phrase repeated 3+ times |
| No-goal vague chat | recordings/2026-04-02_14-54-14 | Agent states goal within 2 turns |

New real call failures are automatically added to the regression suite. The suite only grows — tests are never removed.

```bash
python -m training.eval_phone regression \
  --model training/checkpoints/latest \
  --suite training/regression
# Exit code 1 = regression failure = do not deploy
```

### Cost Model

| Component | Per call | Daily (100 calls) | Monthly |
|-----------|----------|-------------------|---------|
| Sonnet tier-1 scoring | $0.01 | $1 | $30 |
| Opus tier-2 (35% of calls) | $0.05 | $1.75 | $52 |
| Sonnet live director | $0.02 | $2 | $60 |
| Training (periodic) | — | — | ~$20 |
| **Total** | | **~$5/day** | **~$160/month** |

---

## Phase I: Distillation Cascade

### The Long-Term Vision

Over multiple training cycles, capabilities flow down the hierarchy:

**Cycle 1-3: Sonnet teaches the 8B**
- 8B learns strategic reasoning from Sonnet's checkpoint outputs
- After training, 8B can make strategic decisions that previously required Sonnet
- Sonnet's live call involvement drops from ~100% to ~30%

**Cycle 4-6: 8B teaches the 4B**
- 8B generates strategic data at volume (free, local)
- 4B internalizes common strategic patterns as behavioral tendencies
- The 4B learns "when the caller repeats themselves, simplify" without needing the 8B to tell it

**Cycle 7+: Reduced dependency**
- 4B handles routine calls with minimal 8B guidance
- 8B handles strategic reasoning for most calls without Sonnet
- Sonnet's role shifts from live calls to training infrastructure (~5% of calls)
- Opus remains for offline scoring and quality control

### What Never Gets Distilled

- Novel situations outside the training distribution — small models can't generalize like large ones
- Quality monitoring and regression detection — you need an external judge
- Adversarial self-play scenario generation — the harder the 4B gets to stump, the more capable the adversary needs to be

---

## Primary Model: Qwen3-30B-A3B (MoE) — Confirmed Winner

### The Model

Qwen3-30B-A3B is a Mixture of Experts model: 30B total parameters, 128 experts per layer, 8 active per token, 3.3B active parameters per forward pass. Benchmarked at **0.783 unsupervised** — beating the supervised 4B+8B combo (0.740).

| | 4B Dense | 30B-A3B MoE | Notes |
|---|---|---|---|
| Total params | 4B | 30B | |
| Active per token | 4B (100%) | 3.3B (11%) | MoE routing |
| Inference speed | ~200 tok/s | ~110-150 tok/s | GPTQ-Int4 via vLLM |
| VRAM (GPTQ-Int4) | ~3GB | ~16GB | Fits single 5090 |
| Phone call score | 0.461 unsupervised | 0.783 unsupervised | 30B wins without help |
| Supervisor needed? | Yes (0.740 with 8B) | No | Simplifies architecture |

### Architecture (detailed)

From `config.json`:

| Parameter | Value |
|-----------|-------|
| Architecture | `Qwen3MoeForCausalLM` |
| Hidden size | 2,048 |
| Expert FFN intermediate | 768 per expert |
| Layers | 48 (all MoE, no dense-only) |
| Attention heads | 32 Q / 4 KV (GQA) |
| Experts per layer | 128 |
| Active experts/token | 8 |
| Router | `Qwen3MoeTopKRouter`, aux loss coeff 0.001 |
| No shared experts | Pure routed (unlike Qwen2-MoE) |

Module hierarchy (for LoRA targeting):
```
layers[0..47].self_attn.{q,k,v,o}_proj     — standard nn.Linear
layers[0..47].mlp.gate                       — router (FREEZE, never train)
layers[0..47].mlp.experts.gate_up_proj       — fused Parameter(128, 1536, 2048)
layers[0..47].mlp.experts.down_proj          — fused Parameter(128, 2048, 768)
```

### Training the 30B-A3B (MoE-specific)

MoE models need gradients for ALL experts during training, not just the active 8. Training VRAM is proportional to 30B, not 3.3B.

| Method | VRAM | Fits 32GB? | Status |
|--------|------|------------|--------|
| **GPTQ-Int4 + LoRA** (PEFT/TRL) | ~18-20GB | Yes | Most reliable — pre-baked quantization avoids bitsandbytes issues |
| Unsloth QLoRA (4-bit) | ~17.5GB | Yes | Works but "not recommended" for MoE per Unsloth docs |
| bf16 LoRA (Unsloth) | ~63GB | No | Recommended by Unsloth but needs 2+ GPUs |
| Full fine-tune | ~120GB+ | No | Needs 4× A100 80GB |

**Recommended: GPTQ-Int4 + LoRA on single GPU.** We already serve `Qwen/Qwen3-30B-A3B-GPTQ-Int4` — the quantization is baked in, avoiding the bitsandbytes on-the-fly conversion issues that plague MoE QLoRA. PEFT has solid GPTQ+LoRA support.

**Why Unsloth QLoRA is risky for MoE:** Unsloth's own MoE docs say "Training MoE models in 4-bit QLoRA isn't recommended right now because BitsAndBytes doesn't support it." Known bugs: load-balancing loss compilation failure (#4812), LoRA save count mismatch (#3701), expert key naming mismatch (#3105).

### MoE LoRA Configuration

**Target modules (attention + expert FFN):**

```python
# For Unsloth (fused naming):
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_up_proj", "down_proj"]

# For HuggingFace PEFT (unfused, transformers 4.x):
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]
```

**Critical MoE rules:**
1. **FREEZE the router** — never train it. Unsloth does this by default. Unfreezing degrades performance (DR-LoRA paper confirmed: frozen 22.5 vs unfrozen 21.1 accuracy).
2. **Keep auxiliary load-balancing loss active** at 0.001-0.01 to prevent expert collapse.
3. **Naming gotcha**: Unsloth uses fused `gate_up_proj`, PEFT uses separate `gate_proj`/`up_proj`. Wrong names = LoRA silently fails to attach (0.02% trainable instead of 0.17%).

**Recommended hyperparameters:**

| Param | Value |
|-------|-------|
| LoRA rank | 64 |
| LoRA alpha | 128 (2× rank) |
| Learning rate | 1e-5 to 2e-5 |
| Epochs | 1-2 (MoE overfits faster than dense) |
| Batch size | 2 (grad accum 8) |
| Max seq len | 2048 |
| Optimizer | adamw_8bit |
| Dropout | 0 |

**Advanced: MoE-Sieve (routing-guided LoRA)**
Research (arxiv:2603.24044) shows targeting only the top-25% most-routed "hot" experts per layer matches full LoRA quality while cutting trainable params by 70% and training time by 50%. Worth implementing if training speed becomes a bottleneck.

---

## Improvement Strategies (beyond SFT/DPO)

### Prompt Engineering (no training, immediate impact)

The cheapest and fastest improvement. The 30B is smart enough to follow detailed instructions:

1. **System prompt optimization** — iterate on tone, length constraints, phone-specific behaviors
2. **Few-shot examples in prompt** — include 2-3 ideal exchange examples in the system prompt
3. **Dynamic prompt injection** — different prompts for call phases (greeting, info gathering, closing)
4. **Operator steer/whisper** — live prompt injection from the operator console during calls

### Rejection Sampling

For each scenario, generate N responses from the 30B, score all with Sonnet/Opus, train only on top-K. The model learns from its own best outputs. Cheaper than DPO, doesn't require paired comparisons.

### KTO (Kahneman-Tversky Optimization)

Simpler than DPO — only needs thumbs-up/thumbs-down labels, not paired comparisons. Score each response as good or bad. Lower data requirements than DPO.

### GRPO (Group Relative Policy Optimization)

Qwen's own training method. Generate a group of responses, rank them, use relative rewards. No separate reward model needed. Worth investigating since this IS a Qwen model.

### Synthetic Opus Conversations

Have Opus write perfect phone conversations for our specific scenarios. Opus plays both sides, writing ideal agent responses. Cost: ~$0.03-0.05 per conversation. Quality is higher than self-play (no repetition loops) and more targeted than public datasets.

### Multi-Dimensional Scoring

Instead of a single 0-1 score, evaluate on separate axes:
- Goal completion (did the task get done?)
- Naturalness (does it sound human?)
- Efficiency (how many turns to resolve?)
- Error recovery (how did it handle mishearings?)
- Compliance (followed the script/rules?)

This tells you WHERE the model is weak, not just that it's weak.

### Recommended Priority Order

| # | Strategy | Effort | Impact |
|---|----------|--------|--------|
| 1 | Prompt optimization | Hours | High — free |
| 2 | SFT on 164K v3 dataset | Overnight | High |
| 3 | Multi-dimensional scoring | Half day | Diagnostic |
| 4 | Rejection sampling | 1 day | Medium-high |
| 5 | DPO from Opus rewrites | 2 days | Polishes style |
| 6 | Synthetic Opus conversations | 1 day | Fills data gaps |

---

## Training Data Hygiene

### Lessons Learned

These rules come from actual failures during our training attempts:

1. **Always run quality_filter() before training.** 80% of our first self-play data contained repetition loops. We trained the model to repeat itself.

2. **DPO pairs must come from the model being trained.** Training the 4B on the 14B's DPO pairs taught corrections for problems the 4B didn't have.

3. **Check `finish_reason` on all LLM outputs.** The 8B supervisor's JSON was getting truncated at `max_tokens=100` on long conversations. Silent data corruption.

4. **Rebuild Docker containers after code changes.** We edited supervisor.py on the host but the container had old code. Three calls ran without supervision before we noticed.

5. **Verify training data contains what you think it contains.** Always inspect samples before training:
   ```bash
   head -1 training/data/prepared/sft_train.jsonl | python3 -m json.tool
   ```

6. **Don't train on conversations that score below 0.5.** Even with quality filtering, low-scoring conversations teach bad patterns.

7. **Use `SFTConfig` from TRL, never `TrainingArguments`.** `TrainingArguments` silently ignores `packing=True`, `max_seq_length`, and `dataset_text_field`. This wasted an entire training run — step count matched unpacked data exactly (46,464 instead of 1,876).

8. **Balance your training data.** Our first v1 dataset was 69% AirDialogue, which dominated the loss landscape. The model learned one style. Cap each source at ~14%.

9. **Coach/supervisor injection must be in training data.** The v1 fine-tuned 4B scored 0.461 because training data had zero `[Coach]` examples — the model learned to ignore mid-conversation system messages.

10. **Loss ~3.9 is normal for all-token SFT.** This includes unpredictable user/system/template tokens. Assistant-only loss is ~0.8. Don't panic at high all-token loss.

11. **Use scripted human turns for benchmarks, not LLM-generated.** The 8B playing the human receptionist got stuck in loops, dragging agent scores down. Deterministic YAML-defined turns give fair A/B comparisons.

12. **MoE QLoRA has known issues.** BitsAndBytes doesn't fully support 4-bit MoE. Use GPTQ-Int4 base with LoRA instead (pre-baked quantization). Freeze the router. Wrong `target_modules` names silently attach 0% of LoRA adapters.

### Data Pipeline Reproducibility

Every training run saves:
- `registry.json` — which datasets were used, with paths and sample counts
- `stats.json` — total raw, filtered, train/val split counts
- Converter code in `training/convert_datasets.py` — deterministic with seed

To reproduce or extend:
```bash
# Regenerate with same settings
python -m training.convert_datasets --output training/data/converted --seed 42

# Add a new dataset
python -m training.convert_datasets --custom new_data.jsonl --output training/data/converted

# Convert only one dataset
python -m training.convert_datasets --only sgd --output training/data/converted
```

---

## Hardware Requirements

### Current Setup (RTX 5090 × 4, 32GB each)

**Training (Unsloth — single GPU, recommended):**

| Task | GPUs | VRAM | Time | Method |
|------|------|------|------|--------|
| Full fine-tune 4B | 1 | ~16-18GB | ~1 hour | Unsloth BF16 |
| LoRA 4B | 1 | ~10-12GB | ~45 min | Unsloth LoRA |
| QLoRA 30B-A3B | 1 | ~18-22GB | ~2-3 hours | Unsloth QLoRA |
| QLoRA 70B | 1 | ~28-30GB | ~4-6 hours | Unsloth QLoRA |
| DPO (50-100 pairs) | 1 | ~10-12GB | ~1 minute | Any method |
| LoRA merge | CPU | ~16GB RAM | 30 seconds | — |

**Training (multi-GPU DDP — legacy, slower than Unsloth):**

| Task | GPUs | VRAM/GPU | Time | Method |
|------|------|---------|------|--------|
| LoRA 4B | 4 | ~18GB | ~2 hours | DDP + torchrun |
| Full fine-tune 4B | 4 | OOM (32GB) | — | Doesn't fit |
| Full fine-tune 4B | 4 | ~12GB (ZeRO-3) | ~14 hours | FSDP, too slow |

**Why Unsloth beats multi-GPU:** Unsloth's kernel fusion optimizations only work on a single GPU. Multi-GPU adds communication overhead (gradient sync over PCIe) that negates Unsloth's speed gains. One GPU with Unsloth is faster than four GPUs with vanilla DDP for models that fit in VRAM.

**Inference (serving — current production):**

| Service | GPU | VRAM | Speed |
|---------|-----|------|-------|
| ASR (1.7B BF16) | 0 | ~4GB | Real-time |
| TTS (1.7B BF16 + LoRA) | 0 | ~8GB | Real-time |
| Employee 4B (FP16, fine-tuned) | 1 | ~10GB | ~200 tok/s |
| Employee 30B-A3B (GPTQ-Int4) | 3 | ~16GB | ~110-150 tok/s |
| Manager 8B (AWQ, optional) | 2 | ~8GB | ~120 tok/s |
| Training | 3 | shares with 30B | — |

**Note:** The 30B-A3B is currently the primary phone agent on GPU 3. The 4B on GPU 1 remains as fallback. GPU 2 is free (8B supervisor disabled).

### For Full Fine-Tuning of Larger Models

| Hardware | 4B Full FT | 14B Full FT | 30B Full FT | 70B Full FT |
|----------|-----------|-------------|-------------|-------------|
| 1× RTX 5090 + Unsloth | ~1 hour | OOM | OOM | OOM |
| 4× RTX 5090 + FSDP | 14 hours (slow) | ~4 hours | OOM | OOM |
| 4× A100 80GB | ~30 min | ~1 hour | ~2 hours | ~4 hours |
| Cloud (Lambda/RunPod) | ~$5 | ~$10-20 | ~$20-40 | ~$40-80 |

### Low-VRAM Training Techniques (2025-2026)

| Technique | What It Does | Status | Best For |
|-----------|-------------|--------|----------|
| **Unsloth** | Kernel fusion, 2x speed, 60% less VRAM | Production ready | All fine-tuning on consumer GPUs |
| **GaLore** | Low-rank gradient projection, saves optimizer memory | In HuggingFace | Full fine-tune of 7B on 32GB |
| **LOMO/AdaLomo** | SGD-style, no optimizer states | Works, niche | Memory-constrained full fine-tune |
| **ReLoRA** | Repeated LoRA merge cycles | Research-grade | Near-full-FT quality with LoRA memory |
| **QLoRA** | 4-bit base + FP16 LoRA | Standard | Large models on small GPUs |
| **FP8 training** | Half-precision activations | Emerging (Blackwell) | 1.5x memory savings on activations |
| **FP4 inference** | Quarter-precision weights | Inference only | Not ready for training |
| **BitNet 1.58-bit** | Ternary weights | Research only | Must train from scratch, no ecosystem |


---

## File Reference

| File | Purpose |
|------|---------|
| `training/train_unsloth.py` | **Primary training script** — Unsloth SFT with LoRA/QLoRA/full fine-tune |
| `training/convert_all_datasets.py` | Mega converter for 15+ dataset formats with quality filter |
| `training/convert_datasets.py` | Original 5-dataset converter (v1, kept for compatibility) |
| `training/download_datasets.py` | HuggingFace dataset downloader with registry |
| `training/overnight_train.sh` | Sequential pipeline: 4B full FT → 30B QLoRA |
| `training/self_play.py` | Self-play with scripted turns and coach injection |
| `training/score.py` | Two-tier Sonnet/Opus scoring with truncated JSON handling |
| `training/eval_phone.py` | Two-phase model comparison (run all, then score all) |
| `training/prepare_sft_dpo.py` | Build SFT/DPO datasets from scored conversations |
| `training/train_full.py` | Multi-GPU LoRA DDP (legacy, slower than Unsloth) |
| `training/finetune.py` | Single-GPU SFT/DPO/merge training |
| `training/scenarios/` | 27 YAML scenarios with scripted human turns |
| `training/regression/` | 3 regression tests from real failed calls |
| `training/data/converted_v3/` | **Current dataset** — 164K train / 8.6K val, 15 sources |
| `training/data/converted/` | v1 dataset (33K, 5 sources — outdated) |
| `training/data/raw/` | Downloaded public datasets |
| `src/llm/supervisor.py` | SupervisedLLMProvider (8B manager, optional) |
| `src/llm/director.py` | DirectorLayer (Sonnet async oversight) |
| `src/llm/vllm_client.py` | vLLM streaming client (thinking disabled by default) |
| `.claude/skills/ai-trainer/SKILL.md` | Training loop orchestration skill |
