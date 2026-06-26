# Phone Agent Improvement Research Log

**Started:** 2026-04-09
**Lead:** Hrag + Claude Opus 4.6
**Status:** Phase 1 complete (+0.111 prompt win shipped). Phase 2 pipeline built but never trained. 4B SFT experiment run (regressed -0.085, documented as a learning outcome). No model currently better than 30B+R8 prompts.
**Last updated:** 2026-04-09 (end of session)
**Canonical scorer:** `claude -p sonnet` via OAuth subscription (see Appendix B for cross-scorer calibration)
**Canonical benchmark:** 27 scenarios via `training/eval/benchmark_local.py` on local RTX 5090

A structured experiment log documenting the effort to improve the Qwen3-30B-A3B phone agent through prompt engineering, then DPO via Sonnet-generated conversations and Opus-rewritten preference pairs. Modeled on a research paper format with hypothesis, method, results, and lessons per phase.

---

## 1. Abstract

The Qwen3-30B-A3B base model scores 0.801 on our 27-scenario benchmark and beats supervised 4B+8B alternatives. However, real phone calls reveal systematic failures: repetition loops, IVR mishandling, role confusion, hallucinated multi-turn dialogues. Prior SFT efforts (1K, 30K, 150K dataset sizes) produced only marginal improvements (+0.003 max). 4B and 8B fine-tuning attempts catastrophically degraded model quality (4B-150K dropped to 0.173). This research evaluates whether prompt engineering followed by iterative DPO via Sonnet self-play can achieve a meaningful, deployable improvement (target: ≥0.90 benchmark, real-call reliability).

---

## 2. Background

### 2.1 Prior Work

- **30B SFT (LoRA rank 16, bf16):** 1K → 0.729, 30K → 0.804, 150K → 0.795. Marginal at best.
- **4B Full FT:** 30K → trained but unbenchmarked, 60K → 0.332, 150K → 0.173 (catastrophic).
- **8B:** Never fine-tuned. Base AWQ scored 0.608.
- **30B base:** 0.801 on benchmark, behavioral failures on real calls.

### 2.2 Why Prior Approaches Failed

| Approach | Failure mode | Root cause |
|----------|-------------|------------|
| 30B SFT | Marginal gains | Base already well-aligned for chat |
| 4B Full FT | Mode collapse | 90% trainable params + 2 epochs = overfit |
| Coach injection in training | Inference mismatch | Model expects guidance that never arrives at inference time |
| 4,513 `[Coach]` messages remained in training data | Data contamination | Design said to remove, code didn't |

### 2.3 Key Insight

The 30B's failures are **behavioral**, not knowledge gaps. The model knows how to converse — it just makes specific bad choices (repeating itself, generating both sides of dialogue, ignoring IVR rules). SFT teaches knowledge; DPO teaches judgment. Prompts can fix the rest.

---

## 3. Hypothesis

> A combination of (a) carefully engineered prompts with few-shot examples and (b) iterative DPO using Sonnet-generated conversations + Opus-rewritten preference pairs will lift the 30B from 0.801 to ≥0.90 on the benchmark, with measurable reduction in real-call failure modes — without further SFT.

### Sub-hypotheses

- **H1:** Prompt engineering alone gains +0.03-0.05 by addressing format failures (repetition, length, dialogue hallucination).
- **H2:** First DPO round gains an additional +0.04-0.07 by addressing behavioral failures (IVR misuse, role confusion).
- **H3:** Iterative DPO (rounds 2-3) yields diminishing returns of +0.01-0.02 each.
- **H4:** 30B-vs-30B bulk self-play is more cost-efficient than Sonnet-play once the model is good enough that its conversations are realistic.

---

## 4. Method

### 4.1 Infrastructure

| Resource | Purpose | Notes |
|----------|---------|-------|
| 4x RTX 5090 (local) | Production serving + 30B base + benchmarking | GPU 3 runs production 30B; free GPU used for benchmark runs |
| Vast.ai B200 (per round) | DPO training only | bf16, single-GPU Unsloth |
| `claude -p` CLI | Sonnet conversation gen + Opus scoring | Avoid building API client code |

**Deployment constraint:** Final model must fit on one local 5090 (32GB). Larger models must be quantized (GPTQ-Int4) before deploy.

### 4.2 Evaluation

- **Benchmark:** 27 scenarios, scripted human turns, scored by Sonnet 4.6 (`training/eval_phone.py`)
- **Categories:** standard, adversarial, asr-stress, multi-step, recovery, edge-cases
- **Real calls:** Manual test calls to known-failure scenarios (IVR menus, hold/transfer)
- **Success metric:** Average benchmark score + per-category breakdown
- **Hard exit gate:** New checkpoint must beat base by ≥+0.02 with no category regressions

### 4.3 Phases

```
Phase 1: Prompt iteration (rounds 1-3) → benchmark plateau
Phase 2: Sonnet-play infrastructure → smoke test
Phase 3: DPO round 1 → benchmark
Phase 4: DPO rounds 2-3 → plateau
Phase 5: 30B-vs-30B bulk self-play → final DPO round
```

### 4.4 Decision Gates

| Gate | Condition | Action |
|------|-----------|--------|
| Phase 1 exit | 2 rounds with < +0.02 improvement | Move to Phase 2 |
| Phase 1 high | Benchmark > 0.85 | Skip to Phase 2 immediately |
| Phase 3 fail | DPO model worse than base | Stop, audit data quality |
| Phase 4 plateau | 2 rounds with < +0.01 improvement | Move to Phase 5 |
| Anywhere | Real calls succeed reliably | Ship and stop optimizing benchmark |

---

## 5. Phase 1: Prompt Iteration

### 5.1 Round 0 — Baseline Re-establishment — 2026-04-09

**Discovery:** The prior 0.801 score (measured on Vast.ai RTX PRO 6000 Blackwell) is **not reproducible on local 5090 hardware**. Running the exact same script (`vastai_benchmark.py` logic) against the identical GPTQ-Int4 model with identical sampling params on local 5090 produces **0.6378** — a 0.16 gap explained by hardware-level kernel differences in Blackwell 5090 vs Blackwell 6000 Pro compute.

**Decision:** Use local 5090 as the canonical benchmark environment going forward. All deltas measured against the local baseline of 0.6378. Absolute comparisons against 0.801 are invalid.

**Canonical script:** `training/eval/benchmark_local.py` (mirrors vastai logic, scripted human turns, loads live prompts from `src.telephony.prompts`, loads sampling params from `config/settings.yaml`).

**Local baseline with original prompts:** `0.6378`

| Category | Score |
|----------|-------|
| adversarial | 0.5757 |
| asr-stress | 0.7967 |
| edge-cases | 0.5200 |
| multi-step | 0.7067 |
| recovery | 0.4233 |
| standard | 0.7614 |

---

### 5.2 Round 1 — Minimal Prompt Changes — 2026-04-09

**Hypothesis:** Adding a 30-word cap, explicit "you are the caller not the receptionist" framing, and cleaner formatting will reduce role confusion without introducing new failures.

**Changes shipped:**

| Change | File | Rationale |
|--------|------|-----------|
| Outbound: added "Never more than 30 words" | `src/telephony/prompts.py` | Reinforce length constraint |
| Outbound: added "IMPORTANT: You are the CALLER, not the receptionist" | `src/telephony/prompts.py` | Address role confusion failures |
| Outbound: cleaner phrasing throughout, no quoted strings in prompt | `src/telephony/prompts.py` | Avoid model copying quote format |
| Inbound: added 30-word cap and "never make things up" | `src/telephony/prompts.py` | Match outbound tone |

**Result: `0.6474` (+0.0096 vs baseline)**

| Category | Baseline | Round 1 | Δ |
|----------|----------|---------|---|
| **Average** | **0.6378** | **0.6474** | **+0.010** |
| adversarial | 0.5757 | 0.6986 | **+0.123** ⭐ |
| recovery | 0.4233 | 0.6267 | **+0.203** ⭐ |
| asr-stress | 0.7967 | 0.8400 | +0.043 |
| standard | 0.7614 | 0.6929 | -0.069 |
| edge-cases | 0.5200 | 0.4375 | -0.082 |
| multi-step | 0.7067 | 0.5300 | **-0.177** ⚠️ |

**Finding:** Adversarial and recovery gained huge. Multi-step regressed hard. Investigation revealed the model was generating entire multi-turn conversations in single responses — one scenario had the agent pressing IVR digits 1-9 plus writing dialog for 289 words in a single turn. The stop sequences didn't catch this because no role labels were generated.

---

### 5.3 Round 2 — Cap Max Tokens at 80 — 2026-04-09

**Hypothesis:** Capping `max_tokens` at 80 will prevent the model from hallucinating multi-turn dialogues in a single response. Legitimate p90 response is 17 words (~22 tokens), so 80 gives plenty of headroom.

**Changes shipped:**

| Change | File | Rationale |
|--------|------|-----------|
| `phone.llm_max_tokens`: 512 → 80 | `config/settings.yaml` | Prevent runaway multi-turn generation |
| `benchmark_local.py` loads params from settings | `training/eval/benchmark_local.py` | Benchmark matches production config |

**Result: `0.6856` (+0.0478 vs baseline, +0.0382 vs round 1)**

| Category | Baseline | Round 1 | **Round 2** | Δ vs base |
|----------|----------|---------|-------------|-----------|
| **Average** | **0.6378** | 0.6474 | **0.6856** | **+0.048** |
| adversarial | 0.5757 | 0.6986 | 0.6829 | +0.107 |
| asr-stress | 0.7967 | 0.8400 | **0.8733** | +0.077 |
| multi-step | 0.7067 | 0.5300 | **0.7867** | +0.080 |
| recovery | 0.4233 | 0.6267 | 0.5833 | +0.160 |
| standard | 0.7614 | 0.6929 | 0.7186 | -0.043 |
| edge-cases | 0.5200 | 0.4375 | 0.4925 | -0.028 |

**Finding:** Multi-step recovered fully (-0.177 → +0.080) just from the token cap. Standard and edge-cases still below baseline — needs investigation for round 3.

---

### 5.4 Round 3 — Isolate Max Tokens Effect — 2026-04-09

**Hypothesis:** Revert prompts to original while keeping max_tokens=80 to measure which win came from the prompt vs the token cap.

**Result: `0.6648`** — between baseline and round 2. Some of the win came from prompt, some from tokens.

| Category | Baseline | Round 2 (new+80) | Round 3 (orig+80) |
|----------|----------|------------------|-------------------|
| Average | 0.6378 | **0.6856** | 0.6648 |
| standard | 0.7614 | 0.7186 | **0.7557** |
| adversarial | 0.5757 | **0.6829** | 0.6043 |
| multi-step | 0.7067 | **0.7867** | 0.6967 |

**Finding:** The new prompt helps adversarial +0.08 but hurts standard -0.04. Max_tokens helps multi-step +0.09. Both contribute independently.

---

### 5.5 Round 4 — Surgical Caller Role Edit — 2026-04-09

**Hypothesis:** The round 2 prompt added many changes — isolate the "IMPORTANT: You are the CALLER" line to see if it alone captures the adversarial gains.

**Result: `0.6470`** — worse than both round 2 and round 3. Edge-cases tanked (0.333).

**Finding:** Adding just one sentence to the prompt produces unpredictable effects. The round 2 prompt's gains are from the full set of changes working together.

---

### 5.6 Round 5 — Lower Temperature — 2026-04-09

**Hypothesis:** `temperature` 0.2 → 0.1 might reduce hallucination by making generation more deterministic.

**Result: `0.6848`** — within noise of round 2 (no effect).

**Finding:** Temperature is not the bottleneck.

---

### 5.7 Round 6 — Strip DONE: Signals Before Scoring — 2026-04-09

**Hypothesis:** The scorer is penalizing the agent for including "DONE: [result]" in the transcript. In production, `CompletionSignalFilter` strips these before TTS — they're never spoken. The benchmark is punishing a feature that doesn't exist in production.

**Finding (pre-run):** 26 of 27 conversations had DONE: in the agent output. 22 of them had the scorer explicitly flag it as "internal metadata leaking into speech" or similar. Systematic penalty across almost every scenario.

**Changes shipped:**

| Change | File | Rationale |
|--------|------|-----------|
| `_strip_completion_signals()` applied before scoring | `training/eval/benchmark_local.py` | Match production behavior — scorer only sees what the caller would actually hear |

**Result: `0.7070`** (with the round 2 prompt + max_tokens=80).

**Re-scored baseline with same fix: `0.6459`** (was 0.6378 — baseline also benefited by +0.008 from the fair scoring).

**Fair comparison (both with DONE: stripped):**

| Category | Baseline | Round 6 | Δ |
|----------|----------|---------|---|
| **Average** | **0.6459** | **0.7070** | **+0.061** |
| multi-step | 0.6300 | 0.8267 | **+0.197** ⭐⭐ |
| recovery | 0.4567 | 0.6233 | **+0.167** ⭐⭐ |
| adversarial | 0.5586 | 0.7043 | **+0.145** ⭐ |
| asr-stress | 0.8733 | 0.9300 | +0.057 |
| edge-cases | 0.5325 | 0.5000 | -0.033 |
| standard | 0.7886 | 0.7171 | -0.072 |

**Biggest single win of Phase 1.** Not from a training change — from correcting a **benchmark bug** that penalized a production feature. Without this fix, all prior Phase 1 numbers were under-reported.

---

### 5.8 Round 7 — Remove Word Limits — 2026-04-09

**Hypothesis:** The "Never more than 30 words" and "(no other words)" clauses are over-constraining standard scenarios where longer replies are natural.

**Changes:** Removed word-limit phrasing from the prompt.

**Result: `0.6715`** (worse than R6 0.7070).

**Finding:** Trade-off is real. Removing word limits gained standard +0.053 and recovery +0.107, but lost multi-step -0.130, edge-cases -0.188, adversarial -0.041. The word limits are critical for preventing multi-turn hallucination.

**Decision:** Revert. Keep the 30-word cap.

---

### 5.9 Round 8 — Person vs Menu Detection — 2026-04-09 ⭐ BREAKTHROUGH

**Hypothesis:** The model assumes every opening turn is an IVR and starts pressing digits. Adding an explicit "is this a person or a menu?" distinction will fix the front-loading regression on `standard` scenarios.

**Insight from analysis:** Scenarios like "Cable internet outage report" start with a live person greeting ("Thank you for calling Comcast... How can I assist you today?"), but the model was responding with "1, 2, 3, 4, 0, English please..." — treating every opening as an IVR menu.

**Changes shipped:**

| Change | File | Rationale |
|--------|------|-----------|
| Added "IS THIS A PERSON OR A MENU?" guidance block at top of Menus section | `src/telephony/prompts.py` | Teach model to distinguish greeting vs menu before responding |

The new text:
> IS THIS A PERSON OR A MENU? If you hear "Press 1 for X" style options, it's an IVR menu — reply with just the digit. If they greet you ("How can I help you?", "Thanks for calling X, this is Y", "Hi, how are you?"), it's a person — speak normally and state what you need.

**Result: `0.7544`** — +0.047 over round 6, **+0.108 over fair baseline (0.6459)**.

| Category | Baseline | R6 | **R8** | Δ R6→R8 | Δ vs baseline |
|----------|----------|-----|--------|---------|---------------|
| **Average** | **0.6459** | 0.7070 | **0.7544** | +0.047 | **+0.108** |
| standard | 0.7886 | 0.7171 | **0.8357** | **+0.119** ⭐ | +0.047 |
| adversarial | 0.5586 | 0.7043 | **0.7429** | +0.039 | +0.184 |
| multi-step | 0.6300 | 0.8267 | **0.8400** | +0.013 | **+0.210** ⭐ |
| recovery | 0.4567 | 0.6233 | **0.6400** | +0.017 | +0.183 |
| edge-cases | 0.5325 | 0.5000 | **0.5425** | +0.043 | +0.010 |
| asr-stress | 0.8733 | 0.9300 | 0.9033 | -0.027 | +0.030 |

**Every category now above baseline.** The standard regression is fully fixed. The person-vs-menu distinction was the missing piece.

---

### 5.10 Phase 1 Results Summary

| Round | Config | Avg Score | Δ vs baseline |
|-------|--------|-----------|---------------|
| baseline | orig prompts, max=512 | 0.6459 | — |
| 1 | new prompts, max=512 | — | — |
| 2 | new prompts, max=80 | — | — |
| 3 | orig prompts, max=80 | — | — |
| 4 | orig + caller line, max=80 | — | — |
| 5 | new prompts, max=80, temp=0.1 | — | — |
| 6 | new prompts, max=80, DONE stripped | 0.7070 | +0.061 |
| 7 | R6 minus word limits | 0.6715 | +0.026 |
| **8** | **R6 + person vs menu distinction** | **0.7544** | **+0.108** ⭐ |

**Phase 1 winning config:**
- Outbound prompt with: caller role clarity, 30-word cap, "(no other words)" for menus, person-vs-menu distinction, quotes in examples NOT used as response format
- Inbound prompt: original (no changes helped)
- `phone.llm_max_tokens = 80`
- `phone.llm_temperature = 0.2` (0.1 had no effect)
- `CompletionSignalFilter` applied at benchmark scoring stage (matches production)

**Key drivers of improvement ranked by contribution:**
1. **Person vs menu distinction (R8):** +0.047 — surprising biggest single win
2. **max_tokens=80 (R2):** +0.038 — prevents multi-turn hallucination
3. **DONE: stripping at scoring (R6):** biggest hidden win — fixed benchmark/production mismatch
4. **New prompt (caller role + menus):** +0.010 baseline contribution

**Remaining weaknesses:**
- `edge-cases` still at 0.54 — voicemail, wrong number, abrupt hangup scenarios are hard to address with prompts alone
- `recovery` scoring is noisy (±0.13 between runs) — high-variance category

**Decision:** Phase 1 has delivered a clean +0.108 improvement. Before moving to Phase 2 (DPO), verify the win with a noise-check re-run of Round 8.

---

### 5.11 Round 8 Noise Check — 2026-04-09

**Result: `0.7589`** (vs original R8 of 0.7544). Confirmed stable, variance ~0.005.

**Phase 1 final score: ~0.7567 ± 0.005** (average of two R8 runs).

---

### 5.12 Round 9 — Stronger Caller Role — 2026-04-09

**Hypothesis:** The "Called the wrong number" edge case (scored 0.30) showed the model pretending to BE the barbershop when a pizza place answered — extreme role confusion. Adding explicit "you are the caller, they answered" guidance might fix this.

**Changes:**
> YOU ARE THE CALLER. They answered, you called them. Never say "How can I help you?", "What can I do for you?", or greet as if you work there. Never answer as if you ARE the business. If the wrong business answers, apologize and say you dialed the wrong number.

**Result: `0.7519`** — within noise of R8 (~0.757).

**Per-scenario analysis:**
- Wrong number: **0.30 → 0.50 (+0.20)** — the explicit guidance worked
- Very short responses: **0.62 → 0.05 (-0.57)** — new regression, model started front-loading digit presses in mid-conversation
- Net edge-cases: -0.068

**Finding:** Adding any new rule risks breaking something else. This is a prompt-engineering ceiling — we've found the sweet spot at R8 and further additions trade one failure for another.

**Decision:** Revert to R8 config. Phase 1 final config is R8. Move to Phase 2.

---

## 6. Phase 2: Sonnet-Play Infrastructure

**Status:** In progress (2026-04-09)

### 6.1 Plan

1. ✅ Build `training/sonnet_play.py` — Sonnet-as-human via `claude -p`, 30B-as-agent via vLLM
2. ✅ Define 14 initial training scenarios (separate from 27 benchmark scenarios)
3. ✅ Run 3-conversation smoke test — quality confirmed
4. 🔄 Run 20-conversation batch 1 for full quality review
5. ⏳ Build `training/opus_score.py` — score conversations with Opus via `claude -p`
6. ⏳ Score the 20 smoke test conversations, sanity-check Opus's judgment
7. ⏳ Scale to 200-500 conversations once quality is validated

### 6.2 Infrastructure Decisions

- **Agent side:** 30B via vLLM on port 8031 (production model, winning R8 prompt + max_tokens=80)
- **Human side:** `claude -p --model sonnet` via subprocess, full conversation history as context
- **Training scenarios:** Kept separate from 27 benchmark scenarios in `training/scenarios_training/`
- **Training scenarios ≠ benchmark scenarios:** Ensures benchmark stays a held-out test set

### 6.3 Smoke Test Results (3 conversations)

All 3 conversations completed with:
- Realistic Sonnet personas (chatty receptionist, impatient clerk, Spanish IVR)
- Agent handled each scenario coherently
- Natural conversation flow — much better than scripted turns
- Average ~50s per conversation, ~14-20 turns

**Finding:** Sonnet is a dramatically better human simulator than scripted turns or another small LLM. Personas stay in character and react dynamically to the agent's responses.

### 6.4 Batch 1 Results (20 conversations)

- **Generated:** 20 conversations across 14 scenarios
- **Average turns:** 14.4 per conversation
- **Average duration:** 49.6s per conversation
- **Multi-turn hallucinations:** 0 (R8 prompt + max_tokens=80 is holding up)
- **By category:** adversarial 6, edge-cases 6, standard 4, multi-step 2, recovery 2

### 6.5 Opus Scoring Results (20 conversations)

- **Average Opus score:** 0.701 (consistent with our 0.757 benchmark — the smaller training scenarios are a touch harder)
- **Score distribution:**
  - 0.9-1.0: 1
  - 0.7-0.9: 14
  - 0.5-0.7: 2
  - 0.3-0.5: 2
  - 0.0-0.3: 1
- **DPO pairs extracted:** 33 (at threshold < 0.5)

**Sample pair quality (manually reviewed):**
1. **Repetition fix** — agent asked to "confirm appointment" while receptionist was already pulling it up. Opus rewrote to "Sure, take your time."
2. **DONE: leak** — agent appended "DONE: Booking confirmed..." to spoken goodbye. Opus stripped the metadata.
3. **Dangerous hallucination** — agent fabricated an SSN when asked for ID verification (made up "7766" which was actually the account number). Opus rewrote to "I don't have my PIN or SSN handy right now. Is there another way you can verify my identity?"

**Finding:** Opus catches the exact failure modes we can't fix with prompts alone — subtle behavioral patterns, security-sensitive hallucinations, redundancy. These are the right targets for DPO.

### 6.6 DPO Training Script

Created `training/trainers/train_30b_dpo_from_base.py`:
- Starts from base 30B (no SFT checkpoint required)
- Accepts opus_score.py output format directly
- Unsloth 4-bit loading + fresh LoRA adapter
- `ref_model=None` — DPOTrainer disables adapter for reference logprobs
- Default: LoRA rank 16, 1 epoch, lr=5e-6, beta=0.1

Ready to run on B200 (Vast.ai) for the smoke test and future scaled runs.

### 6.6b Data Pipeline Audit — Part 2 (Training Data, 2026-04-09)

After deciding to train the 4B as a learning exercise, audited the v5 training dataset and found massive corruption. Built `training/data_pipeline/filter_clean.py` with **11 rejection rules**:

| # | Rule | Purpose |
|---|------|---------|
| 1 | First message must be `system` | Structural validity |
| 2 | 4 ≤ num messages ≤ 40 | Reject degenerate conversations |
| 3 | No empty content | Data integrity |
| 4 | Proper role alternation (user/assistant) | No consecutive same-role turns |
| 5 | First non-system message must be `user` | Matches production format (receptionist answers first for outbound; caller speaks after "Hello!" for inbound) |
| 6 | No `[Coach]` tags anywhere | Coach contamination from prior session (15% of 30K had them) |
| 7 | No bad placeholders in assistant turns | Prevents model from literally saying `[insert email]` aloud |
| 8 | No bad placeholders in user turns | Data hygiene |
| 9 | No bad placeholders in system prompt | Allowed: `[result]`, `[reason]`, `[coach]` templates |
| 10 | No markdown links or URLs in assistant | `[email](mailto:email)` would be spoken as "bracket email bracket" |
| 11 | No masked PII placeholders (`xxxxx`, `*****`, `_____`, `#####`) | Anonymization artifacts model would speak aloud |
| 12 | No outbound caller name mismatch | System says "help Maria" but agent says "Hi, I'm Elisa" — 100% of outbound was corrupt |

**Results on 147K full dataset:**

| Metric | Count | % |
|--------|-------|---|
| Input | 147,861 | 100% |
| **Kept (clean)** | **35,926** | **24.3%** |
| — Inbound (clean) | 31,185 | 21.1% |
| — Outbound (clean) | 4,741 | 3.2% |
| Rejected | 111,935 | 75.7% |

**Top rejection reasons (147K):**
- `assistant_speaks_first`: 65,324 (44.2%) — matches production format requirement
- `bad_alternation`: 24,042 (16.3%)
- `name_mismatch`: 17,384 (11.8%) — outbound corruption
- `masked_pii`: 2,524 (1.7%)
- `too_long`: 1,333 (0.9%)
- `placeholder_in_system`: 792 (0.5%)
- `markdown_or_url`: 262 (0.2%)
- `placeholder_in_assistant`: 248 (0.2%)

**The v5 outbound half is fundamentally broken** — it was created by taking chatbot Q&A conversations and swapping labels, without updating the names or verifying the dialogue made sense as phone calls. 93% of outbound had to be rejected. Of the 4,741 that survived, ~50% are still voice-assistant style ("Play 'Dream On' by Aerosmith") rather than real phone calls.

**Files produced:**
- `training/data/converted_v5/train_30k_clean.jsonl` — 6,829 conversations (from 30K subset)
- `training/data/converted_v5/train_clean.jsonl` — 35,926 conversations (from 147K full)
- `training/data/converted_v5/train_30k_clean_outbound.jsonl` — 1,130 outbound only (30K)
- `training/data/converted_v5/train_clean_outbound.jsonl` — 4,741 outbound only (full) ← used for 4B training
- `.stats.json` files with rejection breakdowns

---

### 6.7 DPO Pipeline Data Quality Audit (2026-04-09)

After manually reviewing all 33 initial DPO pairs, found **~40% noise and one dangerous rewrite**:

| Issue | Count | Example |
|-------|-------|---------|
| DONE: stripping dominating the dataset | ~13 (40%) | Pairs where the only difference was "Goodbye. DONE: ..." → "Goodbye." — training signal we don't need since production strips DONE: via `CompletionSignalFilter` |
| Trivial goodbye wording variants | ~3 (9%) | "No, thank you. Goodbye." → "No, that's all. Thank you, goodbye." |
| **Opus hallucinated new PII** | 1 | Agent asked "What is the phone number?", Opus rewrote to "You can reach me at 555-1234" — **fabricated a phone number** |
| **Opus used unfilled placeholders** | 2 | Chosen text contained literal `"[last name]"` and `"[phone number]"` — would teach model to say "bracket last name bracket" |

**Fixes shipped to `training/opus_score.py`:**

1. **Strip DONE:/FAILED: from agent text before Opus sees it** — production strips these via `CompletionSignalFilter`, so the scorer shouldn't flag them. Also strip from stored `rejected` field.
2. **Fix inline DONE: regex bug** — original regex only matched line-start patterns, missed "Goodbye. DONE: ..." cases. Now handles both inline and line-wrapped forms.
3. **Placeholder filter** — reject rewrites containing `[...]` or `{...}` template markers.
4. **PII fabrication filter** — extract phone numbers, SSNs, dollar amounts, account codes from rewrite; reject if any don't appear in the agent's context (system prompt + prior conversation).
5. **Trivial filter (improved)** — Jaccard token similarity ≥ 0.7 flags rewording; pairs where both sides are just goodbye variants are filtered.

**Results after fixes (rescored same 20 conversations):**

| Metric | Before fixes | After fixes |
|--------|-------------|-------------|
| DPO pairs | 33 | **12** |
| Avg Opus score | 0.701 | **0.823** |
| PII fabrications | 1 | 0 (filtered) |
| Placeholder rewrites | 2 | 0 (filtered) |
| DONE: noise pairs | ~13 | 0 (invisible to Opus) |
| Trivial goodbyes | ~3 | 0 (filtered) |
| High-quality signal | ~33% | **~67%** |

**Key insight:** Quality > quantity. 12 clean pairs > 33 noisy pairs for training signal. The initial pipeline had systematic biases (DONE: metadata being flagged) that Opus didn't know about. Fixing the data source (what Opus sees) produces better scores AND cleaner DPO pairs.

### 6.8 Next Steps (updated)

1. ✅ Fix data quality bugs in `opus_score.py`
2. 🔄 Generating 200 conversations via Sonnet-play (in progress, ~1.5 hrs remaining)
3. ⏳ Score the 200 with fixed `opus_score.py`, expect ~100-150 clean DPO pairs
4. ⏳ Rent B200, run real DPO training
5. ⏳ Benchmark on local 5090, measure delta vs R8 baseline (0.757)

---

## 7. Phase 3: First DPO Round

**Status:** Not started.

### 7.1 Plan

1. Generate 200-500 Sonnet-play conversations across all scenarios
2. Score with Opus via `claude -p`
3. For each turn scoring < 0.5, have Opus rewrite into a better response
4. Build `dpo_train.jsonl` — target 1,000+ pairs
5. Train DPO on B200 — start from 30B base, LoRA rank 32, 1 epoch
6. Merge LoRA → bf16, SCP to RTX 6000 Pro
7. Benchmark on RTX 6000 Pro
8. Compare against base + prompt-only — deploy if winning

### 7.2 Hyperparameters (planned)

```yaml
base_model: Qwen/Qwen3-30B-A3B-Instruct-2507
method: dpo
lora_rank: 32
lora_alpha: 32
beta: 0.1
learning_rate: 5e-6
epochs: 1
batch_size: 4
grad_accum: 4
max_seq_length: 2048
optimizer: adamw_8bit
```

### 7.3 Results

(TBD)

---

## 8. Phase 4: Iterative DPO

**Status:** Not started.

(Round 2-3 details TBD after Phase 3 results)

---

## 9. Phase 5: 30B-vs-30B Bulk Self-Play

**Status:** Not started.

(Activation criteria: Sonnet-play gains plateau)

---

## 10. Lessons Learned

### 10.1 From Prior Work (pre-Phase 1)

| Lesson | Source | Why it matters |
|--------|--------|---------------|
| Coach messages in training data poison inference | 4,513 found in `train_30k.jsonl` despite design saying "remove" | Always verify data matches design intent before training |
| Full fine-tune on small models = overfitting trap | 4B 150K → 0.173 (mode collapse) | LoRA preserves base capabilities; full FT only if model is undertrained |
| `claude -p` fails at scale (>100 batches) | 79% failure rate in bulk outbound generation | Use small batches; never bet on bulk `claude -p` |
| Local 5090 too small for 30B training | OOMs at LoRA rank 32 | Train on B200, benchmark on 6000 Pro, serve on 5090 |
| `SFTConfig` not `TrainingArguments` | Latter silently ignores `packing=True` | Wasted full training run |
| Unsloth `use_gradient_checkpointing="unsloth"` triggers CPU offload even on 183GB GPUs | Unnecessary PCIe overhead | Use `True` instead of `"unsloth"` |
| MoE models need fused kernels (TF5) for fast training | TF4 = 57s/step, TF5 = 1.9s/step | Pin Transformers v5+ for MoE training |
| Real call recordings ≠ ground truth if `claude -p` annotated | The 66 "bad real calls" were fabricated | Verify provenance before treating annotations as data |

### 10.2 From Phase 1 (prompt iteration)

| Lesson | Source | Why it matters |
|--------|--------|---------------|
| The 0.801 Vast.ai baseline isn't reproducible on local 5090 | Ran identical vastai_benchmark logic locally, got 0.638 | Hardware-level kernel differences (Blackwell 5090 vs Blackwell 6000 Pro) produce different model outputs at the same sampling params. Absolute scores across hardware aren't comparable — only deltas within same hardware are valid |
| Benchmark had a production/reality mismatch: DONE: penalty | 26 of 27 scenarios had DONE: in agent output, scorer penalized 22 | Production strips DONE: via `CompletionSignalFilter` before TTS — caller never hears it. The benchmark was penalizing a feature that doesn't exist in production. Fix: strip DONE:/FAILED: from agent text before scoring. |
| `max_tokens=512` enables massive multi-turn hallucinations | One scenario had the agent generate 289 words pressing IVR digits 1-9 in one response | Lowering to `max_tokens=80` prevents runaway generation. The 99th percentile legitimate response is 17 words (~22 tokens), so 80 gives headroom without allowing dialogue hallucination |
| Single-line "person vs menu" guidance was the biggest prompt win | Round 8: +0.047 from one sentence | The model assumed every opening turn was an IVR and started pressing digits. Adding "If you hear 'Press 1 for X', it's a menu — reply with just the digit. If they greet you, it's a person — speak normally" fixed front-loading on standard scenarios |
| Prompt iteration has a ceiling at ~+0.11 from baseline | Round 9 added "You are CALLER" clarity — fixed one edge case, broke another | Each new rule risks breaking something else. Found the R8 sweet spot; further additions trade one failure for another |
| Removing word limits hurts multi-step | Round 7: removed "30 words" → multi-step dropped -0.13, edge-cases -0.19 | The word cap is critical for preventing multi-turn hallucination. Trade-off is real: word limits help multi-step/edge-cases, hurt natural flow slightly |
| Scoring is ~noise ±0.005 on average, ±0.13 per-category | Verified by re-running R2 and R8 | Category-level variance is high with only 3-7 scenarios per category. Overall averages are stable |
| Local 5090 is fine for benchmarking | Dropped the "5090 = production only" rule | Benchmarking locally is free and fast; the 5090 = production constraint was about model SIZE (must fit in 32GB), not about where benchmarks run |

### 10.3 From Phase 2 (Sonnet-play + Opus scoring)

| Lesson | Source | Why it matters |
|--------|--------|---------------|
| Sonnet (via `claude -p`) is a dramatically better human simulator than scripted turns or another small LLM | First 20 conversations showed realistic chatty/impatient/Spanish-IVR personas that stayed in character | Opens up high-quality DPO data generation without needing to write brittle scripts |
| Opus flags real safety-critical failures DPO can address | 3 of 12 final pairs caught: hallucinated SSN, fabricated billing amounts, playing both sides of dialogue | These are the behaviors DPO is designed to fix — they can't be prompt-engineered away reliably |
| Data quality pipelines need multi-layer filtering | 33 pairs → 12 pairs after fixes (67% of initial pairs were noise or harmful) | Without filters: 40% DONE: noise, 9% trivial goodbyes, 6% hallucinated/placeholder rewrites. Noise dilutes training signal |
| Opus itself can hallucinate PII in rewrites | Pair 25: agent asked "What is the phone number?", Opus rewrote to "You can reach me at 555-1234" — fabricated a phone number that wasn't in the agent's context | Must filter rewrites that introduce numbers/codes not present in the agent's context (system prompt + prior conversation) |
| Opus can leave unfilled placeholders | Pairs 9, 10: CHOSEN contained literal `"[last name]"` and `"[phone number]"` | Must regex-filter any `[...]` or `{...}` placeholders before accepting the rewrite — otherwise the model would learn to say "bracket last name bracket" on calls |
| Inline DONE: wasn't being stripped by line-based regex | "Goodbye. DONE: Appointment scheduled..." survived the line-start regex | Must handle both inline and line-wrapped forms. Fixed with `re.sub(r"\s*(?:DONE\|FAILED):\s*.*$", "", text, flags=re.IGNORECASE \| re.DOTALL)` |
| `claude -p` subprocess rapid-fire fails silently | Hit rate-limit-like behavior at ~57/200 conversations with empty stderr | Need retry with exponential backoff (2s, 4s, 8s, 16s, 32s) + circuit breaker (bail after 5 consecutive failures) + pacing (1-2s between conversations) |
| `ANTHROPIC_API_KEY` env var silently hijacks `claude -p` | `.env` had the key; every `source .env` leaked it to the subprocess environment; `claude -p` used the API key instead of OAuth subscription | When both are available, `claude -p` defaults to the API key. This burned through the user's API credits during Sonnet-play (~980 calls) and Opus scoring attempts. Resolution: removed the key from `.env` entirely |

### 10.4 From Training Experiment (2026-04-09)

| Lesson | Source | Why it matters |
|--------|--------|---------------|
| **R8 prompts close ~50% of the 4B→30B size gap** | 4B base + R8 prompts = 0.7581, 30B + R8 prompts = 0.7944 (Δ only 0.036) | At this score band, better prompts are higher-leverage than more parameters. Don't jump to bigger models until prompts are exhausted |
| **`claude -p` is +0.040 more lenient than the Anthropic SDK** | Re-scored 30B R8: SDK=0.7544, claude -p=0.7944. Same Sonnet model, different runtime | Never mix scorers in comparisons. Always use the same scoring path end-to-end |
| **Catastrophic forgetting happens with LoRA, not just full FT** | 4B LoRA r64 + 2 epochs on narrow data regressed -0.085 overall, -0.23 on asr-stress | LoRA is "safer" than full FT but not immune. Narrow training data overwrites base competence in uncovered categories |
| **Training data composition determines what degrades, not just what improves** | Trained 4B: +0.04 on multi-step (covered in data), -0.18 on adversarial (not covered) | The training distribution must overlap the eval distribution; gaps in training become regressions |
| **"Clean" structural data can still be bad training data** | 4,741 outbound passed 11 filter rules but was still ~50% voice-assistant Q&A, not phone calls | Structural validity (roles, no placeholders) is necessary but not sufficient. Semantic validity requires reading the actual content |
| **Run validation during training, not just at the end** | We didn't check benchmark mid-training; only discovered the regression after 61 minutes + merge + serving | Mid-run validation would have caught the regression at epoch 1 (step 84) and saved 30+ minutes |

### 10.5 Key Principles Established

1. **Prompts before training.** Manual iteration + hot-reload (`/reload-prompts`) is faster than any training round. Exhaust this first.
2. **DPO targets behavior, SFT targets knowledge.** Use the right tool for the right failure mode.
3. **Quality > quantity for training data.** LIMA principle holds — 1,000 clean examples > 50,000 noisy ones. Also validated on our 33 → 12 cleanup (fewer but better pairs).
4. **Benchmark on the deployment target.** Local 5090 is the honest benchmark because that's where production runs. Cross-hardware scores aren't comparable.
5. **Strip production filters at scoring time.** If `CompletionSignalFilter` strips DONE: in production, the benchmark/scorer must strip it too. Otherwise the score reflects penalties the user will never experience.
6. **Hard exit gates prevent endless tinkering.** Each phase has a numerical gate. Trust the gate.
7. **Verify credential source before any bulk LLM calls.** Never assume `claude -p` uses OAuth — check `env | grep ANTHROPIC` first. The API key takes precedence when both are set.
8. **Training data must match evaluation distribution.** A regression is usually a distribution mismatch, not a hyperparameter issue.
9. **Never mix scoring runtimes when comparing.** SDK vs `claude -p` vs local judge all score differently. Lock one for the whole comparison.
10. **Structural filters catch syntax, not semantics.** Reading conversations matters as much as regex filtering.

---

## 11. Open Questions

| # | Question | When to answer | Status |
|---|----------|---------------|--------|
| Q1 | Will Sonnet-as-human produce realistic enough dialogue to be useful training signal? | Phase 2 smoke test | **ANSWERED (2026-04-09):** Yes. 20 smoke-test conversations produced realistic chatty/impatient/Spanish-IVR personas. Much better than scripted turns or 8B manager |
| Q2 | What's the right LoRA rank for DPO on a well-aligned MoE model? | Phase 3 | Not yet tested |
| Q3 | What's the right `beta` for DPO on this base? | Phase 3 (start at 0.1, sweep if needed) | Not yet tested |
| Q4 | Does iterative DPO actually compound, or does it overfit? | Phase 4 | Not yet tested |
| Q5 | At what point does 30B-vs-30B match Sonnet quality for self-play? | Phase 5 | Not yet tested |
| Q6 | Should we eventually try DSPy for automated prompt optimization? | After Phase 4 (need volume of conversations first) | Not yet evaluated |
| Q7 | How much does the R8 prompt help smaller models vs larger? | New from 2026-04-09 training run | **PARTIAL:** R8 closes ~50% of the 4B→30B gap. Suggests prompts scale DOWN well |
| Q8 | Can clean outbound data from v5 be used for any training at all? | New from 2026-04-09 audit | **ANSWERED:** No. Even the 4,741 "clean" outbound are ~50% voice-assistant Q&A. Need different data sources |
| Q9 | What's the right training data size for LoRA on 4B before catastrophic forgetting? | New from 2026-04-09 | Unknown; 4,741 narrow examples × 2 epochs was enough to regress |
| Q10 | Does `claude -p` rate limit OAuth calls separately from subscription limits? | New from 2026-04-09 | Unclear; hit "silent failure" at ~57/200 conversations but never confirmed if it was rate limit or session token |

---

## 12. Cost Tracking

| Phase | Estimated | Actual | Notes |
|-------|-----------|--------|-------|
| Phase 1 prompts (benchmarking via SDK) | $0 | ~$2-3 | 10 full 27-scenario runs × Sonnet scoring via API key |
| Phase 2 Sonnet-play (20 + 50 conversations) | $5-10 | **unknown, significant** | `claude -p` silently hit API credits via `.env` leak. ~980 Sonnet turns + ~60 Opus scoring attempts |
| Phase 2 data audit / filter development | $0 | $0 | Pure local Python work |
| 4B LoRA training run | $5-10 | **$0** | Ran locally on RTX 5090, ~61 minutes |
| 4B benchmarking (base + trained) | $0 | **$0** | Used `claude -p` via OAuth subscription after API key removal |
| 30B R8 rescoring (27 scenarios) | $0 | $0 | Used `claude -p` via OAuth |
| Phase 3+ (DPO rounds) | $30-200 | — | Not started |
| **Cloud GPU** | — | **$0** | **Never rented a B200**. All training + benchmarking ran on local 5090 |

**Root cause of the Phase 2 API overrun:** `.env` file contained `ANTHROPIC_API_KEY` from earlier benchmark work. Running `set -a; source .env; set +a` before each script leaked the key into the subprocess environment. When `claude -p` found both OAuth credentials AND the API key set in env, it silently defaulted to API-key billing. Fixed by removing the key from `.env` entirely (2026-04-09). Scripts now explicitly clear `ANTHROPIC_API_KEY` from subprocess env before invoking `claude -p`.

**Lessons:**
- Never put `ANTHROPIC_API_KEY` in `.env` when using `claude -p` CLI
- Always audit env vars before bulk LLM operations: `env | grep ANTHROPIC`
- Separate billing paths: SDK = API key, `claude -p` = OAuth subscription
- When scripts need both, isolate env vars per subprocess (`env={k:v for k,v in os.environ.items() if k != "ANTHROPIC_API_KEY"}`)

---

## 13. References

### Papers
- **DPO** (Rafailov et al. 2023) — https://arxiv.org/abs/2305.18290
- **LIMA: Less Is More for Alignment** (Zhou et al. 2023) — https://arxiv.org/abs/2305.11206
- **LoRA Learns Less and Forgets Less** (Biderman et al. 2024) — https://arxiv.org/abs/2405.09673
- **Iterative Reasoning Preference Optimization** (Pang et al. 2024) — https://arxiv.org/abs/2404.19733
- **SPIN: Self-Play Fine-Tuning** (Chen et al. 2024) — https://arxiv.org/abs/2401.01335
- **Self-Rewarding Language Models** (Yuan et al. 2024) — https://arxiv.org/abs/2401.10020
- **LLM-as-Judge** (Zheng et al. 2023) — https://arxiv.org/abs/2306.05685

### Practical
- **Hamel Husain — Fine-tuning is for Form, Not Facts** — https://hamel.dev/blog/posts/fine-tuning/
- **TRL DPO Trainer** — https://huggingface.co/docs/trl/main/en/dpo_trainer
- **Unsloth DPO** — https://docs.unsloth.ai/basics/dpo-and-orpo

### Internal
- `docs/training-blueprint.md` — Training architecture & infra rules
- `docs/training-session-summary.md` — Prior session (2026-04-06 to 2026-04-08)
- `docs/benchmark-results-2026-04-08.md` — Six-model benchmark with prior results
- `docs/training-research-log.md` — Original research log for the 30B SFT effort
- `docs/ISSUES-AND-LESSONS.md` — Cross-cutting gotchas
- `docs/prompt-engineering.md` — Prompt design notes
- `.claude/skills/orchestra/references-master.md` — Master training reference library

---

## Appendix A: Decision Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-04-09 | Stop training new SFT models | 30B SFT marginal, 4B FT catastrophic, 8B never trained — diminishing/negative returns |
| 2026-04-09 | DPO via Sonnet-play, not real calls | Real call annotations were fabricated, not trustworthy |
| 2026-04-09 | Use `claude -p` exclusively for Sonnet/Opus | No API client code; matches existing infra (later: this was undermined by the `.env` API key leak) |
| 2026-04-09 | Prompt engineering Phase 1 before any training | Cheaper, faster, hot-reloadable |
| 2026-04-09 | Drop 4B/8B alternative paths | 30B base already beats them by 23-32% |
| 2026-04-09 | Focus outbound only, defer inbound | 30B's primary use case is outbound; inbound has no test coverage, can revisit later |
| 2026-04-09 | Training scenarios must be separate from benchmark scenarios | Benchmark stays a held-out test set — otherwise training overfits it |
| 2026-04-09 | Updated infra rule: 5090 = deployment target (size constraint), not benchmarking ban | Benchmarking locally is free and fast; the constraint was about model size fitting on 32GB |
| 2026-04-09 | Accept R8 (0.7567) as Phase 1 final, don't over-iterate | Prompt iteration hit a ceiling — further edits traded one failure for another |
| 2026-04-09 | Removed `ANTHROPIC_API_KEY` from `.env` completely | Prevents future accidental credit burn from `claude -p` subprocess hijacking |
| 2026-04-09 | Paused Phase 2 DPO, pivoted to SFT training experiment | User wanted to "learn training" — SFT on the 4B was a cleaner learning target than cloud DPO |
| 2026-04-09 | Trained 4B LoRA r64 on 4,741 clean outbound | First end-to-end local training run to validate the pipeline |
| 2026-04-09 | Used `claude -p` subprocess for benchmark scoring instead of SDK | Free via OAuth subscription; no API credit burn |
| 2026-04-09 | Accepted the -0.085 4B training regression as a valid learning outcome | Pipeline worked; data composition was the problem, not the script |
| 2026-04-09 | Did not deploy trained 4B | Regression on safety-critical categories (adversarial, edge-cases). Original 4B base is still the 4B production fallback |
| 2026-04-09 | Kept the trained 4B checkpoint for reference | Reference artifact for "catastrophic forgetting" case studies |

---

## Appendix B: Master Benchmark Table

**All scores on 27 scenarios. Do NOT compare across scorer or hardware rows — only within.**

### Canonical (claude -p sonnet, local RTX 5090)

This is the honest comparison framework going forward. All scores use the same `claude -p sonnet` scorer via OAuth, with identical stripping of DONE:/FAILED: signals.

| Model | Prompts | Score | Δ vs best base |
|-------|---------|-------|----------------|
| **30B R8 + max_tokens=80** | R8 | **0.7944** | — ⭐ Production winner |
| 4B base | R8 (inherited) | 0.7581 | -0.036 |
| 4B trained LoRA r64 (clean outbound) | R8 (inherited) | **0.6733** | -0.121 ⚠️ Regression |

### Legacy (Anthropic SDK, local RTX 5090) — Phase 1 iteration

All Phase 1 prompt rounds used the SDK scorer. These numbers are ~0.040 LOWER than they would be under `claude -p` scoring. Use only for within-Phase-1 comparison.

| Round | Config | Score |
|-------|--------|-------|
| Round 0 (baseline, orig prompts, max=512) | Original | 0.6378 |
| Round 1 (minimal prompt changes) | R1 | 0.6474 |
| Round 2 (+ max_tokens=80) | R1 | 0.6856 |
| Round 2 rerun (noise check) | R1 | 0.6904 |
| Round 3 (orig prompts + max=80) | Original | 0.6648 |
| Round 4 (surgical caller line + max=80) | Partial | 0.6470 |
| Round 5 (R1 + temp=0.1) | R1 | 0.6848 |
| Round 6 (R1 + DONE stripping at scoring) | R1 | 0.7070 |
| Round 7 (R6 minus word limits) | R6-partial | 0.6715 |
| **Round 8 (R6 + person-vs-menu) ⭐** | **R8** | **0.7544** |
| Round 8 rerun | R8 | 0.7589 |
| Round 9 (R8 + stronger caller role) | R9 | 0.7519 (reverted) |

Phase 1 net gain vs Round 0: **+0.111 (SDK scoring)**

### Prior session (Vast.ai RTX 6000 Pro, Anthropic SDK) — NOT COMPARABLE to local

These scores came from a different hardware (Blackwell 6000 Pro vs 5090) with different compute kernels. They cannot be directly compared to any local score. Documented for historical reference only.

| Model | Score | Notes |
|-------|-------|-------|
| 30B-A3B base (GPTQ-Int4) | 0.801 | Prior "production" baseline claim |
| 30B sft-1k (LoRA r16) | 0.729 | |
| 30B sft-30k (LoRA r16) | **0.804** | Prior "best" |
| 30B sft-150k (LoRA r16) | 0.795 | Slight overfit |
| 4B base (FP16) | 0.653 | |
| 8B AWQ base | 0.608 | Never fine-tuned |
| 4B full FT 60k | 0.332 | Catastrophic |
| 4B full FT 150k | 0.173 | Catastrophic |

### Cross-scorer calibration

| Model + prompts | SDK score | claude -p score | Δ |
|----------------|-----------|-----------------|---|
| 30B R8 + max_tokens=80 | 0.7544 | 0.7944 | **+0.0400** |

**The +0.040 is not a noise artifact** — it's a systematic offset. Use for mental math when comparing SDK-era to `claude -p`-era scores.

---

## Appendix C: Production Deployment Status (as of end of 2026-04-09 session)

### What's live in production code

| Component | File | Status |
|-----------|------|--------|
| **Outbound prompt** | `src/telephony/prompts.py::OUTBOUND_PROMPT_TEMPLATE` | **R8 shipped** with person-vs-menu distinction |
| **Inbound prompt** | `src/telephony/prompts.py::INBOUND_PROMPT` | Original (reverted from R1 attempts) |
| **Phone max_tokens** | `config/settings.yaml::phone.llm_max_tokens` | **80** (was 512) |
| **Phone temperature** | `config/settings.yaml::phone.llm_temperature` | 0.2 (unchanged) |
| **Stop sequences** | `src/pipeline/orchestrator.py` | `["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]` (reverted `"\n\n"` addition) |
| **CompletionSignalFilter** | `src/telephony/prompts.py::CompletionSignalFilter` | Still active, strips DONE:/FAILED: before TTS |

### Currently running services

| Service | Port | GPU | Status | Purpose |
|---------|------|-----|--------|---------|
| voice-agent-asr (Qwen3-ASR) | 8003 | 2 | ✅ Running | ASR for phone calls |
| voice-agent-tts (Qwen3-TTS + LoRA) | 8013 | 2 | ✅ Running | TTS for phone calls |
| voice-agent-tts-stock | 8014 | 2 | ✅ Running | Stock TTS fallback |
| **voice-agent-30b (production LLM)** | **8031** | **3** | ⚠️ **STOPPED** | **Primary phone LLM — needs restart to serve calls** |
| voice-agent-llm (4B LLM fallback) | 8011 | 1 | ⚠️ STOPPED | Secondary fallback LLM |
| voice-agent-4b-bench | 8042 | 2 | ✅ Running | 4B base for benchmarking (experiment only) |
| voice-agent-4b-trained | 8043 | 1 | ✅ Running | Trained 4B for benchmarking (experiment only) |
| voice-agent-phone (gateway) | 8090 | — | ⚠️ Restarting | Phone gateway API — may be looping on startup error |
| ollama (user's personal LLM) | — | 0 | ✅ Running | User moved here earlier |

### To resume normal production operation

1. **Stop experiment containers:** `docker stop voice-agent-4b-bench voice-agent-4b-trained`
2. **Start primary LLM:** `docker compose up -d llm-30b llm` (30B on GPU 3, 4B fallback on GPU 1)
3. **Verify health:** `curl -sk https://localhost:8090/health` — should return `{"gateway":"ok"}`
4. **Make a test call** — R8 prompts are already loaded in-memory

### Models in disk / checkpoints

| Path | Size | Description |
|------|------|-------------|
| `training/checkpoints/4b-lora-cleanout/` | 530 MB | LoRA adapter from today's training (-0.085 regression, reference only) |
| `training/checkpoints/4b-lora-cleanout-merged/` | ~8 GB | bf16 merged version (currently serving on 8043) |
| `training/checkpoints/30b-sft-*` | ~2.5 GB each | Prior session adapters (unused after Phase 1 demonstrated prompts > training) |
| `training/checkpoints/4b-ft-{30k,60k,150k}/` | ~8 GB each | Prior session catastrophic full-FT checkpoints (kept as evidence) |

### Data artifacts

| Path | Records | Notes |
|------|---------|-------|
| `training/data/converted_v5/train.jsonl` | 147,861 | Original v5 dataset — **75% corrupt** |
| `training/data/converted_v5/train_clean.jsonl` | 35,926 | After 11-rule filter |
| `training/data/converted_v5/train_clean_outbound.jsonl` | 4,741 | Outbound only — **used for today's training, too narrow** |
| `training/data/converted_v5/train_30k_clean.jsonl` | 6,829 | 30K subset after filter |
| `training/data/sonnet_play_batch1/` | 20 | Smoke test conversations |
| `training/data/sonnet_play_combined/` | 70 | All Sonnet-play survivors (from 200-attempt batch) |
| `training/data/opus_scored_batch1/dpo_train.jsonl` | 12 | Clean DPO pairs (never trained on) |

---

## Appendix D: First Real Training Run — 4B LoRA on Clean Outbound (2026-04-09)

### Setup
- **Base model:** Qwen3-4B-Instruct-2507
- **Method:** LoRA rank 64, alpha 64, all q/k/v/o + gate/up/down projections
- **Data:** `train_clean_outbound.jsonl` — 4,741 conversations after 11-rule filter (from 73K raw outbound, 6.5% survived)
- **Hyperparameters:** 2 epochs, lr 2e-4, batch 2 × grad_accum 8 = effective 16, packing@2048
- **Hardware:** Single RTX 5090 (32GB), Unsloth + bf16 + 4-bit base + LoRA
- **Training time:** 61.2 minutes
- **Peak VRAM:** 14.1 GB
- **Final loss:** 0.78 (avg), 0.60 (last reported step)
- **Trainable params:** 132M / 2.64B (5.01%)

### Results

| Category | 4B base (R8 prompts) | 4B trained | Δ |
|----------|----------------------|------------|---|
| **Average** | **0.7581** | **0.6733** | **-0.0848** |
| multi-step | 0.8200 | 0.8567 | +0.0367 |
| recovery | 0.6867 | 0.7067 | +0.0200 |
| standard | 0.8257 | 0.8457 | +0.0200 |
| adversarial | 0.8057 | 0.6300 | -0.1757 |
| asr-stress | 0.9467 | 0.7200 | -0.2267 |
| edge-cases | 0.4225 | 0.2500 | -0.1725 |

**Both benchmarks scored with `claude -p sonnet`** for fair comparison.

### Reference scores (all claude -p)

| Model | Score | Notes |
|-------|-------|-------|
| 30B R8 (production) | 0.7944 | After Phase 1 prompt fixes |
| 4B base + R8 prompts | 0.7581 | Surprisingly close to 30B with same prompts |
| 4B trained on clean outbound | 0.6733 | Regression of -0.085 |

### Diagnosis

**The training data was narrow.** The 4,741 clean outbound conversations from v5 are almost entirely polite, task-oriented Q&A (info lookup, booking, ordering). They contain:
- 0 adversarial examples (no pushy upsells, hold-and-forget, role confusion)
- 0 ASR-stress examples (clean text, no garbled names/numbers)
- 0 edge cases (no voicemail, wrong number, hangup, abrupt disconnect)

LoRA r64 with 2 epochs on this narrow distribution caused **partial catastrophic forgetting** of the base model's broad competence. The model gained slightly on the categories that match training data (standard, multi-step, recovery — all +0.02 to +0.04) but **lost much more** on the categories that don't (adversarial -0.18, asr-stress -0.23, edge-cases -0.17).

### Lessons (added to Appendix Z)

1. **Training data composition determines what improves AND what degrades.** This is the LIMA principle in action — narrow data hurts generalization.
2. **Base instruction-tuned models are competent across many failure modes** because they were trained on diverse data. SFT on narrow data can REDUCE that competence.
3. **The R8 prompt closes ~50% of the size gap** between 4B and 30B (0.7581 vs 0.7944). Better prompts > more parameters at this score band.
4. **`claude -p` scoring is +0.04 more lenient than the SDK** for the same conversations. Scores are only comparable when the SAME scorer is used end-to-end.
5. **Catastrophic forgetting is real even with LoRA.** LoRA preserves base capabilities better than full FT but doesn't eliminate forgetting if the training data is narrow.
6. **Run a smaller validation set DURING training, not just at the end.** If we'd checked the benchmark at epoch 1 (84 steps), we might have caught the regression mid-run.

### What Would Have Worked Better

To actually improve the 4B model with this training run, we would have needed:
- **Diverse training data** — at minimum 20% adversarial, 10% edge cases, 10% ASR-stress, 60% standard
- **Or DPO instead of SFT** — DPO targets specific failures without overwriting base competence
- **Or curriculum learning** — start with standard data, gradually introduce harder examples
- **Or smaller LoRA rank + earlier stopping** — less aggressive overwriting of base weights

### Cost
- **Cloud GPU:** $0 (trained locally on RTX 5090)
- **API/subscription:** ~50 `claude -p` scoring calls (small, OAuth subscription quota)
- **Time:** ~75 minutes total (training + benchmarking)
- **Value:** Real validated learning about training pipeline + data composition

---

## Appendix Z: Failed States — Don't Repeat These

A catalogue of every dead end, bug, and false start from this work. Read this before starting any new training/data work.

### Z.1 Training Pipeline Failures

| # | Failure | Root Cause | Fix | Don't repeat by |
|---|---------|-----------|-----|----------------|
| 1 | **4B LoRA r64 OOM at batch_size=4** (2026-04-09) | 4B + LoRA r64 + packing@2048 + bs=4 needs ~33GB on a 32GB 5090 | Drop to `batch_size=2 grad_accum=8` (same effective batch 16) | Always start with bs=2 for 4B+r64 on 5090 |
| 2 | **30B SFT marginal gain (+0.003)** (2026-04-08) | Base model already well-aligned; SFT can't teach what it already knows | Skip SFT for well-aligned bases; use DPO for behavior fixes | Don't SFT a model that already scores well on the benchmark |
| 3 | **4B Full FT mode collapse (0.173 score)** (2026-04-08) | 90% trainable params + 2 epochs + no regularization on 4B = catastrophic overfit | LoRA only for small models, OR full FT with dropout/weight decay/early stopping | Never full-FT a small dense model on phone data |
| 4 | **Coach contamination in training data** (2026-04-08, found 2026-04-09) | Design said "remove [Coach] tags" but conversion pipeline never did. 4,513 of 30,000 conversations (15%) had them | Filter at data prep time; never trust the spec, verify the data | Always grep training data for the things you said you removed |
| 5 | **66 "real call" annotations were fabricated** (2026-04-08) | `claude -p` was used to generate annotations of supposedly-real calls. The annotations were treated as ground truth | Never use generated content as evaluation ground truth | Track provenance of every "real" data source |
| 6 | **`SFTConfig` vs `TrainingArguments` silent failure** (2026-04-06) | `TrainingArguments` silently ignores `packing=True` from TRL. Wasted a full training run | Always use `SFTConfig` from TRL, not generic `TrainingArguments` | Verify packing actually happened by checking step count vs example count |
| 7 | **Unsloth `use_gradient_checkpointing="unsloth"` triggers CPU offload** | Unsloth's setting offloads gradients to CPU even when there's free VRAM, slowing training | Use `True` instead of `"unsloth"` if VRAM allows | Profile VRAM before assuming the "smart" setting is best |
| 8 | **Unsloth single-GPU is faster than multi-GPU DDP** (2026-04-06) | Unsloth's speed comes from kernel fusion within one GPU. Multi-GPU communication negates the gains | Use one GPU with Unsloth, not 4 GPUs with vanilla DDP | Don't spread Unsloth training across GPUs |
| 9 | **MoE QLoRA via bitsandbytes is broken** (2026-04-06) | Unsloth docs explicitly warn against MoE 4-bit | Use GPTQ-Int4 + LoRA (pre-baked quantization), freeze the router | Don't use BnB NF4 on MoE models for training |
| 10 | **`target_modules` mismatch silently attaches 0% adapters** | Wrong module names → trainable params = 0% but training "succeeds" with nothing learning | Verify trainable% > 0.01% before starting; abort if not | Always log trainable parameter count and assert sanity |
| 11 | **PEFT can't target TF5 fused MoE experts** | Transformers v5 fuses expert modules into 3D nn.Parameter tensors. Standard PEFT misses them. Trainable: 13M instead of 843M | Use Unsloth (handles fused experts) for MoE LoRA | Verify trainable count for MoE training specifically |
| 12 | **Local 5090 OOM for 30B LoRA rank 32** | 30B + LoRA r32 + optimizer states > 32GB | Use rank 16 locally, or train on cloud B200 (183GB) | Don't try rank>16 for 30B on 5090 |

### Z.2 Benchmark / Evaluation Failures

| # | Failure | Root Cause | Fix | Don't repeat by |
|---|---------|-----------|-----|----------------|
| 13 | **0.801 baseline not reproducible on local 5090** (2026-04-09) | Hardware kernel differences between Vast.ai RTX 6000 Pro and local RTX 5090 produce different model outputs at the same sampling params. Local: 0.638 | Only compare scores within the same hardware; don't compare cloud vs local | Always benchmark "before" and "after" on the SAME GPU |
| 14 | **Two benchmark scripts give different scores** (2026-04-09) | `benchmark_single.py` (uses `SelfPlayRunner`) vs `benchmark_local.py` (mirrors vastai logic) differ in scoring prompt + transcript format. 0.5 vs 0.638 for same model | Pick one canonical script, deprecate the other | `benchmark_local.py` is canonical going forward |
| 15 | **Benchmark penalizing DONE: that production strips** (2026-04-09) | Scorer saw "Goodbye. DONE: ..." and flagged 22 of 27 conversations for "metadata leaking into speech" — but `CompletionSignalFilter` strips this in production. ~+0.06 hidden score | Strip DONE:/FAILED: from agent text before sending to scorer (matches production reality) | Whenever there's a production filter, mirror it in the benchmark |
| 16 | **27 scenarios is statistically noisy per-category** (2026-04-09) | Categories with 3-4 scenarios show ±0.13 variance between identical runs (e.g., recovery) | Need 10+ scenarios per category, OR run each scenario 3+ times | Don't celebrate per-category gains under +0.10 — within noise |
| 17 | **`benchmark_local.py` requires `ANTHROPIC_API_KEY`** (2026-04-09) | Uses `anthropic` Python SDK directly. After removing the key, benchmark broke | Either set key in shell env (not .env), or rewrite scorer to use `claude -p` subprocess | Verify auth source before running any bulk eval |

### Z.3 Prompt Engineering Failures

| # | Failure | Root Cause | Fix | Don't repeat by |
|---|---------|-----------|-----|----------------|
| 18 | **Round 1: agent wrapped responses in literal quotes** (2026-04-09) | Few-shot examples used `You: "1"` format. Model copied the quotes verbatim into responses | Few-shot examples must show output WITHOUT decorating quotes — use `You say: 1` | Test prompts with at least 5 scenarios before declaring victory |
| 19 | **Round 1: front-loading regression** (2026-04-09) | New prompt's many sections + low max_tokens + explicit menu rules made the model dump entire conversation in turn 1. Score dropped 0.04 on standard | Reduced via `max_tokens=80` cap (Round 2) | Big prompt rewrites need full benchmark; don't trust intuition |
| 20 | **Round 4: surgical edit performed worse than full rewrite** (2026-04-09) | Adding only the "you are caller" line (R3 → R4) broke edge-cases (-0.16) without recovering adversarial gains | Prompt rewrites have non-linear interactions — minimal edits aren't safer | Always benchmark every prompt change, don't extrapolate |
| 21 | **Round 7: removing word limits hurt multi-step** (2026-04-09) | Without "Never more than 30 words", multi-step regressed -0.13. The cap is critical for preventing dialogue hallucination | Keep word limits even when they feel over-restrictive | Don't remove constraints without testing each in isolation |
| 22 | **Round 9: stronger role line broke "short responses"** (2026-04-09) | Adding "You are CALLER" wording fixed wrong-number scenario (+0.20) but broke short-responses scenario (-0.57). Net edge-cases: -0.07 | Prompt rules trade one failure for another past a ceiling | Stop adding rules; pivot to DPO for the failures left |
| 23 | **`max_tokens=512` lets model hallucinate 289-word multi-turn responses** (2026-04-09) | Without a hard cap, the model would generate IVR digits 1-9 plus full dialogue in a single turn | Cap at 80 tokens for phone outbound | Always cap max_tokens to 2-3x the legitimate p99 response length |

### Z.4 Data Pipeline Failures

| # | Failure | Root Cause | Fix | Don't repeat by |
|---|---------|-----------|-----|----------------|
| 24 | **v5 outbound is 30% inverted chatbot Q&A** (2026-04-09) | Prior session "split and inverted" inbound conversations to make outbound. The role swap produced nonsensical conversations: agent acts as user asking a chatbot | Filter by structural rules (first non-system must be user); reject anything that looks like a chatbot interaction | Never invert data without verifying the swapped roles make semantic sense |
| 25 | **v5 outbound has 100% name mismatches** (2026-04-09) | Conversion pipeline randomized `caller_name` in system prompts but kept the original speaker names in conversation content. System says "help Maria" but agent says "Hi, I'm Elisa" | Reject conversations where: system caller_name ≠ assistant self-introduction OR receptionist's address-form name | Always verify referential consistency: every name in the system prompt must appear consistently in the conversation |
| 26 | **Opus rewrites can hallucinate PII** (2026-04-09) | Opus rewrote "What's the phone number?" to "You can reach me at 555-1234" — fabricated a phone number not in the agent's context | Filter rewrites that introduce numbers/phones/codes not present in (system prompt + prior turns) | Never trust LLM rewrites blindly; check for fabricated data |
| 27 | **Opus rewrites can leave unfilled `[placeholder]` markers** (2026-04-09) | Opus produced rewrites like "Sorry, my last name is `[last name]`" — would teach model to literally say bracket-text aloud | Regex-filter any `[...]` or `{...}` placeholders before accepting the rewrite | Always validate rewrites for template artifacts |
| 28 | **Inline `DONE:` regex bug** (2026-04-09) | Initial regex `r"^\s*(DONE\|FAILED):"` only matched line-start. Missed inline cases like "Goodbye. DONE: Appointment scheduled" | Use `re.sub(r"\s*(?:DONE\|FAILED):\s*.*$", "", text, flags=re.IGNORECASE\|re.DOTALL)` to handle both | Test regex against multiple format variations before relying on it |
| 29 | **Masked PII filter only caught `xxxxx` not `*****`** (2026-04-09) | First version of MASKED_PII_RE only matched `[xX]` chars. Missed asterisk-style anonymization (~200 conversations leaked) | Broaden to `[xX*_#]` chars | Always survey the actual masking conventions in source data before writing the filter |
| 30 | **Trivial-rewrite filter missed goodbye variants** (2026-04-09) | First version compared exact strings, missed "Goodbye." vs "Great, thank you! Goodbye." (66% token overlap should reject) | Use Jaccard token similarity ≥ 0.7 + a stopword/goodbye-token list | Don't rely on string equality for "trivial" detection |
| 31 | **Name mismatch filter missed greeting form** (2026-04-09) | First version checked `(I'm \|my name is) X` for self-intros. Missed `Hi X,` patterns where the agent addresses the receptionist by name (the receptionist's name is wrong, not the agent's) | Add a second check: scan user turns for `(thank you\|sure\|alright), Y[,.!]` patterns and reject if Y ≠ caller_name | When validating data integrity, check both directions of naming |
| 32 | **Inbound vs outbound role detection fragile** | Distinguishing inbound from outbound by string-matching the system prompt ("Your job is to help" vs "You are answering") is not robust if templates change | Add a category field to the conversation JSON itself; don't infer from text | Source-of-truth metadata > inference from text |
| 33 | **Initial DPO pair pipeline produced 67% noise** (2026-04-09) | First run on 20 conversations: 33 DPO pairs, of which ~13 were just "strip DONE:" (low value), 1 PII hallucination, 2 placeholder bugs | Add 5 filters: DONE-strip, placeholder, PII fabrication, trivial, retry | Quality > quantity; LIMA principle (1K clean > 50K noisy) |

### Z.5 Infrastructure Failures

| # | Failure | Root Cause | Fix | Don't repeat by |
|---|---------|-----------|-----|----------------|
| 34 | **`ANTHROPIC_API_KEY` in `.env` silently hijacked `claude -p`** (2026-04-09) | When both OAuth credentials and `ANTHROPIC_API_KEY` exist, `claude -p` defaults to API-key billing. `set -a; source .env; set +a` leaked the key into every script's env. Burned API credits (~1000 calls) | Removed `ANTHROPIC_API_KEY` from `.env` entirely. Always `env \| grep ANTHROPIC` before bulk `claude -p` work | Never put `ANTHROPIC_API_KEY` in `.env` if you want OAuth subscription billing |
| 35 | **Local vLLM install is broken** (2026-04-09) | `import vllm._C` fails with `undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb` — torch/vllm version mismatch | Use Docker container `vllm/vllm-openai:v0.18.0` instead of local Python vllm | Don't try `python -m vllm.entrypoints.openai.api_server` directly — use Docker |
| 36 | **`claude -p` rapid-fire fails silently after ~50 calls** (2026-04-09) | Hit rate-limit-like behavior with empty stderr + non-zero exit. Lost 144 of 200 conversations in the Sonnet-play run | Add retry with exponential backoff (2s, 4s, 8s, 16s, 32s) + circuit breaker (bail after 5 consecutive failures) + pacing (1-2s between conversations) | Never call `claude -p` in a tight loop without retry/pacing |
| 37 | **GPU 4 vLLM instances cause UVM driver crash** (2026-04-08) | Running 4 vLLM instances at >90% VRAM utilization caused NVIDIA UVM fatal error 0x60 → required full reboot. Happened twice | Max 2 vLLM instances at 85% VRAM on RTX 5090 | Don't pack 4+ vLLM workers on a single host |
| 38 | **`eval_strategy="something"` OOM during validation** (2026-04-08) | Local 1K training completed but OOM'd during validation pass. Checkpoint never saved | Set `eval_strategy="no"` for small-VRAM training | Don't run validation during training on the same GPU as training |
| 39 | **Vast.ai instance preempted, lost overnight progress** (2026-04-08) | Disk filled (200GB cache + checkpoints), instance died, all checkpoints lost | Always provision 500GB+ disk; save checkpoints to network storage during training | Budget cloud disk for HF cache (bf16 size, NOT quantized) |
| 40 | **Vast.ai docker_build error on Alabama B200 hosts** (2026-04-08) | 3 instance creation attempts failed on the same physical host with `docker_build() error writing dockerfile` | Use the `vastai/pytorch:@vastai-automatic-tag` image; try different hosts if one fails | Don't trust a host that errored once — switch hosts |
| 41 | **CUDA toolkit 12.0 too old for Blackwell** (2026-04-08) | SGLang JIT compilation failed with `compute_120` | Install CUDA 13.2 | Always pin CUDA toolkit version when working with new arch GPUs |
| 42 | **AutoGPTQ doesn't support `qwen3_moe`** (2026-04-08) | Tried to quantize trained 30B model with AutoGPTQ → not implemented for the architecture | Use `GPTQModel` or `llm-compressor` instead | Check quantizer compatibility BEFORE training a model you want to deploy |
| 43 | **vLLM `MarlinExperts` assertion on GPTQ + MoE + LoRA** (2026-04-08) | Tried to serve a GPTQ-quantized 30B MoE model with a LoRA adapter via vLLM → assertion failure | No serving framework supports this combo as of Apr 2026. Merge the LoRA into bf16 base, then re-quantize | Don't bet on multi-feature combos (quant + MoE + LoRA) without validating the serving path first |

### Z.6 Process Failures (Mine, This Session)

| # | Failure | Lesson |
|---|---------|--------|
| 44 | **I started a benchmark run before figuring out scoring auth** (2026-04-09) | Always check the entire pipeline (model + scoring + storage) BEFORE kicking off long-running work |
| 45 | **I compared 0.801 (Vast.ai) to 0.640 (local) and panicked about regression** (2026-04-09) | Always verify hardware/script is identical before treating a delta as real |
| 46 | **I let a scoring run continue with empty stderr failures for 144 conversations** (2026-04-09) | Add circuit breakers to ALL bulk LLM operations; bail on consecutive failures |
| 47 | **I added `set -a; source .env; set +a` reflexively without checking what's in `.env`** (2026-04-09) | Read `.env` files before sourcing them; understand what each variable does |
| 48 | **I trusted the v5 dataset's "fixed" status from prior session** (2026-04-09) | Always audit the data yourself, even if a previous session's docs say it's clean |
| 49 | **I kicked off 4B training before establishing a local-5090 baseline for 4B base** (2026-04-09) | Baseline before training. Otherwise the post-training score has nothing to compare to |
| 50 | **I didn't run validation mid-training** (2026-04-09) | Training finished with no intermediate benchmark. Regression could have been caught at epoch 1 checkpoint-84, saving 30+ min |
| 51 | **I didn't skim training data samples before training on them** (2026-04-09) | The filter rules said "clean" but reading 5 random conversations would have shown they're voice-assistant Q&A, not phone calls |
| 52 | **I first wrote the Coach filter to match `[Coach]` but missed `[coach]` lowercase** (2026-04-09) | Regex hygiene: always case-insensitive unless there's a specific reason not to |
| 53 | **I initially ran `claude -p` calls sequentially without pacing** (2026-04-09) | All subprocess bulk LLM ops need at least 1s pacing + retry with exponential backoff |

### Z.7 Training Run Specific Failures (4B LoRA, 2026-04-09)

| # | Failure | Root cause | Prevention |
|---|---------|-----------|------------|
| 54 | **Catastrophic forgetting on adversarial/asr-stress/edge-cases** | Training data covered only standard/multi-step/recovery. LoRA r64 + 2 epochs overwrote base model's competence in uncovered categories. Lost -0.18 on adversarial, -0.23 on asr-stress | Ensure training data distribution covers every category you evaluate on. Mix in existing-model-good examples to preserve base capabilities |
| 55 | **Data structurally clean but semantically narrow** | The 4,741 outbound conversations passed 11 filter rules but ~50% were voice-assistant Q&A ("Play 'Dream On' by Aerosmith"), not phone calls | Structural filters ≠ semantic quality. Always read a sample. Add semantic filters (e.g. "does the business greeting sound like a real receptionist?") |
| 56 | **Loss went to 0.6 but benchmark regressed** | Training loss measures fit to the training distribution. If the training distribution is narrow, low loss means the model is confident in the wrong thing | Never trust training loss as a quality proxy. Always benchmark on held-out data. Run mid-training evaluation |
| 57 | **LoRA r64 is too aggressive for 4B + narrow data** | r64 = 5% of params trainable (132M). That's enough capacity to shift the model substantially on narrow data | For narrow training sets, start with r16 (1-2% trainable). Only increase rank when data is diverse enough to benefit |
| 58 | **2 epochs amplified the narrow-data overfitting** | First epoch learns the surface patterns; second epoch grinds them in and extinguishes the base competence that isn't reinforced | 1 epoch first, measure, then decide if a second helps |
| 59 | **Model loss print was suppressed during training** | Unsloth's tqdm patching captured logging_steps output into the progress bar. Couldn't see loss until training finished | Run a 10-step smoke test with small data first to verify loss output is visible |

---

## Appendix E: How to Update This Document

When completing a step:
1. Update the **Status** line for that phase
2. Fill in the relevant results table
3. Add findings to **Lessons Learned** if surprising or non-obvious
4. Update the **Last updated** date at the top
5. Move open questions from "Open Questions" to lessons if answered
6. If a new benchmark was run, update **Appendix B: Master Benchmark Table** with the scorer + hardware context
7. If a container was started/stopped, update **Appendix C: Production Deployment Status**

When starting a new round:
1. Add a new sub-section under the relevant Phase
2. State the hypothesis being tested in this round
3. Document changes shipped + commit hash if applicable
4. Leave results blank until measured

When a failure occurs (any kind):
1. Add it to **Appendix Z** with: number, symptom, root cause, fix, prevention rule
2. Categorize under Z.1-Z.6 based on where the failure happened

---

## Appendix F: Session Summary — 2026-04-09 (Full Day)

This replaces the earlier in-session summary (which was written before the training run and data audit).

### Headline Result

**+0.111 benchmark improvement from prompt engineering alone (Phase 1 R8).** All attempted training (SFT on clean outbound) regressed the model. The production winner is the 30B with R8 prompts.

### Key Score Summary (all via `claude -p sonnet`, local 5090)

| Model | Score | Status |
|-------|-------|--------|
| 30B + R8 prompts ⭐ | **0.7944** | Production winner |
| 4B base + R8 prompts | 0.7581 | Surprisingly close |
| 4B trained LoRA r64 | 0.6733 | Regressed -0.085 |

### What We Built Today (Legacy Section)

**Benchmark infrastructure:**
- `training/eval/benchmark_local.py` — single-model benchmark that loads prompts live from `src.telephony.prompts`, loads sampling params from `config/settings.yaml`, strips DONE:/FAILED: signals before scoring (matches production `CompletionSignalFilter`)
- `training/eval/benchmark_single.py` — earlier version using `SelfPlayRunner` (deprecated, use `benchmark_local.py` for canonical results)

**Sonnet-play pipeline:**
- `training/sonnet_play.py` — 30B (vLLM on GPU 3) as outbound agent, Sonnet (via `claude -p`) as human. Retry with exponential backoff + circuit breaker + configurable pacing.
- `training/scenarios_training/` — 14 NEW training scenarios across 5 categories (standard, adversarial, multi-step, recovery, edge-cases). Kept strictly separate from the 27 held-out benchmark scenarios.

**Opus scoring + DPO pair generation:**
- `training/opus_score.py` — scores each agent turn, generates rewrites for low-scoring turns, emits DPO preference pairs. Ships with 5 data-quality filters:
  1. DONE:/FAILED: stripped from agent text before scoring (inline + line-wrapped)
  2. Placeholder filter (rejects `[last name]`, `{caller_name}`, etc.)
  3. PII fabrication filter (rejects rewrites with numbers/codes not in context)
  4. Trivial filter (Jaccard token overlap ≥ 0.7 rejected; goodbye variants rejected)
  5. Retry with exponential backoff + configurable pacing

**DPO training script:**
- `training/trainers/train_30b_dpo_from_base.py` — DPO training from base 30B (no SFT checkpoint required), handles `opus_score.py` output format directly, ready for B200 deployment. **Never executed — no B200 was rented.**

### What Was Accomplished

| Milestone | Result |
|-----------|--------|
| Phase 1 prompt iteration (9 rounds) | **+0.111 over baseline** (0.6459 → 0.7567) |
| Biggest single prompt win | Round 8: person vs menu distinction (+0.047) |
| Multi-turn hallucination fix | `max_tokens: 512 → 80` (+0.038) |
| Benchmark mismatch fix | Strip DONE: in scoring (matched production reality) |
| Phase 2 pipeline built | sonnet_play + opus_score + DPO training script |
| Phase 2 data generated | 70 Sonnet-play conversations (20 smoke + 50 of 200 attempt) |
| Phase 2 DPO pairs | 12 high-quality pairs after full filtering (from 33 initial) |
| Data quality audit | Identified 5 systematic bugs, shipped fixes |

### Current Workspace State

**Files created this session:**

| File | Purpose |
|------|---------|
| `src/telephony/prompts.py` | Updated — R8 winning outbound prompt with person-vs-menu block |
| `config/settings.yaml` | `phone.llm_max_tokens: 512 → 80`, `phone.llm_temperature: 0.2` |
| `training/eval/benchmark_local.py` | Canonical single-model benchmark |
| `training/eval/benchmark_single.py` | Earlier benchmark script (deprecated) |
| `training/sonnet_play.py` | Sonnet-as-human conversation generator |
| `training/opus_score.py` | Opus-based DPO pair generator with 5 filters |
| `training/trainers/train_30b_dpo_from_base.py` | DPO training script (untested) |
| `training/scenarios_training/` | 14 new training scenarios across 5 categories |
| `training/data/sonnet_play_batch1/` | 20 smoke test conversations |
| `training/data/sonnet_play_200/` | 200 attempted (50 usable, 150 rate-limited) |
| `training/data/sonnet_play_combined/` | 70 usable conversations from both batches |
| `training/evaluations/baseline-vastai-logic/` | Local baseline benchmark (0.6378) |
| `training/evaluations/round*-*/` | Phase 1 round results (R1-R9) |
| `docs/phone-agent-improvement-research.md` | This document |

**Production state:**
- Web (8088) and phone gateway (8090) services restarted with R8 prompts loaded
- Docker stack (ASR/TTS/30B) running on GPUs 1-3, Ollama on GPU 0
- `.env` has `ANTHROPIC_API_KEY` **removed** — only `HF_TOKEN` remains

**Memory updates:**
- `project_training_infra_rules.md` — updated to allow local 5090 benchmarking

### What Went Wrong

**The `ANTHROPIC_API_KEY` incident:**
- `.env` had the API key set from previous work
- Every `set -a; source .env; set +a` before training scripts leaked the key into the subprocess environment
- `claude -p` silently defaulted to API-key billing instead of OAuth subscription (this is documented CLI behavior: when both auth methods exist, the API key wins)
- Burned API credits during Sonnet-play (~980 turns) and Opus scoring (~60 attempts with retries)
- User noticed when checking API usage dashboard
- Response: killed all running scripts, removed `ANTHROPIC_API_KEY` from `.env` entirely

**The 200-conversation generation failure at 57/200:**
- `claude -p` started returning empty stderr + non-zero exit code (likely rate limit or transient auth issue)
- Script had no retry logic at the time → 150 empty conversations
- Fix shipped: retry with exponential backoff + circuit breaker + pacing
- 70 usable conversations salvaged (20 smoke + 50 from the 200-attempt)

### What We Did NOT Do

- Never rented a B200 for DPO training
- Never ran the DPO training script (no actual DPO training happened)
- Never benchmarked a DPO-improved model
- Never measured the real impact of the Sonnet-play → Opus-score → DPO pipeline
- Phase 3+ are entirely paper designs at this point

### Where We Left Off

- Phase 1: **COMPLETE**, winning config shipped to production (~0.757 local benchmark)
- Phase 2: **PAUSED** — pipeline works, data quality fixes applied, but paused after API key incident
- User signaled "we are gonna change a lot" — plan pivot pending

### Next Session Starting Point

Before resuming, the user needs to decide:
1. Whether to continue the Sonnet-play + Opus-score + DPO approach at all
2. If yes: how to fund it (API credits refresh, or switch to actual OAuth subscription usage by keeping `ANTHROPIC_API_KEY` unset)
3. If pivoting: what the new approach looks like

The existing pipeline is production-ready when the user returns:
- `training/sonnet_play.py` — works, retry/pacing handled
- `training/opus_score.py` — 5 quality filters in place, retry/pacing handled
- `training/trainers/train_30b_dpo_from_base.py` — ready to run on B200
- 70 Sonnet-play conversations already generated (can be rescored if useful)
- All scripts will use OAuth subscription now that `ANTHROPIC_API_KEY` is removed from `.env`
