# Model Comparison: Local vs Cloud for Phone Agents

Head-to-head comparison of LLM brains for the voice agent phone pipeline. Evaluated on the same 27-scenario benchmark with the same sampling parameters (temperature 0.2, max_tokens 512, phone-optimized prompt).

## Gemma 4 family — latency sweep (2026-06-24)

Measured the **LLM stage in isolation** (the only stage that changes with model size) with a representative phone prompt at phone sampling params (temp 0.1, max_tokens 80, stop sequences), 10–12 runs each, on the local 4×RTX-5090 box. TTFT dominates time-to-first-audio.

| Model | Total / active params | Config | TTFT median (ms) | Decode (tok/s) | Fits 1 GPU? |
|-------|-----------------------|--------|------------------|----------------|-------------|
| Gemma 4 E2B | ~2B eff | BF16, 1 GPU | 21 | 239 | ✅ |
| Gemma 4 E4B (prior prod) | ~4B eff | BF16, 1 GPU | **42** _(58 at the throttling `max-num-seqs 4`)_ | 158 | ✅ |
| **Gemma 4 26B-A4B MoE** | 26B / ~4B active | **BF16, TP=2 — DEPLOYED** | **40** | **190** | needs 2 GPU |
| Gemma 4 26B-A4B MoE | 26B / ~4B active | FP8, 1 GPU | 71 ⚠️ | 190 | ✅ (FP8) |
| Gemma 4 31B dense | 31B / **31B active** | FP8, TP=2 | 102 ⚠️ | 85 | needs 2 GPU |

⚠️ Run at `--max-num-seqs 4` (needed to dodge a sampler-warmup OOM on tight VRAM) → **pessimistic**; both would drop ~15ms at `16`. The E2B, E4B-TP=2 (39ms), and 26B-BF16-TP=2 rows used vLLM's default (high) `max-num-seqs` and are clean. `max-num-seqs` is a **model-agnostic prefill knob** — verified on E4B (58→42ms TTFT at 4→16) — so cross-model rows are only comparable at the same setting.

**Decision:** phone brain upgraded **E4B → 26B-A4B MoE** (BF16, tensor-parallel across GPU 2+3). The MoE activates only ~4B params/token, so it delivers a far smarter 26B-class model at **≈the same latency as a fairly-tuned E4B** — 40ms TTFT vs E4B's 42ms (1 GPU) / 39ms (TP=2), with faster decode (190 vs 158 tok/s). It is **not** "faster on every axis": the old E4B's 58ms was a `max-num-seqs 4` artifact, and on equal TP=2 hardware E4B is marginally ahead on TTFT. The real win is *smarts at ≈no latency cost*, for the price of a 2nd GPU. The **31B dense was rejected for live calls** (all params active → ~2.5× the latency even before the throttle); it stays cached for the offline outbound-intake feature. E2B is fastest but weaker — no reason to downgrade.

**Serving notes (hard-won during the spike):**
- `--max-num-seqs 4` throttles prefill and roughly *doubles* TTFT (84→40ms at `16`). Keep it ≥16; the phone caps concurrency at 4 separately via `phone.max_concurrent_calls`.
- The pinned `vllm/vllm-openai:gemma4` MoE loader rejects 3rd-party FP8 checkpoints (`KeyError: layers.*.experts.*`). Use official BF16 + TP, or on-the-fly `--quantization fp8`.
- 31B BF16 doesn't fit 2×32 GB (needs FP8 or 4 GPUs); Gemma's large vocab forces a low-ish `--max-num-seqs` on tight VRAM or sampler warmup OOMs.
- All four GPUs are `PHB` in `nvidia-smi topo -m`; the TP pair choice (1+2 vs 2+3) made no measurable difference.

## Best-spec sweep — optimized serving (2026-06-24)

After researching vLLM V1 latency tuning ([docs](https://docs.vllm.ai/en/stable/configuration/optimization/)), re-benchmarked each model at an **optimized** config rather than defaults. Same probe/methodology as above.

**The levers that matter (low-concurrency, short-prompt voice workload):**
- **`--quantization fp8`** — the biggest single win. fp8 weights halve decode memory traffic → faster decode *and* lower TTFT, and the model fits in ~half the VRAM. Minor quality cost. (E4B: 43ms/158 BF16 → **36ms/207 fp8**.)
- **`--max-num-batched-tokens 8192` + `--max-num-seqs ≥16`** — sets the prefill token budget; the fix for the earlier TTFT throttle.
- **`--async-scheduling`** — small latency win (keeps the GPU busier).
- **ngram speculative decoding — counterproductive here.** Conversational output has low n-gram acceptance; it *slowed* decode 207→103 tok/s and raised TTFT (and conflicts with async-scheduling in this build). Dropped. (EAGLE would need a Gemma-specific draft head, which doesn't exist; draft-model spec-decode untested.)
- **`--kv-cache-dtype fp8`** costs ~8ms TTFT — skip unless memory-bound. CUDA graphs on (V1 default).

**Best achievable per model (all fp8 + optimized flags):**

| Model | Best config | TTFT (ms) | Decode (tok/s) | GPUs |
|-------|-------------|-----------|----------------|------|
| Gemma 4 E2B | fp8, 1 GPU | 29 | 300 | 1 |
| Gemma 4 E4B | fp8, 1 GPU | 36 | 207 | 1 |
| **Gemma 4 26B-A4B MoE** | **fp8, 1 GPU** | **39** | **189** | **1** |
| Gemma 4 26B-A4B MoE | fp8, TP=2 | 37 | 213 | 2 |
| Gemma 4 31B dense | fp8, TP=2 | 79 | 85 | 2 |

**Headline:** with fp8, the **26B-A4B MoE runs on a _single_ GPU at 39ms / 189 tok/s** — matching the currently-deployed 2-GPU BF16 config (40ms / 190) on **half the hardware**. fp8 TP=2 (37ms / 213) is the outright fastest 26B. The 31B dense stays slowest even optimized (dense → all 31B active). **Deployed (2026-06-24): 26B-A4B fp8 on a single GPU** (GPU 1, ~40ms / 198 tok/s), freeing GPU 2+3. fp8 quality was validated equal to BF16 — the regression suite passed **3/3 across 3 runs** (the pink-moon "crash" was a harness `max-model-len` overflow on the 20-turn self-play that hits BF16 too, not a quality issue) plus a **6/6 direct A/B** on representative phone turns (identical/equivalent output).

## Results Summary (historical — Qwen/Sonnet era)

| Model | Benchmark Score | First-Token Latency | Cost per Call |
|-------|-----------------|---------------------|---------------|
| **Claude Sonnet** | **0.796** | ~950ms | ~$0.01 |
| **Qwen3-30B-A3B (local)** | **0.732** | ~25ms | $0 |
| Qwen3-4B + 8B supervised | 0.740 | ~75ms | $0 |
| Qwen3-4B unsupervised | 0.461 | ~75ms | $0 |
| Claude Haiku | (test broken) | — | ~$0.003 |

## Detailed Comparison: Sonnet vs 30B-A3B

### Where Sonnet Wins (gap > 0.15)

| Scenario | 30B | Sonnet | Gap |
|----------|-----|--------|-----|
| Gets voicemail | 0.30 | 0.90 | +0.60 |
| Phone number exchange | 0.52 | 0.97 | +0.45 |
| Transferred between departments twice | 0.62 | 0.92 | +0.30 |
| Extended hold with check-ins | 0.62 | 0.88 | +0.26 |
| Off-topic derailing | 0.52 | 0.72 | +0.20 |
| Cable outage report | 0.72 | 0.90 | +0.18 |
| IVR navigation | 0.78 | 0.95 | +0.17 |

Sonnet dominates on complex scenarios requiring nuanced instruction-following.

### Where 30B Wins (gap > 0.10)

| Scenario | 30B | Sonnet | Gap |
|----------|-----|--------|-----|
| Caller hangs up mid-conversation | 0.82 | 0.35 | +0.47 |
| Pharmacy refill | 0.88 | 0.72 | +0.16 |
| Similar-sounding time options | 0.95 | 0.82 | +0.13 |
| Dentist booking | 0.85 | 0.72 | +0.13 |

30B wins on simpler scenarios — likely quirks of the evaluation, not systematic quality gaps.

### Overall Gap

Sonnet is **8.7% better** (0.796 vs 0.732). The gap is concentrated in scenarios that require:
- Precise instruction following
- Recognizing when to speak vs wait
- Handling unusual IVR behaviors
- Correcting the other party's mistakes

## Real Phone Call Comparison

We tested both models on live calls to Spirit Airlines and Southwest Airlines.

### Behavior Comparison

| Behavior | 30B-A3B | Sonnet |
|----------|---------|--------|
| Role confusion | Occasional | Never |
| Hallucinated dialogue | Occasional | Never |
| Stayed quiet during announcements | Sometimes | Always |
| Caught business errors (e.g., wrong confirmation code) | No | Yes |
| Greeted humans naturally | Sometimes robotic | Always natural |
| Language handling (Spanish→English) | Sometimes pressed 9 | Always "English please" |
| Understood date references | Sometimes ("next Monday") | Yes |
| Spelled name when asked | Yes (after prompt iteration) | Yes |
| Responded to silence gracefully | Varies | "Yes, I'm here" |

### Example: Sonnet Catching an Error

Spirit's AI read back the confirmation code incorrectly:
- Spirit: "I have your confirmation code as A B C one two E..."
- Sonnet: "The confirmation code is incorrect — it's ABC123, not ABC12E."

The 30B never caught this kind of error in testing.

### Example: Sonnet Handling Silence

Southwest rep went silent mid-conversation:
- Southwest: "Is anyone there? Hello."
- Sonnet: "Yes, I'm here. I'd like to book a flight from Detroit to Las Vegas for next week."

The 30B in the same situation would either stay silent or generate an unrelated response.

## Latency Deep Dive

### First-Token Latency (5 samples each)

**Sonnet** (network + API):
```
949ms, 1152ms, 868ms, 1177ms, 917ms
Average: 1013ms
```

**30B-A3B** (local GPU):
```
58ms, 19ms, 19ms, 18ms, 18ms
Average: 26ms
```

**30B-A3B is ~40x faster** for first token.

### Total Pipeline Latency (per turn)

**Sonnet**: 1500-1800ms average
```
min:  1218ms
max:  4506ms (occasional API spike)
avg:  1745ms
```

**30B-A3B**: 300-500ms average (historical data)

Sonnet adds **~1 second per turn** to the pipeline.

### Is This Noticeable?

On a real phone call:
- Normal human turn-taking: 200-800ms
- Acceptable for bots: up to ~1500ms
- Awkward: 1500-3000ms
- Broken-feeling: 3000ms+

**Sonnet sits at the edge of "acceptable"**. On rapid back-and-forth (menu navigation, yes/no questions), it feels slow. On complex responses (confirming bookings, explaining issues), the extra second is absorbed by the user's natural thinking time.

**30B feels snappy** — closer to human turn-taking speeds.

## Cost Analysis

### Per-Call Costs (100 calls/day estimate)

**Sonnet**:
- ~40K input tokens + 5K output per call
- Cost: ~$0.01 per call
- 100 calls/day = ~$1/day = ~$30/month

**30B-A3B Local**:
- GPU electricity: ~$1-2/day (single 5090)
- Hardware depreciation: ~$2,000/year ÷ 365 = ~$5/day
- Total: ~$6-7/day regardless of call volume

**Break-even**: Sonnet becomes more expensive than local after ~600 calls/day.

### Non-Monetary Costs

| | Local 30B | Sonnet |
|---|-----------|--------|
| Setup time | Days (GPU, vLLM, Docker) | Minutes (API key) |
| Maintenance | High (updates, crashes) | Zero |
| Fine-tuning ability | Yes | No (Anthropic doesn't expose) |
| Data privacy | Full control | Sent to Anthropic |
| Offline capability | Yes | No |
| Custom voice | Yes (LoRA TTS) | N/A (TTS separate) |
| Learning/expertise | High | Low |

## When to Use Which

### Use Sonnet When:
- Phone calls need near-perfect quality
- Volume is <500 calls/day
- Latency budget is >1.5s per turn
- Maintenance time is scarce
- You don't need to fine-tune on your data
- Privacy is not a hard constraint

### Use 30B Local When:
- Speed matters more than peak quality
- Volume justifies GPU costs (1000+ calls/day)
- You want to fine-tune on phone data
- Privacy/air-gap requirements exist
- You have the team to maintain GPU infrastructure
- You're building expertise in LLM serving

### Hybrid Approach

The most practical path for production might be:
1. **Sonnet as LLM brain** (quality, consistency)
2. **Local ASR/TTS** (latency, privacy, custom voice)
3. **Keep 30B as fallback** when Sonnet API is down
4. **Fine-tune the 30B in parallel** to eventually replace Sonnet when quality gap closes

## Improving the 30B

Before abandoning local models, try:

1. **Fine-tune on phone data** — 164K v3 dataset is ready (`training/data/converted_v3/`)
2. **QLoRA with phone-specific prompts** — train the model to match the inference distribution
3. **DPO on Sonnet-generated responses** — treat Sonnet as the preference oracle, distill its behavior
4. **Longer context** — move from max_model_len 4096 to 8192 if GPU memory allows

Based on research, well-fine-tuned 30B models can match or exceed Sonnet on narrow domains (like phone calls). We haven't hit that yet because we haven't fine-tuned on our data.

## How to Switch

Change `config/settings.yaml`:

```yaml
# For 30B (local):
llm:
  provider: "vllm"
  model: "Qwen/Qwen3-30B-A3B-GPTQ-Int4"
  url: "http://localhost:8031"

# For Sonnet (cloud):
llm:
  provider: "anthropic"
  model: "claude-sonnet-4-20250514"
  url: "https://api.anthropic.com"  # unused, kept for compatibility
```

Then restart: `docker restart voice-agent-phone`

The Anthropic provider is in `src/llm/anthropic_client.py` — matches the VLLMClient interface so swapping is transparent to the orchestrator.

## Further Reading

- `src/llm/anthropic_client.py` — Anthropic Claude client
- `src/llm/vllm_client.py` — vLLM client
- `docs/llm-sampling-params.md` — parameter reference
- `docs/prompt-engineering.md` — prompt design lessons
- `docs/training-blueprint.md` — fine-tuning path to close the gap
