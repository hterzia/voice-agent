# Roadmap — Voice Agent

A local, self-hosted **speech-to-speech assistant platform**. Capability-driven,
pursued business-opportunistically: build a sharp tool, find the nail later.
**Orb is the lighthouse** — the one product taken end-to-end to force the core to
a high quality bar; **Phone** is one capability surface that inherits everything
Orb gains.

> Full rationale, north star, and the planning history live in
> [`docs/project-organization.md`](docs/project-organization.md). This file is the
> short, living "what's the plan / what's next." Detailed engineering reference is
> [`CLAUDE.md`](CLAUDE.md).

## The "done" bar (core quality)

Non-negotiable axes for the core voice loop — judged by a small tester panel
("it has to be flowy and where clients actually enjoy using"), with benchmark
TTFA as the latency guardrail (no fixed millisecond target):

1. **Latency** — low, consistent turn-latency / TTFA; holds under concurrent load.
2. **Barge-in** — natural turn-taking, interruptions, backchannels.
3. **Naturalness & quality** — human TTS prosody; accurate ASR in noise/accents.
4. **Multi-turn coherence** — holds context, no repetition loops, graceful recovery.

## Organizing model — Core / Surfaces / Capabilities

- **Core** — the VAD→ASR→LLM→TTS pipeline. Owns the quality bar.
- **Surfaces** — Orb (lighthouse), Phone (Twilio), future. How users reach the core.
- **Capabilities** — tool-calling plugins behind one fixed contract; each isolated
  and independently shippable.

> **The anti-sprawl rule: you never modify the core to add a capability.** Enforced
> the same way the import-graph tests (`tests/test_modularity.py`) guard layering.
> One capability at a time; a new one isn't "started" until the previous is shippable.

## Phases

Each phase has a **testable exit gate**. P1 and P2 interleave.

| Phase | Goal | Exit gate | Status |
|-------|------|-----------|--------|
| **P0 — Instrument the bar** | Tester-feedback loop + latency guardrail from benchmark TTFA. | Run a session → rated feedback + a latency trace. | **Mostly done** — diagnostics/observability layer shipped; lightweight tester-rating capture still open. |
| **P1 — Core to the bar** | Flowy/enjoyable pure conversation across all four axes. | Tester panel says "flowy, keep it" and latency stays in band. | **Open** — the originally-stated #1 priority; gated on the tester panel. |
| **P2 — Capability seam (tool-calling)** | Product-agnostic tool contract + starter tools through Orb (and inherited by Phone). | Orb demoable; a new tool is addable without touching the core. | **Substantially done** — prompt-based seam live on Orb + Phone; tools: weather, web search, fridge RAG. Hardening open (see issues). |
| **P3 — RAG capability** | A retrieval plugin grounding Orb in a corpus; reusable toward support/receptionist. | Orb answers from the corpus with citations, still in latency band. | **Delivered (first vertical)** — fridge-troubleshooting support agent; bge-base + contextualized chunks, tool-gated, cited. Generalizing to more corpora is future work. |
| **P4+ — Opportunistic** | Home automation / office-email / whatever a real use case pulls. | — | **Future** — Phone inherits every capability for free through the seam. |

## Infrastructure notes

- **Phone brain:** Gemma-4 26B-A4B MoE, served **fp8 on a single 5090** (~40ms TTFT
  / ~198 tok/s; fp8 validated equal to BF16). A 26B-class brain at ≈E4B latency,
  freeing two GPUs. See [`docs/model-comparison.md`](docs/model-comparison.md).
- Secrets load from a gitignored `config/settings.local.yaml` overlay (template:
  `config/settings.local.example.yaml`).

## Explicit non-goals (for now)

Scaling / scale-unit decisions, revenue shape, and the cloud-deploy customer are
**deferred** — *"idk what to scale yet."* Stay opportunistic; don't pre-optimize.

---
*Tracked work lives in [GitHub Issues](../../issues) (labels: `core`, `capability`,
`surface`, `infra`, `spike`, `bug`, `security`).*
