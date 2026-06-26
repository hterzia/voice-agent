# Project Organization — Voice Agent as a Capability Platform

> **Status (2026-06-15):** B1 (framing) and B2 (organizing model + roadmap) are **done** and captured below. **B3 is still open** — see [§7 What remains](#7-b3--what-remains). This doc is the durable resume anchor: a new conversation can pick up B3 from here without the original transcript.
>
> Reconstructed faithfully from the planning exercise in conversation `f2078134-…` (run via the `superpowers:brainstorming` skill). The roadmap below is a **plan of record**, not yet promoted to `ROADMAP.md` or a GitHub board.
>
> **Progress (2026-06-25):**
> - **P2 (capability seam) — substantially delivered.** Prompt-based tool-calling shipped as a product-agnostic seam (`src/tools/`, `ToolCallingLLM` wrapped at the `create_providers` point), live on **both Orb and phone**, with two working tools (weather via open-meteo, web search via Firecrawl). The exit gate ("demoable; a new tool is addable without touching the core") is met. **It is demo-grade** — hardening follow-ups remain: web search ~8s (needs a spoken filler or faster backend), `/api/chat` HTTP path not wrapped, only 2 tools. The "tool-calling reliability spike" was satisfied implicitly by the working demo on the upgraded brain.
> - **Infra upgrade.** Phone brain moved **Gemma-4 E4B → 26B-A4B MoE, served fp8 on a single GPU** (~40ms TTFT / ~198 tok/s; fp8 quality validated equal to BF16). A much smarter brain at ≈the same latency — directly raises the ceiling for P2/P3 capability quality. Frees GPU 2+3. See `docs/model-comparison.md`.
> - **Cleanup.** Legacy Orpheus/SNAC TTS provider fully removed.
> - **Next-stage candidates** (pick one): **B3** (promote roadmap → `ROADMAP.md` + GitHub board — now unblocked, see §7), **P1** (core voice polish — the originally-deferred priority), **harden P2** (search filler / 3rd tool / `/api/chat`), or **P3** (RAG).

---

## 1. North star

A **speech-to-speech assistant platform** — a serious build, pursued business-opportunistically. The strategy is **capability-driven, not problem-driven**: build a sharp tool, find the nail later.

> *"i think of this project as 'what can i build and solve with this to maybe make money' not as 'i have this problem and this will be the solution and i will make money'"* — Hrag

**Orb is the lighthouse**: the one product taken end-to-end to force the core to a high quality bar — a voice assistant that is genuinely *enjoyable* to talk to, extended by tool-calling capabilities. Phone is reframed from "the centerpiece" to *one capability surface* that inherits everything Orb gains.

The core organizing problem this plan solves: *a horizontal platform with no forcing function for "done" tends to sprawl.* So the job isn't "design feature X" — it's **find the discipline that lets you explore widely without the project becoming an unbounded pile.**

## 2. Products / surfaces

Three products on one inference backbone:

- **Orb** — always-on browser voice-assistant gateway. **The lighthouse.** (`src/web`, :8088)
- **Phone gateway** — AI call center over Twilio; *one capability surface*, not the center. (`src/telephony`, :8090)
- **Voice Lab** — training / benchmark / voice-cloning workbench (the `hrag` cloned voice, fine-tune experiments, scripted-scenario evals).

## 3. Success criteria

From the B1 interview (the user's explicit choices):

- **Project intent:** serious venture, but build a capable app first; stay opportunistic about the use case. *"keep on learning and eyes open for more options."*
- **Lighthouse use case (one):** **Orb home/office assistant.**
- **Core "done" bar — all four axes must hold:**
  1. **Latency** — consistent low turn-latency / TTFA, holds under concurrent load.
  2. **Barge-in** — natural turn-taking, interruptions, overlap, backchannels.
  3. **Naturalness & quality** — human TTS prosody; accurate ASR in noise / accents.
  4. **Multi-turn coherence** — holds context, no repetition loops, graceful recovery.
- **The latency bar is deliberately non-numeric.** No millisecond target was locked. The gate is human:
  > *"it has to be flowy and where clients actually enjoy using."* — Hrag
  > *"me and a few other people would use the orb and will judge and tell you if it should be faster or not."* — Hrag
  Existing benchmark TTFA data is the guardrail to keep latency "in band"; the tester panel is the gate. (A serious project still needs *a* testable gate — this is it; don't over-formalize into a scored rubric.)
- **Cadence:** solo, evenings/weekends → optimize for momentum and small shippable increments.
- **Orb v1 scope:** conversational + **2–3 starter tools** (timer, weather, web search) — proves the seam without big integrations.
- **Capability seam mechanism:** **LLM tool-calling (function calls)** — chosen outright. ⚠️ Needs a reliability/latency spike on Gemma-4-E4B *before* the tool seam is built.
- **First real capability after starter tools:** **RAG knowledge** (ground Orb in docs; reusable toward support/receptionist verticals).
- **Tracking:** GitHub Issues + Projects (see §7 — blocked on `gh` setup).

**Priority order (verbatim):**
> *"i want to polish the speech to speech ai part first, then the capability part like rag and receptionist, and understanding and performing human tasks, before i think of scaling since idk what to scale yet."*

**Explicit non-goal (for now):** scaling / scale-unit decisions — *"idk what to scale yet."*

## 4. The organizing model — Core / Surfaces / Capabilities

Three layers:

- **Core (shared kernel)** — the VAD→ASR→LLM→TTS pipeline. Already strong. **Owns the quality bar.**
- **Surfaces (how users reach the core)** — Orb (lighthouse), Phone (Twilio), future. Already cleanly separated.
- **Capabilities (what Orb can DO)** — tool-calling plugins behind **one fixed contract**. Each is an isolated, independently-shippable unit.

> **The rule: you never modify the core to add a capability.** This is the anti-sprawl wall — enforced the same way the modularity import-graph tests (`tests/test_modularity.py`) already guard layering.

## 5. Anti-sprawl rules (the discipline)

1. One capability at a time, behind the seam — never modify the core to add one.
2. A capability isn't "started" until the previous one is shippable.
3. Every phase has an explicit, testable exit gate; no moving on without it.
4. Spikes gate feature code (e.g. tool-calling reliability before the tool seam — same pattern as the outbound-intake spec's model serve-spike gate).

## 6. Roadmap (plan of record)

Each phase is a milestone with a **testable exit gate**. P1 and P2 interleave (the user chose "interleave," not strict core-first).

- **P0 — Instrument the bar.** A lightweight tester-feedback loop (you + a few people use Orb; capture per-session "felt slow / enjoyable / broke" tied to latency traces) + a latency guardrail from existing benchmark TTFA data.
  *Gate: run a session, get back rated feedback + a latency trace.*
- **P1 — Core to the bar** *(interleaved with P2)*. Hit flowy/enjoyable on pure conversation across all four axes (latency, barge-in, naturalness, multi-turn), driven by tester feedback + the benchmark harness.
  *Gate: tester panel says "flowy, keep it" and latency stays in band.*
- **P2 — Capability seam (tool-calling).** **Spike first:** can Gemma-4-E4B tool-call reliably at low latency? Measure before committing. Then the tool contract + 2–3 starter tools (timer, weather, web search) through Orb.
  *Gate: Orb v1 demoable; a new tool is addable without touching the core.*
- **P3 — RAG capability.** A retrieval plugin grounding Orb in your docs — reusable toward support/receptionist. (Idle GPU headroom for embeddings/vector.)
  *Gate: Orb answers from your corpus with citations, still in latency band.*
- **P4+ — Opportunistic.** Home automation / office-email / whatever a real use case pulls. **Phone inherits every capability for free through the shared seam.**

## 7. B3 — what remains

B3 was scoped to produce three durable artifacts. Only this planning doc exists so far.

1. **Project-organization design doc** — *this file is the first cut.* Finalize wording; decide whether the north-star lives here, in a short root `PROJECT.md`, or in a dated spec under `docs/superpowers/specs/`.
2. **`ROADMAP.md`** — promote §6 to a top-level roadmap with concrete milestones.
3. **GitHub Issues + Projects board** — turn the roadmap into tracked issues: private repo, push `master`, Projects board + milestones per phase, labels (`core`, `capability`, `surface`, `infra`, `spike`, `bug`), initial issues scaffolded from §6.

### Blockers / decisions still open
- **GitHub board is unblocked except for auth:** `gh` **is installed** (v2.95.0, verified 2026-06-24) but **no git remote exists** and `master` has never been pushed. The user chose "I set it all up" → the user runs a one-time `gh auth login` in-session (suggest `! gh auth login`), then the assistant creates the private repo, pushes `master`, and scaffolds the Projects board + issues. The board cannot be populated until that auth step happens.
- **Doc shape:** `PROJECT.md` + `ROADMAP.md` + spec, vs. just this doc + `ROADMAP.md`. (Open formatting choice.)
- **Flow-gate rubric stays informal** — record "me + a few testers judge it," don't formalize into a scored 1–5 or a latency number.
- **Out of scope for now (deferred by the user, do not invent):** revenue shape (per-call / per-seat / appliance), scale unit (more boxes vs hosted multi-tenant), and the cloud-deploy customer (consumer vs business). *"idk what to scale yet."*

> **Why B3 was deferred:** mid-track the user said — *"B but currently i feel that the voice is stuttery and slow, we need to make the core voice atleast not bad then continue on B."* That pivoted the work into core-voice fixes + the observability layer (now done). B3 is the clean next pickup.

## 8. Source

Faithfully reconstructed from conversation transcript `f2078134-8acb-42d4-a215-661526ff35a2.jsonl`. Primary anchors: foundational answer (line 590), interview Q&A (651/652, 655/656, 667/668), **full B2 proposal + roadmap (line 679)**, mid-track pivot (line 683). The four open product-strategy questions in §7 are flagged as genuinely unresolved in the transcript, not invented.
