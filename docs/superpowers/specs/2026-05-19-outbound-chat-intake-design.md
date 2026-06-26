# Conversational Outbound-Call Intake — Design

**Date:** 2026-05-19
**Status:** Design (approved)
**Scope:** New `src/intake/` seam + `src/common/call_brief.py` contract + `intake-llm` model service. Augments outbound; does not change the call path.
**Approach:** New isolated product seam (mirrors the `src/operator/` extraction). Strangler-free — additive. Boundary enforced by import-graph invariants written in the first commit. A model serve-spike gates all feature code.

## Goal

Replace the bare outbound form (number + freeform description → `POST /call`) with a guided **text chat** in which a smarter LLM interviews the user, gathers the facts a good call needs (e.g. car model/color for a dealership; flight number for a cancellation), and emits a **structured, validated `CallBrief`**. The user reviews/edits the brief, confirms, and the brief renders into the **existing, frozen** `OUTBOUND_PROMPT_TEMPLATE` so the live call brain (`gemma-4-e4b`) runs a rigid, drift-resistant prompt.

1. A multi-turn text intake interview, powered by a larger model than the call brain, behind a pluggable provider.
2. A structured `CallBrief` contract that is the single input to outbound prompt construction (both the new chat path and the existing quick form).
3. The behavioral prompt text stays byte-frozen; only brief-derived content varies → drift-resistant by construction.
4. A mandatory human review+edit gate before any real call is placed.
5. Clean isolation: intake is its own seam; if `intake-llm` is down it fails closed to the quick form and **cannot** affect a live call.
6. "C-ready": the agentic-tools evolution (web number lookup, etc.) is a non-rework extension of the v1 tool-dispatch loop.

## Non-goals (YAGNI / out of v1 scope)

- **Voice intake** — text only in v1.
- **Auto-dial** — `should_auto_dial()` hard-returns `False`; the human gate is the only path. Not a feature-flag; a deliberate v1 boundary.
- **Agentic tools beyond `finalize_brief`** (web lookup, number discovery) — that is the future "C" direction; v1 ships exactly one real tool.
- **Phone-number lookup/validation beyond E.164 format** — the user supplies the number.
- **Changing the call brain (`gemma-4-e4b`) or the `OUTBOUND_PROMPT_TEMPLATE` behavioral text** — frozen.
- **UI visual design** — produced separately by the `UX Designer` agent per project rule (CLAUDE.md). This spec defines behavior/data, not layout.
- **Multi-user identity** — `persona` is a single defaulted field, not an accounts system.

## Current State (evidence)

Verified against the codebase and machine on 2026-05-19.

- **Outbound flow:** `POST /call` (`src/telephony/api.py:49-89`, `PlaceCallRequest{number,transport,goal,context,voice,no_hangup}`) → `CallManager.place_call` → `_build_pipeline_for_call` (`src/telephony/call_manager.py:488-500`) → `build_outbound_prompt(number, goal, context)` (`src/telephony/prompts.py:69-79`) fills `OUTBOUND_PROMPT_TEMPLATE` (`prompts.py:33-66`) wrapped in `PhoneCallConversationManager`.
- **Dead param + crash hazard:** `OUTBOUND_PROMPT_TEMPLATE` has no `{number}` placeholder; `build_outbound_prompt` passes `number=` into `str.format` (dead). `str.format` on brief-derived text containing literal `{`/`}` raises and crashes `place_call`.
- **Provider plumbing:** `src/llm/factory.py:create_llm` constructs with exactly `base_url`+`model`; one `LLMConfig` (`src/config.py:76-84`, single `llm:` field); `src/providers.py:25` builds one LLM. `LLMProvider` (`src/llm/base.py`) is a streaming hot-path protocol (`chat_stream→AsyncIterator`, `cancel`, `get_timings`) with no structured-output/tools surface. `AnthropicClient`/`VLLMClient` conform but with divergent extended signatures. → Reusing this for intake is unsound; intake needs its own protocol + config + registry.
- **Modularity invariants** (`tests/test_modularity.py`): `_files_under` is `rglob`; rules forbid pipeline→telephony/web, stage→pipeline/apps, web↔telephony; `src/common/` is explicitly permitted as a downward dependency (line ~88). No rule yet governs a top-level `src/intake/`.
- **Hardware:** 4× RTX 5090 (32 GB). GPU0 ~14 GB free (ASR+TTS), GPU1 ~3 GB free (call Gemma, full), **GPU2 & GPU3 idle (~32 GB free)**. docker-compose GPU pinning = `device_ids:["N"]` + `CUDA_VISIBLE_DEVICES=0` (verified correct: reservation exposes only the reserved card as index 0). Disk: 2.3 TB free on `/mnt/nvme_fast`.
- **Model reality:** HF cache has `gemma-4-E4B-it` (live call brain, :8012) and `gemma-4-26B-A4B-it` (+FP8). The real "larger smarter Gemma" is **`google/gemma-4-31B-it`** — a ~31B *dense* model, downloadable, **not** cached. Gemma 4 lineup: E2B, E4B, 26B-A4B (MoE, ~4B active), 31B (dense); `-it` instruction-tuned; `-assistant` repos are speculative-decoding drafts.
- **Quant constraint:** GPUs are Blackwell sm_120. Project precedent for big models is FP8/FP4 (`Llama-3.3-70B-FP4` cached); AWQ-Marlin on sm_120 is an unproven sharp edge. 31B at bf16 ≈62 GB (✗ 32 GB), FP8 ≈31 GB (too tight, no KV headroom), **4-bit NVFP4/Int4 ≈16–18 GB (✓, with context headroom)**.

## Decisions (locked)

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | Text chat intake | Smallest scope; brief is reviewable; no coupling to the voice pipeline. |
| D2 | v1 intake model = `gemma-4-31B-it` 4-bit (**NVFP4 preferred, GPTQ-Int4 fallback; not AWQ**), dedicated **GPU 2**, `intake-llm` service `:8015`, optional `gemma-4-31B-it-assistant` speculative draft | The genuine "larger smarter Gemma"; dense 31B ≫ 4B-active MoE for instruction-following + structured extraction. |
| D3 | Structured `CallBrief` → **frozen** existing template | Behavioral rules identical every call; only content varies. Maximally drift-resistant; preserves prior tuning. |
| D4 | Review+edit confirm gate; auto-dial **out of v1 scope** | Real calls with PII; an extraction error must be catchable. Decoupled so a *future* (separately-specced) auto-dial is additive, not a flag-flip. |
| D5 | Augment (keep quick form, `/call`, operator console, `twilio_e2e` untouched) | Smallest blast radius; both paths converge on one `CallBrief` contract. |
| D6 | Approach A, "C-ready" via one real tool | Ship one real `finalize_brief` tool through a real dispatch loop; no empty seams (the refactor philosophy rejects scaffolding). |

## Architecture

### Module / boundary layout

```
src/
├── common/
│   └── call_brief.py     NEW — CallBrief (pydantic) + render_brief() + build_outbound_prompt(brief)
│                          Shared kernel. No intake/telephony/web imports.
├── intake/               NEW top-level seam (sibling of operator/, web/, telephony/)
│   ├── __init__.py
│   ├── protocols.py      IntakeProvider (request/response, tool-capable) — NOT llm.base.LLMProvider
│   ├── factory.py        create_intake_provider(config) — mirrors llm/factory.py registry shape
│   ├── adapters.py       VLLM/Anthropic adapters → IntakeProvider (wrap existing client classes)
│   ├── session.py        IntakeSession (server-held, TTL-evicted; one-tool dispatch loop)
│   └── api.py            build_router(place_call_fn) → /intake/* (mounted by phone gateway)
│   # MAY import: src.common.call_brief, src.llm.{vllm_client,anthropic_client} (as adapters)
│   # MUST NOT import: src.telephony, src.web, src.pipeline
└── telephony/
    └── prompts.py        Keeps ONLY OUTBOUND_PROMPT_TEMPLATE (frozen text). build_outbound_prompt
                          moves wholly to common/call_brief.py (no re-export); call_manager
                          imports it from common and builds a CallBrief instead of 3 strings.

tests/test_modularity.py  +3 invariants (commit 1):
   test_intake_does_not_import_telephony / _web / _pipeline
```

The phone gateway **mounts** the intake router (`src/telephony/api.py`: `from src.intake.api import build_router; app.include_router(build_router(place_call_fn))`), passing a narrow `place_call` callable. Intake never imports `call_manager` — keeps the new invariants green and matches the operator-mount precedent.

### `CallBrief` contract (`src/common/call_brief.py`)

```python
class CallBrief(pydantic.BaseModel):
    goal: str                          # required, non-empty — maps to {goal}
    target_number: str                 # required, E.164-validated (validator here)
    target_name: str | None = None     # business/person being called
    known_facts: dict[str, str] = {}   # structured, ordered — replaces freeform context blob
    success_criteria: str              # required — sharpens DONE:/FAILED:
    constraints: list[str] = []         # hard limits; separately reviewable (safety)
    sensitive_facts: list[str] = []     # known_facts keys that are PII → masking
    fallback: str = ""                 # what to do if goal unreachable
    persona: str | None = None         # identity to speak as (v1 default)

def render_brief(brief: CallBrief) -> str: ...
def build_outbound_prompt(brief: CallBrief) -> str: ...   # refactored: takes the brief
```

- `render_brief` is the **only** structure→prose boundary: pure, deterministic, no network/model, **golden-output tested**. A snapshot test asserts `OUTBOUND_PROMPT_TEMPLATE`'s behavioral lines are byte-unchanged (drift guard).
- Brace-safe rendering: do **not** `str.format` brief-derived text (escape or template differently). Regression test: a brief whose fields contain `{`/`}`/JSON renders and places without raising.
- Both call sites migrate in the same change: `call_manager.py:491` builds a `CallBrief` (quick form maps number→`target_number`, description→`goal`, any context→`known_facts`); the dead `number` param is deleted.
- **Behavior preservation (D5):** the quick-form → minimal-`CallBrief` mapping must make `render_brief` reproduce today's quick-form prompt **byte-for-byte**. A characterization test captures the current `build_outbound_prompt(number, goal, context)` output for representative inputs and asserts the new path matches. The quick form's user-visible behavior does not change.

### `IntakeProvider` + service

- `src/intake/protocols.py:IntakeProvider` — `async def respond(messages, *, tools) -> IntakeTurn` where `IntakeTurn` is a sum type: assistant-text | tool-call | finalized-`CallBrief`. No streaming, no `cancel`, no `get_timings` (not a hot-path concern).
- `src/intake/factory.py` mirrors `llm/factory.py` (module-level registry, self-registering adapters). New `IntakeLLMConfig` (separate from `LLMConfig`) — `provider`, `url`, `model`, sampling, `guided` settings. "Anthropic later" = a registered adapter + config (isolated; honestly a small change, not zero).
- Adapters in `src/intake/adapters.py` wrap the existing `VLLMClient`/`AnthropicClient` HTTP plumbing to satisfy `IntakeProvider` (vLLM via OpenAI tools / guided-JSON params; Anthropic via native tool input schema).
- **`intake-llm` docker service**: `gemma-4-31B-it`, 4-bit (NVFP4 preferred; GPTQ-Int4 fallback), `device_ids:["2"]`, `CUDA_VISIBLE_DEVICES=0`, `:8015`, vLLM with guided-decoding enabled, optional speculative draft `gemma-4-31B-it-assistant`. Healthcheck like the existing gemma service.
- **Serve-spike (hard gate, before feature code):** download + (quantize if no ready 4-bit build) → serve on GPU 2 → `curl /v1/chat/completions` with `guided_json` against `CallBrief` → record VRAM, TTFT, tok/s, cold-start. If it cannot hit interactive latency or fit, revisit D2 before writing intake code.

### `IntakeSession` + completion + safety

- **Server-held**, keyed by opaque `intake_id`; in-memory, TTL ~30 min, hard session-count cap. Transport stays stateless-looking (client sends `intake_id`, not history). The session owns the accumulating canonical `CallBrief`.
- **Completion = one real tool, `finalize_brief`**, whose input schema *is* `CallBrief`, decoded under **schema-constrained generation** (vLLM guided JSON). "Interview done" ⇔ the model called `finalize_brief`. Fallback if local tool-calling is weak: a forced final guided-JSON extraction call (same schema). No `DONE:`-style string sniffing.
- C-ready by construction: future tools are more entries in the same dispatch loop. **No `tools=[]` stub, no no-op handler.**
- **Safety (hard v1 requirements):**
  - Provenance: every populated factual field (`known_facts` values, `target_number`, identifiers) must trace to a user message; server-side check rejects/flags invented values.
  - `should_auto_dial()` hard-returns `False`; auto-dial explicitly out of scope.
  - `/intake/confirm` re-validates the user-edited brief against the session's canonical brief + `constraints` before calling `place_call`; `intake_id`-scoped, rejects tampered/mismatched submissions.
  - `sensitive_facts` keys masked in intake logs.
  - `intake-llm` unreachable/slow → `/intake/*` returns a clear error; UI offers the quick-form fallback. Separate service/path/GPU, **zero shared state with the live call** — asserted by test.

### API & data flow

```
Browser intake UI (mounted on :8090)         [visual design: UX Designer]
  POST /intake/message {intake_id?, text}
     IntakeSession.advance() → IntakeProvider.respond(history, tools=[finalize_brief])
        ├─ assistant question  → {intake_id, assistant_text}  (loop)
        └─ finalize_brief call → CallBrief built → validate + provenance → store on session
                              → {intake_id, brief, rendered_prompt_preview, status:"ready"}
  user edits fields in UI
  POST /intake/confirm {intake_id, edited_brief}
     re-validate vs session canonical + constraints; should_auto_dial() == False
     → render_brief → build_outbound_prompt(brief) → PlaceCallRequest → place_call_fn(...)
  → existing outbound pipeline; call brain gemma-4-e4b UNCHANGED
```

Quick form, `POST /call`, operator console, `tests/harness/twilio_e2e.py`: untouched (both paths now build a `CallBrief`; quick form bypasses the interview).

## Error handling & edge cases

- Model never finalizes within N turns → return partial brief flagged `incomplete`; never auto-anything; user keeps chatting or cancels.
- Invalid/partial tool JSON (should not occur under guided decoding) → one forced-finalize retry; else surface "couldn't structure that, rephrase".
- Session TTL expiry mid-flow → `410`, restart intake.
- Tampered/mismatched `intake_id` or edited brief failing re-validation → reject, no call.
- Brief text with `{`/`}` → brace-safe render path (regression test).
- `intake-llm` down/slow → fail closed to quick form; live calls unaffected.

## Testing strategy

- **Default lane (pure, no GPU/servers):** 3 new modularity invariants (AST); `render_brief` golden-output + frozen-template snapshot; `CallBrief` validation (E.164, required fields, provenance helper); brace-safe render regression.
- **`[phone]` extra:** `IntakeSession` with a fake `IntakeProvider` (turn loop, finalize, TTL/eviction, partial-brief path); `/intake/*` via FastAPI `TestClient` with fake provider (message, confirm, confirm-rejects-tampered, fail-closed-when-provider-down).
- **Ship gate — offline extraction eval harness:** N scripted sample intakes (dealership, flight cancel, appointment, billing dispute…) → assert valid-`CallBrief` extraction rate ≥ a stated bar. Mirrors the project's "regression suite must pass before deploy" discipline.
- **Manual gate:** the model serve-spike (above) before any feature code.

## Build sequence (for the implementation plan)

1. `tests/test_modularity.py` +3 intake invariants (red until the package exists) + `src/intake/__init__.py`.
2. `src/common/call_brief.py`: `CallBrief`, `render_brief`, `build_outbound_prompt(brief)` + golden/frozen-template/brace tests.
3. Migrate `call_manager.py:491` + quick-form path to `CallBrief`; delete dead `number` param; full suite green.
4. Model serve-spike (manual gate) → record VRAM/TTFT/tok-s/cold-start in a sibling `docs/superpowers/specs/2026-05-19-outbound-chat-intake-spike.md` (matches the `-bugs.md` companion pattern of the modularity refactor).
5. `src/intake/`: `protocols.py`, `adapters.py`, `factory.py`, `IntakeLLMConfig`.
6. `src/intake/session.py` (dispatch loop, `finalize_brief`, provenance, TTL) + unit tests.
7. `src/intake/api.py` `build_router(place_call_fn)` + mount in `src/telephony/api.py` + TestClient tests.
8. `intake-llm` docker service; offline extraction eval harness + bar.
9. UI: request spec from `UX Designer`, implement against it.

## Risks / open items

- 4-bit `gemma-4-31B-it` serve on sm_120 + interactive latency — **resolved or revisited at the serve-spike**, not assumed.
- Whether a ready NVFP4/Int4 31B build exists on HF or we self-quantize (one-time, offline) — determined at step 4.
- Extraction-quality bar value — set empirically from the eval harness at step 8.

## References

- Reviews that hardened this design (2026-05-19): Reality Checker (model-cache reality, pluggability falsity, str.format hazard, safety) + Software Architect (seam placement, `src/common` contract, separate protocol, server session). Both grounded in file:line evidence.
- Precedent: `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md` (seam extraction, import-graph invariants, anti-scaffolding).
- Key files: `src/telephony/prompts.py`, `src/telephony/call_manager.py:488-500`, `src/telephony/api.py:49-89`, `src/llm/{base,factory,vllm_client,anthropic_client}.py`, `src/config.py:76-84`, `tests/test_modularity.py`, `docker-compose.yml`.
