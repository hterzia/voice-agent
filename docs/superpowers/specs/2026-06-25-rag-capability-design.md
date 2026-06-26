# RAG Capability — Refrigerator Troubleshooting Support Agent (P3)

> **Status:** Design (approved 2026-06-25; revised after AI-Engineer review 2026-06-25).
> Roadmap phase **P3 — RAG capability** (`docs/project-organization.md` §6).
> Exit gate: *"Orb answers from your corpus with citations, still in latency band."*
>
> **Review note:** revised to fix two blockers (config-injection path; event-loop
> blocking) and several should-fixes (empirical threshold/prefix calibration; filler
> single-emission invariant; retrieval-latency instrumentation; process-level model
> singleton). Changes are folded inline and flagged `[rev]`.

## 1. Context & goal

Ground the voice agent in a **document corpus** so it can answer from that corpus
rather than only from the LLM's parametric knowledge. The v1 corpus and use case:
a **refrigerator troubleshooting support line** — a caller describes a fridge
symptom, and the agent walks them through diagnosing and fixing it, grounded in a
detailed troubleshooting guide.

This is the **support/receptionist vertical** the roadmap names, built as a
**reusable retrieval capability** that happens to demo on fridges. The corpus is
authored in-repo (no external data dependency).

The capability plugs into the **tool-calling seam already shipped** (`src/tools/`,
`ToolCallingLLM` wrapped at `src.providers.create_providers`, commit `9c6d71f96`).
It is **tool-gated**: the LLM calls a `lookup_fridge_guide` tool when it needs the
guide. The pipeline core is **not modified** — both Orb and phone inherit the
capability through the existing provider seam (the anti-sprawl rule from
`docs/project-organization.md` §4–5: *never modify the core to add a capability*).

## 2. Non-goals (v1)

- **No always-on retrieval / pipeline augmentation.** Retrieval is tool-gated
  (user's explicit choice), reusing the seam — no new orchestrator path.
- **No vector database** (Chroma/Qdrant/FAISS-server). One guide is a small corpus
  (~150 chunks); in-memory numpy cosine is sufficient and faster to operate.
- **No GPU embedding service.** Embeddings run in-process (the workload is tiny).
- **No multi-corpus / multi-tenant management.** One index, one guide. A second
  knowledge base later = a second tool pointed at a second index; no engine change.
- **No spoken URL-style citations.** Citations are voice-appropriate (see §7).
- **No re-ranking model, query rewriting, or hybrid BM25+dense.** Dense top-k only.
  These are future options if retrieval quality proves insufficient.

## 3. Architecture overview

Two new isolated units plus a thin seam adapter:

```
data/knowledge/refrigerator-troubleshooting.md   ← the corpus (authored)
        │  (python -m src.rag build)
        ▼
src/rag/                       ← retrieval engine (LEAF package; reusable, no
  embedder.py                     pipeline/web/telephony/tool imports)
  index.py                     ← chunk + embed + cache  → index.npz + chunks.json
  retriever.py                 ← load cache; search(query,k) → [(text,score,source)]
  __main__.py                  ← `python -m src.rag build|query`
        │
        ▼
src/tools/knowledge_base.py    ← Tool adapter: lookup_fridge_guide → retriever
        │  (registered like weather/web_search; offloads to a thread)
        ▼
src.providers.create_providers ← UNCHANGED seam: wraps LLM with ToolCallingLLM
        │
        ├── Orb (web) ── inherits the tool
        └── phone ────── inherits the tool  (+ FRIDGE_SUPPORT_PROMPT persona)
```

**Data flow — one retrieval turn:**
```
caller: "my fridge isn't getting cold"
  → ASR → LLM (FRIDGE_SUPPORT_PROMPT + tool specs)
  → emits  TOOL_CALL: lookup_fridge_guide {"query":"fridge not getting cold"}
       · marker suppressed from TTS (existing ToolCallDetector)
       · filler spoken once: "Let me check the guide…"   (new, optional)
  → tool.run(): await asyncio.to_thread(retriever.search, …)   [rev: off-loop]
       · embed query (~10–30ms CPU) + cosine over ~150 chunks (sub-ms)
  → tool result = top-k sections, each tagged with its source heading path
  → LLM continues → grounded step-by-step answer referencing the section
  → TTS → caller
```

## 4. The corpus

**File:** `data/knowledge/refrigerator-troubleshooting.md` (authored as part of
implementation; comprehensive — the retrieval target must have real depth).

**Structure — organized by symptom** (how callers describe problems), so a single
symptom's content clusters into adjacent chunks:

- Each symptom is a top-level section: *Not cooling*, *Freezer not freezing*,
  *Fridge warm but freezer cold*, *Leaking water*, *Loud / noisy*, *Ice maker not
  working*, *Frost / ice buildup*, *Running constantly*, *Door won't seal*, *Water
  dispenser issues*, *Odors*, *Interior light out* (≥10–12 symptom areas).
- Within each symptom: **Likely causes** (ordered common→rare) → **Diagnostic
  steps** (in order, phone-friendly) → **DIY fixes** → **Safety / when to call a
  pro**.
- Brand-agnostic; covers common types (top-freezer, bottom-freezer, side-by-side,
  French door) with occasional brand/type notes.
- Explicit **safety callouts**: sealed refrigerant system, electrical, and gas
  issues are *call-a-pro*, never DIY.

**Markdown discipline for clean chunking:** consistent heading levels
(`##` symptom, `###` cause/step group) so the chunker can split on headings and
derive a heading path.

## 5. Retrieval engine (`src/rag/`)

A **leaf package** — must not import `src.pipeline`, `src.web`, `src.telephony`,
`src.tools`, `src.benchmark`, `src.operator`, or any stage. `src.config` is
permitted only in the `__main__` entry point (see §9). Enforced by a new
`tests/test_modularity.py` rule.

### 5.1 `embedder.py`
- Thin wrapper over `sentence-transformers`, model `BAAI/bge-small-en-v1.5`
  (~130 MB, downloads to the HF cache on first use).
- **`[rev] Process-level singleton.** A module-level cache keyed by
  `(model_name, device)` returns one shared `Embedder` per process. Each phone call
  builds its own provider stack (→ its own tool instance), so without this we'd load
  4× the model into RAM and pay 4 cold starts on a box already running ASR+TTS+LLM.
  The shared `SentenceTransformer` is stateless per `encode()` call and safe to call
  concurrently from worker threads.
- **Lazy-loaded**: the model is constructed on first `embed()` (or an explicit
  `warmup()`), not at import. The serving containers call `warmup()` at startup so
  the first real call doesn't pay the load (see §8.3).
- Interface: `Embedder.embed(texts: list[str], *, is_query: bool) -> np.ndarray`
  (L2-normalized rows → cosine == dot product). `dim` property.
- **`[rev] Query prefix is corpus-calibrated, not assumed.** bge-v1.5's query
  instruction (`"Represent this sentence for searching relevant passages: "`) is an
  **s2p** (short-query → long-passage) device; this corpus is short chunks (closer
  to s2s), where the prefix is often net-neutral or slightly harmful. So: the prefix
  is **configurable** (`query_prefix`, applied to queries only when non-empty, never
  to corpus chunks), and the build/query smoke step (§5.4, §11) measures **prefix-on
  vs prefix-off** on the real index and we keep whichever separates on- from
  off-corpus better. Default ships as the calibrated choice, not a guess.

### 5.2 `index.py`
- `chunk_markdown(text) -> list[Chunk]`: split on headings; each `Chunk` = `{text,
  source}` where `source` is the heading path (`"Not Cooling › Dirty condenser
  coils"`). Target ~100–250 words/chunk; merge tiny sections up, split oversized
  ones on paragraph boundaries.
- `build_index(corpus_path, out_dir, embedder)`: chunk → embed all chunks
  (`is_query=False`) → write `index.npz` (float32 matrix `[n, dim]`) + `chunks.json`
  (`[{text, source}]`, parallel order) + a `manifest` (embedding model name, corpus
  SHA, dim, count). Deterministic; safe to re-run.

### 5.3 `retriever.py`
- `Retriever(index_dir, embedder)`: loads `index.npz` + `chunks.json` once
  (in-process). **`[rev] Fail loud on a bad index:** missing files or a
  manifest/model mismatch raise `IndexError`/`ValueError` **at load time** with a
  "run `python -m src.rag build`" message — a stale support line must not silently
  serve wrong data. (The tool decides how to surface this; see §6.)
- `search(query, k, min_score) -> list[Hit]`, `Hit = {text, source, score}`. Embed
  query (`is_query=True`) → dot-product vs matrix → top-k above `min_score`. **Pure
  and synchronous** (microseconds for the math; the embed forward-pass is the cost).
  The **tool** wraps this in `asyncio.to_thread` (§6) so it never runs on the event
  loop. Returns `(hits, embed_ms, search_ms)` so the tool can instrument latency.
- No pipeline/tool imports — testable with a hand-built tiny index + a fake embedder.

### 5.4 `__main__.py`
- `python -m src.rag build` — (re)build the index from the configured corpus
  (reads paths via `src.config`; constructs the engine with plain values).
- `python -m src.rag query "fridge is warm" [--no-prefix]` — print top-k hits with
  sources + **scores**; the calibration/smoke tool for §5.1 (prefix A/B) and §8.1
  (`min_score`). Also the ingestion smoke test.

## 6. The tool adapter (`src/tools/knowledge_base.py`)

A `Tool` (the contract in `src/tools/base.py`): thin adapter, no retrieval logic
of its own.

- `name = "lookup_fridge_guide"` (configurable label).
- `description`: one line telling the LLM when to call it — e.g. *"Look up
  refrigerator troubleshooting steps from the support guide. Use this whenever the
  caller describes a fridge symptom or asks how to fix something."*
- `parameters`: `{"type":"object","properties":{"query":{"type":"string",
  "description":"the symptom or question to look up, in the caller's words"}},
  "required":["query"]}`  **`[rev]` (`required` included, matching weather/web_search).**
- `run(args)`:
  1. validate `query` (raise `ToolError` on missing/empty → registry turns it into a
     recoverable message; a tool never crashes a turn).
  2. **`[rev]` `hits, embed_ms, search_ms = await asyncio.to_thread(
     self._retriever.search, query, k, min_score)`** — the sync embed/search runs in
     a worker thread, never on the orchestrator's event loop.
  3. format hits into the plain-text result the LLM reads, **each prefixed with its
     source heading** so the model can ground and reference it, e.g.:
     ```
     From the troubleshooting guide:
     [Not Cooling › Dirty condenser coils] Dust on the condenser coils ... steps ...
     [Not Cooling › Blocked vents] If the vents between freezer and fridge ...
     ```
  4. on **no hits above threshold**, return a clear "nothing specific found in the
     guide for that — ask the caller to describe the symptom differently" message
     (the agent recovers conversationally rather than hallucinating).
  5. **`[rev]` record `{tool, args, result, latency_ms: embed_ms+search_ms,
     sources:[…]}` so the demo/transcript can verify the latency gate and the
     citations** (`ToolCallingLLM.last_trace` carries it; see §7.3, §11).
- **`[rev] Retriever construction & index errors.** The retriever/embedder are the
  process-level singletons (§5.1). The tool builds/touches them via a factory at
  **registry-build time and calls `warmup()`**, so a missing/stale index **fails
  loud at startup** (operator sees it) rather than being swallowed by the registry's
  per-tool `try/except` (which would silently drop the tool). Rationale: a support
  line with no guide should fail to start, not answer ungrounded. `aclose()` is a
  no-op.

## 7. Support experience: persona, filler, citations

### 7.1 Persona — `FRIDGE_SUPPORT_PROMPT`
- A selectable inbound persona (new prompt). Behavior: greet as a fridge
  troubleshooting assistant → ask for the symptom → **call `lookup_fridge_guide`**
  → walk the caller through **one step at a time** (voice — never dump a list) →
  confirm each step's result before the next → **safety-first** (stop and recommend
  a professional for refrigerant/electrical/gas; never coach those).
- **Selection is config-driven and backward-compatible**: a
  `phone.inbound_persona` setting (`"default"` | `"fridge_support"`), defaulting to
  `"default"` so the existing `INBOUND_PROMPT` behavior is unchanged. The phone
  bootstrap picks the prompt from this setting. (Orb uses the same tool via the
  seam; its prompt selection is out of scope for v1 — the phone is the demo
  surface, Orb inherits the tool for free.)

### 7.2 Filler (latency-gate enhancement to `ToolCallingLLM`)
- Tool-gated retrieval costs a second LLM round-trip (~1.5–2 s). `ToolCallingLLM`
  gains an **optional filler** so that round-trip isn't dead air: a short
  configurable phrase ("Let me check the guide…") is **yielded downstream to TTS**.
- **`[rev] Exact single-emission invariant** (so weather/web_search don't regress):
  - the filler is yielded **once per turn**, on the **first** loop iteration where
    `detector.is_tool` is true, **after** the `if not detector.is_tool: return` check
    and **before** `self._registry.run(...)`, guarded by a `filler_emitted` flag;
  - it is **not** emitted on a non-tool turn (the early-return prose path), on the
    budget-exhausted final answer, or at all when `tool_call_filler` is empty;
  - it bypasses the `ToolCallDetector` (it's a string the wrapper yields directly,
    not an inner-stream token), so TTS suppression of the tool marker is untouched.
  - Unit tests cover: fires-once on a tool turn; multi-step turn still fires once;
    never on a non-tool turn; never when unset.

### 7.3 Citations (meets the gate, voice-appropriately)
- Each tool result carries the **source heading path** per hit; the prompt has the
  agent reference the topic in speech ("Based on the no-cooling steps, first
  check…"). **No URLs are spoken.**
- **`[rev]` The exact sources + retrieval latency are captured** on
  `ToolCallingLLM.last_trace` (`sources`, `latency_ms`) and logged; Orb's transcript
  and the diagnostics turn-record surface them. This is the "with citations" the gate
  requires, rendered for voice, and makes both *grounding* and *latency band*
  verifiable rather than asserted.

## 8. Configuration & dependencies

### 8.1 Config (`src/config.py` + `config/settings.yaml`)
- **`[rev] RAG config nests under `ToolsConfig`** (the tool factory only receives
  `ToolsConfig` via `build_registry` — there is no path for a separate top-level
  `rag:` block to reach the tool). Add `ToolsConfig.rag: RagConfig` with:
  `corpus_path`, `index_dir`, `embedding_model = "BAAI/bge-small-en-v1.5"`,
  `device = "cpu"`, `top_k = 4`, `min_score` (**placeholder `0.3`, set empirically
  by the §5.4 query smoke step — not a decision**), `query_prefix` (**calibrated
  on/off per §5.1**).
- Add `ToolsConfig.tool_call_filler: str = ""` (empty = filler off).
- Add `lookup_fridge_guide` to the demo's enabled `tools.names`.
- New `phone.inbound_persona: "default" | "fridge_support"` (default `"default"`).
- Settings-beat-defaults rule respected (YAML is the live source of truth).

### 8.2 Dependencies (`pyproject.toml`)
- New optional extra: `rag = ["sentence-transformers>=3.0"]` (reuses the torch
  already in the `web`/`phone` extras; no new torch). Document in CLAUDE.md.
- `bge-small-en-v1.5` auto-downloads to the existing HF cache mount on first use.

### 8.3 Wiring
- `src/providers.py`: add `import src.tools.knowledge_base` to the tool-registration
  block; its factory reads `getattr(tools_cfg, "rag", None)` and constructs the tool
  with plain values. **`[rev]` The factory builds the singleton retriever and calls
  `warmup()`** so model-load + index validation happen at provider-build (startup),
  off the hot path and fail-loud. Nothing else in `create_providers` changes — the
  LLM is already wrapped with `ToolCallingLLM` when tools are enabled.

## 9. Modularity & boundaries

- `src/rag/` is a **leaf**: a new `tests/test_modularity.py` assertion mirrors
  `test_diagnostics_is_a_leaf` but is **slightly looser** — it forbids
  `src.pipeline`, `src.web`, `src.telephony`, `src.tools`, `src.benchmark`,
  `src.operator`, and stage packages, while **permitting `src.config`** (used only by
  `src/rag/__main__`). The engine modules (`embedder`, `index`, `retriever`) take
  plain values and never import config.
- `src/tools/knowledge_base.py` may import `src.rag` (the tools layer is the
  capability layer); it must not import pipeline/web/telephony — same rule the other
  tools already follow.
- **`[rev]` Concurrency:** the `Embedder`/index are process-level singletons (§5.1),
  shared read-only across the per-call tool instances; `encode()` runs under
  `asyncio.to_thread`, safe to call concurrently for a shared stateless model. No
  per-call model copies.

## 10. Testing

All external models mocked in unit tests (no model download in CI):

- **retriever**: top-k ordering, `min_score` filtering, empty-index, missing-index
  and manifest-mismatch **fail-loud** errors, latency tuple returned. Hand-built tiny
  matrix + fake embedder — no model.
- **index/chunker**: heading split, heading-path `source` derivation, tiny/oversized
  chunk handling, manifest written (model + corpus hash). Tiny fixture markdown.
- **embedder**: lazy-load (model not constructed until first `embed`/`warmup`);
  **process-level singleton returns the same instance**; query-prefix applied to
  queries only and skipped when empty. Mock `SentenceTransformer`.
- **tool adapter**: result formatting incl. source tags, empty-hits message,
  missing-`query` `ToolError`, `last_trace` carries `latency_ms`+`sources`, **search
  invoked via `asyncio.to_thread` (not inline on the loop)**. Mock retriever.
- **filler**: the four §7.2 cases (fires-once on tool turn; once on multi-step turn;
  never on non-tool turn; never when unset). Extends `tests/test_tools.py`.
- **config**: `RagConfig` nested under `ToolsConfig`, `tool_call_filler`,
  `inbound_persona` defaults + YAML override.
- **modularity**: `src/rag` leaf rule (permits `src.config`, forbids the rest);
  full `test_modularity.py` stays green.
- **persona**: `fridge_support` selects `FRIDGE_SUPPORT_PROMPT`; `default` unchanged.

Broad `pytest tests/ -q` must stay green (currently 1077 passed / 5 skipped).

## 11. Demo, calibration & exit gate

- `scripts/rag_demo.py` (mirrors `scripts/tool_demo.py`): runs real fridge questions
  through the tool-augmented **live** LLM against the **real** built index, printing
  the retrieved sources, **scores**, **retrieval latency_ms**, and the grounded spoken
  answer. Run for real before claiming done. Cases:
  - "my fridge isn't getting cold" (single symptom),
  - "there's water pooling under the crisper drawer" (colloquial),
  - "the ice maker stopped working" (single symptom),
  - **`[rev]`** "it's warm and making a loud noise" (**multi-symptom** — check
    `top_k=4` covers both intents),
  - an off-corpus question (graceful "not in the guide" path).
- **`[rev] Calibration deliverable:** from `python -m src.rag query` over the demo
  set, record observed scores for on- vs off-corpus hits and **set `min_score` and
  `query_prefix` from that separation** (don't ship the `0.3`/prefix-on guesses).
- **Exit gate (roadmap P3):** the agent answers a fridge question **from the
  corpus**, **citing the section** (source + latency captured in the trace/transcript),
  **within the latency band** (retrieval turn ≈ ~1.8 s two-round-trip + ≤~30 ms
  search, covered by the filler; non-retrieval turns unaffected — verified via the
  recorded `latency_ms`, not asserted).

## 12. Build sequence

1. **Corpus** — author `refrigerator-troubleshooting.md` (the retrieval target).
2. **`src/rag/`** — embedder (singleton + lazy + warmup) → index/chunker → retriever
   (fail-loud, latency tuple) → `__main__`; unit tests (mocked). Install
   `sentence-transformers`, build the real index, smoke-test with
   `python -m src.rag query`, **calibrate `min_score`/`query_prefix`** (§11).
3. **Config + deps** — `RagConfig` nested on `ToolsConfig`, `tool_call_filler`,
   `inbound_persona`; `pyproject` `rag` extra.
4. **Tool adapter** — `src/tools/knowledge_base.py` (`to_thread`, `required` schema,
   latency on trace) + registration + warmup in `src/providers.py`; unit tests.
5. **Filler** — `ToolCallingLLM` single-emission filler + the four tests.
6. **Persona** — `FRIDGE_SUPPORT_PROMPT` + config-driven selection in the phone
   bootstrap + test.
7. **Demo** — `scripts/rag_demo.py`; run against the live LLM + real index; capture
   transcript with sources + latency.
8. **Verify** — broad suite green; modularity green; ruff clean; demo transcript
   captured. **`[rev]` Commit the built index** (`index.npz`+`chunks.json`, ~230 KB)
   so deploys need no build step; the manifest guards staleness. Do **not** flip the
   live `phone.inbound_persona` to `fridge_support` without a heads-up (it's a live
   behavior change).

## 13. Risks & mitigations

- **Retrieval quality on colloquial phrasing** ("it's warm" vs "not cooling").
  bge-small + the symptom-clustered corpus should handle it; the `query` is the
  caller's own words. Mitigation: **empirical `min_score`/`prefix` calibration**
  (§11); the off-corpus test guards the no-hit path. Re-ranking is a documented
  future option, not v1.
- **`[rev]` Multi-symptom / split-intent queries** ("warm *and* noisy") span two
  top-level sections; pure top-k over per-cause chunks may favor one intent. v1
  accepts this (re-ranking/hybrid deferred); the demo's multi-symptom probe (§11)
  surfaces whether `top_k=4` covers it, and the agent can ask a follow-up.
- **`[rev]` Event-loop blocking** — addressed: `asyncio.to_thread` for search, and
  model load happens at startup `warmup()`, not on the hot path.
- **`[rev]` Memory / cold start under concurrency** — addressed by the process-level
  singleton (one model, shared) + startup warmup.
- **Index staleness** after editing the guide — the manifest (model + corpus hash)
  detects it and **fails loud** with a rebuild message.
- **`sentence-transformers` dependency weight** — reuses existing torch; isolated in
  the `rag` extra so non-RAG installs are unaffected.

## 14. Deployment & the missing-extra carve-out (added post-implementation)

A deployment reality the original design missed: the running `web` and
`phone-gateway` **container images install only `.[web]`/`.[phone]` — not the `rag`
extra — and do not mount `./data`.** With `lookup_fridge_guide` staged in the live
`tools.names` and warmup strictly fail-loud, the *next* `docker compose restart`
(the normal way to pick up the bind-mounted `./src` edits) would hit
`import sentence_transformers` → `ImportError` → `create_providers` raises → the
gateway crashes. (The currently-running containers pre-date the edits and load
config once at startup, so they are **unaffected until a restart**.)

**Resolution — refined warmup, not strict fail-loud `[rev2]`:** the eager warmup in
`src/providers.py` distinguishes failure modes:

- **`ImportError`** (the `rag` extra isn't installed in *this* process — the
  capability simply isn't provisioned here) → log a warning and **drop only
  `lookup_fridge_guide`** from the registry; weather / web_search / live calls are
  unaffected. A restart of the current images is now safe.
- **Any other error** (missing/stale index, bad config — the extra *is* installed
  but the guide is broken) → **propagate / fail loud**, preserving the spec's intent
  that a provisioned support line with a bad guide must not start.

Covered by two tests in `tests/test_providers.py`
(`test_knowledge_base_missing_rag_extra_degrades_gracefully`,
`test_knowledge_base_bad_index_fails_loud`).

**To actually run the fridge support line live** (a deliberate, separate deploy
step — not done by this change):
1. add the `rag` extra to `Dockerfile.web` + `Dockerfile.phone` and **rebuild** the
   images;
2. make `data/knowledge/index/` reachable in-container (mount `./data:/app/data` or
   `COPY` it in) — the built index is committed, so no in-container build is needed;
3. flip `phone.inbound_persona` to `fridge_support`;
4. `docker compose up -d` (rebuild) the web/phone-gateway services.

Until then the capability is **fully built, tested, and demoable on the host**
(`scripts/rag_demo.py`), staged in config, and **inert in the live containers**.

## 15. Retrieval-quality tuning (post-deploy, 2026-06-25)

After going live (general assistant, all three tools), the dense-only retrieval
was measurably noisy on colloquial phrasing. Built a labeled eval harness
(`scripts/rag_eval.py`: 25 colloquial queries → acceptable symptom sections;
metrics top-1 / recall@k / MRR + on/off-corpus score separation) and swept the
options. Findings, all measured against the real corpus:

| Config | top-1 | recall@4 | MRR | score sep |
|--------|-------|----------|-----|-----------|
| bge-small (original) | 72% | 100% | 0.82 | +0.034 |
| bge-base | 84% | 100% | 0.90 | +0.069 |
| **bge-base + contextualized chunks (DEPLOYED)** | **92%** | **100%** | **0.96** | **+0.095** |
| bge-large | (≈84%) | 100% | — | +0.058 |
| + cross-encoder reranker (ms-marco / bge-reranker) | **regressed** | — | — | — |
| + bge query prefix (s2p) | no top-1 gain | — | — | worse |

**Adopted (drop-in; no image rebuild — model is in the mounted HF cache):**
1. **`embedding_model: BAAI/bge-base-en-v1.5`** (was bge-small).
2. **Contextualized chunks** — `src/rag/index.py:contextualize()` embeds each chunk
   as `"<heading>. <body>"` while **storing the plain body** (the agent still reads
   clean passages; only retrieval is anchored to the symptom). +8 pts top-1 over
   bge-base alone.
3. **`min_score: 0.57`** recalibrated for the new score distribution (mid-gap between
   the highest off-corpus top-1 ~0.531 and the lowest on-corpus top-1 ~0.626).

**Rejected:** cross-encoder rerankers (ms-marco / bge-reranker both *regressed*
top-1 — trained for web-search relevance, they misrank short troubleshooting
chunks); the bge s2p query prefix (no top-1 gain, worse separation); bge-large
(marginal vs base, heavier, worse separation). Re-run `scripts/rag_eval.py` after
any corpus/model/chunking change. `./data` is now bind-mounted into the
containers, so a host-side `python -m src.rag build` + restart updates the live
index with no image rebuild.
