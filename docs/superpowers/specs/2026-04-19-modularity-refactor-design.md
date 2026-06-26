# Modularity Refactor — Design

**Date:** 2026-04-19
**Status:** Design (approved)
**Scope:** 6 items; single branch; everything lands together.
**Approach:** In-place refactor with characterization tests (strangler only for item #1).

## Goal

Remove the three modularity leaks, two cosmetic frictions, and the dormant "Supervisor + Director" intelligence tiers identified in the 2026-04-19 workspace analysis, so that:

1. The voice pipeline (`src/pipeline/`) is product-agnostic and reusable by a future third product.
2. All four pipeline stages (VAD, ASR, LLM, TTS) are provider-switchable by config — no factory edits required to add a provider.
3. Telephony transports are pluggable via a registry — adding WhatsApp / SIP / Zoom is a new file, not a `call_manager` edit.
4. The operator console is a logical separate product that happens to be mounted by the phone gateway today.
5. Shared utilities live in `src/common/` rather than a floating `src/streaming.py`.
6. The supervisor (8B inline manager) and director (Sonnet async layer) are fully removed from `src/`, config, and tests — the system runs on one LLM (Gemma 4 E4B) with no wrapper tiers.

## Non-goals (YAGNI)

- No new transports (WhatsApp / SIP) — just the registry seam.
- No new VAD / ASR implementations — just the factories.
- No operator console port change or extraction into a separate binary.
- No behavior changes visible to the Orb or Phone Gateway products.
- No training / benchmark changes.
- No feature-flag scaffolding.

## Current State (evidence)

Verified with import-graph trace on 2026-04-19.

### Leak #1 — Orchestrator knows about phones

`src/pipeline/orchestrator.py:42-76` accepts these phone-specific parameters:

| Parameter                     | Source concern                          |
| ----------------------------- | --------------------------------------- |
| `conversation`                | `src/llm/conversation.py:ConversationManager` |
| `hold_detector`               | `src/telephony/hold_detector.py:HoldDetector` |
| `signal_filter`               | `src/telephony/...:CompletionSignalFilter`   |
| `timeout_manager`             | `src/telephony/timeout.py:CallTimeoutManager` |
| `phone_mode` (bool)           | branches behavior in the pipeline loop  |
| `phone_llm_temperature`       | phone-specific sampling override        |
| `phone_llm_max_tokens`        | phone-specific sampling override        |

Plus a lazy `from src.llm.conversation import ConversationManager` inside `_pipeline_loop` (orchestrator.py:241). The generic pipeline is today phone-flavored.

### Leak #2 — Provider factory only half config-driven

`src/providers.py:13-15` hard-codes `SileroVAD` and `Qwen3ASR`. Only LLM (binary `anthropic` vs `vllm` branch) and TTS (string-keyed `src/tts/factory.py`) are switchable.

### Leak #3 — Two wiring points

`src/providers.py` for long-lived providers owned by `Orchestrator`. `src/web/api.py:28-31` imports implementations directly to build per-request providers for the stateless HTTP endpoints. Intentional design, but no single policy.

### Friction #4 — Operator console entangled with phone API

`src/telephony/api.py` (~500 LOC) mixes: phone routing (Twilio webhook handlers), outbound call REST, recordings, and operator console (`/ws/calls`, `/ws/operator`, `/operator/*`). Operator concerns don't logically require knowledge of Twilio.

### Friction #5 — `streaming.py` is a utility drawer

`src/streaming.py` holds `iter_sse_chunks` + `CancellableStreamMixin`. Only 2 import sites today, but if any future shared helper appears it will have nowhere obvious to go.

### Dead concept #6 — Supervisor + Director tiers

`src/llm/supervisor.py` (`SupervisedLLMProvider`, ~370 LOC) wraps an LLM with an 8B manager that returns JSON guidance per turn. `src/llm/director.py` (`DirectorLayer`, ~215 LOC) is an async Sonnet strategic layer that produces call plans and checkpoint notes.

Their runtime status today:
- `supervisor.enabled: false` in `config/settings.yaml:82` — supervisor is never constructed.
- `director.enabled: true` in `config/settings.yaml:87` — director **is** constructed, but only reaches a call when `SupervisedLLMProvider` wraps the LLM. Since supervisor is off, director is instantiated at startup then discarded. Dead wiring.
- The 8B vLLM container at port 8021 that `supervisor.url` points at is not in `docker-compose.yml` — no manager backend is running regardless of the flag.

They were built for the retired 4B-employee + 8B-coach + Sonnet-director + Opus-judge architecture (spec: `docs/superpowers/specs/2026-04-03-smart-phone-agent-design.md`, commit `70b38b5` retired the stack). The Opus-as-offline-scorer role survives independently in `training/eval/score.py` and does not depend on either module. Removing these modules removes ~1100 LOC (two source files + two test files) and eliminates a wiring pathway that confuses anyone reading `providers.py` today.

## Target Architecture

```
src/
├── common/
│   └── streaming.py             (#5 — moved from src/streaming.py)
├── vad/
│   ├── base.py
│   ├── factory.py               (#2 — new: create_vad(config) via registry)
│   └── silero.py
├── asr/
│   ├── base.py
│   ├── factory.py               (#2 — new)
│   └── qwen3.py
├── llm/
│   ├── base.py
│   ├── factory.py               (#2 — new; subsumes the anthropic/vllm branch)
│   ├── vllm_client.py
│   ├── anthropic_client.py
│   └── conversation.py          (#6 — director.py + supervisor.py DELETED)
├── tts/
│   ├── base.py
│   ├── factory.py               (already exists; gets a uniform registry)
│   └── ...implementations
├── pipeline/
│   ├── orchestrator.py          (#1 — generic; phone params removed)
│   ├── hooks.py                 (#1 — extended with gate_audio + sampling_overrides)
│   ├── streaming.py             (TextFlusher — unchanged)
│   ├── interruption.py          (unchanged)
│   ├── latency_tracker.py       (unchanged)
│   └── vad_fsm.py               (unchanged)
├── telephony/
│   ├── phone_orchestrator.py    (#1 — new; composes Orchestrator + PhonePipelineHooks)
│   ├── transports/              (#3 — new)
│   │   ├── __init__.py          (register_transport, get_transport registry)
│   │   └── twilio/              (twilio_bridge, twilio_routes, twilio_transport moved here)
│   ├── call_manager.py          (uses get_transport; constructs PhoneOrchestrator)
│   ├── active_call.py           (unchanged)
│   ├── api.py                   (slimmed — phone REST + webhooks only)
│   └── ...
├── operator/                    (#4 — new package)
│   ├── api.py                   (FastAPI router: /ws/calls, /ws/operator, /operator/*)
│   ├── protocols.py             (CallRegistry protocol)
│   └── static/                  (operator.html, recordings.html)
├── providers.py                 (#2 — thin: calls create_vad/create_asr/create_llm/create_tts)
├── state.py
└── config.py
```

## Item Specifications

### #5 — `streaming.py` → `src/common/streaming.py`

- Create `src/common/__init__.py` (empty).
- `git mv src/streaming.py src/common/streaming.py`.
- Update the 2 import sites (`src/llm/vllm_client.py`, `src/tts/orpheus.py`) to `from src.common.streaming import ...`.
- Add a redirect shim at `src/streaming.py` that re-exports from `src.common.streaming` for backwards compat with any user scripts — **delete this shim at the end of the branch** once grep confirms no remaining references.

**Tests:** existing tests pass unchanged.

### #2 — Uniform provider factory

- Add `src/vad/factory.py`, `src/asr/factory.py`, `src/llm/factory.py`.
- Each factory module owns a module-level `_REGISTRY: dict[str, Callable[..., Provider]]` and exposes `register(name, factory)` and `create_<stage>(config)`.
- Each implementation module calls `register(...)` at import time. `src/vad/silero.py` registers `"silero"`; `src/asr/qwen3.py` registers `"qwen3"`; `src/llm/vllm_client.py` registers `"vllm"`; `src/llm/anthropic_client.py` registers `"anthropic"`.
- `src/tts/factory.py` gains the same shape (it currently has a pseudo-registry by switch statement).
- `src/providers.py` becomes (after item #6 deletes the supervisor/director wrapping):
  ```python
  def create_providers(config):
      from src.vad.factory import create_vad
      from src.asr.factory import create_asr
      from src.llm.factory import create_llm
      from src.tts.factory import create_tts_provider
      vad = create_vad(config.vad)
      asr = create_asr(config.asr)
      llm = create_llm(config.llm)
      tts = create_tts_provider(...) if config.tts.url else None
      return vad, asr, llm, tts
  ```
- Return tuple remains `(vad, asr, llm, tts)` — exactly as today. No wrapper tiers.
- `config.vad.provider` defaults to `"silero"`; `config.asr.provider` defaults to `"qwen3"` (both already exist in `config/settings.yaml`, just unread today).

**Tests:**
- `test_providers_factory.py`: each `create_*` returns the expected class for each registered name; unknown name raises `KeyError` with a helpful message.
- Existing `test_config.py` / `test_providers.py` continue to pass.

### #3 — Transport registry for telephony

- New `src/telephony/transports/__init__.py` with:
  ```python
  # TransportFactory returns an object implementing the existing telephony
  # protocols defined in src/telephony/protocols.py:
  #   - CallBridge:    bidirectional media stream for an in-progress call
  #   - CallResources: REST-like handles for place/hangup/query
  # Concretely today, `TwilioTransport` bundles both.
  class Transport(Protocol):
      def make_bridge(self, call_id: str) -> CallBridge: ...
      def make_resources(self) -> CallResources: ...

  TransportFactory = Callable[[PhoneConfig], Transport]

  _REGISTRY: dict[str, TransportFactory] = {}
  def register_transport(name: str, factory: TransportFactory) -> None: ...
  def get_transport(name: str, config: PhoneConfig) -> Transport: ...
  ```
  The `Transport` protocol is the new abstraction; `src/telephony/protocols.py:CallBridge/CallResources` are preserved unchanged and referenced from it. Current `TwilioTransport` already exposes the pieces — wrapping it to implement `Transport` is a near-trivial adapter.
- Move `src/telephony/twilio_bridge.py`, `twilio_routes.py`, `twilio_transport.py` into `src/telephony/transports/twilio/` (preserve module names).
- `twilio_transport.py` calls `register_transport("twilio", ...)` at import time.
- `src/telephony/call_manager.py` replaces any direct Twilio reference with `get_transport(config.phone.default_outbound_transport)`.
- `tests/harness/adb.py` implements the same transport protocol (optional; do only if it simplifies existing tests — not required).

**Tests:**
- `test_transport_registry.py`: register/get round-trip; unknown transport raises with helpful message.
- `test_twilio_registration.py`: importing `src.telephony.transports.twilio` registers "twilio".
- Existing Twilio unit tests (`test_twilio_bridge.py`, `test_twilio_transport.py`, `test_twilio_call_bridge.py`, `test_twilio_config.py`, `test_twilio_routes.py` if present) continue to pass.

### #4 — Extract operator console

- New `src/operator/` package.
- `src/operator/protocols.py` defines:
  ```python
  class CallRegistry(Protocol):
      def list_calls(self) -> list[CallInfo]: ...
      def get_call(self, call_id) -> CallInfo | None: ...
      def subscribe(self, cb) -> unsubscribe: ...
      async def takeover(self, call_id): ...
      async def handback(self, call_id): ...
      async def whisper(self, call_id, text): ...
      async def inject(self, call_id, text): ...
      async def steer(self, call_id, text): ...
  ```
- `src/operator/api.py` exposes a single **factory function**:
  ```python
  def build_router(registry: CallRegistry) -> APIRouter:
      """Return a FastAPI router wired against the given CallRegistry.

      The router is built per-registry (not a module-level singleton), so a
      future deployment could mount multiple operator consoles in one process
      if needed. Today the phone gateway calls build_router once with its
      CallManager-backed registry and mounts the result on :8090.
      """
  ```
  The router serves:
  - `GET /calls`
  - `WS /ws/calls`
  - `WS /ws/operator`
  - `WS /ws/operator/{call_id}`
  - `POST /operator/{takeover,handback,whisper,inject,steer}`
  - `GET /` (operator.html)
  - `GET /center`
  - `GET /live/{call_id}`
- Move `src/telephony/static/operator.html` and `recordings.html` to `src/operator/static/`.
- `src/telephony/call_manager.py` (or a thin adapter) implements `CallRegistry`.
- `src/telephony/api.py` calls `from src.operator.api import build_router; app.include_router(build_router(call_manager))` — the phone gateway continues to serve operator routes on :8090.
- Everything externally visible (URLs, WS payload shapes, HTML) stays identical.

**Tests:**
- Characterization tests first (write before moving code) using `TestClient`:
  - `GET /calls` returns the same shape before and after.
  - `POST /operator/takeover` produces the same side-effect on a mock `CallRegistry`.
  - `WS /ws/calls` broadcasts `call_added` / `state` / `call_ended` in the same envelope.
- Existing `test_operator.py`, `test_operator_e2e.py`, `test_call_state_broadcast.py`, `test_recordings_api.py` continue to pass.

### #1 — Lift phone-mode out of Orchestrator (strangler)

Two-phase.

**Phase 1a — extend hooks.** Add to `src/pipeline/hooks.py`:
```python
class PipelineHooks:
    ...existing methods...
    async def gate_audio(self, vad_prob: float) -> bool:
        """Return False to drop this audio chunk. Default: always process."""
        return True
    async def sampling_overrides(self) -> dict:
        """Return kwargs to merge into LLM chat_stream call. Default: none."""
        return {}
```
`CompositeHooks` gets fan-in logic (gate is AND; sampling merges).

**Phase 1b — build PhoneOrchestrator alongside (composition, not inheritance).** New `src/telephony/phone_orchestrator.py`:
```python
class PhonePipelineHooks(PipelineHooks):
    def __init__(self, hold_detector, signal_filter, timeout_manager, conversation, temperature, max_tokens): ...
    async def gate_audio(self, vad_prob): ...   # uses hold_detector
    async def sampling_overrides(self): return {"temperature": ..., "max_tokens": ...}
    async def on_transcript(self, role, text): ...  # feeds timeout_manager + conversation

class PhoneOrchestrator:
    """Composes (not inherits) an Orchestrator.

    Owns phone-specific collaborators (hold_detector, signal_filter,
    timeout_manager, conversation) and injects them through a PhonePipelineHooks
    instance. Orchestrator itself stays generic and unaware of telephony.
    """
    def __init__(self, config, state, providers, capture_q, playback_q, *,
                 hold_detector, signal_filter, timeout_manager, conversation,
                 hooks: PipelineHooks | None = None):
        self._phone_hooks = PhonePipelineHooks(hold_detector, signal_filter,
                                               timeout_manager, conversation, ...)
        combined = CompositeHooks([self._phone_hooks, hooks]) if hooks else self._phone_hooks
        self._inner = Orchestrator(config, state, *providers, capture_q, playback_q, hooks=combined)
    def run(self): return self._inner.run()
    # + pass-throughs for any methods CallManager needs (set_tts, cancel, etc.)
```
Composition is an explicit choice: it keeps Orchestrator's public surface constrained, avoids leaking phone state into its `self`, and lets us add a second wrapper (e.g. `WhatsAppOrchestrator`) later without a subclass explosion.

### #6 — Remove supervisor + director

The 4B-employee + 8B-supervisor + Sonnet-director + Opus-judge intelligence stack was retired when Gemma 4 E4B replaced the Qwen LLM stack (commit `70b38b5`). `supervisor.enabled: false` in prod; the Director is instantiated but never reaches a live call because it only connects via the disabled supervisor wrapper. This item deletes the concept from the live system. Opus-as-offline-scorer is unaffected (that lives in `training/eval/score.py` and has no code dependency on `src/llm/director.py`).

**Deletions**

| Target | Action |
|--------|--------|
| `src/llm/supervisor.py` | Delete (~370 LOC). Exports `SupervisedLLMProvider`, `GUIDANCE_SCHEMA`, `DEFAULT_SUPERVISOR_PROMPT`. |
| `src/llm/director.py` | Delete (~215 LOC). Exports `DirectorLayer`. |
| `src/providers.py` lines 51–76 | Delete the director instantiation + supervisor wrapper block (already reflected in the `create_providers` sketch under #2). |
| `src/config.py` | Delete `SupervisorConfig` (line 101), `DirectorConfig` (line 114), and the two fields on `AppConfig` (lines 174–175). |
| `config/settings.yaml` lines 80–99 | Delete the `supervisor:` and `director:` blocks. |
| `tests/test_supervisor.py` | Delete entire file (~550 LOC). |
| `tests/test_director.py` | Delete entire file. |
| `tests/test_config.py` lines 65–92 | Delete `test_supervisor_config_defaults`, `test_supervisor_config_in_app_config`, `test_create_providers_wraps_with_supervisor_when_enabled`. |

**Training-side handling (decision D2)**

`training/eval/self_play.py` currently imports `GUIDANCE_SCHEMA` and `DEFAULT_SUPERVISOR_PROMPT` from `src/llm/supervisor.py` and has a `_get_manager_guidance()` method gated by `--no-manager`. Remove that whole supervised-self-play code path:

- Delete `_get_manager_guidance()` (line 220).
- Delete the branch at line 102 that calls it.
- Delete `--manager-url`, `--manager-model`, `--no-manager` CLI args (lines 340–343).
- Delete `manager_url`, `manager_model` constructor params (lines 32–33, 42–43, 276–277, 300–301, 355–356).
- Delete `manager_model` from the output JSON (line 151).

The self_play feature now produces unsupervised runs only. If a future experiment wants supervised data against a different manager model, it can be re-added then against that model's schema — not resurrecting this one.

**Documentation updates (keep history, remove stale claims)**

| File | Action |
|------|--------|
| `CLAUDE.md` | Collapse the "Intelligence Tiers" section to a single line: "Gemma 4 E4B is the only LLM on live calls. Opus is used offline only for scoring and DPO pair generation via `training/eval/score.py`." |
| `.claude/skills/ai-trainer/SKILL.md` line 12 | Drop the "Sonnet (async director)" tier from the diagram. |
| `docs/training-blueprint.md` | Prepend one-line banner: `> **Retired 2026-04-XX.** The 4B+8B+Sonnet architecture described below was removed from src/ in favor of a single Gemma 4 E4B. This document is preserved as history.` |
| `docs/claude-api-audit.md` | Same banner. Audit becomes historical. |
| `docs/superpowers/specs/2026-04-03-smart-phone-agent-design.md` | Same banner — this was the original design spec for the removed system. |

**Benign — DO NOT modify**

- `training/evaluations/**/*.json` — frozen benchmark output files.
- `training/scenarios/multi-step/refund_negotiation.yaml`, `training/scenarios/adversarial/long_hold_time.yaml` — the word "supervisor" here refers to a **retail-store supervisor** in the dialogue script, not the architectural concept.
- `training/trainers/train_4b_8b.py` — retired training script; preserve as archival.
- `docs/SESSION-SUMMARY-*.md`, `docs/benchmark-results-*.md`, `docs/llm-sampling-params.md`, `docs/training-research-log.md`, `training/TODO.md`, `training/manifest_*.jsonl`, `training/recording_script.md` — historical.

**Tests**

- Add `test_no_supervisor_director.py`: asserts that `src/llm/supervisor.py` and `src/llm/director.py` no longer exist and that `AppConfig` has no `supervisor` / `director` attributes. This is a regression guard.
- Existing `tests/test_config.py` + `tests/test_providers.py` pass without the three deleted tests.
- `training/eval/self_play.py` gets a small import-smoke test: it must import cleanly and its CLI `--help` must not mention manager/supervisor.

**Phase 1c — migrate `CallManager`.** Replace the current `Orchestrator(conversation=..., hold_detector=..., ...)` construction at `src/telephony/call_manager.py:576` with `PhoneOrchestrator(...)`.

**Phase 1d — remove phone params from Orchestrator.** Once no call sites pass them, delete `conversation`, `hold_detector`, `signal_filter`, `timeout_manager`, `phone_mode`, `phone_llm_temperature`, `phone_llm_max_tokens` from `Orchestrator.__init__` and the pipeline loop. `Orchestrator` now imports nothing from `src/telephony/` or `src/llm/conversation.py`.

**Tests:**
- Characterization tests (write first):
  - `test_phone_orchestrator_hold_detector.py`: hold-detector gating suppresses downstream processing when expected.
  - `test_phone_orchestrator_sampling.py`: phone temperature/max_tokens are applied to LLM calls.
  - `test_phone_orchestrator_signal_filter.py`: completion signal filter behavior.
  - `test_phone_orchestrator_timeout.py`: timeout manager receives transcripts.
- Post-refactor: `test_orchestrator.py` (existing) must still pass with phone params removed. If it used phone params for its fixtures, migrate those tests to the new PhoneOrchestrator tests.
- E2E: `python tests/harness/twilio_e2e.py` places a real call — full goal-completion check.

## Sequencing (on one branch, commits per item)

#6 comes **first** after baseline: removing dead code shrinks the surface area that every subsequent item has to reason about (no more "does this factory also need to handle the supervisor wrapper?").

| Step | Task                                           | Commit message prefix                       |
| ---- | ---------------------------------------------- | ------------------------------------------- |
| 0    | Baseline pass (see "Bug hunt" below)            | `chore(tests): fix collection errors` etc.  |
| 1    | #6a Remove supervisor/director from src/        | `refactor(llm): remove supervisor + director` |
| 2    | #6b Strip supervisor code path from self_play   | `refactor(training): drop 8B manager guidance from self_play` |
| 3    | #6c Update docs (CLAUDE.md, training-blueprint, claude-api-audit, smart-phone-agent spec, ai-trainer skill) | `docs: mark retired intelligence tiers as historical` |
| 4    | #5 common/streaming                             | `refactor: move streaming.py to src/common` |
| 5    | #2a VAD factory                                 | `refactor(vad): add provider factory`       |
| 6    | #2b ASR factory                                 | `refactor(asr): add provider factory`       |
| 7    | #2c LLM factory                                 | `refactor(llm): add provider factory`       |
| 8    | #2d wire providers.py                           | `refactor(providers): route through factories` |
| 9    | #3 transport registry                           | `refactor(telephony): transport registry`   |
| 10   | #4 operator characterization tests              | `test(operator): characterize current API`  |
| 11   | #4 extract operator package                     | `refactor: extract src/operator`            |
| 12   | #1a extend PipelineHooks                        | `refactor(pipeline): add gate/sampling hooks` |
| 13   | #1b add PhoneOrchestrator                       | `feat(telephony): PhoneOrchestrator`        |
| 14   | #1c migrate CallManager                         | `refactor(telephony): CallManager uses PhoneOrchestrator` |
| 15   | #1d remove phone params from Orchestrator       | `refactor(pipeline): drop phone knowledge`  |
| 16   | Final E2E Twilio call                           | `test(e2e): post-refactor Twilio goal check` |

Each commit leaves the tree green. Any commit can be reverted in isolation.

## Testing Strategy

- **Unit tests per item** as listed above.
- **Characterization tests** for non-trivial items (#1, #3, #4) written *before* the refactor — they define the contract and fail if behavior drifts.
- **Import-graph check** as a unit test: `tests/test_modularity.py` asserts each rule below as its own `test_*` function, so a regression names the exact leak:
  - `test_pipeline_does_not_import_telephony`
  - `test_pipeline_does_not_import_conversation_manager`  *(narrower than the dir rule — `src/pipeline/` must not import `src/llm/conversation.py` specifically; this is the item #1 core invariant)*
  - `test_pipeline_does_not_import_web`
  - `test_stages_do_not_import_each_other`  *(parameterized over vad/asr/llm/tts)*
  - `test_stages_do_not_import_pipeline_or_apps`  *(stages don't reach into pipeline, web, telephony)*
  - `test_web_and_telephony_are_independent`  *(neither imports the other)*
  - `test_no_supervisor_or_director_module`  *(item #6 invariant — `src/llm/supervisor.py` and `src/llm/director.py` don't exist; `AppConfig` has no supervisor/director attrs)*
  Implementation uses `ast.parse` + `ast.walk` over each source file; no runtime imports. Regression guard — anyone who reintroduces a leak gets a specifically-named red test.
- **Pre-merge gate:** full `pytest tests/` green + one live Twilio E2E call (`tests/harness/twilio_e2e.py`) passes.

## Bug-Hunt Strategy

- **Step 0 — baseline.** Before any refactor:
  1. `pytest tests/ --collect-only` — fix **all collection errors, whatever the current count**. The count on 2026-04-19 was 15; it may differ by the time work begins. Each fix is its own commit.
  2. `pytest tests/ -v` — record failing tests in `docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md` as "pre-existing: [test name] — [summary]".
  3. `docker compose ps` — confirm all containers healthy.
  4. `curl -sk https://localhost:8090/health` + `curl -s http://localhost:8012/health` + `curl -sk https://localhost:8088/health`.
  5. `python tests/harness/twilio_e2e.py` — capture a baseline goal score.

- **During refactor.** Any pre-existing failure we trip over goes in `bugs-found.md`:
  ```
  | # | Test / Symptom | Root cause | Fix commit | Status |
  ```
  Each bug either gets its own small commit (preferred) or a `deferred — reason` line with a GitHub-issue-shaped description. `git bisect` stays useful.

- **Post-refactor.** Final sweep: full suite + live E2E. If E2E goal score dropped vs baseline, do not merge.

## Safety / Rollback

- Single long-lived branch: `refactor/modularity`.
- Per-item commits → `git revert <sha>` gives per-item rollback.
- No config/schema migrations; YAML shape unchanged.
- No external-API changes (operator endpoints, HTTP API, Twilio webhooks all keep their paths + payloads).
- Docker restarts required for: phone-gateway (bind-mounted src/ picks up changes on restart), no other container.
- Pre-merge: baseline `bugs-found.md` reviewed; final E2E call score ≥ baseline.

## Open Questions

None at design approval time. Any discovered during implementation get recorded in `bugs-found.md` with a decision line.

## Out of Scope

- WhatsApp / SIP transport implementations.
- New VAD or ASR providers.
- Operator console as its own binary / Docker service.
- Web ↔ Phone unified frontend.
- Training pipeline changes.
- Performance optimization.
- Feature-flag infrastructure.
