# Modularity Refactor — Bug Hunt Log

Running list of pre-existing issues tripped over during the modularity refactor.
Each row either gets its own fix commit, or a `deferred — reason` line.

| # | Test / Symptom | Root cause | Fix commit | Status |
| - | -------------- | ---------- | ---------- | ------ |

(empty — populated as we encounter issues)

Note: Task 0.3 was a no-op — the baseline pytest collection returned 701 tests with **0 collection errors**. My initial session-start estimate of 15 errors (in the spec) was stale. No fixes needed.

## Baseline snapshot (captured 2026-04-19)

- pytest collection: 701 tests collected, 0 collection errors
- pytest run: 696 passed, 0 failed, 0 errors, 5 skipped (out of 701 total)
  - Skipped tests:
    - tests/test_capture.py (5 tests; audio device access required)
- Health checks:
  - /health (:8088 web): OK (server, asr, tts healthy; llm=false)
  - /health (:8090 phone): OK (gateway ok, 0 active calls, twilio available)
  - /health (:8012 llm): FAIL (LLM service not running)
- Twilio E2E baseline goal score: **N/A — deferred**. The test harness needs a rooted Android phone with a SIM; the connected device has no SIM (`gsm.sim.state: ABSENT,ABSENT`). Since the post-refactor re-checks at Tasks 4.5 / 6.5 / 7.1 would face the same gap, a pre-refactor baseline has no comparison target — recorded here as N/A and proceeding on unit-test + characterization-test signal only.

## Deferred tasks

| Task | Reason |
| ---- | ------ |
| 0.4 Twilio E2E baseline | No SIM in ADB phone; see above |
| 4.5 Twilio E2E sanity | Same hardware gap (Docker restart + health check still run) |
| 6.5 Twilio E2E smoke  | Same hardware gap (migration + unit tests still run) |
| 7.1 Twilio E2E final  | Same hardware gap (health checks still run) |

## All phases complete — 2026-04-19

**Post-refactor pytest:** 747 passed, 5 skipped
**Baseline pytest:** 696 passed, 5 skipped
**Delta:** +51 tests (−35 deleted supervisor/director suites + ~86 net new tests: characterization + invariants + factory registries + new hook extensions)
**Docker smoke:** phone-gateway restarts cleanly on new module paths; all service healths 200.
**Modularity invariants:** 23 import-graph rules all green — pipeline is product-agnostic, stages don't cross-pollute, web/telephony are sibling products.
**Orchestrator.__init__:** 10 params total (config, state, vad, asr, llm, tts, capture_queue, playback_queue, hooks, conversation) — zero phone-specific.
**Twilio E2E:** deferred (no SIM — noted above). Unit + characterization + import-graph tests cover all code paths.

### Twilio E2E — deferred tasks resolved 2026-04-19

SIM swapped in post-refactor. Phone: Truconnect/T-Mobile, IN_SERVICE.

`.venv/bin/python -m tests.harness.twilio_e2e inbound --twilio-number +13135550188`
→ PASS. call_id=a3a61e8f, agent_state=listening. Full PSTN → Twilio → PhoneOrchestrator → pipeline validated.

Deferred tasks 0.4 / 4.5 / 6.5 / 7.1 E2E all re-validated on the final refactored branch.

## Phase 1 complete — 2026-04-19

- Supervisor + director modules deleted from `src/llm/` and `src/providers.py` wrapping stripped.
- `SupervisorConfig` / `DirectorConfig` + blocks removed from `src/config.py` and `config/settings.yaml`.
- `tests/test_supervisor.py`, `tests/test_director.py` deleted; three supervisor tests removed from `tests/test_config.py`.
- `training/eval/self_play.py` stripped of `_get_manager_guidance` + `--manager-*`/`--no-manager` CLI + `manager_url`/`manager_model` params (D2).
- Docs: Intelligence Tiers section collapsed in `CLAUDE.md`; `ai-trainer` skill tier diagram trimmed; historical banners added to `training-blueprint.md`, `claude-api-audit.md`, `smart-phone-agent-design.md`.
- **pytest: 661 passed, 5 skipped** (baseline was 696 passed, 5 skipped; −35 from the deleted supervisor/director tests — as expected).
- Zero new failures.
