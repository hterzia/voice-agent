# Modularity Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the voice-agent pipeline product-agnostic, the provider and transport layers config-driven via uniform registries, the operator console its own package, and delete the dormant supervisor/director intelligence tiers.

**Architecture:** In-place refactor with characterization tests. Single long-lived branch (`refactor/modularity`) with logical commits per phase. Strangler pattern for the Orchestrator → PhoneOrchestrator split; in-place edits for everything else. Every commit leaves the test tree green; any commit is individually `git revert`-able.

**Tech Stack:** Python 3.11+, pytest (asyncio_mode=auto), FastAPI, Pydantic Settings, vLLM clients, Twilio Media Streams, aiortc. See `CLAUDE.md` for service/port layout.

**Spec:** `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md`

**Prerequisites before starting:**
- Docker stack healthy: `docker compose ps` shows asr / llm-gemma-e4b / tts / tts-stock / phone-gateway / ngrok all up.
- Python venv active: `source .venv/bin/activate`.
- On a fresh branch: `git checkout -b refactor/modularity`.

---

## Phase 0 — Baseline and Bug Hunt

### Task 0.1: Create bug-hunt tracking file

**Files:**
- Create: `docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md`

- [ ] **Step 1: Create the tracking file**

Write the following to `docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md`:

```markdown
# Modularity Refactor — Bug Hunt Log

Running list of pre-existing issues tripped over during the modularity refactor.
Each row either gets its own fix commit, or a `deferred — reason` line.

| # | Test / Symptom | Root cause | Fix commit | Status |
| - | -------------- | ---------- | ---------- | ------ |

(empty — populated as we encounter issues)

## Baseline snapshot (fill in during Task 0.2)

- pytest collection errors: TBD
- pytest failing tests: TBD
- health checks: TBD
- Twilio E2E baseline goal score: TBD
```

- [ ] **Step 2: Commit**

```bash
git add docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md
git commit -m "chore: add bug-hunt log for modularity refactor"
```

### Task 0.2: Capture pytest baseline

**Files:**
- Modify: `docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md`

- [ ] **Step 1: Run collection and record errors**

```bash
pytest tests/ --collect-only 2>&1 | tee /tmp/baseline-collect.log
```

Extract the error count (line `!!!!!!!! Interrupted: N errors during collection !!!!!!!!`) and the list of errored files. Paste them under "Baseline snapshot".

- [ ] **Step 2: Run the suite (no fail-fast) and record**

```bash
pytest tests/ -v --tb=no -q 2>&1 | tee /tmp/baseline-pytest.log
tail -20 /tmp/baseline-pytest.log
```

Record totals (passed / failed / errors / skipped) and any failing test names under "Baseline snapshot".

- [ ] **Step 3: Hit the three health endpoints**

```bash
curl -skf https://localhost:8088/health && echo OK-web
curl -skf https://localhost:8090/health && echo OK-phone
curl -sf  http://localhost:8012/health  && echo OK-llm
```

Record any failing endpoint. If any fail, stop and address before continuing — the refactor assumes a healthy baseline.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md
git commit -m "chore(baseline): record pytest + health baseline"
```

### Task 0.3: Fix pytest collection errors

**Context:** The 2026-04-19 baseline showed 15 collection errors; current count may differ. Fix **all** collection errors before starting the refactor.

**Files:**
- Fix each errored test file. Common cause: missing optional deps (phone extras, anthropic, speechbrain).

- [ ] **Step 1: List each errored file**

```bash
grep -E "^ERROR " /tmp/baseline-collect.log
```

- [ ] **Step 2: For each errored file, reproduce and diagnose**

```bash
pytest <errored_file>::nonexistent -v 2>&1 | head -30
```

Typical remediations:
- `ModuleNotFoundError: No module named 'fastapi'` → `pip install -e ".[phone]"`
- `ModuleNotFoundError: No module named 'anthropic'` → skip or mark `pytest.importorskip("anthropic")` at file top
- `ImportError: cannot import name X from Y` → stale test against moved code; update the import

Prefer skips at the top of the file over deleting tests, unless the code under test no longer exists.

- [ ] **Step 3: After each fix, re-run collection**

```bash
pytest tests/ --collect-only 2>&1 | tail -3
```

Expected: error count decreases by 1 (or more if one fix fixed multiple).

- [ ] **Step 4: Commit each fix individually**

```bash
git add <fixed_file>
git commit -m "chore(tests): fix <file> collection — <one-line reason>"
```

- [ ] **Step 5: Final check — collection must be clean**

```bash
pytest tests/ --collect-only 2>&1 | tail -5
```

Expected: `N tests collected` with no error line. Record new total in `bugs.md`.

### Task 0.4: Capture Twilio E2E baseline score

**Files:** None (output recorded in `bugs.md`).

- [ ] **Step 1: Confirm Twilio credentials are configured**

```bash
grep -A 5 "twilio:" /path/to/voice-agent/config/settings.yaml | head -10
```

Expected: `account_sid`, `auth_token`, `phone_number`, `public_url` populated.

- [ ] **Step 2: Place a baseline test call**

```bash
python tests/harness/twilio_e2e.py 2>&1 | tee /tmp/baseline-e2e.log
```

Expected: a call is placed, runs to completion, and a goal score is printed.

- [ ] **Step 3: Record score in bug log**

Append to the baseline snapshot section of `docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md`:

```
- Twilio E2E baseline goal score: <score>
- Transcript: /tmp/baseline-e2e.log
```

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md
git commit -m "chore(baseline): record Twilio E2E baseline score"
```

---

## Phase 1 — Item #6: Remove Supervisor + Director

Per spec `§Dead concept #6`. Delete before anything else because the rest of the refactor should not carry this dead wiring forward.

### Task 1.1: Regression guard for the removal (fails-first)

**Files:**
- Create: `tests/test_modularity.py`

- [ ] **Step 1: Write the failing regression test**

Create `tests/test_modularity.py`:

```python
"""Modularity invariants — regression guards for the 2026-04-19 refactor.

Each function pins one structural rule. When they're all green, the refactor's
invariants hold; when they fail, a regression has a specific, named test to
point at.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"


def _imports_of(py_file: Path) -> set[str]:
    """Return the set of fully-qualified import targets in a .py file."""
    tree = ast.parse(py_file.read_text())
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                for alias in node.names:
                    imports.add(f"{node.module}.{alias.name}")
                imports.add(node.module)
    return imports


def _files_under(subpath: str) -> list[Path]:
    return list((SRC / subpath).rglob("*.py"))


# --- #6: supervisor and director modules no longer exist ---

def test_no_supervisor_or_director_module():
    assert not (SRC / "llm" / "supervisor.py").exists(), \
        "src/llm/supervisor.py must be deleted as part of the 2026-04-19 refactor"
    assert not (SRC / "llm" / "director.py").exists(), \
        "src/llm/director.py must be deleted as part of the 2026-04-19 refactor"


def test_app_config_has_no_supervisor_or_director_fields():
    from src.config import AppConfig
    cfg = AppConfig()
    assert not hasattr(cfg, "supervisor"), \
        "AppConfig.supervisor must be removed"
    assert not hasattr(cfg, "director"), \
        "AppConfig.director must be removed"
```

- [ ] **Step 2: Run the tests — confirm they fail in the expected way**

```bash
pytest tests/test_modularity.py -v
```

Expected:
- `test_no_supervisor_or_director_module` FAILS with "supervisor.py must be deleted"
- `test_app_config_has_no_supervisor_or_director_fields` FAILS with "AppConfig.supervisor must be removed"

### Task 1.2: Delete supervisor + director modules and their wiring

**Files:**
- Delete: `src/llm/supervisor.py`
- Delete: `src/llm/director.py`
- Modify: `src/providers.py` (strip the director instantiation + supervisor wrapper block, lines 51–76)
- Modify: `src/config.py` (delete `SupervisorConfig` class, `DirectorConfig` class, and the two fields on `AppConfig`)
- Modify: `config/settings.yaml` (delete `supervisor:` and `director:` blocks, lines 80–99)

- [ ] **Step 1: Delete the two modules**

```bash
git rm src/llm/supervisor.py src/llm/director.py
```

- [ ] **Step 2: Strip `src/providers.py` wiring**

Read `src/providers.py` first to confirm line numbers, then remove the block from `# Director layer (Sonnet strategic oversight — optional)` through the end of the `if config.supervisor.enabled:` block, keeping only the `return vad, asr, llm, tts` at the end. The file should end as:

```python
def create_providers(config):
    """Instantiate VAD, ASR, LLM, and TTS providers from *config*."""
    from src.vad.silero import SileroVAD
    from src.llm.vllm_client import VLLMClient
    from src.asr.qwen3 import Qwen3ASR

    vad = SileroVAD(threshold=config.vad.threshold)

    # LLM provider — "anthropic" for Claude models, otherwise vLLM
    if config.llm.provider == "anthropic":
        from src.llm.anthropic_client import AnthropicClient
        llm = AnthropicClient(base_url=config.llm.url, model=config.llm.model)
    else:
        llm = VLLMClient(base_url=config.llm.url, model=config.llm.model)

    asr = Qwen3ASR(
        base_url=config.asr.url,
        model=config.asr.model,
        max_tokens=config.asr.max_tokens,
    )

    tts = None
    if config.tts.url:
        from src.tts.factory import create_tts_provider
        tts = create_tts_provider(
            config.tts.provider,
            config.tts.url,
            model=config.tts.model,
            voice=config.tts.voice,
            device=config.tts.device,
            temperature=config.tts.temperature,
            max_tokens=config.tts.max_tokens,
            repetition_penalty=config.tts.repetition_penalty,
            top_p=config.tts.top_p,
            speed=config.tts.speed,
            language=config.tts.language,
            stock_url=config.tts.stock_url,
        )

    return vad, asr, llm, tts
```

- [ ] **Step 3: Strip `src/config.py`**

Open `src/config.py`. Delete:
- The entire `class SupervisorConfig(BaseModel):` block.
- The entire `class DirectorConfig(BaseModel):` block.
- The two lines on `AppConfig`:
  ```python
  supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
  director: DirectorConfig = Field(default_factory=DirectorConfig)
  ```

- [ ] **Step 4: Strip `config/settings.yaml`**

Open `config/settings.yaml`. Delete the `supervisor:` block (starting from the `# --- Supervisor ...` comment) and the `director:` block (starting from the `# --- Director ...` comment) through the end of each block's body. The file goes from ending at `director:` content to ending at `phone:` directly.

- [ ] **Step 5: Run the regression tests — confirm they pass**

```bash
pytest tests/test_modularity.py -v
```

Expected: both `test_no_supervisor_or_director_module` and `test_app_config_has_no_supervisor_or_director_fields` PASS.

- [ ] **Step 6: Run broader test subset — catch downstream breakage**

```bash
pytest tests/test_config.py tests/test_providers.py -v
```

Expected: any test that explicitly referenced supervisor/director fields will fail. Those are handled in Task 1.3. For now, note the failing test names.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor(llm): remove supervisor + director intelligence tiers"
```

### Task 1.3: Remove supervisor/director tests from `tests/`

**Files:**
- Delete: `tests/test_supervisor.py`
- Delete: `tests/test_director.py`
- Modify: `tests/test_config.py` (delete `test_supervisor_config_defaults`, `test_supervisor_config_in_app_config`, `test_create_providers_wraps_with_supervisor_when_enabled`)

- [ ] **Step 1: Delete the two whole-file tests**

```bash
git rm tests/test_supervisor.py tests/test_director.py
```

- [ ] **Step 2: Edit `tests/test_config.py`**

Open `tests/test_config.py`. Delete:
- The function `def test_supervisor_config_defaults():` and its body.
- The function `def test_supervisor_config_in_app_config():` and its body.
- The function `def test_create_providers_wraps_with_supervisor_when_enabled():` and its body.

Scan the rest of the file for any `from src.llm.supervisor import` or `from src.llm.director import` imports and delete those.

- [ ] **Step 3: Run tests — confirm green**

```bash
pytest tests/test_config.py tests/test_providers.py tests/test_modularity.py -v
```

Expected: all pass, no ImportError, no collection errors.

- [ ] **Step 4: Run the full suite — confirm green**

```bash
pytest tests/ -q
```

Expected: N tests passed. Compare N to baseline minus (deleted tests). Any new failures go to `bugs.md`.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "test: drop supervisor + director test suites"
```

### Task 1.4: Strip supervisor path from self_play.py (D2)

**Files:**
- Modify: `training/eval/self_play.py`

Per spec §D2: delete `_get_manager_guidance()`, the call site at line 102, `--manager-url`/`--manager-model`/`--no-manager` CLI args, the constructor params `manager_url`/`manager_model`, and the `manager_model` field in the output JSON.

- [ ] **Step 1: Read the file to confirm line numbers**

```bash
grep -n "manager_url\|manager_model\|_get_manager_guidance\|--manager\|--no-manager" training/eval/self_play.py
```

Expected: find every reference. Cross-check against spec §D2.

- [ ] **Step 2: Edit the file**

Remove, in this order (from bottom of file upward to keep line numbers stable while editing):

1. `args.manager_url`, `args.manager_model` in the CLI wiring (~line 355–356).
2. `parser.add_argument("--manager-url", ...)`, `parser.add_argument("--manager-model", ...)`, `parser.add_argument("--no-manager", ...)` (~lines 340–343).
3. `manager_url=manager_url, manager_model=manager_model` in the caller-side constructor call (~lines 300–301).
4. `manager_url` / `manager_model` from the function signature default args (~lines 276–277).
5. The whole `async def _get_manager_guidance(self, messages):` method (~lines 220–245).
6. The branch at line 102 that calls `_get_manager_guidance(...)` and uses its return value — replace with an always-unsupervised code path (no coach injection).
7. `"manager_model": self.manager_model,` in the output JSON (~line 151).
8. `self.manager_url = manager_url` and `self.manager_model = manager_model` in `__init__` (~lines 42–43).
9. `manager_url: str = ""`, `manager_model: str = ""` in the `__init__` signature (~lines 32–33).

After editing, `grep` again:

```bash
grep -n "manager_url\|manager_model\|_get_manager_guidance\|supervisor\|--manager\|--no-manager" training/eval/self_play.py
```

Expected: **no matches**.

- [ ] **Step 3: Smoke test — file imports and CLI help works**

```bash
python -m training.eval.self_play --help 2>&1 | head -30
```

Expected: help text prints, no ImportError, no mention of `manager`/`supervisor`/`no-manager` in the output.

- [ ] **Step 4: Smoke test — run a tiny self_play batch (optional if 30B/LLM backend available)**

```bash
python -m training.eval.self_play --scenarios training/scenarios --num-runs 1 --mode text 2>&1 | tail -20
```

If the LLM backend isn't running this will fail to connect — that's fine, we only care that the module imports and parses args. If you skip this step, record in `bugs.md`.

- [ ] **Step 5: Run the existing training-pipeline tests**

```bash
pytest tests/test_selfplay_training.py tests/test_training_pipeline.py -v
```

Expected: pass. If any test references `manager_url`/`manager_model`/`_get_manager_guidance`, update the test to the unsupervised shape in the same commit.

- [ ] **Step 6: Commit**

```bash
git add training/eval/self_play.py tests/
git commit -m "refactor(training): drop 8B manager guidance from self_play (D2)"
```

### Task 1.5: Update documentation

**Files:**
- Modify: `CLAUDE.md`
- Modify: `.claude/skills/ai-trainer/SKILL.md`
- Modify: `docs/training-blueprint.md`
- Modify: `docs/claude-api-audit.md`
- Modify: `docs/superpowers/specs/2026-04-03-smart-phone-agent-design.md`

- [ ] **Step 1: `CLAUDE.md` — collapse the Intelligence Tiers section**

Find the `### Intelligence Tiers` section. Replace the whole section with:

```markdown
### Intelligence Tiers

Only **Gemma 4 E4B** runs on live calls. No wrapper tiers.

- **Phone brain (Gemma 4 E4B)** — the only LLM on the hot path. Stock, no fine-tune. ~117ms/turn.
- **Opus** — used offline only for scoring and DPO pair generation via `training/eval/score.py`. Never touches a live call.

The previous supervisor (8B inline manager) and director (Sonnet async layer) tiers were removed in the 2026-04-19 modularity refactor. See `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md` for rationale.

Code: `src/llm/vllm_client.py` (primary client).
```

Also update the "Provider Protocol Pattern" and "Configuration" sections if they still mention supervisor/director.

- [ ] **Step 2: `.claude/skills/ai-trainer/SKILL.md` line 12**

Find the tier diagram at line ~12. Delete the `Sonnet (async director)` row. The diagram should now be two tiers: Opus (offline judge) → Gemma 4 E4B (employee).

- [ ] **Step 3: `docs/training-blueprint.md`** — add banner at top

Prepend this block right after the first H1:

```markdown
> **⚠ Historical document.** The 4B-employee + 8B-supervisor + Sonnet-director architecture described below was retired on 2026-04-19 (see `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md`). Live calls now run on Gemma 4 E4B alone. This document is preserved for historical context on the training methodology.
```

- [ ] **Step 4: `docs/claude-api-audit.md`** — same banner

Prepend the same banner block right after the first H1.

- [ ] **Step 5: `docs/superpowers/specs/2026-04-03-smart-phone-agent-design.md`** — same banner

Prepend the same banner block right after the first H1. This is the original design spec for the removed system; it stays as history.

- [ ] **Step 6: Verify no live `src/` doc still claims supervisor/director**

```bash
grep -rn "supervisor\|director" CLAUDE.md docs/SERVICES.md docs/prompt-engineering.md docs/llm-sampling-params.md 2>/dev/null | grep -iv "historical\|retired\|removed\|deprecated"
```

Expected: empty (or only false positives containing "directory"/"directories"). If any claim the system uses supervisor/director, update it.

- [ ] **Step 7: Commit**

```bash
git add CLAUDE.md .claude/skills/ai-trainer/SKILL.md docs/training-blueprint.md docs/claude-api-audit.md docs/superpowers/specs/2026-04-03-smart-phone-agent-design.md
git commit -m "docs: mark retired supervisor + director tiers as historical"
```

### Task 1.6: Full suite green-bar before moving to Phase 2

- [ ] **Step 1: Run the full test suite**

```bash
pytest tests/ -q
```

Expected: all tests pass (or only the pre-existing failures recorded in `bugs.md` baseline).

- [ ] **Step 2: Compare delta vs baseline**

Count the pass/fail totals and compare to the baseline in `bugs.md`. New failures (not in baseline) → stop and investigate. Pre-existing failures unchanged → fine.

- [ ] **Step 3: Mark Phase 1 done in bugs.md**

Append a one-line "Phase 1 complete: supervisor/director removed; N tests passing" to `bugs.md`.

```bash
git add docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md
git commit -m "chore: mark Phase 1 complete in bug log"
```

---

## Phase 2 — Item #5: Move `streaming.py` to `src/common/`

Mechanical. One commit.

### Task 2.1: Move the file and update imports

**Files:**
- Move: `src/streaming.py` → `src/common/streaming.py`
- Create: `src/common/__init__.py` (empty)
- Modify: `src/llm/vllm_client.py` (import path)
- Modify: `src/tts/orpheus.py` (import path)

- [ ] **Step 1: Find every import site first**

```bash
grep -rn "from src.streaming\|from src\.streaming\|import src.streaming" src/ training/ tests/ scripts/ 2>/dev/null
```

Expected: small list (spec says 2 sites but grep is the source of truth). Record every file.

- [ ] **Step 2: Move the file and create the package `__init__.py`**

```bash
mkdir -p src/common
touch src/common/__init__.py
git mv src/streaming.py src/common/streaming.py
```

- [ ] **Step 3: Update every import site from step 1**

For each file that imported `from src.streaming import X`, change it to `from src.common.streaming import X`.

- [ ] **Step 4: Verify no stale references remain**

```bash
grep -rn "from src.streaming\|from src\.streaming\|import src.streaming" src/ training/ tests/ scripts/ 2>/dev/null
```

Expected: **no matches**.

- [ ] **Step 5: Smoke test the moved module imports**

```bash
python -c "from src.common.streaming import iter_sse_chunks, CancellableStreamMixin; print('ok')"
```

Expected: `ok`.

- [ ] **Step 6: Run the test suite**

```bash
pytest tests/ -q
```

Expected: all green (or only pre-existing failures).

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor: move src/streaming.py to src/common/streaming.py"
```

---

## Phase 3 — Item #2: Uniform provider factory

Four sub-phases: VAD factory, ASR factory, LLM factory, then rewire `providers.py`. Each is its own commit.

### Task 3.1: VAD factory with registry

**Files:**
- Create: `src/vad/factory.py`
- Modify: `src/vad/silero.py` (self-register at import time)
- Create: `tests/test_vad_factory.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_vad_factory.py`:

```python
"""Tests for the VAD provider registry."""

from __future__ import annotations

import pytest


def test_create_vad_returns_silero_for_silero_provider():
    from src.config import VADConfig
    from src.vad.factory import create_vad
    from src.vad.silero import SileroVAD
    # Importing silero is enough to trigger self-registration.

    cfg = VADConfig()  # default provider is "silero"
    provider = create_vad(cfg)
    assert isinstance(provider, SileroVAD)


def test_create_vad_unknown_provider_raises():
    from src.config import VADConfig
    from src.vad.factory import create_vad

    cfg = VADConfig()
    cfg.provider = "nonexistent"
    with pytest.raises(KeyError, match="nonexistent"):
        create_vad(cfg)


def test_register_vad_adds_to_registry():
    from src.vad.factory import register_vad, create_vad
    from src.config import VADConfig

    class FakeVAD:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    register_vad("fake-vad", FakeVAD)
    cfg = VADConfig()
    cfg.provider = "fake-vad"
    provider = create_vad(cfg)
    assert isinstance(provider, FakeVAD)
```

- [ ] **Step 2: Run — confirm tests fail**

```bash
pytest tests/test_vad_factory.py -v
```

Expected: all three FAIL with "No module named 'src.vad.factory'".

- [ ] **Step 3: Implement the factory**

Create `src/vad/factory.py`:

```python
"""VAD provider registry + factory.

Implementations register themselves at import time via `register_vad(name, cls)`.
`create_vad(config)` looks up the provider by `config.provider` and instantiates it
with the config's fields as kwargs.
"""

from __future__ import annotations

from typing import Callable

from src.vad.base import VADProvider

VADFactory = Callable[..., VADProvider]

_REGISTRY: dict[str, VADFactory] = {}


def register_vad(name: str, factory: VADFactory) -> None:
    """Register *factory* under *name*. Later registrations override earlier ones.

    Convention: implementation modules call this at import time.
    """
    _REGISTRY[name] = factory


def create_vad(config) -> VADProvider:
    """Instantiate the VAD provider named by `config.provider`.

    Raises:
        KeyError: if no provider is registered under that name.
    """
    name = config.provider
    if name not in _REGISTRY:
        raise KeyError(
            f"No VAD provider registered for {name!r}. "
            f"Known providers: {sorted(_REGISTRY)}. "
            f"Ensure the implementation module has been imported to self-register."
        )
    factory = _REGISTRY[name]
    return factory(threshold=config.threshold)
```

- [ ] **Step 4: Register SileroVAD at import time**

Append to the bottom of `src/vad/silero.py`:

```python
# Self-register with the factory
from src.vad.factory import register_vad  # noqa: E402  (import at end is intentional)
register_vad("silero", SileroVAD)
```

- [ ] **Step 5: Verify `VADConfig` has a `provider` field**

```bash
grep -n "class VADConfig\|provider" src/config.py | head -20
```

If `VADConfig` doesn't have `provider: str = "silero"`, add it as a field on that class. (Looking at `config/settings.yaml:18-22` — the vad block already has threshold etc.; `provider` may already exist or may need adding to both the Python class and the YAML with a default of `"silero"`.)

- [ ] **Step 6: Run factory tests — confirm green**

```bash
pytest tests/test_vad_factory.py -v
```

Expected: all three PASS.

- [ ] **Step 7: Full suite green**

```bash
pytest tests/ -q
```

Expected: all pass (no VAD users wired to the new factory yet — `providers.py` is unchanged).

- [ ] **Step 8: Commit**

```bash
git add src/vad/factory.py src/vad/silero.py src/config.py tests/test_vad_factory.py config/settings.yaml
git commit -m "refactor(vad): add provider registry + create_vad factory"
```

### Task 3.2: ASR factory with registry

**Files:**
- Create: `src/asr/factory.py`
- Modify: `src/asr/qwen3.py` (self-register)
- Create: `tests/test_asr_factory.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_asr_factory.py` mirroring the VAD tests:

```python
"""Tests for the ASR provider registry."""

from __future__ import annotations

import pytest


def test_create_asr_returns_qwen3_for_qwen3_provider():
    from src.config import ASRConfig
    from src.asr.factory import create_asr
    from src.asr.qwen3 import Qwen3ASR

    cfg = ASRConfig()  # default provider is "qwen3"
    provider = create_asr(cfg)
    assert isinstance(provider, Qwen3ASR)


def test_create_asr_unknown_provider_raises():
    from src.config import ASRConfig
    from src.asr.factory import create_asr

    cfg = ASRConfig()
    cfg.provider = "nonexistent"
    with pytest.raises(KeyError, match="nonexistent"):
        create_asr(cfg)


def test_register_asr_adds_to_registry():
    from src.asr.factory import register_asr, create_asr
    from src.config import ASRConfig

    class FakeASR:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    register_asr("fake-asr", FakeASR)
    cfg = ASRConfig()
    cfg.provider = "fake-asr"
    provider = create_asr(cfg)
    assert isinstance(provider, FakeASR)
```

- [ ] **Step 2: Run — confirm fail**

```bash
pytest tests/test_asr_factory.py -v
```

Expected: 3 FAIL with "No module named 'src.asr.factory'".

- [ ] **Step 3: Implement `src/asr/factory.py`**

Mirror the VAD factory. The `create_asr(config)` call should pass the ASR-specific fields (`base_url=config.url`, `model=config.model`, `max_tokens=config.max_tokens`) as kwargs.

- [ ] **Step 4: Self-register `Qwen3ASR`**

Append to `src/asr/qwen3.py`:

```python
from src.asr.factory import register_asr  # noqa: E402
register_asr("qwen3", Qwen3ASR)
```

- [ ] **Step 5: Run tests — confirm green**

```bash
pytest tests/test_asr_factory.py tests/ -q
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/asr/factory.py src/asr/qwen3.py tests/test_asr_factory.py
git commit -m "refactor(asr): add provider registry + create_asr factory"
```

### Task 3.3: LLM factory with registry

**Files:**
- Create: `src/llm/factory.py`
- Modify: `src/llm/vllm_client.py` (self-register as "vllm")
- Modify: `src/llm/anthropic_client.py` (self-register as "anthropic")
- Create: `tests/test_llm_factory.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_llm_factory.py`:

```python
"""Tests for the LLM provider registry."""

from __future__ import annotations

import pytest


def test_create_llm_returns_vllm_for_vllm_provider():
    from src.config import LLMConfig
    from src.llm.factory import create_llm
    from src.llm.vllm_client import VLLMClient

    cfg = LLMConfig()  # default provider is "vllm"
    provider = create_llm(cfg)
    assert isinstance(provider, VLLMClient)


def test_create_llm_returns_anthropic_when_configured():
    from src.config import LLMConfig
    from src.llm.factory import create_llm
    from src.llm.anthropic_client import AnthropicClient

    cfg = LLMConfig()
    cfg.provider = "anthropic"
    cfg.model = "claude-sonnet-4-6"
    provider = create_llm(cfg)
    assert isinstance(provider, AnthropicClient)


def test_create_llm_unknown_provider_raises():
    from src.config import LLMConfig
    from src.llm.factory import create_llm

    cfg = LLMConfig()
    cfg.provider = "nonexistent"
    with pytest.raises(KeyError, match="nonexistent"):
        create_llm(cfg)
```

- [ ] **Step 2: Run — confirm fail**

```bash
pytest tests/test_llm_factory.py -v
```

Expected: FAIL with module-not-found.

- [ ] **Step 3: Implement `src/llm/factory.py`**

Mirror the VAD/ASR factories. `create_llm(config)` passes `base_url=config.url`, `model=config.model` as kwargs.

- [ ] **Step 4: Self-register both LLM clients**

Append to `src/llm/vllm_client.py`:
```python
from src.llm.factory import register_llm  # noqa: E402
register_llm("vllm", VLLMClient)
```

Append to `src/llm/anthropic_client.py`:
```python
from src.llm.factory import register_llm  # noqa: E402
register_llm("anthropic", AnthropicClient)
```

- [ ] **Step 5: Run tests — confirm green**

```bash
pytest tests/test_llm_factory.py tests/ -q
```

Expected: pass.

- [ ] **Step 6: Commit**

```bash
git add src/llm/factory.py src/llm/vllm_client.py src/llm/anthropic_client.py tests/test_llm_factory.py
git commit -m "refactor(llm): add provider registry + create_llm factory"
```

### Task 3.4: Rewire `src/providers.py` through the factories

**Files:**
- Modify: `src/providers.py` (replace hard-coded instantiation with factory calls)
- Modify: `tests/test_providers.py` (update expectations if needed)

- [ ] **Step 1: Write the integration test that proves the wiring**

Add to `tests/test_providers.py`:

```python
def test_create_providers_uses_factories():
    from src.config import load_settings
    from src.providers import create_providers
    from src.vad.silero import SileroVAD
    from src.asr.qwen3 import Qwen3ASR
    from src.llm.vllm_client import VLLMClient

    cfg = load_settings()
    vad, asr, llm, tts = create_providers(cfg)
    assert isinstance(vad, SileroVAD)
    assert isinstance(asr, Qwen3ASR)
    assert isinstance(llm, VLLMClient)
    # tts can be None depending on config.tts.url
```

- [ ] **Step 2: Run — confirm it passes with the current `providers.py`**

```bash
pytest tests/test_providers.py::test_create_providers_uses_factories -v
```

Expected: PASS — the current hard-coded `providers.py` happens to produce these classes. This test pins the behavior before we refactor it.

- [ ] **Step 3: Rewrite `src/providers.py` to use the factories**

Replace the body of `create_providers` with the form from the spec §#2:

```python
"""Provider factory — creates VAD, ASR, LLM, and TTS instances from config.

Single source of truth for wiring up the inference provider stack. Each app
entry point (web, telephony, native) and the benchmark tooling call this to
get a ready-to-use provider tuple.
"""

from __future__ import annotations


def create_providers(config):
    """Instantiate VAD, ASR, LLM, and TTS providers from *config*."""
    from src.vad.factory import create_vad
    from src.asr.factory import create_asr
    from src.llm.factory import create_llm
    from src.tts.factory import create_tts_provider
    # Ensure implementations are imported so they self-register.
    import src.vad.silero  # noqa: F401
    import src.asr.qwen3  # noqa: F401
    import src.llm.vllm_client  # noqa: F401
    import src.llm.anthropic_client  # noqa: F401

    vad = create_vad(config.vad)
    asr = create_asr(config.asr)
    llm = create_llm(config.llm)

    tts = None
    if config.tts.url:
        tts = create_tts_provider(
            config.tts.provider,
            config.tts.url,
            model=config.tts.model,
            voice=config.tts.voice,
            device=config.tts.device,
            temperature=config.tts.temperature,
            max_tokens=config.tts.max_tokens,
            repetition_penalty=config.tts.repetition_penalty,
            top_p=config.tts.top_p,
            speed=config.tts.speed,
            language=config.tts.language,
            stock_url=config.tts.stock_url,
        )

    return vad, asr, llm, tts
```

- [ ] **Step 4: Run tests — confirm green**

```bash
pytest tests/test_providers.py tests/test_vad_factory.py tests/test_asr_factory.py tests/test_llm_factory.py tests/ -q
```

Expected: all pass. No regressions.

- [ ] **Step 5: Smoke-check the bootstrap paths**

```bash
python -c "from src.providers import create_providers; from src.config import load_settings; print(create_providers(load_settings()))"
```

Expected: prints a 4-tuple `(SileroVAD, Qwen3ASR, VLLMClient, Qwen3TTS)` or similar. No ImportError.

- [ ] **Step 6: Commit**

```bash
git add src/providers.py tests/test_providers.py
git commit -m "refactor(providers): route through uniform stage factories"
```

---

## Phase 4 — Item #3: Transport registry for telephony

### Task 4.1: Characterization test for current Twilio wiring

**Files:**
- Modify: `tests/test_twilio_transport.py` (add a test that pins the observable behavior we must preserve)

- [ ] **Step 1: Identify the seam we need to preserve**

```bash
grep -n "TwilioTransport\|TwilioCallBridge\|transport\s*=\|default_outbound_transport" src/telephony/call_manager.py | head -20
```

Record the construction point where `CallManager` picks/builds a transport today.

- [ ] **Step 2: Add a characterization test**

Read what CallManager actually exposes **first**. Today it keeps `self._transports: dict[str, Transport]` populated externally via `register_transport(name, impl)` calls from bootstrap code. The test below adapts to that pattern — pin an **observable** behavior (a registered transport is selected when its name matches `config.phone.default_outbound_transport`).

Add to `tests/test_twilio_transport.py`:

```python
def test_call_manager_routes_to_configured_transport():
    """Before refactor: CallManager picks the transport whose name matches
    config.phone.default_outbound_transport. After refactor: same, via registry.
    """
    from src.config import load_settings
    from src.telephony.call_manager import CallManager

    cfg = load_settings()
    cfg.phone.default_outbound_transport = "fake-xport"
    mgr = CallManager(cfg)

    class Fake:
        placed = []
        def place_call(self, to, **kw): self.placed.append(to); return "call-id-1"

    fake = Fake()
    mgr.register_transport("fake-xport", fake)

    call_id = mgr.place_call("+15555551212")  # or whatever the current outbound entry-point is
    assert fake.placed == ["+15555551212"]
    assert call_id == "call-id-1"
```

Adapt the assertion names to match whatever CallManager's current outbound entry-point is called (grep for `place_call`, `start_outbound`, `dial`, etc.). The goal is to pin today's observable routing behavior regardless of internal attribute names.

- [ ] **Step 3: Run — confirm it passes**

```bash
pytest tests/test_twilio_transport.py::test_call_manager_uses_configured_transport -v
```

Expected: PASS. This pins the pre-refactor behavior.

- [ ] **Step 4: Commit**

```bash
git add tests/test_twilio_transport.py
git commit -m "test(telephony): characterize current Twilio transport wiring"
```

### Task 4.2: Transport registry infrastructure

**Files:**
- Create: `src/telephony/transports/__init__.py`
- Create: `tests/test_transport_registry.py`

- [ ] **Step 1: Write the failing registry test**

Create `tests/test_transport_registry.py`:

```python
"""Tests for the telephony transport registry."""

from __future__ import annotations

import pytest


def test_register_and_get_transport():
    from src.telephony.transports import register_transport, get_transport

    class FakeTransport:
        def __init__(self, config):
            self.config = config

    register_transport("fake-xport", lambda cfg: FakeTransport(cfg))
    t = get_transport("fake-xport", {"dummy": True})
    assert isinstance(t, FakeTransport)
    assert t.config == {"dummy": True}


def test_unknown_transport_raises():
    from src.telephony.transports import get_transport

    with pytest.raises(KeyError, match="no-such-transport"):
        get_transport("no-such-transport", {})
```

- [ ] **Step 2: Run — confirm fail**

```bash
pytest tests/test_transport_registry.py -v
```

Expected: FAIL with module-not-found.

- [ ] **Step 3: Implement the registry**

Create `src/telephony/transports/__init__.py`:

```python
"""Telephony transport registry.

A transport is anything that can place outbound calls and expose bidirectional
media streams for in-progress calls. Today only Twilio is supported.
Adding a new transport means:
  1. Implement a class that satisfies the protocols in src.telephony.protocols
     (CallBridge + CallResources), wrapped in the Transport shape below.
  2. Call register_transport("name", lambda phone_cfg: YourTransport(phone_cfg))
     at the bottom of the implementation module.
  3. Set `phone.default_outbound_transport: "name"` in config/settings.yaml
     (or pass the name explicitly where needed).
"""

from __future__ import annotations

from typing import Callable, Protocol

# Transport is a minimal shape. Implementations typically bundle both a bridge
# factory and a resources factory; CallManager pulls whichever it needs.
class Transport(Protocol):
    def make_bridge(self, call_id: str):  # -> CallBridge
        ...

    def make_resources(self):  # -> CallResources
        ...


TransportFactory = Callable[[object], Transport]

_REGISTRY: dict[str, TransportFactory] = {}


def register_transport(name: str, factory: TransportFactory) -> None:
    """Register *factory* under *name*."""
    _REGISTRY[name] = factory


def get_transport(name: str, phone_config) -> Transport:
    """Build a Transport for *name* using *phone_config*.

    Raises:
        KeyError: if no transport is registered under that name.
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"No telephony transport registered for {name!r}. "
            f"Known transports: {sorted(_REGISTRY)}."
        )
    return _REGISTRY[name](phone_config)
```

- [ ] **Step 4: Run tests — confirm pass**

```bash
pytest tests/test_transport_registry.py -v
```

Expected: both PASS.

- [ ] **Step 5: Commit**

```bash
git add src/telephony/transports/__init__.py tests/test_transport_registry.py
git commit -m "feat(telephony): transport registry scaffolding"
```

### Task 4.3: Move Twilio modules under `transports/twilio/` and self-register

**Files:**
- Move: `src/telephony/twilio_bridge.py` → `src/telephony/transports/twilio/bridge.py`
- Move: `src/telephony/twilio_routes.py` → `src/telephony/transports/twilio/routes.py`
- Move: `src/telephony/twilio_transport.py` → `src/telephony/transports/twilio/transport.py`
- Create: `src/telephony/transports/twilio/__init__.py`
- Modify: every importer of the old paths

- [ ] **Step 1: Find every import site first**

```bash
grep -rn "from src.telephony.twilio_bridge\|from src.telephony.twilio_routes\|from src.telephony.twilio_transport\|import src.telephony.twilio_" src/ tests/ scripts/ training/ 2>/dev/null
```

Record every file that imports these modules.

- [ ] **Step 2: Do the moves**

```bash
mkdir -p src/telephony/transports/twilio
touch src/telephony/transports/twilio/__init__.py
git mv src/telephony/twilio_bridge.py   src/telephony/transports/twilio/bridge.py
git mv src/telephony/twilio_routes.py   src/telephony/transports/twilio/routes.py
git mv src/telephony/twilio_transport.py src/telephony/transports/twilio/transport.py
```

- [ ] **Step 3: Update intra-package imports inside the moved files**

Within each moved file, adjust any sibling imports. Example: if `twilio_transport.py` had `from src.telephony.twilio_bridge import X`, change to `from src.telephony.transports.twilio.bridge import X`.

- [ ] **Step 4: Update every import site from step 1**

For each file that imported the old paths, change:
- `from src.telephony.twilio_bridge import X` → `from src.telephony.transports.twilio.bridge import X`
- `from src.telephony.twilio_routes import X` → `from src.telephony.transports.twilio.routes import X`
- `from src.telephony.twilio_transport import X` → `from src.telephony.transports.twilio.transport import X`

- [ ] **Step 5: Register Twilio with the transport registry**

At the end of `src/telephony/transports/twilio/transport.py`, append:

```python
# Self-register with the transport registry
from src.telephony.transports import register_transport  # noqa: E402

def _twilio_factory(phone_config):
    return TwilioTransport(phone_config)

register_transport("twilio", _twilio_factory)
```

(Adapt the factory call to whatever constructor `TwilioTransport` actually takes.)

- [ ] **Step 6: Add a test that importing the package self-registers**

Create `tests/test_twilio_registration.py`:

```python
def test_importing_twilio_registers_it():
    from src.telephony.transports import _REGISTRY
    _REGISTRY.pop("twilio", None)  # clean slate

    import src.telephony.transports.twilio.transport  # noqa: F401

    assert "twilio" in _REGISTRY
```

- [ ] **Step 7: Run all telephony-related tests**

```bash
pytest tests/test_twilio_transport.py tests/test_twilio_bridge.py tests/test_twilio_call_bridge.py tests/test_twilio_config.py tests/test_transport_registry.py tests/test_twilio_registration.py -v
```

Expected: all pass.

- [ ] **Step 8: Full suite green**

```bash
pytest tests/ -q
```

Expected: pass.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "refactor(telephony): move Twilio under transports/ and self-register"
```

### Task 4.4: Wire `CallManager` to use `get_transport`

**Files:**
- Modify: `src/telephony/call_manager.py`

- [ ] **Step 1: Locate the current transport construction**

```bash
grep -n "TwilioTransport\|Twilio(" src/telephony/call_manager.py
```

- [ ] **Step 2: Replace with a registry lookup**

**Decision first:** CallManager today has external code calling `mgr.register_transport(name, impl)` at bootstrap. You have two choices — either is acceptable as long as you stay consistent:

- **(a)** Keep the inversion: construction stays external (bootstrap registers "twilio"), CallManager just holds the dict and looks up by name. Minimal change — keep the existing `register_transport()`/`_transports` dict; swap the default-outbound resolution to also consult the **global** `src.telephony.transports._REGISTRY` so new transports that self-registered at import time are discoverable.
- **(b)** Move construction inside: CallManager builds the transport from `config.phone.default_outbound_transport` at `__init__`. Cleaner single-step registration flow; removes the need for bootstrap code.

Pick (a) unless the simplification value of (b) feels high — (a) preserves the existing injection seam that tests use. If you choose (a), the edit is a one-liner: when routing an outbound call, look up the transport in `self._transports` (instance dict) **OR** `src.telephony.transports._REGISTRY` (module dict). If (b), replace the `__init__` wiring with:

```python
from src.telephony.transports import get_transport
import src.telephony.transports.twilio.transport  # noqa: F401  (trigger registration)

self._transport = get_transport(
    config.phone.default_outbound_transport,
    config.phone,
)
```

- [ ] **Step 3: Run the characterization test from Task 4.1**

```bash
pytest tests/test_twilio_transport.py::test_call_manager_uses_configured_transport -v
```

Expected: PASS — the observable behavior is unchanged.

- [ ] **Step 4: Full suite + smoke**

```bash
pytest tests/ -q
python -c "from src.telephony.call_manager import CallManager; from src.config import load_settings; m = CallManager(load_settings()); print('ok')"
```

Expected: both clean.

- [ ] **Step 5: Commit**

```bash
git add src/telephony/call_manager.py
git commit -m "refactor(telephony): CallManager uses transport registry"
```

### Task 4.5: Restart phone-gateway and confirm unchanged externally

- [ ] **Step 1: Restart phone-gateway**

```bash
docker compose restart phone-gateway
sleep 5
docker compose logs --tail 30 phone-gateway
```

Expected: starts cleanly; no import errors; `Started server process` visible.

- [ ] **Step 2: Health check**

```bash
curl -skf https://localhost:8090/health
```

Expected: 200 OK.

- [ ] **Step 3: Smoke Twilio E2E**

```bash
python tests/harness/twilio_e2e.py 2>&1 | tail -10
```

Expected: call completes; goal score ≥ baseline from Task 0.4.

- [ ] **Step 4: Record result in `bugs.md`**

If the score dropped or the call failed, root-cause before continuing.

---

## Phase 5 — Item #4: Extract operator console

Two sub-phases: characterization tests, then the extraction.

### Task 5.1: Characterization tests for operator endpoints

**Files:**
- Create: `tests/test_operator_characterization.py`

- [ ] **Step 1a: Introduce `build_app(config) -> FastAPI` factory in `src/telephony/api.py`**

If `src/telephony/api.py` today constructs its `app = FastAPI(...)` at module scope, wrap that construction in a `def build_app(config) -> FastAPI:` function. Keep a module-level `app` alias (`app = build_app(load_settings())`) so existing entry points (`python -m src.telephony`, Uvicorn target) continue to import `src.telephony.api:app`.

Run `pytest tests/ -q` to confirm no regression, then commit:

```bash
git add src/telephony/api.py
git commit -m "refactor(telephony): introduce build_app factory for testability"
```

- [ ] **Step 1b: Read current operator endpoints**

```bash
grep -n "@app\.\(get\|post\|websocket\)\s*(\"/\(calls\|ws/\|operator/\|live/\|center\)" src/telephony/api.py
```

Record the full list of endpoints and their shapes.

- [ ] **Step 2: Write characterization tests**

Create `tests/test_operator_characterization.py`:

```python
"""Characterization tests pinning the operator API surface.

These tests run before the extraction refactor (Task 5.2) and after. The
request shapes, URL paths, and WS envelopes must be byte-for-byte identical.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def app():
    """Build a phone-gateway app with a stubbed CallManager for HTTP tests."""
    from src.config import load_settings
    from src.telephony.api import build_app  # adapt name if different
    # Use a fake CallManager if feasible; otherwise construct a real one.
    cfg = load_settings()
    return build_app(cfg)


@pytest.fixture
def client(app):
    return TestClient(app)


def test_get_calls_returns_list(client):
    r = client.get("/calls")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    # If there are calls, each has an id, state, started_at.
    if data:
        call = data[0]
        assert "id" in call or "call_id" in call
        assert "state" in call


def test_root_serves_operator_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_center_serves_center_html(client):
    r = client.get("/center")
    assert r.status_code == 200


def test_operator_takeover_signature(client):
    # Shape test — don't require a real call_id to exist.
    r = client.post("/operator/takeover", json={"call_id": "nonexistent"})
    # Either 404 (no such call) or 400 (bad request) is acceptable; 5xx is not.
    assert r.status_code < 500


def test_operator_whisper_signature(client):
    r = client.post("/operator/whisper", json={"call_id": "nonexistent", "text": "hi"})
    assert r.status_code < 500


def test_operator_inject_signature(client):
    r = client.post("/operator/inject", json={"call_id": "nonexistent", "text": "hi"})
    assert r.status_code < 500


def test_operator_steer_signature(client):
    r = client.post("/operator/steer", json={"call_id": "nonexistent", "text": "hi"})
    assert r.status_code < 500


def test_operator_handback_signature(client):
    r = client.post("/operator/handback", json={"call_id": "nonexistent"})
    assert r.status_code < 500


def test_ws_calls_envelope(client):
    with client.websocket_connect("/ws/calls") as ws:
        # Initial snapshot is always sent; shape must include a type field.
        msg = ws.receive_json()
        assert "type" in msg or "event" in msg
```

*Adaptation note:* if `src/telephony/api.py` doesn't expose a `build_app` factory today, create one that wraps the existing top-level app construction. That refactor alone — introducing the factory — is a tiny edit and belongs in this task.

- [ ] **Step 3: Run — confirm they pass against the current code**

```bash
pytest tests/test_operator_characterization.py -v
```

Expected: all PASS. If any fail, it's because the endpoint shape differs from the spec's assumption — fix the test to match reality (goal is to pin *current* behavior, not an idealized one).

- [ ] **Step 4: Commit**

```bash
git add tests/test_operator_characterization.py src/telephony/api.py
git commit -m "test(operator): characterize current API surface"
```

### Task 5.2: Extract `src/operator/` package

**Files:**
- Create: `src/operator/__init__.py`
- Create: `src/operator/protocols.py` (CallRegistry protocol)
- Create: `src/operator/api.py` (build_router factory)
- Move: `src/telephony/static/operator.html` → `src/operator/static/operator.html`
- Move: `src/telephony/static/recordings.html` → `src/operator/static/recordings.html`
- Modify: `src/telephony/api.py` (remove operator routes, mount operator router)
- Modify: `src/telephony/call_manager.py` (add `CallRegistry` method implementations if not already there)

- [ ] **Step 1: Create `src/operator/protocols.py`**

```python
"""CallRegistry — the interface the operator console consumes.

The operator console doesn't need to know about Twilio, ADB, CallManager, or
any telephony concept beyond "there is a set of calls, I can list them,
subscribe to state changes, and issue control actions".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, Protocol


@dataclass
class CallInfo:
    id: str
    state: str
    started_at: float
    direction: str  # "inbound" | "outbound"
    remote: str  # caller-id or dialed number
    goal: str | None = None


class CallRegistry(Protocol):
    def list_calls(self) -> list[CallInfo]: ...
    def get_call(self, call_id: str) -> CallInfo | None: ...
    def subscribe(self, cb: Callable[[dict], Awaitable[None]]) -> Callable[[], None]:
        """Register a callback for call-list events (call_added / state / call_ended).

        Returns an unsubscribe callable.
        """
        ...

    async def takeover(self, call_id: str) -> None: ...
    async def handback(self, call_id: str) -> None: ...
    async def whisper(self, call_id: str, text: str) -> None: ...
    async def inject(self, call_id: str, text: str) -> None: ...
    async def steer(self, call_id: str, text: str) -> None: ...
```

- [ ] **Step 2: Create `src/operator/api.py`**

Create the file with a `build_router(registry: CallRegistry) -> APIRouter` factory. Copy the endpoint bodies from `src/telephony/api.py` (the operator subset: `/calls`, `/ws/calls`, `/ws/operator`, `/ws/operator/{call_id}`, `/operator/*`, `/`, `/center`, `/live/{call_id}`). Replace every call that reaches into `CallManager` with a call against the `registry: CallRegistry` parameter.

Skeleton:

```python
"""Operator console FastAPI router.

Consumes a CallRegistry implementation; does not depend on any telephony
transport or on CallManager directly.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.operator.protocols import CallRegistry

STATIC = Path(__file__).parent / "static"


def build_router(registry: CallRegistry) -> APIRouter:
    router = APIRouter()

    @router.get("/calls")
    def list_calls():
        return [c.__dict__ for c in registry.list_calls()]

    @router.get("/")
    def root():
        return FileResponse(STATIC / "operator.html")

    @router.get("/center")
    def center():
        return FileResponse(STATIC / "recordings.html")

    # ... (one endpoint per operator route, copied from src/telephony/api.py)

    router.mount("/static", StaticFiles(directory=str(STATIC)), name="operator-static")
    return router
```

*Implementation tip:* move endpoints one-by-one, re-running `tests/test_operator_characterization.py` after each to keep the green bar.

- [ ] **Step 3: Move static files**

```bash
mkdir -p src/operator/static
git mv src/telephony/static/operator.html src/operator/static/operator.html
git mv src/telephony/static/recordings.html src/operator/static/recordings.html
```

- [ ] **Step 4: Implement `CallRegistry` on `CallManager`**

**Verify the `ActiveCall` field names first** — the snippet below assumes `call_id`, `state.value`, `started_at`, `direction`, `remote`. Confirm with:

```bash
grep -n "self\.\(call_id\|state\|started_at\|direction\|remote\|goal\)" src/telephony/active_call.py
```

If any attribute is named differently (e.g. `caller`, `to`, `from`, `start_time`), adjust the adapter accordingly.

If `CallManager` doesn't already have all the `CallRegistry` methods, add thin adapters. They may just delegate to existing private methods. Example:

```python
# In src/telephony/call_manager.py

def list_calls(self) -> list[CallInfo]:
    return [
        CallInfo(
            id=call.call_id,
            state=call.state.value,
            started_at=call.started_at,
            direction=call.direction,
            remote=call.remote,
            goal=getattr(call, "goal", None),
        )
        for call in self._active_calls.values()
    ]

def get_call(self, call_id: str) -> CallInfo | None:
    call = self._active_calls.get(call_id)
    return CallInfo(...) if call else None

def subscribe(self, cb):
    self._broadcaster.subscribe(cb)
    return lambda: self._broadcaster.unsubscribe(cb)
```

- [ ] **Step 5: Strip operator routes from `src/telephony/api.py` and mount the new router**

Delete every operator endpoint (`/calls`, `/ws/calls`, `/ws/operator*`, `/operator/*`, `/`, `/center`, `/live/{call_id}`) from `src/telephony/api.py`. Replace with:

```python
from src.operator.api import build_router as build_operator_router

# ... inside build_app ...
app.include_router(build_operator_router(call_manager))
```

- [ ] **Step 6: Run characterization tests — confirm unchanged**

```bash
pytest tests/test_operator_characterization.py -v
```

Expected: **all still pass**. If any fail, the extraction altered behavior — fix the extraction, not the test.

- [ ] **Step 7: Run broader tests**

```bash
pytest tests/test_operator.py tests/test_operator_e2e.py tests/test_call_state_broadcast.py tests/test_recordings_api.py tests/ -q
```

Expected: all pass.

- [ ] **Step 8: Restart phone-gateway and smoke test**

```bash
docker compose restart phone-gateway
sleep 5
curl -skf https://localhost:8090/          > /dev/null && echo OK-root
curl -skf https://localhost:8090/center    > /dev/null && echo OK-center
curl -skf https://localhost:8090/calls     && echo OK-calls
```

Expected: all 200.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "refactor: extract operator console into src/operator/"
```

---

## Phase 6 — Item #1: Lift phone-mode out of Orchestrator (strangler)

Four sub-phases: extend hooks, build PhoneOrchestrator alongside, migrate CallManager, remove phone params from Orchestrator. Biggest payoff, biggest risk — the characterization tests (Task 6.1) are the safety net.

### Task 6.1: Characterization tests for current phone-mode Orchestrator behavior

**Files:**
- Create: `tests/test_phone_orchestrator_char.py`

- [ ] **Step 1: Enumerate the phone-mode behaviors to pin**

Open `src/pipeline/orchestrator.py`. Find every `if self._phone_mode`, `if self._hold_detector`, `if self._signal_filter`, `if self._timeout_manager`, and every use of `self._conversation`. For each, write down the observable side-effect.

Expected list (from spec):
1. Hold detector gates audio: when `hold_detector.feed(prob)` returns `"hold"`, downstream ASR does not receive audio.
2. Phone LLM sampling overrides: `temperature` and `max_tokens` used for the LLM call are the `phone_*` values, not `config.llm.*`.
3. Conversation manager owns state: operator steers/whispers persist across turns.
4. Signal filter: `signal_filter` check before finalizing LLM output.
5. Timeout manager: receives every transcript via `on_transcript`.

- [ ] **Step 2: Write the characterization tests**

Create `tests/test_phone_orchestrator_char.py` with five tests, one per behavior. Use `unittest.mock.AsyncMock` for providers, `janus.Queue` for audio queues, and `asyncio.wait_for` with a short timeout.

Example for hold-gating:

```python
import asyncio
import pytest
import janus
from unittest.mock import AsyncMock, MagicMock


@pytest.mark.asyncio
async def test_hold_detector_gates_audio_pre_refactor():
    """When hold_detector reports 'hold', ASR.feed_audio is not called."""
    from src.config import load_settings
    from src.state import AgentStateManager
    from src.pipeline.orchestrator import Orchestrator

    cfg = load_settings()
    state = AgentStateManager()
    vad = MagicMock()
    vad.process_chunk.return_value = 0.9  # strong speech
    asr = MagicMock()
    asr.feed_audio = MagicMock()
    llm = MagicMock()
    tts = MagicMock()
    hold = MagicMock()
    hold.feed.return_value = "hold"  # always hold

    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    orch = Orchestrator(
        cfg, state, vad, asr, llm, tts, cap_q, play_q,
        phone_mode=True, hold_detector=hold,
    )
    # Push one audio chunk and let the VAD/ASR loop run briefly.
    cap_q.sync_q.put(b"\x00" * 512)
    task = asyncio.create_task(orch._vad_asr_loop())
    await asyncio.sleep(0.1)
    task.cancel()

    asr.feed_audio.assert_not_called()
```

Write one test per behavior. Keep each test focused and small; mock aggressively.

- [ ] **Step 3: Run — confirm they pass against the current code**

```bash
pytest tests/test_phone_orchestrator_char.py -v
```

Expected: all PASS. They pin current behavior.

- [ ] **Step 4: Commit**

```bash
git add tests/test_phone_orchestrator_char.py
git commit -m "test(pipeline): characterize current phone-mode orchestrator behavior"
```

### Task 6.2: Extend `PipelineHooks` with gate/sampling hooks

**Files:**
- Modify: `src/pipeline/hooks.py`
- Create: `tests/test_pipeline_hooks_extended.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_pipeline_hooks_extended.py`:

```python
import pytest


@pytest.mark.asyncio
async def test_default_gate_audio_is_true():
    from src.pipeline.hooks import PipelineHooks
    h = PipelineHooks()
    assert await h.gate_audio(0.5) is True


@pytest.mark.asyncio
async def test_default_sampling_overrides_is_empty():
    from src.pipeline.hooks import PipelineHooks
    h = PipelineHooks()
    assert await h.sampling_overrides() == {}


@pytest.mark.asyncio
async def test_composite_gate_is_and():
    from src.pipeline.hooks import PipelineHooks, CompositeHooks

    class Yes(PipelineHooks):
        async def gate_audio(self, p): return True

    class No(PipelineHooks):
        async def gate_audio(self, p): return False

    assert await CompositeHooks([Yes(), No()]).gate_audio(0.5) is False
    assert await CompositeHooks([Yes(), Yes()]).gate_audio(0.5) is True


@pytest.mark.asyncio
async def test_composite_sampling_merges():
    from src.pipeline.hooks import PipelineHooks, CompositeHooks

    class A(PipelineHooks):
        async def sampling_overrides(self): return {"temperature": 0.1}

    class B(PipelineHooks):
        async def sampling_overrides(self): return {"max_tokens": 80}

    merged = await CompositeHooks([A(), B()]).sampling_overrides()
    assert merged == {"temperature": 0.1, "max_tokens": 80}
```

- [ ] **Step 2: Run — confirm fail**

```bash
pytest tests/test_pipeline_hooks_extended.py -v
```

Expected: 4 FAIL with `AttributeError: 'PipelineHooks' object has no attribute 'gate_audio'`.

- [ ] **Step 3: Extend `src/pipeline/hooks.py`**

Add the two methods to `PipelineHooks`:

```python
class PipelineHooks:
    ...existing methods...

    async def gate_audio(self, vad_prob: float) -> bool:
        """Return False to drop this audio chunk. Default: always process."""
        return True

    async def sampling_overrides(self) -> dict:
        """Return kwargs to merge into the LLM chat_stream call. Default: none."""
        return {}
```

Extend `CompositeHooks` with fan-in:

```python
class CompositeHooks(PipelineHooks):
    ...existing methods...

    async def gate_audio(self, vad_prob: float) -> bool:
        for listener in self._listeners:
            if not await listener.gate_audio(vad_prob):
                return False
        return True

    async def sampling_overrides(self) -> dict:
        merged: dict = {}
        for listener in self._listeners:
            merged.update(await listener.sampling_overrides())
        return merged
```

- [ ] **Step 4: Run tests — confirm pass**

```bash
pytest tests/test_pipeline_hooks_extended.py tests/test_composite_hooks.py tests/ -q
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/pipeline/hooks.py tests/test_pipeline_hooks_extended.py
git commit -m "refactor(pipeline): add gate_audio + sampling_overrides hooks"
```

### Task 6.3: Add `PhoneOrchestrator` alongside `Orchestrator`

**Files:**
- Create: `src/telephony/phone_orchestrator.py`
- Create: `tests/test_phone_orchestrator.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_phone_orchestrator.py`:

```python
import pytest
import janus
from unittest.mock import AsyncMock, MagicMock


@pytest.mark.asyncio
async def test_phone_orchestrator_wires_hold_detector_via_hooks():
    """PhoneOrchestrator wraps Orchestrator; the hold detector gates audio
    through the gate_audio hook rather than as an Orchestrator parameter."""
    from src.config import load_settings
    from src.state import AgentStateManager
    from src.telephony.phone_orchestrator import PhoneOrchestrator

    cfg = load_settings()
    state = AgentStateManager()
    vad = MagicMock(); vad.process_chunk.return_value = 0.9
    asr = MagicMock(); asr.feed_audio = MagicMock()
    llm = MagicMock()
    tts = MagicMock()
    hold = MagicMock(); hold.feed.return_value = "hold"
    cap_q = janus.Queue(maxsize=1)
    play_q = janus.Queue(maxsize=0)

    orch = PhoneOrchestrator(
        cfg, state, (vad, asr, llm, tts), cap_q, play_q,
        hold_detector=hold, signal_filter=None, timeout_manager=None, conversation=None,
    )

    import asyncio
    cap_q.sync_q.put(b"\x00" * 512)
    # NOTE: reaching into `orch._inner._vad_asr_loop()` is an intentional pin on
    # an internal seam. If Task 6.6 renames it, update this test — the test is
    # a behavior anchor, not a stable public API.
    task = asyncio.create_task(orch._inner._vad_asr_loop())
    await asyncio.sleep(0.1)
    task.cancel()

    asr.feed_audio.assert_not_called()


def test_phone_orchestrator_is_composition_not_inheritance():
    """Regression guard: PhoneOrchestrator must not subclass Orchestrator."""
    from src.telephony.phone_orchestrator import PhoneOrchestrator
    from src.pipeline.orchestrator import Orchestrator
    assert not issubclass(PhoneOrchestrator, Orchestrator)
```

- [ ] **Step 2: Run — confirm fail**

```bash
pytest tests/test_phone_orchestrator.py -v
```

Expected: FAIL with module-not-found.

- [ ] **Step 3: Implement `src/telephony/phone_orchestrator.py`**

```python
"""PhoneOrchestrator — composes Orchestrator with phone-specific PipelineHooks.

Orchestrator stays generic (knows only VAD/ASR/LLM/TTS). Phone-specific
collaborators (HoldDetector, CompletionSignalFilter, CallTimeoutManager,
ConversationManager, per-call LLM sampling overrides) live here and reach
the pipeline through the gate_audio / sampling_overrides / on_transcript
hooks on PipelineHooks.
"""

from __future__ import annotations

from src.pipeline.hooks import CompositeHooks, PipelineHooks
from src.pipeline.orchestrator import Orchestrator


class PhonePipelineHooks(PipelineHooks):
    def __init__(
        self,
        hold_detector=None,
        signal_filter=None,
        timeout_manager=None,
        conversation=None,
        llm_temperature: float | None = None,
        llm_max_tokens: int | None = None,
    ):
        self._hold = hold_detector
        self._signal = signal_filter
        self._timeout = timeout_manager
        self._conv = conversation
        self._temp = llm_temperature
        self._max_toks = llm_max_tokens

    async def gate_audio(self, vad_prob: float) -> bool:
        if self._hold is None:
            return True
        status = self._hold.feed(vad_prob)
        return status != "hold"

    async def sampling_overrides(self) -> dict:
        overrides = {}
        if self._temp is not None:
            overrides["temperature"] = self._temp
        if self._max_toks is not None:
            overrides["max_tokens"] = self._max_toks
        return overrides

    async def on_transcript(self, role: str, text: str) -> None:
        if self._timeout is not None:
            self._timeout.on_transcript(role, text)
        # (Conversation history is already owned by ConversationManager elsewhere
        # — we don't re-add here; the orchestrator passes it the transcript too.)


class PhoneOrchestrator:
    """Composes (not inherits) an Orchestrator with PhonePipelineHooks."""

    def __init__(
        self,
        config,
        state,
        providers,  # (vad, asr, llm, tts)
        capture_q,
        playback_q,
        *,
        hold_detector=None,
        signal_filter=None,
        timeout_manager=None,
        conversation=None,
        hooks: PipelineHooks | None = None,
    ):
        phone_hooks = PhonePipelineHooks(
            hold_detector=hold_detector,
            signal_filter=signal_filter,
            timeout_manager=timeout_manager,
            conversation=conversation,
            llm_temperature=getattr(config.phone, "llm_temperature", None),
            llm_max_tokens=getattr(config.phone, "llm_max_tokens", None),
        )
        combined = CompositeHooks([phone_hooks, hooks]) if hooks else phone_hooks
        vad, asr, llm, tts = providers
        self._inner = Orchestrator(
            config, state, vad, asr, llm, tts, capture_q, playback_q, hooks=combined
        )

    def run(self):
        return self._inner.run()

    def set_tts(self, tts):
        return self._inner.set_tts(tts)

    async def cancel(self):
        return await self._inner.cancel()

    # Add more pass-throughs as CallManager requires.
```

*Note:* this implementation assumes `Orchestrator` already knows how to consult `gate_audio` and `sampling_overrides` on its hooks. That wiring happens in Task 6.4.

- [ ] **Step 4: Run tests — confirm pass (the composition one) and note which still fails**

```bash
pytest tests/test_phone_orchestrator.py -v
```

Expected: `test_phone_orchestrator_is_composition_not_inheritance` PASSES; the gating test may still fail because `Orchestrator` hasn't been taught to consult `gate_audio` yet — that's Task 6.4.

- [ ] **Step 5: Commit**

```bash
git add src/telephony/phone_orchestrator.py tests/test_phone_orchestrator.py
git commit -m "feat(telephony): add PhoneOrchestrator (composition of Orchestrator + PhoneHooks)"
```

### Task 6.4: Teach Orchestrator to consult the new hooks

**Files:**
- Modify: `src/pipeline/orchestrator.py`

- [ ] **Step 1: Find audio-processing and LLM-call sites**

```bash
grep -n "feed_audio\|chat_stream\|hold_detector\|_llm_temperature\|_llm_max_tokens" src/pipeline/orchestrator.py
```

- [ ] **Step 2: Route the audio gate through `hooks.gate_audio`**

Where the Orchestrator currently calls `if self._hold_detector is not None: status = self._hold_detector.feed(prob); ...`, replace that with:

```python
allowed = await self._hooks.gate_audio(prob)
if not allowed:
    continue  # or however the existing flow drops a chunk
```

(Leave the phone-specific attributes in place for now; Task 6.7 removes them.)

- [ ] **Step 3: Route sampling through `hooks.sampling_overrides`**

Where the Orchestrator builds the LLM sampling kwargs, merge in the hook overrides:

```python
overrides = await self._hooks.sampling_overrides()
sampling = {
    "temperature": overrides.get("temperature", self._llm_temperature),
    "max_tokens": overrides.get("max_tokens", self._llm_max_tokens),
    # ...other existing kwargs...
}
```

- [ ] **Step 4: Run the phone-orchestrator tests again**

```bash
pytest tests/test_phone_orchestrator.py tests/test_phone_orchestrator_char.py -v
```

Expected: all pass. The gating test now passes because `Orchestrator` consults the hook.

- [ ] **Step 5: Full suite**

```bash
pytest tests/ -q
```

Expected: pass.

- [ ] **Step 6: Commit**

```bash
git add src/pipeline/orchestrator.py
git commit -m "refactor(pipeline): route audio gating + sampling through hooks"
```

### Task 6.5: Migrate `CallManager` to build `PhoneOrchestrator`

**Files:**
- Modify: `src/telephony/call_manager.py`

- [ ] **Step 1: Locate current Orchestrator construction**

```bash
grep -n "Orchestrator(" src/telephony/call_manager.py
```

Expected: one construction site around line 576.

- [ ] **Step 2: Rewrite to use PhoneOrchestrator**

Replace the `Orchestrator(...)` call with:

```python
from src.telephony.phone_orchestrator import PhoneOrchestrator

orchestrator = PhoneOrchestrator(
    config=config,
    state=state,
    providers=(vad, asr, llm, tts),
    capture_q=capture_q,
    playback_q=playback_q,
    hold_detector=hold_detector,
    signal_filter=signal_filter,
    timeout_manager=timeout_manager,
    conversation=conversation,
    hooks=call_hooks,  # any existing hook from CallManager
)
```

Remove the old `phone_mode=True`, `phone_llm_temperature=...`, `phone_llm_max_tokens=...` args — PhoneOrchestrator reads those from `config.phone` itself.

- [ ] **Step 3: Run all telephony tests + phone orchestrator tests**

```bash
pytest tests/test_call_manager.py tests/test_active_call.py tests/test_phone_orchestrator.py tests/test_phone_runner.py -v
```

Expected: pass.

- [ ] **Step 4: Smoke E2E Twilio call**

```bash
docker compose restart phone-gateway
sleep 5
python tests/harness/twilio_e2e.py 2>&1 | tail -10
```

Expected: call completes; goal score ≥ baseline.

- [ ] **Step 5: Commit**

```bash
git add src/telephony/call_manager.py
git commit -m "refactor(telephony): CallManager builds PhoneOrchestrator"
```

### Task 6.6: Strip phone-mode params from `Orchestrator`

**Files:**
- Modify: `src/pipeline/orchestrator.py`
- Modify: `src/web/__main__.py` (if it passed phone params — unlikely)
- Modify: `src/main.py` (if it passed phone params — unlikely)
- Modify: `tests/test_orchestrator.py` (any test passing phone params)

- [ ] **Step 1: Find all Orchestrator construction sites**

```bash
grep -rn "Orchestrator(" src/ tests/ scripts/ 2>/dev/null
```

Record every site. `src/telephony/call_manager.py` now uses `PhoneOrchestrator` (step 6.5). `src/web/__main__.py` and `src/main.py` should pass no phone params. Any test that passed `phone_mode=True` must move to `test_phone_orchestrator.py` or be rewritten.

- [ ] **Step 2: Delete phone-specific parameters from `Orchestrator.__init__`**

Remove from `src/pipeline/orchestrator.py`:
- `conversation=None`
- `hold_detector=None`
- `signal_filter=None`
- `phone_mode: bool = False`
- `phone_llm_temperature: float | None = None`
- `phone_llm_max_tokens: int | None = None`
- `timeout_manager=None`

And delete all `self._*` assignments for them.

- [ ] **Step 3: Delete the `from src.llm.conversation import ConversationManager` lazy import and the fallback that constructed one inline (`orchestrator.py:241-243`)**

The Orchestrator no longer owns conversation state — PhoneOrchestrator / the caller does.

**Confirmation:** `CallManager` already owns the `ConversationManager` instance externally and passes it to the orchestrator (verified: `src/pipeline/orchestrator.py:70` assigns `self._conversation = conversation` from the injected arg). So after this refactor, `CallManager` continues to construct the `ConversationManager` per call and hands it to `PhoneOrchestrator`, which owns the dependency. Nothing changes about `ConversationManager`'s file location — only the `Orchestrator` lazy-import fallback disappears.

- [ ] **Step 4: Delete every branch conditioned on `self._phone_mode`, `self._hold_detector`, `self._signal_filter`, `self._conversation`, `self._timeout_manager`**

Replace each with the generic path (usually "always process" or "fetch from hooks").

- [ ] **Step 5: Update `_llm_temperature`/`_llm_max_tokens` handling**

These attributes can still exist (sourced from `config.llm.*`). The phone-specific overrides now come exclusively from `hooks.sampling_overrides()`.

- [ ] **Step 6: Run the characterization tests AGAIN**

```bash
pytest tests/test_phone_orchestrator_char.py -v
```

Expected: these were written against the OLD Orchestrator API. They will now FAIL. That's good — rewrite each to use `PhoneOrchestrator` instead, preserving the same behavior assertions. Move the file to `tests/test_phone_orchestrator_behaviors.py` once rewritten.

```bash
git mv tests/test_phone_orchestrator_char.py tests/test_phone_orchestrator_behaviors.py
```

Update each test in the renamed file to construct `PhoneOrchestrator` instead of `Orchestrator` with phone params. Re-run:

```bash
pytest tests/test_phone_orchestrator_behaviors.py -v
```

Expected: all pass — behavior preserved through the new class.

- [ ] **Step 7: Run `tests/test_orchestrator.py`**

Any test in this file that passed phone params must be either moved to `test_phone_orchestrator_behaviors.py` or rewritten to use the generic Orchestrator (no phone concerns).

```bash
pytest tests/test_orchestrator.py -v
```

Expected: pass.

- [ ] **Step 8: Full suite**

```bash
pytest tests/ -q
```

Expected: all pass.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "refactor(pipeline): drop phone-mode params from Orchestrator"
```

### Task 6.7: Verify the modularity invariant

- [ ] **Step 1: Add the final modularity assertions to `tests/test_modularity.py`**

Append to `tests/test_modularity.py`:

```python
def test_pipeline_does_not_import_telephony():
    for py in _files_under("pipeline"):
        imports = _imports_of(py)
        telephony_imports = {i for i in imports if i.startswith("src.telephony")}
        assert not telephony_imports, f"{py.name} imports telephony: {telephony_imports}"


def test_pipeline_does_not_import_conversation_manager():
    for py in _files_under("pipeline"):
        imports = _imports_of(py)
        assert "src.llm.conversation" not in imports, \
            f"{py.name} imports src.llm.conversation — PhoneOrchestrator owns that now"


def test_pipeline_does_not_import_web():
    for py in _files_under("pipeline"):
        imports = _imports_of(py)
        web_imports = {i for i in imports if i.startswith("src.web")}
        assert not web_imports, f"{py.name} imports web: {web_imports}"


@pytest.mark.parametrize("stage", ["vad", "asr", "llm", "tts"])
def test_stages_do_not_import_pipeline_or_apps(stage):
    for py in _files_under(stage):
        imports = _imports_of(py)
        leaks = {i for i in imports
                 if i.startswith("src.pipeline") or i.startswith("src.web")
                 or i.startswith("src.telephony")}
        assert not leaks, f"{py.name} leaks into {leaks}"


@pytest.mark.parametrize("stage_a,stage_b", [
    ("vad", "asr"), ("vad", "llm"), ("vad", "tts"),
    ("asr", "llm"), ("asr", "tts"), ("llm", "tts"),
])
def test_stages_do_not_import_each_other(stage_a, stage_b):
    for py in _files_under(stage_a):
        imports = _imports_of(py)
        cross = {i for i in imports if i.startswith(f"src.{stage_b}")}
        assert not cross, f"{py.name} ({stage_a}) imports from {stage_b}: {cross}"


def test_web_and_telephony_are_independent():
    for py in _files_under("web"):
        imports = _imports_of(py)
        leaks = {i for i in imports if i.startswith("src.telephony")}
        assert not leaks, f"{py.name} (web) imports telephony: {leaks}"
    for py in _files_under("telephony"):
        imports = _imports_of(py)
        leaks = {i for i in imports if i.startswith("src.web")}
        assert not leaks, f"{py.name} (telephony) imports web: {leaks}"
```

- [ ] **Step 2: Run the invariant tests — confirm all green**

```bash
pytest tests/test_modularity.py -v
```

Expected: every rule passes.

- [ ] **Step 3: Full test suite**

```bash
pytest tests/ -q
```

Expected: all green.

- [ ] **Step 4: Commit**

```bash
git add tests/test_modularity.py
git commit -m "test: add import-graph invariants for post-refactor modularity"
```

---

## Phase 7 — Final validation

### Task 7.1: End-to-end sanity

- [ ] **Step 1: Restart the full stack**

```bash
docker compose restart phone-gateway
sleep 10
docker compose ps
```

Expected: all services healthy.

- [ ] **Step 2: Health checks**

```bash
curl -skf https://localhost:8088/health && echo OK-web
curl -skf https://localhost:8090/health && echo OK-phone
curl -sf  http://localhost:8012/health  && echo OK-llm
```

- [ ] **Step 3: Twilio E2E**

```bash
python tests/harness/twilio_e2e.py 2>&1 | tee /tmp/post-refactor-e2e.log | tail -10
```

Expected: call completes; goal score ≥ baseline captured in Task 0.4.

- [ ] **Step 4: Record in bugs.md**

```markdown
## Post-refactor results

- pytest: N passed (baseline: M)
- Twilio E2E goal score: X (baseline: Y)
- /tmp/post-refactor-e2e.log
```

### Task 7.2: Branch summary

- [ ] **Step 1: Generate a summary**

```bash
git log --oneline main..HEAD
git diff --stat main..HEAD
```

Record both in the bug log for reference.

- [ ] **Step 2: Final commit**

```bash
git add docs/superpowers/specs/2026-04-19-modularity-refactor-bugs.md
git commit -m "chore: record post-refactor results + commit summary"
```

- [ ] **Step 3: Ready for review**

The branch `refactor/modularity` is ready. Open a PR against `main` — one single reviewable change containing all 6 items, with clean per-item commits for `git revert` isolation.

---

## Appendix A — Known risks and mitigations

| Risk | Mitigation |
|------|------------|
| A test file in `tests/` imports `src.llm.supervisor` or `src.llm.director` and we miss it in Phase 1 | Phase 1.3 runs full test collection; any import failure surfaces there. |
| `CallManager` construction of transport has a subtle detail (auth, TLS, etc.) that the registry loses | Task 4.4 runs the characterization test from Task 4.1 before committing. |
| `PhoneOrchestrator` misses a behavior of the old `phone_mode` path | Task 6.1 writes characterization tests **before** touching Orchestrator; Task 6.6 re-runs them against `PhoneOrchestrator`. |
| Extracting operator routes breaks WS envelope shape | Task 5.1 pins the envelope shape; Task 5.2 fails fast if shape changes. |
| Phone-gateway Docker container caches old code | Every phone-related task ends with `docker compose restart phone-gateway`. |
| Self-play training data generation breaks (Task 1.4) | Smoke test in Task 1.4 Step 3 runs `--help` and a 1-run batch to ensure the module still works. |

## Appendix B — What to do if a phase fails

If any phase fails characterization tests or E2E:

1. **Do not commit broken code.** Stash or reset.
2. Diagnose with minimal reproducer. Record findings in `bugs.md`.
3. If the failure is unrelated to the refactor (a pre-existing bug surfaced by coverage change): fix as its own commit prefixed `fix(bug): ...`, record in `bugs.md`, then resume.
4. If the failure is *caused by* the refactor: revert the last commit (`git reset --hard HEAD~1`) and re-approach. Do not paper over with workarounds.
5. If stuck after 30 minutes: write a note in `bugs.md`, `git stash`, and ask for human guidance before proceeding.

## Appendix C — Commands reference

```bash
# Fast feedback loops
pytest tests/test_modularity.py -v                      # invariants only
pytest tests/ -k "factory or registry" -v               # new code only
pytest tests/ -q                                         # full suite
python tests/harness/twilio_e2e.py                      # live call

# Docker iteration
docker compose restart phone-gateway                     # picks up src/ edits
docker compose logs -f phone-gateway                     # tail logs
docker compose ps                                        # health status

# Verification greps
grep -rn "from src.llm.supervisor\|from src.llm.director" src/ tests/ training/
grep -rn "from src.streaming" src/ tests/ training/ scripts/
grep -rn "phone_mode\|phone_llm_" src/pipeline/
```
