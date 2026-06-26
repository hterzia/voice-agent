# Contributing

This document captures the conventions a new maintainer needs to work in this repo without
guessing. It reflects the state established by the `refactor/full-cleanup` pass. For the
architecture and subsystem reference, read `CLAUDE.md` (the detailed source of truth) and
`ARCHITECTURE.md` (one-paragraph overview) first.

## Setup

```bash
python -m venv .venv                 # if it doesn't exist
.venv/bin/pip install -e ".[dev,phone]"   # dev = pytest + ruff; phone = full FastAPI/Twilio stack
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Always use the project venv (`.venv/bin/python`, `.venv/bin/pip`) — never system Python.
Add new dependencies to the right extra in `pyproject.toml`.

## Before every commit

```bash
.venv/bin/ruff format .          # auto-format
.venv/bin/ruff check .           # lint — must print "All checks passed!"
.venv/bin/python -m pytest tests/ -q   # must be green (1055 passed, 5 skipped on a box w/o PortAudio)
```

CI parity: a change is "done" only when `ruff check .`, `ruff format --check .`, and the full
`pytest` suite all pass. Do not delete or `skip` a test to make the suite green.

## Linting & formatting (ruff)

The single tool is **ruff** (linter + formatter), configured in `pyproject.toml`.

- **Formatter:** `ruff format` — line length **100**, double quotes. Run it; don't hand-format.
- **Enforced lint rules:** `E4/E7/E9` (import placement, statement hygiene, runtime errors),
  `F` (pyflakes: unused imports/vars, undefined names), `W` (whitespace), `I` (import sorting),
  `B` (bugbear: likely-bug patterns), `UP` (pyupgrade: modern py311+ idioms).
- **Deliberately excluded:** `E501` (line length — the formatter wraps code; long string/URL
  literals shouldn't be force-split) and `SIM` (too opinionated for a uniform gate).
- **Excluded paths:** vendored datasets (`training/data`), skill examples (`.claude`), and
  generated/runtime artifacts (`dist`, `build`, `unsloth_compiled_cache`, `recordings`,
  `diagnostics`, `certs`, `.firecrawl`).
- **Suppressions:** prefer fixing over suppressing. When a finding is a deliberate pattern, use a
  scoped `# noqa: <CODE>  # short reason` (e.g. registration side-effect imports, or
  `import X` after `pytest.importorskip(...)`). Repo-wide intentional cases live in
  `[tool.ruff.lint.per-file-ignores]`.

## Conventions

### Naming
- `snake_case` for functions/variables/modules, `PascalCase` for classes, `UPPER_SNAKE` for
  module-level constants. No single-character names (`l`, `I`, `O`); use a descriptive word.
- Unused-but-required bindings (loop vars, tuple unpacking) are prefixed `_` (`for _i in ...`).
- Magic numbers/strings that carry meaning become named module constants near the top of the file.

### Structure
- **Provider stages** (`vad`/`asr`/`llm`/`tts`) follow the Protocol + factory pattern: define the
  Protocol in `src/<stage>/base.py`, implement in a new module, and self-register via
  `register_<stage>(name, cls)` at module end. Make sure the module is imported in
  `src/providers.py:create_providers()` so registration fires. (TTS is the documented exception —
  add a branch in `src/tts/factory.py`.)
- The **pipeline is product-agnostic**: it must not import `telephony` or `web`. Products customize
  via **hooks** (`src/pipeline/hooks.py`), never by adding parameters to the Orchestrator.
  `tests/test_modularity.py` enforces these layering invariants — run it before and after refactors.
- Keep functions focused; prefer extracting a well-named helper over deep nesting. Real-time
  hot-path loops are the exception (see "Hot paths" below).

### Error handling & logging
- Use module-level `logging.getLogger(__name__)`; don't use `print` for diagnostics in library code.
- Don't silently swallow exceptions. A bare `except Exception: pass` should at least
  `log.debug/warning(...)` the cause. Only suppress when the pass-through is the intended behavior,
  and say so in a comment.
- When re-raising inside an `except`, chain the cause: `raise NewError(...) from err` (or
  `from None` when deliberately hiding a low-level cause behind a clean message).
- Preserve existing control flow when adding logging — logging is additive, not a behavior change.

### Configuration
- All config lives in `config/settings.yaml` (Pydantic models in `src/config.py`).
  **YAML overrides Pydantic defaults** — read the YAML for live values (e.g. effective
  `phone.llm_temperature` is 0.1, not the dataclass default). Env overrides use the `VA_` prefix
  with `__` nesting (`VA_LLM__TEMPERATURE=0.5`).

### Hot paths (handle with extra care)
Real-time audio code is tuned by ear and the unit suite mocks audio I/O, so it can't catch pacing
or timing regressions. Treat these as change-with-live-verification zones:
`src/pipeline/orchestrator.py` (`_pipeline_loop`, `_playback_loop`, `_vad_asr_loop`),
`src/telephony/transports/twilio/bridge.py`, and `src/web/rtc.py`.
Structural changes there need a live call / WebRTC session and a latency check — see
`docs/refactor/BLOCKED.md`.

## Testing
- pytest with `asyncio_mode=auto`; tests live under `tests/` and are pure (no GPU/servers).
  Shared fixtures and helpers belong in `tests/conftest.py`.
- E2E scripts live under `scripts/e2e/` and `tests/harness/` (standalone, not collected by pytest;
  several need real hardware/credentials).
- Files importing the phone/web stack guard with `pytest.importorskip(...)` so a bare `.[dev]`
  install still collects green (~21 files skip without `.[phone]`).
- Add tests when you change behavior; never lower the pass count to land a change.

## Commits
- Small, atomic, single-purpose commits. Don't bundle unrelated changes.
- Conventional-commit-style prefixes are used in history (`feat`, `fix`, `refactor`, `style`,
  `docs`, `test`, `chore`, `tune`). Keep tests green at each commit.
