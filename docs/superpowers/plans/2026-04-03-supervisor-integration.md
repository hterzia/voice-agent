# Supervisor Integration (Phase 1-2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the 8B supervisor manager alongside the existing LLM, wrapping it transparently via `SupervisedLLMProvider` so the rest of the pipeline (orchestrator, telephony, web) remains unchanged.

**Architecture:** A `SupervisedLLMProvider` wraps any `LLMProvider` (14B or 4B) and intercepts `chat_stream()` to call an 8B supervisor for structured guidance before each response. Supports inline (blocks ~300ms), async (one turn behind), and off modes. Config-driven via new `SupervisorConfig` on `AppConfig`.

**Tech Stack:** Python 3.11+, httpx, pydantic, vLLM OpenAI-compatible API, pytest with asyncio_mode="auto"

**Spec:** `docs/superpowers/specs/2026-04-03-smart-phone-agent-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `src/llm/supervisor.py` | `SupervisedLLMProvider` — wraps employee LLM with 8B guidance |
| Create | `tests/test_supervisor.py` | Unit tests for supervisor wrapper |
| Modify | `src/config.py` | Add `SupervisorConfig` to `AppConfig` |
| Modify | `src/providers.py` | Wire supervisor wrapping in `create_providers()` |
| Modify | `config/settings.yaml` | Add `supervisor:` section |
| Modify | `tests/test_config.py` | Test new config fields load correctly |

---

### Task 1: SupervisorConfig in config.py

**Files:**
- Modify: `src/config.py:75-160`
- Modify: `config/settings.yaml`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing test for SupervisorConfig**

```python
# In tests/test_config.py — add this test

def test_supervisor_config_defaults():
    """SupervisorConfig exists with sensible defaults."""
    from src.config import SupervisorConfig
    cfg = SupervisorConfig()
    assert cfg.enabled is False
    assert cfg.mode == "inline"
    assert cfg.url == "http://localhost:8021/v1"
    assert cfg.timeout_ms == 300
    assert cfg.circuit_breaker_threshold == 3
    assert cfg.prompt_template is None


def test_supervisor_config_in_app_config():
    """AppConfig includes supervisor field."""
    from src.config import load_settings
    config = load_settings("config/settings.yaml")
    assert hasattr(config, "supervisor")
    assert config.supervisor.enabled is False  # default off
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_supervisor_config_defaults tests/test_config.py::test_supervisor_config_in_app_config -v`
Expected: FAIL — `SupervisorConfig` not found

- [ ] **Step 3: Implement SupervisorConfig**

Add to `src/config.py` after `TTSConfig`:

```python
class SupervisorConfig(BaseModel):
    enabled: bool = False
    mode: str = "inline"  # "inline" | "async" | "off"
    url: str = "http://localhost:8021/v1"
    model: str = "Qwen/Qwen3-8B-AWQ"
    timeout_ms: int = 300
    circuit_breaker_threshold: int = 3
    prompt_template: str | None = None
```

Add to `AppConfig`:

```python
supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
```

Add to `config/settings.yaml`:

```yaml
supervisor:
  enabled: false
  mode: inline
  url: http://localhost:8021/v1
  model: Qwen/Qwen3-8B-AWQ
  timeout_ms: 300
  circuit_breaker_threshold: 3
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/config.py config/settings.yaml tests/test_config.py
git commit -m "feat: add SupervisorConfig to AppConfig"
```

---

### Task 2: SupervisedLLMProvider — core wrapper

**Files:**
- Create: `src/llm/supervisor.py`
- Create: `tests/test_supervisor.py`

- [ ] **Step 1: Write failing test — basic delegation**

```python
# tests/test_supervisor.py
"""Tests for SupervisedLLMProvider — the 8B supervisor wrapper."""

from __future__ import annotations

import asyncio
import json
import pytest

from src.llm.supervisor import SupervisedLLMProvider


# -- Mock employee LLM --

class MockEmployee:
    def __init__(self, tokens=None):
        self._tokens = tokens or ["Hello ", "there!"]
        self.cancelled = False
        self.closed = False
        self.messages_received = None

    async def chat_stream(self, messages, temperature=0.7, max_tokens=256):
        self.messages_received = messages
        for tok in self._tokens:
            yield tok

    async def cancel(self):
        self.cancelled = True

    async def close(self):
        self.closed = True

    def get_timings(self):
        return {"total_s": 0.1}


@pytest.mark.asyncio
async def test_off_mode_delegates_directly():
    """In 'off' mode, employee is called with unmodified messages."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="off",
    )
    messages = [{"role": "user", "content": "hello"}]
    tokens = [t async for t in provider.chat_stream(messages)]
    assert tokens == ["Hello ", "there!"]
    assert employee.messages_received == messages  # unmodified
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_supervisor.py::test_off_mode_delegates_directly -v`
Expected: FAIL — module not found

- [ ] **Step 3: Implement SupervisedLLMProvider skeleton**

Create `src/llm/supervisor.py`:

```python
"""SupervisedLLMProvider — wraps an LLM with an 8B supervisor for guidance.

The supervisor calls a separate vLLM endpoint before each employee response,
injecting structured guidance as a system message. Supports inline (blocking),
async (one turn behind), and off modes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import AsyncIterator

import httpx

log = logging.getLogger(__name__)


# JSON schema for vLLM guided_json
GUIDANCE_SCHEMA = {
    "type": "object",
    "properties": {
        "t": {"type": "integer"},
        "gp": {"type": "number"},
        "ci": {"type": "string"},
        "cm": {"type": "integer"},
        "confirmed": {"type": "string"},
        "pending": {"type": "string"},
        "approach": {"type": "string"},
        "summary": {"type": "string"},
        "flags": {"type": "integer"},
        "confidence": {"type": "number"},
    },
    "required": ["t", "gp", "ci", "approach", "confidence"],
}

# Default supervisor system prompt
DEFAULT_SUPERVISOR_PROMPT = """\
You are a phone call supervisor. Analyze the conversation and return structured JSON guidance.

Assess:
- What turn number is this (t)?
- Goal progress 0.0-1.0 (gp)?
- What does the caller actually mean right now (ci)?
- Caller mood 0=hostile 1=frustrated 2=neutral 3=cooperative 4=enthusiastic (cm)?
- What has been confirmed so far (confirmed)?
- What still needs to be accomplished (pending)?
- How should the agent approach the next response — positive framing only (approach)?
- Brief conversation summary for context tracking (summary)?
- Bit flags: 1=loop_risk 2=hallucination_risk 4=caller_wants_to_end 8=goal_complete (flags)?
- Your confidence in this assessment 0.0-1.0 (confidence)?
"""


class SupervisedLLMProvider:
    """Wraps a fast LLM with a supervisor that provides per-turn guidance.

    Implements the full LLMProvider protocol by delegating all methods
    to the employee, intercepting only chat_stream to inject guidance.
    """

    def __init__(
        self,
        employee,
        supervisor_url: str,
        supervisor_model: str,
        mode: str = "inline",
        timeout_ms: int = 300,
        circuit_breaker_threshold: int = 3,
        prompt_template: str | None = None,
        director=None,
    ) -> None:
        self.employee = employee
        self._supervisor_url = supervisor_url.rstrip("/")
        self._supervisor_model = supervisor_model
        self._initial_mode = mode
        self.mode = mode
        self._timeout = timeout_ms / 1000.0
        self._circuit_threshold = circuit_breaker_threshold
        self._supervisor_prompt = prompt_template or DEFAULT_SUPERVISOR_PROMPT
        self.director = director

        self._last_guidance: dict | None = None
        self._pending_task: asyncio.Task | None = None
        self._consecutive_failures = 0
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None))
        self._timings: dict = {}

    # -- Per-call lifecycle --

    def reset(self) -> None:
        """Reset per-call state. Called at start of each new call."""
        self.mode = self._initial_mode
        self._last_guidance = None
        self._consecutive_failures = 0
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()
        self._pending_task = None

    # -- LLMProvider protocol --

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> AsyncIterator[str]:
        guidance = None

        if self.mode == "inline":
            guidance = await self._get_guidance_with_timeout(messages)
        elif self.mode == "async":
            guidance = self._last_guidance
            self._schedule_guidance(messages)

        if guidance:
            messages = self._inject_guidance(messages, guidance)
            # Event-driven: page director if confidence is low
            if (self.director and
                    guidance.get("confidence", 1.0) < 0.4):
                asyncio.create_task(
                    self.director.checkpoint(guidance.get("summary", ""))
                )

        async for token in self.employee.chat_stream(
            messages, temperature=temperature, max_tokens=max_tokens
        ):
            yield token

    async def cancel(self) -> None:
        await self.employee.cancel()
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()

    async def close(self) -> None:
        await self.employee.close()
        await self._client.aclose()

    def get_timings(self) -> dict:
        return self.employee.get_timings()

    # -- Supervisor calls --

    async def _get_guidance(self, messages: list[dict]) -> dict:
        """Call the 8B supervisor via vLLM with guided_json."""
        supervisor_messages = [
            {"role": "system", "content": self._supervisor_prompt},
            {"role": "user", "content": json.dumps(messages, ensure_ascii=False)},
        ]

        t_start = time.monotonic()
        resp = await self._client.post(
            f"{self._supervisor_url}/chat/completions",
            json={
                "model": self._supervisor_model,
                "messages": supervisor_messages,
                "max_tokens": 100,
                "temperature": 0.1,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "guided_json": GUIDANCE_SCHEMA,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        t_end = time.monotonic()

        content = data["choices"][0]["message"]["content"]
        guidance = json.loads(content)
        self._last_guidance = guidance
        self._consecutive_failures = 0

        log.debug(
            "Supervisor guidance (%.0fms): progress=%.0f%% approach=%s",
            (t_end - t_start) * 1000,
            guidance.get("gp", 0) * 100,
            guidance.get("approach", "?"),
        )
        return guidance

    async def _get_guidance_with_timeout(self, messages: list[dict]) -> dict | None:
        try:
            return await asyncio.wait_for(
                self._get_guidance(messages), timeout=self._timeout
            )
        except (asyncio.TimeoutError, Exception) as e:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._circuit_threshold:
                log.warning(
                    "Supervisor circuit breaker tripped after %d failures, "
                    "switching to async mode",
                    self._consecutive_failures,
                )
                self.mode = "async"
            else:
                log.debug("Supervisor timeout/error (%d/%d): %s",
                          self._consecutive_failures, self._circuit_threshold, e)
            return self._last_guidance

    def _schedule_guidance(self, messages: list[dict]) -> None:
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()
        self._pending_task = asyncio.create_task(self._update_guidance(messages))
        self._pending_task.add_done_callback(self._handle_guidance_error)

    async def _update_guidance(self, messages: list[dict]) -> None:
        self._last_guidance = await self._get_guidance(messages)

    def _handle_guidance_error(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            log.warning("Background supervisor guidance failed: %s", exc)

    # -- Guidance injection --

    @staticmethod
    def _inject_guidance(
        messages: list[dict[str, str]], guidance: dict
    ) -> list[dict[str, str]]:
        """Format guidance as a system message and inject after the main system prompt."""
        coach = (
            f"[Coach] Turn {guidance.get('t', '?')} | "
            f"Progress: {int(guidance.get('gp', 0) * 100)}% | "
            f"Mood: {guidance.get('cm', 2)}\n"
            f"Caller means: {guidance.get('ci', 'unknown')}\n"
        )
        if guidance.get("confirmed"):
            coach += f"Confirmed: {guidance['confirmed']}\n"
        if guidance.get("pending"):
            coach += f"Still need: {guidance['pending']}\n"
        coach += f"Approach: {guidance.get('approach', 'be helpful')}"

        # Insert after the system prompt (index 0), before conversation
        return [messages[0], {"role": "system", "content": coach}] + messages[1:]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_supervisor.py::test_off_mode_delegates_directly -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/llm/supervisor.py tests/test_supervisor.py
git commit -m "feat: add SupervisedLLMProvider skeleton with off mode"
```

---

### Task 3: Test guidance injection

**Files:**
- Test: `tests/test_supervisor.py`

- [ ] **Step 1: Write test for _inject_guidance**

```python
# Add to tests/test_supervisor.py

def test_inject_guidance_formats_correctly():
    """Guidance is injected as a [Coach] system message after the main prompt."""
    messages = [
        {"role": "system", "content": "You are a phone agent."},
        {"role": "user", "content": "Hello"},
    ]
    guidance = {
        "t": 3,
        "gp": 0.6,
        "ci": "wants to book appointment",
        "cm": 3,
        "confirmed": "date=Wed",
        "pending": "time",
        "approach": "ask for preferred time",
        "confidence": 0.9,
    }
    result = SupervisedLLMProvider._inject_guidance(messages, guidance)
    assert len(result) == 3  # system + coach + user
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "You are a phone agent."
    assert result[1]["role"] == "system"
    assert "[Coach]" in result[1]["content"]
    assert "60%" in result[1]["content"]
    assert "wants to book appointment" in result[1]["content"]
    assert "Confirmed: date=Wed" in result[1]["content"]
    assert "Still need: time" in result[1]["content"]
    assert "ask for preferred time" in result[1]["content"]
    assert result[2]["role"] == "user"


def test_inject_guidance_minimal():
    """Guidance with missing optional fields still works."""
    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Hi"},
    ]
    guidance = {"t": 1, "gp": 0.0, "ci": "greeting", "approach": "greet back", "confidence": 0.5}
    result = SupervisedLLMProvider._inject_guidance(messages, guidance)
    assert len(result) == 3
    assert "greeting" in result[1]["content"]
    assert "Confirmed:" not in result[1]["content"]  # no confirmed field
```

- [ ] **Step 2: Run tests**

Run: `pytest tests/test_supervisor.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_supervisor.py
git commit -m "test: add guidance injection tests"
```

---

### Task 4: Test inline mode with mock supervisor

**Files:**
- Test: `tests/test_supervisor.py`

- [ ] **Step 1: Write test for inline mode**

```python
# Add to tests/test_supervisor.py
from unittest.mock import AsyncMock, patch


@pytest.mark.asyncio
async def test_inline_mode_injects_guidance():
    """Inline mode calls supervisor and injects guidance before employee."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="inline",
    )

    fake_guidance = {
        "t": 1, "gp": 0.2, "ci": "greeting", "cm": 3,
        "approach": "introduce yourself", "confidence": 0.9,
    }

    with patch.object(provider, "_get_guidance", new_callable=AsyncMock, return_value=fake_guidance):
        messages = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Hello"},
        ]
        tokens = [t async for t in provider.chat_stream(messages)]

    assert tokens == ["Hello ", "there!"]
    # Employee should have received 3 messages (system + coach + user)
    assert len(employee.messages_received) == 3
    assert "[Coach]" in employee.messages_received[1]["content"]


@pytest.mark.asyncio
async def test_inline_mode_timeout_uses_fallback():
    """When supervisor times out, falls back to last guidance."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="inline",
        timeout_ms=50,
    )

    # Set previous guidance
    provider._last_guidance = {
        "t": 1, "gp": 0.1, "ci": "old guidance", "cm": 2,
        "approach": "old approach", "confidence": 0.5,
    }

    async def slow_guidance(messages):
        await asyncio.sleep(1.0)  # way longer than 50ms timeout
        return {"t": 2, "gp": 0.2, "ci": "new", "approach": "new", "confidence": 0.9}

    with patch.object(provider, "_get_guidance", side_effect=slow_guidance):
        messages = [
            {"role": "system", "content": "Agent"},
            {"role": "user", "content": "Hi"},
        ]
        tokens = [t async for t in provider.chat_stream(messages)]

    assert tokens == ["Hello ", "there!"]
    # Should have used old guidance as fallback
    assert "old guidance" in employee.messages_received[1]["content"]
```

- [ ] **Step 2: Run tests**

Run: `pytest tests/test_supervisor.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_supervisor.py
git commit -m "test: add inline mode and timeout fallback tests"
```

---

### Task 5: Test circuit breaker

**Files:**
- Test: `tests/test_supervisor.py`

- [ ] **Step 1: Write circuit breaker test**

```python
# Add to tests/test_supervisor.py

@pytest.mark.asyncio
async def test_circuit_breaker_switches_to_async():
    """After N consecutive failures, mode switches from inline to async."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="inline",
        timeout_ms=10,
        circuit_breaker_threshold=2,
    )

    async def always_fail(messages):
        raise ConnectionError("supervisor down")

    with patch.object(provider, "_get_guidance", side_effect=always_fail):
        messages = [{"role": "system", "content": "X"}, {"role": "user", "content": "Hi"}]
        # First call — failure 1
        _ = [t async for t in provider.chat_stream(messages)]
        assert provider.mode == "inline"  # not yet tripped

        # Second call — failure 2 → trips circuit breaker
        _ = [t async for t in provider.chat_stream(messages)]
        assert provider.mode == "async"


@pytest.mark.asyncio
async def test_reset_restores_initial_mode():
    """reset() restores mode and clears per-call state."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="inline",
    )
    provider.mode = "async"  # simulate circuit breaker
    provider._consecutive_failures = 5
    provider._last_guidance = {"t": 1}

    provider.reset()
    assert provider.mode == "inline"
    assert provider._consecutive_failures == 0
    assert provider._last_guidance is None
```

- [ ] **Step 2: Run tests**

Run: `pytest tests/test_supervisor.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_supervisor.py
git commit -m "test: add circuit breaker and reset tests"
```

---

### Task 6: Test async mode

**Files:**
- Test: `tests/test_supervisor.py`

- [ ] **Step 1: Write async mode tests**

```python
# Add to tests/test_supervisor.py

@pytest.mark.asyncio
async def test_async_mode_uses_stale_guidance():
    """Async mode uses previous guidance, fires background update."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="async",
    )

    provider._last_guidance = {
        "t": 1, "gp": 0.5, "ci": "stale intent", "cm": 2,
        "approach": "stale approach", "confidence": 0.7,
    }

    new_guidance = {
        "t": 2, "gp": 0.6, "ci": "fresh intent", "cm": 3,
        "approach": "fresh approach", "confidence": 0.8,
    }

    call_count = 0
    async def mock_guidance(messages):
        nonlocal call_count
        call_count += 1
        return new_guidance

    with patch.object(provider, "_get_guidance", side_effect=mock_guidance):
        messages = [{"role": "system", "content": "X"}, {"role": "user", "content": "Hi"}]
        tokens = [t async for t in provider.chat_stream(messages)]

    assert tokens == ["Hello ", "there!"]
    # Should have used STALE guidance for this turn
    assert "stale intent" in employee.messages_received[1]["content"]

    # Wait for background task to complete
    if provider._pending_task:
        await provider._pending_task

    # Now _last_guidance should be updated for next turn
    assert provider._last_guidance == new_guidance


@pytest.mark.asyncio
async def test_async_mode_no_guidance_first_turn():
    """Async mode with no previous guidance passes messages unmodified."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="async",
    )

    with patch.object(provider, "_get_guidance", new_callable=AsyncMock, return_value={"t": 1}):
        messages = [{"role": "system", "content": "X"}, {"role": "user", "content": "Hi"}]
        tokens = [t async for t in provider.chat_stream(messages)]

    assert tokens == ["Hello ", "there!"]
    # No guidance on first turn — messages should be unmodified (2 messages)
    assert len(employee.messages_received) == 2
```

- [ ] **Step 2: Run tests**

Run: `pytest tests/test_supervisor.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_supervisor.py
git commit -m "test: add async mode tests"
```

---

### Task 7: Test cancel and close delegation

**Files:**
- Test: `tests/test_supervisor.py`

- [ ] **Step 1: Write protocol delegation tests**

```python
# Add to tests/test_supervisor.py

@pytest.mark.asyncio
async def test_cancel_delegates_and_aborts_pending():
    """cancel() cancels employee and any in-flight supervisor task."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="off",
    )
    # Simulate a pending background task
    provider._pending_task = asyncio.create_task(asyncio.sleep(100))

    await provider.cancel()
    assert employee.cancelled is True
    assert provider._pending_task.cancelled()


@pytest.mark.asyncio
async def test_close_delegates():
    """close() shuts down employee and httpx client."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="off",
    )
    await provider.close()
    assert employee.closed is True


def test_get_timings_delegates():
    """get_timings() returns employee's timings."""
    employee = MockEmployee()
    provider = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="off",
    )
    assert provider.get_timings() == {"total_s": 0.1}
```

- [ ] **Step 2: Run tests**

Run: `pytest tests/test_supervisor.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_supervisor.py
git commit -m "test: add protocol delegation tests (cancel, close, get_timings)"
```

---

### Task 8: Wire into provider factory

**Files:**
- Modify: `src/providers.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write failing test**

```python
# Add to tests/test_config.py

def test_create_providers_wraps_with_supervisor_when_enabled(monkeypatch):
    """When supervisor.enabled is true, the LLM is wrapped."""
    from src.config import load_settings
    from src.llm.supervisor import SupervisedLLMProvider

    config = load_settings("config/settings.yaml")
    # Enable supervisor via config override
    config.supervisor.enabled = True
    config.supervisor.mode = "off"  # don't actually call anything

    # Mock the imports so we don't need real GPU/vLLM
    from unittest.mock import MagicMock
    import src.providers as pmod

    mock_vad = MagicMock()
    mock_asr = MagicMock()
    mock_llm = MagicMock()
    mock_tts = MagicMock()

    monkeypatch.setattr("src.providers.SileroVAD", lambda **kw: mock_vad)
    monkeypatch.setattr("src.providers.Qwen3ASR", lambda **kw: mock_asr)
    monkeypatch.setattr("src.providers.VLLMClient", lambda **kw: mock_llm)

    # Patch TTS to avoid import issues
    config.tts.url = ""  # disable TTS creation

    vad, asr, llm, tts = pmod.create_providers(config)
    assert isinstance(llm, SupervisedLLMProvider)
    assert llm.employee is mock_llm
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_create_providers_wraps_with_supervisor_when_enabled -v`
Expected: FAIL — factory doesn't wrap yet

- [ ] **Step 3: Implement wrapping in create_providers()**

Modify `src/providers.py`:

```python
"""Provider factory — creates VAD, ASR, LLM, and TTS instances from config.

Single source of truth for wiring up the inference provider stack.
Each app entry point (web, telephony, native) and the benchmark tooling
call this to get a ready-to-use provider tuple.
"""

from __future__ import annotations


def create_providers(config):
    """Instantiate VAD, ASR, LLM, and TTS providers from *config*."""
    from src.vad.silero import SileroVAD
    from src.llm.vllm_client import VLLMClient
    from src.asr.qwen3 import Qwen3ASR

    vad = SileroVAD(threshold=config.vad.threshold)

    llm = VLLMClient(base_url=config.llm.url, model=config.llm.model)

    asr = Qwen3ASR(
        base_url=config.asr.url,
        model=config.asr.model,
        max_tokens=config.asr.max_tokens,
    )

    # TTS provider — selected by config.tts.provider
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
        )

    # Wrap LLM with supervisor if enabled
    if getattr(config, "supervisor", None) and config.supervisor.enabled:
        if config.supervisor.mode != "off" or config.supervisor.enabled:
            from src.llm.supervisor import SupervisedLLMProvider
            llm = SupervisedLLMProvider(
                employee=llm,
                supervisor_url=config.supervisor.url,
                supervisor_model=config.supervisor.model,
                mode=config.supervisor.mode,
                timeout_ms=config.supervisor.timeout_ms,
                circuit_breaker_threshold=config.supervisor.circuit_breaker_threshold,
                prompt_template=config.supervisor.prompt_template,
            )

    return vad, asr, llm, tts
```

- [ ] **Step 4: Run all tests**

Run: `pytest tests/test_config.py tests/test_supervisor.py -v`
Expected: ALL PASS

- [ ] **Step 5: Run the full test suite to confirm nothing breaks**

Run: `pytest tests/ -v`
Expected: ALL PASS — the supervisor is disabled by default so existing tests are unaffected

- [ ] **Step 6: Commit**

```bash
git add src/providers.py tests/test_config.py
git commit -m "feat: wire SupervisedLLMProvider into provider factory"
```

---

### Task 9: Integration test with orchestrator

**Files:**
- Test: `tests/test_supervisor.py`

- [ ] **Step 1: Write integration test**

Verify that the orchestrator works correctly with a `SupervisedLLMProvider` wrapping a mock LLM — ensuring the supervisor wrapper is transparent to the pipeline.

```python
# Add to tests/test_supervisor.py

from src.config import load_settings
from src.state import AgentStateManager


@pytest.mark.asyncio
async def test_supervisor_transparent_to_orchestrator():
    """Orchestrator sees SupervisedLLMProvider as a normal LLMProvider."""
    import janus
    from src.pipeline.orchestrator import Orchestrator
    from src.pipeline.hooks import PipelineHooks

    config = load_settings("config/settings.yaml")
    state = AgentStateManager()

    # Mock providers
    class SimpleVAD:
        def process_chunk(self, chunk):
            return 0.0
        def reset(self):
            pass

    class SimpleASR:
        async def start_stream(self):
            pass
        async def feed_audio(self, chunk):
            return None
        async def finalize(self):
            return "hello"
        def sample_rate(self):
            return 16000

    employee = MockEmployee(tokens=["Hi ", "there!"])

    class SimpleTTS:
        async def synthesize_stream(self, text):
            import numpy as np
            yield np.zeros(1024, dtype=np.float32)
        async def cancel(self):
            pass
        def output_sample_rate(self):
            return 24000

    supervised = SupervisedLLMProvider(
        employee=employee,
        supervisor_url="http://fake:8021/v1",
        supervisor_model="fake-model",
        mode="off",  # no actual supervisor calls
    )

    cq = janus.Queue()
    pq = janus.Queue()

    # Just verify construction succeeds — the orchestrator accepts it as LLMProvider
    orch = Orchestrator(
        config=config,
        state=state,
        vad=SimpleVAD(),
        asr=SimpleASR(),
        llm=supervised,
        tts=SimpleTTS(),
        capture_queue=cq,
        playback_queue=pq,
        hooks=PipelineHooks(),
    )
    assert orch._llm is supervised

    cq.close()
    pq.close()
    await cq.wait_closed()
    await pq.wait_closed()
```

- [ ] **Step 2: Run test**

Run: `pytest tests/test_supervisor.py::test_supervisor_transparent_to_orchestrator -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_supervisor.py
git commit -m "test: verify SupervisedLLMProvider is transparent to orchestrator"
```

---

### Task 10: Final validation — full test suite

**Files:** None (validation only)

- [ ] **Step 1: Run the full test suite**

Run: `pytest tests/ -v`
Expected: ALL PASS (179+ tests). No regressions. The supervisor is disabled by default.

- [ ] **Step 2: Verify supervisor can be enabled via config**

Test that setting `VA_SUPERVISOR__ENABLED=true` and `VA_SUPERVISOR__MODE=off` works as an env var override:

```bash
VA_SUPERVISOR__ENABLED=true VA_SUPERVISOR__MODE=off pytest tests/ -v
```

Expected: ALL PASS — supervisor wraps LLM but in off mode, behavior unchanged

- [ ] **Step 3: Commit any remaining fixes**

If any tests needed adjustment, commit them.

```bash
git add -A
git commit -m "feat: complete supervisor integration (Phase 1)"
```
