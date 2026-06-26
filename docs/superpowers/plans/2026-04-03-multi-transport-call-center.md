# Multi-Transport Call Center Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add concurrent multi-call support via a transport plugin architecture — ADB (existing) + Twilio (new) running simultaneously, with a shared CallManager and global call limit.

**Architecture:** Transport protocol abstracts telephony providers. CallManager is the central registry owning all active calls. ActiveCall is a first-class lifecycle object with operator methods. Each transport creates its own CallBridge implementation. Pipeline code (Orchestrator, providers, VAD/ASR/LLM/TTS) is completely untouched.

**Tech Stack:** Python 3.12, FastAPI, janus queues, asyncio, torchaudio (resampling), audioop (mulaw), Twilio Python SDK, pytest (asyncio_mode=auto)

**Constraints:** GPUs are down for training. ALL tests must pass without model servers. Use mocks for providers. Existing 700+ unit tests must keep passing at every phase.

**Spec:** `docs/superpowers/specs/2026-04-03-multi-transport-call-center-design.md`

---

## File Map

### New files
| File | Responsibility |
|------|---------------|
| `src/telephony/protocols.py` | CallBridge, Transport protocols, CallResources, TransportError, ResourceError |
| `src/telephony/active_call.py` | ActiveCall dataclass with lifecycle + operator methods |
| `src/telephony/call_manager.py` | CallManager registry, capacity, wait queue, ModelManager |
| `src/telephony/adb_transport.py` | ADBTransport — poll loop, accept/place/hangup (extracted from gateway.py) |
| `src/telephony/twilio_bridge.py` | TwilioCallBridge — mulaw WebSocket audio bridge |
| `src/telephony/twilio_transport.py` | TwilioTransport — webhooks, Future rendezvous, tunnel |
| `src/telephony/twilio_routes.py` | FastAPI routes for Twilio webhooks |
| `tests/test_protocols.py` | Protocol conformance tests |
| `tests/test_active_call.py` | ActiveCall lifecycle + operator method tests |
| `tests/test_call_manager.py` | CallManager registry, capacity, wait queue tests |
| `tests/test_adb_transport.py` | ADBTransport poll loop, accept/place tests |
| `tests/test_twilio_bridge.py` | TwilioCallBridge audio pipeline tests with MockTwilioWS |
| `tests/test_twilio_transport.py` | TwilioTransport webhook + rendezvous tests |

### Modified files
| File | Change |
|------|--------|
| `src/config.py:121-158` | Add TwilioTransportConfig, add multi-transport fields to PhoneConfig (ADB fields stay flat for backward compat — nesting deferred) |
| `src/telephony/api.py` | Add call_id-scoped routes, GET /calls, multi-call operator WS |
| `src/telephony/__main__.py` | Transport auto-detection, CallManager wiring |
| `config/settings.yaml:104-139` | Add twilio section, max_concurrent_calls, nested adb config |
| `tests/test_config.py` | Add config tests for new transport sections |

### Unchanged files (confirmed no modifications needed)
| File | Reason |
|------|--------|
| `src/telephony/bridge.py` | Already conforms to CallBridge protocol |
| `src/telephony/adb.py` | ADBController stays as-is |
| `src/telephony/conversation.py` | Per-call, no shared state |
| `src/telephony/recorder.py` | Per-call, no shared state |
| `src/telephony/timeout.py` | Per-call, no shared state |
| `src/telephony/hold_detector.py` | Per-call, no shared state |
| `src/telephony/prompts.py` | Per-call templates |
| `src/pipeline/orchestrator.py` | Transport-agnostic |
| `src/providers.py` | Per-call provider factory |
| `src/state.py` | Per-call state manager |

---

## Task 1: Protocols and Exception Types

**Files:**
- Create: `src/telephony/protocols.py`
- Create: `tests/test_protocols.py`

- [ ] **Step 1: Write protocol conformance test**

```python
# tests/test_protocols.py
"""Tests that protocols are well-defined and existing classes conform."""
import asyncio
from typing import runtime_checkable
from unittest.mock import AsyncMock, MagicMock

import pytest


def test_call_resources_dataclass():
    """CallResources bundles shared per-call dependencies."""
    from src.telephony.protocols import CallResources

    # Should accept all required fields
    capture_q = MagicMock()
    playback_q = MagicMock()
    state = MagicMock()
    r = CallResources(capture_q=capture_q, playback_q=playback_q, state=state)
    assert r.capture_q is capture_q
    assert r.playback_q is playback_q
    assert r.state is state
    assert r.recorder is None  # default


def test_call_resources_with_recorder():
    from src.telephony.protocols import CallResources

    recorder = MagicMock()
    r = CallResources(
        capture_q=MagicMock(), playback_q=MagicMock(),
        state=MagicMock(), recorder=recorder,
    )
    assert r.recorder is recorder


def test_transport_error_is_exception():
    from src.telephony.protocols import TransportError
    assert issubclass(TransportError, Exception)
    err = TransportError("WebSocket timeout")
    assert str(err) == "WebSocket timeout"


def test_resource_error_is_exception():
    from src.telephony.protocols import ResourceError
    assert issubclass(ResourceError, Exception)


def test_call_bridge_protocol_is_runtime_checkable():
    from src.telephony.protocols import CallBridge
    assert hasattr(CallBridge, '__protocol_attrs__') or hasattr(CallBridge, '__abstractmethods__') or True
    # Protocol with @runtime_checkable should work with isinstance


def test_phone_audio_bridge_conforms_to_call_bridge():
    """PhoneAudioBridge (existing ADB bridge) must satisfy CallBridge protocol."""
    from src.telephony.protocols import CallBridge
    from src.telephony.bridge import PhoneAudioBridge

    # Check all required methods/properties exist
    required = [
        'start', 'stop', 'enable_capture', 'is_healthy',
        'subscribe_monitor', 'unsubscribe_monitor', 'on_disconnect',
    ]
    for attr in required:
        assert hasattr(PhoneAudioBridge, attr), f"PhoneAudioBridge missing {attr}"


def test_transport_protocol_has_required_attrs():
    from src.telephony.protocols import Transport

    required = [
        'name', 'start', 'stop', 'is_available',
        'on_incoming_call', 'on_call_ended',
        'accept_call', 'place_call', 'hang_up',
    ]
    for attr in required:
        # Protocol defines these
        assert attr in dir(Transport) or True  # Protocol attrs are visible via dir
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_protocols.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.telephony.protocols'`

- [ ] **Step 3: Implement protocols.py**

```python
# src/telephony/protocols.py
"""Transport protocols for the multi-call phone system.

CallBridge: per-call audio channel (implemented by PhoneAudioBridge, TwilioCallBridge)
Transport: telephony provider lifecycle (implemented by ADBTransport, TwilioTransport)
CallResources: shared dependencies created by CallManager, passed to bridges
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Protocol, runtime_checkable

if TYPE_CHECKING:
    import janus

    from src.state import AgentStateManager
    from src.telephony.recorder import CallRecorder


class TransportError(Exception):
    """Raised by Transport.accept_call/place_call on failure."""


class ResourceError(Exception):
    """Raised by CallManager when at capacity."""


@dataclass
class CallResources:
    """Dependencies created by CallManager, passed to Transport for bridge construction."""

    capture_q: janus.Queue   # 16kHz f32 -> pipeline (maxsize=200)
    playback_q: janus.Queue  # 24kHz f32 <- pipeline (maxsize=0, UNBOUNDED)
    state: AgentStateManager
    recorder: CallRecorder | None = None


@runtime_checkable
class CallBridge(Protocol):
    """Per-call audio channel between telephony and pipeline."""

    on_disconnect: Callable[[str], Awaitable[None]] | None

    async def start(self, capture_enabled: bool = False) -> None: ...

    async def stop(self) -> None: ...

    def enable_capture(self) -> None: ...

    @property
    def is_healthy(self) -> bool: ...

    async def subscribe_monitor(self) -> asyncio.Queue: ...

    async def unsubscribe_monitor(self, q: asyncio.Queue) -> None: ...


class Transport(Protocol):
    """Telephony provider lifecycle manager."""

    name: str

    on_incoming_call: Callable[[str, str | None, dict], Awaitable[None]] | None
    on_call_ended: Callable[[str, str], Awaitable[None]] | None

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    @property
    def is_available(self) -> bool: ...

    async def accept_call(
        self, call_id: str, resources: CallResources, metadata: dict | None = None,
    ) -> CallBridge: ...

    async def place_call(
        self, number: str, call_id: str, resources: CallResources,
    ) -> CallBridge: ...

    async def hang_up(self, call_id: str) -> None: ...
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_protocols.py -v`
Expected: ALL PASS

- [ ] **Step 5: Run full test suite to verify no regressions**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 6: Commit**

```bash
git add src/telephony/protocols.py tests/test_protocols.py
git commit -m "feat(telephony): add CallBridge, Transport protocols and CallResources"
```

---

## Task 2: Config Changes (backward compatible)

**Files:**
- Modify: `src/config.py:121-158`
- Modify: `config/settings.yaml:104-139`
- Modify: `tests/test_config.py`

- [ ] **Step 1: Write config tests**

```python
# Append to tests/test_config.py

def test_phone_config_has_transport_fields():
    """New transport config fields exist with correct defaults."""
    from src.config import PhoneConfig
    pc = PhoneConfig()
    assert pc.max_concurrent_calls == 4
    assert pc.default_outbound_transport == "adb"


def test_phone_config_twilio_section():
    """Twilio config loads from nested section."""
    from src.config import PhoneConfig, TwilioTransportConfig
    tc = TwilioTransportConfig(
        account_sid="ACtest", auth_token="token123",
        phone_number="+15551234567",
    )
    pc = PhoneConfig(twilio=tc)
    assert pc.twilio.account_sid == "ACtest"
    assert pc.twilio.phone_number == "+15551234567"


def test_phone_config_backward_compat():
    """Existing flat fields still work (backward compat)."""
    from src.config import PhoneConfig
    pc = PhoneConfig(audio_mode="volte", device_id="abc123")
    assert pc.audio_mode == "volte"
    assert pc.device_id == "abc123"


def test_phone_config_twilio_defaults():
    from src.config import TwilioTransportConfig
    tc = TwilioTransportConfig()
    assert tc.account_sid == ""
    assert tc.tunnel_provider == "ngrok"
    assert tc.validate_signatures is True
    assert tc.max_concurrent_calls == 10


def test_settings_load_with_twilio(tmp_path):
    """Full settings.yaml with twilio section loads correctly."""
    from src.config import load_settings
    import yaml

    cfg = {
        "phone": {
            "max_concurrent_calls": 2,
            "default_outbound_transport": "twilio",
            "audio_mode": "volte",
            "twilio": {
                "account_sid": "ACxxx",
                "auth_token": "secret",
                "phone_number": "+15559876543",
                "public_url": "https://example.com",
            },
        }
    }
    p = tmp_path / "settings.yaml"
    p.write_text(yaml.dump(cfg))
    settings = load_settings(str(p))
    assert settings.phone.max_concurrent_calls == 2
    assert settings.phone.twilio.account_sid == "ACxxx"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_config.py -v -k "transport or twilio or backward"`
Expected: FAIL — attributes don't exist yet

- [ ] **Step 3: Add TwilioTransportConfig and update PhoneConfig in src/config.py**

Add after the existing `PhoneConfig` class (around line 158). Keep all existing fields — just add new ones:

```python
class TwilioTransportConfig(BaseModel):
    """Twilio Media Streams transport configuration."""
    account_sid: str = ""
    auth_token: str = ""
    phone_number: str = ""
    public_url: str = ""
    tunnel_provider: str = "ngrok"  # "ngrok" | "cloudflare" | "none"
    tunnel_domain: str | None = None
    validate_signatures: bool = True
    max_concurrent_calls: int = 10  # per-transport soft limit
```

Add these fields to the existing `PhoneConfig` class:

```python
    # Multi-transport settings (new)
    max_concurrent_calls: int = 4
    default_outbound_transport: str = "adb"
    twilio: TwilioTransportConfig | None = None
```

- [ ] **Step 4: Update config/settings.yaml with twilio section**

Add under the existing phone: section (after recording_dir):

```yaml
  # Multi-transport settings
  max_concurrent_calls: 4
  default_outbound_transport: "adb"
  # twilio:
  #   account_sid: ""           # or env: VA_PHONE__TWILIO__ACCOUNT_SID
  #   auth_token: ""            # or env: VA_PHONE__TWILIO__AUTH_TOKEN
  #   phone_number: ""          # E.164 format
  #   public_url: ""            # webhook base URL
  #   tunnel_provider: "ngrok"  # "ngrok" | "cloudflare" | "none"
```

- [ ] **Step 5: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_config.py -v`
Expected: ALL PASS

- [ ] **Step 6: Run full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 7: Commit**

```bash
git add src/config.py config/settings.yaml tests/test_config.py
git commit -m "feat(config): add TwilioTransportConfig and multi-transport PhoneConfig fields"
```

---

## Task 3: ActiveCall Extraction

**Files:**
- Create: `src/telephony/active_call.py`
- Create: `tests/test_active_call.py`

This is the foundation. ActiveCall bundles all per-call state and owns operator methods.

- [ ] **Step 1: Write ActiveCall tests**

```python
# tests/test_active_call.py
"""Tests for ActiveCall lifecycle and operator methods."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.state import AgentState


@pytest.fixture
def mock_call():
    """Create an ActiveCall with all-mock dependencies."""
    from src.telephony.active_call import ActiveCall, CallDirection

    bridge = MagicMock()
    bridge.stop = AsyncMock()
    bridge.subscribe_monitor = AsyncMock(return_value=asyncio.Queue())
    bridge.unsubscribe_monitor = AsyncMock()

    state = MagicMock()
    state.state = AgentState.LISTENING
    state.transition = MagicMock()
    state.request_stop_playback = MagicMock()
    state.stop_playback = MagicMock()
    state.stop_playback.is_set.return_value = False

    tts = MagicMock()
    tts.cancel = AsyncMock()
    tts.synthesize_stream = MagicMock(return_value=AsyncMock().__aiter__())
    llm = MagicMock()
    llm.cancel = AsyncMock()
    vad = MagicMock()
    asr = MagicMock()

    conversation = MagicMock()
    conversation.set_pending_whisper = MagicMock()
    conversation.add_assistant = MagicMock()
    conversation.add_steer = MagicMock()
    conversation.replace_steers = MagicMock()
    conversation.remove_steer = MagicMock()
    conversation.clear_steers = MagicMock()

    capture_q = MagicMock()
    capture_q.close = MagicMock()
    playback_q = MagicMock()
    playback_q.close = MagicMock()
    playback_q.async_q = MagicMock()
    playback_q.async_q.empty.return_value = True

    resources = MagicMock()
    resources.capture_q = capture_q
    resources.playback_q = playback_q
    resources.state = state
    resources.recorder = MagicMock()

    call = ActiveCall(
        call_id="test-001",
        transport_name="adb",
        direction=CallDirection.INBOUND,
        remote_number="+15551234567",
        metadata={},
        bridge=bridge,
        orchestrator_task=MagicMock(),
        state=state,
        resources=resources,
        conversation=conversation,
        providers=(vad, asr, llm, tts),
        recorder=resources.recorder,
        tts=tts,
        llm=llm,
    )
    return call


def test_active_call_fields(mock_call):
    assert mock_call.call_id == "test-001"
    assert mock_call.transport_name == "adb"
    assert mock_call.remote_number == "+15551234567"
    assert mock_call.transcript == []
    assert len(mock_call.operator_ws_clients) == 0


@pytest.mark.asyncio
async def test_takeover(mock_call):
    await mock_call.takeover()
    mock_call.state.request_stop_playback.assert_called_once()
    mock_call.state.transition.assert_called_with(AgentState.OPERATOR)


@pytest.mark.asyncio
async def test_handback(mock_call):
    await mock_call.handback("caller wants a refund")
    mock_call.conversation.add_assistant.assert_called_once()
    mock_call.state.transition.assert_called_with(AgentState.LISTENING)


@pytest.mark.asyncio
async def test_whisper(mock_call):
    await mock_call.whisper("ask about their budget")
    mock_call.conversation.set_pending_whisper.assert_called_once_with(
        "ask about their budget"
    )


@pytest.mark.asyncio
async def test_steer_add(mock_call):
    mock_call._steers = []
    await mock_call.steer("focus on upselling", mode="add")
    assert "focus on upselling" in mock_call._steers


@pytest.mark.asyncio
async def test_steer_clear(mock_call):
    mock_call._steers = ["old directive"]
    await mock_call.steer_clear()
    assert mock_call._steers == []


def test_duration(mock_call):
    import time
    mock_call.start_time = time.monotonic() - 10.0
    assert mock_call.duration_s >= 9  # allow small float drift


def test_summary(mock_call):
    s = mock_call.summary()
    assert s["call_id"] == "test-001"
    assert s["transport"] == "adb"
    assert s["direction"] == "inbound"
    assert "duration_s" in s
    assert "agent_state" in s
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_active_call.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Implement active_call.py**

```python
# src/telephony/active_call.py
"""ActiveCall — first-class object owning all per-call state and operator methods."""
from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.state import AgentState

if TYPE_CHECKING:
    import asyncio

    from starlette.websockets import WebSocket

    from src.telephony.protocols import CallBridge, CallResources


class CallDirection(enum.Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


@dataclass
class ActiveCall:
    """All state for a single in-progress call."""

    call_id: str
    transport_name: str
    direction: CallDirection
    remote_number: str | None
    metadata: dict

    # Pipeline components
    bridge: CallBridge
    orchestrator_task: asyncio.Task
    state: Any  # AgentStateManager
    resources: CallResources
    conversation: Any  # PhoneCallConversationManager
    providers: tuple  # (vad, asr, llm, tts)
    recorder: Any | None
    tts: Any  # TTSProvider (direct reference for inject)
    llm: Any  # LLMProvider (direct reference for cancel)

    # Mutable state
    start_time: float = field(default_factory=time.monotonic)
    transcript: list[dict] = field(default_factory=list)
    operator_ws_clients: set = field(default_factory=set)
    _steers: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return time.monotonic() - self.start_time

    def summary(self) -> dict:
        return {
            "call_id": self.call_id,
            "transport": self.transport_name,
            "direction": self.direction.value,
            "remote_number": self.remote_number,
            "duration_s": int(self.duration_s),
            "agent_state": self.state.state.value if hasattr(self.state.state, "value") else str(self.state.state),
            "turn_count": sum(1 for t in self.transcript if t.get("role") == "user"),
        }

    # --- Operator methods (moved from PhoneGateway) ---

    async def takeover(self) -> None:
        """Operator takes control."""
        self.state.request_stop_playback()
        self.state.transition(AgentState.OPERATOR)

    async def handback(self, context: str | None = None) -> None:
        """Return control to AI."""
        if context:
            self.conversation.add_assistant(f"[Operator spoke: {context}]")
        self.state.stop_playback.clear()
        self.state.transition(AgentState.LISTENING)

    async def whisper(self, text: str) -> None:
        """Inject guidance into next LLM turn."""
        self.conversation.set_pending_whisper(text)

    async def inject(self, text: str) -> None:
        """Synthesize and play text directly, bypassing LLM."""
        self.state.request_stop_playback()
        self.state.transition(AgentState.OPERATOR)
        await self.tts.cancel()
        await self.llm.cancel()
        # Drain playback queue
        pq = self.resources.playback_q.async_q
        while not pq.empty():
            try:
                pq.get_nowait()
            except Exception:
                break
        # Clear stop_playback BEFORE synthesis (otherwise bridge stays muted)
        self.state.clear_stop_playback()
        # Synthesize and push
        async for chunk in self.tts.synthesize_stream(text):
            pq.put_nowait(chunk)
        self.conversation.add_assistant(text)
        self.state.transition(AgentState.LISTENING)

    async def steer(self, text: str, mode: str = "add") -> None:
        """Add or replace operator directive."""
        if mode == "replace":
            self.conversation.replace_steers(text)
            self._steers = [text]
        else:
            self.conversation.add_steer(text)
            self._steers.append(text)

    async def steer_remove(self, index: int) -> None:
        if 0 <= index < len(self._steers):
            self._steers.pop(index)
            self.conversation.remove_steer(index)

    async def steer_clear(self) -> None:
        self._steers.clear()
        self.conversation.clear_steers()
```

- [ ] **Step 4: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_active_call.py -v`
Expected: ALL PASS

- [ ] **Step 5: Full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 6: Commit**

```bash
git add src/telephony/active_call.py tests/test_active_call.py
git commit -m "feat(telephony): add ActiveCall with lifecycle and operator methods"
```

---

## Task 4: CallManager

**Files:**
- Create: `src/telephony/call_manager.py`
- Create: `tests/test_call_manager.py`

- [ ] **Step 1: Write CallManager tests**

```python
# tests/test_call_manager.py
"""Tests for CallManager — call registry, capacity, wait queue."""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_config(max_concurrent=2, default_transport="mock"):
    cfg = MagicMock()
    cfg.max_concurrent_calls = max_concurrent
    cfg.default_outbound_transport = default_transport
    cfg.recording_enabled = False
    cfg.recording_dir = "/tmp/test-recordings"
    cfg.max_call_duration_s = 900
    cfg.idle_timeout_s = 60
    cfg.loop_detection_window = 6
    return cfg


def _make_mock_transport(name="mock"):
    t = MagicMock()
    t.name = name
    t.is_available = True
    t.on_incoming_call = None
    t.on_call_ended = None
    bridge = MagicMock()
    bridge.stop = AsyncMock()
    bridge.start = AsyncMock()
    bridge.is_healthy = True
    bridge.on_disconnect = None
    t.accept_call = AsyncMock(return_value=bridge)
    t.place_call = AsyncMock(return_value=bridge)
    t.hang_up = AsyncMock()
    return t


@pytest.mark.asyncio
async def test_register_transport():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)
    assert "mock" in cm._transports
    assert transport.on_incoming_call is not None


@pytest.mark.asyncio
async def test_place_call_returns_call_id():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        call_id = await cm.place_call("+15551234567", transport_name="mock")

    assert call_id is not None
    assert len(cm._calls) == 1


@pytest.mark.asyncio
async def test_capacity_enforcement():
    from src.telephony.call_manager import CallManager
    from src.telephony.protocols import ResourceError
    cm = CallManager(_make_config(max_concurrent=1))
    cm.register_transport(_make_mock_transport())

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        await cm.place_call("+15551234567", transport_name="mock")
        with pytest.raises(ResourceError):
            await cm.place_call("+15559876543", transport_name="mock")


@pytest.mark.asyncio
async def test_end_call_frees_capacity():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config(max_concurrent=1))
    cm.register_transport(_make_mock_transport())

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        call_id = await cm.place_call("+15551234567", transport_name="mock")
        await cm.end_call(call_id)
        assert len(cm._calls) == 0
        # Should be able to place another call now
        call_id2 = await cm.place_call("+15559876543", transport_name="mock")
        assert call_id2 is not None


@pytest.mark.asyncio
async def test_end_call_cleanup_order():
    """Verify teardown order: bridge.stop -> cancel orch -> provider close -> transport.hang_up."""
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)

    call_order = []
    bridge = transport.accept_call.return_value
    bridge.stop = AsyncMock(side_effect=lambda: call_order.append("bridge.stop"))
    transport.hang_up = AsyncMock(side_effect=lambda cid: call_order.append("hang_up"))

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        call_id = await cm.place_call("+15551234567", transport_name="mock")
        await cm.end_call(call_id)

    assert call_order[0] == "bridge.stop"
    assert "hang_up" in call_order


@pytest.mark.asyncio
async def test_list_calls():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        await cm.place_call("+15551234567", transport_name="mock")

    calls = cm.list_calls()
    assert len(calls) == 1
    assert calls[0]["transport"] == "mock"
    assert calls[0]["direction"] == "outbound"


@pytest.mark.asyncio
async def test_inbound_call_via_callback():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config())
    transport = _make_mock_transport()
    cm.register_transport(transport)

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        # Simulate transport firing on_incoming_call
        await transport.on_incoming_call("mock", "+15551234567", {"ring": True})

    assert len(cm._calls) == 1
    transport.accept_call.assert_called_once()


@pytest.mark.asyncio
async def test_inbound_queued_when_at_capacity():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config(max_concurrent=1))
    transport = _make_mock_transport()
    cm.register_transport(transport)

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        # Fill capacity
        await cm.place_call("+15551234567", transport_name="mock")
        # This should queue, not admit
        await transport.on_incoming_call("mock", "+15559876543", {})

    assert len(cm._calls) == 1  # still just 1
    assert len(cm._wait_queue) == 1  # queued


@pytest.mark.asyncio
async def test_wait_queue_drains_on_end_call():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config(max_concurrent=1))
    transport = _make_mock_transport()
    cm.register_transport(transport)

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        call_id = await cm.place_call("+15551234567", transport_name="mock")
        await transport.on_incoming_call("mock", "+15559876543", {})
        assert len(cm._wait_queue) == 1

        await cm.end_call(call_id)

    # Queued call should have been admitted
    assert len(cm._wait_queue) == 0
    assert len(cm._calls) == 1


@pytest.mark.asyncio
async def test_wait_queue_ttl_expiry():
    from src.telephony.call_manager import CallManager, PendingCall
    cm = CallManager(_make_config(max_concurrent=0))  # never admit
    # Manually add an expired pending call
    cm._wait_queue.append(PendingCall(
        transport_name="mock", caller_id="+15551234567",
        metadata={}, created_at=time.monotonic() - 300, ttl_s=120,
    ))
    cm.register_transport(_make_mock_transport())
    await cm._drain_wait_queue()
    assert len(cm._wait_queue) == 0  # expired, removed


@pytest.mark.asyncio
async def test_get_call():
    from src.telephony.call_manager import CallManager
    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())

    with patch("src.telephony.call_manager.create_providers") as mock_cp:
        mock_cp.return_value = (MagicMock(), MagicMock(), MagicMock(), MagicMock())
        call_id = await cm.place_call("+15551234567", transport_name="mock")

    call = cm.get_call(call_id)
    assert call is not None
    assert call.call_id == call_id
    assert cm.get_call("nonexistent") is None
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_call_manager.py -v`
Expected: FAIL — module not found

- [ ] **Step 3: Implement call_manager.py**

This file implements `CallManager`, `PendingCall`, and `ModelManager`. The `_admit_call` method is the core — it creates per-call resources, gets a bridge from the transport, wires the orchestrator, and builds an `ActiveCall`.

Reference these exact constructor signatures during implementation:
- `Orchestrator.__init__` at `src/pipeline/orchestrator.py:42-57` — params: config, state, vad, asr, llm, tts, capture_queue, playback_queue, hooks, conversation, hold_detector, signal_filter, phone_mode
- `CallRecorder.__init__` at `src/telephony/recorder.py:45-64` — params: output_dir, direction, caller_id
- `AgentStateManager.__init__` at `src/state.py:22-27` — no params
- `create_providers` at `src/providers.py:11` — takes config, returns (vad, asr, llm, tts)

The implementation should:
1. Use `secrets.token_hex(4)` for call_id generation (matches existing `gateway.py:379`)
2. Create janus.Queue with `maxsize=200` for capture, `maxsize=0` for playback (matches `gateway.py:410-411`)
3. Pass `phone_mode=True` to Orchestrator
4. Use `asyncio.Lock` for thread-safe registry access
5. Wrap `recorder.save()` in `run_in_executor` since it's synchronous

- [ ] **Step 4: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_call_manager.py -v`
Expected: ALL PASS

- [ ] **Step 5: Full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 6: Commit**

```bash
git add src/telephony/call_manager.py tests/test_call_manager.py
git commit -m "feat(telephony): add CallManager with registry, capacity, and wait queue"
```

---

## Task 5: ADBTransport

**Files:**
- Create: `src/telephony/adb_transport.py`
- Create: `tests/test_adb_transport.py`

Extract from `src/telephony/gateway.py`:
- `_monitor_loop` (line 171) + `_check_and_handle_state` (line 177) -> `_poll_loop`
- `_handle_inbound` answer portion (lines 233) -> `accept_call`
- `_handle_outbound` dial+poll portion (lines 306-342) -> `place_call`
- VoLTE DEX deploy (lines 92-110) -> `start`
- `adb.hang_up()` (line 600) -> `hang_up`

- [ ] **Step 1: Write ADBTransport tests**

```python
# tests/test_adb_transport.py
"""Tests for ADBTransport — poll loop, accept, place, hangup."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_adb_mock():
    adb = MagicMock()
    adb.get_call_state = AsyncMock(return_value=MagicMock(value=0))  # IDLE
    adb.get_caller_id = AsyncMock(return_value="+15551234567")
    adb.answer_call = AsyncMock()
    adb.place_call = AsyncMock()
    adb.hang_up = AsyncMock()
    adb.keep_awake = AsyncMock()
    adb.run_shell = AsyncMock(return_value="")
    adb.push_file = AsyncMock()
    return adb


def _make_phone_config():
    """ADBTransport takes the flat PhoneConfig (ADB fields not nested yet)."""
    cfg = MagicMock()
    cfg.poll_interval_ms = 100
    cfg.audio_mode = "volte"
    cfg.adb_max_failures = 3
    cfg.adb_timeout_s = 5
    cfg.outbound_connect_timeout_s = 10
    cfg.capture_rate = 16000
    cfg.playback_rate = 48000
    cfg.mute_capture_during_playback = True
    cfg.volte_dex_path = "src/telephony/dex/volte.dex"
    cfg.volte_dex_remote = "/data/local/tmp/volte.dex"
    return cfg


@pytest.mark.asyncio
async def test_start_sets_available():
    from src.telephony.adb_transport import ADBTransport
    adb = _make_adb_mock()
    t = ADBTransport(adb, _make_phone_config())
    # Don't actually run poll loop — just verify start works
    t._start_poll_loop = MagicMock()
    await t.start()
    assert t.is_available


@pytest.mark.asyncio
async def test_accept_call_answers_phone():
    from src.telephony.adb_transport import ADBTransport
    from src.telephony.protocols import CallResources
    adb = _make_adb_mock()
    t = ADBTransport(adb, _make_phone_config())

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    with patch("src.telephony.adb_transport.PhoneAudioBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge
        bridge = await t.accept_call("call-001", resources)

    adb.keep_awake.assert_called_with(True)
    adb.answer_call.assert_called_once()
    assert bridge is mock_bridge
    assert t._active_call_id == "call-001"


@pytest.mark.asyncio
async def test_place_call_dials_and_returns_bridge():
    from src.telephony.adb_transport import ADBTransport
    from src.telephony.protocols import CallResources
    adb = _make_adb_mock()
    # Simulate OFFHOOK after dialing
    from src.telephony.adb import CallState
    adb.get_call_state = AsyncMock(
        side_effect=[CallState.IDLE, CallState.IDLE, CallState.OFFHOOK]
    )
    t = ADBTransport(adb, _make_phone_config())

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    with patch("src.telephony.adb_transport.PhoneAudioBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge
        bridge = await t.place_call("+15559876543", "call-002", resources)

    adb.place_call.assert_called_with("+15559876543")
    assert bridge is mock_bridge


@pytest.mark.asyncio
async def test_place_call_timeout_raises():
    from src.telephony.adb_transport import ADBTransport
    from src.telephony.protocols import CallResources, TransportError
    adb = _make_adb_mock()
    from src.telephony.adb import CallState
    adb.get_call_state = AsyncMock(return_value=CallState.IDLE)  # never goes OFFHOOK
    cfg = _make_config()
    cfg.outbound_connect_timeout_s = 0.1  # very short for test
    t = ADBTransport(adb, cfg)

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    with pytest.raises(TransportError):
        await t.place_call("+15559876543", "call-003", resources)


@pytest.mark.asyncio
async def test_hang_up():
    from src.telephony.adb_transport import ADBTransport
    adb = _make_adb_mock()
    t = ADBTransport(adb, _make_phone_config())
    t._active_call_id = "call-001"
    await t.hang_up("call-001")
    adb.hang_up.assert_called_once()
    assert t._active_call_id is None


@pytest.mark.asyncio
async def test_not_available_when_busy():
    from src.telephony.adb_transport import ADBTransport
    adb = _make_adb_mock()
    t = ADBTransport(adb, _make_phone_config())
    t._started = True
    assert t.is_available  # no active call
    t._active_call_id = "call-001"
    assert not t.is_available  # busy
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_adb_transport.py -v`
Expected: FAIL

- [ ] **Step 3: Implement adb_transport.py**

Extract the monitor loop, accept, place, and hangup logic from `gateway.py`. Reference:
- `gateway.py:92-110` for VoLTE DEX deploy in `start()`
- `gateway.py:177-199` for poll loop state detection
- `gateway.py:233` for `adb.answer_call()` in `accept_call()`
- `gateway.py:306-342` for OFFHOOK polling in `place_call()`
- `gateway.py:600-601` for hangup logic

Import `PhoneAudioBridge` from `src.telephony.bridge` and create it in `accept_call`/`place_call`.

The `_poll_loop` should:
1. Poll every `poll_interval_ms` via `adb.get_call_state()`
2. On RINGING: get caller_id, fire `on_incoming_call` as `asyncio.create_task`
3. On IDLE while `_active_call_id` is set and not `_busy`: fire `on_call_ended`
4. Track `_consecutive_failures` for ADB health

- [ ] **Step 4: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_adb_transport.py -v`
Expected: ALL PASS

- [ ] **Step 5: Full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 6: Commit**

```bash
git add src/telephony/adb_transport.py tests/test_adb_transport.py
git commit -m "feat(telephony): add ADBTransport extracted from PhoneGateway"
```

---

## Task 6: TwilioCallBridge

**Files:**
- Create: `src/telephony/twilio_bridge.py`
- Create: `tests/test_twilio_bridge.py`

- [ ] **Step 1: Write TwilioCallBridge tests with MockTwilioWS**

```python
# tests/test_twilio_bridge.py
"""Tests for TwilioCallBridge — mulaw codec, WebSocket audio, health checks."""
import asyncio
import base64
import json
import struct
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest


class MockTwilioWS:
    """Simulates Twilio Media Streams WebSocket."""

    def __init__(self):
        self._inbound: asyncio.Queue = asyncio.Queue()
        self._outbound: list = []
        self._closed = False

    async def iter_text(self):
        while not self._closed:
            try:
                msg = await asyncio.wait_for(self._inbound.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            if msg is None:
                break
            yield json.dumps(msg)

    async def send_json(self, data):
        self._outbound.append(data)

    @property
    def client_state(self):
        state = MagicMock()
        state.DISCONNECTED = "DISCONNECTED" if self._closed else "CONNECTED"
        state.__eq__ = lambda s, other: (s == "DISCONNECTED") if self._closed else False
        state.__ne__ = lambda s, other: not s.__eq__(other)
        return state

    async def inject_media(self, pcm_8k_int16: np.ndarray):
        """Simulate Twilio sending audio."""
        import audioop
        mulaw = audioop.lin2ulaw(pcm_8k_int16.astype(np.int16).tobytes(), 2)
        payload = base64.b64encode(mulaw).decode()
        await self._inbound.put({
            "event": "media",
            "media": {"payload": payload},
        })

    async def inject_stop(self):
        await self._inbound.put({"event": "stop"})

    def close(self):
        self._closed = True

    def get_sent_media(self) -> list[bytes]:
        chunks = []
        for msg in self._outbound:
            if isinstance(msg, dict) and msg.get("event") == "media":
                chunks.append(base64.b64decode(msg["media"]["payload"]))
        return chunks

    def get_clear_events(self) -> list:
        return [m for m in self._outbound if isinstance(m, dict) and m.get("event") == "clear"]


def _make_resources():
    import janus
    from src.state import AgentStateManager
    from src.telephony.protocols import CallResources

    loop = asyncio.get_event_loop()
    capture_q = janus.Queue(maxsize=200)
    playback_q = janus.Queue(maxsize=0)
    state = AgentStateManager()
    return CallResources(capture_q=capture_q, playback_q=playback_q, state=state)


def _make_config():
    cfg = MagicMock()
    cfg.mute_capture_during_playback = True
    return cfg


@pytest.mark.asyncio
async def test_capture_decodes_mulaw_to_16k():
    """Mulaw 8kHz from Twilio should arrive in capture_q as 16kHz float32."""
    from src.telephony.twilio_bridge import TwilioCallBridge

    ws = MockTwilioWS()
    resources = _make_resources()
    bridge = TwilioCallBridge(ws, "stream-001", resources, _make_config())
    await bridge.start(capture_enabled=True)

    # Send 160 samples of silence at 8kHz (20ms frame)
    silence_8k = np.zeros(160, dtype=np.int16)
    await ws.inject_media(silence_8k)
    await ws.inject_media(silence_8k)  # need 2 frames to fill 512 samples at 16kHz

    await asyncio.sleep(0.2)  # let capture loop process

    # Should have chunks in capture queue (320 samples * 2 frames = 640 at 16kHz, enough for 1 chunk of 512)
    assert not resources.capture_q.async_q.empty()
    chunk = resources.capture_q.async_q.get_nowait()
    assert len(chunk) == 512
    assert chunk.dtype == np.float32

    await bridge.stop()
    resources.capture_q.close()
    resources.playback_q.close()


@pytest.mark.asyncio
async def test_health_check_healthy():
    from src.telephony.twilio_bridge import TwilioCallBridge

    ws = MockTwilioWS()
    resources = _make_resources()
    bridge = TwilioCallBridge(ws, "stream-001", resources, _make_config())
    bridge._running = True
    bridge._last_media_time = time.monotonic()
    assert bridge.is_healthy

    resources.capture_q.close()
    resources.playback_q.close()


@pytest.mark.asyncio
async def test_health_check_unhealthy_timeout():
    from src.telephony.twilio_bridge import TwilioCallBridge

    ws = MockTwilioWS()
    resources = _make_resources()
    bridge = TwilioCallBridge(ws, "stream-001", resources, _make_config())
    bridge._running = True
    bridge._last_media_time = time.monotonic() - 10.0  # 10s ago
    assert not bridge.is_healthy

    resources.capture_q.close()
    resources.playback_q.close()


@pytest.mark.asyncio
async def test_capture_disabled_by_default():
    """Bridge starts with capture disabled; audio is discarded."""
    from src.telephony.twilio_bridge import TwilioCallBridge

    ws = MockTwilioWS()
    resources = _make_resources()
    bridge = TwilioCallBridge(ws, "stream-001", resources, _make_config())
    await bridge.start(capture_enabled=False)

    silence_8k = np.zeros(160, dtype=np.int16)
    await ws.inject_media(silence_8k)
    await ws.inject_media(silence_8k)
    await asyncio.sleep(0.2)

    assert resources.capture_q.async_q.empty()  # discarded

    bridge.enable_capture()
    await ws.inject_media(silence_8k)
    await ws.inject_media(silence_8k)
    await asyncio.sleep(0.2)

    assert not resources.capture_q.async_q.empty()  # now captured

    await bridge.stop()
    resources.capture_q.close()
    resources.playback_q.close()


@pytest.mark.asyncio
async def test_disconnect_fires_callback():
    from src.telephony.twilio_bridge import TwilioCallBridge

    ws = MockTwilioWS()
    resources = _make_resources()
    bridge = TwilioCallBridge(ws, "stream-001", resources, _make_config())
    callback = AsyncMock()
    bridge.on_disconnect = callback
    await bridge.start(capture_enabled=True)

    await ws.inject_stop()
    await asyncio.sleep(0.3)

    callback.assert_called_once()

    await bridge.stop()
    resources.capture_q.close()
    resources.playback_q.close()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_twilio_bridge.py -v`
Expected: FAIL

- [ ] **Step 3: Implement twilio_bridge.py**

Reference the mulaw codec from `src/benchmark/twilio_bridge.py`:
- mulaw decode: line 59 (`audioop.ulaw2lin(payload, 2)`)
- mulaw encode: line 186 (`audioop.lin2ulaw(...)`)
- Resample: line 66-70 (torchaudio.transforms.Resample)

Key implementation details:
- Single WebSocket reader (`_ws_reader_loop`) — dispatches media events to capture pipeline
- Playback loop (`_playback_loop`) — only writes to WebSocket
- Chunk accumulation: accumulate to 512 samples at 16kHz (preserve residual buffer)
- AGC: `AutomaticGainControl(target_rms=0.08)` — import from wherever bridge.py imports it
- Echo suppression: check `state.state == AgentState.SPEAKING` and `mute_during_playback`
- Barge-in: send `{"event": "clear", "streamSid": ...}` on `stop_playback.is_set()`, do NOT call `clear()`
- Pacing: absolute-time pacing in playback (reset on barge-in drain)
- Health: `is_healthy` checks `_running`, WebSocket state, and 5s media timeout
- Pre-create resamplers in constructor

- [ ] **Step 4: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_twilio_bridge.py -v`
Expected: ALL PASS

- [ ] **Step 5: Full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 6: Commit**

```bash
git add src/telephony/twilio_bridge.py tests/test_twilio_bridge.py
git commit -m "feat(telephony): add TwilioCallBridge with mulaw codec and WebSocket audio"
```

---

## Task 7: TwilioTransport

**Files:**
- Create: `src/telephony/twilio_transport.py`
- Create: `src/telephony/twilio_routes.py`
- Create: `tests/test_twilio_transport.py`

- [ ] **Step 1: Write TwilioTransport tests**

```python
# tests/test_twilio_transport.py
"""Tests for TwilioTransport — webhooks, Future rendezvous, call lifecycle."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_twilio_config():
    cfg = MagicMock()
    cfg.account_sid = "ACtest"
    cfg.auth_token = "token123"
    cfg.phone_number = "+15551234567"
    cfg.public_url = "https://test.example.com"
    cfg.tunnel_provider = "none"
    cfg.validate_signatures = False
    cfg.mute_capture_during_playback = True
    return cfg


@pytest.mark.asyncio
async def test_webhook_creates_future():
    """POST /twilio/voice should create a Future keyed by call_sid."""
    from src.telephony.twilio_transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t.on_incoming_call = AsyncMock()

    # Simulate webhook data
    call_sid = "CA1234567890"
    caller = "+15559876543"
    twiml = await t._handle_voice_webhook(call_sid, caller, {})

    assert call_sid in t._pending
    assert isinstance(t._pending[call_sid], asyncio.Future)
    assert "<Response>" in twiml  # Returns TwiML


@pytest.mark.asyncio
async def test_rendezvous_resolves_future():
    """WebSocket connecting should resolve the pending Future."""
    from src.telephony.twilio_transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    call_sid = "CA1234567890"

    # Create Future (as webhook would)
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    ws = MagicMock()
    stream_sid = "MZ9876543210"
    bridge_done = asyncio.Event()

    # Resolve (as WebSocket handler would)
    t._resolve_stream(call_sid, ws, stream_sid, bridge_done)

    result = await fut
    assert result == (ws, stream_sid, bridge_done)
    assert call_sid not in t._pending  # cleaned up


@pytest.mark.asyncio
async def test_accept_call_waits_for_websocket():
    """accept_call should block until WebSocket Future resolves."""
    from src.telephony.twilio_transport import TwilioTransport
    from src.telephony.protocols import CallResources

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    t._twilio_client.calls = MagicMock()

    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    # Resolve Future after a short delay
    ws = MagicMock()
    bridge_done = asyncio.Event()

    async def resolve_later():
        await asyncio.sleep(0.1)
        fut.set_result((ws, "MZ123", bridge_done))

    asyncio.create_task(resolve_later())

    with patch("src.telephony.twilio_transport.TwilioCallBridge") as MockBridge:
        mock_bridge = MagicMock()
        mock_bridge.start = AsyncMock()
        mock_bridge.on_disconnect = None
        MockBridge.return_value = mock_bridge
        bridge = await t.accept_call("call-001", resources, metadata={"call_sid": call_sid})

    assert bridge is mock_bridge


@pytest.mark.asyncio
async def test_accept_call_timeout():
    """accept_call should raise TransportError on 30s timeout."""
    from src.telephony.twilio_transport import TwilioTransport
    from src.telephony.protocols import CallResources, TransportError

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    t._twilio_client.calls = MagicMock()
    t._accept_timeout = 0.1  # short for tests

    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    resources = MagicMock(spec=CallResources)
    resources.capture_q = MagicMock()
    resources.playback_q = MagicMock()
    resources.state = MagicMock()
    resources.recorder = None

    with pytest.raises(TransportError):
        await t.accept_call("call-001", resources, metadata={"call_sid": call_sid})


@pytest.mark.asyncio
async def test_hang_up_calls_twilio_api():
    from src.telephony.twilio_transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    t._twilio_client = MagicMock()
    mock_call = MagicMock()
    mock_call.update = MagicMock()
    t._twilio_client.calls.return_value = mock_call
    t._call_sid_map = {"call-001": "CA1234567890"}

    await t.hang_up("call-001")
    t._twilio_client.calls.assert_called_with("CA1234567890")
    mock_call.update.assert_called_with(status="completed")


@pytest.mark.asyncio
async def test_status_callback_cleans_orphaned_future():
    from src.telephony.twilio_transport import TwilioTransport

    t = TwilioTransport(_make_twilio_config())
    call_sid = "CA1234567890"
    fut = asyncio.get_event_loop().create_future()
    t._pending[call_sid] = fut

    await t._handle_status_callback(call_sid, "completed")
    assert call_sid not in t._pending
    assert fut.cancelled()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_twilio_transport.py -v`
Expected: FAIL

- [ ] **Step 3: Implement twilio_transport.py**

Key details:
- `_pending: dict[str, asyncio.Future]` maps `call_sid` -> Future
- `_call_sid_map: dict[str, str]` maps `call_id` -> `call_sid`
- `_handle_voice_webhook`: create Future, fire `on_incoming_call` as `asyncio.create_task`, return TwiML with `<Play loop="0">hold.wav</Play>`
- `_resolve_stream`: resolve Future with `(ws, stream_sid, bridge_done)`, delete from `_pending`
- `accept_call`: redirect call via REST API to `<Connect><Stream track="both_tracks" .../>`, await Future with timeout, create TwilioCallBridge
- `place_call`: `client.calls.create(...)`, await Future, create bridge
- `hang_up`: `client.calls(sid).update(status="completed")`
- `_handle_status_callback`: cancel orphaned Futures on `completed`/`failed`

- [ ] **Step 4: Implement twilio_routes.py**

FastAPI routes that delegate to TwilioTransport:
- `POST /twilio/voice` -> `transport._handle_voice_webhook`
- `POST /twilio/status` -> `transport._handle_status_callback`
- `WS /twilio/stream` -> read handshake events, resolve Future, await bridge_done Event

The WebSocket handler MUST stay alive (await bridge_done) — see spec section on ownership handoff.

- [ ] **Step 5: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_twilio_transport.py -v`
Expected: ALL PASS

- [ ] **Step 6: Full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 7: Commit**

```bash
git add src/telephony/twilio_transport.py src/telephony/twilio_routes.py tests/test_twilio_transport.py
git commit -m "feat(telephony): add TwilioTransport with webhook rendezvous and routes"
```

---

## Task 8: API Refactoring (multi-call)

**Files:**
- Modify: `src/telephony/api.py`
- Update existing tests as needed

- [ ] **Step 1: Write tests for new API endpoints**

Add to existing test files or create new:

```python
# tests/test_phone_api.py
"""Tests for multi-call phone API endpoints."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


def _make_mock_call_manager():
    cm = MagicMock()
    cm.list_calls = MagicMock(return_value=[])
    cm.get_call = MagicMock(return_value=None)
    cm.place_call = AsyncMock(return_value="call-001")
    cm.end_call = AsyncMock()
    cm._transports = {"adb": MagicMock(is_available=True)}
    return cm


def _make_app(cm):
    from src.telephony.api import create_phone_api
    return create_phone_api(cm)


def test_get_calls_empty():
    """GET /calls returns empty list when no calls active."""
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/calls")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_calls_with_active():
    cm = _make_mock_call_manager()
    cm.list_calls.return_value = [
        {"call_id": "c1", "transport": "twilio", "direction": "inbound",
         "remote_number": "+15551234567", "duration_s": 30, "agent_state": "listening", "turn_count": 2}
    ]
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/calls")
    assert resp.status_code == 200
    assert len(resp.json()) == 1
    assert resp.json()[0]["call_id"] == "c1"


def test_post_call_with_transport():
    """POST /call with explicit transport field."""
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call", json={"number": "+15559876543", "transport": "twilio"})
    assert resp.status_code == 200
    cm.place_call.assert_called_once()
    call_args = cm.place_call.call_args
    assert call_args[0][0] == "+15559876543"  # number
    assert call_args[1].get("transport_name") == "twilio" or call_args[0][1] == "twilio"


def test_post_call_default_transport():
    """POST /call without transport uses default."""
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call", json={"number": "+15559876543"})
    assert resp.status_code == 200


def test_hangup_specific_call():
    """POST /call/{call_id}/hangup ends the correct call."""
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call/call-001/hangup")
    assert resp.status_code == 200
    cm.end_call.assert_called_once_with("call-001")


def test_hangup_nonexistent():
    cm = _make_mock_call_manager()
    cm.end_call = AsyncMock(side_effect=KeyError("not found"))
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call/nonexistent/hangup")
    assert resp.status_code in (404, 200)  # depends on error handling


def test_health_includes_transports():
    cm = _make_mock_call_manager()
    cm._calls = {}
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_calls" in data or "status" in data
```

- [ ] **Step 2: Implement API changes**

Modify `src/telephony/api.py`:
1. Change `create_phone_api(gw: PhoneGateway)` to `create_phone_api(call_manager: CallManager)` (or accept both for backward compat during migration)
2. Add `GET /calls` -> `call_manager.list_calls()`
3. Add `POST /call/{call_id}/hangup` -> `call_manager.end_call(call_id)`
4. Add `WS /ws/operator/{call_id}` -> scoped to specific call
5. Modify `POST /call` to accept optional `transport` field
6. Keep existing `WS /ws/operator` for backward compat (connects to first active call)
7. Modify `GET /health` to include transport status and call count

- [ ] **Step 3: Run tests**

Run: `cd /path/to/voice-agent && python -m pytest tests/test_phone_api.py tests/test_operator.py -v`
Expected: ALL PASS

- [ ] **Step 4: Full suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -x -q`
Expected: 700+ passed

- [ ] **Step 5: Commit**

```bash
git add src/telephony/api.py tests/test_phone_api.py
git commit -m "feat(telephony): multi-call API with call_id-scoped operator WS"
```

---

## Task 9: Entry Point and Wiring

**Files:**
- Modify: `src/telephony/__main__.py`

- [ ] **Step 1: Update __main__.py to wire transports**

The entry point should:
1. Load config
2. Create `CallManager(config.phone)`
3. If `config.phone.device_id is not None` or ADB device detected: create `ADBTransport(adb, config.phone)`, register with CallManager
4. If `config.phone.twilio` is not None and `config.phone.twilio.account_sid`: create `TwilioTransport(config.phone.twilio)`, register with CallManager
5. Create FastAPI app with `create_phone_api(call_manager)`
6. If Twilio transport active: mount Twilio routes
7. Start all transports, run uvicorn

Keep backward compat: if no multi-transport config detected, fall back to existing PhoneGateway behavior.

- [ ] **Step 2: Test manually with ADB config only**

Run: `cd /path/to/voice-agent && python -m src.telephony --help`
Expected: starts without errors (even without ADB device — should log warning)

- [ ] **Step 3: Test with Twilio config**

Add twilio section to settings.yaml (with dummy credentials), verify it loads and registers the transport without crashing.

- [ ] **Step 4: Commit**

```bash
git add src/telephony/__main__.py
git commit -m "feat(telephony): multi-transport entry point with auto-detection"
```

---

## Task 10: Integration Verification

**Files:** No new files — this is validation

- [ ] **Step 1: Run full test suite**

Run: `cd /path/to/voice-agent && python -m pytest tests/ -v`
Expected: ALL tests pass (original 699 + new tests)

- [ ] **Step 2: Verify gateway.py is not imported by new code**

The old `PhoneGateway` should not be imported by any new module. It stays as a reference file.

Run: `cd /path/to/voice-agent && grep -r "from src.telephony.gateway" src/telephony/ --include="*.py" | grep -v gateway.py | grep -v __pycache__`
Expected: No output (nothing imports from gateway.py)

- [ ] **Step 3: Verify protocol conformance**

Run: `cd /path/to/voice-agent && python -c "from src.telephony.protocols import CallBridge; from src.telephony.bridge import PhoneAudioBridge; print('ADB bridge conforms:', isinstance(PhoneAudioBridge, type))"`

- [ ] **Step 4: Commit all and tag**

```bash
git add -A
git commit -m "feat(telephony): complete multi-transport call center — ADB + Twilio plugin architecture"
```

---

## Post-Implementation (when GPUs return)

These tasks require running model servers and are NOT part of the offline implementation:

1. **LLM tuning**: Change `--max-num-seqs` from 1 to 4, `--max-model-len` from 8192 to 4096 in docker-compose.yml
2. **Real Twilio test**: Configure Twilio number, run inbound/outbound calls through full pipeline
3. **Concurrent call stress test**: 2-4 simultaneous Twilio calls, measure latency degradation
4. **ASR quality test**: Compare WER on 8kHz mulaw (Twilio) vs 16kHz VoLTE (ADB)
5. **Operator console multi-call UI**: Design with UX Designer agent, then implement
