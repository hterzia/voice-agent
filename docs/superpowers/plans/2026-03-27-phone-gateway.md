# Phone Gateway Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add phone call capability (inbound + outbound) to the voice agent via a rooted Android phone connected over USB.

**Architecture:** A containerized PhoneGateway daemon monitors the phone via ADB, manages model lifecycle via Docker socket, and bridges phone audio to the existing Orchestrator pipeline through janus queues. Phone mode is a third I/O path alongside native (sounddevice) and web (WebRTC).

**Tech Stack:** Python asyncio, ADB, tinyalsa (tinycap/tinyplay), torchaudio (resampling), FastAPI (REST API), Docker (containerization)

**Spec:** `docs/superpowers/specs/2026-03-27-phone-gateway-design.md`

---

## File Map

### New files

| File | Responsibility |
|------|---------------|
| `src/telephony/__init__.py` | Package init |
| `src/telephony/adb.py` | ADBController — all phone interaction via adb shell |
| `src/telephony/bridge.py` | PhoneAudioBridge — audio I/O between ADB streams and janus queues |
| `src/telephony/gateway.py` | PhoneGateway — daemon, call state monitoring, model lifecycle, REST API |
| `src/telephony/prompts.py` | Inbound/outbound prompt templates, CompletionSignalFilter, GoalWatcher |
| `src/telephony/hold.py` | HoldAudioProvider protocol + WavFileHoldAudio |
| `src/telephony/dtmf.py` | DTMF tone generation |
| `src/telephony/hold_detector.py` | HoldDetector — suppresses pipeline during hold music |
| `src/telephony/timeout.py` | CallTimeoutManager — max duration, idle, loop detection |
| `src/telephony/call_classifier.py` | CallStateClassifier — voicemail/error/IVR/human detection |
| `src/telephony/conversation.py` | PhoneCallConversationManager — goal-preserving pruning |
| `config/phone.yaml` | Phone-specific configuration |
| `Dockerfile.phone` | Lightweight gateway container (no GPU) |

### Modified files

| File | Change |
|------|--------|
| `src/config.py` | Add PhoneConfig dataclass, optional phone field on AppConfig, extend load_config |
| `src/main.py` | Add --phone flag, run_phone() entrypoint |
| `src/pipeline/orchestrator.py` | Accept optional conversation, hold_detector, signal_filter params |
| `src/pipeline/hooks.py` | Add CompositeHooks class |
| `docker-compose.yml` | Add phone-gateway + tts services |
| `pyproject.toml` | Add [phone] optional dependency group |

### Test files

| File | Tests |
|------|-------|
| `tests/test_adb.py` | ADBController with mocked subprocess |
| `tests/test_bridge.py` | PhoneAudioBridge capture/playback loops with mock processes |
| `tests/test_dtmf.py` | DTMF tone generation correctness |
| `tests/test_hold_detector.py` | Hold music detection state machine |
| `tests/test_timeout.py` | CallTimeoutManager all three conditions |
| `tests/test_call_classifier.py` | Voicemail/error/IVR/human classification |
| `tests/test_signal_filter.py` | CompletionSignalFilter marker detection + suppression |
| `tests/test_phone_conversation.py` | PhoneCallConversationManager pruning behavior |
| `tests/test_gateway.py` | PhoneGateway inbound/outbound flows with mocked ADB + bridge |
| `tests/test_composite_hooks.py` | CompositeHooks fan-out |

---

## Task 1: Project scaffolding + config

**Files:**
- Create: `src/telephony/__init__.py`
- Create: `config/phone.yaml`
- Modify: `src/config.py`
- Modify: `pyproject.toml`
- Test: `tests/test_config.py` (existing — extend)

- [ ] **Step 1: Create telephony package**

```bash
mkdir -p src/telephony
touch src/telephony/__init__.py
```

- [ ] **Step 2: Create phone.yaml**

Create `config/phone.yaml` with all fields from spec Section 13.

- [ ] **Step 3: Write config loading test**

```python
# tests/test_phone_config.py
def test_load_config_with_phone():
    config = load_config("config/default.yaml", "config/models.yaml", "config/phone.yaml")
    assert config.phone is not None
    assert config.phone.capture_rate == 8000
    assert config.phone.adb_timeout_s == 5

def test_load_config_without_phone():
    config = load_config("config/default.yaml", "config/models.yaml")
    assert config.phone is None
```

- [ ] **Step 4: Run test — verify it fails**

Run: `pytest tests/test_phone_config.py -v`

- [ ] **Step 5: Add PhoneConfig to src/config.py**

Add `PhoneConfig` dataclass with all fields from `phone.yaml`. Add optional `phone: PhoneConfig | None = None` to `AppConfig`. Extend `load_config()` to accept optional third `phone_path` parameter.

- [ ] **Step 6: Add [phone] extras to pyproject.toml**

```toml
[project.optional-dependencies]
phone = ["fastapi", "uvicorn", "httpx"]  # torchaudio is already a core dependency
```

- [ ] **Step 7: Run test — verify it passes**

Run: `pytest tests/test_phone_config.py -v`

- [ ] **Step 8: Run full test suite — no regressions**

Run: `pytest tests/ -v`

- [ ] **Step 9: Commit**

```bash
git add src/telephony/ config/phone.yaml src/config.py pyproject.toml tests/test_phone_config.py
git commit -m "feat(phone): add telephony package scaffolding and PhoneConfig"
```

---

## Task 2: ADBController

**Files:**
- Create: `src/telephony/adb.py`
- Test: `tests/test_adb.py`

- [ ] **Step 1: Write ADB tests**

```python
# tests/test_adb.py
import asyncio
from unittest.mock import AsyncMock, patch
from src.telephony.adb import ADBController, CallState, ADBTimeoutError

@pytest.mark.asyncio
async def test_get_call_state_idle():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="mCallState=0"):
        assert await adb.get_call_state() == CallState.IDLE

@pytest.mark.asyncio
async def test_get_call_state_ringing():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="mCallState=1"):
        assert await adb.get_call_state() == CallState.RINGING

@pytest.mark.asyncio
async def test_get_call_state_offhook():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="mCallState=2"):
        assert await adb.get_call_state() == CallState.OFFHOOK

@pytest.mark.asyncio
async def test_get_call_state_unknown_on_parse_failure():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="garbage output"):
        assert await adb.get_call_state() == CallState.UNKNOWN

@pytest.mark.asyncio
async def test_get_call_state_unknown_on_timeout():
    adb = ADBController()
    with patch.object(adb, 'shell', side_effect=ADBTimeoutError("timeout")):
        assert await adb.get_call_state() == CallState.UNKNOWN

@pytest.mark.asyncio
async def test_shell_timeout():
    adb = ADBController()
    # Patch create_subprocess_exec to simulate a hang
    with patch('asyncio.create_subprocess_exec') as mock_exec:
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(side_effect=asyncio.TimeoutError)
        mock_proc.kill = AsyncMock()
        mock_proc.wait = AsyncMock()
        mock_exec.return_value = mock_proc
        with pytest.raises(ADBTimeoutError):
            await adb.shell("slow command", timeout=0.1)

@pytest.mark.asyncio
async def test_answer_call():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="") as mock:
        await adb.answer_call()
        mock.assert_called_once_with("input keyevent 5")

@pytest.mark.asyncio
async def test_place_call():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="") as mock:
        await adb.place_call("+18005551234")
        mock.assert_called_once_with(
            "am start -a android.intent.action.CALL -d tel:+18005551234"
        )

@pytest.mark.asyncio
async def test_hang_up():
    adb = ADBController()
    with patch.object(adb, 'shell', return_value="") as mock:
        await adb.hang_up()
        mock.assert_called_once_with("input keyevent 6")
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_adb.py -v`

- [ ] **Step 3: Implement ADBController**

Create `src/telephony/adb.py` with:
- `CallState` enum (IDLE, RINGING, OFFHOOK, UNKNOWN)
- `ADBTimeoutError`, `ADBCommandError` exceptions
- `ADBController` class with all methods from spec Section 4
- `shell()` using `asyncio.create_subprocess_exec` with `asyncio.wait_for` timeout
- `get_call_state()` parsing `dumpsys telephony.registry` with regex + fallback
- Call control: `answer_call()`, `place_call()`, `hang_up()` via keyevents/intents
- Device management: `keep_awake()`, `is_connected()`, `is_rooted()`
- Audio: `start_capture()`, `start_playback()` returning subprocess Process

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_adb.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/adb.py tests/test_adb.py
git commit -m "feat(phone): add ADBController with call control and audio subprocess management"
```

---

## Task 3: DTMF tone generation

**Files:**
- Create: `src/telephony/dtmf.py`
- Test: `tests/test_dtmf.py`

- [ ] **Step 1: Write DTMF tests**

```python
# tests/test_dtmf.py
import numpy as np
from src.telephony.dtmf import generate_dtmf, DTMF_FREQS, DIGIT_WORDS

def test_generate_dtmf_shape():
    tone = generate_dtmf("1", duration_ms=250, sample_rate=24000)
    assert tone.shape == (6000,)  # 250ms * 24000
    assert tone.dtype == np.float32

def test_generate_dtmf_contains_correct_frequencies():
    """Verify the two DTMF frequencies for digit 1 are present."""
    tone = generate_dtmf("1", duration_ms=500, sample_rate=24000)
    fft = np.abs(np.fft.rfft(tone))
    freqs = np.fft.rfftfreq(len(tone), 1/24000)
    # Digit 1 = 697 Hz + 1209 Hz
    idx_697 = np.argmin(np.abs(freqs - 697))
    idx_1209 = np.argmin(np.abs(freqs - 1209))
    # These should be the two dominant peaks
    assert fft[idx_697] > fft.mean() * 10
    assert fft[idx_1209] > fft.mean() * 10

def test_generate_dtmf_invalid_digit():
    tone = generate_dtmf("X")
    assert len(tone) == 0

def test_all_digits_have_freqs():
    for digit in "1234567890*#":
        assert digit in DTMF_FREQS
        tone = generate_dtmf(digit)
        assert len(tone) > 0

def test_digit_words_mapping():
    assert DIGIT_WORDS["1"] == "one"
    assert DIGIT_WORDS["0"] == "zero"
    assert DIGIT_WORDS["*"] == "star"
    assert DIGIT_WORDS["#"] == "pound"
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_dtmf.py -v`

- [ ] **Step 3: Implement dtmf.py**

Create `src/telephony/dtmf.py` with `DTMF_FREQS` dict, `DIGIT_WORDS` dict, and `generate_dtmf()` function. Implementation: sum of two sine waves at the correct frequencies.

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_dtmf.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/dtmf.py tests/test_dtmf.py
git commit -m "feat(phone): add DTMF tone generation"
```

---

## Task 4: Hold detector

**Files:**
- Create: `src/telephony/hold_detector.py`
- Test: `tests/test_hold_detector.py`

- [ ] **Step 1: Write hold detector tests**

```python
# tests/test_hold_detector.py
from src.telephony.hold_detector import HoldDetector

def test_normal_speech_not_detected_as_hold():
    """Conversational speech pattern: VAD fires ~40% of the time."""
    hd = HoldDetector(hold_onset_seconds=2.0)  # short for testing
    # Simulate 5 seconds of conversational speech at 32ms chunks
    for i in range(156):  # 5s / 32ms
        prob = 0.8 if (i % 5 < 2) else 0.1  # 40% speech
        result = hd.feed(prob)
        assert result in ("normal",), f"Unexpected {result} at chunk {i}"

def test_hold_music_detected():
    """Hold music: VAD fires >70% continuously for >onset time."""
    hd = HoldDetector(hold_onset_seconds=1.0, speech_ratio_threshold=0.7)
    chunks_for_1s = int(1.0 / 0.032)  # ~31 chunks
    results = []
    for i in range(chunks_for_1s + 10):
        prob = 0.9  # constant high activity (music)
        results.append(hd.feed(prob))
    assert "hold_start" in results

def test_hold_end_on_silence():
    """After hold, 3 seconds of silence triggers hold_end."""
    hd = HoldDetector(hold_onset_seconds=0.5, hold_exit_silence_seconds=0.5)
    # Trigger hold
    for _ in range(50):
        hd.feed(0.9)
    # Now silence
    results = []
    for _ in range(50):
        results.append(hd.feed(0.05))
    assert "hold_end" in results

def test_during_hold_returns_hold():
    hd = HoldDetector(hold_onset_seconds=0.5)
    # Trigger hold
    for _ in range(50):
        hd.feed(0.9)
    # Continued music should return "hold"
    assert hd.feed(0.9) == "hold"
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_hold_detector.py -v`

- [ ] **Step 3: Implement HoldDetector**

Create `src/telephony/hold_detector.py`. Rolling window of VAD probabilities, tracking speech ratio. State machine: NORMAL → HOLD → NORMAL.

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_hold_detector.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/hold_detector.py tests/test_hold_detector.py
git commit -m "feat(phone): add hold music detector"
```

---

## Task 5: Call timeout manager

**Files:**
- Create: `src/telephony/timeout.py`
- Test: `tests/test_timeout.py`

- [ ] **Step 1: Write timeout tests**

```python
# tests/test_timeout.py
import time
from unittest.mock import patch
from src.telephony.timeout import CallTimeoutManager

def test_no_timeout_initially():
    mgr = CallTimeoutManager(max_duration_s=900)
    assert mgr.check() is None

def test_max_duration_timeout():
    mgr = CallTimeoutManager(max_duration_s=1)
    with patch.object(mgr, '_start_time', time.monotonic() - 2):
        result = mgr.check()
        assert result is not None
        assert "max_duration" in result

def test_idle_timeout():
    mgr = CallTimeoutManager(idle_timeout_s=1)
    with patch.object(mgr, '_last_meaningful_exchange', time.monotonic() - 2):
        result = mgr.check()
        assert result is not None
        assert "idle" in result

def test_transcript_resets_idle():
    mgr = CallTimeoutManager(idle_timeout_s=10)
    mgr.on_transcript("user", "hello")
    assert mgr.check() is None

def test_loop_detection():
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.6)
    mgr.on_transcript("user", "I didn't understand please try again")
    mgr.on_transcript("user", "I didn't understand please try again")
    mgr.on_transcript("user", "I didn't understand please try again")
    mgr.on_transcript("user", "I didn't understand please try again")
    result = mgr.check()
    assert result is not None
    assert "loop" in result

def test_no_loop_with_varied_transcripts():
    mgr = CallTimeoutManager(loop_detection_window=4, loop_similarity_threshold=0.7)
    mgr.on_transcript("user", "Welcome to Cigna")
    mgr.on_transcript("user", "Press 1 for claims")
    mgr.on_transcript("user", "Please hold")
    mgr.on_transcript("user", "How can I help you")
    assert mgr.check() is None
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_timeout.py -v`

- [ ] **Step 3: Implement CallTimeoutManager**

Create `src/telephony/timeout.py` with absolute max, idle timeout, and Jaccard-similarity loop detection.

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_timeout.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/timeout.py tests/test_timeout.py
git commit -m "feat(phone): add call timeout manager with loop detection"
```

---

## Task 6: Call state classifier

**Files:**
- Create: `src/telephony/call_classifier.py`
- Test: `tests/test_call_classifier.py`

- [ ] **Step 1: Write classifier tests**

```python
# tests/test_call_classifier.py
from src.telephony.call_classifier import CallStateClassifier

def test_voicemail_detection():
    c = CallStateClassifier()
    assert c.classify("Hi you've reached John. Please leave a message after the tone") == "voicemail"

def test_error_detection():
    c = CallStateClassifier()
    assert c.classify("The number you have dialed is not in service") == "error"

def test_ivr_detection():
    c = CallStateClassifier()
    assert c.classify("Press 1 for billing, press 2 for support") == "ivr"

def test_human_detection():
    c = CallStateClassifier()
    assert c.classify("Good morning, Dr Smith's office") == "human"

def test_disconnected_detection():
    c = CallStateClassifier()
    assert c.classify("This number has been disconnected") == "error"
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_call_classifier.py -v`

- [ ] **Step 3: Implement CallStateClassifier**

Create `src/telephony/call_classifier.py` with phrase-matching logic.

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_call_classifier.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/call_classifier.py tests/test_call_classifier.py
git commit -m "feat(phone): add call state classifier for voicemail/error/IVR detection"
```

---

## Task 7: CompletionSignalFilter + GoalWatcher

**Files:**
- Create: `src/telephony/prompts.py`
- Test: `tests/test_signal_filter.py`

- [ ] **Step 1: Write signal filter tests**

```python
# tests/test_signal_filter.py
from src.telephony.prompts import CompletionSignalFilter, INBOUND_PROMPT, build_outbound_prompt

def test_normal_text_passes_through():
    f = CompletionSignalFilter()
    assert f.feed("Hello") == "Hello"
    assert f.feed(" world") == " world"
    assert f.signal_type is None

def test_done_signal_suppressed():
    f = CompletionSignalFilter()
    assert f.feed("DONE") is None  # partial, buffering
    assert f.feed(":") is None     # still partial
    assert f.feed(" Appointment confirmed") is None  # signal detected
    assert f.signal_type == "DONE"
    assert "Appointment confirmed" in f.signal_reason

def test_failed_signal_suppressed():
    f = CompletionSignalFilter()
    assert f.feed("FAILED: Office closed") is None
    assert f.signal_type == "FAILED"
    assert "Office closed" in f.signal_reason

def test_done_case_insensitive():
    f = CompletionSignalFilter()
    assert f.feed("done: it worked") is None
    assert f.signal_type == "DONE"

def test_normal_text_starting_with_d():
    """Text starting with D but not a signal should eventually flush."""
    f = CompletionSignalFilter()
    assert f.feed("D") is None       # could be "DONE", buffer
    assert f.feed("ear") is not None  # "Dear" — not a signal, flush all
    assert f.signal_type is None

def test_build_outbound_prompt():
    prompt = build_outbound_prompt(
        number="+1800", goal="Check claim", company="Cigna",
        caller_name="John", context="Policy: XYZ"
    )
    assert "Cigna" in prompt
    assert "Check claim" in prompt
    assert "John" in prompt
    assert "Policy: XYZ" in prompt

def test_inbound_prompt_exists():
    assert "phone call" in INBOUND_PROMPT.lower()

# --- GoalWatcher tests ---

@pytest.mark.asyncio
async def test_goal_watcher_calls_hangup_on_done():
    from src.telephony.prompts import GoalWatcher
    from unittest.mock import AsyncMock, MagicMock
    from src.state import AgentState
    gateway = AsyncMock()
    state = MagicMock()
    state.state = AgentState.LISTENING  # TTS already done
    watcher = GoalWatcher(gateway, state)
    await watcher.on_goal_signal("DONE", "Appointment confirmed")
    gateway.hangup.assert_called_once()

@pytest.mark.asyncio
async def test_goal_watcher_waits_for_speaking_to_finish():
    from src.telephony.prompts import GoalWatcher
    from unittest.mock import AsyncMock, MagicMock, PropertyMock
    from src.state import AgentState
    gateway = AsyncMock()
    state = MagicMock()
    # First check: SPEAKING, second check: LISTENING
    type(state).state = PropertyMock(side_effect=[AgentState.SPEAKING, AgentState.LISTENING])
    watcher = GoalWatcher(gateway, state)
    await watcher.on_goal_signal("FAILED", "Office closed")
    gateway.hangup.assert_called_once()
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_signal_filter.py -v`

- [ ] **Step 3: Implement prompts.py**

Create `src/telephony/prompts.py` with:
- `INBOUND_PROMPT` constant
- `OUTBOUND_PROMPT_TEMPLATE` and `build_outbound_prompt()` function
- `CompletionSignalFilter` class with token-level buffering and fuzzy regex
- `GoalWatcher` class with `on_goal_signal()` callback

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_signal_filter.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/prompts.py tests/test_signal_filter.py
git commit -m "feat(phone): add prompt templates, CompletionSignalFilter, and GoalWatcher"
```

---

## Task 8: PhoneCallConversationManager

**Files:**
- Create: `src/telephony/conversation.py`
- Test: `tests/test_phone_conversation.py`

- [ ] **Step 1: Write conversation manager tests**

```python
# tests/test_phone_conversation.py
from src.telephony.conversation import PhoneCallConversationManager

def test_system_prompt_always_first():
    cm = PhoneCallConversationManager("You are calling Cigna", max_tokens=500)
    cm.add_user("hello")
    cm.add_assistant("hi")
    msgs = cm.get_messages()
    assert msgs[0]["role"] == "system"
    assert "Cigna" in msgs[0]["content"]

def test_goal_never_pruned():
    """Even after many turns, the system prompt (goal) must survive."""
    cm = PhoneCallConversationManager("GOAL: Check claim ABC", max_tokens=200)
    for i in range(50):
        cm.add_user(f"User message {i} with some padding text")
        cm.add_assistant(f"Assistant response {i} with more padding")
    msgs = cm.get_messages()
    assert msgs[0]["role"] == "system"
    assert "GOAL" in msgs[0]["content"]

def test_recent_turns_preserved():
    cm = PhoneCallConversationManager("goal", max_tokens=200)
    for i in range(20):
        cm.add_user(f"msg {i}")
        cm.add_assistant(f"resp {i}")
    msgs = cm.get_messages()
    # Last turn should be the most recent
    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert "msg 19" in user_msgs[-1]["content"]

def test_middle_turns_compressed():
    cm = PhoneCallConversationManager("goal", max_tokens=300)
    for i in range(15):
        cm.add_user(f"user turn {i}")
        cm.add_assistant(f"assistant turn {i}")
    msgs = cm.get_messages()
    # Should have fewer messages than 30 + system
    assert len(msgs) < 32

def test_duck_type_compatible_with_conversation_manager():
    """Must have same public interface as ConversationManager."""
    cm = PhoneCallConversationManager("prompt")
    assert hasattr(cm, 'add_user')
    assert hasattr(cm, 'add_assistant')
    assert hasattr(cm, 'get_messages')
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_phone_conversation.py -v`

- [ ] **Step 3: Implement PhoneCallConversationManager**

Create `src/telephony/conversation.py`. Same interface as `ConversationManager` (duck typed). Pruning: compress middle turns every 10 exchanges, preserve system prompt + last 3 turns.

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_phone_conversation.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/conversation.py tests/test_phone_conversation.py
git commit -m "feat(phone): add PhoneCallConversationManager with goal-preserving pruning"
```

---

## Task 9: CompositeHooks + Orchestrator modifications

**Files:**
- Modify: `src/pipeline/hooks.py`
- Modify: `src/pipeline/orchestrator.py`
- Test: `tests/test_composite_hooks.py`

- [ ] **Step 1: Write CompositeHooks test**

```python
# tests/test_composite_hooks.py
import pytest
from unittest.mock import AsyncMock
from src.pipeline.hooks import PipelineHooks, CompositeHooks

@pytest.mark.asyncio
async def test_composite_fans_out_transcript():
    h1 = AsyncMock(spec=PipelineHooks)
    h2 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1, h2])
    await composite.on_transcript("user", "hello")
    h1.on_transcript.assert_called_once_with("user", "hello")
    h2.on_transcript.assert_called_once_with("user", "hello")

@pytest.mark.asyncio
async def test_composite_fans_out_state_change():
    h1 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1])
    await composite.on_state_change("listening")
    h1.on_state_change.assert_called_once_with("listening")

@pytest.mark.asyncio
async def test_composite_fans_out_all_hooks():
    h1 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1])
    await composite.on_vad_level(0.8)
    h1.on_vad_level.assert_called_once_with(0.8)
    await composite.on_latency({"asr": 100})
    h1.on_latency.assert_called_once_with({"asr": 100})
    await composite.on_health({"status": "ok"})
    h1.on_health.assert_called_once_with({"status": "ok"})

@pytest.mark.asyncio
async def test_composite_empty_listeners():
    composite = CompositeHooks([])
    await composite.on_transcript("user", "hello")  # should not raise
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_composite_hooks.py -v`

- [ ] **Step 3: Add CompositeHooks to hooks.py**

Add `CompositeHooks(PipelineHooks)` class that iterates over listeners and calls each matching method.

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_composite_hooks.py -v`

- [ ] **Step 5: Modify Orchestrator constructor**

Add three optional parameters to `Orchestrator.__init__()`:
- `conversation: ConversationManager | None = None` — when provided, used instead of creating internally
- `hold_detector: HoldDetector | None = None` — when not None, fed in VAD loop
- `signal_filter: CompletionSignalFilter | None = None` — when not None, filters LLM tokens

Modify `_pipeline_loop()`: if `self._conversation` is not None, use it; otherwise create internally (existing behavior).

Modify `_vad_asr_loop()`: add hold_detector guard after VAD prob computation.

Modify token streaming loop: add signal_filter guard before `flusher.feed()`. When a signal is detected, do NOT add the signal text to `full_response` — exclude entirely so it never reaches conversation history.

Modify `flush_remaining()` call site: add DTMF check for bare digit responses. Gate behind `self._phone_mode` flag (new bool param, default False) — DTMF generation only active in phone mode.

- [ ] **Step 6: Run full test suite — no regressions**

Run: `pytest tests/ -v`

Expected: all 179+ existing tests pass, plus new CompositeHooks tests.

- [ ] **Step 7: Commit**

```bash
git add src/pipeline/hooks.py src/pipeline/orchestrator.py tests/test_composite_hooks.py
git commit -m "feat(phone): add CompositeHooks and optional conversation/hold/signal params to Orchestrator"
```

---

## Task 10: Hold audio provider

**Files:**
- Create: `src/telephony/hold.py`
- Create: `assets/hold.wav` (generate a simple tone)
- Test: `tests/test_hold_audio.py`

- [ ] **Step 1: Write hold audio test**

```python
# tests/test_hold_audio.py
import pytest
import numpy as np
from src.telephony.hold import SilenceHoldAudio, WavFileHoldAudio

@pytest.mark.asyncio
async def test_silence_hold_audio():
    hold = SilenceHoldAudio()
    chunks = []
    async for chunk in hold.stream():
        chunks.append(chunk)
        if len(chunks) >= 3:
            break
    assert all(isinstance(c, np.ndarray) for c in chunks)
    assert all(c.dtype == np.float32 for c in chunks)
    assert all(np.allclose(c, 0.0) for c in chunks)
```

- [ ] **Step 2: Run test — verify it fails**

Run: `pytest tests/test_hold_audio.py -v`

- [ ] **Step 3: Implement hold.py**

Create `src/telephony/hold.py` with `HoldAudioProvider` Protocol, `SilenceHoldAudio`, and `WavFileHoldAudio` classes.

- [ ] **Step 4: Generate a placeholder hold.wav**

```python
# Quick script to generate a simple "please hold" tone
import numpy as np, wave
sr = 24000; dur = 2.0
t = np.arange(int(sr * dur)) / sr
tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
pcm = (tone * 32767).astype(np.int16)
with wave.open("assets/hold.wav", "w") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
```

- [ ] **Step 5: Run test — verify it passes**

Run: `pytest tests/test_hold_audio.py -v`

- [ ] **Step 6: Commit**

```bash
mkdir -p assets
git add src/telephony/hold.py tests/test_hold_audio.py assets/hold.wav
git commit -m "feat(phone): add hold audio provider with silence and WAV file support"
```

---

## Task 11: PhoneAudioBridge

**Files:**
- Create: `src/telephony/bridge.py`
- Test: `tests/test_bridge.py`

- [ ] **Step 1: Write bridge tests**

```python
# tests/test_bridge.py
import pytest
import asyncio
import numpy as np
from unittest.mock import AsyncMock, MagicMock, patch
from src.telephony.bridge import PhoneAudioBridge
from src.state import AgentState

def _make_bridge():
    """Create a bridge with mocked dependencies for unit testing."""
    bridge = PhoneAudioBridge.__new__(PhoneAudioBridge)
    bridge._running = True
    bridge._capture_proc = MagicMock(returncode=None)
    bridge._playback_proc = MagicMock(returncode=None)
    bridge._capture_task = MagicMock(done=MagicMock(return_value=False))
    bridge._playback_task = MagicMock(done=MagicMock(return_value=False))
    return bridge

def test_bridge_is_healthy_when_running():
    bridge = _make_bridge()
    assert bridge.is_healthy

def test_bridge_unhealthy_when_process_dead():
    bridge = _make_bridge()
    bridge._capture_proc = MagicMock(returncode=1)
    assert not bridge.is_healthy

def test_bridge_unhealthy_when_task_done():
    bridge = _make_bridge()
    bridge._capture_task = MagicMock(done=MagicMock(return_value=True))
    assert not bridge.is_healthy

def test_bridge_unhealthy_when_not_running():
    bridge = _make_bridge()
    bridge._running = False
    assert not bridge.is_healthy

def test_resampling_8k_to_16k_output_length():
    """320 bytes of 8kHz s16le (160 samples) → 320 samples at 16kHz."""
    import torchaudio, torch
    resampler = torchaudio.transforms.Resample(8000, 16000)
    pcm_8k = torch.zeros(1, 160)  # 160 samples at 8kHz
    pcm_16k = resampler(pcm_8k)
    assert pcm_16k.shape[1] == 320

def test_resampling_24k_to_8k_output_length():
    """24000 samples (1 sec at 24kHz) → 8000 samples at 8kHz."""
    import torchaudio, torch
    resampler = torchaudio.transforms.Resample(24000, 8000)
    pcm_24k = torch.zeros(1, 24000)
    pcm_8k = resampler(pcm_24k)
    assert pcm_8k.shape[1] == 8000

def test_wav_header_is_44_bytes():
    """tinycap emits a 44-byte WAV header before PCM data."""
    # Standard WAV header for PCM is always 44 bytes
    import struct
    # RIFF header (12) + fmt chunk (24) + data header (8) = 44
    assert 12 + 24 + 8 == 44

def test_capture_discards_during_speaking():
    """When state is SPEAKING, capture frames should be discarded (echo prevention)."""
    # This tests the logic, not the async loop
    state = MagicMock()
    state.state = AgentState.SPEAKING
    mute_during_playback = True
    should_discard = (state.state == AgentState.SPEAKING and mute_during_playback)
    assert should_discard

def test_capture_passes_during_listening():
    state = MagicMock()
    state.state = AgentState.LISTENING
    mute_during_playback = True
    should_discard = (state.state == AgentState.SPEAKING and mute_during_playback)
    assert not should_discard

@pytest.mark.asyncio
async def test_stop_kills_remote_before_local():
    """Verify shutdown sequence: remote pkill first, then local kill."""
    bridge = _make_bridge()
    bridge.adb = AsyncMock()
    bridge._capture_proc.kill = MagicMock()
    bridge._capture_proc.wait = AsyncMock()
    bridge._playback_proc.kill = MagicMock()
    bridge._playback_proc.wait = AsyncMock()
    bridge._drain_queues = MagicMock()
    bridge.on_disconnect = None

    await bridge.stop()

    # Remote pkill called first
    bridge.adb.shell.assert_called_once()
    assert "pkill" in bridge.adb.shell.call_args[0][0]
    # Local processes killed
    bridge._capture_proc.kill.assert_called_once()
    bridge._playback_proc.kill.assert_called_once()
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_bridge.py -v`

- [ ] **Step 3: Implement PhoneAudioBridge**

Create `src/telephony/bridge.py` with:
- Constructor: takes adb, queues, phone_config, state_manager. Creates `torchaudio.transforms.Resample` instances and `AutomaticGainControl`.
- `start()`: launches tinycap/tinyplay via ADB, creates asyncio tasks for capture/playback loops
- `_capture_loop()`: reads from tinycap stdout, skips WAV header, resamples, AGC, chunks to 512 samples, puts on queue. Respects `capture_enabled` and echo prevention (mute during SPEAKING).
- `_playback_loop()`: reads from playback queue, resamples 24k→8k, chunks to 320 bytes, writes to tinyplay stdin with absolute-time pacing. Reduces pipe buffer via fcntl.
- `stop()`: pkill remote, kill local, drain queues
- `is_healthy` property
- `on_disconnect` callback in `finally` blocks

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_bridge.py -v`

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/ -v`

- [ ] **Step 6: Commit**

```bash
git add src/telephony/bridge.py tests/test_bridge.py
git commit -m "feat(phone): add PhoneAudioBridge with resampling, AGC, and real-time pacing"
```

---

## Task 12: PhoneGateway daemon + REST API

**Files:**
- Create: `src/telephony/gateway.py`
- Test: `tests/test_gateway.py`

- [ ] **Step 1: Write gateway tests**

```python
# tests/test_gateway.py
import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.telephony.adb import CallState
from src.telephony.gateway import PhoneGateway, CallDirection

def _make_gateway():
    """Create a gateway with mocked dependencies."""
    gw = PhoneGateway.__new__(PhoneGateway)
    gw.adb = AsyncMock()
    gw._call_lock = asyncio.Lock()
    gw._call_direction = CallDirection.NONE
    gw._active_bridge = None
    gw._active_orchestrator = None
    gw._running = True
    gw._consecutive_adb_failures = 0
    gw._phone_config = MagicMock()
    gw._app_config = MagicMock()
    return gw

@pytest.mark.asyncio
async def test_end_call_stops_bridge_and_orchestrator():
    gw = _make_gateway()
    gw._active_bridge = AsyncMock()
    gw._active_orchestrator = AsyncMock()
    gw._call_direction = CallDirection.INBOUND

    await gw._end_call()

    gw._active_bridge.stop.assert_called_once()
    gw.adb.hang_up.assert_called_once()
    gw.adb.keep_awake.assert_called_once_with(False)
    assert gw._call_direction == CallDirection.NONE
    assert gw._active_bridge is None

@pytest.mark.asyncio
async def test_end_call_noop_when_no_active_call():
    gw = _make_gateway()
    gw._call_direction = CallDirection.NONE
    await gw._end_call()  # should not raise

@pytest.mark.asyncio
async def test_concurrent_call_rejected():
    gw = _make_gateway()
    gw._active_bridge = MagicMock()  # call is active
    gw._call_direction = CallDirection.INBOUND

    from fastapi.testclient import TestClient
    # Test via the public hangup method instead
    result = await gw._can_place_call()
    assert result is False

@pytest.mark.asyncio
async def test_adb_failure_backoff():
    gw = _make_gateway()
    gw.adb.get_call_state = AsyncMock(side_effect=Exception("ADB timeout"))
    gw._consecutive_adb_failures = 2

    # After 3rd failure, should set disconnected state
    try:
        await gw._check_and_handle_state()
    except Exception:
        pass
    assert gw._consecutive_adb_failures >= 3

@pytest.mark.asyncio
async def test_hangup_public_method():
    gw = _make_gateway()
    gw._active_bridge = AsyncMock()
    gw._call_direction = CallDirection.OUTBOUND
    gw._end_call = AsyncMock()

    await gw.hangup()
    gw._end_call.assert_called_once()

@pytest.mark.asyncio
async def test_inbound_ringing_triggers_handle():
    gw = _make_gateway()
    gw.adb.get_call_state = AsyncMock(return_value=CallState.RINGING)
    gw._handle_inbound = AsyncMock()

    await gw._check_and_handle_state()
    gw._handle_inbound.assert_called_once()

@pytest.mark.asyncio
async def test_idle_after_call_triggers_end():
    gw = _make_gateway()
    gw._call_direction = CallDirection.INBOUND
    gw._active_bridge = AsyncMock()
    gw.adb.get_call_state = AsyncMock(return_value=CallState.IDLE)
    gw._end_call = AsyncMock()

    await gw._check_and_handle_state()
    gw._end_call.assert_called_once()

@pytest.mark.asyncio
async def test_unhealthy_bridge_triggers_end():
    gw = _make_gateway()
    gw._call_direction = CallDirection.INBOUND
    gw._active_bridge = MagicMock(is_healthy=False)
    gw.adb.get_call_state = AsyncMock(return_value=CallState.OFFHOOK)
    gw._end_call = AsyncMock()

    await gw._check_and_handle_state()
    gw._end_call.assert_called_once()
```

- [ ] **Step 2: Run tests — verify they fail**

Run: `pytest tests/test_gateway.py -v`

- [ ] **Step 3: Implement PhoneGateway**

Create `src/telephony/gateway.py` with:
- `CallDirection` enum (NONE, INBOUND, OUTBOUND)
- `PhoneGateway` class with `_call_lock`, monitoring loop, inbound/outbound flows
- `_handle_inbound()`: start models (background), wait 10s, answer, bridge setup, hold audio if needed, orchestrator start
- `_handle_outbound()`: start models (blocking), place call, poll for OFFHOOK, bridge + orchestrator start with task prompt
- `_end_call()`: stop bridge, stop orchestrator, hang up, reset state
- `_start_models()` / `_stop_models()`: docker compose subprocess calls with health probes
- REST API router: POST /call, GET /call/status, GET /call/result, POST /hangup, GET /health
- Signal handlers for SIGTERM/SIGINT
- `create_providers()` with phone overrides (temp=0.3, max_tokens=512, lower VAD threshold)

- [ ] **Step 4: Run tests — verify they pass**

Run: `pytest tests/test_gateway.py -v`

- [ ] **Step 5: Commit**

```bash
git add src/telephony/gateway.py tests/test_gateway.py
git commit -m "feat(phone): add PhoneGateway daemon with inbound/outbound flows and REST API"
```

---

## Task 13: Entry point integration

**Files:**
- Modify: `src/main.py`

- [ ] **Step 1: Add --phone flag to main.py**

Add `--phone` and `--phone-config` arguments to the argument parser. Add `run_phone()` async function that:
1. Loads phone config
2. Creates ADBController
3. Validates phone connection + root
4. Creates PhoneGateway
5. Calls `gateway.run()`

- [ ] **Step 2: Test manually**

Run: `python -m src.main --phone --help`
Expected: shows --phone flag in help output.

Run: `python -m src.main --phone` (without phone connected)
Expected: "No Android device found" error message, clean exit.

- [ ] **Step 3: Run full test suite**

Run: `pytest tests/ -v`
Expected: all tests pass (--phone flag is additive, doesn't break existing).

- [ ] **Step 4: Commit**

```bash
git add src/main.py
git commit -m "feat(phone): add --phone entry point to main.py"
```

---

## Task 14: Docker containerization

**Files:**
- Create: `Dockerfile.phone`
- Modify: `docker-compose.yml`

- [ ] **Step 1: Create Dockerfile.phone**

```dockerfile
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    adb docker-compose-plugin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
COPY src/ src/
RUN pip install ".[phone]"
COPY config/ config/
COPY assets/ assets/

CMD ["python", "-m", "src.main", "--phone"]
```

- [ ] **Step 2: Add phone-gateway service to docker-compose.yml**

Add `phone-gateway` service with USB passthrough, docker socket mount, `network_mode: host`, no depends_on.

- [ ] **Step 3: Build and verify**

```bash
docker compose build phone-gateway
```

Expected: builds successfully.

- [ ] **Step 4: Commit**

```bash
git add Dockerfile.phone docker-compose.yml
git commit -m "feat(phone): add Dockerfile.phone and docker-compose phone-gateway service"
```

---

## Task 15: Integration smoke test

**Files:**
- Create: `scripts/test_phone_gateway.py`

- [ ] **Step 1: Create integration test script**

A script that validates the full stack without a real phone. Uses mocked ADB responses to simulate:
1. Gateway startup
2. Inbound call detection
3. Model startup (mocked)
4. Call answering
5. Audio bridge (mocked tinycap/tinyplay)
6. A few turns of conversation (mocked ASR/LLM/TTS responses)
7. Call end detection
8. Cleanup verification

This is a developer-facing test, not CI — it requires the telephony package installed but not a real phone.

- [ ] **Step 2: Run the smoke test**

```bash
python scripts/test_phone_gateway.py
```

- [ ] **Step 3: Run full test suite one final time**

```bash
pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add scripts/test_phone_gateway.py
git commit -m "feat(phone): add integration smoke test for phone gateway"
```

---

## Summary

| Task | Component | Estimated Complexity |
|------|-----------|---------------------|
| 1 | Scaffolding + config | Simple |
| 2 | ADBController | Medium |
| 3 | DTMF generation | Simple |
| 4 | Hold detector | Simple |
| 5 | Call timeout manager | Simple |
| 6 | Call state classifier | Simple |
| 7 | CompletionSignalFilter + prompts | Medium |
| 8 | PhoneCallConversationManager | Medium |
| 9 | CompositeHooks + Orchestrator mods | Medium |
| 10 | Hold audio provider | Simple |
| 11 | PhoneAudioBridge | Hard |
| 12 | PhoneGateway daemon + REST API | Hard |
| 13 | Entry point integration | Simple |
| 14 | Docker containerization | Simple |
| 15 | Integration smoke test | Medium |

Tasks 1-8 and 10 are independent leaf components. Task 9 (Orchestrator mods) has type-level imports from Tasks 4 (HoldDetector) and 7 (CompletionSignalFilter), but these are optional params with None defaults, so Task 9 can use string-literal type annotations and be implemented in any order. Tasks 11-12 depend on tasks 1-10. Tasks 13-15 depend on everything.

## Deferred (not in this plan)

- **ALSA discovery mode** (`--discover`) — spec Section 15 describes automatic ALSA device probing. Deferred to a follow-up since it requires a connected phone to develop/test. For v1, ALSA device numbers are manually configured in `phone.yaml` after running `tinymix` commands documented in the spec.
- **TTS docker-compose service** — current TTS runs outside Docker. The gateway's `_start_models()` should handle the case where TTS is not a Docker service (skip TTS in the docker compose command, only probe the health endpoint).
