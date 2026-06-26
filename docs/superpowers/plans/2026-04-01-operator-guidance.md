# Operator Guidance System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add whisper (per-turn guidance), inject (type-to-speak in AI voice), and steer (persistent behavioral directives) to the operator console during live phone calls.

**Architecture:** Three new WebSocket commands in the gateway, conversation manager extensions for steers and whispers (kept out of `_messages` to avoid pruning issues), TTS injection using OPERATOR state as a guard, and UI additions to operator.html (mode selector, text input, chip tray).

**Tech Stack:** Python/FastAPI backend, vanilla HTML/CSS/JS frontend, existing TTS provider for inject.

**Spec:** `docs/superpowers/specs/2026-04-01-operator-guidance-design.md`

---

### Task 1: Conversation manager — steer and whisper support

**Files:**
- Modify: `src/llm/conversation.py`
- Modify: `src/telephony/conversation.py`
- Test: `tests/test_conversation.py` (modify)

Both conversation managers need the same additions: `_operator_steers` list, `_pending_whisper` field, and modified `get_messages()`.

- [ ] **Step 1: Write failing tests**

Add to `tests/test_conversation.py`:

```python
# -- Operator steer tests --

def test_steer_appears_in_messages():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_steer("be more firm")
    msgs = cm.get_messages()
    assert any("be more firm" in m["content"] for m in msgs if m["role"] == "system")

def test_multiple_steers_joined():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_steer("be firm")
    cm.add_steer("speak Spanish")
    msgs = cm.get_messages()
    steer_msgs = [m for m in msgs if m["role"] == "system" and "directive" in m["content"].lower()]
    assert len(steer_msgs) == 1
    assert "be firm" in steer_msgs[0]["content"]
    assert "speak Spanish" in steer_msgs[0]["content"]

def test_remove_steer_by_index():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_steer("be firm")
    cm.add_steer("speak Spanish")
    cm.remove_steer(0)
    msgs = cm.get_messages()
    steer_msgs = [m for m in msgs if m["role"] == "system" and "directive" in m["content"].lower()]
    assert "be firm" not in steer_msgs[0]["content"]
    assert "speak Spanish" in steer_msgs[0]["content"]

def test_clear_steers():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_steer("be firm")
    cm.clear_steers()
    msgs = cm.get_messages()
    assert not any("directive" in m["content"].lower() for m in msgs if m["role"] == "system" and m != msgs[0])

def test_replace_steers():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_steer("be firm")
    cm.add_steer("speak Spanish")
    cm.replace_steers("be lenient")
    msgs = cm.get_messages()
    steer_msgs = [m for m in msgs if m["role"] == "system" and "directive" in m["content"].lower()]
    assert len(steer_msgs) == 1
    assert "be lenient" in steer_msgs[0]["content"]
    assert "firm" not in steer_msgs[0]["content"]

def test_no_steers_no_extra_messages():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    msgs = cm.get_messages()
    assert len(msgs) == 1  # just system prompt

# -- Whisper tests --

def test_whisper_appears_in_messages():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_user("hello")
    cm.set_pending_whisper("offer 10% discount")
    msgs = cm.get_messages()
    assert msgs[-1]["role"] == "system"
    assert "offer 10% discount" in msgs[-1]["content"]

def test_whisper_consumed_after_one_read():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.set_pending_whisper("offer 10% discount")
    cm.get_messages()  # first read consumes it
    msgs = cm.get_messages()  # second read should not have whisper
    assert not any("offer 10% discount" in m["content"] for m in msgs)

def test_whisper_not_in_message_history():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.set_pending_whisper("offer discount")
    cm.get_messages()
    assert not any("offer discount" in m["content"] for m in cm._messages)

def test_steer_and_whisper_together():
    from src.llm.conversation import ConversationManager
    cm = ConversationManager(system_prompt="You are helpful.")
    cm.add_steer("be firm")
    cm.add_user("hello")
    cm.set_pending_whisper("offer discount")
    msgs = cm.get_messages()
    # System prompt first, then steer, then user message, then whisper at end
    assert msgs[0]["role"] == "system"  # system prompt
    assert msgs[1]["role"] == "system"  # steer
    assert msgs[-1]["role"] == "system"  # whisper

# -- Phone variant --

def test_phone_conversation_steer():
    from src.telephony.conversation import PhoneCallConversationManager
    cm = PhoneCallConversationManager(system_prompt="You are on a call.")
    cm.add_steer("be firm")
    msgs = cm.get_messages()
    assert any("be firm" in m["content"] for m in msgs if m["role"] == "system")

def test_phone_conversation_whisper():
    from src.telephony.conversation import PhoneCallConversationManager
    cm = PhoneCallConversationManager(system_prompt="You are on a call.")
    cm.set_pending_whisper("offer discount")
    msgs = cm.get_messages()
    assert msgs[-1]["role"] == "system"
    assert "offer discount" in msgs[-1]["content"]

def test_phone_steer_survives_compression():
    from src.telephony.conversation import PhoneCallConversationManager
    cm = PhoneCallConversationManager(system_prompt="You are on a call.")
    cm.add_steer("be firm")
    # Add 12 turns to trigger compression
    for i in range(12):
        cm.add_user(f"user message {i}")
        cm.add_assistant(f"assistant message {i}")
    msgs = cm.get_messages()
    assert any("be firm" in m["content"] for m in msgs if m["role"] == "system")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_conversation.py -v -k "steer or whisper"`
Expected: FAIL — methods don't exist

- [ ] **Step 3: Implement ConversationManager changes**

In `src/llm/conversation.py`, add to `__init__`:
```python
self._operator_steers: list[str] = []
self._pending_whisper: str | None = None
```

Add methods:
```python
def add_steer(self, text: str) -> None:
    self._operator_steers.append(text)

def remove_steer(self, index: int) -> None:
    if 0 <= index < len(self._operator_steers):
        self._operator_steers.pop(index)

def clear_steers(self) -> None:
    self._operator_steers.clear()

def replace_steers(self, text: str) -> None:
    self._operator_steers = [text]

def set_pending_whisper(self, text: str) -> None:
    self._pending_whisper = text
```

Modify `get_messages()`:
```python
def get_messages(self) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": self._system_prompt}]
    if self._operator_steers:
        steer_text = "; ".join(self._operator_steers)
        messages.append({"role": "system", "content": f"[Operator behavioral directives: {steer_text}]"})
    messages.extend(self._messages)
    if self._pending_whisper:
        messages.append({"role": "system", "content": f"[Operator guidance: {self._pending_whisper}]"})
        self._pending_whisper = None
    return messages
```

- [ ] **Step 4: Implement PhoneCallConversationManager changes**

Same additions to `src/telephony/conversation.py`. Copy the same fields, methods, and `get_messages()` modification.

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_conversation.py -v`
Expected: All pass

- [ ] **Step 6: Run full suite**

Run: `pytest tests/ -q`
Expected: 595+ passed

- [ ] **Step 7: Commit**

```bash
git add src/llm/conversation.py src/telephony/conversation.py tests/test_conversation.py
git commit -m "feat(conversation): add steer list and pending whisper for operator guidance"
```

---

### Task 2: Gateway — whisper, inject, steer WebSocket commands

**Files:**
- Modify: `src/telephony/gateway.py`
- Test: `tests/test_operator.py` (modify)

Store TTS/LLM provider references and add 5 new WebSocket commands.

- [ ] **Step 1: Write failing tests**

Add to `tests/test_operator.py`:

```python
# -- Whisper command --

@pytest.mark.asyncio
async def test_whisper_sets_pending():
    gw = _make_gateway()
    state = AgentStateManager()
    gw._active_state = state
    conversation = MagicMock()
    gw._active_conversation = conversation
    # Simulate the whisper command handler
    await gw._operator_whisper("offer 10% discount")
    conversation.set_pending_whisper.assert_called_once_with("offer 10% discount")

# -- Steer commands --

@pytest.mark.asyncio
async def test_steer_add():
    gw = _make_gateway()
    conversation = MagicMock()
    gw._active_conversation = conversation
    await gw._operator_steer("be firm", mode="add")
    conversation.add_steer.assert_called_once_with("be firm")

@pytest.mark.asyncio
async def test_steer_replace():
    gw = _make_gateway()
    conversation = MagicMock()
    gw._active_conversation = conversation
    await gw._operator_steer("be lenient", mode="replace")
    conversation.replace_steers.assert_called_once_with("be lenient")

@pytest.mark.asyncio
async def test_steer_remove():
    gw = _make_gateway()
    conversation = MagicMock()
    gw._active_conversation = conversation
    await gw._operator_steer_remove(0)
    conversation.remove_steer.assert_called_once_with(0)

@pytest.mark.asyncio
async def test_steer_clear():
    gw = _make_gateway()
    conversation = MagicMock()
    gw._active_conversation = conversation
    await gw._operator_steer_clear()
    conversation.clear_steers.assert_called_once()

# -- Inject command --

@pytest.mark.asyncio
async def test_inject_uses_tts_and_playback():
    gw = _make_gateway()
    state = AgentStateManager()
    gw._active_state = state
    conversation = MagicMock()
    gw._active_conversation = conversation

    # Mock TTS
    tts = AsyncMock()
    async def mock_synth(text):
        yield np.zeros(100, dtype=np.float32)
    tts.synthesize_stream = mock_synth
    tts.cancel = AsyncMock()
    gw._active_tts = tts

    # Mock LLM
    llm = AsyncMock()
    llm.cancel = AsyncMock()
    gw._active_llm = llm

    # Mock playback queue
    playback_q = MagicMock()
    playback_q.async_q = MagicMock()
    playback_q.async_q.put = AsyncMock()
    playback_q.async_q.get_nowait = MagicMock(side_effect=asyncio.QueueEmpty)
    gw._active_queues = (MagicMock(), playback_q)

    await gw._operator_inject("I am transferring you now")

    # Should have pushed audio to playback queue
    assert playback_q.async_q.put.called
    # Should have added to conversation
    conversation.add_assistant.assert_called_once_with("I am transferring you now")
    # State should end at LISTENING
    assert state.state == AgentState.LISTENING

# -- Provider refs stored --

def test_gateway_stores_provider_refs():
    """_active_tts and _active_llm should be initialized to None."""
    gw = _make_gateway()
    assert gw._active_tts is None
    assert gw._active_llm is None
```

Update `_make_gateway()` to include:
```python
gw._active_tts = None
gw._active_llm = None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_operator.py -v -k "whisper or steer or inject or provider_refs"`
Expected: FAIL — methods don't exist

- [ ] **Step 3: Implement gateway changes**

In `src/telephony/gateway.py`:

1. Add to `__init__` (around line 73):
   ```python
   self._active_tts = None
   self._active_llm = None
   ```

2. Add to `_start_call_pipeline` after line 530:
   ```python
   self._active_tts = tts
   self._active_llm = llm
   ```

3. Add to `_end_call` cleanup:
   ```python
   self._active_tts = None
   self._active_llm = None
   ```

4. Add guidance methods:
   ```python
   async def _operator_whisper(self, text: str) -> None:
       if not self._active_conversation:
           return
       self._active_conversation.set_pending_whisper(text)
       log.info("Operator whisper: %s", text[:80])

   async def _operator_steer(self, text: str, mode: str = "add") -> None:
       if not self._active_conversation:
           return
       if mode == "replace":
           self._active_conversation.replace_steers(text)
       else:
           self._active_conversation.add_steer(text)
       log.info("Operator steer (%s): %s", mode, text[:80])

   async def _operator_steer_remove(self, index: int) -> None:
       if not self._active_conversation:
           return
       self._active_conversation.remove_steer(index)
       log.info("Operator steer removed at index %d", index)

   async def _operator_steer_clear(self) -> None:
       if not self._active_conversation:
           return
       self._active_conversation.clear_steers()
       log.info("Operator steers cleared")

   async def _operator_inject(self, text: str) -> None:
       if not self._active_state or not self._active_tts or not self._active_queues:
           return
       from src.state import AgentState
       log.info("Operator inject: %s", text[:80])

       # Use OPERATOR state as guard — orchestrator drains transcripts
       self._active_state.request_stop_playback()
       self._active_state.transition(AgentState.OPERATOR)

       # Cancel in-flight LLM/TTS
       if self._active_llm:
           try:
               await self._active_llm.cancel()
           except Exception:
               pass
       if self._active_tts:
           try:
               await self._active_tts.cancel()
           except Exception:
               pass

       await asyncio.sleep(0)  # yield for orchestrator exception handler

       # Drain playback queue
       _, playback_q = self._active_queues
       try:
           while True:
               playback_q.async_q.get_nowait()
       except asyncio.QueueEmpty:
           pass

       # Synthesize and push to playback
       self._active_state.clear_stop_playback()
       try:
           async for chunk in self._active_tts.synthesize_stream(text):
               await playback_q.async_q.put(chunk)
       except Exception as e:
           log.error("Inject TTS failed: %s", e)

       # Add to conversation history
       if self._active_conversation:
           self._active_conversation.add_assistant(text)

       # Hand back to AI
       self._active_state.transition(AgentState.LISTENING)
   ```

5. Add WebSocket command handling in the operator_ws receive loop (after the existing `elif cmd == "audio":` block):
   ```python
   elif cmd == "whisper":
       await self._operator_whisper(data.get("text", ""))
       await ws.send_json({"type": "ack", "cmd": "whisper"})
       await self._broadcast_operator({"type": "transcript", "role": "system", "text": f"Whisper: {data.get('text', '')}"})

   elif cmd == "inject":
       await ws.send_json({"type": "ack", "cmd": "inject"})
       await self._operator_inject(data.get("text", ""))
       await self._broadcast_operator({"type": "transcript", "role": "agent", "text": data.get("text", "")})

   elif cmd == "steer":
       await self._operator_steer(data.get("text", ""), mode=data.get("mode", "add"))
       await ws.send_json({"type": "ack", "cmd": "steer"})
       await self._broadcast_operator({"type": "transcript", "role": "system", "text": f"Steer: {data.get('text', '')}"})
       steers = self._active_conversation._operator_steers if self._active_conversation else []
       await self._broadcast_operator({"type": "steers", "items": list(steers)})

   elif cmd == "steer_remove":
       idx = data.get("index", 0)
       removed = ""
       if self._active_conversation and 0 <= idx < len(self._active_conversation._operator_steers):
           removed = self._active_conversation._operator_steers[idx]
       await self._operator_steer_remove(idx)
       await ws.send_json({"type": "ack", "cmd": "steer_remove"})
       if removed:
           await self._broadcast_operator({"type": "transcript", "role": "system", "text": f"Steer removed: {removed}"})
       steers = self._active_conversation._operator_steers if self._active_conversation else []
       await self._broadcast_operator({"type": "steers", "items": list(steers)})

   elif cmd == "steer_clear":
       await self._operator_steer_clear()
       await ws.send_json({"type": "ack", "cmd": "steer_clear"})
       await self._broadcast_operator({"type": "steers", "items": []})
   ```

   Add a helper for broadcasting to all operator WS clients:
   ```python
   async def _broadcast_operator(self, msg: dict) -> None:
       dead = set()
       for ws_client in list(self._operator_ws_clients):
           try:
               await ws_client.send_json(msg)
           except Exception:
               dead.add(ws_client)
       self._operator_ws_clients -= dead
   ```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_operator.py -v`
Expected: All pass (33 existing + 7 new)

- [ ] **Step 5: Run full suite**

Run: `pytest tests/ -q`
Expected: 595+ passed

- [ ] **Step 6: Commit**

```bash
git add src/telephony/gateway.py tests/test_operator.py
git commit -m "feat(gateway): whisper, inject, steer operator guidance commands"
```

---

### Task 3: Operator console UI — guidance input, mode selector, chip tray

**Files:**
- Modify: `src/web/static/operator.html`

This adds the guidance input area with WHISPER/INJECT/STEER mode tabs, text input, send button, and steer chip tray. Must use the UX Designer agent for design direction.

- [ ] **Step 1: Add HTML structure**

Between the transcript panel and controls bar, add:

```html
<!-- Steer chip tray (hidden when empty) -->
<div class="steer-tray" id="steerTray"></div>

<!-- Guidance input -->
<div class="guidance-bar" id="guidanceBar" style="display:none">
  <div class="guidance-modes">
    <button class="guidance-mode active" data-mode="whisper">WHISPER</button>
    <button class="guidance-mode" data-mode="inject">INJECT</button>
    <button class="guidance-mode" data-mode="steer">STEER</button>
  </div>
  <div class="guidance-input-row">
    <span class="steer-toggle" id="steerToggle" style="display:none">+ ADD</span>
    <input type="text" class="guidance-input" id="guidanceInput" placeholder="whisper to the agent...">
    <button class="guidance-send" id="guidanceSend">&rarr;</button>
  </div>
</div>
```

- [ ] **Step 2: Add CSS styles**

Steer chip tray, guidance mode tabs, input row, chip styles. Use the project design system (VT323 for mode labels, yellow for steer elements, lime for active whisper mode, pink for inject mode).

Key CSS:
- `.guidance-bar` — flex column, border-top, safe-area bottom padding
- `.guidance-modes` — flex row of mode buttons
- `.guidance-mode.active` — yellow bg green text (for steer), lime bg green text (for whisper), pink bg white text (for inject)
- `.steer-tray` — horizontal scrollable chip row, yellow-tinted bg, hidden when empty
- `.steer-chip` — pill-shaped, VT323 text, dismissable X
- `.steer-toggle` — ADD/REPLACE toggle, yellow or pink text
- Mobile: mode buttons use full words, input fills remaining width

- [ ] **Step 3: Add JavaScript**

Key JS additions:
- `currentMode` state (whisper/inject/steer)
- Mode button click handlers — switch active mode, update placeholder text, show/hide steer toggle
- `sendGuidance()` — reads mode + text, sends appropriate WebSocket command
- `handleSteerUpdate(items)` — renders chip tray from server `steers` event
- `removeSteerChip(index)` — sends `steer_remove` command
- Show/hide guidance bar based on call state (visible when call active, hidden when idle)
- Enter key handler on input
- Tab key handler to cycle modes
- Steer toggle click handler (cycles ADD/REPLACE)
- Handle `ack` and `steers` WebSocket message types

- [ ] **Step 4: Test manually**

Rebuild Docker, test on mobile:
1. Start a call → guidance bar appears
2. WHISPER mode: type "offer discount", send → system divider in transcript
3. INJECT mode: type "I'm transferring you", send → agent bubble in transcript, caller hears TTS
4. STEER mode: type "be firm", send → chip appears in tray, system divider
5. Add second steer → second chip
6. Tap X on chip → chip removed
7. REPLACE mode → clears all, adds one
8. Tab cycles modes, Enter sends
9. Call ends → guidance bar hides, chips clear

- [ ] **Step 5: Commit**

```bash
git add src/web/static/operator.html
git commit -m "feat(operator): guidance input UI with whisper/inject/steer modes and chip tray"
```

---

### Task 4: Rebuild Docker + integration test

**Files:** None (deployment + verification)

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -q`
Expected: 595+ passed

- [ ] **Step 2: Rebuild phone gateway container**

```bash
docker compose build phone-gateway && docker compose up -d phone-gateway
```

- [ ] **Step 3: Verify WebSocket commands**

```python
# Quick WS test
import asyncio, websockets, json
async def test():
    async with websockets.connect("ws://localhost:8090/ws/operator") as ws:
        msg = await asyncio.wait_for(ws.recv(), timeout=3)
        print("Connected:", json.loads(msg)["type"])
asyncio.run(test())
```

- [ ] **Step 4: Test on mobile device**

Open `http://<server>:8090/operator` on phone during a live call. Verify all three modes work end-to-end.

- [ ] **Step 5: Run operator e2e loopback test**

```bash
python scripts/test_operator_e2e.py
```
Expected: 3/3 phases pass (existing test still works)
