# Operator Guidance System — Design Spec

## Summary

Add three modes of real-time operator guidance to the operator console (`:8090/operator`), enabling the operator to influence the AI agent during a live call without full takeover: whisper (per-turn instruction), inject (type-to-speak in AI voice), and steer (persistent behavioral change).

## Motivation

The operator console currently supports only two extremes: passive monitoring or full takeover. The guidance system fills the gap with lighter-weight interventions that keep the AI talking while the operator steers.

Industry research (Balto, Cresta, Cognigy, NICE) shows that the whisper/coaching pattern is the highest-value intervention — operators guide more effectively when the AI handles execution.

## Three Modes

### Whisper (default mode)

Operator types a short instruction. It gets injected into the conversation history as a system-level guidance message before the AI's next LLM call. The AI incorporates it naturally into its next response. The caller hears nothing extra — only the AI's adapted response.

- **Format in conversation:** `{"role": "system", "content": "[Operator guidance: <text>]"}`
- **Injected:** Into `_active_conversation` via a new `add_operator_guidance(text)` method that appends a system message
- **Timing:** Takes effect on the next LLM turn (after the current caller utterance)
- **Visibility:** Appears in operator transcript as a system message: "Whisper: <text>"
- **Example:** "offer them 10% off the annual plan" → AI says "Actually, I can offer you 10% off our annual plan..."

### Inject (type-to-speak)

Operator types exact text that gets spoken by TTS in the AI's voice to the caller. The AI pipeline pauses during injection, then auto-resumes. The injected text is added to conversation history so the AI has continuity.

- **Flow:** 
  1. Operator sends inject text
  2. Gateway cancels any in-flight LLM/TTS (`llm.cancel()`, `tts.cancel()`)
  3. Gateway transitions state to a brief pause (not full OPERATOR mode)
  4. Gateway calls `tts.synthesize_stream(text)` and pushes audio to playback queue
  5. Gateway adds text to conversation as assistant message: `conversation.add_assistant(text)`
  6. Gateway transitions state back to LISTENING — AI resumes normally
- **Timing:** ~200ms to first audio (verified: 187ms first-chunk TTS latency)
- **Visibility:** Appears in operator transcript as an agent message (since caller hears it as the AI)
- **Example:** "I'm going to transfer you to a specialist, one moment please"

### Steer (persistent behavioral change)

Operator types a behavioral instruction that persists for the rest of the call. Modifies the AI's behavior across all subsequent turns. **Replaceable, not cumulative** — sending a new steer replaces the previous one.

- **Storage:** A separate `_operator_steer` field on the conversation manager (not baked into `_system_prompt`)
- **Application:** `get_messages()` appends the steer as a system message after the system prompt, before conversation history
- **Replacement:** Each new steer overwrites the previous. An explicit clear removes it entirely.
- **UI indicator:** A persistent banner below the header shows the active steer with an X to clear
- **Visibility:** Banner shows current steer text. Steer changes appear as system messages in transcript: "Steer: <text>"
- **Example:** "be more firm and strict about the refund policy" → later replaced with "be more lenient and friendly"

## UI Changes

### Guidance input area

A new input area between the transcript and the control buttons bar. Only visible during an active call.

**Layout (mobile-first):**
```
+--------------------------------------------------+
| [be more firm] [Spanish] [VIP cust..] [x]        |  steer chip tray (when steers active)
+--------------------------------------------------+
| [ WHISPER ] [ INJECT ] [ STEER ]                  |  mode selector (full words)
| +------------------------------------------+ [>]  |
| | Type guidance here...                    |      |  text input + send
| +------------------------------------------+      |
+--------------------------------------------------+
```

- **Mode selector:** 3 buttons with full words — WHISPER, INJECT, STEER. VT323 font. Active mode: yellow bg with green text. Inactive: transparent with dim text. Default: WHISPER.
- **Text input:** Single-line input field. Enter sends.
- **Send button:** Yellow circle/square with arrow, right of input.
- **Keyboard shortcut:** Tab cycles modes. Enter sends.
- **Placeholder text changes per mode:** "whisper to the agent..." / "type what the agent says..." / "steer the agent..."

### Steer chip tray

When steers are active, a horizontal scrollable tray of chips appears above the mode selector. Each chip is dismissable.

**Chip tray:**
- Position: directly above the mode selector row
- Background: `var(--yellow)` at 6% opacity, bottom border yellow at 20%
- Horizontal scroll, no visible scrollbar
- When empty: tray hidden (0px)
- Height: ~32px

**Individual chips:**
- VT323, 0.75rem, offwhite text
- Background: yellow at 12%, border 1px yellow at 25%, border-radius 12px (pill shape)
- Padding: 3px 10px
- Dismissable X on each chip (yellow, 0.6 opacity)
- Non-wrapping, horizontal scroll for overflow

**Adding steers:**
- In STEER mode, the input bar shows an ADD/REPLACE toggle before the text field
- `+ ADD` (yellow, default): new steer becomes a new chip
- `REPLACE` (pink, one-shot): clears all chips, creates single new one, reverts to ADD after send

### Transcript indicators

- **Whisper sent:** System divider: `--- Whisper: offer 10% off ---` (yellow-tinted)
- **Inject sent:** Agent bubble (pink) — indistinguishable from AI-generated speech to maintain consistency
- **Steer added:** System divider: `--- Steer: be more firm ---` (yellow-tinted)
- **Steer removed:** System divider: `--- Steer removed: be more firm ---`

### Mobile adaptation

- Guidance input area has the same padding as the control bar
- Mode buttons use abbreviated text if needed on very small screens (< 340px): WHISPER → WHSP, INJECT → INJT, STEER → STER
- Input field fills remaining width
- Chip tray scrolls horizontally with momentum, hidden scrollbar
- Total height: mode row (~36px) + input row (~44px) + chip tray when active (~32px) = ~80-112px

## Backend Changes

### WebSocket commands (3 new)

Added to the operator WebSocket handler in `gateway.py`:

**`{"cmd": "whisper", "text": "..."}`**
- Injects `{"role": "system", "content": "[Operator guidance: <text>]"}` into `_active_conversation`
- Broadcasts transcript event: `{"type": "transcript", "role": "system", "text": "Whisper: <text>"}`
- Response: `{"type": "ack", "cmd": "whisper"}`

**`{"cmd": "inject", "text": "..."}`**
- Cancels in-flight LLM/TTS
- Runs TTS on the text, pushes audio to playback queue
- Adds text to conversation as assistant message
- Broadcasts transcript event with role "agent"
- Response: `{"type": "ack", "cmd": "inject"}`

**`{"cmd": "steer", "text": "...", "mode": "add"|"replace"}`**
- If mode is "add" (default): appends text to `_active_conversation._operator_steers` list
- If mode is "replace": clears the list, adds this one
- Broadcasts transcript event: `{"type": "transcript", "role": "system", "text": "Steer: <text>"}`
- Broadcasts full steer state: `{"type": "steers", "items": ["steer1", "steer2", ...]}`
- Response: `{"type": "ack", "cmd": "steer"}`

**`{"cmd": "steer_remove", "index": N}`**
- Removes steer at index N from `_operator_steers`
- Broadcasts updated steer state: `{"type": "steers", "items": [...]}`
- Broadcasts transcript event: `{"type": "transcript", "role": "system", "text": "Steer removed: <text>"}`
- Response: `{"type": "ack", "cmd": "steer_remove"}`

**`{"cmd": "steer_clear"}`**
- Clears all steers: `_operator_steers = []`
- Broadcasts: `{"type": "steers", "items": []}`
- Response: `{"type": "ack", "cmd": "steer_clear"}`

### Conversation manager changes

In `src/llm/conversation.py` (and the phone variant):

1. Add `_operator_steers: list[str]` field — list of active behavioral directives
2. Add `_pending_whisper: str | None = None` field — transient per-turn guidance, auto-cleared after one `get_messages()` call
3. Add steer management methods: `add_steer(text)`, `remove_steer(index)`, `clear_steers()`, `replace_steers(text)`
4. Add `set_pending_whisper(text)` method — stores whisper for next `get_messages()` call
5. Modify `get_messages()`:
   ```python
   messages = [{"role": "system", "content": self._system_prompt}]
   if self._operator_steers:
       steer_text = "; ".join(self._operator_steers)
       messages.append({"role": "system", "content": f"[Operator behavioral directives: {steer_text}]"})
   messages.extend(self._messages)
   if self._pending_whisper:
       messages.append({"role": "system", "content": f"[Operator guidance: {self._pending_whisper}]"})
       self._pending_whisper = None  # consumed, auto-clear
   return messages
   ```

**Key design decisions:**
- **Multiple steers joined with semicolons.** Presented to the LLM as a single system message listing all active directives. This is cleaner than multiple system messages and gives the LLM clear context that these are parallel instructions.
- **Whisper is transient, not stored in `_messages`.** This avoids conversation history pruning eating the whisper, and avoids breaking the alternating user/assistant pair assumption in `_prune()` and `_compress_history()`. The whisper is appended at the end of messages (right before the LLM sees it), consumed once, then gone.
- **Steers are inserted via `get_messages()`, not baked into `_system_prompt`.** They survive history compression because they never enter `_messages`. The list is cleanly manageable — add, remove by index, replace all, clear all.
- **Whisper only affects turns that haven't started LLM generation yet.** If the AI is mid-response (THINKING/SPEAKING), the whisper applies to the turn after the current one finishes. The UI shows "Queued" feedback when sent during these states.
- **Steers reset on call teardown.** `_end_call()` in the gateway nulls `_active_conversation`, which implicitly clears all steers.

### Gateway provider references

`_start_call_pipeline()` must store references to the LLM and TTS providers for inject to work:

```python
# Add after line 530 in gateway.py:
self._active_tts = tts
self._active_llm = llm
```

Null them in `_end_call()`:
```python
self._active_tts = None
self._active_llm = None
```

### Inject flow detail

Inject uses the existing OPERATOR state as a brief guard to prevent the orchestrator from starting a new LLM turn while inject audio is playing. This avoids two concurrent TTS streams interleaving in the playback queue.

**Flow:**
1. Gateway receives `{"cmd": "inject", "text": "..."}`
2. Transition to OPERATOR state (orchestrator enters drain loop, swallows any ASR transcripts)
3. `request_stop_playback()` — drains any in-flight AI audio
4. Cancel LLM: `await self._active_llm.cancel()`
5. Cancel TTS: `await self._active_tts.cancel()`
6. `await asyncio.sleep(0)` — yield to let orchestrator's exception handler release the TTS provider
7. Drain playback queue
8. Synthesize inject text: `async for chunk in self._active_tts.synthesize_stream(text):` → push each chunk to `playback_q.async_q.put(chunk)`
9. Add to conversation: `self._active_conversation.add_assistant(text)`
10. `clear_stop_playback()` — allow bridge to play inject audio
11. Wait for inject audio to drain from playback queue (brief sleep or monitor queue size)
12. Transition back to LISTENING — orchestrator exits drain loop, resumes waiting for next caller utterance

**Why OPERATOR state:** The orchestrator already has a drain loop for OPERATOR (lines 251-284). Using it for the inject window means no new state or lock needed. The orchestrator swallows any caller transcripts during inject playback, so there's no race with a new LLM turn starting.

### Files to modify

| File | Change |
|------|--------|
| `src/llm/conversation.py` | Add `_operator_steers` list, `_pending_whisper`, `add_steer()`, `remove_steer()`, `clear_steers()`, `replace_steers()`, `set_pending_whisper()`, modify `get_messages()` |
| `src/telephony/conversation.py` | Same changes to phone variant |
| `src/telephony/gateway.py` | Store `_active_tts`/`_active_llm` refs, add whisper/inject/steer/steer_clear WebSocket commands |
| `src/web/static/operator.html` | Add guidance input UI, mode selector, steer banner, transcript indicators |
| `tests/test_operator.py` | Tests for new WebSocket commands |
| `tests/test_conversation.py` | Tests for steer, whisper, and `get_messages()` behavior |

## What this does NOT include

- No suggested responses / copilot mode (adds dead air in voice)
- No preset steer buttons (can add later — "formal", "concise", "VIP", etc.)
- No auto-steer based on sentiment analysis
- No injection queue (one inject at a time)
- No voice selection for inject (uses same TTS as the AI agent)
