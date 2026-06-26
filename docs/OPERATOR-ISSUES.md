# Operator Console — Known Issues

Issues discovered during live call testing on 2026-04-01/02. Some fixed, some pending.

## Fixed

### 1. Takeover mic audio not reaching caller
**Status:** Fixed
**Severity:** Critical
**Symptom:** Operator could hear the call but their voice didn't reach the caller during takeover.
**Root cause:** `_operator_takeover()` called `request_stop_playback()` but never cleared it. The bridge playback loop continuously drained the queue (including operator mic audio) and wrote silence.
**Fix:** Clear `stop_playback` after draining AI audio in `_operator_takeover()`. The OPERATOR state prevents new LLM/TTS turns, so only operator audio enters the queue.

### 2. `[operator requested proactive response]` leaked into conversation
**Status:** Fixed
**Severity:** Critical
**Symptom:** Synthetic trigger text appeared as "user" messages in transcript and conversation history. Visible in recordings and confused the LLM.
**Root cause:** Whisper proactive trigger pushed into ASR output queue as a regular transcript, which the orchestrator processed as user speech.
**Fix:** Orchestrator detects the trigger string, skips `add_user()` and `on_transcript()`, and only runs the LLM turn with the whisper guidance.

### 3. Gateway served HTTP — mic permissions blocked on mobile
**Status:** Fixed
**Severity:** Critical
**Symptom:** `getUserMedia()` silently failed on iPhone. No mic permission prompt.
**Root cause:** Gateway served HTTP. Mobile browsers require HTTPS for mic access (except localhost).
**Fix:** Gateway now uses `certs/cert.pem` and `certs/key.pem` for HTTPS. Dockerfile copies certs. Operator page URL is now `https://<server>:8090/operator`.

### 4. Mobile AudioContext blocked — no call audio playback
**Status:** Fixed
**Severity:** High
**Symptom:** Operator couldn't hear the call on mobile.
**Root cause:** Mobile browsers require a user gesture to create AudioContext. The console created it on WebSocket binary frame arrival (too late).
**Fix:** Added "TAP TO ENABLE AUDIO + MIC" overlay that initializes AudioContext and requests mic permission on tap.

### 5. WebSocket in Docker returned 404
**Status:** Fixed
**Severity:** Critical
**Symptom:** `/ws/operator` WebSocket connection failed with HTTP 404 when gateway ran in Docker.
**Root cause:** Docker container's uvicorn had no WebSocket library installed. `pip install uvicorn` doesn't include WebSocket support.
**Fix:** Changed `pyproject.toml` phone dependency from `uvicorn` to `uvicorn[standard]` which includes `websockets`.

### 6. Orchestrator didn't check OPERATOR state after getting transcript
**Status:** Fixed
**Severity:** High
**Symptom:** If operator took over while orchestrator was blocked on `_asr_output_q.get()`, the next transcript was processed normally instead of being discarded.
**Root cause:** OPERATOR state check only existed before `get()`, not after. If takeover happened during the blocking wait, the transcript slipped through.
**Fix:** Added second OPERATOR check after `_asr_output_q.get()` with drain loop.

### 6b. Inject blocked the WebSocket receive loop
**Status:** Fixed
**Severity:** High
**Symptom:** During inject, the operator console froze — no other commands (whisper, hangup, steer) could be processed until TTS synthesis completed (3-5 seconds).
**Root cause:** `_operator_inject()` was awaited directly in the WS receive loop, blocking all other command processing.
**Fix:** Inject now runs via `asyncio.create_task()`. Ack and transcript broadcast are sent immediately, TTS runs in background.

### 6c. Inject added to conversation history even when TTS failed
**Status:** Fixed
**Severity:** Medium
**Symptom:** If TTS crashed during inject, the text was still added to conversation history. The LLM thought it said something the caller never heard.
**Root cause:** `add_assistant()` ran unconditionally after the TTS try/except block.
**Fix:** Added `tts_ok` flag, only set when at least one TTS chunk is produced. `add_assistant()` gated on `tts_ok`.

### 6d. Gateway accessed private `_operator_steers` directly
**Status:** Fixed
**Severity:** Low (code quality)
**Symptom:** Gateway WebSocket handler reached into `conversation._operator_steers` in 3 places, breaking encapsulation.
**Fix:** Added `get_steers()` public method to both conversation managers. Gateway uses it instead.

### 6e. Repeated `AgentState` local imports in gateway
**Status:** Fixed
**Severity:** Low (code quality)
**Symptom:** `from src.state import AgentState` appeared as a local import in 4 separate methods.
**Fix:** Consolidated to top-level import alongside `AgentStateManager`.

### 6f. Test helper missing `_active_orchestrator_obj`
**Status:** Fixed
**Severity:** Low
**Symptom:** `_make_gateway()` in test_operator.py didn't set `_active_orchestrator_obj`, which could cause AttributeError if whisper proactive path was exercised.
**Fix:** Added `gw._active_orchestrator_obj = None` to the test helper.

## Open — To Fix

### 7. AI repetition loop under strong steers
**Severity:** High
**Symptom:** Multiple steers ("Angry", "Mad", "Sad", "Be mad and angry") caused the AI to generate the same response 7+ times in a row. Caller said "you already said that" and AI kept repeating.
**Root cause:** Strong/redundant steer directives overwhelmed the LLM's conversational ability. The model locked into a single response and couldn't break out.
**Possible fixes:**
- Detect repetition in the orchestrator (compare current response to last N responses, auto-clear steers if identical)
- Cap steers at 2-3 maximum
- Add a "do not repeat yourself" instruction to the steer prompt wrapper
- Soften the steer prompt from "IMPORTANT — You must follow" to something less commanding

### 8. AI falls back to goal restatement too often
**Severity:** Medium
**Symptom:** AI says "I'm just calling to chat and catch up!" 8 times during a conversation, often as a non-sequitur when it doesn't know what to say.
**Root cause:** The outbound call system prompt contains the goal, and the LLM retreats to restating it when confused or when steers create contradictions.
**Possible fixes:**
- Add explicit instruction in system prompt: "Never repeat yourself or restate your reason for calling"
- Detect repeated assistant messages and inject a redirect

### 9. Handback context is hard to use
**Severity:** Low
**Symptom:** Operator handed back with `context=none` because there's no easy way to type context while on a live call.
**Possible fixes:**
- Auto-populate handback context with a summary of what was said during takeover (from ASR transcripts during OPERATOR mode)
- Show a text field in the handback confirmation

### 10. Steer chip removal UX
**Severity:** Low
**Symptom:** Removing steer chips on mobile requires tapping the small X button. Swipe-to-remove would be more natural but isn't implemented.
**Possible fix:** Add touch gesture handling for swipe-left-to-remove on steer chips.

### 11. Inject has no confirmation step
**Severity:** Low
**Symptom:** Inject immediately speaks to the caller. No "are you sure?" prompt. This led to an awkward moment when "What are you wearing" was injected.
**Possible fix:** Optional confirmation step for inject mode, or a brief preview before sending.

### 12. Whisper proactive trigger may fire when AI is mid-turn
**Severity:** Medium
**Symptom:** The state check in `_operator_whisper()` looks for `LISTENING` state, but there may be timing windows where the state is briefly LISTENING between turns.
**Possible fix:** Add a debounce or check that the orchestrator is actually blocked on `_asr_output_q.get()` before triggering, rather than just checking state.
