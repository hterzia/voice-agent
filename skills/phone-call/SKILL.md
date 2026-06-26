---
name: phone-call
description: Make outbound phone calls via the Voice Agent phone gateway API. Use this skill whenever the user wants to call someone, place a phone call, dial a number, have the AI call a business, schedule/cancel/confirm something by phone, or interact with any service over the phone. Also use when the user mentions calling, dialing, ringing, or reaching someone by phone. This skill handles the full lifecycle — placing the call, monitoring it, and retrieving results.
---

# Phone Call Skill

Place outbound phone calls through the Voice Agent phone gateway. The gateway controls a real Android phone via ADB and runs a full voice AI pipeline (VAD -> ASR -> LLM -> TTS) so the AI can have a natural conversation on the call.

## Before placing a call

You need three things from the user:

1. **Who to call** — a phone number (E.164 format preferred, e.g. `+15551234567`)
2. **What to accomplish** — the goal of the call (e.g. "Schedule a dental cleaning for next Tuesday morning")
3. **Context** — any background info that helps the AI on the call (e.g. "I'm an existing patient, my name is John Smith, DOB 01/15/1990")

If the user gives you a business name but no phone number, ask for the number — you cannot look up phone numbers.

If the user's request is vague, ask clarifying questions before placing the call. The AI on the phone needs a clear goal to be effective. For example, if the user says "call my dentist", you'd want to know: what's the number, and what should the AI say/do on the call?

## Placing the call

Send a POST request to the gateway:

```bash
curl -s -X POST http://localhost:8090/call \
  -H "Content-Type: application/json" \
  -d '{
    "number": "+15551234567",
    "goal": "Schedule a dental cleaning appointment for next Tuesday morning. Prefer a slot between 9am and 11am.",
    "company": "Dr. Smith Dental Office",
    "caller_name": "John Smith",
    "context": "I am an existing patient. My date of birth is January 15, 1990. I had my last cleaning about 8 months ago."
  }'
```

### Request fields

| Field | Required | Description |
|-------|----------|-------------|
| `number` | yes | Phone number to dial (include country code) |
| `goal` | yes | What the AI should accomplish — be specific and actionable |
| `company` | no | Name of who's being called (helps the AI introduce the purpose naturally) |
| `caller_name` | no | Who the AI is calling on behalf of (defaults to "the user") |
| `context` | no | Background info the AI can reference during the call — account numbers, dates, preferences, constraints |

### Writing a good goal

The `goal` field drives the entire conversation. The AI on the phone will try to accomplish exactly what you describe, so be specific:

- Bad: "Ask about appointments"
- Good: "Schedule a dental cleaning for next Tuesday between 9am-11am. If Tuesday isn't available, try Wednesday or Thursday same time."

- Bad: "Cancel my subscription"
- Good: "Cancel my internet subscription. Account number is 12345. If they offer a retention deal under $40/month, I'm interested — otherwise cancel."

The `context` field is for facts the AI might need during the call but that aren't part of the goal itself — things like account numbers, personal details for verification, or preferences.

### Response

A successful response looks like:
```json
{"status": "placing_call", "number": "+15551234567"}
```

The call runs in the background — the API returns immediately. If a call is already active, you get a 409:
```json
{"error": "call_active", "direction": "outbound"}
```

Only one call can be active at a time. Wait for the current call to finish or hang up before placing another.

## Monitoring the call

After placing the call, poll the status endpoint to track progress:

```bash
curl -s http://localhost:8090/call/status
```

Response:
```json
{"state": "offhook", "direction": "outbound", "duration_seconds": 45, "models_running": true}
```

The `state` field reflects the phone's actual call state:
- `idle` — no active call (call hasn't connected yet, or already ended)
- `ringing` — phone is ringing
- `offhook` — call is active and connected

Poll every 5-10 seconds. When the state returns to `idle` after being `offhook`, the call is done.

## Getting results

Once the call ends, retrieve the outcome:

```bash
curl -s http://localhost:8090/call/result
```

This returns the call transcript and result. Report the outcome back to the user — what was said, whether the goal was accomplished, and any important details from the conversation.

## Hanging up

If you need to end a call early:

```bash
curl -s -X POST http://localhost:8090/hangup
```

## Checking gateway health

Before placing a call, verify the gateway is ready:

```bash
curl -s http://localhost:8090/health
```

Expected: `{"gateway":"ok","phone":"connected","call_state":"none"}`

If `phone` is `"disconnected"`, the Android phone isn't reachable — the user needs to check the USB connection. If `call_state` isn't `"none"`, a call is already in progress.

## Full workflow

1. Gather the phone number, goal, and context from the user
2. Check gateway health
3. Place the call via POST /call
4. Poll /call/status every 5-10 seconds until the call ends
5. Fetch /call/result and report the outcome to the user
