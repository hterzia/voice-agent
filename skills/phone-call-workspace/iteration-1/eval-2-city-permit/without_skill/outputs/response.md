Here's how I'd place that call through the phone gateway at `localhost:8090`.

## Step 1: Check gateway health

```bash
curl -s http://localhost:8090/health
```

Make sure the gateway is up and the phone is connected before placing the call.

## Step 2: Place the outbound call

```bash
curl -s -X POST http://localhost:8090/call \
  -H "Content-Type: application/json" \
  -d '{
    "number": "+17345559876",
    "goal": "Find out if permit #2024-BLD-4421 has been approved yet. If it has not been approved, find out what is still needed to get it approved.",
    "company": "the city planning office",
    "caller_name": "Hrag Aghazarian",
    "context": "Permit number: 2024-BLD-4421. Hrag Aghazarian is the property owner at 1234 Oak Street. He is calling to check the approval status of this building permit and learn what outstanding items remain if it has not yet been approved."
  }'
```

This returns immediately with `{"status": "placing_call", "number": "+17345559876"}`. The actual call happens asynchronously in the background -- the gateway dials the phone, waits for the other side to pick up, then runs the full voice pipeline (ASR/LLM/TTS) to have the conversation autonomously.

## Step 3: Monitor the call while it's active

```bash
curl -s http://localhost:8090/call/status
```

This returns the current call state, direction (`outbound`), and duration in seconds. Poll this to know when the call ends (state goes back to `idle`).

## Step 4: Get the result after the call ends

```bash
curl -s http://localhost:8090/call/result | python -m json.tool
```

This returns the outcome (`ENDED`, `DONE`, or `FAILED`), the full transcript of the conversation (both sides), and duration. The transcript is what you'd review to see whether the permit status was obtained and what items are still needed.

## Step 5 (optional): Get the call recording

```bash
curl -s http://localhost:8090/call/recording
```

Returns paths to the recorded audio files (caller track, AI track, and mixed) if recording was enabled.

## What the AI agent will do on the call

The gateway builds a system prompt from your inputs that instructs the LLM to:

1. Navigate any phone menu by pressing digits
2. When it reaches a human, introduce itself: "Hi, I'm calling on behalf of Hrag Aghazarian."
3. Ask about permit #2024-BLD-4421 status and what's still needed if not approved
4. Confirm any dates, names, or requirements by repeating them back
5. Say goodbye naturally, then emit a `DONE:` or `FAILED:` signal (which gets filtered from speech and triggers automatic hangup)

The agent knows only what you provided (permit number, name, address) and will say "I don't have that on hand, I'll need to call back with it" if asked for anything else.

## If you need to hang up early

```bash
curl -s -X POST http://localhost:8090/hangup
```
