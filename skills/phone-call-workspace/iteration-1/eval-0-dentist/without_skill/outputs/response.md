Sure -- I looked at the phone gateway code to figure out the API. Here's exactly what I'd do:

## Step 1: Check gateway health

```bash
curl -s http://localhost:8090/health
```

Make sure the gateway is up and the phone is connected. Expect something like `{"gateway": "ok", "phone": "connected", "call_state": "none"}`.

## Step 2: Place the call

```bash
curl -s -X POST http://localhost:8090/call \
  -H "Content-Type: application/json" \
  -d '{
    "number": "+13135551234",
    "goal": "Schedule a dental cleaning appointment",
    "company": "dentist office",
    "caller_name": "Hrag",
    "context": "Hrag is an existing patient. He is due for a routine dental cleaning and would like to schedule one at the next available time."
  }'
```

This kicks off the call in the background. The AI agent will:
- Dial the number via the phone
- Wait for the call to connect (up to 30s)
- Navigate any phone menus (pressing digits as needed)
- When it reaches a human, introduce itself as calling on behalf of Hrag
- Ask to schedule a cleaning, mentioning he's an existing patient
- Confirm the date/time by repeating it back
- Say goodbye, then emit a `DONE:` or `FAILED:` signal to auto-hang-up

## Step 3: Monitor the call

```bash
curl -s http://localhost:8090/call/status
```

Poll this periodically to see if the call is still active. It returns the call state, direction, and duration.

## Step 4: Get the result

Once the call ends (status shows `"direction": "none"`):

```bash
curl -s http://localhost:8090/call/result
```

This returns the outcome (`ENDED`, `DONE`, or `FAILED`), full transcript of the conversation, duration, and recording file paths.

## Step 5 (optional): Check the recording

```bash
curl -s http://localhost:8090/call/recording
```

Returns paths to the caller audio, AI audio, and mixed recording files.

---

**If something goes wrong mid-call**, you can force hang up:

```bash
curl -s -X POST http://localhost:8090/hangup
```

That's the full sequence. The gateway handles model startup, VoLTE audio bridging, and the full voice pipeline automatically. The `context` field is key -- that's what the AI knows about you, so I included that you're an existing patient who's due for a cleaning.
