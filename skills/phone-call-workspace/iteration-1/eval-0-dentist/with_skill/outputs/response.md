Got it -- calling your dentist at +13135551234 to schedule a cleaning. Here's what I'd do:

**Step 1: Check the gateway is ready**

```bash
curl -s http://localhost:8090/health
```

I'd verify the response shows `"phone":"connected"` and `"call_state":"none"` before proceeding. If the phone is disconnected, I'd let you know to check the USB connection.

**Step 2: Place the call**

```bash
curl -s -X POST http://localhost:8090/call \
  -H "Content-Type: application/json" \
  -d '{
    "number": "+13135551234",
    "goal": "Schedule a dental cleaning appointment. I am due for a routine cleaning. If asked about preferred times, any availability works — no specific date constraint. Confirm the appointment date and time before ending the call.",
    "company": "Dentist office",
    "caller_name": "Hrag",
    "context": "I am an existing patient. My name is Hrag."
  }'
```

I'd confirm the response returns `{"status": "placing_call", "number": "+13135551234"}`.

**Step 3: Monitor the call**

I'd poll every ~8 seconds until the call finishes:

```bash
curl -s http://localhost:8090/call/status
```

I'd watch for the state to go from `ringing` -> `offhook` -> `idle`. Once it's back to `idle` after being `offhook`, the call is done.

**Step 4: Get the result**

```bash
curl -s http://localhost:8090/call/result
```

Then I'd report back to you with what happened -- whether the cleaning got scheduled, what date/time was booked, and anything else important from the conversation.
