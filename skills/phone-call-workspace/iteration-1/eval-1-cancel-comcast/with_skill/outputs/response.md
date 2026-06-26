# Response

I can place that call for you, but I need a few things first:

1. **Phone number** -- What's Comcast's number? I can't look up phone numbers, so I need you to provide it (e.g. `+18005551234`).

2. **Account details** -- Comcast will almost certainly ask for account verification. Any of these would help the AI on the call:
   - Account number
   - Name on the account
   - Last 4 of SSN or PIN (whatever they use for verification)
   - Service address

3. **Retention offers** -- If they offer a discount or retention deal to keep you, should the AI:
   - Decline everything and insist on cancellation?
   - Accept if it's under a certain price (e.g. under $30/month)?
   - Ask for details and report back so you can decide?

Once I have those, here's what I'd do:

---

## Step 1: Check gateway health

```bash
curl -s http://localhost:8090/health
```

Verify `phone` is `"connected"` and `call_state` is `"none"`.

## Step 2: Place the call

```bash
curl -s -X POST http://localhost:8090/call \
  -H "Content-Type: application/json" \
  -d '{
    "number": "+1XXXXXXXXXX",
    "goal": "Cancel my internet subscription. Do not accept retention offers — I want a full cancellation. Get a confirmation number for the cancellation and the date service will end.",
    "company": "Comcast",
    "caller_name": "<name on account>",
    "context": "Account number: XXXXXXXX. Name on account: <name>. Service address: <address>. If they ask for a PIN or last 4 of SSN, it is XXXX."
  }'
```

The `goal` and `context` fields would be filled in based on your answers above. For example, if you said "decline all retention offers," the goal would say exactly that. If you said "take it if under $30," the goal would reflect that condition.

## Step 3: Monitor the call

Poll every 5-10 seconds until the call ends:

```bash
curl -s http://localhost:8090/call/status
```

Wait for `state` to go from `ringing` -> `offhook` -> `idle`.

## Step 4: Get the result

```bash
curl -s http://localhost:8090/call/result
```

I'd then report back to you what happened -- whether the cancellation went through, any confirmation number, the effective date, and anything else relevant from the conversation.

---

So: what's the phone number, your account info, and how should the AI handle retention offers?
