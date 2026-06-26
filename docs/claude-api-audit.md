# Claude / Anthropic API Integration Audit

> **⚠ Historical document.** The 4B-employee + 8B-supervisor + Sonnet-director architecture described below was retired on 2026-04-19 (see `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md`). Live calls now run on Gemma 4 E4B alone. This document is preserved for historical context on the training methodology.

**Date:** 2026-04-04

## Inventory Summary

There are **2 distinct Claude call shapes** in this codebase, plus **1 indirect consumer**. All use the official `anthropic` Python SDK (`AsyncAnthropic`). There are zero raw HTTP calls to Anthropic endpoints.

---

## Claude Call Shape 1 — Director Layer (Strategic Planning)

- **Location:** `src/llm/director.py:148-160` — method `_call_sonnet()`
- **Purpose:** Async strategic oversight for phone calls — pre-call planning (`plan_call`) and mid-call checkpoints (`checkpoint`). Never on the critical voice path.
- **Endpoint:** Anthropic Messages API (`client.messages.create`)
- **SDK or raw HTTP:** Official SDK — `anthropic.AsyncAnthropic`
- **Model:** `claude-sonnet-4-6` (configurable via `config/settings.yaml`)
- **Authentication:** API key from env var (default `ANTHROPIC_API_KEY`), read at `__init__` via `os.environ.get(api_key_env, "")`
- **Streaming:** No
- **Request schema:**

```json
{
  "model": "claude-sonnet-4-6",
  "max_tokens": 300,
  "system": "<PLANNING_PROMPT or CHECKPOINT_PROMPT>",
  "messages": [
    {"role": "user", "content": "<scenario text or conversation summary>"}
  ]
}
```

- **Headers:** Managed by SDK (Authorization: Bearer, anthropic-version, etc.)
- **Response handling:** `response.content[0].text` — raw text returned to caller. No JSON parsing at this layer (callers handle it).
- **Dependent features used:** None (no tool use, no images, no caching, no streaming)
- **System prompt source:** Two hardcoded constants — `PLANNING_PROMPT` (lines 18-31) and `CHECKPOINT_PROMPT` (lines 33-46)
- **Context assembly:** Single-turn only. `plan_call` sends the scenario string. `checkpoint` sends a conversation summary string. No history accumulation.
- **Retry/backoff:** None. Uses `asyncio.wait_for()` with configurable timeout (5s planning, 10s checkpoint). Circuit breaker opens after 5 consecutive failures (disables all further calls).
- **Error handling:** All exceptions caught and logged. Returns `None` on failure. System continues without director.
- **Cost/usage logging:** None. Only success/failure logged via `logging.info`/`logging.warning`.
- **Temperature:** Not set (SDK default)
- **Estimated migration difficulty:** **Easy** — simple single-turn, no streaming, no tool use, no history. Any chat completion API can replace it.

### Redacted sample request
```python
await client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=300,
    system="You are a phone call strategist...",
    messages=[{"role": "user", "content": "Scenario: Call auto dealer to schedule F-150 service appointment for Saturday morning."}],
)
```

### Redacted sample response
```json
{
  "content": [{"type": "text", "text": "{\"opening_strategy\": \"Greet and immediately state you need to schedule an F-150 service for Saturday\", \"anticipated_objections\": [\"Saturday slots full\", \"Need VIN first\"], \"fallback_if_stuck\": \"Ask for earliest available slot\", \"max_turns_before_escalate\": 12, \"success_criteria\": \"Confirmed appointment with date and time\"}"}],
  "model": "claude-sonnet-4-6",
  "role": "assistant",
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 142, "output_tokens": 87}
}
```

---

## Claude Call Shape 2 — Conversation Scoring (Training Pipeline)

- **Location:** `training/score.py:74-79` — function `score_conversation()`
- **Purpose:** Two-tier scoring of phone call transcripts for training data generation. Sonnet triages, Opus deep-scores failures.
- **Endpoint:** Anthropic Messages API (`client.messages.create`)
- **SDK or raw HTTP:** Official SDK — `anthropic.AsyncAnthropic`
- **Model:** Tier-1: `claude-sonnet-4-6`, Tier-2: `claude-opus-4-6` (both configurable via CLI args)
- **Authentication:** API key from `api_key` parameter or `os.environ.get("ANTHROPIC_API_KEY", "")`
- **Streaming:** No
- **Request schema:**

```json
{
  "model": "claude-sonnet-4-6",
  "max_tokens": 1000,
  "system": "<SCORING_PROMPT>",
  "messages": [
    {"role": "user", "content": "## Scenario\n...\n\n## Transcript\n[...]\n\n## Manager Guidance Log\n[...]"}
  ]
}
```

- **Headers:** Managed by SDK
- **Response handling:** `response.content[0].text` → `json.loads()` with fallback: if JSON parsing fails, regex extracts from markdown code block. If that fails too, returns `{"overall_score": 0.5, "raw_response": content}`.
- **Dependent features used:** None
- **System prompt source:** Hardcoded `SCORING_PROMPT` constant (lines 20-46)
- **Context assembly:** Single-turn. User message is assembled from `conversation["transcript"]`, `conversation["scenario"]`, and `conversation["manager_guidance"]` — all JSON-serialized inline.
- **Retry/backoff:** None. Single attempt per conversation.
- **Error handling:** Returns `{"overall_score": 0.0, "error": str(e)}` on any exception. Client closed in `finally` block.
- **Cost/usage logging:** None.
- **Temperature:** Not set (SDK default)
- **Two-tier routing:** `score_batch()` (line 133) routes scores below `tier2_threshold` (default 0.7) to tier-2 model for deeper evaluation.
- **Estimated migration difficulty:** **Easy** — same pattern as Shape 1. Single-turn, no streaming, no tool use. Any chat API works.

### Redacted sample request
```python
await client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1000,
    system="You are evaluating an AI phone agent's performance...",
    messages=[{"role": "user", "content": "## Scenario\nSchedule car service\n\n## Transcript\n[{\"role\": \"agent\", \"text\": \"Hi, I'd like to schedule...\"}, ...]\n\n## Manager Guidance Log\n[{\"intent\": \"booking\", \"confidence\": 0.8}]"}],
)
```

### Redacted sample response
```json
{
  "content": [{"type": "text", "text": "{\"overall_score\": 0.72, \"goal_achieved\": true, \"turn_scores\": [{\"turn\": 1, \"score\": 0.9, \"issue\": null}, {\"turn\": 2, \"score\": 0.5, \"issue\": \"repeated greeting unnecessarily\"}], \"critical_issues\": [], \"suggested_rewrites\": [{\"turn\": 2, \"original\": \"Hi again, how can I help?\", \"rewrite\": \"Great, what time works for you?\", \"reason\": \"Avoid redundant greeting\"}]}"}],
  "model": "claude-sonnet-4-6",
  "role": "assistant",
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 890, "output_tokens": 215}
}
```

---

## Indirect Consumer — Evaluation Pipeline

- **Location:** `training/eval_phone.py:96-97` — function `compare_models()`
- **Purpose:** Model A/B comparison and regression testing. Calls `score_conversation()` from Shape 2.
- **Not a distinct call shape** — uses Shape 2 verbatim via import.
- **Default scoring model:** `claude-sonnet-4-6` (line 58)

---

## Environment Variables & Config Keys

| Key | Type | Location | Default |
|-----|------|----------|---------|
| `ANTHROPIC_API_KEY` | Env var | `src/llm/director.py:78`, `training/score.py:61` | `""` (empty string) |
| `director.enabled` | YAML | `config/settings.yaml:93` | `true` in YAML, `False` in code default |
| `director.model` | YAML | `config/settings.yaml:94` | `claude-sonnet-4-6` |
| `director.api_key_env` | YAML | `config/settings.yaml:95` | `ANTHROPIC_API_KEY` |
| `director.planning_timeout_s` | YAML | `config/settings.yaml:96` | `5` |
| `director.checkpoint_timeout_s` | YAML | `config/settings.yaml:97` | `10` |
| `director.confidence_threshold` | YAML | `config/settings.yaml:98` | `0.4` |
| `director.max_strategic_notes` | YAML | `config/settings.yaml:99` | `5` |

Env var override pattern: `VA_DIRECTOR__MODEL=claude-sonnet-4-6`

---

## Dependency Map

```
Phone Call (src/telephony/)
  └─ create_providers() (src/providers.py:46-57)
       └─ SupervisedLLMProvider (src/llm/supervisor.py)
            └─ DirectorLayer (src/llm/director.py)
                 └─ AsyncAnthropic.messages.create()  ← CALL SHAPE 1

Training Pipeline (training/)
  ├─ training/score.py
  │    └─ score_conversation() / score_batch()
  │         └─ AsyncAnthropic.messages.create()  ← CALL SHAPE 2
  └─ training/eval_phone.py
       └─ compare_models() / RegressionSuite.run()
            └─ score_conversation()  ← uses CALL SHAPE 2
```

---

## Migration Assessment

### Easiest to replace/proxy

**Both call shapes are trivially portable.** They share these migration-friendly characteristics:
- Single-turn messages (no multi-turn history)
- No streaming
- No tool use / function calling
- No image/PDF input
- No prompt caching
- No Anthropic-specific features (batches, computer use, etc.)
- Simple JSON-in, text-out pattern
- Temperature not explicitly set (uses defaults)

To migrate either shape to OpenAI, Gemini, or any OpenAI-compatible API:
1. Replace `anthropic.AsyncAnthropic` with the target SDK client
2. Map `system=` parameter to the target's system prompt format
3. Parse `response.choices[0].message.content` instead of `response.content[0].text`
4. Done. No structural changes needed.

### Hardest to migrate

Nothing. There are no Anthropic-specific features in use. The entire integration is two simple `messages.create()` calls with system prompts. A thin adapter function (~10 lines) could abstract the SDK away entirely.

### Concise Inventory

| # | File | Function | Model | max_tokens | Use | Streaming | Migration |
|---|------|----------|-------|------------|-----|-----------|-----------|
| 1 | `src/llm/director.py` | `_call_sonnet()` | sonnet-4-6 | 300 | Real-time strategic oversight | No | Trivial |
| 2 | `training/score.py` | `score_conversation()` | sonnet-4-6 / opus-4-6 | 1000 | Offline training scoring | No | Trivial |
