# LLM Sampling Parameters for Phone Calls

Reference for every inference parameter that affects phone call quality. These defaults are applied in `src/pipeline/orchestrator.py` when `phone_mode=True`.

## Current Phone Call Params

```python
{
    "temperature": 0.2,           # phone.llm_temperature in settings.yaml
    "max_tokens": 512,            # phone.llm_max_tokens in settings.yaml
    "top_p": 0.85,
    "repetition_penalty": 1.15,
    "frequency_penalty": 0.3,
    "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
    "chat_template_kwargs": {"enable_thinking": False},
}
```

## Parameter Guide

### `temperature`: 0.2

Controls randomness in token selection. Lower = more deterministic.

- **0.0**: Greedy decoding. Risk: MoE models can degenerate into loops at temperature 0.
- **0.2**: Sweet spot for phone calls. Predictable, follows instructions, no hallucination.
- **0.4-0.6**: Acceptable for friendly chat but too creative for structured phone tasks.
- **0.7** (default for web): Too creative for phones. Model hallucinates, role-flips.

**What breaks at higher temperature:**
- Role confusion ("How can I assist you today?")
- Hallucinated dialogue for the other party
- Made-up facts (fake confirmation codes, names)

### `max_tokens`: 512

Maximum tokens in the LLM response.

- **60**: Too short. Every response gets truncated mid-word. This was the dead-config bug.
- **256**: OK for short exchanges but can cut off multi-sentence responses.
- **512**: Allows for complete responses including confirmation readbacks, goodbyes.
- **1024+**: With stop sequences, this is fine. Without them, model generates fake multi-turn conversations.

**Relationship to max_model_len:** The 30B-A3B container runs with `--max-model-len 4096`. With ~300 token system prompt + conversation history, you have ~3500 tokens of context + response budget. 512 for response leaves plenty.

### `top_p`: 0.85

Nucleus sampling — cuts off the tail of unlikely tokens.

- **Unset**: Uses server default (often 1.0 = no filtering).
- **0.85**: Trims bottom 15% of probability mass. Rare tokens (offensive content, random model hiccups) are excluded.
- **0.95**: Standard default for creative writing. Too loose for phone agents.

Combined with low temperature, top_p 0.85 provides a safety net — even if temperature-sampled tokens would go off-script, top_p prevents the most unlikely ones.

### `repetition_penalty`: 1.15

Penalizes tokens that already appeared in the response. Values >1 reduce probability.

- **1.0**: Off. Model may loop ("I'm just calling about the truck" repeated 6 times).
- **1.05-1.1**: Light touch, good for natural writing.
- **1.15**: Phone-appropriate. Prevents the "stuck in a phrase" failure mode.
- **1.3+**: Too aggressive, breaks normal repetition ("thank you" repeated at start of turns).

This addresses a known failure mode documented in our regression suite (F-150 loop, pink moon loop).

### `frequency_penalty`: 0.3

Complements repetition_penalty. Penalizes tokens proportional to how many times they appear.

- **0.0**: Off.
- **0.3**: Light discouragement of over-used tokens. Prevents the model from leaning on one phrase repeatedly across turns.
- **0.5+**: Can make responses feel unnatural ("said" replaced with "uttered", "declared", etc.).

### `stop` sequences

vLLM and Anthropic both support stop sequences. When the model generates any of these strings, generation halts immediately.

```python
"stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
```

These prevent the model from generating both sides of the conversation. Without them, long-max_tokens responses sometimes include imaginary dialogue from the other party.

**Why newline prefix:** Only catches these when they appear as speaker labels at the start of a line, not inside normal sentences.

### `chat_template_kwargs.enable_thinking`: False

Qwen3 models support a "thinking" mode where they produce `<think>...</think>` blocks before responding.

- **True**: Adds 200-500ms latency, produces reasoning tokens the caller never hears (they go to /dev/null on the TTS side).
- **False**: Required for phone calls. No thinking tokens, immediate response start.

This is critical — without it, Qwen3-30B-A3B produces:
```xml
<think>
Okay, the user said hello. I should respond with a greeting...
</think>
Hello! How can I help you?
```

And the pipeline waits 500ms for the thinking before TTS starts.

## What About ASR?

ASR uses different params:

```python
{
    "max_tokens": 512,
    "temperature": 0.0,  # Greedy — there's exactly one correct transcription
}
```

Speech recognition isn't creative — there's a ground truth transcript. Use `temperature: 0.0` for greedy decoding.

## What About TTS?

TTS has its own sampling (for voice synthesis variance):

```python
{
    "temperature": 0.6,
    "top_k": 50,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
}
```

These control voice prosody, not content. Configured via the Qwen3 TTS server's CLI args (`--temperature`, `--top-k`, etc. in `docker-compose.yml`).

## Testing Your Params

Use the /reload-prompts endpoint isn't enough for sampling changes — those are in code, not config:

```bash
# Edit src/pipeline/orchestrator.py (the _extra dict around line 350)
# OR edit config/settings.yaml (phone.llm_temperature, phone.llm_max_tokens)
docker restart voice-agent-phone
```

## Validation: Do Params Actually Apply?

**Common bug:** Params defined in config but never read (the "dead config" pattern). To verify your changes took effect:

```bash
# Watch the orchestrator log for the actual values sent
docker logs voice-agent-phone --follow 2>&1 | grep -i "temperature\|max_tokens"
```

Or add a debug log in `orchestrator.py` just before the LLM call:
```python
log.info("LLM params: temp=%.2f max_tokens=%d", self._llm_temperature, self._llm_max_tokens)
```

## Model-Specific Notes

### Qwen3-30B-A3B (current primary)
- Sensitive to repetition — penalty 1.15 essential
- Thinking mode adds latency — always disable
- Responds well to structured prompts with clear rules
- Benchmark score with these params: 0.732

### Qwen3-4B-Instruct-2507 (deprecated fallback)
- Less capable, needs more explicit prompting
- Can handle lower temperature (0.1) without degenerating
- Benchmark score (historical): 0.461 unsupervised, 0.740 with 8B supervisor (supervisor retired 2026-04-19)

### Claude Sonnet (cloud alternative)
- Same sampling principles apply
- top_p supported, stop_sequences supported
- No repetition_penalty (Claude is much less prone to loops)
- Latency: ~1s first token (vs ~50ms local)
- Benchmark score: 0.796

## Further Reading

- `config/settings.yaml` — phone config section
- `src/pipeline/orchestrator.py` — where params are applied
- `src/llm/vllm_client.py` — how params reach vLLM
- `docs/prompt-engineering.md` — prompt iteration lessons
- `docs/model-comparison.md` — 30B vs Sonnet benchmarks
