# Smart Phone Agent — Four-Tier Intelligence Architecture

> **⚠ Historical document.** The 4B-employee + 8B-supervisor + Sonnet-director architecture described below was retired on 2026-04-19 (see `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md`). Live calls now run on Gemma 4 E4B alone. This document is preserved for historical context on the training methodology.

**Date**: 2026-04-03
**Status**: Design
**Author**: Hrag + Claude

## Problem

The voice phone agent produces poor results on complex calls. Analysis of 27 real call transcripts revealed:
- Repetition loops (agent stuck repeating one phrase, 3/22 calls)
- Hallucination (inventing facts despite explicit instructions, 2/22 calls)
- No goal execution (vague chat instead of task, 9/22 calls)
- Operator injection getting stuck in loops (1/22 calls)

The root cause: a single 14B model doing everything — reasoning, state tracking, conversation, and compliance — is not smart enough for complex phone interactions and not fast enough for natural voice latency.

## Solution

Replace the single LLM with a four-tier intelligence hierarchy where each tier operates at its natural speed:

```
Opus (offline batch)         — training, deep scoring, DPO pairs
  Sonnet (async, API)        — strategic planning, event-driven checkpoints
    8B Manager (inline, GPU)  — per-turn guidance, ~300ms
      4B Employee (GPU)       — talks on calls, ~50ms
```

Each tier has a distinct latency/capability tradeoff. Removing any one degrades the system in ways the adjacent tiers cannot compensate for.

## Architecture

### GPU Layout

| GPU | Service | Model | Port | VRAM |
|-----|---------|-------|------|------|
| 0 | ASR | Qwen3-ASR-1.7B (BF16) | 8003 | ~4GB |
| 0 | TTS | Qwen3-TTS-1.7B + LoRA (BF16) | 8013 | ~4GB |
| 1 | Employee LLM | Qwen3-4B (FP16) + speculative 0.6B | 8011 | ~10GB |
| 2 | Manager LLM | Qwen3-8B-AWQ | 8021 | ~8GB |
| 3 | Training | LoRA fine-tuning, self-play | — | 32GB |

### Tier 1: Employee (Qwen3-4B, GPU 1)

The fast talker. Generates conversational responses at ~150+ tok/s. Fine-tuned specifically for phone conversations via SFT, DPO, and SPIN.

- Runs with speculative decoding (Qwen3-0.6B draft model) for 1.5-2x speedup
- Prefix caching enabled
- Receives structured guidance from the 8B manager as a system message each turn
- Must work standalone when supervisor is unavailable (graceful degradation)
- Response time: ~50-80ms for a 15-word phone response

### Tier 2: Manager (Qwen3-8B-AWQ, GPU 2)

The inline supervisor. Runs before every employee response. Produces compact structured JSON via vLLM guided generation (/no_think mode).

**Structured output schema (~40 tokens):**

```json
{
  "t": 8,
  "gp": 0.6,
  "ci": "wants name for booking",
  "cm": 2,
  "confirmed": "date=Wed,time=noon",
  "pending": "name",
  "approach": "be direct, ask for name",
  "summary": "Caller confirmed Wed noon, any barber. Need name.",
  "flags": 5,
  "confidence": 0.8
}
```

Fields:
- `t` — turn number
- `gp` — goal progress (0.0-1.0)
- `ci` — caller intent (what the human actually means right now)
- `cm` — caller mood (0=hostile, 1=frustrated, 2=neutral, 3=cooperative, 4=enthusiastic)
- `confirmed` — what has been agreed upon
- `pending` — what still needs to be accomplished
- `approach` — positive steering for the 4B (never "don't say X" — use positive framing)
- `summary` — rolling conversation summary (used by Sonnet, replaces raw history)
- `flags` — bit flags: 1=loop_risk, 2=hallucination_risk, 4=caller_wants_to_end, 8=goal_complete
- `confidence` — 0.0-1.0, triggers Sonnet escalation when low

**The 4B sees this formatted as:**

```
[Coach] Turn 8 | Progress: 60% | Mood: neutral
Caller means: wants name for booking
Confirmed: date=Wed, time=noon
Still need: name
Approach: be direct, ask for name
```

**Latency budget:** ~40 tokens at ~120 tok/s (8B-AWQ on 5090) = ~330ms. With a 300ms timeout, falls back to previous guidance if slow.

**Circuit breaker:** After 3 consecutive timeouts, auto-switch to async mode for the rest of the call. Log warning, alert operator console.

**Trained via QLoRA** on two signal sources:
- Sonnet's strategic outputs (teaches it to think ahead)
- Opus's retroactive corrections (teaches it to learn from mistakes)

### Tier 3: Director (Claude Sonnet, Anthropic API)

Async strategic layer. Not on the critical voice path. Paged by the 8B manager's signals, not on a fixed cadence.

**Four functions:**

**A. Call planning (outbound only, pre-call)**

Before an outbound call dials, Sonnet generates a call strategy:

```json
{
  "opening_strategy": "State name and purpose immediately",
  "anticipated_objections": ["no availability", "need to call back"],
  "fallback_if_stuck": "Ask for callback time or transfer",
  "max_turns_before_escalate": 15,
  "success_criteria": "Appointment confirmed with date, time, name"
}
```

Blocks for up to 5 seconds. On timeout, call proceeds without a plan. For inbound calls, skip pre-call planning — the first event-driven checkpoint serves as initial strategic input.

**B. Event-driven checkpoints**

Triggered when the 8B signals, not on a fixed turn count:

```
Page Sonnet when ANY of:
  - 8B confidence < 0.4
  - Conversation topic shift detected
  - Customer mood drops to hostile/frustrated
  - N turns since last checkpoint (floor, not primary trigger)
```

Sonnet receives the 8B's running summary (not raw transcript — caps input context, reduces cost). Returns strategic adjustments that the 8B incorporates into its next guidance cycle.

Response arrives 1-2 turns later. This is acceptable for strategic guidance (tone adjustments, approach changes) but not for tactical responses. The 8B's prompt includes explicit instruction to ignore stale strategic notes that no longer apply.

**C. Dynamic persona tuning**

When conversation dynamics change, Sonnet can rewrite the 4B's system prompt mid-call — making the agent more concise for impatient callers, warmer for chatty ones. This meta-reasoning is beyond the 8B's capability.

**D. Live training signal generation**

Flags individual turns in real-time as positive/negative training examples with brief annotations. Queued for the next fine-tuning run. Distinct from Opus's role (conversation-level scoring) — Sonnet provides turn-level signal.

**Failure handling:**
- 5s timeout for pre-call planning, 10s for checkpoints
- Circuit breaker after N consecutive API failures
- All functions return None on failure — system works fine without Sonnet
- Sonnet is a nice-to-have, never a dependency

**Cost:** ~$0.01-0.03 per call at current Sonnet pricing.

### Tier 4: Judge (Claude Opus, Anthropic API)

Offline batch processing. No latency constraint.

**Three functions:**

**A. Tier-2 scoring**

Sonnet handles tier-1 triage (pass/fail, tag failure mode, per-turn 1-5 scores) immediately after each call. Opus receives only the 30-40% of conversations that are ambiguous or failed — the cases where its superior judgment changes the training signal.

This two-tier approach cuts Opus scoring costs by ~50%.

**B. DPO pair generation**

For bad turns in failed conversations, Opus generates high-quality rewrites. Rewrites are constrained to the 4B's style (Opus receives examples of the 4B's good outputs as anchors) to avoid DPO pairs that are outside the 4B's capability frontier.

**C. 8B retroactive corrections**

When Opus identifies that the 4B went wrong at turn N, it examines the 8B manager's guidance at turn N. If the guidance was also wrong (e.g., "proceed to next topic" when it should have been "confirm understanding"), Opus generates a corrected guidance pair. This becomes training data for the 8B manager.

**Cost:** ~$0.03-0.08 per scored conversation (only 30-40% of calls routed here).

## Integration

### SupervisedLLMProvider

The supervisor wraps the LLM provider. The orchestrator, ASR, TTS, VAD — nothing changes. The supervisor is invisible to everything except the LLM layer.

```python
class SupervisedLLMProvider:
    """Wraps a fast LLM with a supervisor + director for guided responses.
    
    Implements the full LLMProvider protocol by delegating all methods
    to the employee, intercepting only chat_stream to inject guidance.
    """

    # JSON schema enforced via vLLM guided_json parameter
    GUIDANCE_SCHEMA = {
        "type": "object",
        "properties": {
            "t": {"type": "integer"},
            "gp": {"type": "number"},
            "ci": {"type": "string"},
            "cm": {"type": "integer"},
            "confirmed": {"type": "string"},
            "pending": {"type": "string"},
            "approach": {"type": "string"},
            "summary": {"type": "string"},
            "flags": {"type": "integer"},
            "confidence": {"type": "number"},
        },
        "required": ["t", "gp", "ci", "approach", "confidence"],
    }

    def __init__(self, employee, supervisor_url, supervisor_model, director,
                 mode="inline", timeout_ms=300, circuit_breaker_threshold=3):
        self.employee = employee          # 4B LLMProvider
        self.supervisor_url = supervisor_url  # 8B vLLM endpoint
        self.supervisor_model = supervisor_model
        self.director = director          # DirectorLayer (Sonnet) or None
        self._initial_mode = mode         # preserved for reset between calls
        self.mode = mode                  # "inline" | "async" | "off"
        self._timeout = timeout_ms / 1000.0
        self._circuit_threshold = circuit_breaker_threshold
        self._last_guidance = None
        self._pending_task = None
        self._consecutive_failures = 0

    def reset(self):
        """Reset per-call state. Called at start of each new call."""
        self.mode = self._initial_mode
        self._last_guidance = None
        self._consecutive_failures = 0
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()
        self._pending_task = None

    async def chat_stream(self, messages, **kwargs):
        # Get supervisor guidance
        if self.mode == "inline":
            guidance = await self._get_guidance_with_timeout(messages)
        elif self.mode == "async":
            guidance = self._last_guidance
            self._schedule_guidance(messages)
        else:
            guidance = None

        # Inject guidance into messages for the employee
        if guidance:
            messages = self._inject_guidance(messages, guidance)
            # Event-driven: page Sonnet if confidence is low
            if (self.director and 
                    guidance.get("confidence", 1.0) < 0.4):
                asyncio.create_task(
                    self.director.checkpoint(guidance.get("summary", ""))
                )

        async for token in self.employee.chat_stream(messages, **kwargs):
            yield token

    async def cancel(self):
        """Cancel employee + any in-flight supervisor request."""
        await self.employee.cancel()
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()

    async def close(self):
        """Delegate to employee."""
        await self.employee.close()

    def get_timings(self):
        """Delegate to employee, add supervisor timing."""
        return self.employee.get_timings()

    async def _get_guidance(self, messages):
        """Call the 8B supervisor via vLLM with guided_json."""
        # Build supervisor prompt with conversation history
        supervisor_messages = self._build_supervisor_prompt(messages)
        
        async with aiohttp.ClientSession() as session:
            resp = await session.post(
                f"{self.supervisor_url}/chat/completions",
                json={
                    "model": self.supervisor_model,
                    "messages": supervisor_messages,
                    "max_tokens": 100,
                    "temperature": 0.1,
                    "guided_json": self.GUIDANCE_SCHEMA,
                },
            )
            data = await resp.json()
        
        content = data["choices"][0]["message"]["content"]
        guidance = json.loads(content)
        self._last_guidance = guidance
        self._consecutive_failures = 0
        return guidance

    async def _get_guidance_with_timeout(self, messages):
        try:
            return await asyncio.wait_for(
                self._get_guidance(messages), timeout=self._timeout
            )
        except (asyncio.TimeoutError, Exception) as e:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._circuit_threshold:
                log.warning("Supervisor circuit breaker: switching to async")
                self.mode = "async"
            return self._last_guidance

    def _schedule_guidance(self, messages):
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()
        self._pending_task = asyncio.create_task(self._update_guidance(messages))
        self._pending_task.add_done_callback(self._handle_guidance_error)

    async def _update_guidance(self, messages):
        self._last_guidance = await self._get_guidance(messages)

    def _handle_guidance_error(self, task):
        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            log.warning("Background supervisor guidance failed: %s", exc)

    def _inject_guidance(self, messages, guidance):
        """Format guidance as a system message for the employee."""
        coach = (
            f"[Coach] Turn {guidance.get('t', '?')} | "
            f"Progress: {int(guidance.get('gp', 0) * 100)}% | "
            f"Mood: {guidance.get('cm', 2)}\n"
            f"Caller means: {guidance.get('ci', 'unknown')}\n"
        )
        if guidance.get("confirmed"):
            coach += f"Confirmed: {guidance['confirmed']}\n"
        if guidance.get("pending"):
            coach += f"Still need: {guidance['pending']}\n"
        coach += f"Approach: {guidance.get('approach', 'be helpful')}"

        # Insert after the system prompt, before conversation history
        return [messages[0], {"role": "system", "content": coach}] + messages[1:]
```

### DirectorLayer

```python
class DirectorLayer:
    """Async strategic layer using Sonnet."""

    def __init__(self, anthropic_client):
        self.client = anthropic_client
        self.call_plan = None
        self.strategic_notes = []
        self._circuit_open = False

    async def plan_call(self, scenario):
        """Pre-call planning. Outbound only. Returns None on failure."""
        if self._circuit_open:
            return None
        try:
            self.call_plan = await asyncio.wait_for(
                self._call_sonnet(PLANNING_PROMPT, scenario), timeout=5.0
            )
        except (asyncio.TimeoutError, Exception):
            self.call_plan = None
        return self.call_plan

    async def checkpoint(self, conversation_summary):
        """Event-driven checkpoint. Runs async."""
        if self._circuit_open:
            return
        try:
            note = await asyncio.wait_for(
                self._call_sonnet(CHECKPOINT_PROMPT, conversation_summary),
                timeout=10.0
            )
            self.strategic_notes.append(note)
            # Sliding window — keep only the most recent notes
            if len(self.strategic_notes) > self._max_notes:
                self.strategic_notes = self.strategic_notes[-self._max_notes:]
        except (asyncio.TimeoutError, Exception):
            pass  # Non-critical, proceed without

    def get_context_for_manager(self):
        return {
            "call_plan": self.call_plan,
            "latest_note": self.strategic_notes[-1] if self.strategic_notes else None,
        }
```

### Provider Factory

Wiring happens in `create_providers()`:

```python
def create_providers(config):
    vad = create_vad(config.vad)
    asr = create_asr(config.asr)
    llm = create_llm(config.llm)  # 4B employee
    tts = create_tts(config.tts)

    director = None
    if config.director.enabled:
        director = DirectorLayer(anthropic_client=create_anthropic_client())

    if config.supervisor.enabled and config.supervisor.mode != "off":
        llm = SupervisedLLMProvider(
            employee=llm,
            supervisor_url=config.supervisor.url,
            director=director,
            mode=config.supervisor.mode,
        )

    return vad, asr, llm, tts
```

### Operator Console Interaction

Priority hierarchy:
1. **Operator commands override supervisor guidance** (human has final say)
2. **Operator takeover pauses supervisor** (don't waste compute, avoid contradictions)
3. **Operator steer commands forwarded to supervisor context** so the 8B adjusts guidance accordingly instead of fighting the operator

The telephony gateway manages supervisor mode as part of call state, toggling it off during takeover.

### Configuration

`config.llm` points to the employee model (4B or 14B during migration).
`config.supervisor` points to the manager model (8B).
`config.director` configures the Sonnet strategic layer.

```yaml
# config/settings.yaml
llm:
  url: http://localhost:8011/v1   # Employee: 4B (or 14B during Phase 1)
  model: Qwen/Qwen3-4B
  temperature: 0.7

supervisor:
  enabled: true
  mode: inline              # inline | async | off
  url: http://localhost:8021/v1   # Manager: 8B on GPU 2
  model: Qwen/Qwen3-8B-AWQ
  timeout_ms: 300
  circuit_breaker_threshold: 3
  prompt_template: null     # optional override for supervisor system prompt

director:
  enabled: true
  model: claude-sonnet-4-6
  api_key_env: ANTHROPIC_API_KEY  # read from environment
  planning_timeout_s: 5
  checkpoint_timeout_s: 10
  confidence_threshold: 0.4
  max_strategic_notes: 5    # sliding window, discard oldest

scoring:
  tier1_model: claude-sonnet-4-6
  tier2_model: claude-opus-4-6
  tier2_threshold: 0.7
```

**Pydantic config models** (added to `src/config.py`):

```python
class SupervisorConfig(BaseModel):
    enabled: bool = False
    mode: Literal["inline", "async", "off"] = "inline"
    url: str = "http://localhost:8021/v1"
    model: str = "Qwen/Qwen3-8B-AWQ"
    timeout_ms: int = 300
    circuit_breaker_threshold: int = 3
    prompt_template: str | None = None

class DirectorConfig(BaseModel):
    enabled: bool = False
    model: str = "claude-sonnet-4-6"
    api_key_env: str = "ANTHROPIC_API_KEY"
    planning_timeout_s: int = 5
    checkpoint_timeout_s: int = 10
    confidence_threshold: float = 0.4
    max_strategic_notes: int = 5

class ScoringConfig(BaseModel):
    tier1_model: str = "claude-sonnet-4-6"
    tier2_model: str = "claude-opus-4-6"
    tier2_threshold: float = 0.7
```

**Note**: This is the first cloud API dependency in the project. The Anthropic API key is read from the environment (`ANTHROPIC_API_KEY`). Director and scoring are non-critical — the system works fully offline when disabled. CLAUDE.md should be updated to reflect this optional cloud dependency.

## Training Pipeline

### Data Sources

| Source | Volume | Speed | Purpose |
|--------|--------|-------|---------|
| Text-to-text self-play | 5,000-10,000 convos | ~500-2000/hour | Bulk SFT data |
| Audio pipeline self-play | ~1,000 convos (calibration) | ~50-100/hour | ASR noise model |
| Real call replay | 27+ transcripts (growing) | N/A | Highest-value DPO pairs |
| Sonnet live signals | Per-call annotations | Real-time | Turn-level training flags |

Self-play uses 80% 8B-as-human (free, fast) and 20% Sonnet-as-human (adversarial, hard scenarios). Sonnet generates scenarios reactively based on live call failure patterns.

### Training the 4B Employee

Three sequential phases per training cycle:

1. **SFT** — Learn correct patterns from high-scoring conversations. Includes 8B manager's chain-of-thought reasoning (Orca pattern) so the 4B learns why, not just what. Curriculum: start with clean text, gradually increase ASR noise to 20%. Max training sequence length: 2048 tokens (truncate older turns, keep manager reasoning for recent turns).

2. **LoRA merge** — Merge SFT LoRA weights into base model before DPO. DPO trains a fresh LoRA on the merged SFT checkpoint. Stacking LoRA-on-LoRA is not well supported by training frameworks (TRL, Axolotl).

3. **DPO** — Learn from mistakes. Opus rewrites of bad turns, constrained to the 4B's style. Lower learning rate (5e-6) to avoid catastrophic forgetting.

4. **SPIN** (iteration 2+ only) — Self-play against previous model version. Skipped on the first training cycle (no previous model exists). Iteratively raises the bar. Monitor win rate between versions — stop if 45-55% (signal is noise).

### Training the 8B Manager

QLoRA fine-tuning on two complementary signals:

- **Sonnet's strategic outputs** — (conversation context → strategic assessment) pairs. Teaches the 8B to think ahead.
- **Opus's retroactive corrections** — (conversation at turn N → corrected guidance) pairs. When Opus identifies the 4B went wrong at turn N, check if the 8B's guidance was also wrong. Teaches the 8B to learn from mistakes.

Even modest 8B improvements compound through every subsequent 4B training cycle — this is the highest-leverage intervention in the pipeline.

### Evaluation

**Scenario evaluation:** Fresh self-play with new model vs baseline, scored by Opus. Per-category breakdown (standard, adversarial, ASR-stress, multi-step, recovery, edge-cases).

**Regression tests:** Real failed call transcripts as permanent gatekeepers:
- F-150 repetition loop (recordings/2026-04-01_23-18-48)
- Pink moon infinite repeat (recordings/2026-04-02_01-52-48)
- No-goal vague chat (recordings/2026-04-02_14-54-14)
- All future production failures added automatically

**A new model does not deploy if any regression test fails.**

### Scoring Pipeline

```
Call completes
  → Sonnet tier-1 triage (pass/fail, per-turn scores, failure tags)
    → If score >= 0.8: use good turns for SFT
    → If score 0.5-0.8: route to Opus for targeted rewriting of weak turns (DPO)
    → If score < 0.5: route to Opus for full deep scoring + DPO pairs + 8B corrections
    → All scored conversations archived with metadata for dedup
```

### Distillation Cascade

Long-term capability flow:

**Phase 1:** Sonnet generates strategic data → 8B learns strategic reasoning via QLoRA.
**Phase 2:** 8B (now smarter) generates strategic data at volume → 4B internalizes common patterns via SFT.
**Phase 3:** Sonnet's live role shrinks to ~5-10% of calls. Role shifts from live support to training infrastructure (scenario generation, adversarial self-play, quality monitoring).

## Migration Path

**Phase 1: Add supervisor alongside existing 14B**
- Deploy 8B on GPU 2
- Wrap existing 14B with SupervisedLLMProvider
- Test with mode: off → async → inline
- Validate supervision improves call quality before changing anything else

**Phase 2: Swap 14B → 4B employee**
- Deploy 4B on GPU 1
- Compare: supervised 4B vs unsupervised 14B
- Must perform at least as well on the regression suite

**Phase 3: Add Sonnet director layer**
- Enable pre-call planning for outbound
- Enable event-driven checkpoints
- Add tier-1 scoring post-call

**Phase 4: Start training loop**
- Audio pipeline calibration (~1000 conversations)
- Bulk text-to-text self-play (5000+ conversations)
- Score with Sonnet (tier-1) → Opus (tier-2)
- First SFT + DPO fine-tuning iteration
- Evaluate and deploy if improved

**Phase 5: Continuous improvement**
- SPIN iterations on the 4B
- QLoRA iterations on the 8B
- Regression tests gate every deployment
- Sonnet generates scenarios targeting current weaknesses

## Cost Estimates

| Component | Per-call cost | Daily (100 calls) |
|-----------|--------------|-------------------|
| Local models (4B + 8B) | Free | Free |
| Sonnet (live) | ~$0.01-0.03 | ~$1-3 |
| Sonnet (tier-1 scoring) | ~$0.01 | ~$1 |
| Opus (tier-2 scoring, 35% of calls) | ~$0.05-0.10 | ~$2-4 |
| **Total API cost** | | **~$4-8/day** |

Training costs (periodic, not per-call):
- Opus scenario generation: ~$5-10 per batch of 100 scenarios
- Opus DPO pair generation: ~$10-20 per training run
- Sonnet adversarial self-play: ~$5-10 per 1000 conversations
- GPU training time: free (local GPU 3)

## Open Questions

1. **Speculative decoding on 5090 with AWQ**: vLLM compatibility needs benchmarking before committing to the latency budget.
2. **4B context window**: Long calls (20+ turns) with injected guidance fill context fast. The 8B's rolling summary helps, but may need a sliding window strategy.
3. **8B fine-tuning ceiling**: QLoRA on AWQ-quantized models has quality limits. May need to fine-tune FP16 and requantize.
4. **Sonnet as adversarial caller**: Quality of Sonnet-generated adversarial personas needs validation against real hard calls.
