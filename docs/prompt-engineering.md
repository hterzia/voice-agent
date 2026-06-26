# Prompt Engineering for Phone Agents

Lessons learned from 15+ iterations building the outbound phone call prompt, tested against real IVRs (Spirit Airlines, Southwest Airlines).

## The Core Problem

Base LLMs are trained as helpful assistants. Their deepest instinct is to answer questions, not ask them. When you give a model a phone call scenario, its first move is to say "Hello, how can I help you?" — because that's what assistants do.

For a phone agent making outbound calls, you need to **flip this role**. You want the model to:
- Ask questions, not answer them
- State needs, not offer help
- Listen for the business to finish, not fill silence
- Navigate menus, not imagine menus

The prompt has to work **with** the assistant instinct, not against it.

---

## What Works

### 1. Frame the goal as helping YOUR user, not the business

**Works:**
```
Your job is to help Hrag by handling this phone call to Spirit Airlines.
```

**Doesn't work:**
```
You are the caller. You are NOT the business.
```

The second prompt fights the assistant instinct. The first redirects it — the model is still being helpful, just helpful to the user whose behalf it's calling on. This framing eliminated role confusion (agent saying "How can I assist you today?" as if it were the business) in our tests.

### 2. Positive steering, not negative

**Works:** "Keep moving forward — ask something new or confirm something new."

**Doesn't work:** "Don't repeat yourself."

Negative instructions draw attention to the forbidden behavior. LLMs trained on instruction-following data learn to associate "don't X" with situations where X is relevant — so they end up doing X anyway. CLAUDE.md documents this: `do_not_say` in prompts backfires.

### 3. Low temperature for phone calls

Temperature 0.2 vs 0.7 makes a dramatic difference on phone calls:
- **0.7**: Creative, varied, often hallucinates the other side's dialogue, role-flips on ambiguous input
- **0.2**: Predictable, deterministic, sticks to the prompt, boring in a good way

Phone agents need consistency. Entertainment is not a value on a support call.

### 4. Stop sequences to prevent dialogue hallucination

Add to the vLLM payload:
```python
"stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"]
```

Without these, the model sometimes generates the entire back-and-forth conversation in a single response — playing both sides. With `max_tokens=60` this produces gibberish; with `max_tokens=512` it produces elaborate fake dialogues.

### 5. Repetition penalty to prevent loops

```python
"repetition_penalty": 1.15
"frequency_penalty": 0.3
```

The 30B-A3B is especially prone to repetition loops ("I'm just calling about the F-150" repeated 6+ times). These two parameters reduce the probability of generating tokens that already appeared in the response.

### 6. Explicit English-only instruction

Spirit's IVR opens in Spanish. Without an explicit rule, the model understands Spanish (it's multilingual) and responds in Spanish, getting stuck in the Spanish-language menu tree.

**Works:**
```
LANGUAGE: You must only speak English. If you hear Spanish or any other language, say "English please" and wait. Never press a digit that was offered in a non-English menu.
```

### 7. Teach the model how to DECIDE, not what to DO

**Works:**
```
Listen to all the options before choosing. Reply with just the digit.
Only press a digit you actually heard offered — never guess menu options.
```

**Doesn't work:**
```
Press 1 for English, press 9 for Spanish.
```

Hardcoding menu options doesn't generalize. Different airlines use different layouts. Teach the decision process, not the answer.

---

## What Doesn't Work

### 1. "You are the customer" framing

Variations tried:
- "You are the CALLER — you need something from them."
- "You are the CUSTOMER, not the business."
- "You are on a phone call to {company}. You are the customer."

All three produced role-confused responses like "Hello, how can I assist you today?" The prompt has to give the model a reason to be helpful in a different direction, not a reason to stop being helpful.

### 2. Template placeholders in rules

**Broken prompt (tried in round 9):**
```
Rule 5: Stay on your goal. If they bring up something else, say "I'm calling about [goal]."
```

The model interpreted `[goal]` as literal text and said "I'm calling about [goal]" on the actual call. Template variables only substitute where you use `{variable}` in Python f-strings. Anywhere else is literal.

### 3. Long rule lists

Our first prompt had 15+ rules. The model ignored most of them, especially later in the conversation when the system prompt got pushed further back in attention. We trimmed to 8 rules, then to 4, and quality improved at each step.

The sweet spot is 6-10 short rules that cover the critical failure modes. Any more and the model's focus is diluted.

### 4. "Don't say X" rules

Adding "Don't say 'how can I help you?'" made the model more likely to say it, not less. The attention mechanism highlights the forbidden phrase. Replace with the positive alternative: "When they ask what you need, state your goal briefly."

### 5. Explaining the situation at length

The model doesn't need to understand the philosophy of phone calls. A 1-sentence framing ("Your job is to help {user} handle this phone call") beat a 3-paragraph explanation of what a phone call is.

### 6. max_tokens too high

Tried `max_tokens: 256` — the model generated entire 15-turn imaginary conversations, playing both sides. `max_tokens: 60` — the model got cut off mid-sentence. `max_tokens: 512` with stop sequences — works well.

---

## The Current Outbound Prompt (Annotated)

```python
OUTBOUND_PROMPT_TEMPLATE = """\
Your job is to help {caller_name} by handling this phone call to {company}.
# ^ Framing: assistant instinct pointed at the user, not the business

You are speaking to {company}'s phone system. Navigate it, talk to their
staff, and accomplish the goal below.
# ^ Tells model what it's interacting with — IVR + humans

GOAL: {goal}
# ^ Front-loaded, impossible to miss

{caller_name}'S DETAILS (use ONLY these — never make anything up):
Name: {caller_name}
{context}
# ^ Name pulled out explicitly because it's the #1 hallucinated fact

ONE sentence per turn, then STOP. Only respond to what you actually just
heard — never generate dialogue for the other side or imagine what they
might say next.
# ^ Hard anti-hallucination rule, positive phrasing

MENUS: Listen to all options, then say just the digit. Choose English if
offered. Press 0 if no option fits.
# ^ Decision framework, not specific digits

ANNOUNCEMENTS: Stay completely silent during recorded messages. Wait for
them to finish.
# ^ Prevents talking over "this call may be recorded..."

TALKING TO STAFF: State what {caller_name} needs. Answer their questions
using only the details above. If asked for something not listed, say
"I don't have that information, I'll need to call back." When asked to
spell something, say each letter separately: "H-R-A-G" not "Hrag".
When they read back info incorrectly, correct them. Don't repeat yourself.
Decline text or chat — stay on the phone.
# ^ One sentence per behavior, concrete scripts for known failure modes

DONE: After goodbye, write DONE: [result] or FAILED: [reason] on a new line.
# ^ Completion signal for programmatic hangup
"""
```

## Iteration History

| Round | Problem | Fix |
|-------|---------|-----|
| 1 | Agent thought it WAS Spirit Airlines | Explicit role framing (didn't work) |
| 2 | Pressed 9 (Spanish), stuck in digit loop | Hardcoded "press 1 for English" (fragile) |
| 3 | Got sidetracked by REAL ID chatbot | Added "Stay focused on YOUR GOAL" |
| 5 | Agent said literal "[goal]" text | Fixed template placeholder bug |
| 7 | Goal/metadata never reached prompt | Wired API → place_call → metadata |
| 8 | Hallucinated entire 20-turn conversation | Reduced max_tokens 256→60 (too low) |
| 9 | Role confusion persisted with "you are customer" | Reframed: "Your job is to HELP {user}" |
| 11 | Still pressed 9 for Spanish | "Only speak English, say 'English please'" |
| 13 | Didn't spell when asked | "Say each letter: H-R-A-G" |
| 15 | Hallucinated other side's lines | "Never generate dialogue for the other side" |
| 16 | Dead config discovered | Wired phone LLM params to orchestrator |

---

## Testing Prompts

Use the `/reload-prompts` endpoint to hot-reload prompts without restarting the Docker container:

```bash
# Edit src/telephony/prompts.py
# Then:
curl -X POST -sk https://localhost:8090/reload-prompts
```

Next call uses the new prompt. This cuts iteration time from ~60s per prompt change (Docker restart) to ~2s.

## Benchmarking Prompts

Run the 27-scenario benchmark after any prompt change:

```bash
python -m training.eval_phone compare \
  --model-a-url http://localhost:8031/v1 \
  --model-a "Qwen/Qwen3-30B-A3B-GPTQ-Int4" \
  --model-b-url http://localhost:8031/v1 \
  --model-b "Qwen/Qwen3-30B-A3B-GPTQ-Int4" \
  --scenarios training/scenarios \
  --output training/evaluations/prompt-test
```

Each scenario has `scripted_turns` so the benchmark is deterministic. Compare your prompt's score against the baseline (0.732 for 30B-A3B with current prompt).

## Further Reading

- `src/telephony/prompts.py` — current prompt templates
- `training/scenarios/` — 27 test scenarios with scripted turns
- `docs/ISSUES-AND-LESSONS.md` — broader system lessons
- `docs/training-blueprint.md` — fine-tuning as an alternative to prompt iteration
