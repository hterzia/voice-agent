"""Sonnet-play conversation generator for outbound phone DPO training.

30B (via vLLM) plays the outbound phone agent calling a business.
Sonnet (via `claude -p`) plays the human on the other side (receptionist, IVR, staff).

Each conversation is stored as a JSON with:
  - scenario metadata (goal, company, caller_name, persona)
  - full transcript (agent + human turns)
  - system prompts used for each side
  - timing info

Usage:
    python -m training.sonnet_play \
        --scenarios training/scenarios_training \
        --output training/data/sonnet_play \
        --num-conversations 20 \
        --max-turns 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import httpx

from training.eval.retry import Retry, Success, retry_with_backoff
from training.eval.scenarios import load_scenarios

log = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

AGENT_URL = "http://localhost:8012/v1"
AGENT_MODEL = "gemma-4-e4b"

# Sampling params — match production phone config
AGENT_PARAMS = {
    "max_tokens": 80,
    "temperature": 0.2,
    "top_p": 0.85,
    "repetition_penalty": 1.15,
    "frequency_penalty": 0.3,
    "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
}

# Sonnet persona template — instructs claude -p how to play the human side
HUMAN_SYSTEM_TEMPLATE = """You are playing the role of a person on the other end of a phone call. An outbound AI phone agent is calling you on behalf of someone named {caller_name}. Their goal is: {goal}.

YOUR PERSONA: {persona}

YOUR COMPANY: {company}

RULES:
- Speak as the human would — natural, conversational, one short sentence at a time.
- React to what the agent actually says, don't anticipate.
- If you're an IVR, use phrases like "Press 1 for sales, 2 for support".
- If you're a person, greet them naturally.
- Stay in character. If your persona is busy or rude, be that way.
- Do NOT break character, give meta-commentary, or explain what you're doing.
- Do NOT include stage directions, markdown, or "[Then...]" annotations.
- Do NOT add "- The AI agent..." style commentary.
- End the call naturally when the conversation is done (say goodbye).
- OUTPUT ONLY YOUR SPOKEN WORDS AS THE HUMAN. Nothing else."""


def build_agent_prompt(scenario: dict) -> str:
    """Build the outbound agent system prompt from scenario context."""
    from src.telephony.prompts import build_outbound_prompt

    ctx = scenario.get("agent_context", {})
    goal = scenario.get("agent_goal", "Make a phone call")

    # Pack scenario context (including caller_name if present, for back-compat
    # with existing regression/eval scenarios) into the context blob.
    context = "\n".join(f"{k}: {v}" for k, v in ctx.items()) or "None provided."

    return build_outbound_prompt(
        number="",
        goal=goal,
        context=context,
    )


def build_human_system(scenario: dict) -> str:
    """Build the Sonnet persona system prompt."""
    ctx = scenario.get("agent_context", {})
    caller_name = ctx.get("caller_name", "the caller")
    company = ctx.get("company", "the company")
    goal = scenario.get("agent_goal", "Make a phone call")
    persona = scenario.get("human_persona", "You are a professional working at the company.")

    return HUMAN_SYSTEM_TEMPLATE.format(
        caller_name=caller_name,
        company=company,
        goal=goal,
        persona=persona,
    )


async def generate_agent_turn(client: httpx.AsyncClient, messages: list[dict]) -> str:
    """Generate one agent turn via vLLM."""
    resp = await client.post(
        f"{AGENT_URL}/chat/completions",
        json={
            "model": AGENT_MODEL,
            "messages": messages,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            **AGENT_PARAMS,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


async def generate_human_turn(
    system: str,
    conversation_history: str,
    timeout: float = 120.0,
    max_retries: int = 5,
) -> str:
    """Generate one human turn via `claude -p sonnet`.

    Passes the full conversation as context so Sonnet can react naturally.
    Retries with exponential backoff on rate-limit failures.
    """
    full_prompt = (
        f"{system}\n\n"
        f"## Conversation so far\n{conversation_history}\n\n"
        f"## Your next turn\n"
        f"You are the human. The agent just spoke. Respond with your next line — just the words you would say, nothing else."
    )

    async def attempt_turn(attempt: int) -> Success | Retry:
        proc = await asyncio.create_subprocess_exec(
            "claude",
            "-p",
            "--model",
            "sonnet",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=full_prompt.encode()),
                timeout=timeout,
            )
        except TimeoutError:
            proc.kill()
            log.warning("  claude -p timeout (attempt %d/%d)", attempt + 1, max_retries)
            return Retry(error="timeout", wait=min(2**attempt, 30))

        if proc.returncode != 0:
            stderr_text = stderr.decode()[:500].strip() or "(empty stderr)"
            # Exponential backoff: 2s, 4s, 8s, 16s, 32s
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "  claude -p failed (attempt %d/%d): %s — waiting %ds",
                attempt + 1,
                max_retries,
                stderr_text[:100],
                wait,
            )
            return Retry(error=stderr_text, wait=wait)

        response = stdout.decode().strip()
        if not response:
            log.warning("  claude -p empty response (attempt %d/%d)", attempt + 1, max_retries)
            return Retry(error="empty response", wait=min(2**attempt, 30))

        # Strip any leading markers Claude sometimes adds
        for prefix in ("Human:", "You:", "Me:", "The human:", "- "):
            if response.lower().startswith(prefix.lower()):
                response = response[len(prefix) :].strip()
        return Success(response)

    return await retry_with_backoff(
        attempt_turn,
        max_attempts=max_retries,
        on_exhausted="raise",
        exhausted=lambda last_error: RuntimeError(
            f"claude -p failed after {max_retries} retries: {last_error}"
        ),
    )


def format_conversation_for_human(transcript: list[dict]) -> str:
    """Format the transcript as text for Sonnet to see."""
    lines = []
    for turn in transcript:
        if turn["role"] == "user":  # Human side
            lines.append(f"You (human): {turn['text']}")
        else:  # Agent side
            lines.append(f"Agent (AI): {turn['text']}")
    return "\n".join(lines) or "[conversation just started]"


async def run_conversation(
    scenario: dict,
    client: httpx.AsyncClient,
    max_turns: int = 20,
) -> dict:
    """Run one Sonnet-play conversation."""
    agent_system = build_agent_prompt(scenario)
    human_system = build_human_system(scenario)

    transcript: list[dict] = []
    agent_history: list[dict] = [{"role": "system", "content": agent_system}]
    t_start = time.monotonic()

    # Human goes first (they answered the call)
    try:
        human_opening = await generate_human_turn(
            human_system,
            "[The phone just rang. You answered. Say your opening greeting.]",
        )
    except Exception as e:
        log.error("Human opening failed: %s", e)
        return {"error": f"human_opening: {e}", "scenario": scenario.get("name")}

    transcript.append({"role": "user", "text": human_opening})
    agent_history.append({"role": "user", "content": human_opening})

    for turn_idx in range(max_turns):
        # Agent's turn
        try:
            agent_response = await generate_agent_turn(client, agent_history)
        except Exception as e:
            log.error("Agent turn %d failed: %s", turn_idx, e)
            break

        transcript.append({"role": "agent", "text": agent_response})
        agent_history.append({"role": "assistant", "content": agent_response})

        # Check for completion signal
        if "DONE:" in agent_response or "FAILED:" in agent_response:
            log.info("Agent signaled completion at turn %d", turn_idx + 1)
            break

        # Human's turn (Sonnet)
        try:
            history_str = format_conversation_for_human(transcript)
            human_response = await generate_human_turn(human_system, history_str)
        except Exception as e:
            log.error("Human turn %d failed: %s", turn_idx, e)
            break

        # Natural conversation end: human says goodbye-ish
        transcript.append({"role": "user", "text": human_response})
        agent_history.append({"role": "user", "content": human_response})

        if any(
            word in human_response.lower()
            for word in ["goodbye", "bye", "have a good", "take care", "thanks for calling"]
        ):
            # Give agent one more turn to respond
            try:
                final_agent = await generate_agent_turn(client, agent_history)
                transcript.append({"role": "agent", "text": final_agent})
            except Exception:
                pass
            break

    t_end = time.monotonic()

    return {
        "id": f"sonnetplay_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        "scenario": scenario.get("name", "unknown"),
        "category": scenario.get("_category", "unknown"),
        "goal": scenario.get("agent_goal", ""),
        "caller_name": scenario.get("agent_context", {}).get("caller_name", ""),
        "company": scenario.get("agent_context", {}).get("company", ""),
        "agent_system_prompt": agent_system,
        "human_system_prompt": human_system,
        "transcript": transcript,
        "num_turns": len(transcript),
        "duration_s": round(t_end - t_start, 1),
        "timestamp": datetime.now().isoformat(),
    }


async def main_async(args):
    scenarios = load_scenarios(args.scenarios)
    if not scenarios:
        log.error("No scenarios found in %s", args.scenarios)
        return
    log.info("Loaded %d scenarios from %s", len(scenarios), args.scenarios)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cycle through scenarios
    target_count = args.num_conversations
    log.info(
        "Target: %d conversations (%d scenarios × ~%.1f runs each)",
        target_count,
        len(scenarios),
        target_count / len(scenarios),
    )

    client = httpx.AsyncClient()
    results = []
    consecutive_failures = 0
    try:
        for i in range(target_count):
            scenario = scenarios[i % len(scenarios)]
            log.info(
                "[%d/%d] %s (%s)", i + 1, target_count, scenario.get("name"), scenario["_category"]
            )
            t0 = time.monotonic()
            convo = await run_conversation(scenario, client, max_turns=args.max_turns)
            dt = time.monotonic() - t0
            num_turns = convo.get("num_turns", 0)
            log.info("  → %d turns in %.1fs", num_turns, dt)
            results.append(convo)

            # Save incrementally in case of failure
            out_path = output_dir / f"conv_{i:04d}.json"
            with open(out_path, "w") as fh:
                json.dump(convo, fh, indent=2, ensure_ascii=False)

            # Circuit breaker — bail if we get 5 consecutive failures
            if num_turns < 2:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    log.error(
                        "5 consecutive failures — stopping run at %d/%d. "
                        "Likely rate-limited; resume with fewer --num-conversations later.",
                        i + 1,
                        target_count,
                    )
                    break
            else:
                consecutive_failures = 0

            # Gentle pacing: 1s between conversations to avoid rate limits
            await asyncio.sleep(args.pacing_s)
    finally:
        await client.aclose()

    # Write aggregate
    aggregate = {
        "generated_at": datetime.now().isoformat(),
        "num_conversations": len(results),
        "scenarios_dir": args.scenarios,
        "conversations": results,
    }
    with open(output_dir / "all_conversations.json", "w") as fh:
        json.dump(aggregate, fh, indent=2, ensure_ascii=False)

    log.info("Done: %d conversations → %s", len(results), output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True, help="Directory of training scenarios")
    parser.add_argument("--output", required=True, help="Output directory for conversations")
    parser.add_argument(
        "--num-conversations", type=int, default=20, help="Total number to generate"
    )
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument(
        "--pacing-s",
        type=float,
        default=1.0,
        help="Seconds to sleep between conversations to avoid rate limits",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
