"""Local benchmark matching vastai_benchmark.py logic exactly.

Scripted human turns, no self-play, same sampling params, same scoring prompt.
Used to verify a given model/config against the historic 0.801 baseline.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import httpx
import yaml

# Import live prompt from src.telephony.prompts so changes hot-reload on next run
from src.telephony.prompts import build_outbound_prompt as _build_outbound

# Shared with vastai_benchmark.py (intentional mirror — see module docstring).
from training.eval.prompts import SCORING_PROMPT
from training.eval.retry import Retry, Success, parse_json_reply, retry_with_backoff_sync
from training.eval.text_clean import strip_completion_signals_text

log = logging.getLogger(__name__)


def build_outbound_prompt(goal, context="None provided."):
    return _build_outbound(
        number="",
        goal=goal,
        context=context,
    )


# Load from settings.yaml so benchmark matches production
def _load_phone_params():
    from src.config import load_settings

    cfg = load_settings(include_phone=True)
    return {
        "max_tokens": cfg.phone.llm_max_tokens,
        "temperature": cfg.phone.llm_temperature,
        "top_p": 0.85,
        "repetition_penalty": 1.15,
        "frequency_penalty": 0.3,
        "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
    }


PHONE_PARAMS = _load_phone_params()


def generate(client, model_name, model_url, messages):
    resp = client.post(
        f"{model_url}/chat/completions",
        json={
            "model": model_name,
            "messages": messages,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            **PHONE_PARAMS,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def run_scenario(client, model_name, model_url, scenario):
    """Run a single scenario with scripted turns."""
    goal = scenario.get("agent_goal", "Have a conversation")
    ctx = scenario.get("agent_context", {})
    scripted = scenario.get("scripted_turns", [])

    extra = "\n".join(f"{k}: {v}" for k, v in ctx.items())
    system = build_outbound_prompt(goal=goal, context=extra or "None provided.")

    transcript = []
    agent_history = [{"role": "system", "content": system}]

    # Human greeting
    if scripted:
        greeting = scripted[0]
    else:
        greeting = "Hello?"
    transcript.append({"role": "user", "text": greeting})
    agent_history.append({"role": "user", "content": greeting})

    scripted_idx = 1
    for _turn in range(20):
        try:
            response = generate(client, model_name, model_url, agent_history)
        except Exception as e:
            log.error("Generation failed: %s", e)
            break

        transcript.append({"role": "agent", "text": response})
        agent_history.append({"role": "assistant", "content": response})

        if "DONE:" in response or "FAILED:" in response:
            break

        if scripted and scripted_idx < len(scripted):
            human = scripted[scripted_idx]
            scripted_idx += 1
        elif scripted and scripted_idx >= len(scripted):
            break
        else:
            break

        transcript.append({"role": "user", "text": human})
        agent_history.append({"role": "user", "content": human})

    return {
        "scenario": scenario.get("name", "unknown"),
        "category": scenario.get("_category", "unknown"),
        "model": model_name,
        "transcript": transcript,
        "goal": goal,
    }


def _strip_completion_signals(transcript):
    """Remove DONE:/FAILED: from agent text — matches production CompletionSignalFilter.

    Applies the shared per-turn helper (handles inline "Goodbye. DONE: foo" and
    line-wrapped forms) and drops agent turns that were pure signals.
    """
    clean = []
    for t in transcript:
        if t["role"] == "agent":
            text = strip_completion_signals_text(t["text"])
            if text:
                clean.append({**t, "text": text})
        else:
            clean.append(t)
    return clean


def score_conversation(convo, max_retries=5, timeout=180):
    """Score a conversation with Sonnet via `claude -p` (OAuth subscription).

    Why subprocess instead of the Python SDK:
    - Avoids needing ANTHROPIC_API_KEY (which the user removed from .env to prevent
      accidental credit burn — see Failed State #34)
    - Uses Claude Max OAuth subscription instead of API credits
    - Has retry/pacing logic to handle subscription rate limits

    Critical: explicitly clears ANTHROPIC_API_KEY from the subprocess env to ensure
    `claude -p` uses OAuth credentials, not the API key (Failed State #34).
    """
    import subprocess

    raw_transcript = convo.get("transcript", [])
    # Strip DONE:/FAILED: to match production behavior (CompletionSignalFilter)
    transcript = _strip_completion_signals(raw_transcript)
    scenario = convo.get("scenario", "unknown")
    goal = convo.get("goal", "unknown")

    user_content = (
        f"## Scenario: {scenario}\n## Goal: {goal}\n\n"
        f"## Transcript\n{json.dumps(transcript, indent=2, ensure_ascii=False)}"
    )
    full_prompt = f"{SCORING_PROMPT}\n\n{user_content}\n\nReturn only the JSON."

    # Clean env: explicitly remove ANTHROPIC_API_KEY so claude -p uses OAuth
    clean_env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}

    def attempt_score(attempt):
        try:
            result = subprocess.run(
                ["claude", "-p", "--model", "sonnet"],
                input=full_prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=clean_env,
            )
        except subprocess.TimeoutExpired:
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "    claude -p timeout (attempt %d/%d) — waiting %ds",
                attempt + 1,
                max_retries,
                wait,
            )
            return Retry(error="timeout", wait=wait)

        if result.returncode != 0:
            stderr_text = (result.stderr or "").strip()[:500] or "(empty stderr)"
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "    claude -p failed (attempt %d/%d): %s — waiting %ds",
                attempt + 1,
                max_retries,
                stderr_text[:100],
                wait,
            )
            return Retry(error=stderr_text, wait=wait)

        text = (result.stdout or "").strip()
        if not text:
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "    claude -p empty response (attempt %d/%d) — waiting %ds",
                attempt + 1,
                max_retries,
                wait,
            )
            return Retry(error="empty response", wait=wait)

        # Parse JSON (may be wrapped in markdown)
        return Success(
            parse_json_reply(
                text,
                default={
                    "overall_score": 0.5,
                    "error": "parse_failed",
                    "raw_response": text[:500],
                },
            )
        )

    return retry_with_backoff_sync(
        attempt_score,
        max_attempts=max_retries,
        on_exhausted="return",
        exhausted=lambda last_error: {
            "overall_score": 0.0,
            "error": f"failed after {max_retries} retries: {last_error}",
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-url", default="http://localhost:8012/v1")
    parser.add_argument("--model", default="gemma-4-e4b")
    parser.add_argument("--scenarios", default="training/scenarios")
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--pacing-s",
        type=float,
        default=1.0,
        help="Seconds between Sonnet scoring calls (avoids rate limits)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Verify claude -p is available (we use OAuth subscription, not API key)
    if os.environ.get("ANTHROPIC_API_KEY"):
        log.warning(
            "ANTHROPIC_API_KEY is set in environment — claude -p will use API "
            "credits instead of OAuth subscription. This script clears it from "
            "the subprocess env, but verify your shell hasn't burned credits "
            "elsewhere. See Failed State #34 in the research doc."
        )
    import shutil

    if not shutil.which("claude"):
        log.error("`claude` CLI not found in PATH. Install Claude Code first.")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load scenarios
    scenarios = []
    for f in sorted(Path(args.scenarios).rglob("*.yaml")):
        with open(f) as fh:
            scenario = yaml.safe_load(fh)
            scenario["_category"] = f.parent.name
            scenarios.append(scenario)

    log.info("Loaded %d scenarios", len(scenarios))

    # Run all scenarios
    client = httpx.Client()
    results = []
    try:
        for i, scenario in enumerate(scenarios):
            name = scenario.get("name", f"scenario_{i}")
            log.info("[%d/%d] %s", i + 1, len(scenarios), name)
            convo = run_scenario(client, args.model, args.model_url, scenario)
            convo["_category"] = scenario["_category"]
            results.append(convo)
    finally:
        client.close()

    # Score all (claude -p subprocess; OAuth subscription, not API key)
    log.info("Scoring %d conversations via claude -p sonnet...", len(results))
    import time

    for i, convo in enumerate(results):
        log.info("[%d/%d] Scoring %s", i + 1, len(results), convo["scenario"])
        convo["score"] = score_conversation(convo)
        if i < len(results) - 1:
            time.sleep(args.pacing_s)

    # Aggregate
    scores = [c["score"].get("overall_score", 0) for c in results]
    avg = sum(scores) / len(scores) if scores else 0
    by_cat = {}
    for c in results:
        by_cat.setdefault(c["_category"], []).append(c["score"].get("overall_score", 0))
    cat_avg = {k: sum(v) / len(v) for k, v in by_cat.items()}

    summary = {
        "label": args.label,
        "model": args.model,
        "timestamp": datetime.now().isoformat(),
        "num_scenarios": len(results),
        "avg_score": round(avg, 4),
        "by_category": {k: round(v, 4) for k, v in cat_avg.items()},
    }

    with open(output_path / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(output_path / "all_conversations.json", "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    log.info("=" * 60)
    log.info("%s: avg=%.4f", args.label, avg)
    for cat, v in sorted(cat_avg.items()):
        log.info("  %-15s %.4f", cat, v)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
