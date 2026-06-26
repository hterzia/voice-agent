"""Conversation scoring via Anthropic API (Sonnet tier-1, Opus tier-2).

Scores self-play and real call transcripts, generating training signals:
- High scores (>0.8) → SFT training data
- Low scores (<0.5) → Opus for DPO pair generation
- Mid scores (0.5-0.8) → Opus for targeted rewriting
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

SCORING_PROMPT = """\
You are evaluating an AI phone agent's performance in a call.

Score each agent turn on a 0.0-1.0 scale. For each turn, assess:
- Did it advance toward the goal?
- Was it natural and concise?
- Did it avoid repetition, hallucination, or off-topic responses?

Return JSON:
{
  "overall_score": 0.0-1.0,
  "goal_achieved": true/false,
  "turn_scores": [
    {"turn": 1, "score": 0.8, "issue": null},
    {"turn": 2, "score": 0.3, "issue": "repeated previous response verbatim"}
  ],
  "critical_issues": ["list of serious problems"],
  "suggested_rewrites": [
    {
      "turn": 2,
      "original": "what the agent said",
      "rewrite": "what it should have said",
      "reason": "why the rewrite is better"
    }
  ]
}
"""


async def score_conversation(
    conversation: dict,
    model: str = "claude-sonnet-4-6",
    api_key: str | None = None,
) -> dict:
    """Score a single conversation using the Anthropic API."""
    try:
        import anthropic
    except ImportError:
        log.error("anthropic package required for scoring")
        return {"overall_score": 0.0, "error": "anthropic not installed"}

    client = anthropic.AsyncAnthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", ""))

    transcript = conversation.get("transcript", [])
    scenario = conversation.get("scenario", "unknown")
    guidance_log = conversation.get("manager_guidance", [])

    user_content = (
        f"## Scenario\n{scenario}\n\n"
        f"## Transcript\n{json.dumps(transcript, indent=2, ensure_ascii=False)}\n\n"
        f"## Manager Guidance Log\n{json.dumps(guidance_log, indent=2, ensure_ascii=False)}"
    )

    try:
        response = await client.messages.create(
            model=model,
            max_tokens=4096,
            system=SCORING_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        content = response.content[0].text

        # Try to parse as JSON
        import re

        try:
            score_data = json.loads(content)
        except json.JSONDecodeError:
            # Extract JSON from markdown code block if needed
            match = re.search(r"```json?\s*(.*?)```", content, re.DOTALL)
            if match:
                try:
                    score_data = json.loads(match.group(1))
                except json.JSONDecodeError:
                    # Truncated JSON — extract overall_score directly
                    score_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', match.group(1))
                    score_data = {
                        "overall_score": float(score_match.group(1)) if score_match else 0.5,
                        "truncated": True,
                    }
            else:
                # No code block — try extracting score from raw text
                score_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', content)
                score_data = {
                    "overall_score": float(score_match.group(1)) if score_match else 0.5,
                    "raw_response": content[:500],
                }

        return score_data
    except Exception as e:
        log.error("Scoring failed: %s", e)
        return {"overall_score": 0.0, "error": str(e)}
    finally:
        await client.close()


async def score_batch(
    conversations_dir: str,
    output_dir: str,
    model: str = "claude-sonnet-4-6",
    tier2_model: str = "claude-opus-4-6",
    tier2_threshold: float = 0.7,
) -> dict:
    """Score all conversations in a directory. Two-tier: Sonnet triage, Opus deep scoring."""
    convos_path = Path(conversations_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    files = sorted(convos_path.glob("*.json"))
    if not files:
        log.error("No conversation files found in %s", conversations_dir)
        return {"scored": 0}

    stats = {"total": len(files), "tier1_scored": 0, "tier2_scored": 0, "errors": 0}

    for f in files:
        with open(f) as fh:
            convo = json.load(fh)

        log.info("Tier-1 scoring: %s", f.name)
        score = await score_conversation(convo, model=model)
        convo["score"] = score

        overall = score.get("overall_score", 0.0)
        stats["tier1_scored"] += 1

        # Route to tier-2 if score is below threshold
        if overall < tier2_threshold and "error" not in score:
            log.info("Tier-2 deep scoring: %s (score=%.2f)", f.name, overall)
            deep_score = await score_conversation(convo, model=tier2_model)
            convo["tier2_score"] = deep_score
            stats["tier2_scored"] += 1

        # Save scored conversation
        out_file = output_path / f.name
        with open(out_file, "w") as fh:
            json.dump(convo, fh, indent=2, ensure_ascii=False)

    log.info("Scoring complete: %s", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Score conversations for training")
    parser.add_argument("--conversations", required=True, help="Directory with conversation JSONs")
    parser.add_argument("--output", default="training/data/scored", help="Output directory")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Tier-1 scoring model")
    parser.add_argument("--tier2-model", default="claude-opus-4-6", help="Tier-2 scoring model")
    parser.add_argument("--tier2-threshold", type=float, default=0.7)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    asyncio.run(
        score_batch(
            conversations_dir=args.conversations,
            output_dir=args.output,
            model=args.model,
            tier2_model=args.tier2_model,
            tier2_threshold=args.tier2_threshold,
        )
    )


if __name__ == "__main__":
    main()
