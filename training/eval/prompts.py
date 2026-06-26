"""Shared scoring prompts for the benchmark scorers.

`SCORING_PROMPT` is the system prompt used by the `claude -p`-based conversation
scorers in `benchmark_local.py` and `vastai_benchmark.py` (which are intentional
mirrors — see the `benchmark_local.py` module docstring). It is kept here so the
two stay byte-identical.

Note: `opus_score.py` and `eval/score.py` use *different* scoring prompts
(detailed Opus rubric / `suggested_rewrites` variant respectively) and therefore
intentionally do not import from here.
"""

from __future__ import annotations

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
  "critical_issues": ["list of serious problems"]
}
"""
