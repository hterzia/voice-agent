"""Single-model benchmark for prompt iteration rounds.

Runs all 27 scenarios against a single model, scores with Sonnet,
and produces an aggregated results JSON with per-category breakdown.

Usage:
    python -m training.eval.benchmark_single \
        --model-url http://localhost:8012/v1 \
        --model gemma-4-e4b \
        --scenarios training/scenarios \
        --output training/evaluations/round1_prompts \
        --label "phase1-round1"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

from training.eval.scenarios import load_scenarios

log = logging.getLogger(__name__)


async def run_benchmark(
    model_url: str,
    model_name: str,
    scenarios_dir: str,
    output_dir: str,
    label: str,
    role: str = "outbound",
) -> dict:
    """Run all scenarios against a single model and score with Sonnet."""
    from training.eval.score import score_conversation
    from training.eval.self_play import SelfPlayRunner

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Shared loader: sets _category (used for aggregation) + _file.
    scenarios = load_scenarios(scenarios_dir)

    log.info("Loaded %d scenarios from %s", len(scenarios), scenarios_dir)

    runner = SelfPlayRunner(
        agent_url=model_url,
        agent_model=model_name,
        role=role,
    )

    results = []
    try:
        # Phase 1: Run all conversations
        for i, scenario in enumerate(scenarios):
            name = scenario.get("name", f"scenario_{i}")
            log.info("[%d/%d] Running: %s", i + 1, len(scenarios), name)
            conversation = await runner.run_scenario(scenario)
            conversation["_category"] = scenario["_category"]
            results.append(conversation)

            # Save intermediate
            slug = name.replace(" ", "_").lower()[:40]
            conv_path = output_path / f"{slug}.json"
            with open(conv_path, "w") as fh:
                json.dump(conversation, fh, indent=2, ensure_ascii=False)
    finally:
        await runner.close()

    # Phase 2: Score all conversations with Sonnet
    log.info("Scoring %d conversations with Sonnet...", len(results))
    for i, conv in enumerate(results):
        log.info("[%d/%d] Scoring: %s", i + 1, len(results), conv.get("scenario", "?"))
        conv["score"] = await score_conversation(conv)

    # Phase 3: Aggregate
    scores = [c["score"].get("overall_score", 0) for c in results if c.get("score")]
    avg_score = sum(scores) / len(scores) if scores else 0

    by_category = {}
    for c in results:
        cat = c.get("_category", "unknown")
        s = c.get("score", {}).get("overall_score", 0)
        by_category.setdefault(cat, []).append(s)
    category_avg = {k: sum(v) / len(v) for k, v in by_category.items()}

    summary = {
        "label": label,
        "model": model_name,
        "timestamp": datetime.now().isoformat(),
        "num_scenarios": len(results),
        "avg_score": round(avg_score, 4),
        "by_category": {k: round(v, 4) for k, v in category_avg.items()},
        "category_counts": {k: len(v) for k, v in by_category.items()},
    }

    summary_path = output_path / "summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    results_path = output_path / "all_conversations.json"
    with open(results_path, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    log.info("=" * 60)
    log.info("Benchmark complete: %s", label)
    log.info("Average score: %.4f", avg_score)
    log.info("By category:")
    for cat, avg in sorted(category_avg.items()):
        log.info("  %-15s %.4f", cat, avg)
    log.info("Summary: %s", summary_path)
    log.info("=" * 60)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Single-model phone benchmark")
    parser.add_argument("--model-url", default="http://localhost:8012/v1")
    parser.add_argument("--model", default="gemma-4-e4b")
    parser.add_argument("--scenarios", default="training/scenarios")
    parser.add_argument("--output", default="training/evaluations/single")
    parser.add_argument("--label", required=True, help="Run label, e.g. 'phase1-round1'")
    parser.add_argument("--role", choices=["outbound", "inbound"], default="outbound")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    asyncio.run(
        run_benchmark(
            model_url=args.model_url,
            model_name=args.model,
            scenarios_dir=args.scenarios,
            output_dir=args.output,
            label=args.label,
            role=args.role,
        )
    )


if __name__ == "__main__":
    main()
