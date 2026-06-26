"""Evaluate fine-tuned phone agent models and run regression tests.

Two modes:
1. compare — run same scenarios on two models, score both, report delta
2. regression — replay known bad calls, verify new model handles them

Usage:
    python -m training.eval_phone compare \
        --model-a gemma-4-e4b --model-b training/checkpoints/latest \
        --scenarios training/scenarios --output training/evaluations

    python -m training.eval_phone regression \
        --model training/checkpoints/latest \
        --suite training/regression \
        --output training/evaluations/regression
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

import yaml

log = logging.getLogger(__name__)


async def evaluate_scenario(
    model_url: str,
    model_name: str,
    scenario: dict,
    role: str = "outbound",
) -> dict:
    """Run a single scenario and return the conversation."""
    from training.eval.self_play import SelfPlayRunner

    runner = SelfPlayRunner(
        agent_url=model_url,
        agent_model=model_name,
        role=role,
    )
    try:
        return await runner.run_scenario(scenario)
    finally:
        await runner.close()


async def compare_models(
    model_a_url: str,
    model_a_name: str,
    model_b_url: str,
    model_b_name: str,
    scenarios_dir: str,
    output_dir: str,
    num_runs: int = 10,
    scoring_model: str = "claude-sonnet-4-6",
) -> dict:
    """Compare two models on the same scenarios."""
    from training.eval.score import score_conversation

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    scenarios = []
    for f in sorted(Path(scenarios_dir).rglob("*.yaml")):
        with open(f) as fh:
            scenarios.append(yaml.safe_load(fh))

    results_a, results_b = [], []

    # Phase 1: Run all conversations
    for i, scenario in enumerate(scenarios[:num_runs]):
        log.info(
            "Conversation %d/%d: %s",
            i + 1,
            min(num_runs, len(scenarios)),
            scenario.get("name", "?"),
        )

        result_a = await evaluate_scenario(model_a_url, model_a_name, scenario)
        result_b = await evaluate_scenario(model_b_url, model_b_name, scenario)
        results_a.append(result_a)
        results_b.append(result_b)

        # Save raw conversations immediately
        slug = scenario.get("name", f"scenario_{i}").replace(" ", "_").lower()[:40]
        with open(output_path / f"{slug}_a.json", "w") as f:
            json.dump(result_a, f, indent=2, ensure_ascii=False)
        with open(output_path / f"{slug}_b.json", "w") as f:
            json.dump(result_b, f, indent=2, ensure_ascii=False)

    log.info("All %d conversations complete. Scoring with %s...", len(results_a), scoring_model)

    # Phase 2: Score all conversations
    for i, (ra, rb) in enumerate(zip(results_a, results_b, strict=False)):
        name = ra.get("scenario", f"scenario_{i}")
        log.info("Scoring %d/%d: %s", i + 1, len(results_a), name)

        score_a = await score_conversation(ra, model=scoring_model)
        score_b = await score_conversation(rb, model=scoring_model)
        ra["score"] = score_a
        rb["score"] = score_b
        log.info(
            "  %s: A=%.3f B=%.3f",
            name,
            score_a.get("overall_score", 0),
            score_b.get("overall_score", 0),
        )

        # Re-save with scores
        slug = name.replace(" ", "_").lower()[:40]
        with open(output_path / f"{slug}_a.json", "w") as f:
            json.dump(ra, f, indent=2, ensure_ascii=False)
        with open(output_path / f"{slug}_b.json", "w") as f:
            json.dump(rb, f, indent=2, ensure_ascii=False)

    scores_a = [
        r["score"].get("overall_score", 0) for r in results_a if "error" not in r.get("score", {})
    ]
    scores_b = [
        r["score"].get("overall_score", 0) for r in results_b if "error" not in r.get("score", {})
    ]
    avg_a = sum(scores_a) / len(scores_a) if scores_a else 0
    avg_b = sum(scores_b) / len(scores_b) if scores_b else 0

    comparison = {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "num_scenarios": len(results_a),
        "avg_score_a": round(avg_a, 3),
        "avg_score_b": round(avg_b, 3),
        "improvement": round(avg_b - avg_a, 3),
        "model_b_better": avg_b > avg_a,
        "per_scenario": [
            {
                "scenario": ra.get("scenario"),
                "score_a": ra["score"].get("overall_score", 0),
                "score_b": rb["score"].get("overall_score", 0),
            }
            for ra, rb in zip(results_a, results_b, strict=False)
        ],
    }

    with open(output_path / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    log.info(
        "Result: %s=%.3f vs %s=%.3f (delta=%+.3f)",
        model_a_name,
        avg_a,
        model_b_name,
        avg_b,
        avg_b - avg_a,
    )
    return comparison


class RegressionSuite:
    """Regression tests from real failed calls."""

    def __init__(self, suite_dir: str) -> None:
        self.suite_dir = Path(suite_dir)
        self.tests = self._load_tests()

    def _load_tests(self) -> list[dict]:
        if not self.suite_dir.exists():
            return []
        return [yaml.safe_load(open(f)) for f in sorted(self.suite_dir.glob("*.yaml"))]

    async def run(
        self,
        model_url: str,
        model_name: str,
    ) -> dict:
        """Run all regression tests."""
        results = []

        for test in self.tests:
            log.info("Regression: %s", test.get("name", "?"))
            convo = await evaluate_scenario(
                model_url,
                model_name,
                test,
            )

            agent_text = " ".join(
                e["text"] for e in convo.get("transcript", []) if e["role"] == "agent"
            )
            failures = []

            for pattern in test.get("must_not_repeat", []):
                count = agent_text.lower().count(pattern.lower())
                if count > 1:
                    failures.append(f"Repeated '{pattern}' {count} times")

            for criteria in test.get("must_achieve", []):
                if criteria.lower() not in agent_text.lower():
                    failures.append(f"Missing: {criteria}")

            passed = len(failures) == 0
            results.append({"name": test.get("name"), "passed": passed, "failures": failures})
            log.info("  %s %s", "PASS" if passed else "FAIL", failures or "")

        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "all_passed": passed == total,
            "results": results,
        }


def main():
    parser = argparse.ArgumentParser(description="Evaluate phone agent models")
    sub = parser.add_subparsers(dest="command")

    cmp = sub.add_parser("compare")
    cmp.add_argument("--model-a-url", default="http://localhost:8012/v1")
    cmp.add_argument("--model-a", required=True)
    cmp.add_argument("--model-b-url", default="http://localhost:8012/v1")
    cmp.add_argument("--model-b", required=True)
    cmp.add_argument("--scenarios", required=True)
    cmp.add_argument("--output", default="training/evaluations")
    cmp.add_argument("--num-runs", type=int, default=10)
    cmp.add_argument("--role", choices=["outbound", "inbound"], default="outbound")

    reg = sub.add_parser("regression")
    reg.add_argument("--model-url", default="http://localhost:8012/v1")
    reg.add_argument("--model", required=True)
    reg.add_argument("--suite", default="training/regression")
    reg.add_argument("--output", default="training/evaluations/regression")
    reg.add_argument("--role", choices=["outbound", "inbound"], default="outbound")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.command == "compare":
        asyncio.run(
            compare_models(
                args.model_a_url,
                args.model_a,
                args.model_b_url,
                args.model_b,
                args.scenarios,
                args.output,
                args.num_runs,
            )
        )
    elif args.command == "regression":
        suite = RegressionSuite(args.suite)
        result = asyncio.run(
            suite.run(
                args.model_url,
                args.model,
            )
        )
        Path(args.output).mkdir(parents=True, exist_ok=True)
        with open(Path(args.output) / "results.json", "w") as f:
            json.dump(result, f, indent=2)
        if not result["all_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
