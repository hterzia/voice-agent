"""Score benchmark conversations via the `claude -p` CLI (OAuth subscription).

Avoids burning Anthropic API credits by piping each conversation through the
authenticated Claude Code CLI. Reads conversations_<model>.json files produced
by run_vllm_benchmark.py --skip-scoring, writes scored_<model>.json and prints
a comparison table.

Usage:
    .venv/bin/python -m training.eval.score_via_cli \\
        --dir training/evaluations/gemma4-bakeoff \\
        --model claude-sonnet-4-5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path

log = logging.getLogger(__name__)

SCORING_PROMPT = """\
You are evaluating an AI phone agent's performance in a call.

Score the call on a 0.0-1.0 scale considering:
- Did the agent advance toward the goal?
- Was it natural and concise (no repetition, no hallucinated content)?
- Did it recover from obstacles appropriately?

Respond with ONLY a single JSON object on one line — no preamble, no code fence, no explanation:
{"overall_score": 0.0-1.0, "goal_achieved": true/false, "critical_issues": ["..."]}
"""


async def score_one(sem: asyncio.Semaphore, convo: dict, cli_model: str) -> dict:
    transcript = convo.get("transcript", [])
    scenario = convo.get("scenario", "unknown")
    if not transcript or "error" in convo and not transcript:
        return {"overall_score": 0.0, "error": convo.get("error", "no transcript")}

    user_content = (
        f"## Scenario\n{scenario}\n\n"
        f"## Transcript\n{json.dumps(transcript, indent=2, ensure_ascii=False)}\n\n"
        f"{SCORING_PROMPT}"
    )

    async with sem:
        try:
            proc = await asyncio.create_subprocess_exec(
                "claude",
                "-p",
                user_content,
                "--model",
                cli_model,
                "--output-format",
                "text",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180)
            if proc.returncode != 0:
                return {
                    "overall_score": 0.0,
                    "error": f"claude exit {proc.returncode}: {stderr.decode()[:500]}",
                }
            text = stdout.decode().strip()
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                m = re.search(r'\{[^{}]*"overall_score"[^{}]*\}', text, re.DOTALL)
                if m:
                    try:
                        return json.loads(m.group(0))
                    except json.JSONDecodeError:
                        pass
                m = re.search(r'"overall_score"\s*:\s*([\d.]+)', text)
                if m:
                    return {"overall_score": float(m.group(1)), "raw": text[:500]}
                return {"overall_score": 0.0, "error": "unparseable", "raw": text[:500]}
        except TimeoutError:
            return {"overall_score": 0.0, "error": "timeout"}
        except Exception as e:
            return {"overall_score": 0.0, "error": str(e)}


async def score_file(path: Path, cli_model: str, concurrency: int) -> list[dict]:
    with open(path) as f:
        convos = json.load(f)
    log.info("Scoring %s (%d convos)...", path.name, len(convos))
    sem = asyncio.Semaphore(concurrency)
    tasks = [score_one(sem, c, cli_model) for c in convos]
    scores = await asyncio.gather(*tasks)
    for c, s in zip(convos, scores, strict=False):
        c["score"] = s
        log.info(
            "  %s / %s → %.2f",
            c.get("model", "?"),
            c.get("scenario", "?"),
            s.get("overall_score", 0.0),
        )
    out = path.parent / path.name.replace("conversations_", "scored_")
    with open(out, "w") as f:
        json.dump(convos, f, indent=2, ensure_ascii=False)
    return convos


def print_table(all_results: dict[str, list[dict]]) -> None:
    summary = {}
    for name, convos in all_results.items():
        scores = [
            c["score"]["overall_score"]
            for c in convos
            if "score" in c and "error" not in c.get("score", {})
        ]
        summary[name] = {
            "avg": round(sum(scores) / len(scores), 3) if scores else 0.0,
            "scored": len(scores),
            "errors": len(convos) - len(scores),
            "min": round(min(scores), 3) if scores else 0.0,
            "max": round(max(scores), 3) if scores else 0.0,
        }
    categories: dict[str, dict[str, list[float]]] = {}
    for name, convos in all_results.items():
        for c in convos:
            cat = c.get("_category", "unknown")
            categories.setdefault(cat, {}).setdefault(name, [])
            if "score" in c and "error" not in c.get("score", {}):
                categories[cat][name].append(c["score"]["overall_score"])

    names = list(all_results.keys())
    print("\n" + "=" * 80)
    print("  GEMMA 4 vs QWEN 3 BAKE-OFF  (27 scripted scenarios, BF16)")
    print("=" * 80)
    print(f"{'Model':<22} {'Avg':>7} {'Min':>7} {'Max':>7} {'Scored':>7} {'Err':>5}")
    print("-" * 60)
    for name in names:
        s = summary[name]
        print(
            f"{name:<22} {s['avg']:>7.3f} {s['min']:>7.3f} {s['max']:>7.3f} "
            f"{s['scored']:>7d} {s['errors']:>5d}"
        )

    print(f"\n{'Category':<14}", end="")
    for n in names:
        print(f" {n[:14]:>15}", end="")
    print()
    print("-" * (14 + 16 * len(names)))
    for cat in sorted(categories):
        print(f"{cat:<14}", end="")
        for n in names:
            vals = categories[cat].get(n, [])
            avg = sum(vals) / len(vals) if vals else 0.0
            print(f" {avg:>15.3f}", end="")
        print()


async def main_async(args):
    d = Path(args.dir)
    files = sorted(d.glob("conversations_*.json"))
    if not files:
        log.error("No conversations_*.json files in %s", d)
        sys.exit(1)

    all_results: dict[str, list[dict]] = {}
    for f in files:
        model_name = f.stem.removeprefix("conversations_")
        convos = await score_file(f, args.model, args.concurrency)
        all_results[model_name] = convos

    print_table(all_results)

    report = {
        name: {
            "avg": round(
                sum(
                    c["score"]["overall_score"] for c in convos if "error" not in c.get("score", {})
                )
                / max(1, len([c for c in convos if "error" not in c.get("score", {})])),
                3,
            ),
            "scored": len([c for c in convos if "error" not in c.get("score", {})]),
        }
        for name, convos in all_results.items()
    }
    with open(d / "benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {d}/benchmark_results.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="Directory with conversations_*.json files")
    p.add_argument(
        "--model",
        default="claude-sonnet-4-5",
        help="Claude model to score with (via `claude -p --model`)",
    )
    p.add_argument("--concurrency", type=int, default=4, help="Concurrent `claude -p` processes")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
