"""Run the scripted scenario bake-off against a live OpenAI-compatible endpoint.

Unlike run_vllm_benchmark.py, this does NOT spin up its own docker container —
it points SelfPlayRunner at an already-running service. Use this when you've
set up the service via docker-compose and just want to run the scenarios + save
the conversations for scoring.

Usage:
    .venv/bin/python -m training.eval.run_live_endpoint \\
        --url http://localhost:8012/v1 \\
        --model gemma-4-e4b \\
        --name gemma4-e4b-live \\
        --scenarios training/scenarios \\
        --output training/evaluations/gemma4-bakeoff-live \\
        --repeats 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from training.eval.scenarios import load_scenarios

log = logging.getLogger(__name__)


async def main_async(args):
    from training.eval.self_play import SelfPlayRunner

    scenarios = load_scenarios(args.scenarios)
    log.info("Loaded %d scenarios", len(scenarios))

    runner = SelfPlayRunner(
        agent_url=args.url,
        agent_model=args.model,
        role="outbound",
    )

    convos: list[dict] = []
    try:
        total = len(scenarios) * args.repeats
        n = 0
        for r in range(args.repeats):
            for s in scenarios:
                n += 1
                log.info("[%s] %d/%d (rep %d): %s", args.name, n, total, r + 1, s.get("name", "?"))
                try:
                    result = await runner.run_scenario(s)
                except Exception as e:
                    log.error("  scenario failed: %s", e)
                    result = {
                        "scenario": s.get("name", "?"),
                        "error": str(e),
                        "transcript": [],
                    }
                result["model"] = args.name
                result["_category"] = s.get("_category", "unknown")
                result["_repeat_idx"] = r
                convos.append(result)
    finally:
        await runner.close()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    conv_file = out / f"conversations_{args.name}.json"
    with open(conv_file, "w") as f:
        json.dump(convos, f, indent=2, ensure_ascii=False)
    log.info("Wrote %d conversations to %s", len(convos), conv_file)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--url", required=True, help="OpenAI-compatible base URL, e.g. http://localhost:8012/v1"
    )
    p.add_argument("--model", required=True, help="Served model name, e.g. gemma-4-e4b")
    p.add_argument(
        "--name", required=True, help="Short tag used in output filenames (e.g. gemma4-e4b-live)"
    )
    p.add_argument("--scenarios", default="training/scenarios")
    p.add_argument("--output", default="training/evaluations/live")
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
