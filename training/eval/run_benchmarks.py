"""Run benchmarks across all 4 models (base, 1K, 30K, 150K).

Orchestrates: start serve_benchmark.py for each model → run 27 scenarios →
save conversations → score with Sonnet → produce comparison table.

Usage:
    python -m training.run_benchmarks --gpu 2 --port 8042
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from training.eval.scenarios import load_scenarios

log = logging.getLogger(__name__)

DEFAULT_MODELS = [
    {"name": "base", "adapter": None},
    {"name": "1k-sft", "adapter": "training/checkpoints/30b-sft-1k-cloud"},
    {"name": "30k-sft", "adapter": "training/checkpoints/30b-sft-30k-cloud"},
    {"name": "150k-sft", "adapter": "training/checkpoints/30b-sft-150k-cloud"},
]


def start_server(
    adapter: str | None,
    gpu: int,
    port: int,
    base_model: str = "unsloth/Qwen3-30B-A3B-Instruct-2507",
) -> subprocess.Popen:
    """Start the benchmark inference server as a subprocess."""
    cmd = [
        sys.executable,
        "-m",
        "training.serve_benchmark",
        "--gpu",
        str(gpu),
        "--port",
        str(port),
        "--base-model",
        base_model,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log.info("Starting server: %s", " ".join(cmd))
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)


def wait_for_server(port: int, timeout: int = 300) -> bool:
    """Wait for the server to be ready."""
    url = f"http://localhost:{port}/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            resp = httpx.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                log.info("Server ready: %s", data.get("model"))
                return True
        except (httpx.ConnectError, httpx.ReadError):
            pass
        time.sleep(2)
    log.error("Server failed to start within %ds", timeout)
    return False


def kill_server(proc: subprocess.Popen):
    """Gracefully stop the server."""
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    log.info("Server stopped")


async def run_scenario(url: str, model_name: str, scenario: dict) -> dict:
    """Run a single scenario against the server using SelfPlayRunner."""
    from training.self_play import SelfPlayRunner

    runner = SelfPlayRunner(
        agent_url=url,
        agent_model=model_name,
        role="outbound",
    )
    try:
        result = await runner.run_scenario(scenario)
        result["model"] = model_name
        return result
    except Exception as e:
        log.error("Scenario %s failed: %s", scenario.get("name"), e)
        return {
            "scenario": scenario.get("name", "unknown"),
            "model": model_name,
            "error": str(e),
            "transcript": [],
        }
    finally:
        await runner.close()


async def score_all(conversations: list[dict], scoring_model: str) -> list[dict]:
    """Score all conversations with Sonnet."""
    from training.score import score_conversation

    sem = asyncio.Semaphore(5)  # limit concurrent API calls

    async def score_one(convo):
        async with sem:
            name = convo.get("scenario", "?")
            model = convo.get("model", "?")
            if "error" in convo:
                convo["score"] = {"overall_score": 0.0, "error": convo["error"]}
                return convo
            score = await score_conversation(convo, model=scoring_model)
            convo["score"] = score
            log.info("  %s / %s → %.2f", model, name, score.get("overall_score", 0))
            return convo

    return await asyncio.gather(*[score_one(c) for c in conversations])


def print_results(
    all_results: dict[str, list[dict]], output_dir: Path, models: list[dict] | None = None
):
    """Print and save comparison table."""
    if models is None:
        models = DEFAULT_MODELS
    # Compute per-model averages
    summary = {}
    for model_name, convos in all_results.items():
        scores = [
            c["score"]["overall_score"]
            for c in convos
            if "score" in c and "error" not in c.get("score", {})
        ]
        errors = sum(1 for c in convos if "error" in c or "error" in c.get("score", {}))
        summary[model_name] = {
            "avg_score": round(sum(scores) / len(scores), 3) if scores else 0,
            "scored": len(scores),
            "errors": errors,
            "scores": scores,
        }

    # Per-category breakdown
    categories = {}
    for model_name, convos in all_results.items():
        for c in convos:
            cat = c.get("_category", "unknown")
            if cat not in categories:
                categories[cat] = {}
            if model_name not in categories[cat]:
                categories[cat][model_name] = []
            if "score" in c and "error" not in c.get("score", {}):
                categories[cat][model_name].append(c["score"]["overall_score"])

    # Print summary table
    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)
    print(f"{'Model':<15} {'Avg Score':>10} {'Scored':>8} {'Errors':>8}")
    print("-" * 41)
    for name in models:
        mn = name["name"]
        s = summary.get(mn, {})
        print(
            f"{mn:<15} {s.get('avg_score', 0):>10.3f} {s.get('scored', 0):>8} {s.get('errors', 0):>8}"
        )

    # Per-category table
    print(f"\n{'Category':<20}", end="")
    for m in models:
        print(f" {m['name']:>12}", end="")
    print()
    print("-" * (20 + 13 * len(models)))
    for cat in sorted(categories):
        print(f"{cat:<20}", end="")
        for m in models:
            mn = m["name"]
            vals = categories[cat].get(mn, [])
            avg = sum(vals) / len(vals) if vals else 0
            print(f" {avg:>12.3f}", end="")
        print()

    # Save full results
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": summary,
        "categories": {
            cat: {mn: round(sum(v) / len(v), 3) if v else 0 for mn, v in model_scores.items()}
            for cat, model_scores in categories.items()
        },
    }
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(report, f, indent=2)

    # Save all conversations
    for model_name, convos in all_results.items():
        with open(output_dir / f"conversations_{model_name}.json", "w") as f:
            json.dump(convos, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_dir}/")


async def run_benchmarks(
    gpu: int,
    port: int,
    scenarios_dir: str,
    output_dir: str,
    scoring_model: str,
    base_model: str = "unsloth/Qwen3-30B-A3B-Instruct-2507",
    models_config: str | None = None,
):
    """Main benchmark loop."""
    if models_config:
        with open(models_config) as f:
            models = json.load(f)
    else:
        models = DEFAULT_MODELS

    scenarios = load_scenarios(scenarios_dir, include_category=False)
    log.info("Loaded %d scenarios", len(scenarios))

    output_path = Path(output_dir)
    all_results: dict[str, list[dict]] = {}
    url = f"http://localhost:{port}/v1"

    for model_config in models:
        model_name = model_config["name"]
        adapter = model_config.get("adapter")
        model_base = model_config.get("base_model", base_model)

        print(f"\n{'─' * 50}")
        print(f"  Model: {model_name}")
        print(f"  Adapter: {adapter or '(none)'}")
        print(f"{'─' * 50}")

        # Start server
        proc = start_server(adapter, gpu, port, base_model=model_base)
        if not wait_for_server(port):
            # Dump stderr for debugging
            try:
                _, stderr = proc.communicate(timeout=5)
                if stderr:
                    log.error("Server stderr:\n%s", stderr.decode()[-3000:])
            except Exception:
                pass
            kill_server(proc)
            log.error("Skipping %s — server failed to start", model_name)
            continue

        # Run scenarios
        convos = []
        for i, scenario in enumerate(scenarios):
            cat = Path(scenario["_file"]).parent.name
            log.info("[%s] %d/%d: %s", model_name, i + 1, len(scenarios), scenario.get("name", "?"))
            result = await run_scenario(url, model_name, scenario)
            result["_category"] = cat
            convos.append(result)

        all_results[model_name] = convos
        log.info("[%s] Done — %d conversations", model_name, len(convos))

        # Stop server
        kill_server(proc)
        # Brief pause for GPU memory release
        await asyncio.sleep(3)

    # Score all conversations
    all_convos = []
    for _model_name, convos in all_results.items():
        all_convos.extend(convos)

    print(f"\nScoring {len(all_convos)} conversations with {scoring_model}...")
    await score_all(all_convos, scoring_model)

    # Print results
    print_results(all_results, output_path, models=models)


def main():
    parser = argparse.ArgumentParser(description="Run benchmarks on all 4 models")
    parser.add_argument("--gpu", type=int, default=1, help="GPU for inference")
    parser.add_argument("--port", type=int, default=8042, help="Server port")
    parser.add_argument("--scenarios", default="training/scenarios", help="Scenarios directory")
    parser.add_argument(
        "--output", default="training/evaluations/benchmark", help="Output directory"
    )
    parser.add_argument("--scoring-model", default="claude-sonnet-4-6", help="Scoring model")
    parser.add_argument(
        "--base-model",
        default="unsloth/Qwen3-30B-A3B-Instruct-2507",
        help="Base model for inference",
    )
    parser.add_argument(
        "--models-config",
        help="JSON file with models list "
        "(overrides built-in DEFAULT_MODELS). Format: "
        '[{"name": "...", "adapter": "path/or/null", "base_model": "..."}]',
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    asyncio.run(
        run_benchmarks(
            args.gpu,
            args.port,
            args.scenarios,
            args.output,
            args.scoring_model,
            args.base_model,
            args.models_config,
        )
    )


if __name__ == "__main__":
    main()
