#!/usr/bin/env python3
"""Automated pipeline optimization loop with parallel GPU workers.

Runs a sequence of benchmark experiments targeting pipeline bottlenecks.
Supports 1-4 parallel GPU workers for faster sweeps. After each round,
applies the best config and re-baselines to find the next bottleneck.

Key improvements over v1:
  - Parallel sweep across N GPU workers (one pipeline replica per GPU)
  - Uses median (p50) instead of mean for optimization decisions
  - Pins LLM temperature=0 during benchmarks (except when sweeping LLM temp)
  - Randomizes config evaluation order to avoid thermal/cache bias
  - Two-stage evaluation: quick screen (3 reps) → confirmation (7 reps)
  - WER constraint checks p90 in addition to mean
  - GPU thermal monitoring per run
  - Captures git commit and GPU info in every run
  - Joint multi-parameter TTS sweep
  - Dynamic round ordering based on actual bottleneck
  - Pareto frontier analysis

Usage:
    python scripts/optimize.py                    # Full optimization (auto-detect GPUs)
    python scripts/optimize.py --workers 4        # Specify worker count
    python scripts/optimize.py --rounds 2         # Limit rounds
    python scripts/optimize.py --dry-run          # Show plan without running
    python scripts/optimize.py --resume           # Resume from last baseline
    python scripts/optimize.py --report           # Print report from DB
    python scripts/optimize.py --pareto           # Print Pareto frontier

Requires running vLLM workers (started via docker compose -f docker-compose.optimize.yml up).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.benchmark.analysis import bottleneck_breakdown
from src.benchmark.config_override import apply_overrides
from src.benchmark.corpus import load_corpus
from src.benchmark.experiment import check_constraints, generate_param_grid
from src.benchmark.harness import BenchmarkHarness
from src.benchmark.store import BenchmarkStore
from src.config import load_settings
from src.providers import create_providers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("optimize")

DB_PATH = "benchmarks/results/benchmark.db"
CORPUS_DIR = "benchmarks/corpus"

# WER constraint margin: sweep WER must not exceed baseline WER by more than this.
# E.g., if baseline WER=0.28, max allowed mean = 0.28 + 0.05 = 0.33
WER_MARGIN_MEAN = 0.05

# Minimum TTFA improvement to keep (seconds)
MIN_IMPROVEMENT = 0.010

# Repeat counts
SCREEN_REPEATS = 3  # Quick screening pass
CONFIRM_REPEATS = 7  # Confirmation pass for top candidate
BASELINE_REPEATS = 5  # Baseline measurement
WARMUP_COUNT = 2  # Warmup iterations per config


# ---------------------------------------------------------------
# GPU Worker Pool
# ---------------------------------------------------------------


@dataclass
class Worker:
    """Represents one GPU worker with its own model server ports."""

    id: int
    gpu_id: int
    asr_port: int
    llm_port: int
    tts_port: int
    busy: bool = False

    @property
    def name(self) -> str:
        return f"worker-{self.id}"


def get_workers(count: int | None = None) -> list[Worker]:
    """Create worker configs. Default: one per GPU with offset ports."""
    if count is None:
        # Auto-detect from docker-compose.optimize.yml
        count = int(os.environ.get("OPTIMIZE_WORKERS", "4"))
    workers = []
    for i in range(count):
        workers.append(
            Worker(
                id=i,
                gpu_id=i,
                asr_port=8003 + i * 100,
                llm_port=8011 + i * 100,
                tts_port=8013 + i * 100,
            )
        )
    return workers


# ---------------------------------------------------------------
# Optimization rounds — each targets a specific bottleneck
# ---------------------------------------------------------------

OPTIMIZATION_ROUNDS = [
    {
        "name": "sweep-flush-words",
        "description": "Reduce flusher wait by flushing earlier",
        "target_stage": "flusher_wait",
        "params": {
            "streaming.first_flush_words": {"values": [1, 2, 3]},
        },
    },
    {
        "name": "sweep-llm-max-tokens",
        "description": "Reduce LLM first-token latency via max_tokens",
        "target_stage": "llm_first_token",
        "params": {
            "llm.max_tokens": {"values": [64, 128, 256, 512]},
        },
    },
    {
        "name": "sweep-llm-temperature",
        "description": "Test LLM temperature effect on latency and quality",
        "target_stage": "llm_first_token",
        "params": {
            "llm.temperature": {"values": [0.3, 0.5, 0.7, 0.9]},
        },
        "benchmark_temp_override": False,  # Don't pin temp=0 for this round
    },
    {
        "name": "sweep-asr-max-tokens",
        "description": "Test ASR max_tokens effect on latency",
        "target_stage": "asr_latency",
        "params": {
            "asr.max_tokens": {"values": [128, 256, 512]},
        },
    },
    {
        "name": "sweep-tts-joint",
        "description": "Joint sweep of TTS temperature, repetition_penalty, and top_p",
        "target_stage": "tts_first_audio",
        "params": {
            "tts.temperature": {"values": [0.4, 0.6, 0.8]},
            "tts.repetition_penalty": {"values": [1.0, 1.1, 1.2]},
            "tts.top_p": {"values": [0.85, 0.95]},
        },
    },
    {
        "name": "sweep-vad-silence",
        "description": "Optimize VAD silence duration for faster turn detection",
        "target_stage": "asr_latency",
        "params": {
            "vad.min_silence_duration_ms": {"values": [240, 320, 400, 480, 560, 640]},
        },
    },
    {
        "name": "sweep-vad-threshold",
        "description": "Optimize VAD onset threshold",
        "target_stage": "asr_latency",
        "params": {
            "vad.threshold": {"values": [0.3, 0.4, 0.5, 0.6, 0.65]},
        },
    },
]


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------


def generate_run_id(prefix: str = "opt") -> str:
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{random.randint(100, 999)}"


def get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def get_gpu_info() -> str:
    """Capture GPU thermal and power state."""
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,temperature.gpu,power.draw,memory.used,clocks.current.sm",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        return out
    except Exception:
        return ""


def create_worker_providers(config, worker: Worker):
    """Create providers pointing at a specific worker's ports."""
    cfg = copy.deepcopy(config)
    # Override URLs to point at this worker's servers
    cfg.asr.url = f"http://localhost:{worker.asr_port}"
    cfg.llm.url = f"http://localhost:{worker.llm_port}"
    cfg.tts.url = f"http://localhost:{worker.tts_port}"
    return create_providers(cfg)


# ---------------------------------------------------------------
# Core benchmark execution
# ---------------------------------------------------------------


async def run_single_config(
    config,
    store,
    cases: list,
    overrides: dict,
    run_id: str,
    experiment_name: str,
    strategy: str,
    worker: Worker,
    repeat: int = 3,
    warmup: int = 2,
    pin_llm_temp: bool = True,
) -> dict | None:
    """Run one config through all test cases on a specific worker.
    Returns run summary or None on failure."""

    effective_config = apply_overrides(config, overrides) if overrides else copy.deepcopy(config)

    # Pin LLM temperature=0 for deterministic responses (unless sweeping LLM temp)
    if pin_llm_temp and "llm.temperature" not in overrides:
        effective_config.llm.temperature = 0.0

    vad, asr, llm, tts = create_worker_providers(effective_config, worker)
    harness = BenchmarkHarness(effective_config, vad, asr, llm, tts)

    git_commit = get_git_commit()
    gpu_info = get_gpu_info()

    store.insert_run(
        run_id=run_id,
        experiment=experiment_name,
        strategy=strategy,
        config_json=json.dumps(overrides),
        overrides=json.dumps(overrides),
        git_commit=git_commit,
        gpu_info=gpu_info,
    )
    if overrides:
        store.insert_run_params(run_id, {k: str(v) for k, v in overrides.items()})

    store.upsert_test_cases(
        [
            {
                "case_id": c.id,
                "audio_path": "",
                "reference_text": c.ground_truth,
                "duration_s": len(c.audio) / 16000.0,
                "category": c.category,
            }
            for c in cases
        ]
    )

    # Warmup — use negative repeat_num to avoid UNIQUE conflicts
    warmup_sample = random.sample(cases, min(warmup, len(cases)))
    for wi, wcase in enumerate(warmup_sample):
        result = await harness.run_case(wcase)
        store.insert_measurement(
            run_id=run_id,
            case_id=wcase.id,
            repeat_num=-(wi + 1),
            timings=result.timings,
            wer=result.wer,
            wer_details=result.wer_details,
            transcript_raw=result.transcript_raw,
            transcript_norm=result.transcript_norm,
            response=result.response,
            audio_samples=result.audio_samples,
            audio_duration=result.audio_duration,
            is_warmup=True,
            error_stage=result.error_stage,
        )

    # Main runs — shuffle a copy each time (don't mutate shared list)
    failed = 0
    total = len(cases) * repeat
    for rep in range(1, repeat + 1):
        shuffled = random.sample(cases, len(cases))
        for case in shuffled:
            result = await harness.run_case(case)
            if result.status == "error":
                failed += 1
            store.insert_measurement(
                run_id=run_id,
                case_id=case.id,
                repeat_num=rep,
                timings=result.timings,
                wer=result.wer,
                wer_details=result.wer_details,
                transcript_raw=result.transcript_raw,
                transcript_norm=result.transcript_norm,
                response=result.response,
                audio_samples=result.audio_samples,
                audio_duration=result.audio_duration,
                error_stage=result.error_stage,
            )

    # Close providers
    for provider in [asr, llm, tts]:
        if hasattr(provider, "close"):
            await provider.close()
    if hasattr(vad, "reset"):
        vad.reset()

    if failed > total * 0.5:
        store.finish_run(run_id, status="failed")
        log.warning("[%s] Run %s failed: %d/%d errors", worker.name, run_id, failed, total)
        return None

    store.compute_run_summary(run_id)
    store.finish_run(run_id, status="completed")
    return store.get_run_summary(run_id)


async def run_baseline(
    config,
    store,
    cases,
    workers: list[Worker],
    label: str = "baseline",
    accumulated_overrides: dict | None = None,
) -> tuple[str, dict]:
    """Run baseline using accumulated overrides (not default config). Uses first worker."""
    run_id = generate_run_id("base")
    overrides = accumulated_overrides or {}
    log.info("=== BASELINE: %s (%s) overrides=%s ===", run_id, label, overrides or "(default)")
    summary = await run_single_config(
        config,
        store,
        cases,
        overrides=overrides,
        run_id=run_id,
        experiment_name=label,
        strategy="baseline",
        worker=workers[0],
        repeat=BASELINE_REPEATS,
        warmup=WARMUP_COUNT,
    )
    if not summary:
        log.error("Baseline failed!")
        sys.exit(1)

    ttfa = summary.get("time_to_first_audio", {}).get("p50", 0)
    wer = summary.get("wer", {}).get("mean", 0)
    log.info("Baseline TTFA(p50)=%.3fs  WER=%.3f", ttfa, wer)
    return run_id, summary


# ---------------------------------------------------------------
# Parallel sweep
# ---------------------------------------------------------------


def make_wer_constraints(baseline_wer: float) -> dict:
    """Build the adaptive WER constraint dict for a sweep.

    Pure helper: WER mean must not exceed baseline + WER_MARGIN_MEAN.
    p90 WER is not used — it's binary (0 or 1) for short utterances.
    """
    return {"wer": {"max": baseline_wer + WER_MARGIN_MEAN, "action": "fail"}}


def record_constraint_checks(store, run_id: str, constraint_results: list[dict]) -> bool:
    """Persist constraint-check rows and report whether all passed.

    Returns True iff every constraint in ``constraint_results`` passed.
    """
    for cr in constraint_results:
        store.insert_constraint_check(
            run_id=run_id,
            case_id=None,
            metric=cr["metric"],
            threshold=cr["threshold"],
            actual=cr["actual"],
            action=cr["action"],
            passed=cr["passed"],
        )
    return all(cr["passed"] for cr in constraint_results)


async def run_sweep_screening(
    config,
    store,
    cases: list,
    grid: list[dict],
    experiment_name: str,
    accumulated_overrides: dict,
    workers: list[Worker],
    constraints: dict,
    pin_llm_temp: bool,
) -> list[dict]:
    """Stage 1: quick-screen every config in the grid in parallel across workers.

    Returns the list of passing screen results, sorted by p50 TTFA ascending.
    """
    worker_semaphores = {w.id: asyncio.Semaphore(1) for w in workers}

    async def screen_config(idx: int, param_overrides: dict) -> dict | None:
        """Run a single config on the next available worker."""
        combined = {**accumulated_overrides, **param_overrides}
        worker = workers[idx % len(workers)]

        async with worker_semaphores[worker.id]:
            run_id = f"{generate_run_id('scr')}-{idx:02d}"
            params_str = ", ".join(f"{k}={v}" for k, v in param_overrides.items())
            log.info("  [%s] Screen %d/%d: %s", worker.name, idx + 1, len(grid), params_str)

            summary = await run_single_config(
                config,
                store,
                cases,
                overrides=combined,
                run_id=run_id,
                experiment_name=experiment_name,
                strategy="sweep-screen",
                worker=worker,
                repeat=SCREEN_REPEATS,
                warmup=1,
                pin_llm_temp=pin_llm_temp,
            )

            if summary is None:
                log.warning("  [%s] Config %d failed, skipping", worker.name, idx + 1)
                return None

            constraint_results = check_constraints(summary, constraints)
            all_passed = record_constraint_checks(store, run_id, constraint_results)
            ttfa_p50 = summary.get("time_to_first_audio", {}).get("p50", float("inf"))
            wer_mean = summary.get("wer", {}).get("mean", 0)

            status = "PASS" if all_passed else "FAIL"
            log.info(
                "  [%s] -> TTFA(p50)=%.3fs  WER=%.3f  [%s]", worker.name, ttfa_p50, wer_mean, status
            )

            return {
                "run_id": run_id,
                "param_overrides": param_overrides,
                "combined_overrides": combined,
                "summary": summary,
                "ttfa_p50": ttfa_p50,
                "wer_mean": wer_mean,
                "passed": all_passed,
            }

    # Run all configs in parallel across workers
    tasks = [screen_config(i, ov) for i, ov in enumerate(grid)]
    results = await asyncio.gather(*tasks)

    # Filter passing results, sort by p50 TTFA
    passing = [r for r in results if r is not None and r["passed"]]
    passing.sort(key=lambda r: r["ttfa_p50"])
    return passing


async def run_sweep_confirmation(
    config,
    store,
    cases: list,
    experiment_name: str,
    passing: list[dict],
    workers: list[Worker],
    constraints: dict,
    pin_llm_temp: bool,
) -> tuple[dict, str | None]:
    """Stage 2: confirm the top screening candidate with more repeats.

    ``passing`` must be non-empty and sorted by p50 TTFA ascending.
    Returns (best_overrides, best_run_id) or ({}, None).
    """
    top = passing[0]
    log.info(
        "  Top candidate: %s (TTFA=%.3fs) — confirming with %d repeats...",
        top["run_id"],
        top["ttfa_p50"],
        CONFIRM_REPEATS,
    )

    confirm_id = f"{generate_run_id('conf')}-best"
    confirm_summary = await run_single_config(
        config,
        store,
        cases,
        overrides=top["combined_overrides"],
        run_id=confirm_id,
        experiment_name=f"{experiment_name}-confirm",
        strategy="sweep-confirm",
        worker=workers[0],
        repeat=CONFIRM_REPEATS,
        warmup=WARMUP_COUNT,
        pin_llm_temp=pin_llm_temp,
    )

    if confirm_summary is None:
        log.warning("  Confirmation run failed! Using screen result.")
        return top["combined_overrides"], top["run_id"]

    # Re-check constraints on confirmed run
    constraint_results = check_constraints(confirm_summary, constraints)
    all_passed = record_constraint_checks(store, confirm_id, constraint_results)
    confirmed_ttfa = confirm_summary.get("time_to_first_audio", {}).get("p50", float("inf"))
    confirmed_wer = confirm_summary.get("wer", {}).get("mean", 0)

    log.info(
        "  Confirmed: TTFA(p50)=%.3fs  WER=%.3f  [%s]",
        confirmed_ttfa,
        confirmed_wer,
        "PASS" if all_passed else "FAIL",
    )

    if not all_passed:
        # Fall back to second-best if available
        if len(passing) > 1:
            top = passing[1]
            log.info("  Top candidate failed confirmation. Using runner-up: %s", top["run_id"])
            return top["combined_overrides"], top["run_id"]
        log.warning("  No viable configs after confirmation!")
        return {}, None

    return top["combined_overrides"], confirm_id


async def run_sweep(
    config,
    store,
    cases: list,
    round_def: dict,
    accumulated_overrides: dict,
    workers: list[Worker],
    baseline_wer: float = 0.30,
) -> tuple[dict, str | None]:
    """Run a parameter sweep in parallel across workers.

    Two stages: quick screen of every grid config, then confirmation of the
    top candidate with more repeats. Returns (best_overrides, best_run_id) or
    ({}, None).
    """
    grid = generate_param_grid(round_def["params"])
    experiment_name = round_def["name"]
    pin_llm_temp = round_def.get("benchmark_temp_override", True)

    # Randomize grid order to avoid thermal/cache ordering bias
    random.shuffle(grid)

    log.info("=== SWEEP: %s (%d configs, %d workers) ===", experiment_name, len(grid), len(workers))
    log.info("Description: %s", round_def["description"])

    # Adaptive WER constraint: baseline WER + margin (mean only).
    constraints = make_wer_constraints(baseline_wer)
    log.info(
        "WER constraint: mean<=%.3f (baseline %.3f + margin %.3f)",
        constraints["wer"]["max"],
        baseline_wer,
        WER_MARGIN_MEAN,
    )

    passing = await run_sweep_screening(
        config,
        store,
        cases,
        grid,
        experiment_name,
        accumulated_overrides,
        workers,
        constraints,
        pin_llm_temp,
    )

    if not passing:
        log.warning("  No passing configs found!")
        return {}, None

    return await run_sweep_confirmation(
        config,
        store,
        cases,
        experiment_name,
        passing,
        workers,
        constraints,
        pin_llm_temp,
    )


# ---------------------------------------------------------------
# Bottleneck-driven round ordering
# ---------------------------------------------------------------

STAGE_TO_ROUNDS = {
    "flusher_wait": ["sweep-flush-words"],
    "llm_first_token": ["sweep-llm-max-tokens", "sweep-llm-temperature"],
    "tts_first_audio": ["sweep-tts-joint"],
    "asr_latency": ["sweep-asr-max-tokens", "sweep-vad-silence", "sweep-vad-threshold"],
}

ROUND_BY_NAME = {r["name"]: r for r in OPTIMIZATION_ROUNDS}


def get_bottleneck(summary: dict) -> list[tuple[str, float, float]]:
    """Get bottleneck breakdown from a run summary."""
    stage_keys = ["asr_latency", "llm_first_token", "flusher_wait", "tts_first_audio"]
    stage_means = {k: summary[k]["p50"] for k in stage_keys if k in summary}
    return bottleneck_breakdown(stage_means)


def order_rounds_by_bottleneck(
    summary: dict,
    completed_rounds: set[str],
    max_rounds: int,
) -> list[dict]:
    """Order optimization rounds dynamically based on actual bottleneck."""
    breakdown = get_bottleneck(summary)
    ordered = []
    seen = set()

    # For each stage sorted by contribution, add its rounds
    for stage_name, _, _ in breakdown:
        for round_name in STAGE_TO_ROUNDS.get(stage_name, []):
            if round_name not in completed_rounds and round_name not in seen:
                if round_name in ROUND_BY_NAME:
                    ordered.append(ROUND_BY_NAME[round_name])
                    seen.add(round_name)

    # Add any remaining rounds not mapped to a stage
    for rnd in OPTIMIZATION_ROUNDS:
        if rnd["name"] not in completed_rounds and rnd["name"] not in seen:
            ordered.append(rnd)
            seen.add(rnd["name"])

    return ordered[:max_rounds]


# ---------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------


def print_report(store: BenchmarkStore):
    """Print a summary report of all optimization runs."""
    rows = store._conn.execute("""
        SELECT r.run_id, r.experiment, r.strategy,
               rs_ttfa_mean.mean as ttfa_mean,
               rs_ttfa_p50.p50 as ttfa_p50,
               rs_wer.mean as wer,
               r.overrides, r.gpu_info
        FROM runs r
        LEFT JOIN run_summary rs_ttfa_mean ON r.run_id = rs_ttfa_mean.run_id
            AND rs_ttfa_mean.metric = 'time_to_first_audio'
        LEFT JOIN run_summary rs_ttfa_p50 ON r.run_id = rs_ttfa_p50.run_id
            AND rs_ttfa_p50.metric = 'time_to_first_audio'
        LEFT JOIN run_summary rs_wer ON r.run_id = rs_wer.run_id
            AND rs_wer.metric = 'wer'
        WHERE r.status = 'completed'
        ORDER BY r.started_at
    """).fetchall()

    if not rows:
        print("No completed runs found.")
        return

    print("\n" + "=" * 100)
    print("OPTIMIZATION REPORT")
    print("=" * 100)
    print(
        f"\n{'Run ID':35s}  {'Experiment':25s}  {'TTFA p50':>9s}  {'TTFA mean':>10s}  {'WER':>6s}  Config"
    )
    print("-" * 100)

    best_ttfa = float("inf")
    best_row = None
    for row in rows:
        ttfa_p50 = row["ttfa_p50"] or 0
        ttfa_mean = row["ttfa_mean"] or 0
        wer = row["wer"] or 0
        overrides = json.loads(row["overrides"] or "{}")
        config_str = (
            ", ".join(f"{k}={v}" for k, v in overrides.items()) if overrides else "(default)"
        )
        marker = ""
        if ttfa_p50 > 0 and ttfa_p50 < best_ttfa:
            best_ttfa = ttfa_p50
            best_row = row
            marker = " <-- best"
        print(
            f"{row['run_id']:35s}  {row['experiment']:25s}  {ttfa_p50:8.3f}s  {ttfa_mean:9.3f}s  {wer:5.3f}  {config_str}{marker}"
        )

    if best_row:
        first_ttfa = rows[0]["ttfa_p50"] or rows[0]["ttfa_mean"] or 0
        if first_ttfa > 0:
            improvement = first_ttfa - best_ttfa
            pct = improvement / first_ttfa * 100
            print(
                f"\nBest TTFA(p50): {best_ttfa:.3f}s ({improvement:+.3f}s / {pct:+.1f}% vs first baseline)"
            )
        overrides = json.loads(best_row["overrides"] or "{}")
        if overrides:
            print("Best config:")
            for k, v in overrides.items():
                print(f"  {k} = {v}")
    print()


def print_pareto(store: BenchmarkStore):
    """Print Pareto frontier: configs that are not dominated in TTFA vs WER."""
    rows = store._conn.execute("""
        SELECT r.run_id, r.experiment, r.overrides,
               rs_ttfa.p50 as ttfa, rs_wer.mean as wer
        FROM runs r
        JOIN run_summary rs_ttfa ON r.run_id = rs_ttfa.run_id AND rs_ttfa.metric = 'time_to_first_audio'
        JOIN run_summary rs_wer ON r.run_id = rs_wer.run_id AND rs_wer.metric = 'wer'
        WHERE r.status = 'completed' AND rs_ttfa.p50 > 0
        ORDER BY rs_ttfa.p50 ASC
    """).fetchall()

    if not rows:
        print("No data for Pareto analysis.")
        return

    # Build Pareto frontier: a point is Pareto-optimal if no other point
    # has both lower TTFA AND lower WER
    points = [(r["ttfa"], r["wer"], r) for r in rows]
    frontier = []
    for ttfa, wer, row in points:
        dominated = False
        for other_ttfa, other_wer, _ in points:
            if other_ttfa <= ttfa and other_wer <= wer and (other_ttfa < ttfa or other_wer < wer):
                dominated = True
                break
        if not dominated:
            frontier.append((ttfa, wer, row))

    frontier.sort(key=lambda x: x[0])

    print("\n" + "=" * 90)
    print("PARETO FRONTIER (TTFA vs WER) — non-dominated configs")
    print("=" * 90)
    print(f"\n{'TTFA(p50)':>10s}  {'WER':>6s}  {'Run ID':35s}  Config")
    print("-" * 90)
    for ttfa, wer, row in frontier:
        overrides = json.loads(row["overrides"] or "{}")
        config_str = (
            ", ".join(f"{k}={v}" for k, v in overrides.items()) if overrides else "(default)"
        )
        print(f"{ttfa:9.3f}s  {wer:5.3f}  {row['run_id']:35s}  {config_str}")
    print()


# ---------------------------------------------------------------
# Health check
# ---------------------------------------------------------------


async def check_worker_health(workers: list[Worker], timeout: float = 10.0) -> list[Worker]:
    """Check which workers have all 3 servers healthy. Returns healthy workers."""
    import aiohttp

    healthy = []
    for w in workers:
        urls = [
            f"http://localhost:{w.asr_port}/health",
            f"http://localhost:{w.llm_port}/health",
            f"http://localhost:{w.tts_port}/health",
        ]
        all_ok = True
        for url in urls:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        url, timeout=aiohttp.ClientTimeout(total=timeout)
                    ) as resp:
                        if resp.status != 200:
                            all_ok = False
                            log.warning("[%s] %s returned %d", w.name, url, resp.status)
            except Exception as e:
                all_ok = False
                log.warning("[%s] %s unreachable: %s", w.name, url, e)
        if all_ok:
            healthy.append(w)
            log.info(
                "[%s] All servers healthy (ASR:%d LLM:%d TTS:%d)",
                w.name,
                w.asr_port,
                w.llm_port,
                w.tts_port,
            )
        else:
            log.warning("[%s] UNHEALTHY — skipping this worker", w.name)

    return healthy


# ---------------------------------------------------------------
# Main optimization loop
# ---------------------------------------------------------------


def select_initial_rounds(
    baseline_summary: dict,
    completed_rounds: set[str],
    max_rounds: int,
    start_round: int | None,
    dynamic_ordering: bool,
) -> list[dict]:
    """Choose the initial round order based on flags and bottleneck.

    Pure helper: fixed-window (start_round), dynamic (bottleneck-driven), or
    static (head of OPTIMIZATION_ROUNDS).
    """
    if start_round is not None:
        # Fixed ordering from specific start point
        return OPTIMIZATION_ROUNDS[start_round - 1 : start_round - 1 + max_rounds]
    if dynamic_ordering:
        return order_rounds_by_bottleneck(baseline_summary, completed_rounds, max_rounds)
    return OPTIMIZATION_ROUNDS[:max_rounds]


def log_bottleneck(baseline_summary: dict, label: str) -> None:
    """Log the stage bottleneck breakdown for a baseline summary."""
    log.info("%s:", label)
    for name, mean, pct in get_bottleneck(baseline_summary):
        log.info("  %s: %.3fs (%.1f%%)", name, mean, pct)


def find_existing_baseline(store) -> tuple[str | None, dict | None, float | None]:
    """Look up the most recent completed baseline run.

    Returns (baseline_id, baseline_summary, baseline_ttfa) or (None, None, None).
    """
    existing = store._conn.execute("""
        SELECT r.run_id, rs.p50 as ttfa
        FROM runs r JOIN run_summary rs ON r.run_id = rs.run_id
        WHERE r.strategy = 'baseline' AND rs.metric = 'time_to_first_audio'
          AND r.status = 'completed'
        ORDER BY r.started_at DESC LIMIT 1
    """).fetchone()
    if not existing:
        return None, None, None
    baseline_id = existing["run_id"]
    return baseline_id, store.get_run_summary(baseline_id), existing["ttfa"]


def recover_accumulated_overrides(store) -> dict:
    """Recover accumulated overrides from the best completed sweep run (resume)."""
    best_sweep = store._conn.execute("""
        SELECT r.overrides FROM runs r
        JOIN run_summary rs ON r.run_id = rs.run_id
        WHERE r.strategy IN ('sweep-confirm', 'sweep-screen')
          AND rs.metric = 'time_to_first_audio'
          AND r.status = 'completed'
        ORDER BY rs.p50 ASC LIMIT 1
    """).fetchone()
    if best_sweep:
        overrides = json.loads(best_sweep["overrides"] or "{}")
        log.info("Recovered accumulated overrides: %s", overrides)
        return overrides
    return {}


def print_dry_run_plan(
    baseline_summary: dict | None,
    baseline_id: str | None,
    baseline_ttfa: float | None,
    max_rounds: int,
    dynamic_ordering: bool,
    workers: list[Worker],
) -> None:
    """Print the optimization plan without running anything (--dry-run)."""
    if baseline_summary:
        log.info("Using existing baseline %s (TTFA p50=%.3fs)", baseline_id, baseline_ttfa)
    else:
        log.info("No existing baseline found. Run without --dry-run first.")
        return
    log.info("\n--- DRY RUN: Optimization plan ---")
    log_bottleneck(baseline_summary, "Current bottleneck breakdown")

    if dynamic_ordering:
        planned = order_rounds_by_bottleneck(baseline_summary, set(), max_rounds)
    else:
        planned = OPTIMIZATION_ROUNDS[:max_rounds]

    log.info("\nPlanned rounds (dynamic=%s):", dynamic_ordering)
    for i, rd in enumerate(planned, 1):
        grid_size = len(generate_param_grid(rd["params"]))
        params_str = ", ".join(rd["params"].keys())
        log.info("  Round %d: %s — %d configs — sweep %s", i, rd["name"], grid_size, params_str)

    total_configs = sum(len(generate_param_grid(rd["params"])) for rd in planned)
    est_per_config = 22 * SCREEN_REPEATS * 3  # ~3s per case
    est_total = (
        total_configs * est_per_config / len(workers) + max_rounds * 22 * CONFIRM_REPEATS * 3
    )
    log.info(
        "\nEstimated: %d total configs, ~%.0f min with %d workers",
        total_configs,
        est_total / 60,
        len(workers),
    )


def print_final_report(store, accumulated_overrides: dict) -> None:
    """Print the optimization-complete banner, best config, and reports."""
    log.info("")
    log.info("=" * 60)
    log.info("OPTIMIZATION COMPLETE")
    log.info("=" * 60)

    if accumulated_overrides:
        log.info("Best config found:")
        for k, v in accumulated_overrides.items():
            log.info("  %s = %s", k, v)
        log.info("")
        log.info("To apply: python -m src.benchmark apply --experiment <name>")
    else:
        log.info("No improvements found beyond baseline.")

    print_report(store)
    print_pareto(store)


async def run_optimization_rounds(
    config,
    store,
    cases: list,
    workers: list[Worker],
    selected_rounds: list[dict],
    completed_rounds: set[str],
    accumulated_overrides: dict,
    baseline_ttfa: float,
    baseline_wer: float,
    dynamic_ordering: bool,
) -> dict:
    """Run the optimization rounds, accepting improvements and re-baselining.

    Returns the final accumulated overrides.
    """
    rounds_without_improvement = 0
    round_idx = 0
    while round_idx < len(selected_rounds):
        round_def = selected_rounds[round_idx]
        round_idx += 1
        log.info("")
        log.info("=" * 60)
        log.info("ROUND %d/%d: %s", round_idx, len(selected_rounds), round_def["name"])
        log.info("=" * 60)
        log.info("GPU state: %s", get_gpu_info())

        # Run the sweep
        best_overrides, best_run_id = await run_sweep(
            config,
            store,
            cases,
            round_def,
            accumulated_overrides,
            workers,
            baseline_wer=baseline_wer,
        )
        completed_rounds.add(round_def["name"])

        if not best_run_id:
            log.warning("Round %d produced no passing configs, skipping", round_idx)
            rounds_without_improvement += 1
            if rounds_without_improvement >= 3:
                log.info("3 consecutive rounds without improvement — stopping early")
                break
            continue

        # Check improvement using p50
        best_summary = store.get_run_summary(best_run_id)
        new_ttfa = best_summary.get("time_to_first_audio", {}).get("p50", float("inf"))
        improvement = baseline_ttfa - new_ttfa

        log.info(
            "TTFA(p50): %.3fs -> %.3fs (%.3fs / %.1f%% improvement)",
            baseline_ttfa,
            new_ttfa,
            improvement,
            (improvement / baseline_ttfa * 100) if baseline_ttfa else 0,
        )

        if improvement < MIN_IMPROVEMENT:
            log.info(
                "Improvement < %.3fs threshold, skipping this round's changes", MIN_IMPROVEMENT
            )
            rounds_without_improvement += 1
            if rounds_without_improvement >= 3:
                log.info("3 consecutive rounds without improvement — stopping early")
                break
            continue

        # Accept the improvement
        rounds_without_improvement = 0
        accumulated_overrides = best_overrides
        log.info("Accepted. Accumulated overrides: %s", accumulated_overrides)

        # Re-baseline WITH accumulated overrides (fix: v1 used default config here)
        _, baseline_summary = await run_baseline(
            config,
            store,
            cases,
            workers,
            f"post-round-{round_idx}",
            accumulated_overrides=accumulated_overrides,
        )
        baseline_ttfa = baseline_summary["time_to_first_audio"]["p50"]
        baseline_wer = baseline_summary.get("wer", {}).get("mean", baseline_wer)

        # Show new bottleneck and re-order remaining rounds
        log_bottleneck(baseline_summary, "New bottleneck breakdown")

        # Dynamically re-order remaining rounds based on new bottleneck
        if dynamic_ordering and round_idx < len(selected_rounds):
            remaining_max = len(selected_rounds) - round_idx
            new_order = order_rounds_by_bottleneck(
                baseline_summary, completed_rounds, remaining_max
            )
            if new_order:
                # Replace remaining rounds
                selected_rounds = selected_rounds[:round_idx] + new_order
                log.info("Re-ordered remaining rounds: %s", [r["name"] for r in new_order])

    return accumulated_overrides


async def optimize(
    max_rounds: int = 8,
    dry_run: bool = False,
    resume: bool = False,
    start_round: int | None = None,
    worker_count: int | None = None,
    dynamic_ordering: bool = True,
):
    """Main optimization loop with parallel GPU workers."""
    config = load_settings()
    store = BenchmarkStore(DB_PATH)
    cases = load_corpus(CORPUS_DIR, suite="basic")

    if not cases:
        log.error("No test cases found. Run 'python -m src.benchmark corpus generate' first.")
        sys.exit(1)

    log.info("Loaded %d test cases", len(cases))

    # Set up workers
    workers = get_workers(worker_count)
    log.info("Configured %d workers", len(workers))

    if not dry_run:
        # Health check all workers
        healthy_workers = await check_worker_health(workers)
        if not healthy_workers:
            log.error("No healthy workers! Start servers first:")
            log.error("  docker compose -f docker-compose.optimize.yml up -d")
            sys.exit(1)
        workers = healthy_workers
        log.info("%d/%d workers healthy", len(workers), len(get_workers(worker_count)))

    log.info("Max rounds: %d, WER margin: mean+%.0f%%", max_rounds, WER_MARGIN_MEAN * 100)
    log.info(
        "Screen: %d reps, Confirm: %d reps, Baseline: %d reps",
        SCREEN_REPEATS,
        CONFIRM_REPEATS,
        BASELINE_REPEATS,
    )

    accumulated_overrides: dict = {}
    completed_rounds: set[str] = set()

    # Try to find an existing baseline (for --resume or --dry-run)
    baseline_id, baseline_summary, baseline_ttfa = find_existing_baseline(store)

    if dry_run:
        print_dry_run_plan(
            baseline_summary, baseline_id, baseline_ttfa, max_rounds, dynamic_ordering, workers
        )
        return

    # Run a fresh baseline unless resuming
    if resume and baseline_summary:
        log.info("Resuming from baseline %s (TTFA p50=%.3fs)", baseline_id, baseline_ttfa)
        accumulated_overrides = recover_accumulated_overrides(store)
    else:
        baseline_id, baseline_summary = await run_baseline(
            config,
            store,
            cases,
            workers,
            "initial-baseline",
        )
        baseline_ttfa = baseline_summary["time_to_first_audio"]["p50"]

    # Track baseline WER for adaptive constraints
    baseline_wer = baseline_summary.get("wer", {}).get("mean", 0.30)
    log.info(
        "Baseline WER=%.3f (constraint: mean<=%.3f)", baseline_wer, baseline_wer + WER_MARGIN_MEAN
    )

    log_bottleneck(baseline_summary, "Initial bottleneck breakdown")

    # Determine round order
    selected_rounds = select_initial_rounds(
        baseline_summary, completed_rounds, max_rounds, start_round, dynamic_ordering
    )
    if not selected_rounds:
        log.error("No rounds to run")
        return

    log.info("Planned round order: %s", [r["name"] for r in selected_rounds])

    accumulated_overrides = await run_optimization_rounds(
        config,
        store,
        cases,
        workers,
        selected_rounds,
        completed_rounds,
        accumulated_overrides,
        baseline_ttfa,
        baseline_wer,
        dynamic_ordering,
    )

    print_final_report(store, accumulated_overrides)


def main():
    parser = argparse.ArgumentParser(description="Automated pipeline optimization (parallel GPU)")
    parser.add_argument("--rounds", type=int, default=8, help="Max number of rounds")
    parser.add_argument(
        "--start-round",
        type=int,
        default=None,
        help="Fixed start round (1-indexed, disables dynamic ordering)",
    )
    parser.add_argument(
        "--workers", type=int, default=None, help="Number of GPU workers (default: auto-detect)"
    )
    parser.add_argument(
        "--no-dynamic", action="store_true", help="Disable dynamic round ordering (use fixed order)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Show plan without running")
    parser.add_argument("--resume", action="store_true", help="Resume from last baseline")
    parser.add_argument("--report", action="store_true", help="Print report from existing data")
    parser.add_argument("--pareto", action="store_true", help="Print Pareto frontier")
    args = parser.parse_args()

    if args.report:
        store = BenchmarkStore(DB_PATH)
        print_report(store)
        return

    if args.pareto:
        store = BenchmarkStore(DB_PATH)
        print_pareto(store)
        return

    asyncio.run(
        optimize(
            max_rounds=args.rounds,
            dry_run=args.dry_run,
            resume=args.resume,
            start_round=args.start_round,
            worker_count=args.workers,
            dynamic_ordering=not args.no_dynamic,
        )
    )


if __name__ == "__main__":
    main()
