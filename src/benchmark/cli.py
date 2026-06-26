"""Benchmark CLI — entry point for all benchmark operations."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger("benchmark")

DEFAULT_DB = "benchmarks/results/benchmark.db"
DEFAULT_CORPUS = "benchmarks/corpus"


def _build_parser() -> argparse.ArgumentParser:
    """Construct the benchmark CLI argument parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="benchmark", description="Voice Agent Benchmark System")
    sub = parser.add_subparsers(dest="command", required=True)

    # baseline
    p = sub.add_parser("baseline", help="Run baseline measurement with current config")
    p.add_argument("--suite", default="basic")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--corpus", default=DEFAULT_CORPUS)

    # run
    p = sub.add_parser("run", help="Run an experiment")
    p.add_argument("experiment", help="Path to experiment YAML")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--corpus", default=DEFAULT_CORPUS)

    # analyze
    p = sub.add_parser("analyze", help="Analyze a run")
    p.add_argument("run_id")
    p.add_argument("--db", default=DEFAULT_DB)

    # compare
    p = sub.add_parser("compare", help="Compare runs")
    p.add_argument("run_a", nargs="?")
    p.add_argument("run_b", nargs="?")
    p.add_argument("--experiment", help="Compare all runs within an experiment")
    p.add_argument("--db", default=DEFAULT_DB)

    # best
    p = sub.add_parser("best", help="Show best configs for a metric")
    p.add_argument("--metric", default="time_to_first_audio")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--db", default=DEFAULT_DB)

    # history
    p = sub.add_parser("history", help="List all runs")
    p.add_argument("--last", type=int, default=20)
    p.add_argument("--db", default=DEFAULT_DB)

    # export
    p = sub.add_parser("export", help="Export run data")
    p.add_argument("run_id")
    p.add_argument("--format", choices=["csv", "json"], default="json")
    p.add_argument("--db", default=DEFAULT_DB)

    # corpus
    p = sub.add_parser("corpus", help="Corpus management")
    p.add_argument("action", choices=["list", "generate", "validate"])
    p.add_argument("--corpus-dir", default=DEFAULT_CORPUS)

    # apply
    p = sub.add_parser("apply", help="Apply best config")
    p.add_argument("run_id", nargs="?")
    p.add_argument("--experiment")
    p.add_argument("--db", default=DEFAULT_DB)

    # live
    p = sub.add_parser("live", help="Live mic benchmarking")
    p.add_argument("--config-override", action="append", default=[])
    p.add_argument("--db", default=DEFAULT_DB)

    return parser


def _dispatch(args) -> None:
    """Dispatch parsed args to the matching command handler.

    Async handlers are wrapped in asyncio.run; sync handlers are called
    directly. The handler table is built lazily so it can reference the
    cmd_* functions defined later in this module.
    """
    commands = {
        "baseline": (cmd_baseline, True),
        "run": (cmd_run, True),
        "analyze": (cmd_analyze, False),
        "compare": (cmd_compare, False),
        "best": (cmd_best, False),
        "history": (cmd_history, False),
        "export": (cmd_export, False),
        "corpus": (cmd_corpus, False),
        "apply": (cmd_apply, False),
        "live": (cmd_live, True),
    }
    handler, is_async = commands[args.command]
    if is_async:
        asyncio.run(handler(args))
    else:
        handler(args)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S"
    )
    args = _build_parser().parse_args()
    _dispatch(args)


def _get_git_commit() -> str:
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


def _generate_run_id() -> str:
    return f"run-{time.strftime('%Y%m%d-%H%M%S')}"


def _ensure_db_dir(db_path: str):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)


def _record_measurement(store, run_id, case_id, repeat_num, result, is_warmup=False):
    """Persist a harness result as a measurement row (warmup or main run)."""
    store.insert_measurement(
        run_id=run_id,
        case_id=case_id,
        repeat_num=repeat_num,
        timings=result.timings,
        wer=result.wer,
        wer_details=result.wer_details,
        transcript_raw=result.transcript_raw,
        transcript_norm=result.transcript_norm,
        response=result.response,
        audio_samples=result.audio_samples,
        audio_duration=result.audio_duration,
        is_warmup=is_warmup,
        error_stage=result.error_stage,
    )


def _acquire_lock(db_path: str):
    """Acquire file lock. Returns lock file path or exits if locked."""
    lock_path = Path(db_path).parent / "benchmark.lock"
    if lock_path.exists():
        print(f"ERROR: Another benchmark is running (lock file: {lock_path})")
        print("If this is stale, delete the lock file and retry.")
        sys.exit(1)
    lock_path.write_text(str(time.time()))
    return lock_path


def _release_lock(lock_path: Path):
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass


async def _run_warmup(harness, store, run_id, cases, warmup, random) -> None:
    """Run warmup iterations on a random sample of cases (recorded as warmup)."""
    if warmup <= 0:
        return
    log.info("Running %d warmup iterations...", warmup)
    warmup_cases = random.sample(cases, min(warmup, len(cases)))
    for wcase in warmup_cases:
        result = await harness.run_case(wcase)
        _record_measurement(store, run_id, wcase.id, 0, result, is_warmup=True)


async def _run_main_repeats(harness, store, run_id, cases, repeat, random) -> int:
    """Run the main benchmark repeats. Returns the number of failed cases."""
    log.info("Running %d cases x %d repeats...", len(cases), repeat)
    completed = 0
    failed = 0
    for rep in range(1, repeat + 1):
        random.shuffle(cases)
        for case in cases:
            result = await harness.run_case(case)
            completed += 1
            if result.status == "error":
                failed += 1

            _record_measurement(store, run_id, case.id, rep, result)
            log.info(
                "[%d/%d] %s: TTFA=%.3fs WER=%.3f (%s)",
                completed,
                len(cases) * repeat,
                case.id,
                result.timings.get("time_to_first_audio", 0),
                result.wer,
                result.status,
            )
    return failed


async def _run_benchmark(
    config, store, corpus_dir, suite, repeat, warmup, overrides, run_id, experiment_name, strategy
):
    """Core benchmark loop shared by baseline and run commands."""
    import random

    from src.benchmark.config_override import apply_overrides
    from src.benchmark.corpus import load_corpus
    from src.benchmark.harness import BenchmarkHarness
    from src.providers import create_providers

    effective_config = apply_overrides(config, overrides) if overrides else config

    vad, asr, llm, tts = create_providers(effective_config)
    harness = BenchmarkHarness(effective_config, vad, asr, llm, tts)

    cases = load_corpus(
        corpus_dir,
        suite=suite if isinstance(suite, str) else None,
        categories=suite if isinstance(suite, list) else None,
    )

    if not cases:
        log.error("No test cases found for suite: %s", suite)
        return

    # Populate test_cases table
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

    store.insert_run(
        run_id=run_id,
        experiment=experiment_name,
        strategy=strategy,
        config_json=json.dumps(overrides),
        overrides=json.dumps(overrides),
        git_commit=_get_git_commit(),
    )
    if overrides:
        store.insert_run_params(run_id, {k: str(v) for k, v in overrides.items()})

    await _run_warmup(harness, store, run_id, cases, warmup, random)
    failed = await _run_main_repeats(harness, store, run_id, cases, repeat, random)

    # Check failure threshold
    non_warmup = len(cases) * repeat
    if failed > non_warmup * 0.5:
        store.finish_run(run_id, status="failed")
        log.error("Run failed: %d/%d cases failed (>50%%)", failed, non_warmup)
        return

    store.compute_run_summary(run_id)
    store.finish_run(run_id, status="completed")

    # Close providers
    for provider in [asr, llm, tts]:
        if provider is not None:
            await provider.close()

    log.info("Run %s completed. Use 'benchmark analyze %s' to see results.", run_id, run_id)


async def cmd_baseline(args):
    """Run baseline measurement with current config."""
    from src.benchmark.store import BenchmarkStore
    from src.config import load_settings

    _ensure_db_dir(args.db)
    lock = _acquire_lock(args.db)
    try:
        config = load_settings()
        store = BenchmarkStore(args.db)
        run_id = _generate_run_id()

        await _run_benchmark(
            config=config,
            store=store,
            corpus_dir=args.corpus,
            suite=args.suite,
            repeat=args.repeat,
            warmup=2,
            overrides={},
            run_id=run_id,
            experiment_name="baseline",
            strategy="baseline",
        )
    finally:
        _release_lock(lock)


async def cmd_run(args):
    """Run an experiment from YAML."""
    from src.benchmark.experiment import generate_param_grid, load_experiment
    from src.benchmark.store import BenchmarkStore
    from src.config import load_settings

    _ensure_db_dir(args.db)
    lock = _acquire_lock(args.db)
    try:
        config = load_settings()
        store = BenchmarkStore(args.db)
        exp = load_experiment(args.experiment)

        suite = exp.suite or "basic"

        if exp.strategy == "hypothesis":
            run_id = _generate_run_id()
            log.info("Running hypothesis experiment: %s", exp.name)
            await _run_benchmark(
                config=config,
                store=store,
                corpus_dir=args.corpus,
                suite=suite,
                repeat=exp.repeat,
                warmup=exp.warmup,
                overrides=exp.overrides,
                run_id=run_id,
                experiment_name=exp.name,
                strategy="hypothesis",
            )

        elif exp.strategy == "sweep":
            grid = generate_param_grid(exp.params)
            log.info("Sweep experiment: %s (%d configs)", exp.name, len(grid))
            for i, overrides in enumerate(grid, 1):
                run_id = f"{_generate_run_id()}-{i:03d}"
                log.info("Config %d/%d: %s", i, len(grid), overrides)
                await _run_benchmark(
                    config=config,
                    store=store,
                    corpus_dir=args.corpus,
                    suite=suite,
                    repeat=exp.repeat,
                    warmup=exp.warmup,
                    overrides=overrides,
                    run_id=run_id,
                    experiment_name=exp.name,
                    strategy="sweep",
                )
    finally:
        _release_lock(lock)


def cmd_analyze(args):
    """Analyze a run."""
    from src.benchmark.analysis import bottleneck_breakdown, format_analyze_output
    from src.benchmark.store import BenchmarkStore

    store = BenchmarkStore(args.db)
    try:
        run = store.get_run(args.run_id)
    except KeyError:
        print(f"Run not found: {args.run_id}")
        sys.exit(1)

    summary = store.get_run_summary(args.run_id)

    # Build stage breakdown from TTFA components (vad_onset excluded — it's
    # audio position metadata, not a processing cost)
    stage_keys = ["asr_latency", "llm_first_token", "flusher_wait", "tts_first_audio"]
    stage_means = {k: summary[k]["mean"] for k in stage_keys if k in summary}
    breakdown = bottleneck_breakdown(stage_means)

    overrides = json.loads(run.get("overrides", "{}") or "{}")
    constraints = store.get_constraint_checks(args.run_id)
    all_passed = all(c.get("passed", True) for c in constraints) if constraints else True

    output = format_analyze_output(
        run_id=args.run_id,
        experiment=run.get("experiment", ""),
        overrides=overrides,
        stage_breakdown=breakdown,
        summary=summary,
        constraints_passed=all_passed,
        constraint_details=constraints,
    )
    print(output)


def cmd_compare(args):
    """Compare two runs or all runs in an experiment."""
    from src.benchmark.analysis import compare_runs, format_compare_output
    from src.benchmark.store import BenchmarkStore

    store = BenchmarkStore(args.db)

    if args.run_a and args.run_b:
        summary_a = store.get_run_summary(args.run_a)
        summary_b = store.get_run_summary(args.run_b)
        comp = compare_runs(summary_a, summary_b)
        print(format_compare_output(args.run_a, args.run_b, comp, True))
    elif args.experiment:
        # List all runs for the experiment
        runs = store._conn.execute(
            "SELECT run_id, overrides FROM runs WHERE experiment = ? ORDER BY started_at",
            (args.experiment,),
        ).fetchall()
        if len(runs) < 2:
            print(f"Need at least 2 runs for experiment '{args.experiment}'")
            return
        base_summary = store.get_run_summary(runs[0]["run_id"])
        for run in runs[1:]:
            run_summary = store.get_run_summary(run["run_id"])
            comp = compare_runs(base_summary, run_summary)
            print(format_compare_output(runs[0]["run_id"], run["run_id"], comp, True))
            print()
    else:
        print("Specify either two run IDs or --experiment")
        sys.exit(1)


def cmd_best(args):
    """Show best configs for a metric."""
    from src.benchmark.store import BenchmarkStore

    store = BenchmarkStore(args.db)
    rows = store._conn.execute(
        """
        SELECT r.run_id, rs.mean, r.overrides, r.experiment
        FROM run_summary rs
        JOIN runs r ON r.run_id = rs.run_id
        WHERE rs.metric = ?
          AND NOT EXISTS (
            SELECT 1 FROM constraint_checks cc
            WHERE cc.run_id = r.run_id AND cc.action = 'fail' AND NOT cc.passed
          )
        ORDER BY rs.mean ASC LIMIT ?
    """,
        (args.metric, args.top),
    ).fetchall()

    print(f"Top {args.top} configs for {args.metric} (constraint-passing only):\n")
    print(f"{'Rank':>4}  {'Run ID':20s}  {'Value':>10s}  Config")
    print("-" * 60)
    for i, row in enumerate(rows, 1):
        overrides = json.loads(row["overrides"] or "{}")
        config_str = (
            ", ".join(f"{k}={v}" for k, v in overrides.items()) if overrides else "(baseline)"
        )
        print(f"{i:4d}  {row['run_id']:20s}  {row['mean']:10.3f}s  {config_str}")


def cmd_history(args):
    """List recent runs."""
    from src.benchmark.store import BenchmarkStore

    store = BenchmarkStore(args.db)
    rows = store._conn.execute(
        "SELECT run_id, experiment, strategy, status, started_at FROM runs ORDER BY started_at DESC LIMIT ?",
        (args.last,),
    ).fetchall()

    print(f"{'Run ID':25s}  {'Experiment':20s}  {'Strategy':12s}  {'Status':10s}")
    print("-" * 70)
    for row in rows:
        print(
            f"{row['run_id']:25s}  {row['experiment']:20s}  {row['strategy']:12s}  {row['status'] or 'running':10s}"
        )


def cmd_export(args):
    """Export run data."""
    from src.benchmark.store import BenchmarkStore

    store = BenchmarkStore(args.db)
    measurements = store.get_measurements(args.run_id)

    if not measurements:
        print(f"No measurements found for: {args.run_id}")
        sys.exit(1)

    if args.format == "json":
        try:
            run = store.get_run(args.run_id)
            run = dict(run)
        except KeyError:
            run = {}
        summary = store.get_run_summary(args.run_id)
        output = {
            "run": run,
            "summary": summary,
            "measurements": [dict(m) for m in measurements],
        }
        print(json.dumps(output, indent=2, default=str))
    elif args.format == "csv":
        if measurements:
            keys = measurements[0].keys()
            print(",".join(keys))
            for m in measurements:
                print(",".join(str(m[k]) for k in keys))


def cmd_corpus(args):
    """Corpus management."""
    from src.benchmark.corpus import load_corpus, validate_corpus

    if args.action == "list":
        try:
            cases = load_corpus(args.corpus_dir)
            print(f"Corpus: {len(cases)} cases")
            for c in cases:
                has_audio = "OK" if c.audio is not None and len(c.audio) > 0 else "MISSING"
                print(f"  {c.id:20s}  {c.category:10s}  {c.ground_truth:40s}  [{has_audio}]")
        except Exception as e:
            print(f"Error loading corpus: {e}")

    elif args.action == "validate":
        errors = validate_corpus(args.corpus_dir)
        if errors:
            print(f"Validation errors ({len(errors)}):")
            for err in errors:
                print(f"  {err}")
            sys.exit(1)
        else:
            print("Corpus validation passed.")

    elif args.action == "generate":
        from src.benchmark.corpus_gen import generate_corpus
        from src.config import load_settings

        config = load_settings()
        asyncio.run(generate_corpus(args.corpus_dir, config))


def _deep_set(data: dict, dot_path: str, value):
    """Set a nested value in a dict using dot notation."""
    parts = dot_path.split(".")
    obj = data
    for part in parts[:-1]:
        if part not in obj:
            obj[part] = {}
        obj = obj[part]
    obj[parts[-1]] = value


def cmd_apply(args):
    """Apply best config from a run or experiment."""
    import shutil

    from ruamel.yaml import YAML

    from src.benchmark.store import BenchmarkStore

    store = BenchmarkStore(args.db)

    # Determine which run to apply
    if args.run_id:
        run = store.get_run(args.run_id)
        overrides = json.loads(run.get("overrides", "{}") or "{}")
    elif args.experiment:
        # Find best run (lowest TTFA among constraint-passing)
        rows = store._conn.execute(
            """
            SELECT r.run_id, r.overrides, rs.mean
            FROM run_summary rs
            JOIN runs r ON r.run_id = rs.run_id
            WHERE r.experiment = ? AND rs.metric = 'time_to_first_audio'
              AND NOT EXISTS (
                SELECT 1 FROM constraint_checks cc
                WHERE cc.run_id = r.run_id AND cc.action = 'fail' AND NOT cc.passed
              )
            ORDER BY rs.mean ASC LIMIT 1
        """,
            (args.experiment,),
        ).fetchall()
        if not rows:
            print(f"No passing runs found for experiment: {args.experiment}")
            sys.exit(1)
        overrides = json.loads(rows[0]["overrides"] or "{}")
        print(f"Best run: {rows[0]['run_id']} (TTFA: {rows[0]['mean']:.3f}s)")
    else:
        print("Specify either a run ID or --experiment")
        sys.exit(1)

    if not overrides:
        print("No overrides to apply (baseline config).")
        return

    # Show diff
    settings_path = Path("config/settings.yaml")
    print("\nChanges to apply:")
    print(f"\n  {settings_path}:")
    for k, v in overrides.items():
        print(f"    {k} = {v}")

    # Confirm
    response = input("\nApply these changes? [y/N] ").strip().lower()
    if response != "y":
        print("Cancelled.")
        return

    yaml_rt = YAML()
    yaml_rt.preserve_quotes = True

    backup = settings_path.with_suffix(f".yaml.bak.{int(time.time())}")
    shutil.copy2(settings_path, backup)
    print(f"  Backup: {backup}")

    with open(settings_path) as f:
        data = yaml_rt.load(f) or {}

    for key, value in overrides.items():
        _deep_set(data, key, value)

    with open(settings_path, "w") as f:
        yaml_rt.dump(data, f)
    print(f"  Updated: {settings_path}")

    print("\nDone. Config file updated.")


async def cmd_live(args):
    """Live mic benchmarking with the real orchestrator."""
    from src.benchmark.config_override import apply_overrides
    from src.benchmark.harness import BenchmarkHooks
    from src.benchmark.store import BenchmarkStore
    from src.config import load_settings

    _ensure_db_dir(args.db)
    lock = _acquire_lock(args.db)
    try:
        config = load_settings()

        # Apply CLI overrides if any
        overrides = {}
        for ov in args.config_override:
            key, _, val = ov.partition("=")
            overrides[key.strip()] = val.strip()
        if overrides:
            config = apply_overrides(config, overrides)

        store = BenchmarkStore(args.db)
        run_id = _generate_run_id()

        store.insert_run(
            run_id=run_id,
            experiment="live",
            strategy="live",
            config_json=json.dumps(overrides),
            overrides=json.dumps(overrides),
            git_commit=_get_git_commit(),
        )

        hooks = BenchmarkHooks(store, run_id)
        log.info("Live benchmark session: %s", run_id)
        log.info("Speak into your microphone. Press Ctrl+C to stop.")

        try:
            import janus

            from src.audio.capture import AudioCapture
            from src.audio.playback import AudioPlayback
            from src.pipeline.orchestrator import Orchestrator
            from src.providers import create_providers
            from src.state import AgentStateManager

            state = AgentStateManager()
            vad, asr, llm, tts = create_providers(config)

            capture_q = janus.Queue(maxsize=config.queues.vad_audio_maxsize)
            playback_q = janus.Queue(maxsize=config.queues.playback_maxsize)

            capture = AudioCapture(
                sample_rate=config.audio.capture_sample_rate,
                chunk_samples=config.audio.chunk_samples,
                queue=capture_q,
            )
            playback = AudioPlayback(
                sample_rate=config.audio.playback_sample_rate,
                queue=playback_q,
                stop_event=state.stop_playback,
            )

            orchestrator = Orchestrator(
                config=config,
                state=state,
                vad=vad,
                asr=asr,
                llm=llm,
                tts=tts,
                capture_queue=capture_q,
                playback_queue=playback_q,
                hooks=hooks,
            )

            capture.start()
            playback.start()
            try:
                await orchestrator.run()
            except (KeyboardInterrupt, asyncio.CancelledError):
                pass
            finally:
                capture.stop()
                playback.stop()
                if llm is not None:
                    await llm.close()
                if tts is not None:
                    await tts.close()
                capture_q.close()
                await capture_q.wait_closed()
                playback_q.close()
                await playback_q.wait_closed()

        except ImportError as e:
            log.error("Live mode requires sounddevice and audio hardware: %s", e)
            store.finish_run(run_id, status="failed")
            _release_lock(lock)
            return

        store.compute_run_summary(run_id)
        store.finish_run(run_id, status="completed")
        summary = store.get_run_summary(run_id)
        log.info("Session %s complete. %d turns recorded.", run_id, hooks._turn_count)
        if summary.get("total_latency"):
            log.info("  Total latency: mean=%.3fs", summary["total_latency"].get("mean", 0))
    finally:
        _release_lock(lock)
