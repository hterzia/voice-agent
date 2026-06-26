#!/usr/bin/env python3
"""Automated phone call testing — five modes from offline to real VoLTE.

Usage:
  python scripts/e2e/test_phone_e2e.py bench
  python scripts/e2e/test_phone_e2e.py loopback [--scenario greeting_test]
  python scripts/e2e/test_phone_e2e.py twilio-outbound [--scenario greeting_test] [--repeat 3]
  python scripts/e2e/test_phone_e2e.py twilio-inbound [--scenario greeting_test] [--repeat 3]
  python scripts/e2e/test_phone_e2e.py twilio-operator [--scenario operator_takeover]
  python scripts/e2e/test_phone_e2e.py preflight  # check phone + Twilio readiness
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
# Suppress noisy loggers
for name in [
    "httpcore",
    "httpx",
    "asyncio",
    "uvicorn",
    "uvicorn.access",
    "twilio",
    "twilio.http_client",
]:
    logging.getLogger(name).setLevel(logging.WARNING)

log = logging.getLogger("test_phone")


def parse_args():
    p = argparse.ArgumentParser(description="Automated phone call testing")
    p.add_argument(
        "mode",
        choices=[
            "bench",
            "loopback",
            "twilio-outbound",
            "twilio-inbound",
            "twilio-operator",
            "preflight",
        ],
    )
    p.add_argument(
        "--scenario", default="greeting_test", help="Scenario YAML name (without path/extension)"
    )
    p.add_argument("--repeat", type=int, default=1, help="Number of repeats per scenario")
    p.add_argument("--twilio-config", default="config/twilio.yaml", help="Twilio config path")
    p.add_argument("--dry-run", action="store_true", help="Validate config without placing calls")
    return p.parse_args()


async def run_preflight(args):
    """Check phone and Twilio readiness."""
    from src.benchmark.phone_runner import PhoneTestRunner
    from src.benchmark.twilio_config import load_twilio_config

    twilio_config = load_twilio_config(args.twilio_config)
    runner = PhoneTestRunner(twilio_config=twilio_config)

    print("\n=== Phone Pre-flight ===")
    issues = await runner.preflight_phone()
    if issues:
        for i in issues:
            print(f"  FAIL: {i}")
    else:
        print("  OK: Phone ready")

    print("\n=== Twilio Pre-flight ===")
    issues = await runner.preflight_twilio()
    if issues:
        for i in issues:
            print(f"  FAIL: {i}")
    else:
        print("  OK: Twilio ready")

    print()


async def run_bench(args):
    """Run offline pipeline benchmark."""
    print("Bench mode: use 'python -m src.benchmark baseline --suite basic' for full benchmark")
    print("This is the existing benchmark harness — no phone needed.")
    sys.exit(0)


def _load_mode_scenario(runner, args, scenario_path):
    """Load and log the scenario (operator format differs). Returns (scenario, op_scenario)."""
    scenario = None
    op_scenario = None
    # Operator mode uses a different scenario format
    if args.mode == "twilio-operator":
        op_scenario = runner.load_operator_scenario(scenario_path)
        log.info(
            "Loaded operator scenario: %s (%d AI + operator + %d resume turns)",
            op_scenario["name"],
            len(op_scenario["ai_turns"]),
            len(op_scenario["resume_turns"]),
        )
    else:
        scenario = runner.load_scenario(scenario_path)
        log.info("Loaded scenario: %s (%d turns)", scenario.name, len(scenario.turns))
    return scenario, op_scenario


async def _run_mode_dry_run(runner, args, scenario, op_scenario):
    """Print the dry-run scenario dump and pre-flight summary, then return."""
    print(f"\n=== Dry Run: {args.mode} ===")
    if args.mode == "twilio-operator":
        print(f"Scenario: {op_scenario['name']}")
        print("  AI turns:")
        for i, turn in enumerate(op_scenario["ai_turns"]):
            print(f"    Turn {i}: {turn.get('text', turn.get('audio', '?'))}")
        print(f"  Operator: takeover_text={op_scenario['operator']['takeover_text']}")
        print(f"  Handback context: {op_scenario['operator']['handback_context']}")
        print("  Resume turns:")
        for i, turn in enumerate(op_scenario["resume_turns"]):
            print(f"    Turn {i}: {turn.get('text', turn.get('audio', '?'))}")
    else:
        print(f"Scenario: {scenario.name}")
        for i, turn in enumerate(scenario.turns):
            print(f"  Turn {i}: {turn.get('text', turn.get('audio', '?'))}")
    if args.mode.startswith("twilio"):
        issues = await runner.preflight_twilio()
        phone_issues = await runner.preflight_phone()
        all_issues = issues + phone_issues
        if all_issues:
            print("\nIssues found:")
            for issue in all_issues:
                print(f"  - {issue}")
        else:
            print("\nAll pre-flight checks passed.")


async def _run_mode_preflight(runner, args):
    """Run phone/Twilio pre-flight checks, exiting on failure."""
    if args.mode != "loopback":
        issues = await runner.preflight_phone()
        if issues:
            log.error("Pre-flight failed: %s", issues)
            sys.exit(1)

    if args.mode.startswith("twilio"):
        issues = await runner.preflight_twilio()
        if issues:
            log.error("Twilio pre-flight failed: %s", issues)
            sys.exit(1)


async def _run_mode_execute(runner, args, scenario_path, scenario, op_scenario):
    """Dispatch to the appropriate runner method and return its result."""
    if args.mode == "twilio-operator":
        log.info("=" * 50)
        log.info("  Phone Test: %s", args.mode)
        log.info("  Scenario: %s", op_scenario["name"])
        log.info("=" * 50)

        result = await runner.run_twilio_operator(scenario_path, repeat=args.repeat)
    else:
        log.info("=" * 50)
        log.info("  Phone Test: %s", args.mode)
        log.info(
            "  Scenario: %s (%d turns x %d repeats)",
            scenario.name,
            len(scenario.turns),
            args.repeat,
        )
        log.info("=" * 50)

        if args.mode == "loopback":
            result = await runner.run_loopback(scenario, repeat=args.repeat)
        elif args.mode == "twilio-outbound":
            result = await runner.run_twilio_outbound(scenario, repeat=args.repeat)
        elif args.mode == "twilio-inbound":
            result = await runner.run_twilio_inbound(scenario, repeat=args.repeat)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
    return result


async def _report_mode_result(args, result, scenario, op_scenario):
    """Print the results header, per-turn analysis, and latency summary."""
    print(f"\n{'=' * 50}")
    print(f"  Results: {result.mode}")
    print(f"  Run ID: {result.run_id}")
    print(f"  Duration: {result.total_duration_s:.1f}s")
    if result.cellular_rtt_ms:
        print(f"  Twilio RTT: {result.cellular_rtt_ms:.0f}ms")
    print(f"  Infra failures: {result.infra_failures}")
    print(f"{'=' * 50}")
    print()

    # Build the turn definitions list for analysis — cycle for repeat > 1
    if args.mode == "twilio-operator":
        turn_defs_single = op_scenario["ai_turns"] + op_scenario["resume_turns"]
    else:
        turn_defs_single = scenario.turns

    from itertools import cycle

    from src.benchmark.phone_runner import PhoneTestRunner

    analyses = []
    for turn, turn_def in zip(result.turns, cycle(turn_defs_single)):
        analysis = await PhoneTestRunner.analyze_turn_audio(turn, turn_def)
        analyses.append(analysis)

    passes = sum(1 for a in analyses if a["pass"])
    total = len(analyses)

    for turn, analysis in zip(result.turns, analyses, strict=False):
        status = "OK" if not turn.error else f"ERR: {turn.error}"
        print(f"  Turn {turn.turn_num}: {turn.sent_text}")
        print(f"    Latency: {turn.latency_ms:.0f}ms  Status: {status}")
        # Gateway transcript (ground truth from VoLTE audio)
        if turn.asr_transcript:
            print(f'    Phone heard: "{turn.asr_transcript}"')
        if turn.ai_response:
            resp = turn.ai_response[:80] + "..." if len(turn.ai_response) > 80 else turn.ai_response
            print(f'    AI replied: "{resp}"')
        # Twilio audio analysis (secondary)
        if analysis["asr_text"]:
            print(f'    Twilio captured: "{analysis["asr_text"]}"')
        if analysis["keyword_matches"]:
            print(f"    Keywords matched: {analysis['keyword_matches']}")
        if analysis["keyword_misses"]:
            print(f"    Keywords missed: {analysis['keyword_misses']}")
        if analysis["error"] and "silence" not in str(analysis["error"]):
            print(f"    Analysis note: {analysis['error']}")
        check = "PASS" if analysis["pass"] else "FAIL"
        print(f"    Validation: {check}")
        print()

    # Summary
    latencies = [t.latency_ms for t in result.turns if t.latency_ms > 0]
    avg_lat = sum(latencies) / len(latencies) if latencies else 0
    print(f"  Summary: {passes}/{total} turns passed validation")
    if latencies:
        print(
            f"  Avg latency: {avg_lat:.0f}ms (min={min(latencies):.0f}, max={max(latencies):.0f})"
        )
        if result.cellular_rtt_ms:
            print(
                f"  Avg pipeline latency (RTT subtracted): {avg_lat - result.cellular_rtt_ms:.0f}ms"
            )
    else:
        print("  No latency data (all turns failed)")
    print()


async def run_mode(args):
    """Run loopback or Twilio test mode."""
    from src.benchmark.phone_runner import PhoneTestRunner
    from src.benchmark.twilio_config import load_twilio_config

    twilio_config = None
    if args.mode.startswith("twilio"):
        twilio_config = load_twilio_config(args.twilio_config)
        twilio_config.validate()

    runner = PhoneTestRunner(twilio_config=twilio_config)

    # Load scenario
    scenario_path = f"benchmarks/phone_scenarios/{args.scenario}.yaml"
    if not Path(scenario_path).exists():
        log.error("Scenario not found: %s", scenario_path)
        sys.exit(1)

    scenario, op_scenario = _load_mode_scenario(runner, args, scenario_path)

    if args.dry_run:
        await _run_mode_dry_run(runner, args, scenario, op_scenario)
        return

    # Pre-flight
    await _run_mode_preflight(runner, args)

    # Run
    result = await _run_mode_execute(runner, args, scenario_path, scenario, op_scenario)

    # Report
    await _report_mode_result(args, result, scenario, op_scenario)


async def main():
    args = parse_args()

    if args.mode == "preflight":
        await run_preflight(args)
    elif args.mode == "bench":
        await run_bench(args)
    else:
        await run_mode(args)


if __name__ == "__main__":
    asyncio.run(main())
