"""Bottleneck analysis, run comparison, and config ranking."""

from __future__ import annotations


def bottleneck_breakdown(stage_means: dict[str, float]) -> list[tuple[str, float, float]]:
    """Sort stages by mean time, compute % of total.

    Returns list of (stage_name, mean_seconds, percentage) sorted by mean desc.
    """
    if not stage_means:
        return []
    total = sum(stage_means.values())
    if total == 0:
        return [(k, 0.0, 0.0) for k in stage_means]
    result = [(name, mean, (mean / total) * 100.0) for name, mean in stage_means.items()]
    result.sort(key=lambda x: x[1], reverse=True)
    return result


def compare_runs(summary_a: dict[str, dict], summary_b: dict[str, dict]) -> dict[str, dict]:
    """Compute delta and delta% for each metric between two run summaries.

    summary_a is the baseline, summary_b is the comparison.
    Returns dict of metric -> {mean_a, mean_b, delta, delta_pct}.
    """
    result = {}
    all_metrics = set(summary_a) | set(summary_b)
    for metric in sorted(all_metrics):
        a = summary_a.get(metric, {}).get("mean", 0.0)
        b = summary_b.get(metric, {}).get("mean", 0.0)
        delta = b - a
        delta_pct = (delta / a * 100.0) if a != 0 else None
        result[metric] = {
            "mean_a": a,
            "mean_b": b,
            "delta": delta,
            "delta_pct": delta_pct,
        }
    return result


def rank_configs(runs: list[dict], metric: str = "ttfa_mean", top: int = 5) -> list[dict]:
    """Filter by constraints_passed, sort by metric ascending, return top N."""
    passing = [r for r in runs if r.get("constraints_passed", True)]
    passing.sort(key=lambda r: r.get(metric, float("inf")))
    return passing[:top]


def format_analyze_output(
    run_id: str,
    experiment: str,
    overrides: dict,
    stage_breakdown: list[tuple[str, float, float]],
    summary: dict[str, dict],
    constraints_passed: bool,
    constraint_details: list[dict] | None = None,
) -> str:
    """Format the analyze command output."""
    lines = [
        f"Run: {run_id}",
        f"Experiment: {experiment}",
    ]
    if overrides:
        overrides_str = ", ".join(f"{k}={v}" for k, v in overrides.items())
        lines.append(f"Config overrides: {overrides_str}")

    if stage_breakdown:
        lines.append(
            f"\nBottleneck: {stage_breakdown[0][0]} ({stage_breakdown[0][2]:.1f}% of TTFA)"
        )
        lines.append("\nStage Breakdown (mean):")
        for name, mean, pct in stage_breakdown:
            lines.append(f"  {name:25s} {mean:.3f}s  ({pct:.1f}%)")

    ttfa = summary.get("time_to_first_audio", {})
    total = summary.get("total_latency", {})
    wer = summary.get("wer", {})
    if ttfa:
        lines.append(
            f"\n  time_to_first_audio: {ttfa.get('mean', 0):.3f}s +/- {ttfa.get('stddev', 0):.3f}"
        )
    if total:
        lines.append(
            f"  total_latency:       {total.get('mean', 0):.3f}s +/- {total.get('stddev', 0):.3f}"
        )
    if wer:
        lines.append(f"\nAccuracy: WER mean={wer.get('mean', 0):.3f}")

    status = "ALL PASSED" if constraints_passed else "FAILED"
    lines.append(f"\nConstraints: {status}")
    if constraint_details:
        for c in constraint_details:
            symbol = "PASS" if c.get("passed") else "FAIL"
            lines.append(
                f"  {c['metric']} <= {c['threshold']}: {symbol} (actual: {c['actual']:.3f})"
            )

    return "\n".join(lines)


def format_compare_output(
    run_id_a: str,
    run_id_b: str,
    comparison: dict[str, dict],
    constraints_passed: bool,
) -> str:
    """Format the compare command output."""
    lines = [f"Comparing: {run_id_a} vs {run_id_b}\n"]
    lines.append(f"{'Metric':25s} {'run-a':>10s} {'run-b':>10s} {'Delta':>10s} {'Delta%':>8s}")
    lines.append("-" * 65)
    for metric, data in comparison.items():
        a_str = f"{data['mean_a']:.3f}s" if data["mean_a"] else "N/A"
        b_str = f"{data['mean_b']:.3f}s" if data["mean_b"] else "N/A"
        d_str = f"{data['delta']:+.3f}s" if data["delta"] is not None else "N/A"
        p_str = f"{data['delta_pct']:+.1f}%" if data["delta_pct"] is not None else "N/A"
        lines.append(f"{metric:25s} {a_str:>10s} {b_str:>10s} {d_str:>10s} {p_str:>8s}")

    status = "ALL PASSED" if constraints_passed else "FAILED"
    lines.append(f"\nConstraints: {status}")
    return "\n".join(lines)
