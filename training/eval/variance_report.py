"""Variance-aware report for N=5 benchmark runs.

Reads scored_<model>.json files produced after a --repeats N run and prints:
- Per-model overall mean ± std across all (scenario, repeat) pairs
- Per-category mean ± std
- Per-scenario variance (what's the std per scenario, averaged?)
- Significance of pairwise model gaps (Welch's t-test)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def load_scored(d: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in sorted(d.glob("scored_*.json")):
        name = f.stem.removeprefix("scored_")
        out[name] = json.load(open(f))
    return out


def good(c: dict) -> bool:
    s = c.get("score", {})
    return "error" not in s and not s.get("skipped") and s.get("overall_score") is not None


def welch_t(a: list[float], b: list[float]) -> tuple[float, float]:
    """Return (t_statistic, degrees_of_freedom). p-value left to caller."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return (0.0, 0.0)
    ma, mb = statistics.mean(a), statistics.mean(b)
    va = statistics.variance(a)
    vb = statistics.variance(b)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return (0.0, 0.0)
    t = (ma - mb) / se
    df_num = (va / na + vb / nb) ** 2
    df_den = (va**2) / (na**2 * (na - 1)) + (vb**2) / (nb**2 * (nb - 1))
    df = df_num / df_den if df_den > 0 else 0
    return (t, df)


def p_from_t(t: float, df: float) -> float:
    """Rough two-tailed p-value from t and df (survival function approx)."""
    if df <= 0:
        return 1.0
    # Use the normal approx for large df, Student's for small
    # Regularized incomplete beta, I_x(df/2, 1/2) — cheap approximation:
    # Use the Abramowitz 26.5.21 continued fraction or just a known-safe gamma lib.
    # Simpler: rely on numpy.scipy if available; else fall back to a cheap bound.
    try:
        from scipy import stats  # type: ignore

        return float(2 * (1 - stats.t.cdf(abs(t), df)))
    except Exception:
        # Safe fallback: treat |t| > 2.0 as p < 0.05
        return 0.01 if abs(t) > 2.6 else (0.05 if abs(t) > 2.0 else 0.20)


def _report_overall(order, scored) -> dict[str, list[float]]:
    # 1) Overall mean ± std per model
    print(f"\n{'Model':<22} {'N':>5} {'Mean':>8} {'Std':>8} {'Min':>7} {'Max':>7}")
    print("-" * 62)
    model_scores: dict[str, list[float]] = {}
    for m in order:
        ss = [c["score"]["overall_score"] for c in scored[m] if good(c)]
        model_scores[m] = ss
        if not ss:
            print(f"{m:<22} {0:>5} {'-':>8} {'-':>8} {'-':>7} {'-':>7}")
            continue
        mean = statistics.mean(ss)
        std = statistics.stdev(ss) if len(ss) > 1 else 0.0
        print(f"{m:<22} {len(ss):>5d} {mean:>8.3f} {std:>8.3f} {min(ss):>7.3f} {max(ss):>7.3f}")
    return model_scores


def _report_per_scenario(order, scored) -> None:
    # 2) Per-scenario variance (for each scenario, what's the std across its repeats?)
    # This tells us how noisy a single (model, scenario) measurement is.
    print(f"\n{'Model':<22} {'Per-scenario std (mean across scenarios)':>50}")
    print("-" * 74)
    for m in order:
        per_scen: dict[str, list[float]] = {}
        for c in scored[m]:
            if not good(c):
                continue
            per_scen.setdefault(c.get("scenario", "?"), []).append(c["score"]["overall_score"])
        stds = [statistics.stdev(v) for v in per_scen.values() if len(v) > 1]
        if not stds:
            print(f"{m:<22} (needs N>1 to measure)")
            continue
        avg_std = statistics.mean(stds)
        max_std = max(stds)
        print(f"{m:<22} {avg_std:.3f} avg, {max_std:.3f} max across {len(stds)} scenarios")


def _report_per_category(order, scored) -> None:
    # 3) Per-category mean ± std
    cat_data: dict[str, dict[str, list[float]]] = {}
    for m in order:
        for c in scored[m]:
            if not good(c):
                continue
            cat = c.get("_category", "?")
            cat_data.setdefault(cat, {}).setdefault(m, []).append(c["score"]["overall_score"])
    print()
    print(f"{'Category':<14}", end="")
    for m in order:
        print(f" {m[:14]:>18}", end="")
    print()
    print("-" * (14 + 19 * len(order)))
    for cat in sorted(cat_data):
        print(f"{cat:<14}", end="")
        for m in order:
            v = cat_data[cat].get(m, [])
            if not v:
                print(f" {'-':>18}", end="")
                continue
            mean = statistics.mean(v)
            std = statistics.stdev(v) if len(v) > 1 else 0.0
            print(f" {mean:>8.3f} ±{std:>6.3f} ", end="")
        print()


def _report_pairwise(order, model_scores) -> None:
    # 4) Pairwise significance
    print("\nPairwise comparison (Welch's t-test, overall scores):")
    print(f"{'A':<22} {'B':<22} {'ΔMean':>8} {'t':>7} {'df':>7} {'p':>9}")
    print("-" * 78)
    for i, a in enumerate(order):
        for b in order[i + 1 :]:
            sa, sb = model_scores.get(a, []), model_scores.get(b, [])
            if len(sa) < 2 or len(sb) < 2:
                continue
            t, df = welch_t(sa, sb)
            p = p_from_t(t, df)
            delta = statistics.mean(sa) - statistics.mean(sb)
            sig = " ***" if p < 0.001 else (" **" if p < 0.01 else (" *" if p < 0.05 else ""))
            print(f"{a:<22} {b:<22} {delta:>+8.3f} {t:>7.2f} {df:>7.1f} {p:>9.4f}{sig}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument(
        "--order", nargs="+", default=None, help="Model order override (default: alphabetical)"
    )
    args = p.parse_args()

    d = Path(args.dir)
    scored = load_scored(d)
    if not scored:
        print("No scored_*.json files found")
        return

    order = args.order or sorted(scored.keys())
    order = [m for m in order if m in scored]

    print("\n" + "=" * 92)
    print(f"  VARIANCE REPORT — {d}")
    print("=" * 92)

    model_scores = _report_overall(order, scored)
    _report_per_scenario(order, scored)
    _report_per_category(order, scored)
    _report_pairwise(order, model_scores)


if __name__ == "__main__":
    main()
