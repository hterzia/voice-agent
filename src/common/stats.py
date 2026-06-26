"""Small shared statistics helpers (leaf util — no stage/product imports)."""

from __future__ import annotations


def interpolated_percentile(sorted_vals: list[float], n: int, pct: float) -> float:
    """Linear-interpolation percentile over an already-sorted list.

    ``pct`` is on a 0–100 scale (e.g. 50, 90, 99). ``n`` is ``len(sorted_vals)``.
    Shared by the benchmark metrics aggregator and the pipeline latency tracker,
    which previously held byte-identical copies. (``store._percentile`` keeps its
    own 0–1 ``pct`` convention and is intentionally separate.)
    """
    idx = pct / 100.0 * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
