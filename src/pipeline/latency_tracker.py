"""Lightweight latency tracker for voice-agent pipeline stages."""

from __future__ import annotations

import time

from src.common.stats import interpolated_percentile


class LatencyTracker:
    """Records timestamps at labeled pipeline stages and computes interval
    metrics including percentile statistics over accumulated history."""

    def __init__(self) -> None:
        self._marks: list[tuple[str, float]] = []
        self._history: list[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mark(self, label: str) -> None:
        """Record a labeled timestamp using the monotonic perf counter."""
        self._marks.append((label, time.perf_counter()))

    def reset(self) -> None:
        """Discard all pending marks without recording to history.

        Used at the start of each pipeline turn to prevent stale marks
        from an interrupted turn bleeding into the next turn's report.
        """
        self._marks = []

    def finish(self) -> dict[str, float]:
        """Compute intervals between consecutive marks, store the total
        latency in history, and reset marks for the next cycle.

        Returns a dict whose keys follow the pattern
        ``"{prev_label}_to_{curr_label}"`` for each consecutive pair,
        plus a ``"total"`` key spanning first mark to last mark.
        If fewer than two marks were recorded, returns an empty dict.
        """
        marks = self._marks
        self._marks = []

        if len(marks) < 2:
            return {}

        intervals: dict[str, float] = {}
        for i in range(1, len(marks)):
            prev_label, prev_time = marks[i - 1]
            curr_label, curr_time = marks[i]
            key = f"{prev_label}_to_{curr_label}"
            intervals[key] = curr_time - prev_time

        total = marks[-1][1] - marks[0][1]
        intervals["total"] = total
        self._history.append(total)

        return intervals

    def elapsed_between(self, start_label: str, end_label: str) -> float | None:
        """Seconds between the first ``start_label`` mark and the first
        ``end_label`` mark recorded after it, or ``None`` if either is missing.

        Read-only — does not consume marks. Safe to call before
        :meth:`finish` to extract specific intervals (e.g. ttfa) for metrics.
        """
        start_t: float | None = None
        for label, t in self._marks:
            if start_t is None:
                if label == start_label:
                    start_t = t
                continue
            if label == end_label:
                return t - start_t
        return None

    def stats(self) -> dict[str, float]:
        """Return p50, p90, p99, and count from the accumulated total-latency
        history.  Returns an empty dict when no history exists."""
        if not self._history:
            return {}

        sorted_hist = sorted(self._history)
        n = len(sorted_hist)

        return {
            "p50": self._percentile(sorted_hist, n, 50),
            "p90": self._percentile(sorted_hist, n, 90),
            "p99": self._percentile(sorted_hist, n, 99),
            "count": n,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _percentile(sorted_data: list[float], n: int, pct: int) -> float:
        """Linear-interpolation percentile — see :func:`src.common.stats.interpolated_percentile`."""
        return interpolated_percentile(sorted_data, n, pct)
