"""Tests for the pipeline latency tracker."""

from __future__ import annotations

import time

from src.pipeline.latency_tracker import LatencyTracker


class TestLatencyTracker:
    """Suite covering recording, reporting, percentiles, and reset behaviour."""

    def test_record_and_report(self) -> None:
        """mark vad_end -> sleep 10 ms -> mark asr_done; interval >= 0.01 s."""
        tracker = LatencyTracker()
        tracker.mark("vad_end")
        time.sleep(0.01)
        tracker.mark("asr_done")

        result = tracker.finish()

        assert "vad_end_to_asr_done" in result
        assert result["vad_end_to_asr_done"] >= 0.01
        assert "total" in result
        assert result["total"] >= 0.01

    def test_percentiles(self) -> None:
        """Run 20 iterations and verify p50/p90 are positive."""
        tracker = LatencyTracker()

        for _ in range(20):
            tracker.mark("start")
            time.sleep(0.001)
            tracker.mark("end")
            tracker.finish()

        s = tracker.stats()

        assert "p50" in s
        assert "p90" in s
        assert "p99" in s
        assert "count" in s
        assert s["p50"] > 0
        assert s["p90"] > 0
        assert s["p99"] > 0
        assert s["count"] == 20

    def test_empty_stats(self) -> None:
        """A fresh tracker must return an empty dict from stats()."""
        tracker = LatencyTracker()
        assert tracker.stats() == {}

    def test_finish_clears_marks(self) -> None:
        """After finish(), a second finish() returns an empty dict."""
        tracker = LatencyTracker()
        tracker.mark("a")
        time.sleep(0.001)
        tracker.mark("b")

        first = tracker.finish()
        assert "a_to_b" in first

        second = tracker.finish()
        assert second == {}

    def test_reset_discards_marks(self) -> None:
        """reset() drops pending marks without recording to history."""
        tracker = LatencyTracker()
        tracker.mark("stale_a")
        tracker.mark("stale_b")

        tracker.reset()

        # No marks left — finish returns empty
        assert tracker.finish() == {}
        # Nothing was recorded to history
        assert tracker.stats() == {}

    def test_reset_preserves_history(self) -> None:
        """reset() only clears pending marks, not accumulated history."""
        tracker = LatencyTracker()

        # Complete one full cycle so history has an entry
        tracker.mark("a")
        time.sleep(0.001)
        tracker.mark("b")
        tracker.finish()
        assert tracker.stats()["count"] == 1

        # Add stale marks and reset — history should survive
        tracker.mark("stale")
        tracker.reset()
        assert tracker.stats()["count"] == 1
