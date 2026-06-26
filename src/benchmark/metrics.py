"""WER computation, text normalization, and latency aggregation."""

from __future__ import annotations

import re
import statistics
import unicodedata

from src.common.stats import interpolated_percentile


def normalize_text(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<!\w)['\u2019]|['\u2019](?!\w)", "", text)
    text = re.sub(r"[^\w\s'\u2019]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer(reference: str, hypothesis: str) -> tuple[float, dict]:
    import jiwer

    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    if not ref_norm:
        n_hyp = len(hyp_norm.split()) if hyp_norm else 0
        return (0.0 if not hyp_norm else 1.0), {"S": 0, "I": n_hyp, "D": 0, "N": 0}
    output = jiwer.process_words(ref_norm, hyp_norm)
    return output.wer, {
        "S": output.substitutions,
        "I": output.insertions,
        "D": output.deletions,
        "N": len(ref_norm.split()),
    }


def _percentile(sorted_vals: list[float], n: int, pct: float) -> float:
    """Interpolated percentile — see :func:`src.common.stats.interpolated_percentile`."""
    return interpolated_percentile(sorted_vals, n, pct)


def aggregate_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    n = len(values)
    sorted_vals = sorted(values)
    return {
        "mean": statistics.mean(values),
        "stddev": statistics.stdev(values) if n > 1 else 0.0,
        "p50": _percentile(sorted_vals, n, 50),
        "p90": _percentile(sorted_vals, n, 90),
        "p99": _percentile(sorted_vals, n, 99),
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
    }
