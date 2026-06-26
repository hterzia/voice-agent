import pytest

from src.benchmark.metrics import aggregate_stats, compute_wer, normalize_text


def test_normalize_lowercases():
    assert normalize_text("Hello World") == "hello world"


def test_normalize_strips_punctuation():
    assert normalize_text("What's the weather?") == "what's the weather"


def test_normalize_preserves_contractions():
    assert "don't" in normalize_text("I don't know.")


def test_normalize_collapses_whitespace():
    assert normalize_text("too   many   spaces") == "too many spaces"


def test_wer_perfect():
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    wer, details = compute_wer("hello world", "hello world")
    assert wer == 0.0
    assert details["S"] == 0 and details["I"] == 0 and details["D"] == 0


def test_wer_substitution():
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    wer, details = compute_wer("hello world", "hello earth")
    assert details["S"] == 1 and details["N"] == 2


def test_wer_insertion():
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    wer, details = compute_wer("hello", "hello world")
    assert details["I"] == 1


def test_wer_deletion():
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    wer, details = compute_wer("hello world", "hello")
    assert details["D"] == 1


def test_wer_empty_hypothesis():
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    wer, details = compute_wer("hello world", "")
    assert wer == 1.0 and details["D"] == 2


def test_wer_can_exceed_one():
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    wer, _ = compute_wer("hi", "one two three four")
    assert wer > 1.0


def test_aggregate_stats_basic():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = aggregate_stats(values)
    assert stats["mean"] == 3.0
    assert stats["min"] == 1.0 and stats["max"] == 5.0
    assert "stddev" in stats and "p50" in stats and "p90" in stats


def test_aggregate_stats_single():
    stats = aggregate_stats([42.0])
    assert stats["mean"] == 42.0 and stats["stddev"] == 0.0


def test_aggregate_stats_empty():
    assert aggregate_stats([]) == {}
