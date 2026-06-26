"""Tests for src.diagnostics.turn_metrics — pure, no GPU/servers/network.

Imports the submodule directly (not the package root) so these tests don't
depend on sibling modules in src/diagnostics.
"""

from __future__ import annotations

import json
import math

from src.diagnostics.turn_metrics import (
    DEFAULT_RING_SIZE,
    MetricsSink,
    TurnMetrics,
    get_metrics_sink,
)


def test_turn_metrics_to_dict_and_json_roundtrip():
    m = TurnMetrics(turn_id="t1", surface="phone", asr_rms=0.12, llm_chars=42)
    d = m.to_dict()
    assert d["turn_id"] == "t1"
    assert d["surface"] == "phone"
    assert d["asr_rms"] == 0.12
    assert d["llm_chars"] == 42
    # Unset fields default to None (still present in the dict).
    assert d["ttfa_ms"] is None
    # to_json is parseable and matches to_dict.
    assert json.loads(m.to_json()) == d


def test_record_two_metrics_writes_two_json_lines_and_ring(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    sink = MetricsSink(path=log_path)

    sink.record(TurnMetrics(turn_id="a", surface="web"))
    sink.record(TurnMetrics(turn_id="b", surface="phone"))

    # Two parseable JSON lines on disk.
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["turn_id"] == "a"
    assert parsed[1]["turn_id"] == "b"

    # recent() returns them, newest last.
    recent = sink.recent()
    assert [r["turn_id"] for r in recent] == ["a", "b"]


def test_record_accepts_plain_dict(tmp_path):
    sink = MetricsSink(path=tmp_path / "m.jsonl")
    sink.record({"turn_id": "raw", "surface": "native"})
    recent = sink.recent()
    assert recent == [{"turn_id": "raw", "surface": "native"}]


def test_ring_buffer_respects_maxlen():
    sink = MetricsSink(path="/dev/null", ring_size=2)
    for i in range(5):
        sink.record(TurnMetrics(turn_id=str(i)))
    recent = sink.recent()
    assert [r["turn_id"] for r in recent] == ["3", "4"]


def test_record_with_unwritable_path_does_not_raise():
    # A path whose parent is a non-directory cannot be opened for append.
    sink = MetricsSink(path="/nonexistent_dir_xyz/sub/metrics.jsonl")
    # Must not raise despite the file write failing.
    sink.record(TurnMetrics(turn_id="z"))
    # Ring buffer is still updated even when the disk write fails.
    assert [r["turn_id"] for r in sink.recent()] == ["z"]


def test_get_metrics_sink_is_lazy_singleton():
    s1 = get_metrics_sink()
    s2 = get_metrics_sink()
    assert s1 is s2
    assert isinstance(s1, MetricsSink)


def test_default_ring_size_constant():
    assert DEFAULT_RING_SIZE == 50


# --- New fields: presence + defaults ---


def test_new_fields_default_to_none():
    m = TurnMetrics()
    d = m.to_dict()
    expected_none = [
        # ASR
        "asr_dropped_reason",
        # LLM
        "llm_prompt_tokens",
        "llm_completion_tokens",
        "llm_cached_tokens",
        "llm_tokens_per_sec",
        "llm_finish_reason",
        "llm_temperature",
        "llm_max_tokens",
        "llm_top_p",
        "llm_repetition_penalty",
        # TTS
        "tts_chunks",
        "tts_total_samples",
        "tts_voice",
        "tts_sample_rate",
        # Flushing
        "flush_count",
        "first_flush_trigger",
        # Interruption
        "interrupt_count",
        "backchannel_count",
        # Queue depth snapshot
        "q_capture_depth",
        "q_asr_depth",
        "q_playback_depth",
    ]
    for name in expected_none:
        assert name in d, f"missing field {name}"
        assert d[name] is None, f"{name} should default to None"
    # Preserved existing fields.
    assert d["turn_id"] is None
    assert d["playback_underruns"] is None
    assert d["asr_clip_pct"] is None
    assert d["asr_detected_lang"] is None


def test_new_fields_assignable():
    m = TurnMetrics(
        turn_id="t",
        asr_dropped_reason="non_english",
        llm_prompt_tokens=120,
        llm_completion_tokens=30,
        llm_cached_tokens=64,
        llm_tokens_per_sec=42.5,
        llm_finish_reason="stop",
        llm_temperature=0.1,
        llm_max_tokens=80,
        llm_top_p=0.9,
        llm_repetition_penalty=1.1,
        tts_chunks=5,
        tts_total_samples=24000,
        tts_voice="aiden",
        tts_sample_rate=24000,
        flush_count=3,
        first_flush_trigger="boundary",
        interrupt_count=1,
        backchannel_count=2,
        q_capture_depth=0,
        q_asr_depth=1,
        q_playback_depth=4,
    )
    d = m.to_dict()
    assert d["asr_dropped_reason"] == "non_english"
    assert d["llm_tokens_per_sec"] == 42.5
    assert d["llm_finish_reason"] == "stop"
    assert d["tts_voice"] == "aiden"
    assert d["first_flush_trigger"] == "boundary"
    assert d["q_playback_depth"] == 4
    # Still JSON serialisable.
    assert json.loads(m.to_json()) == d


# --- summary() ---


def test_summary_empty_ring_is_well_formed():
    sink = MetricsSink(path="/dev/null")
    s = sink.summary()
    assert s["n_turns"] == 0
    for key in (
        "ttfa_ms_p50",
        "ttfa_ms_p95",
        "total_ms_p50",
        "total_ms_p95",
        "llm_first_token_ms_p50",
        "llm_first_token_ms_p95",
        "llm_tokens_per_sec_p50",
        "llm_tokens_per_sec_p95",
    ):
        assert s[key] is None
    for key in (
        "empty_asr_rate",
        "dropped_non_english_rate",
        "backchannel_rate",
        "interrupt_rate",
        "underrun_turn_rate",
    ):
        assert s[key] == 0.0
    assert s["n_turns_by_surface"] == {}


def test_summary_percentiles():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    # ttfa_ms = 0..100 step ... use 0,25,50,75,100 for known percentiles.
    for v in (0.0, 25.0, 50.0, 75.0, 100.0):
        sink.record(TurnMetrics(turn_id=str(v), ttfa_ms=v, total_ms=v * 2))
    s = sink.summary()
    assert s["n_turns"] == 5
    # numpy.percentile linear interp: p50 of [0,25,50,75,100] = 50.
    assert s["ttfa_ms_p50"] == 50.0
    assert s["ttfa_ms_p95"] == 95.0  # interp between 75 and 100 at 0.95
    assert s["total_ms_p50"] == 100.0


def test_summary_skips_none_fields_for_percentiles():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record(TurnMetrics(turn_id="a", ttfa_ms=10.0))
    sink.record(TurnMetrics(turn_id="b"))  # ttfa_ms None — skipped
    sink.record(TurnMetrics(turn_id="c", ttfa_ms=30.0))
    s = sink.summary()
    assert s["n_turns"] == 3
    # Only 10 and 30 considered.
    assert s["ttfa_ms_p50"] == 20.0
    # llm_first_token_ms never set -> None.
    assert s["llm_first_token_ms_p50"] is None


def test_summary_skips_non_finite_for_percentiles():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record(TurnMetrics(turn_id="a", ttfa_ms=10.0))
    sink.record(TurnMetrics(turn_id="b", ttfa_ms=float("nan")))  # skipped
    sink.record(TurnMetrics(turn_id="c", ttfa_ms=float("inf")))  # skipped
    sink.record(TurnMetrics(turn_id="d", ttfa_ms=30.0))
    s = sink.summary()
    # NaN/inf must not poison the percentile (would otherwise be NaN).
    assert s["ttfa_ms_p50"] == 20.0
    assert math.isfinite(s["ttfa_ms_p95"])


def test_summary_rates():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record(TurnMetrics(turn_id="1", asr_empty=True))
    sink.record(TurnMetrics(turn_id="2", asr_dropped_reason="non_english"))
    sink.record(TurnMetrics(turn_id="3", backchannel_count=2))
    sink.record(TurnMetrics(turn_id="4", asr_dropped_reason="backchannel"))
    sink.record(TurnMetrics(turn_id="5", interrupt_count=1))
    sink.record(TurnMetrics(turn_id="6", playback_underruns=3))
    sink.record(TurnMetrics(turn_id="7"))  # nothing
    s = sink.summary()
    assert s["n_turns"] == 7
    assert s["empty_asr_rate"] == 1 / 7
    assert s["dropped_non_english_rate"] == 1 / 7
    # backchannel: turn 3 (count>0) + turn 4 (reason) = 2/7
    assert s["backchannel_rate"] == 2 / 7
    assert s["interrupt_rate"] == 1 / 7
    assert s["underrun_turn_rate"] == 1 / 7


def test_summary_zero_underrun_not_counted():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record(TurnMetrics(turn_id="1", playback_underruns=0))
    sink.record(TurnMetrics(turn_id="2", interrupt_count=0))
    s = sink.summary()
    assert s["underrun_turn_rate"] == 0.0
    assert s["interrupt_rate"] == 0.0


def test_summary_counts_by_surface():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record(TurnMetrics(turn_id="1", surface="web"))
    sink.record(TurnMetrics(turn_id="2", surface="web"))
    sink.record(TurnMetrics(turn_id="3", surface="phone"))
    sink.record(TurnMetrics(turn_id="4"))  # no surface
    s = sink.summary()
    assert s["n_turns_by_surface"] == {"web": 2, "phone": 1}


def test_summary_tolerates_dict_records_missing_fields():
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record({"turn_id": "raw"})  # missing everything else
    s = sink.summary()
    assert s["n_turns"] == 1
    assert s["ttfa_ms_p50"] is None
    assert s["empty_asr_rate"] == 0.0
    assert s["n_turns_by_surface"] == {}


def test_summary_str_in_percentile_field_degrades_only_that_field(tmp_path):
    # Regression: a str in one percentile field used to make math.isfinite raise
    # TypeError, caught by the broad except, discarding the ENTIRE summary
    # (n_turns=0 on a non-empty ring). Now only that one field degrades to None;
    # other fields, rates, and n_turns stay correct.
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record({"turn_id": "a", "ttfa_ms": "oops", "total_ms": 100.0, "surface": "web"})
    sink.record({"turn_id": "b", "ttfa_ms": 20.0, "total_ms": 200.0, "surface": "web"})
    s = sink.summary()
    assert s["n_turns"] == 2  # NOT poisoned to 0
    # Only the finite ttfa_ms (20.0) survives; the str is dropped, not fatal.
    assert s["ttfa_ms_p50"] == 20.0
    # The clean field is unaffected.
    assert s["total_ms_p50"] == 150.0
    # Rates + surface counts still computed.
    assert s["n_turns_by_surface"] == {"web": 2}


def test_summary_bool_not_averaged_in_percentiles():
    # bool subclasses int; True/False must NOT be treated as 1.0/0.0 samples.
    sink = MetricsSink(path="/dev/null", ring_size=100)
    sink.record({"turn_id": "a", "ttfa_ms": True})  # bool — excluded
    sink.record({"turn_id": "b", "ttfa_ms": False})  # bool — excluded
    s = sink.summary()
    assert s["n_turns"] == 2
    # No real numeric samples → None, not 0.5/1.0/0.0.
    assert s["ttfa_ms_p50"] is None
    assert s["ttfa_ms_p95"] is None


def test_record_rotates_jsonl_when_over_max_size(tmp_path, monkeypatch):
    # Both sinks share the rotating-append helper; exercise it from MetricsSink.
    monkeypatch.setenv("VA_DIAG_LOG_MAX_BYTES", "150")
    path = tmp_path / "metrics.jsonl"
    sink = MetricsSink(path=path, ring_size=100)
    for i in range(6):
        sink.record(TurnMetrics(turn_id=f"turn-{i}", surface="phone"))

    rotated = path.with_name(path.name + ".1")
    assert rotated.exists(), "expected a rotated .1 file once over the cap"
    assert path.stat().st_size < 1500  # active file bounded
    # Ring buffer holds all six regardless of rotation.
    assert [r["turn_id"] for r in sink.recent()] == [f"turn-{i}" for i in range(6)]


def test_record_drops_non_serialisable_row_without_raising(tmp_path):
    # allow_nan=False + no default=str: a non-JSON value is dropped from the
    # file (logged) but the ring is still updated and no exception escapes.
    path = tmp_path / "metrics.jsonl"
    sink = MetricsSink(path=path, ring_size=10)
    sink.record({"turn_id": "ok", "surface": "web"})
    sink.record({"turn_id": "bad", "blob": object()})  # not JSON-serialisable
    # Ring has both; file has only the serialisable one.
    assert [r["turn_id"] for r in sink.recent()] == ["ok", "bad"]
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["turn_id"] == "ok"
