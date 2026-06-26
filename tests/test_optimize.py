"""Unit tests for scripts/optimize.py — focused on the pure, extracted helpers.

``scripts`` is not a Python package, so the module is loaded by file path and
registered in ``sys.modules`` (the latter is required for its ``@dataclass`` to
resolve type annotations during exec). These tests cover the behavior-preserving
helpers split out of the large ``optimize`` / ``run_sweep`` functions:

  - constraint construction (``make_wer_constraints``)
  - constraint persistence + pass aggregation (``record_constraint_checks``)
  - round selection (``select_initial_rounds``)
  - baseline lookup / override recovery (DB-query helpers, mocked store)
  - worker construction and bottleneck ordering

No GPU, servers, or DB are required — the store is a light mock.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# ---------------------------------------------------------------------------
# Module loading: scripts/ has no __init__.py, so import by path.
# Register in sys.modules before exec so the @dataclass decorator can resolve
# its annotations (otherwise dataclasses raises on cls.__module__ lookup).
# ---------------------------------------------------------------------------

_OPTIMIZE_PATH = Path(__file__).resolve().parent.parent / "scripts" / "optimize.py"


def _load_optimize():
    spec = importlib.util.spec_from_file_location("optimize_script", _OPTIMIZE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["optimize_script"] = module
    spec.loader.exec_module(module)
    return module


opt = _load_optimize()


# ---------------------------------------------------------------------------
# Smoke / import
# ---------------------------------------------------------------------------


def test_module_imports_and_exposes_public_helpers():
    """The script imports cleanly and the refactored seams are present."""
    for name in (
        "optimize",
        "run_sweep",
        "run_sweep_screening",
        "run_sweep_confirmation",
        "make_wer_constraints",
        "record_constraint_checks",
        "select_initial_rounds",
        "find_existing_baseline",
        "recover_accumulated_overrides",
        "print_dry_run_plan",
        "run_optimization_rounds",
        "print_final_report",
        "log_bottleneck",
    ):
        assert hasattr(opt, name), f"missing {name}"


# ---------------------------------------------------------------------------
# make_wer_constraints — pure
# ---------------------------------------------------------------------------


def test_make_wer_constraints_adds_margin_to_baseline():
    c = opt.make_wer_constraints(0.28)
    assert c == {"wer": {"max": pytest.approx(0.28 + opt.WER_MARGIN_MEAN), "action": "fail"}}


def test_make_wer_constraints_zero_baseline():
    c = opt.make_wer_constraints(0.0)
    assert c["wer"]["max"] == pytest.approx(opt.WER_MARGIN_MEAN)
    assert c["wer"]["action"] == "fail"


def test_make_wer_constraints_default_baseline_matches_run_sweep_default():
    # run_sweep's baseline_wer defaults to 0.30; the constraint should track it.
    c = opt.make_wer_constraints(0.30)
    assert c["wer"]["max"] == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# record_constraint_checks — persists rows and aggregates pass/fail
# ---------------------------------------------------------------------------


def _constraint_row(metric, threshold, actual, passed, action="fail"):
    return {
        "metric": metric,
        "threshold": threshold,
        "actual": actual,
        "action": action,
        "passed": passed,
    }


def test_record_constraint_checks_all_pass_returns_true():
    store = MagicMock()
    results = [
        _constraint_row("wer.mean", 0.35, 0.30, True),
        _constraint_row("ttfa.p50", 1.0, 0.5, True),
    ]
    assert opt.record_constraint_checks(store, "run-1", results) is True
    assert store.insert_constraint_check.call_count == 2


def test_record_constraint_checks_any_fail_returns_false():
    store = MagicMock()
    results = [
        _constraint_row("wer.mean", 0.35, 0.40, False),
        _constraint_row("ttfa.p50", 1.0, 0.5, True),
    ]
    assert opt.record_constraint_checks(store, "run-2", results) is False
    assert store.insert_constraint_check.call_count == 2


def test_record_constraint_checks_empty_returns_true_and_no_inserts():
    store = MagicMock()
    # all([]) is True — an unconstrained run "passes"; behavior preserved.
    assert opt.record_constraint_checks(store, "run-3", []) is True
    store.insert_constraint_check.assert_not_called()


def test_record_constraint_checks_forwards_fields_to_store():
    store = MagicMock()
    row = _constraint_row("wer.mean", 0.35, 0.31, True, action="warn")
    opt.record_constraint_checks(store, "run-4", [row])
    store.insert_constraint_check.assert_called_once_with(
        run_id="run-4",
        case_id=None,
        metric="wer.mean",
        threshold=0.35,
        actual=0.31,
        action="warn",
        passed=True,
    )


def test_record_constraint_checks_matches_inline_loop_with_check_constraints():
    """End-to-end against the real check_constraints helper used in the sweep."""
    from src.benchmark.experiment import check_constraints

    store = MagicMock()
    constraints = opt.make_wer_constraints(0.30)  # max mean 0.35

    passing_summary = {"wer": {"mean": 0.32}}
    failing_summary = {"wer": {"mean": 0.50}}

    assert opt.record_constraint_checks(
        store, "ok", check_constraints(passing_summary, constraints)
    )
    assert not opt.record_constraint_checks(
        store, "bad", check_constraints(failing_summary, constraints)
    )


# ---------------------------------------------------------------------------
# select_initial_rounds — pure round ordering
# ---------------------------------------------------------------------------


def test_select_initial_rounds_start_round_uses_fixed_window():
    rounds = opt.select_initial_rounds(
        baseline_summary={},
        completed_rounds=set(),
        max_rounds=2,
        start_round=2,
        dynamic_ordering=True,  # ignored when start_round is set
    )
    # start_round is 1-indexed -> slice [1:3] of OPTIMIZATION_ROUNDS
    assert rounds == opt.OPTIMIZATION_ROUNDS[1:3]


def test_select_initial_rounds_static_takes_head():
    rounds = opt.select_initial_rounds(
        baseline_summary={},
        completed_rounds=set(),
        max_rounds=3,
        start_round=None,
        dynamic_ordering=False,
    )
    assert rounds == opt.OPTIMIZATION_ROUNDS[:3]


def test_select_initial_rounds_dynamic_orders_by_bottleneck():
    # LLM dominates -> the llm rounds should come before flush/asr/tts rounds.
    summary = {
        "asr_latency": {"p50": 0.05},
        "llm_first_token": {"p50": 0.90},
        "flusher_wait": {"p50": 0.02},
        "tts_first_audio": {"p50": 0.03},
    }
    rounds = opt.select_initial_rounds(
        baseline_summary=summary,
        completed_rounds=set(),
        max_rounds=8,
        start_round=None,
        dynamic_ordering=True,
    )
    names = [r["name"] for r in rounds]
    # llm rounds are first since llm_first_token is the top bottleneck
    assert names[0] in opt.STAGE_TO_ROUNDS["llm_first_token"]
    assert "sweep-llm-max-tokens" in names


def test_select_initial_rounds_respects_max_rounds():
    summary = {"llm_first_token": {"p50": 0.9}}
    rounds = opt.select_initial_rounds(
        baseline_summary=summary,
        completed_rounds=set(),
        max_rounds=1,
        start_round=None,
        dynamic_ordering=True,
    )
    assert len(rounds) == 1


# ---------------------------------------------------------------------------
# find_existing_baseline / recover_accumulated_overrides — DB query seams
# ---------------------------------------------------------------------------


class _FakeCursor:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeStore:
    """Minimal stand-in: ._conn.execute(...).fetchone() and get_run_summary()."""

    def __init__(self, row, summary=None):
        self._row = row
        self._summary = summary or {}
        self._conn = MagicMock()
        self._conn.execute.return_value = _FakeCursor(row)

    def get_run_summary(self, run_id):
        return self._summary


def test_find_existing_baseline_none_when_no_rows():
    store = _FakeStore(row=None)
    assert opt.find_existing_baseline(store) == (None, None, None)


def test_find_existing_baseline_returns_id_summary_ttfa():
    summary = {"time_to_first_audio": {"p50": 1.23}}
    store = _FakeStore(row={"run_id": "base-1", "ttfa": 1.23}, summary=summary)
    rid, summ, ttfa = opt.find_existing_baseline(store)
    assert rid == "base-1"
    assert summ is summary
    assert ttfa == 1.23


def test_recover_accumulated_overrides_parses_json():
    store = _FakeStore(row={"overrides": '{"llm.max_tokens": 64}'})
    assert opt.recover_accumulated_overrides(store) == {"llm.max_tokens": 64}


def test_recover_accumulated_overrides_empty_when_no_sweep():
    store = _FakeStore(row=None)
    assert opt.recover_accumulated_overrides(store) == {}


def test_recover_accumulated_overrides_null_overrides_yields_empty():
    store = _FakeStore(row={"overrides": None})
    assert opt.recover_accumulated_overrides(store) == {}


# ---------------------------------------------------------------------------
# get_workers — worker pool construction (pure)
# ---------------------------------------------------------------------------


def test_get_workers_default_count_from_env(monkeypatch):
    monkeypatch.setenv("OPTIMIZE_WORKERS", "2")
    workers = opt.get_workers()
    assert len(workers) == 2
    assert workers[0].asr_port == 8003
    assert workers[1].asr_port == 8103


def test_get_workers_explicit_count_and_port_offsets():
    workers = opt.get_workers(3)
    assert [w.id for w in workers] == [0, 1, 2]
    assert workers[2].llm_port == 8011 + 2 * 100
    assert workers[2].tts_port == 8013 + 2 * 100
    assert workers[1].name == "worker-1"


# ---------------------------------------------------------------------------
# get_bottleneck / order_rounds_by_bottleneck — pure ordering logic
# ---------------------------------------------------------------------------


def test_get_bottleneck_sorts_by_p50_descending():
    summary = {
        "asr_latency": {"p50": 0.5},
        "llm_first_token": {"p50": 0.2},
        "flusher_wait": {"p50": 0.1},
        "tts_first_audio": {"p50": 0.2},
    }
    breakdown = opt.get_bottleneck(summary)
    assert breakdown[0][0] == "asr_latency"  # largest first
    assert breakdown[0][1] == 0.5


def test_order_rounds_by_bottleneck_skips_completed():
    summary = {"asr_latency": {"p50": 0.9}}
    ordered = opt.order_rounds_by_bottleneck(
        summary,
        completed_rounds={"sweep-asr-max-tokens"},
        max_rounds=8,
    )
    names = [r["name"] for r in ordered]
    assert "sweep-asr-max-tokens" not in names
    # other asr-stage rounds are still eligible
    assert "sweep-vad-silence" in names


def test_order_rounds_by_bottleneck_appends_unmapped_rounds():
    # Empty breakdown -> stage mapping contributes nothing, but every
    # OPTIMIZATION_ROUND should still appear (via the unmapped fallback).
    ordered = opt.order_rounds_by_bottleneck({}, completed_rounds=set(), max_rounds=99)
    assert {r["name"] for r in ordered} == {r["name"] for r in opt.OPTIMIZATION_ROUNDS}
