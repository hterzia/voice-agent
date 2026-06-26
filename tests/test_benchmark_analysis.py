import pytest

from src.benchmark.analysis import bottleneck_breakdown, compare_runs, rank_configs


def test_bottleneck_breakdown():
    stage_means = {
        "vad_onset": 0.096,
        "asr_latency": 0.142,
        "llm_first_token": 0.623,
        "flusher_wait": 0.089,
        "tts_first_audio": 0.342,
    }
    result = bottleneck_breakdown(stage_means)
    assert result[0][0] == "llm_first_token"  # Biggest
    total_pct = sum(r[2] for r in result)
    assert abs(total_pct - 100.0) < 1.0


def test_bottleneck_empty():
    assert bottleneck_breakdown({}) == []


def test_compare_runs():
    summary_a = {"time_to_first_audio": {"mean": 1.5}, "wer": {"mean": 0.04}}
    summary_b = {"time_to_first_audio": {"mean": 1.2}, "wer": {"mean": 0.05}}
    comp = compare_runs(summary_a, summary_b)
    assert comp["time_to_first_audio"]["delta"] == pytest.approx(-0.3)
    assert comp["time_to_first_audio"]["delta_pct"] == pytest.approx(-20.0)
    assert comp["wer"]["delta"] == pytest.approx(0.01)


def test_compare_runs_zero_baseline():
    summary_a = {"metric": {"mean": 0.0}}
    summary_b = {"metric": {"mean": 1.0}}
    comp = compare_runs(summary_a, summary_b)
    assert comp["metric"]["delta"] == 1.0
    assert comp["metric"]["delta_pct"] is None  # Can't compute % from 0


def test_rank_configs():
    runs = [
        {"run_id": "r1", "ttfa_mean": 1.5, "constraints_passed": True},
        {"run_id": "r2", "ttfa_mean": 1.2, "constraints_passed": True},
        {"run_id": "r3", "ttfa_mean": 1.0, "constraints_passed": False},
    ]
    ranked = rank_configs(runs, metric="ttfa_mean", top=5)
    assert ranked[0]["run_id"] == "r2"
    assert len(ranked) == 2  # r3 excluded


def test_rank_configs_empty():
    assert rank_configs([], metric="ttfa_mean") == []
