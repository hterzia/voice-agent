"""Tests for src.diagnostics.infra_metrics — pure parsers + collector seams.

No live servers or GPU required: the Prometheus parser runs against a captured
fixture, gpu_stats uses an injected runner, and the collector uses a fake fetch.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from src.diagnostics.infra_metrics import (
    InfraMetricsCollector,
    get_infra_collector,
    gpu_stats,
    parse_prometheus,
    set_infra_collector,
)

FIXTURE = Path(__file__).parent / "fixtures" / "vllm_metrics_sample.txt"


# --- parse_prometheus -------------------------------------------------------


def _fixture_text() -> str:
    return FIXTURE.read_text()


def test_parse_prometheus_histogram_means():
    out = parse_prometheus(_fixture_text())
    # ttft: sum=12.5, count=100 → 0.125
    assert out["ttft_mean_s"] == pytest.approx(0.125)
    # queue: sum=4.0, count=100 → 0.04
    assert out["queue_time_mean_s"] == pytest.approx(0.04)


def test_parse_prometheus_prefix_cache_hit_rate():
    out = parse_prometheus(_fixture_text())
    assert out["prefix_cache_hits_total"] == pytest.approx(300000.0)
    assert out["prefix_cache_queries_total"] == pytest.approx(400000.0)
    assert out["prefix_cache_hit_rate"] == pytest.approx(0.75)


def test_parse_prometheus_gauges_and_counters():
    out = parse_prometheus(_fixture_text())
    assert out["kv_cache_usage_perc"] == pytest.approx(0.42)
    assert out["num_requests_running"] == pytest.approx(2.0)
    assert out["num_requests_waiting"] == pytest.approx(1.0)
    assert out["num_preemptions_total"] == pytest.approx(3.0)
    assert out["generation_tokens_total"] == pytest.approx(152340.0)
    assert out["prompt_tokens_total"] == pytest.approx(488112.0)


def test_parse_prometheus_success_by_reason():
    out = parse_prometheus(_fixture_text())
    by_reason = out["request_success_by_reason"]
    assert by_reason == {"stop": 87.0, "length": 10.0, "abort": 3.0}


def test_parse_prometheus_empty_and_malformed_never_raise():
    assert parse_prometheus("") == {}
    assert parse_prometheus("garbage line with no value\n# just a comment\n{}{}") == {}
    # Partial / truncated input yields a partial dict, not an exception.
    partial = 'vllm:num_requests_running{engine="0"} 5.0\nthis is broken {'
    out = parse_prometheus(partial)
    assert out["num_requests_running"] == pytest.approx(5.0)


def test_parse_prometheus_handles_missing_prefix():
    # Same metric names without the vllm: prefix should still parse.
    text = 'num_requests_running{model="x"} 7.0\n'
    out = parse_prometheus(text)
    assert out["num_requests_running"] == pytest.approx(7.0)


def test_parse_prometheus_guards_zero_count_histogram():
    text = (
        'vllm:time_to_first_token_seconds_sum{m="x"} 0.0\n'
        'vllm:time_to_first_token_seconds_count{m="x"} 0.0\n'
    )
    out = parse_prometheus(text)
    assert "ttft_mean_s" not in out  # guarded — no div by zero


def test_parse_prometheus_guards_zero_queries_hit_rate():
    text = 'vllm:prefix_cache_hits_total{m="x"} 0.0\nvllm:prefix_cache_queries_total{m="x"} 0.0\n'
    out = parse_prometheus(text)
    assert "prefix_cache_hit_rate" not in out


# --- NaN / Inf robustness (fix A) -------------------------------------------


@pytest.mark.parametrize("token", ["NaN", "+Inf", "-Inf", "inf", "nan"])
def test_parse_prometheus_drops_non_finite_gauge(token):
    # Prometheus text legitimately carries NaN/+Inf/-Inf. A non-finite gauge
    # must be OMITTED (not stored as NaN, which would break allow_nan=False JSON).
    text = f'vllm:num_requests_running{{m="x"}} {token}\n'
    out = parse_prometheus(text)
    assert "num_requests_running" not in out
    # And the surviving dict serialises under strict JSON.
    json.dumps(out, allow_nan=False)


def test_parse_prometheus_mixed_finite_and_non_finite():
    text = (
        'vllm:num_requests_running{m="x"} NaN\n'  # dropped
        'vllm:num_requests_waiting{m="x"} 3.0\n'  # kept
    )
    out = parse_prometheus(text)
    assert "num_requests_running" not in out
    assert out["num_requests_waiting"] == pytest.approx(3.0)
    json.dumps(out, allow_nan=False)


def test_parse_prometheus_histogram_non_finite_sum_omits_key():
    # A would-be-non-finite mean (Inf sum / finite count) must omit the key.
    text = (
        'vllm:time_to_first_token_seconds_sum{m="x"} +Inf\n'
        'vllm:time_to_first_token_seconds_count{m="x"} 100.0\n'
    )
    out = parse_prometheus(text)
    assert "ttft_mean_s" not in out
    json.dumps(out, allow_nan=False)


# --- gpu_stats --------------------------------------------------------------


def test_gpu_stats_parses_sample_csv():
    sample = "0, 35, 12000, 32607, 210.50, 64\n1, 88, 30000, 32607, 295.00, 71\n"
    rows = gpu_stats(runner=lambda args: sample)
    assert len(rows) == 2
    assert rows[0] == {
        "index": 0,
        "util_pct": 35.0,
        "mem_used_mb": 12000.0,
        "mem_total_mb": 32607.0,
        "power_w": 210.5,
        "temp_c": 64.0,
    }
    assert rows[1]["index"] == 1
    assert rows[1]["power_w"] == pytest.approx(295.0)


def test_gpu_stats_missing_binary_returns_empty():
    def boom(args):
        raise FileNotFoundError("nvidia-smi: not found")

    assert gpu_stats(runner=boom) == []


def test_gpu_stats_skips_unparseable_rows():
    sample = (
        "0, 35, 12000, 32607, 210.50, 64\n"
        "1, [N/A], 30000, 32607, [N/A], 71\n"  # bad row dropped, not fatal
    )
    rows = gpu_stats(runner=lambda args: sample)
    assert len(rows) == 1
    assert rows[0]["index"] == 0


# --- InfraMetricsCollector --------------------------------------------------


def _no_gpu(args):
    raise FileNotFoundError("no gpu in tests")


async def test_poll_once_appends_one_ring_entry(tmp_path):
    text = _fixture_text()

    async def fake_fetch(url: str) -> str:
        return text

    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012", "asr": "http://x:8003"},
        fetch=fake_fetch,
        gpu_runner=_no_gpu,
        path=tmp_path / "infra.jsonl",
    )
    snap = await collector.poll_once()

    assert len(collector.recent()) == 1
    assert collector.recent()[0] is snap
    assert snap["turn_id"] is None
    assert "ts" in snap
    assert snap["gpu"] == []
    # Both endpoints parsed.
    assert snap["llm"]["ttft_mean_s"] == pytest.approx(0.125)
    assert snap["asr"]["num_requests_running"] == pytest.approx(2.0)

    # JSONL line was written.
    lines = (tmp_path / "infra.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["llm"]["prefix_cache_hit_rate"] == pytest.approx(0.75)


async def test_poll_once_failing_endpoint_yields_empty_without_raising(tmp_path):
    good_text = _fixture_text()

    async def flaky_fetch(url: str) -> str:
        if "8003" in url:
            raise RuntimeError("asr down")
        return good_text

    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012", "asr": "http://x:8003"},
        fetch=flaky_fetch,
        gpu_runner=_no_gpu,
        path=tmp_path / "infra.jsonl",
    )
    snap = await collector.poll_once()

    assert snap["asr"] == {}  # failing endpoint → empty, did not abort
    assert snap["llm"]["ttft_mean_s"] == pytest.approx(0.125)  # other survived
    assert len(collector.recent()) == 1


async def test_run_polls_then_cancels_cleanly(tmp_path):
    calls = {"n": 0}

    async def fake_fetch(url: str) -> str:
        calls["n"] += 1
        return 'vllm:num_requests_running{m="x"} 1.0\n'

    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012"},
        fetch=fake_fetch,
        gpu_runner=_no_gpu,
        path=tmp_path / "infra.jsonl",
    )
    task = asyncio.create_task(collector.run(0.01))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(collector.recent()) >= 1


def test_module_level_collector_accessor():
    set_infra_collector(None)
    assert get_infra_collector() is None
    c = InfraMetricsCollector(endpoints={}, gpu_runner=_no_gpu)
    set_infra_collector(c)
    assert get_infra_collector() is c
    set_infra_collector(None)  # reset for other tests


async def test_poll_once_uses_injected_gpu_runner_via_to_thread(tmp_path):
    # gpu_stats now runs through asyncio.to_thread; the injected runner seam
    # must still be honoured and a missing-binary runner must yield [].
    used = {"n": 0}

    def fake_gpu(args):
        used["n"] += 1
        return "0, 35, 12000, 32607, 210.50, 64\n"

    async def fake_fetch(url: str) -> str:
        return 'vllm:num_requests_running{m="x"} 1.0\n'

    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012"},
        fetch=fake_fetch,
        gpu_runner=fake_gpu,
        path=tmp_path / "infra.jsonl",
    )
    snap = await collector.poll_once()
    assert used["n"] == 1
    assert snap["gpu"] == [
        {
            "index": 0,
            "util_pct": 35.0,
            "mem_used_mb": 12000.0,
            "mem_total_mb": 32607.0,
            "power_w": 210.5,
            "temp_c": 64.0,
        }
    ]


async def test_poll_once_drops_non_finite_metric_and_writes_strict_json(tmp_path):
    # An endpoint emitting NaN must not corrupt the JSONL (no bare NaN token).
    async def fake_fetch(url: str) -> str:
        return (
            'vllm:num_requests_running{m="x"} NaN\n'  # dropped
            'vllm:num_requests_waiting{m="x"} 2.0\n'  # kept
        )

    path = tmp_path / "infra.jsonl"
    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012"},
        fetch=fake_fetch,
        gpu_runner=_no_gpu,
        path=path,
    )
    snap = await collector.poll_once()
    assert "num_requests_running" not in snap["llm"]
    assert snap["llm"]["num_requests_waiting"] == pytest.approx(2.0)
    # The line on disk is valid strict JSON (json.loads rejects bare NaN).
    line = path.read_text().strip()
    json.loads(line)  # would raise on a bare NaN token


async def test_debug_infra_recent_renders_without_500_after_non_finite(tmp_path):
    """End-to-end: a NaN-emitting endpoint must not make /debug/infra 500.
    Starlette's JSONResponse renders with allow_nan=False, so the dropped value
    keeps recent() renderable (constructing JSONResponse runs render())."""
    JSONResponse = pytest.importorskip("fastapi.responses").JSONResponse

    async def fake_fetch(url: str) -> str:
        return 'vllm:kv_cache_usage_perc{m="x"} NaN\nvllm:num_requests_waiting{m="x"} 2.0\n'

    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012"},
        fetch=fake_fetch,
        gpu_runner=_no_gpu,
        path=tmp_path / "infra.jsonl",
    )
    await collector.poll_once()
    resp = JSONResponse(collector.recent())  # mirrors the /debug/infra handler
    assert resp.status_code == 200
    assert b"NaN" not in resp.body


async def test_poll_once_rotates_jsonl_when_over_max_size(tmp_path, monkeypatch):
    # Lower the rotation cap so a couple of small snapshots trip it.
    monkeypatch.setenv("VA_DIAG_LOG_MAX_BYTES", "200")

    async def fake_fetch(url: str) -> str:
        return 'vllm:num_requests_running{m="x"} 1.0\n'

    path = tmp_path / "infra.jsonl"
    collector = InfraMetricsCollector(
        endpoints={"llm": "http://x:8012", "asr": "http://x:8003"},
        fetch=fake_fetch,
        gpu_runner=_no_gpu,
        path=path,
    )
    # Each snapshot is well over 100 bytes (two endpoint dicts + ts), so the
    # second/third polls cross the 200-byte cap and rotate.
    for _ in range(4):
        await collector.poll_once()

    rotated = path.with_name(path.name + ".1")
    assert rotated.exists(), "expected a rotated .1 file once over the cap"
    # Active file stays bounded (a single line written after the last rotate).
    assert path.stat().st_size < 2000
    # Every poll still produced exactly one ring entry.
    assert len(collector.recent()) == 4
