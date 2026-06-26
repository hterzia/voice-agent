"""Infrastructure metrics collector — best-effort, zero hot-path cost.

Scrapes already-running infrastructure (vLLM ``/metrics`` Prometheus endpoints
for the LLM + ASR servers, and ``nvidia-smi`` for GPU stats) on a background
asyncio task and records snapshots to a JSONL log + an in-process ring buffer
for cheap inspection via a debug endpoint.

This lives in :mod:`src.diagnostics` — a leaf util.  It depends only on the
stdlib + httpx (already a project dep).  It must NEVER import the pipeline, the
products (web/telephony), or any stage package.

Everything here is best-effort and never raises into the caller: a failing
scrape, a missing ``nvidia-smi``, or malformed Prometheus text degrades to an
empty/partial result rather than an exception.  Mirrors the style of
:mod:`src.diagnostics.turn_metrics` (JSONL + ring, ``_now()`` seam, defensive
try/except).
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import subprocess
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path

from src.diagnostics._jsonl import append_jsonl

log = logging.getLogger(__name__)

DEFAULT_INFRA_PATH = "/tmp/voice-agent-infra.jsonl"
DEFAULT_RING_SIZE = 200
_NVIDIA_SMI_TIMEOUT_S = 2.0
_SCRAPE_TIMEOUT_S = 2.0

# vLLM metric prefix.  Metric names below are the bare names (no prefix); the
# parser tolerates the prefix being present or absent on each line.
_VLLM_PREFIX = "vllm:"

# Gauges: report the latest sample verbatim under the same key.
_GAUGE_METRICS = (
    "kv_cache_usage_perc",
    "num_requests_running",
    "num_requests_waiting",
)

# Counters: report the latest sample verbatim under the same key.
_COUNTER_METRICS = (
    "num_preemptions_total",
    "generation_tokens_total",
    "prompt_tokens_total",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
)

# Histograms: report sum/count → mean under the given output key.
_HISTOGRAM_MEANS = {
    "time_to_first_token_seconds": "ttft_mean_s",
    "request_queue_time_seconds": "queue_time_mean_s",
}


def _now() -> float:
    """Wall-clock timestamp (epoch seconds).  Factored out for test seams."""
    import time

    return time.time()


def _strip_prefix(name: str) -> str:
    """Drop the ``vllm:`` prefix if present so we match on bare metric names."""
    if name.startswith(_VLLM_PREFIX):
        return name[len(_VLLM_PREFIX) :]
    return name


def _parse_line(line: str) -> tuple[str, dict, float] | None:
    """Parse one Prometheus sample line into ``(name, labels, value)``.

    Returns None for comments, blanks, anything unparseable, and non-finite
    values.  Never raises.  Prometheus text legitimately carries ``NaN`` /
    ``+Inf`` / ``-Inf`` (prometheus_client emits them); we drop those samples
    here so they never reach the ring, the histogram means, or the JSONL — a
    bare ``NaN`` token would otherwise make ``json.dumps(allow_nan=False)`` (used
    by Starlette's JSONResponse and our log writer) raise.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    try:
        # A sample line is: ``name{labels} value`` or ``name value``.
        if "{" in line:
            name, rest = line.split("{", 1)
            label_str, value_str = rest.rsplit("}", 1)
            labels = _parse_labels(label_str)
        else:
            name, value_str = line.split(None, 1)
            labels = {}
        name = _strip_prefix(name.strip())
        value = float(value_str.strip())
    except (ValueError, IndexError):
        return None
    if not math.isfinite(value):
        return None
    return name, labels, value


def _parse_labels(label_str: str) -> dict:
    """Parse a Prometheus label block body (without braces) into a dict.

    Handles ``key="value",key2="v2"``.  Best-effort; ignores malformed pairs.
    """
    labels: dict = {}
    for pair in label_str.split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        key, _, val = pair.partition("=")
        labels[key.strip()] = val.strip().strip('"')
    return labels


def _accumulate_metric_line(
    name: str, labels: dict, value: float, out: dict, hist: dict, success_by_reason: dict
) -> None:
    """Fold one parsed metric line into the running accumulators (mutates in place)."""
    # gauges + counters: latest sample wins
    if name in _GAUGE_METRICS or name in _COUNTER_METRICS:
        out[name] = value
        return

    # histogram sum/count for mean computation
    for hname in _HISTOGRAM_MEANS:
        if name == f"{hname}_sum":
            hist[hname]["sum"] = value
        elif name == f"{hname}_count":
            hist[hname]["count"] = value

    # request_success_total{finished_reason=...}
    if name == "request_success_total":
        reason = labels.get("finished_reason")
        if reason is not None:
            success_by_reason[reason] = value


def _finalize_histogram_means(hist: dict, out: dict) -> None:
    """Write guarded histogram means into ``out`` (skips missing/zero/non-finite)."""
    for hname, out_key in _HISTOGRAM_MEANS.items():
        acc = hist.get(hname, {})
        count = acc.get("count")
        total = acc.get("sum")
        if count and count > 0 and total is not None:
            mean = total / count
            if math.isfinite(mean):
                out[out_key] = mean


def parse_prometheus(text: str) -> dict:
    """Extract the metrics we care about from a vLLM Prometheus exposition.

    Pure function.  Returns a dict with whatever it could extract; absent
    metrics are simply omitted (callers should treat missing keys as None).
    Never raises on malformed input — returns ``{}`` or a partial dict.

    Extracted keys:
      - ``ttft_mean_s`` (from ``time_to_first_token_seconds`` sum/count)
      - ``queue_time_mean_s`` (from ``request_queue_time_seconds`` sum/count)
      - ``prefix_cache_hits_total``, ``prefix_cache_queries_total``,
        ``prefix_cache_hit_rate`` (hits/queries, guarded)
      - ``kv_cache_usage_perc`` (gauge)
      - ``num_requests_running``, ``num_requests_waiting`` (gauges)
      - ``num_preemptions_total`` (counter)
      - ``generation_tokens_total``, ``prompt_tokens_total`` (counters)
      - ``request_success_by_reason`` (dict reason→value)
    """
    out: dict = {}
    if not text:
        return out

    # Histogram accumulators: name → {"sum": float, "count": float}.
    hist: dict = {name: {} for name in _HISTOGRAM_MEANS}
    success_by_reason: dict = {}

    try:
        for raw in text.splitlines():
            parsed = _parse_line(raw)
            if parsed is None:
                continue
            name, labels, value = parsed
            _accumulate_metric_line(name, labels, value, out, hist, success_by_reason)
    except Exception as exc:  # pragma: no cover - defensive
        log.debug("parse_prometheus: unexpected error: %s", exc)
        return out

    # Histogram means (guarded against count == 0 / missing / non-finite results).
    _finalize_histogram_means(hist, out)

    # Prefix cache hit rate (guard div0 / missing).
    hits = out.get("prefix_cache_hits_total")
    queries = out.get("prefix_cache_queries_total")
    if hits is not None and queries is not None and queries > 0:
        out["prefix_cache_hit_rate"] = hits / queries

    if success_by_reason:
        out["request_success_by_reason"] = success_by_reason

    return out


def _default_nvidia_smi_runner(args: list[str]) -> str:
    """Run ``nvidia-smi`` and return stdout, or raise on failure.

    Separated out so :func:`gpu_stats` can be seamed in tests without a GPU.
    ``LC_ALL=C`` pins a period decimal separator so a comma-locale host can't
    shift the CSV columns (we merge over the existing environment to keep PATH).
    """
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=_NVIDIA_SMI_TIMEOUT_S,
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    return result.stdout


_NVIDIA_SMI_ARGS = [
    "nvidia-smi",
    "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
    "--format=csv,noheader,nounits",
]


def gpu_stats(runner: Callable[[list[str]], str] | None = None) -> list[dict]:
    """Return per-GPU stats via ``nvidia-smi``.

    Each row → ``{"index", "util_pct", "mem_used_mb", "mem_total_mb",
    "power_w", "temp_c"}``.  If ``nvidia-smi`` is missing or errors, or the
    output is unparseable, returns ``[]``.  Never raises.

    ``runner`` is an injectable seam (defaults to the real subprocess call) so
    tests can simulate both a sample CSV and a missing binary without a GPU.
    """
    run = runner or _default_nvidia_smi_runner
    try:
        stdout = run(_NVIDIA_SMI_ARGS)
    except Exception as exc:  # nvidia-smi missing, timeout, non-zero exit — all best-effort
        log.debug("gpu_stats: nvidia-smi unavailable: %s", exc)
        return []

    rows: list[dict] = []
    try:
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                rows.append(
                    {
                        "index": int(float(parts[0])),
                        "util_pct": float(parts[1]),
                        "mem_used_mb": float(parts[2]),
                        "mem_total_mb": float(parts[3]),
                        "power_w": float(parts[4]),
                        "temp_c": float(parts[5]),
                    }
                )
            except ValueError:
                # A single bad row (e.g. "[N/A]" power) shouldn't drop the rest.
                continue
    except Exception as exc:  # pragma: no cover - defensive
        log.debug("gpu_stats: failed to parse output: %s", exc)
        return []
    return rows


# Fetch seam: async callable url → metrics text.  Defaults to httpx GET.
FetchFn = Callable[[str], Awaitable[str]]


async def _default_fetch(url: str) -> str:
    """GET ``{url}`` with a short timeout and return the body text."""
    import httpx

    async with httpx.AsyncClient(timeout=_SCRAPE_TIMEOUT_S) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.text


class InfraMetricsCollector:
    """Background scraper for vLLM + GPU infra metrics.

    Best-effort: a failing scrape for one endpoint yields ``{}`` for that
    sub-dict and is logged once (debug) — it never aborts the others or raises.
    Snapshots are appended to a JSONL log and kept in a ring buffer.
    """

    def __init__(
        self,
        endpoints: dict[str, str],
        fetch: FetchFn | None = None,
        gpu_runner: Callable[[list[str]], str] | None = None,
        path: str | Path | None = None,
        ring_size: int = DEFAULT_RING_SIZE,
    ) -> None:
        self.endpoints = dict(endpoints or {})
        self._fetch: FetchFn = fetch or _default_fetch
        self._gpu_runner = gpu_runner
        if path is None:
            path = os.environ.get("VA_INFRA_LOG", DEFAULT_INFRA_PATH)
        self.path = Path(path)
        self._ring: deque[dict] = deque(maxlen=ring_size)

    async def _scrape_endpoint(self, url: str) -> dict:
        """Fetch + parse one endpoint's metrics.  Returns ``{}`` on failure."""
        metrics_url = url.rstrip("/") + "/metrics"
        try:
            text = await self._fetch(metrics_url)
            return parse_prometheus(text)
        except Exception as exc:
            log.debug("InfraMetricsCollector: scrape failed for %s: %s", metrics_url, exc)
            return {}

    async def poll_once(self) -> dict:
        """Scrape all endpoints + GPU once, record one snapshot, return it.

        This collector shares the event loop with real-time audio playback
        pacing, so the two blocking steps — ``nvidia-smi`` (~186 ms on a GPU
        host) and the JSONL append — are offloaded via :func:`asyncio.to_thread`
        to keep them off the pacer's critical path.  Both stay best-effort and
        never raise into the loop.
        """
        snapshot: dict = {"ts": _now(), "turn_id": None}
        for name, url in self.endpoints.items():
            snapshot[name] = await self._scrape_endpoint(url)
        try:
            # gpu_stats blocks on subprocess; keep it off the loop. The
            # gpu_runner seam is preserved so tests can inject a fake.
            snapshot["gpu"] = await asyncio.to_thread(gpu_stats, runner=self._gpu_runner)
        except Exception as exc:  # pragma: no cover - gpu_stats never raises
            log.debug("InfraMetricsCollector: gpu_stats failed: %s", exc)
            snapshot["gpu"] = []

        # Ring buffer first — it cannot fail and is the most useful for live
        # inspection even if the disk write below blows up.
        self._ring.append(snapshot)
        # Rotating JSONL append, offloaded (best-effort; append_jsonl never raises).
        await asyncio.to_thread(append_jsonl, self.path, snapshot)
        return snapshot

    async def run(self, interval_s: float) -> None:
        """Poll forever every ``interval_s`` seconds until cancelled."""
        try:
            while True:
                try:
                    await self.poll_once()
                except Exception as exc:  # pragma: no cover - poll_once is defensive
                    log.debug("InfraMetricsCollector.run: poll_once error: %s", exc)
                await asyncio.sleep(interval_s)
        except asyncio.CancelledError:
            log.debug("InfraMetricsCollector.run: cancelled, exiting")
            raise

    def recent(self) -> list[dict]:
        """Return the ring buffer contents, newest last."""
        return list(self._ring)


_COLLECTOR: InfraMetricsCollector | None = None


def set_infra_collector(collector: InfraMetricsCollector | None) -> None:
    """Register the module-level collector (set by the web/phone wiring)."""
    global _COLLECTOR
    _COLLECTOR = collector


def get_infra_collector() -> InfraMetricsCollector | None:
    """Return the module-level collector, or None if not yet wired."""
    return _COLLECTOR
