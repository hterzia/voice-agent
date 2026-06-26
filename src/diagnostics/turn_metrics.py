"""Per-turn structured metrics for monitoring and quality polish.

One :class:`TurnMetrics` summarises a single conversational turn — what ASR
heard (level/clipping/language), how the LLM streamed, what TTS produced
(gaps/clipping), and the end-to-end latency.  :class:`MetricsSink` appends each
record as a JSON line to a log file *and* keeps the most recent N in a ring
buffer for cheap in-process inspection (e.g. an operator/debug endpoint).

This lives in :mod:`src.diagnostics` — a leaf util.  It depends only on numpy,
the stdlib, and (transitively, by being a peer of) :mod:`src.audio.codec`.  It
must never import the pipeline, the products, or any stage package.

Everything here is best-effort: recording metrics must never raise into the
caller and must stay off the hot path (a single ``json.dumps`` + line append).
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.diagnostics._jsonl import append_jsonl

log = logging.getLogger(__name__)

# Fields summarised as p50/p95 percentiles over the ring buffer.
_PERCENTILE_FIELDS = (
    "ttfa_ms",
    "total_ms",
    "llm_first_token_ms",
    "llm_tokens_per_sec",
)

DEFAULT_METRICS_PATH = "/tmp/voice-agent-metrics.jsonl"
DEFAULT_RING_SIZE = 50


def _now() -> float:
    """Wall-clock timestamp (epoch seconds).  Factored out for test seams."""
    import time

    return time.time()


@dataclass
class TurnMetrics:
    """Structured summary of one conversational turn.

    All fields are optional and defaulted so a producer can fill in only what
    it measured for a given surface (web/phone/native) and turn.
    """

    turn_id: str | None = None
    ts: float = field(default_factory=_now)
    surface: str | None = None  # "web" | "phone" | "native"

    # --- ASR (what we heard) ---
    asr_duration_s: float | None = None
    asr_detected_lang: str | None = None
    asr_empty: bool | None = None
    asr_rms: float | None = None
    asr_peak: float | None = None
    asr_clip_pct: float | None = None
    asr_dropped_reason: str | None = None  # "empty"|"non_english"|"backchannel"|None

    # --- LLM (how it streamed) ---
    llm_first_token_ms: float | None = None
    llm_total_ms: float | None = None
    llm_chars: int | None = None
    llm_prompt_tokens: int | None = None
    llm_completion_tokens: int | None = None
    llm_cached_tokens: int | None = None
    llm_tokens_per_sec: float | None = None
    llm_finish_reason: str | None = None
    # Sampling params actually used for this turn.
    llm_temperature: float | None = None
    llm_max_tokens: int | None = None
    llm_top_p: float | None = None
    llm_repetition_penalty: float | None = None

    # --- TTS (what we produced) ---
    tts_synth_calls: int | None = None
    tts_audio_s: float | None = None
    tts_gap_count: int | None = None
    tts_gap_pct: float | None = None
    tts_peak: float | None = None
    tts_clip_pct: float | None = None
    tts_chunks: int | None = None
    tts_total_samples: int | None = None
    tts_voice: str | None = None
    tts_sample_rate: int | None = None
    # NOTE: a turn's time-to-first-audio is recorded as `ttfa_ms` (below), which
    # the orchestrator sources from the FIRST `tts_first_audio` mark of the turn.
    # There is intentionally no per-turn `tts_first_audio_ms`: a turn spans many
    # TTS segments and the provider's per-call first_audio_s is only the last
    # segment's, so it would be misleading.

    # --- Flushing (TTS chunking) ---
    flush_count: int | None = None
    first_flush_trigger: str | None = None  # "boundary"|"word_cap"|None

    # --- Interruption ---
    interrupt_count: int | None = None
    backchannel_count: int | None = None

    # --- Queue depth snapshot at turn end ---
    q_capture_depth: int | None = None
    q_asr_depth: int | None = None
    q_playback_depth: int | None = None

    # --- Playback / end-to-end ---
    playback_underruns: int | None = None
    ttfa_ms: float | None = None
    total_ms: float | None = None

    def to_dict(self) -> dict:
        """Return a plain dict of the fields (suitable for ``json.dumps``)."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialise to a compact JSON string (strict: no NaN/Inf coercion)."""
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)


class MetricsSink:
    """Best-effort sink: append JSON lines to a file + keep a ring buffer.

    The file path defaults to ``$VA_METRICS_LOG`` or
    :data:`DEFAULT_METRICS_PATH`.  Recording never raises into the caller —
    file errors are caught and logged so a misconfigured path can't take down a
    live call.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        ring_size: int = DEFAULT_RING_SIZE,
    ) -> None:
        if path is None:
            path = os.environ.get("VA_METRICS_LOG", DEFAULT_METRICS_PATH)
        self.path = Path(path)
        self._ring: deque[dict] = deque(maxlen=ring_size)

    def record(self, metrics: TurnMetrics | dict) -> None:
        """Append one record to the log file and push it onto the ring.

        Accepts a :class:`TurnMetrics` or a plain dict.  Best-effort: any file
        error is swallowed (logged once) so the caller is never disrupted, and
        the ring buffer is still updated.
        """
        if isinstance(metrics, TurnMetrics):
            row = metrics.to_dict()
        else:
            row = dict(metrics)

        # Ring buffer first — it cannot fail and is the most useful for
        # live inspection even if the disk write below blows up.
        self._ring.append(row)

        # Append to the rotating JSONL (best-effort; never raises).
        append_jsonl(self.path, row)

    def recent(self) -> list[dict]:
        """Return the ring buffer contents, newest last."""
        return list(self._ring)

    def summary(self) -> dict:
        """Aggregate the current ring buffer into a small stats dict.

        Computes p50/p95 percentiles for latency-ish fields (skipping records
        where the field is missing/None), a handful of per-turn rates, and
        counts.  Tolerates an empty ring (well-formed dict, no division by
        zero) and records missing any field.  Never raises into the caller.
        """
        try:
            rows = list(self._ring)
            n = len(rows)
            out: dict = {"n_turns": n}

            # Percentiles — keep only real, finite numbers per field.  A single
            # NaN/inf would otherwise poison np.percentile for the whole window
            # and serialise as invalid JSON (bare NaN).  The isinstance guard
            # short-circuits before math.isfinite so a stray str (reachable via
            # the record(dict) path) degrades *that field only* to None instead
            # of raising TypeError and discarding the entire summary; bool is
            # excluded so True/False aren't averaged as 1.0/0.0.
            for field_name in _PERCENTILE_FIELDS:
                vals = [
                    v
                    for r in rows
                    if (v := r.get(field_name)) is not None
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(v)
                ]
                if vals:
                    arr = np.asarray(vals, dtype=float)
                    out[f"{field_name}_p50"] = float(np.percentile(arr, 50))
                    out[f"{field_name}_p95"] = float(np.percentile(arr, 95))
                else:
                    out[f"{field_name}_p50"] = None
                    out[f"{field_name}_p95"] = None

            # Rates — fraction of turns in 0.0..1.0 (0.0 on an empty ring).
            def _rate(predicate) -> float:
                if n == 0:
                    return 0.0
                return sum(1 for r in rows if predicate(r)) / n

            out["empty_asr_rate"] = _rate(lambda r: r.get("asr_empty") is True)
            out["dropped_non_english_rate"] = _rate(
                lambda r: r.get("asr_dropped_reason") == "non_english"
            )
            out["backchannel_rate"] = _rate(
                lambda r: (
                    (r.get("backchannel_count") or 0) > 0
                    or r.get("asr_dropped_reason") == "backchannel"
                )
            )
            out["interrupt_rate"] = _rate(lambda r: (r.get("interrupt_count") or 0) > 0)
            out["underrun_turn_rate"] = _rate(lambda r: (r.get("playback_underruns") or 0) > 0)

            # Counts by surface.
            by_surface: dict = {}
            for r in rows:
                surface = r.get("surface")
                if surface is not None:
                    by_surface[surface] = by_surface.get(surface, 0) + 1
            out["n_turns_by_surface"] = by_surface

            return out
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("MetricsSink.summary failed: %s", exc)
            return {"n_turns": 0, "n_turns_by_surface": {}}


_SINK: MetricsSink | None = None


def get_metrics_sink() -> MetricsSink:
    """Return the lazily-constructed module-level :class:`MetricsSink`."""
    global _SINK
    if _SINK is None:
        _SINK = MetricsSink()
    return _SINK
