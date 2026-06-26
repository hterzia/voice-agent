"""Audio observability utilities — a low-level leaf package.

Tools here help debug voice-quality issues (clipping, mid-speech gaps,
levels) and scrape infra metrics.  This package is a leaf in the dependency
graph: it may depend on the stdlib, numpy, httpx (a core dep, used by the
infra-metrics collector), and the low-level :mod:`src.audio.codec` util, plus
its own intra-package modules — but never on the pipeline, the products
(web/telephony), or any stage package (vad/asr/llm/tts).  Higher layers import
*from* here, never the other way around.  Enforced by
``tests/test_modularity.py::test_diagnostics_is_a_leaf``.
"""

from __future__ import annotations

from src.diagnostics.turn_metrics import MetricsSink, TurnMetrics, get_metrics_sink

__all__ = [
    "MetricsSink",
    "TurnMetrics",
    "get_metrics_sink",
]

# audio_quality is an optional sibling util (offline audio analysis). It may be
# built independently; re-export it when present without coupling the rest of
# this leaf package to it.
try:
    from src.diagnostics.audio_quality import AudioQuality, analyze, load_audio

    __all__ += ["AudioQuality", "analyze", "load_audio"]
except ImportError:
    pass
