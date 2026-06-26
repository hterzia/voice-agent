"""Shared construction helper for TTS provider ``get_timings()`` dicts.

Every TTS provider (kokoro, qwen3_tts) reports a per-utterance timing
breakdown via ``get_timings()``. They all share the same five-key core; the
streaming Qwen3 path additionally carries ``chunks`` / ``total_samples`` and
both Qwen3 paths carry ``voice`` / ``sample_rate``.

This builder removes the copy-pasted dict-literal boilerplate: it always
emits the five shared core keys (which every provider already had) and merges
any provider-specific ``extra`` keys on top.

NOTE: the returned dict is a metrics CONTRACT consumed by ``src/web/api.py``
and the orchestrator. Do not change the core key set here.
"""

from __future__ import annotations


def build_tts_timings(
    *,
    total_s: float | None,
    first_token_s: float | None,
    first_audio_s: float | None,
    model_generation_s: float | None,
    model_tokens: int | None,
    **extra: object,
) -> dict:
    """Assemble a TTS timing dict from the shared core fields plus *extra*.

    The five core keys are always present (matching every provider's current
    output). ``extra`` carries provider-specific keys (e.g. ``chunks`` /
    ``total_samples`` for streaming Qwen3, ``voice`` / ``sample_rate`` for both
    Qwen3 paths) and is merged verbatim.
    """
    return {
        "total_s": total_s,
        "first_token_s": first_token_s,
        "first_audio_s": first_audio_s,
        "model_generation_s": model_generation_s,
        "model_tokens": model_tokens,
        **extra,
    }
