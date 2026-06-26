"""Shared text cleaning for eval/scoring — mirrors production CompletionSignalFilter.

Both ``opus_score`` (str-version) and ``benchmark_local`` (transcript-version)
strip DONE:/FAILED: completion signals from agent text before scoring, so the
judge evaluates what the caller would actually hear. The core regex lives here
so the two paths can never drift.
"""

from __future__ import annotations

import re


def strip_completion_signals_text(text: str) -> str:
    """Remove DONE:/FAILED: signals from a single agent utterance.

    Handles both line-start and inline cases:
    - "DONE: foo"                → ""
    - "Goodbye.\\nDONE: foo"     → "Goodbye."
    - "Goodbye. DONE: foo"       → "Goodbye."  (inline)
    - "  DONE: foo  "            → ""

    In production, CompletionSignalFilter strips these before TTS — the caller
    never hears them. We strip them before scoring so the judge evaluates what
    the caller would actually hear, not internal state signals.
    """
    # Strip inline and line-wrapped DONE:/FAILED: through end of text (always terminal)
    text = re.sub(r"\s*(?:DONE|FAILED):\s*.*$", "", text, flags=re.IGNORECASE | re.DOTALL)
    # Also drop any stray DONE:/FAILED: lines that may survive
    lines = [
        line
        for line in text.splitlines()
        if not re.match(r"^\s*(DONE|FAILED):", line.strip(), re.IGNORECASE)
    ]
    return "\n".join(lines).strip()
