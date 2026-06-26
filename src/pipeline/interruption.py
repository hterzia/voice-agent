"""Smart interruption classifier for the voice-agent pipeline.

Distinguishes genuine user interruptions from backchannels (e.g. "uh huh",
"yeah") so the pipeline can decide whether to stop TTS playback or continue.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.config import InterruptionConfig


class InterruptionClassifier:
    """Classifies partial ASR transcripts as *backchannel*, *interrupt*, or
    *unknown* using pre-compiled regex patterns from the application config."""

    def __init__(self, config: InterruptionConfig) -> None:
        self._config = config

        self._backchannel_re: list[re.Pattern[str]] = [
            re.compile(p, re.IGNORECASE) for p in config.backchannel_patterns
        ]
        self._interrupt_re: list[re.Pattern[str]] = [
            re.compile(p, re.IGNORECASE) for p in config.interrupt_patterns
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_text(self, text: str) -> str:
        """Return ``"interrupt"``, ``"backchannel"``, or ``"unknown"``.

        Interrupt patterns are checked first via *search* (substring match).
        Backchannel patterns use *fullmatch* so that "yeah" matches exactly
        but "yeah I disagree" does not.
        """
        normalised = text.strip().lower()

        for pattern in self._interrupt_re:
            if pattern.search(normalised):
                return "interrupt"

        for pattern in self._backchannel_re:
            if pattern.fullmatch(normalised):
                return "backchannel"

        return "unknown"

    def should_ignore_duration(self, duration_ms: int) -> bool:
        """Return ``True`` when the speech segment is too short to act on."""
        return duration_ms < self._config.min_speech_duration_ms

    def should_force_interrupt_duration(self, duration_ms: int) -> bool:
        """Return ``True`` when the speech is long enough that it almost
        certainly represents a deliberate interruption regardless of content.

        The threshold is a fixed 1500 ms (not config-driven): past ~1.5 s of
        continuous speech, content classification is bypassed and the segment is
        always treated as a force-interrupt. Compare with
        :meth:`should_ignore_duration`, which drops segments below
        ``min_speech_duration_ms`` at the short end.
        """
        return duration_ms > 1500
