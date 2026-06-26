"""VAD state machine for speech onset/offset detection.

Shared by the pipeline orchestrator and the benchmark harness.
Feed speech probabilities one chunk at a time; receive events.
"""

from __future__ import annotations

from enum import Enum


class VADEvent(Enum):
    NONE = "none"
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


class VADStateMachine:
    """Stateful VAD classifier. Feed probabilities, get events."""

    def __init__(
        self,
        threshold: float,
        min_onset_chunks: int,
        silence_chunks_needed: int,
        silence_threshold: float = 0.3,
    ) -> None:
        self.threshold = threshold
        self.min_onset_chunks = min_onset_chunks
        self.silence_chunks_needed = silence_chunks_needed
        self.silence_threshold = silence_threshold
        self._speech_active = False
        self._onset_count = 0
        self._silence_count = 0

    @property
    def speech_active(self) -> bool:
        return self._speech_active

    def feed(self, prob: float) -> VADEvent:
        """Process one chunk's probability. Returns the event, if any."""
        if not self._speech_active:
            if prob > self.threshold:
                self._onset_count += 1
                if self._onset_count >= self.min_onset_chunks:
                    self._speech_active = True
                    self._silence_count = 0
                    self._onset_count = 0
                    return VADEvent.SPEECH_START
            else:
                self._onset_count = 0
            return VADEvent.NONE
        else:
            if prob < self.silence_threshold:
                self._silence_count += 1
                if self._silence_count >= self.silence_chunks_needed:
                    self._speech_active = False
                    return VADEvent.SPEECH_END
            else:
                self._silence_count = 0
            return VADEvent.NONE

    def reset(self) -> None:
        self._speech_active = False
        self._onset_count = 0
        self._silence_count = 0
