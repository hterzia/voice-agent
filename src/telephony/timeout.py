"""Call timeout management — max duration, idle detection, loop detection."""

import time


class CallTimeoutManager:
    """Manages multiple timeout conditions for phone calls.

    Three conditions:
    - Absolute max duration (default 15 min)
    - Idle timeout (default 60s no meaningful exchange)
    - Loop detection (Jaccard similarity on recent transcripts)
    """

    def __init__(
        self,
        max_duration_s: float = 900,
        idle_timeout_s: float = 60,
        loop_detection_window: int = 6,
        loop_similarity_threshold: float = 0.7,
    ) -> None:
        self._max_duration_s = max_duration_s
        self._idle_timeout_s = idle_timeout_s
        self._loop_window = loop_detection_window
        self._loop_threshold = loop_similarity_threshold

        self._start_time = time.monotonic()
        self._last_meaningful_exchange = time.monotonic()
        self._recent_transcripts: list[str] = []

    def on_transcript(self, role: str, text: str) -> None:
        """Feed a transcript for idle and loop tracking."""
        self._last_meaningful_exchange = time.monotonic()
        if role == "user":
            self._recent_transcripts.append(text.lower().strip())
            if len(self._recent_transcripts) > self._loop_window:
                self._recent_transcripts.pop(0)

    def check(self) -> str | None:
        """Check all timeout conditions. Returns reason string or None."""
        now = time.monotonic()

        elapsed = now - self._start_time
        if elapsed > self._max_duration_s:
            return f"max_duration_exceeded ({int(elapsed)}s)"

        idle = now - self._last_meaningful_exchange
        if idle > self._idle_timeout_s:
            return f"idle_timeout ({int(idle)}s no exchange)"

        if self._detect_loop():
            return "loop_detected"

        return None

    def _detect_loop(self) -> bool:
        """Detect repetitive exchanges using Jaccard word similarity."""
        if len(self._recent_transcripts) < 4:
            return False

        recent = self._recent_transcripts[-4:]
        similarities = []
        for i in range(len(recent)):
            for j in range(i + 1, len(recent)):
                words_a = set(recent[i].split())
                words_b = set(recent[j].split())
                if not words_a or not words_b:
                    continue
                jaccard = len(words_a & words_b) / len(words_a | words_b)
                similarities.append(jaccard)

        if similarities and (sum(similarities) / len(similarities)) > self._loop_threshold:
            return True
        return False
