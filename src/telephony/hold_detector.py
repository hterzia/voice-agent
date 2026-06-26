"""Detects hold music to suppress ASR/LLM pipeline during holds."""


class HoldDetector:
    """Tracks VAD speech ratio over a rolling window to detect hold music.

    Hold music characteristics vs conversational speech:
    - Sustained VAD activity (>70%) for extended periods (>15s)
    - No clear on/off turn-taking pattern
    - Exits on extended silence (>3s) indicating someone returned
    """

    def __init__(
        self,
        hold_onset_seconds: float = 15.0,
        speech_ratio_threshold: float = 0.7,
        hold_exit_silence_seconds: float = 3.0,
        chunk_duration_ms: float = 32.0,
        vad_threshold: float = 0.5,
    ) -> None:
        self._onset_chunks = int(hold_onset_seconds * 1000 / chunk_duration_ms)
        self._exit_silence_chunks = int(hold_exit_silence_seconds * 1000 / chunk_duration_ms)
        self._speech_ratio_threshold = speech_ratio_threshold
        self._vad_threshold = vad_threshold

        self._history: list[bool] = []
        self._in_hold = False
        self._silence_count = 0

    def feed(self, vad_prob: float) -> str:
        """Feed a VAD probability value.

        Returns one of: 'hold_start', 'hold_end', 'hold', or 'normal'.
        """
        is_speech = vad_prob > self._vad_threshold
        self._history.append(is_speech)

        if len(self._history) > self._onset_chunks:
            self._history.pop(0)

        if not self._in_hold:
            if len(self._history) >= self._onset_chunks:
                speech_ratio = sum(self._history) / len(self._history)
                if speech_ratio > self._speech_ratio_threshold:
                    self._in_hold = True
                    self._silence_count = 0
                    return "hold_start"
            return "normal"
        else:
            if not is_speech:
                self._silence_count += 1
            else:
                self._silence_count = 0

            if self._silence_count >= self._exit_silence_chunks:
                self._in_hold = False
                self._history.clear()
                return "hold_end"

            return "hold"
