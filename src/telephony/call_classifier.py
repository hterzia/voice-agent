"""Classify initial call audio to detect voicemail, errors, IVR, or humans."""


class CallStateClassifier:
    """Scans transcripts to classify what answered the outbound call."""

    VOICEMAIL_PHRASES = [
        "leave a message",
        "voicemail",
        "after the tone",
        "after the beep",
        "not available",
        "please record",
        "mailbox",
        "leave your name",
        "leave your message",
        "record your message",
    ]

    ERROR_PHRASES = [
        "not in service",
        "has been disconnected",
        "cannot be completed",
        "is not a working number",
        "has been changed",
        "number you have dialed",
        "temporarily unavailable",
    ]

    IVR_PHRASES = [
        "press",
        "option",
        "menu",
        "extension",
        "for billing",
        "for support",
        "for sales",
        "para español",
        "say or press",
    ]

    def classify(self, transcript: str) -> str:
        """Classify a transcript as 'voicemail', 'error', 'ivr', or 'human'."""
        lower = transcript.lower()

        for phrase in self.ERROR_PHRASES:
            if phrase in lower:
                return "error"

        for phrase in self.VOICEMAIL_PHRASES:
            if phrase in lower:
                return "voicemail"

        for phrase in self.IVR_PHRASES:
            if phrase in lower:
                return "ivr"

        return "human"
