"""DTMF tone generation for phone menu navigation.

Generates dual-frequency tones loud enough to survive 24kHz→8kHz
resampling and mulaw encoding in the Twilio bridge pipeline.
"""

import numpy as np

DTMF_FREQS = {
    "1": (697, 1209),
    "2": (697, 1336),
    "3": (697, 1477),
    "4": (770, 1209),
    "5": (770, 1336),
    "6": (770, 1477),
    "7": (852, 1209),
    "8": (852, 1336),
    "9": (852, 1477),
    "0": (941, 1336),
    "*": (941, 1209),
    "#": (941, 1477),
}

DIGIT_WORDS = {
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "0": "zero",
    "*": "star",
    "#": "pound",
}


def generate_dtmf(digit: str, duration_ms: int = 400, sample_rate: int = 24000) -> np.ndarray:
    """Generate a single DTMF tone as 24kHz float32 PCM.

    Uses high amplitude (0.9) and 400ms duration for reliable detection
    after mulaw encoding. Returns empty array for invalid digits.
    """
    if digit not in DTMF_FREQS:
        return np.array([], dtype=np.float32)
    f1, f2 = DTMF_FREQS[digit]
    num_samples = int(sample_rate * duration_ms / 1000)
    t = np.arange(num_samples) / sample_rate
    # High amplitude for reliable detection after codec compression
    tone = 0.45 * (np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t))
    return tone.astype(np.float32)


def generate_dtmf_sequence(digits: str, sample_rate: int = 24000) -> np.ndarray:
    """Generate a sequence of DTMF tones with silence gaps.

    Each digit: 100ms silence + 400ms tone + 100ms silence.
    """
    gap = np.zeros(int(sample_rate * 0.1), dtype=np.float32)  # 100ms silence
    parts = []
    for d in digits:
        if d in DTMF_FREQS:
            parts.append(gap)
            parts.append(generate_dtmf(d, sample_rate=sample_rate))
            parts.append(gap)
    if not parts:
        return np.array([], dtype=np.float32)
    return np.concatenate(parts)
