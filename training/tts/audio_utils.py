"""Pure audio helpers for the web recording tool.

Extracted verbatim from ``record_web.py`` (behavior-preserving). These have no
FastAPI / route dependencies — just numpy + the ``wave`` stdlib — so they live
here and are re-imported back into ``record_web.py`` for the route handlers and
the test suite.
"""

import io
import re
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000


def parse_script(path: Path) -> list:
    sentences = []
    current_batch = ""
    current_batch_num = 0
    current_style = ""

    for line in path.read_text().splitlines():
        if line.startswith("## Batch"):
            current_batch = line.lstrip("# ").strip()
            m = re.match(r"Batch\s+(\d+)", current_batch)
            current_batch_num = int(m.group(1)) if m else 0
            continue
        if line.startswith("*Style:"):
            current_style = line.strip("* ")
            continue
        m = re.match(r"^(\d+)\.\s+(.+)$", line)
        if m:
            num = int(m.group(1))
            txt = m.group(2).strip()
            sentences.append(
                {
                    "num": num,
                    "text": txt,
                    "batch": current_batch,
                    "batch_num": current_batch_num,
                    "style": current_style,
                }
            )
    return sentences


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    duration = len(audio) / orig_sr
    n_target = int(duration * target_sr)
    x_orig = np.linspace(0, duration, len(audio), endpoint=False)
    x_target = np.linspace(0, duration, n_target, endpoint=False)
    return np.interp(x_target, x_orig, audio).astype(np.float32)


def trim_silence(audio: np.ndarray, sr: int, threshold=0.01, pad_s=0.15) -> np.ndarray:
    above = np.abs(audio) > threshold
    if not above.any():
        return audio
    pad = int(pad_s * sr)
    first = max(0, np.argmax(above) - pad)
    last = min(len(audio), len(audio) - np.argmax(above[::-1]) + pad)
    return audio[first:last]


def decode_wav_bytes(data: bytes) -> tuple:
    """Decode WAV bytes to (float32 array, sample_rate)."""
    buf = io.BytesIO(data)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        audio = np.frombuffer(raw, dtype=np.float32)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return audio, sr


def save_wav(path: Path, audio: np.ndarray, sr: int):
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
