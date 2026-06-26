"""Shared audio encoding/decoding utilities.

Single source of truth for float32 <-> int16 PCM conversion and WAV
encoding, used by TTS providers, ASR, API endpoints, and scripts.
"""

from __future__ import annotations

import base64
import io
import wave
from pathlib import Path

import numpy as np


def float32_to_int16(audio: np.ndarray) -> np.ndarray:
    """Convert float32 audio in [-1, 1] to int16 PCM.

    Values outside [-1, 1] are clipped to the int16 range.
    """
    return (audio * 32767).clip(-32768, 32767).astype(np.int16)


def int16_to_float32(audio: np.ndarray) -> np.ndarray:
    """Convert int16 PCM to float32 audio in [-1, 1].

    Uses divisor 32768.0 (not 32767.0) per the WAV spec — this means
    positive values max at 32767/32768 ≈ 0.99997, while -32768 maps
    exactly to -1.0.  This asymmetry is intentional and standard.
    """
    return audio.astype(np.float32) / 32768.0


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float32 numpy array as 16-bit PCM WAV bytes.

    Parameters
    ----------
    audio:
        1-D float32 array in [-1, 1].
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    bytes
        WAV-formatted bytes.
    """
    int16 = float32_to_int16(audio)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def encode_wav_base64(audio: np.ndarray, sample_rate: int) -> str:
    """Encode a float32 numpy array as base64-encoded WAV string.

    Parameters
    ----------
    audio:
        1-D float32 array in [-1, 1].
    sample_rate:
        Sample rate in Hz.

    Returns
    -------
    str
        Base64-encoded WAV string.
    """
    return base64.b64encode(encode_wav(audio, sample_rate)).decode("ascii")


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a mono PCM array to a 16-bit WAV file.

    Parameters
    ----------
    path:
        Destination file path.  Parent directories are created automatically.
    audio:
        1-D numpy array.  float32/float64 input is treated as normalised
        [-1, 1] and converted via :func:`float32_to_int16`.  int16 input is
        written directly.  Any other dtype (e.g. int32 from some resamplers)
        is clipped to the int16 range and cast — this branch only ever sees
        integer dtypes; floats always take the normalised path above.
    sample_rate:
        Sample rate in Hz.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if audio.dtype == np.int16:
        pcm_int16 = audio
    elif audio.dtype == np.float32 or audio.dtype == np.float64:
        pcm_int16 = float32_to_int16(audio)
    else:
        # Generic fallback: clip to int16 range for integer dtypes (e.g. int32).
        pcm_int16 = audio.clip(-32768, 32767).astype(np.int16)

    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
