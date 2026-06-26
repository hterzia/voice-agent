"""Kokoro TTS client.

Connects to a Kokoro TTS server exposing an OpenAI-compatible
``/v1/audio/speech`` endpoint.  Returns 24 kHz PCM audio.
"""

from __future__ import annotations

import io
import time
import wave
from collections.abc import AsyncIterator

import httpx
import numpy as np

from src.tts._timing import build_tts_timings


class KokoroTTS:
    """Async TTS client for Kokoro server.

    Implements the :class:`~src.tts.base.TTSProvider` protocol.
    """

    def __init__(
        self,
        base_url: str,
        voice: str = "af_heart",
        speed: float = 1.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._voice = voice
        self._speed = speed
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, read=None),
        )
        self._timings: dict = {}

    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Synthesize text and yield 24 kHz float32 PCM chunks."""
        t_start = time.monotonic()

        payload = {
            "model": "kokoro",
            "input": text,
            "voice": self._voice,
            "response_format": "wav",
            "speed": self._speed,
        }

        response = await self._client.post(
            f"{self._base_url}/v1/audio/speech",
            json=payload,
        )
        response.raise_for_status()

        t_audio = time.monotonic()

        # Decode WAV via wave module (handles non-standard headers)
        buf = io.BytesIO(response.content)
        with wave.open(buf) as wf:
            raw = wf.readframes(wf.getnframes())
        from src.audio.codec import int16_to_float32

        audio = int16_to_float32(np.frombuffer(raw, dtype=np.int16))

        t_end = time.monotonic()
        self._timings = build_tts_timings(
            total_s=t_end - t_start,
            first_token_s=t_audio - t_start,
            first_audio_s=t_audio - t_start,
            model_generation_s=t_audio - t_start,
            model_tokens=0,
        )

        yield audio

    def get_timings(self) -> dict:
        """Return timing breakdown from the last synthesize_stream call."""
        return self._timings

    async def cancel(self) -> None:
        """No-op: Kokoro synthesizes in a single batch POST, so there is no
        in-flight stream to abort. Present only to satisfy the TTSProvider
        protocol."""
        pass

    def output_sample_rate(self) -> int:
        return 24000

    async def close(self) -> None:
        await self._client.aclose()
