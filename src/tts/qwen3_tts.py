"""Qwen3-TTS streaming client.

Connects to a FastAPI server wrapping ``faster-qwen3-tts``.  Uses the
``/synthesize_stream`` endpoint which returns raw int16 PCM chunks via
chunked transfer encoding — first audio arrives after ~1 codec step
instead of waiting for the entire utterance.

Falls back to the batch ``/synthesize`` endpoint if the server does not
support streaming.
"""

from __future__ import annotations

import io
import logging
import time
import wave
from collections.abc import AsyncIterator

import httpx
import numpy as np

from src.tts._timing import build_tts_timings

log = logging.getLogger(__name__)

_TARGET_SAMPLE_RATE = 24000
_INT32_FULL_SCALE = 2147483648.0  # 2**31 — divisor for int32 PCM -> float32 [-1, 1)


def _resample_to_24khz(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample a 1-D float32 PCM array from ``sr`` to 24 kHz.

    No-op when ``sr`` is already 24 kHz. Uses torchaudio's functional
    resampler — imported lazily so the heavy torch dependency is only
    pulled in when a non-24kHz server is actually encountered.
    """
    if sr == _TARGET_SAMPLE_RATE:
        return audio

    import torch
    import torchaudio.functional as F_audio

    waveform = torch.from_numpy(audio).unsqueeze(0)
    waveform = F_audio.resample(waveform, sr, _TARGET_SAMPLE_RATE)
    return waveform.squeeze(0).numpy()


class Qwen3TTS:
    """Async streaming TTS client for Qwen3-TTS server.

    Implements the :class:`~src.tts.base.TTSProvider` protocol.
    """

    def __init__(
        self,
        base_url: str,
        voice: str = "Chelsie",
        language: str = "English",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._voice = voice
        self._language = language
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, read=None),
        )
        self._timings: dict = {}
        self._stream_supported: bool | None = None  # auto-detect on first call
        self._active_response: httpx.Response | None = None

    async def synthesize_stream(self, text: str) -> AsyncIterator[np.ndarray]:
        """Synthesize text and yield 24 kHz float32 PCM chunks as they arrive."""
        # Auto-detect streaming support on first call
        if self._stream_supported is None:
            self._stream_supported = await self._check_stream_support()

        if self._stream_supported:
            async for chunk in self._synthesize_streaming(text):
                yield chunk
        else:
            async for chunk in self._synthesize_batch(text):
                yield chunk

    async def _check_stream_support(self) -> bool:
        """Check if the server has the /synthesize_stream endpoint."""
        try:
            resp = await self._client.post(
                f"{self._base_url}/synthesize_stream",
                json={"text": "test", "voice": self._voice, "language": self._language},
                timeout=httpx.Timeout(30.0, read=None),
            )
            await resp.aclose()
            if resp.status_code == 200:
                log.info("TTS streaming endpoint available")
                return True
        except Exception:
            log.debug("TTS streaming probe failed; falling back to batch", exc_info=True)
        log.info("TTS streaming not available, using batch mode")
        return False

    # Minimum samples to accumulate before yielding a chunk to the
    # playback loop.  Small TTS chunks (chunk_size=1) produce ~10-20ms
    # of audio each — writing them individually to VoLTE inject causes
    # audible micro-gaps.  Buffering to ~100ms (2400 samples at 24kHz)
    # smooths playback while keeping latency low.
    _MIN_CHUNK_SAMPLES = (
        480  # ~20ms at 24kHz (matches Twilio 20ms frame cadence; avoids playback-queue underruns)
    )

    async def _synthesize_streaming(self, text: str) -> AsyncIterator[np.ndarray]:
        """Stream PCM chunks from the /synthesize_stream endpoint."""
        t_start = time.monotonic()
        t_first_chunk = None
        total_samples = 0
        chunk_count = 0
        sr = _TARGET_SAMPLE_RATE  # server-reported X-Sample-Rate (default if header absent)

        payload = {
            "text": text,
            "voice": self._voice,
            "language": self._language,
        }

        response = await self._client.send(
            self._client.build_request(
                "POST",
                f"{self._base_url}/synthesize_stream",
                json=payload,
            ),
            stream=True,
        )
        self._active_response = response

        try:
            response.raise_for_status()
            sr = int(response.headers.get("X-Sample-Rate", str(sr)))

            buf = b""
            audio_buf = np.array([], dtype=np.float32)

            async for raw_chunk in response.aiter_bytes():
                buf += raw_chunk

                # Process complete int16 samples (2 bytes each)
                n_complete_bytes = (len(buf) // 2) * 2
                if n_complete_bytes == 0:
                    continue

                pcm_bytes = buf[:n_complete_bytes]
                buf = buf[n_complete_bytes:]

                from src.audio.codec import int16_to_float32

                int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
                audio = int16_to_float32(int16)

                # Resample if needed
                audio = _resample_to_24khz(audio, sr)

                audio_buf = np.concatenate([audio_buf, audio])

                # Yield when we've accumulated enough to avoid micro-gaps
                if len(audio_buf) >= self._MIN_CHUNK_SAMPLES:
                    if t_first_chunk is None:
                        t_first_chunk = time.monotonic()
                    total_samples += len(audio_buf)
                    chunk_count += 1
                    yield audio_buf
                    audio_buf = np.array([], dtype=np.float32)

            # Flush remaining audio
            if len(audio_buf) > 0:
                if t_first_chunk is None:
                    t_first_chunk = time.monotonic()
                total_samples += len(audio_buf)
                chunk_count += 1
                yield audio_buf
        finally:
            t_end = time.monotonic()
            await response.aclose()
            self._active_response = None

            first_audio_s = (t_first_chunk - t_start) if t_first_chunk else (t_end - t_start)
            self._timings = build_tts_timings(
                total_s=t_end - t_start,
                first_audio_s=first_audio_s,
                first_token_s=first_audio_s,
                model_generation_s=t_end - t_start,
                model_tokens=0,
                chunks=chunk_count,
                total_samples=total_samples,
                voice=self._voice,
                sample_rate=sr,
            )

    async def _synthesize_batch(self, text: str) -> AsyncIterator[np.ndarray]:
        """Fallback: batch synthesis via /synthesize endpoint."""
        t_start = time.monotonic()

        payload = {
            "text": text,
            "voice": self._voice,
            "language": self._language,
        }

        response = await self._client.post(
            f"{self._base_url}/synthesize",
            json=payload,
        )
        response.raise_for_status()

        t_audio = time.monotonic()

        buf = io.BytesIO(response.content)
        with wave.open(buf) as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            sampwidth = wf.getsampwidth()

        from src.audio.codec import int16_to_float32

        if sampwidth == 2:
            audio = int16_to_float32(np.frombuffer(raw, dtype=np.int16))
        elif sampwidth == 4:
            audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / _INT32_FULL_SCALE
        else:
            audio = int16_to_float32(np.frombuffer(raw, dtype=np.int16))

        audio = _resample_to_24khz(audio, sr)

        t_end = time.monotonic()
        # Keep the timings dict consistent with the streaming path so a
        # batch-mode turn reports voice/sample_rate too (sr is known from the
        # WAV header above). Dormant in prod — the server supports streaming —
        # but should still be correct.
        self._timings = build_tts_timings(
            total_s=t_end - t_start,
            first_token_s=t_audio - t_start,
            first_audio_s=t_audio - t_start,
            model_generation_s=t_audio - t_start,
            model_tokens=0,
            voice=self._voice,
            sample_rate=sr or _TARGET_SAMPLE_RATE,
        )

        yield audio

    def get_timings(self) -> dict:
        """Return the timing breakdown from the LAST synthesize_stream call.

        The dict is reassigned wholesale each call, so its ``chunks`` /
        ``total_samples`` reflect only that segment — callers spanning multiple
        segments (e.g. a whole conversational turn) must accumulate those
        themselves. ``voice`` / ``sample_rate`` are stable across calls.
        """
        return self._timings

    async def cancel(self) -> None:
        """Cancel the currently active streaming response, if any.

        Safe to call concurrently — guards against double-close.
        """
        resp = self._active_response
        if resp is not None:
            self._active_response = None
            try:
                await resp.aclose()
            except Exception:
                pass  # Already closed by generator finally block

    def output_sample_rate(self) -> int:
        return _TARGET_SAMPLE_RATE

    async def close(self) -> None:
        await self._client.aclose()
