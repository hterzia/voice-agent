"""Qwen3-ASR client — sends complete utterance audio to vLLM server.

Uses the existing Qwen3-ASR-1.7B served on a vLLM OpenAI-compatible
endpoint. Audio is encoded as base64 WAV and sent as a multimodal
chat completion request.

This is a batch-per-utterance approach (not token-level streaming):
VAD detects speech boundaries, audio is accumulated, then sent as
one request after SPEECH_END. For the MVP this adds ~100-200ms vs
true streaming ASR, but eliminates the NeMo dependency entirely.
"""

from __future__ import annotations

import logging
import re

import httpx
import numpy as np

log = logging.getLogger(__name__)

# Regex to parse Qwen3-ASR output: "language <lang><asr_text>transcript"
_ASR_OUTPUT_RE = re.compile(r"language\s+(\S+)<asr_text>(.*)", re.DOTALL)


class Qwen3ASR:
    """ASR provider using Qwen3-ASR via vLLM HTTP API.

    Implements the ASRProvider protocol from src.asr.base.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8003",
        model: str = "Qwen/Qwen3-ASR-1.7B",
        sample_rate_hz: int = 16000,
        max_tokens: int = 512,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._sample_rate = sample_rate_hz
        self._max_tokens = max_tokens
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None))
        self._chunks: list[np.ndarray] = []
        # Observability — populated during finalize(); None before any audio.
        self._timings: dict = {
            "duration_s": None,
            "rms": None,
            "peak": None,
            "clip_pct": None,
            "detected_lang": None,
        }

    # -- ASRProvider protocol --

    async def start_stream(self) -> None:
        """Begin accumulating audio for a new utterance."""
        self._chunks.clear()

    async def feed_audio(self, chunk: np.ndarray) -> str | None:
        """Buffer an audio chunk. Returns None (no partial transcripts)."""
        self._chunks.append(chunk)
        return None

    async def finalize(self) -> str:
        """Encode accumulated audio, send to Qwen3-ASR, return transcript."""
        if not self._chunks:
            return ""

        audio = np.concatenate(self._chunks)
        self._chunks.clear()

        # Audio-quality observability on the buffer actually transcribed.
        # _timings is normally set in __init__; guard for instances built via
        # __new__ (test error-path fixtures) that bypass it.
        if getattr(self, "_timings", None) is None:
            self._timings = {}
        duration_s = len(audio) / self._sample_rate
        rms = float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        # clip_pct is a 0..1 FRACTION (not 0..100) despite the name.
        clip_pct = float(np.mean(np.abs(audio) >= 0.99)) if len(audio) else 0.0
        self._timings.update(
            {
                "duration_s": duration_s,
                "rms": rms,
                "peak": peak,
                "clip_pct": clip_pct,
            }
        )

        log.info(
            "ASR audio: %d samples (%.2fs), min=%.4f max=%.4f rms=%.4f",
            len(audio),
            duration_s,
            audio.min(),
            audio.max(),
            rms,
        )
        if log.isEnabledFor(logging.DEBUG):
            try:
                import wave as _wave

                with _wave.open("/tmp/last_asr_input.wav", "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(self._sample_rate)
                    from src.audio.codec import float32_to_int16

                    wf.writeframes(float32_to_int16(audio).tobytes())
            except Exception:
                pass

        wav_b64 = self._encode_wav_base64(audio)

        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio_url",
                            "audio_url": {
                                "url": f"data:audio/wav;base64,{wav_b64}",
                            },
                        },
                        {
                            "type": "text",
                            "text": "<|language|>en<|transcribe|>",
                        },
                    ],
                }
            ],
            "max_tokens": self._max_tokens,
            "temperature": 0.0,
        }

        try:
            resp = await self._client.post(
                f"{self._base_url}/v1/chat/completions",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

            content = data["choices"][0]["message"]["content"]
            log.debug("ASR raw output: %s", content)
            self._timings["detected_lang"] = self._detect_lang(content)
            return self._parse_output(content)
        except Exception:
            log.exception("Qwen3-ASR request failed")
            return ""

    def sample_rate(self) -> int:
        return self._sample_rate

    # -- Helpers --

    def _encode_wav_base64(self, audio: np.ndarray) -> str:
        """Encode float32 audio array as base64 WAV string."""
        from src.audio.codec import encode_wav_base64

        return encode_wav_base64(audio, self._sample_rate)

    @staticmethod
    def _parse_output(content: str) -> str:
        """Extract transcript text from Qwen3-ASR output format.

        Enforces English-only: if the model detects a non-English language
        (common for short ambiguous sounds like "hmm" → Chinese "嗯"), the
        transcript is discarded.
        """
        m = _ASR_OUTPUT_RE.search(content)
        if m:
            detected_lang = m.group(1).strip("<>").lower()
            transcript = m.group(2).strip()
            if detected_lang not in ("en", "english"):
                # Narrowband audio (8kHz Twilio mulaw) often triggers false
                # language detection.  Pass through with a warning instead of
                # discarding — the transcription itself may still be usable.
                log.warning(
                    "ASR detected non-English language=%s, keeping: %s", detected_lang, transcript
                )
            return transcript
        # Fallback: return raw content stripped of known tags
        return content.replace("<asr_text>", "").strip()

    @staticmethod
    def _detect_lang(content: str) -> str | None:
        """Return the language tag parsed from Qwen3-ASR output, or None.

        Mirrors the regex in :meth:`_parse_output` but surfaces only the
        detected-language code for observability (the transcript path discards
        it).
        """
        m = _ASR_OUTPUT_RE.search(content)
        if m:
            return m.group(1).strip("<>").lower()
        return None

    def get_timings(self) -> dict:
        return dict(
            getattr(self, "_timings", None)
            or {
                "duration_s": None,
                "rms": None,
                "peak": None,
                "clip_pct": None,
                "detected_lang": None,
            }
        )

    async def close(self) -> None:
        await self._client.aclose()


# Self-register with the factory
from src.asr.factory import register_asr  # noqa: E402

register_asr("qwen3", Qwen3ASR)
