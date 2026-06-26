#!/usr/bin/env python3
"""Lightweight FastAPI server wrapping native Kokoro TTS on GPU.

Loads the Kokoro-82M model once on a specified GPU and exposes an
OpenAI-compatible /v1/audio/speech endpoint returning 24kHz WAV audio.

Usage:
    python scripts/kokoro_tts_server.py --port 8012 --device cuda:3
"""

from __future__ import annotations

import argparse
import io
import logging
import time
import wave

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger("kokoro-tts-server")

app = FastAPI()
pipeline = None
model = None


class SpeechRequest(BaseModel):
    model: str = "kokoro"
    input: str
    voice: str = "af_heart"
    response_format: str = "wav"
    speed: float = 1.0


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


@app.post("/v1/audio/speech")
async def speech(req: SpeechRequest):
    import traceback

    t0 = time.monotonic()
    try:
        chunks = []
        for result in pipeline(req.input, voice=req.voice, speed=req.speed):
            if result.audio is not None:
                chunks.append(
                    result.audio.numpy()
                    if hasattr(result.audio, "numpy")
                    else np.asarray(result.audio)
                )

        if not chunks:
            return JSONResponse(status_code=500, content={"error": "No audio generated"})

        audio = np.concatenate(chunks)
    except Exception as e:
        log.exception("TTS generation failed")
        return JSONResponse(
            status_code=500, content={"error": str(e), "traceback": traceback.format_exc()}
        )

    elapsed = time.monotonic() - t0
    duration = len(audio) / 24000
    log.info(
        "Synthesized %.1fs audio in %.3fs (RTF=%.0fx) voice=%s",
        duration,
        elapsed,
        duration / elapsed if elapsed > 0 else 0,
        req.voice,
    )

    wav_bytes = encode_wav(audio, 24000)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/synthesize")
async def synthesize(req: SpeechRequest):
    """Alias for compatibility with the Qwen3-TTS client."""
    return await speech(req)


@app.get("/health")
async def health():
    return {"status": "ok", "model": "kokoro-82m"}


def main():
    global pipeline, model

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--voice", default="af_heart")
    args = parser.parse_args()

    log.info("Loading Kokoro-82M on %s...", args.device)

    from kokoro import KPipeline
    from kokoro.model import KModel

    model = KModel(repo_id="hexgrad/Kokoro-82M").to(args.device).eval()
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)

    # Warmup
    log.info("Warming up...")
    for _ in range(3):
        for _r in pipeline("warmup test", voice=args.voice, speed=1):
            pass

    import torch

    log.info("Ready. GPU mem: %.0fMB", torch.cuda.memory_allocated(int(args.device[-1])) / 1024**2)

    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
