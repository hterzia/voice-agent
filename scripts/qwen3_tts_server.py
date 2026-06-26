#!/usr/bin/env python3
"""Lightweight FastAPI server wrapping faster-qwen3-tts with CUDA graphs.

Supports three modes:
  1. Voice cloning (--ref-audio): uses reference audio at inference time
  2. Fine-tuned voice (--lora): uses a LoRA adapter merged into the base model
  3. Custom voice (--custom-voice): uses built-in speakers from CustomVoice model

Usage (voice clone):
    python scripts/qwen3_tts_server.py --port 8013 --device cuda:0 \
        --ref-audio assets/your_voice.wav \
        --ref-text "transcript of reference audio"

Usage (fine-tuned LoRA):
    python scripts/qwen3_tts_server.py --port 8013 --device cuda:0 \
        --lora training/output/checkpoint-epoch-9 --speaker hrag

Usage (custom voice — built-in speakers):
    python scripts/qwen3_tts_server.py --port 8014 --device cuda:0 \
        --custom-voice --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice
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
log = logging.getLogger("qwen3-tts-server")

app = FastAPI()
model = None
ref_audio_path = None
ref_text_str = None
lora_speaker = None  # set when using --lora mode
custom_voice_mode = False  # set when using --custom-voice mode
valid_speakers: set[str] = set()  # populated when custom_voice_mode is enabled


class SynthRequest(BaseModel):
    text: str
    voice: str = "clone"
    language: str = "English"


def encode_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return buf.getvalue()


def _validate_speaker(req: SynthRequest) -> JSONResponse | None:
    """Validate the requested speaker against the custom-voice roster.

    Returns a 400 JSONResponse when the speaker is invalid, or None when the
    request should proceed. Only enforced in custom-voice mode (not LoRA or
    voice-clone), and only once the speaker roster is known.
    """
    if (
        custom_voice_mode
        and not lora_speaker
        and valid_speakers
        and req.voice not in valid_speakers
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": f"Invalid speaker '{req.voice}'",
                "valid_speakers": sorted(valid_speakers),
            },
        )
    return None


@app.post("/synthesize")
async def synthesize(req: SynthRequest):
    import traceback

    t0 = time.monotonic()
    log.info("Request: text=%r lang=%r", req.text[:80], req.language)

    invalid = _validate_speaker(req)
    if invalid is not None:
        return invalid

    try:
        if lora_speaker:
            wavs, sr = model.generate_custom_voice(
                text=req.text,
                speaker=lora_speaker,
                language=req.language,
            )
        elif custom_voice_mode:
            wavs, sr = model.generate_custom_voice(
                text=req.text,
                speaker=req.voice,
                language=req.language,
            )
        else:
            wavs, sr = model.generate_voice_clone(
                text=req.text,
                language=req.language,
                ref_audio=ref_audio_path,
                ref_text=ref_text_str,
            )
    except Exception as e:
        tb = traceback.format_exc()
        log.error("TTS generation failed: %s\n%s", e, tb)
        return JSONResponse(status_code=500, content={"error": str(e), "traceback": tb})

    wav = wavs[0]
    audio = (
        wav.cpu().numpy().astype(np.float32)
        if hasattr(wav, "cpu")
        else np.asarray(wav, dtype=np.float32)
    )

    peak = np.abs(audio).max()
    if peak > 1.0:
        audio = audio / peak

    elapsed = time.monotonic() - t0
    duration = len(audio) / sr
    log.info(
        "Synthesized %.1fs audio in %.3fs (RTF=%.1fx)",
        duration,
        elapsed,
        duration / elapsed if elapsed > 0 else 0,
    )

    wav_bytes = encode_wav(audio, sr)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/synthesize_stream")
async def synthesize_stream(req: SynthRequest):
    """Streaming TTS — yields raw 24kHz int16 PCM chunks as they are generated.

    Uses generate_custom_voice_streaming() / generate_voice_clone_streaming()
    so the client gets first audio after ~1 codec step instead of waiting for
    the entire utterance.

    Response: chunked transfer of raw int16 PCM at 24kHz mono.
    Header X-Sample-Rate indicates the sample rate.
    """
    from fastapi.responses import StreamingResponse

    invalid = _validate_speaker(req)
    if invalid is not None:
        return invalid

    t0 = time.monotonic()
    log.info("Stream request: text=%r lang=%r", req.text[:80], req.language)

    def generate_chunks():
        chunk_count = 0
        total_samples = 0
        try:
            if lora_speaker:
                gen = model.generate_custom_voice_streaming(
                    text=req.text,
                    speaker=lora_speaker,
                    language=req.language,
                    chunk_size=1,
                )
            elif custom_voice_mode:
                gen = model.generate_custom_voice_streaming(
                    text=req.text,
                    speaker=req.voice,
                    language=req.language,
                    chunk_size=1,
                )
            else:
                gen = model.generate_voice_clone_streaming(
                    text=req.text,
                    language=req.language,
                    ref_audio=ref_audio_path,
                    ref_text=ref_text_str,
                    chunk_size=1,
                )

            for audio_chunk, _sr, _info in gen:
                # Convert to float32 numpy if needed
                if hasattr(audio_chunk, "cpu"):
                    audio_np = audio_chunk.cpu().numpy().astype(np.float32)
                else:
                    audio_np = np.asarray(audio_chunk, dtype=np.float32)

                # Clip and convert to int16 for transport
                int16 = (audio_np * 32767).clip(-32768, 32767).astype(np.int16)
                chunk_count += 1
                total_samples += len(int16)

                if chunk_count == 1:
                    elapsed = time.monotonic() - t0
                    log.info("First chunk (%d samples) in %.3fs", len(int16), elapsed)

                yield int16.tobytes()

        except Exception as e:
            import traceback

            log.error("Streaming TTS failed: %s\n%s", e, traceback.format_exc())
            return

        elapsed = time.monotonic() - t0
        duration = total_samples / 24000.0
        log.info(
            "Streamed %d chunks, %.1fs audio in %.3fs (RTF=%.1fx)",
            chunk_count,
            duration,
            elapsed,
            duration / elapsed if elapsed > 0 else 0,
        )

    return StreamingResponse(
        generate_chunks(),
        media_type="application/octet-stream",
        headers={"X-Sample-Rate": "24000"},
    )


@app.get("/health")
async def health():
    if lora_speaker:
        mode = f"lora-{lora_speaker}"
    elif custom_voice_mode:
        mode = "custom-voice"
    else:
        mode = "voice-clone"
    return {"status": "ok", "model": "qwen3-tts-1.7b", "mode": mode}


def merge_lora(base_model_path, adapter_path, speaker_name, device, dtype, attn, scale=1.0):
    """Load base model, merge LoRA adapter, register speaker, return Qwen3TTSModel."""
    from training.tts.lora_utils import merge_lora as _merge_lora

    return _merge_lora(
        base_model_path,
        adapter_path,
        speaker_name,
        device=device,
        dtype=dtype,
        attn=attn,
        scale=scale,
    )


def main():
    global model, ref_audio_path, ref_text_str, lora_speaker, custom_voice_mode

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--attn", default="sdpa")

    # Voice clone mode
    parser.add_argument("--ref-audio", default=None, help="Reference WAV for voice cloning")
    parser.add_argument("--ref-text", default=None, help="Transcript of reference audio")

    # Fine-tuned LoRA mode
    parser.add_argument("--lora", default=None, help="LoRA checkpoint directory")
    parser.add_argument("--speaker", default="hrag", help="Speaker name registered in checkpoint")
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRA merge scale: W + scale*delta. <1 leans toward the base "
        "voice, 1.0 = full adaptation. Tuned via scripts/voice_scale_sweep.py.",
    )

    # Custom voice mode (built-in speakers)
    parser.add_argument(
        "--custom-voice",
        action="store_true",
        help="Use built-in speakers from CustomVoice model (voice selected per request)",
    )

    # Sampling params (from optimization runs — settings.yaml values)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="PredictorGraph temperature (lower=consistent, higher=expressive)",
    )
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)

    args = parser.parse_args()

    if not args.lora and not args.ref_audio and not args.custom_voice:
        parser.error("Provide --lora, --ref-audio, or --custom-voice")

    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    gpu_idx = int(args.device.split(":")[-1]) if ":" in args.device else 0

    if args.lora:
        # LoRA mode: merge adapter into base, then wrap with CUDA graphs
        lora_speaker = args.speaker
        base_model = merge_lora(
            args.model,
            args.lora,
            args.speaker,
            args.device,
            torch.bfloat16,
            args.attn,
            scale=args.lora_scale,
        )

        log.info("Building CUDA graphs on merged model...")
        from faster_qwen3_tts.predictor_graph import PredictorGraph
        from faster_qwen3_tts.talker_graph import TalkerGraph

        talker = base_model.model.talker
        talker_config = base_model.model.config.talker_config
        predictor = talker.code_predictor

        log.info(
            "TTS sampling: temperature=%.2f top_k=%d top_p=%.2f rep_penalty=%.2f",
            args.temperature,
            args.top_k,
            args.top_p,
            args.repetition_penalty,
        )
        predictor_graph = PredictorGraph(
            predictor,
            predictor.model.config,
            talker_config.hidden_size,
            device=args.device,
            dtype=torch.bfloat16,
            do_sample=True,
            top_k=args.top_k,
            temperature=args.temperature,
        )
        talker_graph = TalkerGraph(
            talker.model,
            talker_config,
            device=args.device,
            dtype=torch.bfloat16,
            max_seq_len=2048,
        )
        model = FasterQwen3TTS(
            base_model=base_model,
            predictor_graph=predictor_graph,
            talker_graph=talker_graph,
            device=args.device,
            dtype=torch.bfloat16,
            max_seq_len=2048,
        )

        log.info("Warming up custom voice '%s'...", args.speaker)
        for _ in range(3):
            model.generate_custom_voice(
                text="warmup test",
                speaker=args.speaker,
                language="English",
            )
    elif args.custom_voice:
        # Custom voice mode: load CustomVoice model with built-in speakers
        custom_voice_mode = True

        log.info(
            "Loading %s on %s with CUDA graphs (custom-voice mode)...", args.model, args.device
        )
        model = FasterQwen3TTS.from_pretrained(
            args.model,
            device=args.device,
            dtype=torch.bfloat16,
        )

        speakers = list(model.model.model.supported_speakers)
        log.info("Available speakers: %s", speakers)
        valid_speakers.update(speakers)
        default_speaker = speakers[0] if speakers else "serena"

        log.info("Warming up with speaker '%s'...", default_speaker)
        for _ in range(3):
            model.generate_custom_voice(
                text="warmup test",
                speaker=default_speaker,
                language="English",
            )
    else:
        # Voice clone mode (original behavior)
        ref_audio_path = args.ref_audio
        ref_text_str = args.ref_text

        log.info("Loading %s on %s with CUDA graphs...", args.model, args.device)
        model = FasterQwen3TTS.from_pretrained(
            args.model,
            device=args.device,
            dtype=torch.bfloat16,
        )

        log.info("Warming up with voice clone...")
        for _ in range(3):
            model.generate_voice_clone(
                text="warmup test",
                language="English",
                ref_audio=ref_audio_path,
                ref_text=ref_text_str,
            )

    log.info("Ready. GPU mem: %.0fMB", torch.cuda.memory_allocated(gpu_idx) / 1024**2)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
