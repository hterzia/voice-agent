"""HTTP API endpoints for the voice pipeline.

Provides three endpoints under the /api prefix:
  POST /api/asr   — WAV upload → transcript
  POST /api/tts   — text → WAV audio
  POST /api/chat  — WAV upload + history → transcript + response + WAV audio

All providers are created fresh per request (they are stateful).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import wave

import numpy as np
from fastapi import APIRouter, File, Form, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.asr.qwen3 import Qwen3ASR
from src.audio.codec import encode_wav
from src.llm.prompts import SYSTEM_PROMPT
from src.llm.vllm_client import VLLMClient
from src.tts.factory import create_tts_provider

log = logging.getLogger(__name__)

_MAX_AUDIO_SECONDS = 30

#: Default TTS voice used when none is supplied by the request or config.
DEFAULT_TTS_VOICE = "hrag"


def _create_tts_provider(model_config: dict, tts_voice: str):
    """Build a TTS provider from ``model_config`` for the given resolved voice.

    Centralizes the provider construction shared by the /api/tts, /api/chat,
    and /api/tts-provider endpoints so the args/kwargs stay identical.
    """
    tts_provider_type = model_config.get("tts_provider", "qwen3-tts")
    return create_tts_provider(
        tts_provider_type,
        model_config["tts_url"],
        voice=tts_voice,
        stock_url=model_config.get("tts_stock_url", ""),
    )


async def _run_asr(model_config: dict, pcm: np.ndarray) -> str | JSONResponse:
    """Transcribe ``pcm`` via a fresh Qwen3ASR provider.

    Returns the transcript string, or a 502 ASR_FAILED ``JSONResponse`` on
    failure (identical to the inline /api/chat error path).
    """
    asr_provider = Qwen3ASR(
        base_url=model_config["asr_url"],
        model=model_config["asr_model"],
    )
    try:
        await asr_provider.start_stream()
        await asr_provider.feed_audio(pcm)
        return await asr_provider.finalize()
    except Exception as exc:
        log.exception("ASR failed in /api/chat")
        return JSONResponse(
            status_code=502,
            content={"error": f"ASR failed: {exc}", "code": "ASR_FAILED"},
        )
    finally:
        await asr_provider.close()


async def _run_llm(
    model_config: dict,
    messages: list[dict],
    *,
    tool_registry=None,
    tools_cfg=None,
) -> tuple[str, dict] | JSONResponse:
    """Stream a completion via a fresh VLLMClient, tool-wrapped when configured.

    When ``tool_registry`` is supplied the per-request client is wrapped in the
    same ``ToolCallingLLM`` seam used by the WebRTC/phone pipelines, so HTTP
    callers get identical tool-calling (weather / web search / fridge RAG).
    Returns ``(response_text, timings)``, or a 502 LLM_FAILED ``JSONResponse``.
    """
    from src.providers import wrap_llm_with_tools

    client = VLLMClient(
        base_url=model_config["llm_url"],
        model=model_config["llm_model"],
    )
    llm_provider = wrap_llm_with_tools(client, tool_registry, tools_cfg)
    try:
        response_tokens: list[str] = []
        async for token in llm_provider.chat_stream(messages):
            response_tokens.append(token)
        llm_response = "".join(response_tokens)
    except Exception as exc:
        log.exception("LLM failed in /api/chat")
        return JSONResponse(
            status_code=502,
            content={"error": f"LLM failed: {exc}", "code": "LLM_FAILED"},
        )
    finally:
        # Close ONLY the per-request inner client. The registry (and its tools'
        # shared httpx clients) lives for the server's lifetime — closing it via
        # the wrapper would break subsequent requests.
        llm_timings = client.get_timings()
        await client.close()
    return llm_response, llm_timings


async def _run_tts(
    model_config: dict, tts_voice: str, text: str
) -> tuple[list[np.ndarray], dict, int] | JSONResponse:
    """Synthesize ``text`` via a fresh TTS provider.

    Returns ``(chunks, timings, sample_rate)``, or a 502 TTS_FAILED
    ``JSONResponse`` on failure (identical to the inline /api/chat error path).
    """
    tts_provider = _create_tts_provider(model_config, tts_voice)
    try:
        tts_chunks: list[np.ndarray] = []
        async for chunk in tts_provider.synthesize_stream(text):
            tts_chunks.append(chunk)
    except Exception as exc:
        log.exception("TTS failed in /api/chat")
        return JSONResponse(
            status_code=502,
            content={"error": f"TTS failed: {exc}", "code": "TTS_FAILED"},
        )
    finally:
        tts_timings = tts_provider.get_timings()
        await tts_provider.close()
    sample_rate = tts_provider.output_sample_rate()
    return tts_chunks, tts_timings, sample_rate


async def _asr_endpoint(model_config: dict, audio: UploadFile) -> dict | JSONResponse:
    """Body of ``POST /api/asr`` — transcribe uploaded WAV audio.

    Returns ``{"transcript": "..."}`` or a decode/ASR error ``JSONResponse``.
    Behavior is identical to the previous inline route handler: decode errors
    map through ``_handle_decode_error`` (413/400), and ASR failures surface as
    the shared 502 ASR_FAILED response via ``_run_asr``.
    """
    raw = await audio.read()

    try:
        pcm, sr = decode_wav(raw)
    except Exception as exc:
        return _handle_decode_error(exc)

    asr_result = await _run_asr(model_config, pcm)
    if isinstance(asr_result, JSONResponse):
        return asr_result
    return {"transcript": asr_result}


async def _tts_endpoint(model_config: dict, request: TTSRequest) -> Response | JSONResponse:
    """Body of ``POST /api/tts`` — synthesize speech from text.

    Returns a WAV ``Response`` (``audio/wav``) or a TTS error ``JSONResponse``.
    Behavior is identical to the previous inline route handler: synthesis runs
    through the shared ``_run_tts`` helper (same provider construction, same 502
    TTS_FAILED response), and the chunks are encoded into a WAV at the
    provider's output sample rate exactly as before.
    """
    tts_voice = request.voice or model_config.get("tts_voice", DEFAULT_TTS_VOICE)

    tts_result = await _run_tts(model_config, tts_voice, request.text)
    if isinstance(tts_result, JSONResponse):
        return tts_result
    chunks, _timings, sample_rate = tts_result

    if chunks:
        audio = np.concatenate(chunks)
    else:
        audio = np.zeros(0, dtype=np.float32)

    wav_bytes = encode_wav(audio, sample_rate=sample_rate)
    return Response(content=wav_bytes, media_type="audio/wav")


def _build_chat_latency(
    asr_ms: float,
    llm_ms: float,
    llm_timings: dict,
    tts_ms: float,
    tts_timings: dict,
    total_ms: float,
) -> dict:
    """Build the ``latency`` sub-dict of the /api/chat response.

    Extracted verbatim from the inline route handler; values are byte-for-byte
    identical to the previous implementation.
    """

    def _ms(v):
        return round(v * 1000) if v is not None else None

    return {
        "asr_ms": round(asr_ms),
        "llm_ms": round(llm_ms),
        "llm_first_token_ms": _ms(llm_timings.get("first_token_s")),
        "llm_generation_ms": _ms(llm_timings.get("generation_s")),
        "llm_tokens": llm_timings.get("tokens"),
        "llm_tokens_per_sec": round(llm_timings["tokens_per_sec"], 1)
        if llm_timings.get("tokens_per_sec")
        else None,
        "tts_ms": round(tts_ms),
        "tts_first_token_ms": _ms(tts_timings.get("first_token_s")),
        "tts_first_audio_ms": _ms(tts_timings.get("first_audio_s")),
        "tts_model_ms": _ms(tts_timings.get("model_generation_s")),
        "tts_tokens": tts_timings.get("model_tokens"),
        "total_ms": round(total_ms),
    }


async def _chat_endpoint(
    model_config: dict,
    audio: UploadFile,
    history: str,
    voice: str | None,
    *,
    tool_registry=None,
    tools_cfg=None,
) -> dict | JSONResponse:
    """Body of ``POST /api/chat`` — run the full ASR → LLM → TTS pipeline.

    Returns the transcript/response/audio/latency dict, or a decode/ASR/LLM/TTS
    error ``JSONResponse``. The LLM is tool-wrapped when ``tool_registry`` is set.
    """
    t_total_start = time.monotonic()

    # --- Decode audio ---
    raw = await audio.read()
    try:
        pcm, sr = decode_wav(raw)
    except Exception as exc:
        return _handle_decode_error(exc)

    # --- Parse history ---
    try:
        conversation_history: list[dict] = json.loads(history)
    except json.JSONDecodeError:
        conversation_history = []

    # --- ASR ---
    t_asr_start = time.monotonic()
    asr_result = await _run_asr(model_config, pcm)
    if isinstance(asr_result, JSONResponse):
        return asr_result
    transcript = asr_result
    asr_ms = (time.monotonic() - t_asr_start) * 1000

    # --- LLM ---
    t_llm_start = time.monotonic()
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + conversation_history
        + [{"role": "user", "content": transcript}]
    )

    llm_result = await _run_llm(
        model_config, messages, tool_registry=tool_registry, tools_cfg=tools_cfg
    )
    if isinstance(llm_result, JSONResponse):
        return llm_result
    llm_response, llm_timings = llm_result
    llm_ms = (time.monotonic() - t_llm_start) * 1000

    # --- TTS ---
    t_tts_start = time.monotonic()
    tts_voice = voice or model_config.get("tts_voice", DEFAULT_TTS_VOICE)

    tts_result = await _run_tts(model_config, tts_voice, llm_response)
    if isinstance(tts_result, JSONResponse):
        return tts_result
    tts_chunks, tts_timings, tts_sample_rate = tts_result
    tts_ms = (time.monotonic() - t_tts_start) * 1000

    if tts_chunks:
        tts_audio = np.concatenate(tts_chunks)
    else:
        tts_audio = np.zeros(0, dtype=np.float32)

    wav_bytes = encode_wav(tts_audio, sample_rate=tts_sample_rate)
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

    total_ms = (time.monotonic() - t_total_start) * 1000

    return {
        "transcript": transcript,
        "response": llm_response,
        "audio_base64": audio_b64,
        "latency": _build_chat_latency(asr_ms, llm_ms, llm_timings, tts_ms, tts_timings, total_ms),
    }


def _tts_provider_get(model_config: dict) -> dict:
    """Body of ``GET /api/tts-provider`` — report current provider + voices.

    Behavior is identical to the previous inline route handler.
    """
    from src.config import LORA_VOICES, STOCK_VOICES

    return {
        "provider": model_config.get("tts_provider", "qwen3-tts"),
        "voice": model_config.get("tts_voice", DEFAULT_TTS_VOICE),
        "available": [
            {"id": "kokoro", "name": "Kokoro 82M", "port": 8012},
            {"id": "qwen3-tts", "name": "Qwen3-TTS 0.6B", "port": 8013},
        ],
        "voices": sorted(LORA_VOICES) + STOCK_VOICES,
    }


async def _tts_provider_post(
    model_config: dict, orchestrator, request: dict
) -> dict | JSONResponse:
    """Body of ``POST /api/tts-provider`` — switch the TTS provider at runtime.

    Mutates ``model_config`` in place and, when ``orchestrator`` is supplied,
    swaps the live TTS provider. Behavior is identical to the previous inline
    route handler.
    """
    provider = request.get("provider")
    voice = request.get("voice")

    from src.config import TTS_PRESETS

    # Voice-only switch (same provider, different voice)
    if voice and not provider:
        provider = model_config.get("tts_provider", "qwen3-tts")

    provider_map = {k: {"url": v["url"], "voice": v["voice"]} for k, v in TTS_PRESETS.items()}

    if provider not in provider_map:
        return JSONResponse(status_code=400, content={"error": f"Unknown provider: {provider}"})

    info = provider_map[provider]
    model_config["tts_provider"] = provider
    model_config["tts_url"] = info["url"]
    model_config["tts_voice"] = voice or info["voice"]

    # Also swap the orchestrator's TTS for WebRTC conversations
    if orchestrator is not None:
        tts_voice = model_config["tts_voice"]
        new_tts = _create_tts_provider(model_config, tts_voice)
        # Close the old TTS provider to prevent httpx client leak
        old_tts = orchestrator._tts
        orchestrator.set_tts(new_tts)
        if old_tts is not None:
            try:
                await old_tts.close()
            except Exception:
                log.warning("Failed to close old TTS provider", exc_info=True)

    log.info("Switched TTS to %s (voice=%s) [HTTP + WebRTC]", provider, model_config["tts_voice"])
    return {"provider": provider, "voice": model_config["tts_voice"]}


def _handle_decode_error(exc: Exception) -> JSONResponse:
    """Map a WAV-decode exception to the canonical HTTP error response.

    ``ValueError`` with "maximum allowed" → 413 AUDIO_TOO_LONG; any other
    ``ValueError`` → 400 AUDIO_INVALID; anything else → 400 AUDIO_INVALID with
    a "Failed to decode audio" message. Preserves the original status codes and
    response bodies exactly.
    """
    if isinstance(exc, ValueError):
        if "maximum allowed" in str(exc):
            return JSONResponse(
                status_code=413,
                content={"error": str(exc), "code": "AUDIO_TOO_LONG"},
            )
        return JSONResponse(
            status_code=400,
            content={"error": str(exc), "code": "AUDIO_INVALID"},
        )
    return JSONResponse(
        status_code=400,
        content={"error": f"Failed to decode audio: {exc}", "code": "AUDIO_INVALID"},
    )


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def decode_wav(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to float32 numpy array, resampling to 16kHz.

    Uses stdlib ``wave`` for reading and ``torchaudio.functional.resample``
    for sample-rate conversion.

    Parameters
    ----------
    wav_bytes:
        Raw WAV file content (PCM WAV).

    Returns
    -------
    (audio, sample_rate)
        audio       — float32 numpy array at 16000 Hz
        sample_rate — always 16000

    Raises
    ------
    ValueError
        If the audio duration exceeds 30 seconds.
    """
    import torch
    import torchaudio.functional as F_audio  # noqa: N812 — local import to keep startup fast

    buf = io.BytesIO(wav_bytes)
    with wave.open(buf) as wf:
        orig_sr = wf.getframerate()
        n_frames = wf.getnframes()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)

    # Decode PCM samples to float32 in [-1, 1]
    if sampwidth == 2:
        from src.audio.codec import int16_to_float32

        pcm = int16_to_float32(np.frombuffer(raw, dtype=np.int16))
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    # Reshape to (channels, samples) and convert to mono
    pcm = pcm.reshape(-1, n_channels).T  # shape: (channels, samples)
    if pcm.shape[0] > 1:
        pcm = pcm.mean(axis=0, keepdims=True)  # mono average

    duration_s = pcm.shape[1] / orig_sr
    if duration_s > _MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio is {duration_s:.1f}s; maximum allowed is {_MAX_AUDIO_SECONDS}s")

    target_sr = 16000
    waveform = torch.from_numpy(pcm)  # (1, samples)
    if orig_sr != target_sr:
        waveform = F_audio.resample(waveform, orig_sr, target_sr)

    audio = waveform.squeeze(0).numpy().astype(np.float32)
    return audio, target_sr


# ---------------------------------------------------------------------------
# Request/response schemas
# ---------------------------------------------------------------------------


class TTSRequest(BaseModel):
    text: str
    voice: str = DEFAULT_TTS_VOICE


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------


def create_api_router(model_config: dict, orchestrator=None, config=None) -> APIRouter:
    """Return a FastAPI router with /api prefix containing ASR, TTS, and chat endpoints.

    Parameters
    ----------
    model_config:
        Dict with keys: asr_url, asr_model, llm_url, llm_model,
        tts_url, tts_model, tts_voice, tts_device.
    orchestrator:
        Optional orchestrator instance for swapping TTS at runtime.
    config:
        Optional full ``AppConfig``. When supplied and ``config.tools.enabled``,
        the tool registry is built once here and the ``/api/chat`` LLM is
        tool-wrapped — giving HTTP callers parity with the WebRTC/phone pipelines.
    """
    from src.providers import build_tool_registry

    tool_registry = build_tool_registry(config) if config is not None else None
    tools_cfg = getattr(config, "tools", None) if config is not None else None

    router = APIRouter(prefix="/api")

    @router.post("/asr")
    async def asr_endpoint(audio: UploadFile = File(...)):
        """Transcribe uploaded WAV audio. Returns ``{"transcript": "..."}``."""
        return await _asr_endpoint(model_config, audio)

    @router.post("/tts")
    async def tts_endpoint(request: TTSRequest):
        """Synthesize speech from text. Returns WAV audio (``audio/wav``)."""
        return await _tts_endpoint(model_config, request)

    @router.post("/chat")
    async def chat_endpoint(
        audio: UploadFile = File(...),
        history: str = Form(default="[]"),
        voice: str | None = Form(default=None),
    ):
        """Run the full ASR → LLM → TTS pipeline over multipart form data.

        Form fields: ``audio`` (WAV file), ``history`` (JSON array of
        {role, content} dicts), ``voice`` (optional TTS voice name). Returns
        ``{transcript, response, audio_base64, latency}``.
        """
        return await _chat_endpoint(
            model_config, audio, history, voice,
            tool_registry=tool_registry, tools_cfg=tools_cfg,
        )

    @router.get("/tts-provider")
    async def get_tts_provider():
        return _tts_provider_get(model_config)

    @router.post("/tts-provider")
    async def set_tts_provider(request: dict):
        return await _tts_provider_post(model_config, orchestrator, request)

    return router
