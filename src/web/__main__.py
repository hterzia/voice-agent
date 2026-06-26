"""Orb — voice assistant web UI.

Starts the FastAPI server with WebRTC audio, HTTP API, and WebSocket
event streaming.

Usage:
    python -m src.web                     # default port 8088
    python -m src.web --port 9000         # custom port
    python -m src.web --tts kokoro        # override TTS provider
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import janus

from src.config import load_settings
from src.llm.conversation import ConversationManager
from src.llm.prompts import SYSTEM_PROMPT
from src.pipeline.orchestrator import Orchestrator
from src.providers import create_providers
from src.state import AgentStateManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voice-agent")


async def run_web(config, state, vad, asr, llm, tts, host: str, port: int) -> None:
    """Run the voice agent with a web UI (browser audio via WebRTC)."""
    import uvicorn

    from src.web.events import WebEventBroadcaster
    from src.web.rtc import WebRTCAudioHandler
    from src.web.server import create_app

    capture_q: janus.Queue = janus.Queue(maxsize=config.queues.vad_audio_maxsize)
    playback_q: janus.Queue = janus.Queue(maxsize=config.queues.playback_maxsize)

    # Web-specific components
    broadcaster = WebEventBroadcaster()
    rtc_handler = WebRTCAudioHandler(capture_q, playback_q)

    model_ports = {
        "asr": config.asr.url,
        "llm": config.llm.url,
        "tts": config.tts.url,
    }
    model_config = {
        "asr_url": config.asr.url,
        "asr_model": config.asr.model,
        "llm_url": config.llm.url,
        "llm_model": config.llm.model,
        "tts_url": config.tts.url,
        "tts_stock_url": config.tts.stock_url,
        "tts_model": config.tts.model,
        "tts_voice": config.tts.voice,
        "tts_device": config.tts.device,
        "tts_provider": config.tts.provider,
        "tts_repetition_penalty": config.tts.repetition_penalty,
        "tts_top_p": config.tts.top_p,
        "recording_dir": config.phone.recording_dir if config.phone else "recordings",
    }
    conversation = ConversationManager(system_prompt=SYSTEM_PROMPT, max_tokens=8192)
    orchestrator = Orchestrator(
        config=config,
        state=state,
        vad=vad,
        asr=asr,
        llm=llm,
        tts=tts,
        capture_queue=capture_q,
        playback_queue=playback_q,
        hooks=broadcaster,
        conversation=conversation,
    )

    app = create_app(
        rtc_handler, broadcaster, model_ports, model_config,
        orchestrator=orchestrator, config=config,
    )

    # Use HTTPS if certs exist (required for getUserMedia on non-localhost)
    cert_dir = Path("certs")
    ssl_certfile = cert_dir / "cert.pem" if cert_dir.exists() else None
    ssl_keyfile = cert_dir / "key.pem" if cert_dir.exists() else None

    if ssl_certfile and ssl_certfile.exists():
        log.info("Voice agent started (web mode). Open https://%s:%d", host, port)
    else:
        log.info("Voice agent started (web mode). Open http://%s:%d", host, port)
        log.warning(
            "No certs/ directory — running without HTTPS. "
            "Microphone access will only work on localhost."
        )

    uvi_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        ssl_certfile=str(ssl_certfile) if ssl_certfile and ssl_certfile.exists() else None,
        ssl_keyfile=str(ssl_keyfile) if ssl_keyfile and ssl_keyfile.exists() else None,
    )
    server = uvicorn.Server(uvi_config)

    # Best-effort background infra-metrics collector (vLLM + GPU scraping).
    # Guarded: construction/start failures must never block web startup.
    infra_task = None
    try:
        from src.diagnostics.infra_metrics import (
            InfraMetricsCollector,
            set_infra_collector,
        )

        infra_collector = InfraMetricsCollector(
            endpoints={"llm": config.llm.url, "asr": config.asr.url}
        )
        set_infra_collector(infra_collector)
        infra_task = asyncio.create_task(infra_collector.run(5.0))
        log.info("Infra metrics collector started (5s interval).")
    except Exception as exc:  # pragma: no cover - defensive startup guard
        log.warning("Infra metrics collector not started: %s", exc)

    try:
        await asyncio.gather(
            server.serve(),
            orchestrator.run(),
        )
    except asyncio.CancelledError:
        pass
    finally:
        if infra_task is not None:
            infra_task.cancel()
            try:
                await infra_task
            except (asyncio.CancelledError, Exception):
                pass
        await rtc_handler.close()
        if llm is not None:
            await llm.close()
        if tts is not None:
            await tts.close()
        if asr is not None:
            await asr.close()
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()
        log.info("Voice agent stopped.")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Voice Agent — Web UI (Orb)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8088, help="Server port")
    parser.add_argument(
        "--tts",
        choices=["kokoro", "qwen3-tts"],
        help="Override TTS provider (default: from config)",
    )
    args = parser.parse_args()

    config = load_settings(tts_preset=args.tts)

    state = AgentStateManager()
    vad, asr, llm, tts = create_providers(config)
    await run_web(config, state, vad, asr, llm, tts, args.host, args.port)


if __name__ == "__main__":
    asyncio.run(main())
