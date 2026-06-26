"""Voice agent entry point — backward-compatible dispatcher.

Delegates to the appropriate app module based on CLI flags:
    python -m src.main          # Native mic/speaker mode
    python -m src.main --web    # Delegates to src.web
    python -m src.main --phone  # Delegates to src.telephony

Direct entry points (preferred):
    python -m src.web           # Orb — voice assistant web UI
    python -m src.telephony     # Phone gateway — AI call center
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal

import janus

from src.config import load_settings
from src.llm.conversation import ConversationManager
from src.llm.prompts import SYSTEM_PROMPT
from src.pipeline.orchestrator import Orchestrator
from src.providers import create_providers  # noqa: F401 — re-export for backward compat
from src.state import AgentStateManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voice-agent")


# ------------------------------------------------------------------
# Native mic/speaker mode (stays here — no package to move it to)
# ------------------------------------------------------------------


async def run_native(config, state, vad, asr, llm, tts) -> None:
    """Run the voice agent with local mic and speakers."""
    from src.audio.capture import AudioCapture
    from src.audio.playback import AudioPlayback

    capture_q: janus.Queue = janus.Queue(maxsize=config.queues.vad_audio_maxsize)
    playback_q: janus.Queue = janus.Queue(maxsize=config.queues.playback_maxsize)

    capture = AudioCapture(
        sample_rate=config.audio.capture_sample_rate,
        chunk_samples=config.audio.chunk_samples,
        queue=capture_q,
    )
    playback = AudioPlayback(
        sample_rate=config.audio.playback_sample_rate,
        queue=playback_q,
        stop_event=state.stop_playback,
    )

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
        conversation=conversation,
        surface="native",
    )

    loop = asyncio.get_running_loop()
    shutdown_event = asyncio.Event()

    def _signal_handler() -> None:
        log.info("Shutdown signal received")
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _signal_handler)

    capture.start()
    playback.start()
    log.info("Voice agent started (native mode). Speak into your microphone.")

    try:
        orchestrator_task = asyncio.create_task(orchestrator.run())
        shutdown_task = asyncio.create_task(shutdown_event.wait())

        done, pending = await asyncio.wait(
            [orchestrator_task, shutdown_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    except asyncio.CancelledError:
        pass
    finally:
        capture.stop()
        playback.stop()
        if asr is not None:
            await asr.close()
        if llm is not None:
            await llm.close()
        if tts is not None:
            await tts.close()
        capture_q.close()
        await capture_q.wait_closed()
        playback_q.close()
        await playback_q.wait_closed()
        log.info("Voice agent stopped.")


# ------------------------------------------------------------------
# Entry point — dispatcher
# ------------------------------------------------------------------


async def main() -> None:
    parser = argparse.ArgumentParser(description="Voice Agent")
    parser.add_argument("--web", action="store_true", help="Run with web UI")
    parser.add_argument("--phone", action="store_true", help="Run as phone gateway")
    parser.add_argument("--host", default="0.0.0.0", help="Web server host")
    parser.add_argument("--port", type=int, default=8080, help="Web server port")
    parser.add_argument(
        "--tts",
        choices=["kokoro", "qwen3-tts"],
        help="Override TTS provider (default: from config)",
    )
    args = parser.parse_args()

    if args.phone:
        from src.telephony.__main__ import run_phone

        config = load_settings(include_phone=True, tts_preset=args.tts)
        if config.phone is None:
            log.error("Phone config not loaded")
            return
        await run_phone(config, args.host, args.port)
    elif args.web:
        from src.web.__main__ import run_web

        config = load_settings(tts_preset=args.tts)
        state = AgentStateManager()
        vad, asr, llm, tts = create_providers(config)
        await run_web(config, state, vad, asr, llm, tts, args.host, args.port)
    else:
        config = load_settings(tts_preset=args.tts)
        state = AgentStateManager()
        vad, asr, llm, tts = create_providers(config)
        await run_native(config, state, vad, asr, llm, tts)


if __name__ == "__main__":
    asyncio.run(main())
