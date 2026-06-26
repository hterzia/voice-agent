"""Phone gateway — AI call center with operator console.

Multi-transport CallManager with ADB + Twilio support.

Usage:
    python -m src.telephony                 # start phone gateway
    python -m src.telephony --tts kokoro    # override TTS provider
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from src.config import load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voice-agent")


async def run(config, host: str, port: int) -> None:
    """Run the multi-transport phone system with CallManager."""
    import uvicorn

    from src.telephony.api import create_call_manager_api
    from src.telephony.call_manager import CallManager

    call_manager = CallManager(config.phone, app_config=config)

    # ------------------------------------------------------------------
    # Register Twilio transport — the only production transport.
    # ADB is now a test-only driver in tests/harness/ and is not
    # registered here. To validate Twilio end-to-end with a real phone,
    # run `python -m tests.harness.twilio_e2e`.
    # ------------------------------------------------------------------
    twilio_transport = None
    if config.phone.twilio and config.phone.twilio.account_sid:
        try:
            import src.telephony.transports.twilio.transport  # noqa: F401  (trigger self-register)
            from src.telephony.transports import get_transport

            # Pass the FULL PhoneConfig (not config.phone.twilio): the transport
            # needs phone-level settings (comfort_noise, …) to build each bridge,
            # and resolves Twilio creds from config.twilio internally.
            twilio_transport = get_transport("twilio", config.phone)
            call_manager.register_transport(twilio_transport)
            log.info("Twilio transport registered")
        except Exception as e:
            log.warning("Twilio transport not available: %s", e)

    # ------------------------------------------------------------------
    # Build FastAPI app
    # ------------------------------------------------------------------
    app = create_call_manager_api(call_manager)

    # Mount Twilio webhook/websocket routes if Twilio is registered
    if twilio_transport is not None and "twilio" in call_manager._transports:
        from src.telephony.transports.twilio.routes import create_twilio_routes

        twilio_router = create_twilio_routes(twilio_transport)
        app.include_router(twilio_router)
        log.info("Twilio routes mounted at /twilio")

    if not call_manager._transports:
        raise SystemExit(
            "No transports registered. Configure Twilio in config/settings.yaml "
            "(phone.twilio.account_sid / auth_token / phone_number / public_url)."
        )

    # ------------------------------------------------------------------
    # Start all transports
    # ------------------------------------------------------------------
    for name, transport in call_manager._transports.items():
        try:
            await transport.start()
            log.info("Transport '%s' started", name)
        except Exception as e:
            log.error("Failed to start transport '%s': %s", name, e)

    # ------------------------------------------------------------------
    # Run uvicorn
    # ------------------------------------------------------------------
    cert_dir = Path("certs")
    ssl_certfile = str(cert_dir / "cert.pem") if (cert_dir / "cert.pem").exists() else None
    ssl_keyfile = str(cert_dir / "key.pem") if (cert_dir / "key.pem").exists() else None

    uvi_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
    )

    if ssl_certfile:
        log.info("Phone gateway HTTPS enabled (certs/)")
    else:
        log.warning("No certs/ — running HTTP. Mic access won't work on mobile.")

    log.info("Phone gateway starting on %s:%d", host, port)
    server = uvicorn.Server(uvi_config)

    # Best-effort background infra-metrics collector (vLLM + GPU scraping),
    # mirroring the web entrypoint so /debug/infra is populated on :8090.
    # Guarded: construction/start failures must never block gateway startup.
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
        await server.serve()
    finally:
        if infra_task is not None:
            infra_task.cancel()
            try:
                await infra_task
            except (asyncio.CancelledError, Exception):
                pass


async def main() -> None:
    parser = argparse.ArgumentParser(description="Voice Agent — Phone Gateway")
    parser.add_argument("--host", default="0.0.0.0", help="API server host")
    parser.add_argument("--port", type=int, default=8090, help="API server port")
    parser.add_argument(
        "--tts",
        choices=["kokoro", "qwen3-tts"],
        help="Override TTS provider (default: from config)",
    )
    args = parser.parse_args()

    config = load_settings(include_phone=True, tts_preset=args.tts)

    if config.phone is None:
        log.error("Phone config not loaded")
        return

    await run(config, args.host, args.port)


if __name__ == "__main__":
    asyncio.run(main())
