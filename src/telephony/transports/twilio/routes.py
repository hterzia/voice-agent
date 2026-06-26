"""Twilio webhook and WebSocket routes for TwilioTransport.

Mounts as an APIRouter at /twilio:
  POST /twilio/voice            — inbound voice webhook
  POST /twilio/voice-outbound   — outbound call answered (returns <Stream> TwiML)
  POST /twilio/status           — call status callback
  WS   /twilio/stream           — Twilio Media Streams WebSocket
"""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Request, Response, WebSocket

from src.telephony.transports.twilio.transport import _build_stream_twiml

log = logging.getLogger(__name__)


def _validate_twilio_signature(request: Request, transport) -> bool:
    """Validate Twilio request signature if configured.

    Returns True when validation passes or is disabled.
    Returns False when the signature is present but invalid.

    NOTE: Validation uses query params only (not POST body) because reading
    the async body here would consume it before the route handler can. For
    full POST-body validation, move this into a dependency that caches the
    body on request.state. Until then this guards against forged GETs and
    replays that omit the signature entirely.
    TODO: implement full HMAC-over-body validation via a middleware layer.
    """
    if not getattr(transport._config, "validate_signatures", False):
        return True
    try:
        from twilio.request_validator import RequestValidator

        validator = RequestValidator(transport._config.auth_token)
        signature = request.headers.get("X-Twilio-Signature", "")
        url = str(request.url)
        # Use query params only (POST body not available at this point)
        return validator.validate(url, dict(request.query_params), signature)
    except ImportError:
        # twilio package not installed — skip validation
        return True


def create_twilio_routes(transport) -> APIRouter:
    """Create FastAPI routes wired to a TwilioTransport instance.

    Parameters
    ----------
    transport:
        A TwilioTransport instance whose webhook handlers will be called.

    Returns
    -------
    APIRouter mounted at /twilio
    """
    router = APIRouter(prefix="/twilio")

    @router.post("/voice")
    async def voice_webhook(request: Request):
        """Handle inbound voice webhook from Twilio.

        Extracts CallSid and From, delegates to transport, returns TwiML.
        """
        if not _validate_twilio_signature(request, transport):
            log.warning("Twilio signature validation failed for /voice")
            return Response(status_code=403, content="Invalid signature")

        form = await request.form()
        call_sid = form.get("CallSid", "")
        caller = form.get("From", "unknown")
        extra = {
            "to": form.get("To", ""),
            "direction": form.get("Direction", "inbound"),
        }

        log.info("Twilio voice webhook: call_sid=%s from=%s", call_sid, caller)

        twiml = await transport._handle_voice_webhook(call_sid, caller, extra)

        return Response(content=twiml, media_type="application/xml")

    @router.post("/voice-outbound")
    async def voice_outbound_webhook(request: Request):
        """Handle outbound call answered — return <Stream> TwiML.

        When an outbound call is answered, Twilio fetches this URL.
        We return TwiML that connects a Media Stream back to us.
        """
        form = await request.form()
        call_sid = form.get("CallSid", "")
        public_url = transport._config.public_url

        twiml = _build_stream_twiml(public_url)

        log.info("Outbound voice webhook: call_sid=%s -> Stream TwiML", call_sid)

        return Response(content=twiml, media_type="application/xml")

    @router.post("/status")
    async def status_callback(request: Request):
        """Handle Twilio call status changes."""
        if not _validate_twilio_signature(request, transport):
            log.warning("Twilio signature validation failed for /status")
            return Response(status_code=403, content="Invalid signature")

        form = await request.form()
        call_sid = form.get("CallSid", "")
        call_status = form.get("CallStatus", "")

        log.info("Twilio status: call_sid=%s status=%s", call_sid, call_status)

        await transport._handle_status_callback(call_sid, call_status)

        return {"ok": True}

    @router.websocket("/stream")
    async def stream_websocket(ws: WebSocket):
        """Handle Twilio Media Streams WebSocket.

        Protocol:
        1. Accept WebSocket
        2. Read "connected" event
        3. Read "start" event -> extract callSid, streamSid
        4. Resolve transport's pending Future (hand off WS to accept_call)
        5. Keep alive until bridge_done is set (call ends)
        6. Framework closes WS when this handler returns
        """
        await ws.accept()
        log.info("Twilio stream WebSocket connected")

        call_sid = None
        stream_sid = None
        bridge_done = asyncio.Event()

        try:
            # Read events until we get the "start" event
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                event = msg.get("event")

                if event == "connected":
                    log.debug("Twilio stream: connected event received")
                    continue

                if event == "start":
                    start_data = msg.get("start", {})
                    call_sid = start_data.get("callSid", "")
                    stream_sid = start_data.get("streamSid", "")
                    log.info(
                        "Twilio stream started: call_sid=%s stream_sid=%s",
                        call_sid,
                        stream_sid,
                    )
                    break

                # Unexpected event before start — log and continue
                log.debug("Twilio stream: unexpected pre-start event: %s", event)

            if not call_sid or not stream_sid:
                log.error("Twilio stream: missing callSid or streamSid in start event")
                return

            # Hand off WebSocket to the transport (resolves the Future)
            transport._resolve_stream(call_sid, ws, stream_sid, bridge_done)

            # KEEP ALIVE: Wait until the call ends.
            # The TwilioCallBridge reads from this WS in its own loop.
            # If this handler returns, Starlette closes the WebSocket.
            await bridge_done.wait()

        except Exception as exc:
            log.warning("Twilio stream WebSocket error: %s", exc)
        finally:
            log.info(
                "Twilio stream WebSocket closing (call_sid=%s stream_sid=%s)",
                call_sid,
                stream_sid,
            )

    return router
