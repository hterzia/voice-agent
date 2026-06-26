"""TwilioTransport — Transport protocol implementation for Twilio Media Streams.

Uses a Future-based rendezvous pattern: webhook handlers create Futures that
are resolved when the corresponding WebSocket connects. accept_call/place_call
await the Future to get the WebSocket, then create a TwilioCallBridge.

Lifecycle:
  1. Twilio POSTs /twilio/voice  -> _handle_voice_webhook creates Future, returns hold TwiML
  2. CallManager fires on_incoming_call -> calls accept_call
  3. accept_call redirects call via REST API to <Stream> TwiML
  4. Twilio connects /twilio/stream WebSocket -> _resolve_stream resolves Future
  5. accept_call creates TwilioCallBridge with the WebSocket
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Awaitable, Callable

from src.config import PhoneConfig
from src.telephony.protocols import CallBridge, CallResources, TransportError
from src.telephony.transports.twilio.bridge import TwilioCallBridge

log = logging.getLogger(__name__)


class TwilioTransport:
    """Transport implementation for Twilio Media Streams."""

    name = "twilio"
    # Opt-in marker: tells CallManager to use the non-blocking outbound path
    # (place_call_initiate + background bridge build). Other transports default
    # to False and keep the blocking place_call flow.
    supports_async_dial = True

    # Callback signatures matching the Transport protocol
    on_incoming_call: Callable[[str, str | None, dict], Awaitable[None]] | None = None
    on_call_ended: Callable[[str, str], Awaitable[None]] | None = None
    # Fired on every Twilio status callback (initiated/ringing/in-progress/completed/busy/no-answer/failed/canceled).
    # CallManager uses this to update per-call `call_state` and push to /ws/calls subscribers.
    on_call_status: Callable[[str, str], Awaitable[None]] | None = None

    def __init__(self, config) -> None:
        # `config` is the full PhoneConfig. Two consumers need two views of it:
        #   - the transport itself reads Twilio creds from config.twilio
        #     (account_sid/auth_token/phone_number/public_url), and
        #   - every per-call TwilioCallBridge needs the phone-level knobs
        #     (comfort_noise, comfort_noise_level, mute_capture_during_playback).
        # Historically the transport was constructed with config.phone.twilio
        # directly, so the bridge received a TwilioTransportConfig that has no
        # comfort_noise field — `getattr(cfg, "comfort_noise", True)` then fell
        # through to True and comfort noise streamed at the default level no
        # matter what settings.yaml said (see docs/audio-debugging.md §9).
        # Keep both views; tolerate a bare TwilioTransportConfig for legacy
        # callers / mocks (isinstance is False → use it as its own creds view).
        if isinstance(config, PhoneConfig):
            self._phone = config  # bridge-facing (phone-level settings)
            self._config = config.twilio  # transport-facing (Twilio creds)
        else:
            self._phone = config
            self._config = config
        self._twilio_client = None  # Twilio REST client (lazy init)

        # Rendezvous: call_sid -> Future[(ws, stream_sid, bridge_done)]
        self._pending: dict[str, asyncio.Future] = {}

        # Bidirectional maps: call_id <-> call_sid
        self._call_sid_map: dict[str, str] = {}  # call_id -> call_sid
        self._sid_to_call_id: dict[str, str] = {}  # call_sid -> call_id

        self._accept_timeout = 30.0  # seconds to wait for WebSocket
        self._started = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Initialize Twilio REST client (if credentials are set)."""
        if self._config.account_sid and self._config.auth_token:
            try:
                from twilio.rest import Client

                self._twilio_client = Client(
                    self._config.account_sid,
                    self._config.auth_token,
                )
                log.info("Twilio REST client initialized (phone=%s)", self._config.phone_number)
            except ImportError:
                log.warning("twilio package not installed — REST API calls will fail")
            except Exception as exc:
                log.error("Failed to create Twilio client: %s", exc)
        else:
            log.info("Twilio credentials not set — transport available but REST calls disabled")

        self._started = True

    async def stop(self) -> None:
        """Cancel all pending Futures and clean up."""
        self._started = False

        for _call_sid, fut in list(self._pending.items()):
            if not fut.done():
                fut.cancel()
        self._pending.clear()
        self._call_sid_map.clear()
        self._sid_to_call_id.clear()

    @property
    def is_available(self) -> bool:
        """True if the transport has been started."""
        return self._started

    # ------------------------------------------------------------------
    # Webhook handlers (called by twilio_routes.py)
    # ------------------------------------------------------------------

    async def _handle_voice_webhook(
        self,
        call_sid: str,
        caller_id: str,
        extra: dict,
    ) -> str:
        """Handle the initial voice webhook from Twilio.

        1. Create a Future for the WebSocket rendezvous
        2. Fire on_incoming_call as a background task
        3. Return hold TwiML to keep the caller waiting

        Returns TwiML XML string.
        """
        # Create Future for this call
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._pending[call_sid] = fut

        # Fire incoming-call callback (background — don't block the webhook response)
        if self.on_incoming_call:
            metadata = {**extra, "call_sid": call_sid}
            asyncio.create_task(self.on_incoming_call(self.name, caller_id, metadata))

        # Return TwiML that keeps the caller waiting
        # Play hold music in a loop while CallManager sets up the pipeline
        hold_url = (
            f"{self._config.public_url}/static/hold.wav"
            if getattr(self._config, "public_url", "")
            else "/static/hold.wav"
        )
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            f'<Play loop="0">{hold_url}</Play>'
            "</Response>"
        )

        log.info(
            "Voice webhook: call_sid=%s caller=%s (Future created)",
            call_sid,
            caller_id,
        )
        return twiml

    def _resolve_stream(
        self,
        call_sid: str,
        ws,
        stream_sid: str,
        bridge_done: asyncio.Event,
    ) -> None:
        """Resolve the pending Future for call_sid with WebSocket details.

        Called by the /twilio/stream WebSocket handler after the start event.
        """
        fut = self._pending.pop(call_sid, None)
        if fut is None:
            log.warning("_resolve_stream: no pending Future for call_sid=%s", call_sid)
            return

        if fut.done():
            log.warning("_resolve_stream: Future already done for call_sid=%s", call_sid)
            return

        fut.set_result((ws, stream_sid, bridge_done))
        log.info(
            "Stream resolved: call_sid=%s stream_sid=%s",
            call_sid,
            stream_sid,
        )

    async def _handle_status_callback(self, call_sid: str, status: str) -> None:
        """Handle Twilio status callback (call state changes).

        Cleans up orphaned Futures and fires on_call_ended for completed calls.
        """
        log.info("Status callback: call_sid=%s status=%s", call_sid, status)

        # Cancel orphaned Future on terminal failure states.
        # "completed" can also arrive during dialing if the callee hangs up
        # before the stream connects — cancel the pending future in that case
        # too so _complete_outbound_pipeline unblocks and reports no_answer.
        _cancel_statuses = {"failed", "busy", "no-answer", "canceled"}
        terminal = status in ("completed", "busy", "no-answer", "failed", "canceled")
        if status in _cancel_statuses or (status == "completed" and call_sid in self._pending):
            fut = self._pending.pop(call_sid, None)
            if fut is not None and not fut.done():
                fut.cancel()
                log.info("Cancelled pending Future for %s (status=%s)", call_sid, status)

        # Serialize: status-event → call_ended so operator cards see the
        # no_answer/failed state BEFORE the call_ended that removes them.
        call_id_for_dispatch = self._sid_to_call_id.get(call_sid)
        if terminal:
            # Pop maps now (end_call is effectively in-flight after we schedule below).
            self._sid_to_call_id.pop(call_sid, None)
            if call_id_for_dispatch:
                self._call_sid_map.pop(call_id_for_dispatch, None)

        if call_id_for_dispatch and (self.on_call_status or (terminal and self.on_call_ended)):
            transport_name = self.name
            on_status = self.on_call_status
            on_ended = self.on_call_ended

            async def _dispatch() -> None:
                if on_status:
                    try:
                        await on_status(call_id_for_dispatch, status)
                    except Exception:
                        log.exception("on_call_status raised for %s", call_id_for_dispatch)
                if terminal and on_ended:
                    try:
                        await on_ended(transport_name, call_id_for_dispatch)
                    except Exception:
                        log.exception("on_call_ended raised for %s", call_id_for_dispatch)

            asyncio.create_task(_dispatch())

    # ------------------------------------------------------------------
    # Transport protocol
    # ------------------------------------------------------------------

    async def accept_call(
        self,
        call_id: str,
        resources: CallResources,
        metadata: dict | None = None,
    ) -> CallBridge:
        """Accept an incoming Twilio call.

        1. Redirect the call via REST API to a <Stream> TwiML
        2. Wait for the WebSocket rendezvous (Future)
        3. Create and return a TwilioCallBridge
        """
        metadata = metadata or {}
        call_sid = metadata.get("call_sid")
        if not call_sid:
            raise TransportError("accept_call requires metadata['call_sid']")

        # Redirect call to Media Stream TwiML
        public_url = self._config.public_url
        stream_twiml = _build_stream_twiml(public_url)

        if self._twilio_client:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    functools.partial(
                        self._twilio_client.calls(call_sid).update,
                        twiml=stream_twiml,
                    ),
                )
            except Exception as exc:
                raise TransportError(f"Failed to redirect call {call_sid}: {exc}") from exc

        # Wait for WebSocket rendezvous
        fut = self._pending.get(call_sid)
        if fut is None:
            raise TransportError(f"No pending Future for call_sid={call_sid}")

        try:
            ws, stream_sid, bridge_done = await asyncio.wait_for(
                fut,
                timeout=self._accept_timeout,
            )
        except TimeoutError as err:
            self._pending.pop(call_sid, None)
            raise TransportError(
                f"WebSocket timeout for call_sid={call_sid} (waited {self._accept_timeout}s)"
            ) from err

        # Store bidirectional mapping
        self._call_sid_map[call_id] = call_sid
        self._sid_to_call_id[call_sid] = call_id

        # Create bridge
        bridge = TwilioCallBridge(
            ws=ws,
            stream_sid=stream_sid,
            capture_queue=resources.capture_q,
            playback_queue=resources.playback_q,
            phone_config=self._phone,
            state=resources.state,
            recorder=resources.recorder,
        )
        bridge._bridge_done = bridge_done

        log.info(
            "Call accepted: call_id=%s call_sid=%s stream_sid=%s",
            call_id,
            call_sid,
            stream_sid,
        )
        return bridge

    async def _initiate_twilio_call(self, number: str, public_url: str):
        """Create an outbound call via the Twilio REST API.

        Shared by place_call and place_call_initiate; raises TransportError on
        failure. Returns the Twilio call object (caller reads ``.sid``)."""
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                functools.partial(
                    self._twilio_client.calls.create,
                    to=number,
                    from_=self._config.phone_number,
                    url=f"{public_url}/twilio/voice-outbound",
                    status_callback=f"{public_url}/twilio/status",
                    status_callback_event=["initiated", "ringing", "answered", "completed"],
                ),
            )
        except Exception as exc:
            raise TransportError(f"Failed to create outbound call: {exc}") from exc

    async def place_call_initiate(
        self,
        number: str,
        call_id: str,
        resources: CallResources,
    ) -> tuple[str, asyncio.Future]:
        """Non-blocking variant of place_call.

        Does the Twilio REST `calls.create()` and returns immediately with
        `(call_sid, bridge_future)`. The future resolves to a live
        `TwilioCallBridge` once the Media Streams WebSocket connects, or is
        cancelled if Twilio signals a terminal status before that.
        """
        if not self._twilio_client:
            raise TransportError("Twilio REST client not initialized")

        public_url = self._config.public_url
        twilio_call = await self._initiate_twilio_call(number, public_url)
        loop = asyncio.get_running_loop()

        call_sid = twilio_call.sid

        # From here on, the call exists on Twilio's side. Any failure before
        # we hand control to the background task must cancel it or we leak a
        # live (billed) call with no teardown hook.
        stream_fut, bridge_fut = await self._register_outbound_pending(call_sid, call_id, loop)

        build_task = asyncio.create_task(
            self._await_stream_and_build(call_sid, call_id, resources, loop, stream_fut, bridge_fut)
        )
        build_task.add_done_callback(functools.partial(self._on_build_done, call_sid, bridge_fut))

        log.info(
            "Outbound call placed: call_id=%s call_sid=%s to=%s",
            call_id,
            call_sid,
            number,
        )
        return call_sid, bridge_fut

    async def _register_outbound_pending(
        self, call_sid: str, call_id: str, loop: asyncio.AbstractEventLoop
    ) -> tuple[asyncio.Future, asyncio.Future]:
        """Register the WS-rendezvous Future and the bidirectional maps for an
        outbound call, plus the bridge Future the caller returns. On any failure
        the live (billed) Twilio call is cancelled before re-raising. Verbatim
        relocation of the setup try-block — same statements, same order."""
        try:
            stream_fut = loop.create_future()
            self._pending[call_sid] = stream_fut
            self._call_sid_map[call_id] = call_sid
            self._sid_to_call_id[call_sid] = call_id
            bridge_fut: asyncio.Future = loop.create_future()
        except Exception:
            await self.cancel_pending_call(call_sid)
            raise
        return stream_fut, bridge_fut

    async def _await_stream_and_build(
        self,
        call_sid: str,
        call_id: str,
        resources: CallResources,
        loop: asyncio.AbstractEventLoop,
        stream_fut: asyncio.Future,
        bridge_fut: asyncio.Future,
    ) -> None:
        """Background task: wait for the Media Streams WebSocket rendezvous, then
        build the TwilioCallBridge and resolve ``bridge_fut``; on timeout/cancel/
        error, fail ``bridge_fut`` (and hang up on timeout). Verbatim relocation
        of the former nested coroutine — same statements, same order, same awaits."""
        try:
            ws, stream_sid, bridge_done = await asyncio.wait_for(
                stream_fut,
                timeout=self._accept_timeout,
            )
        except TimeoutError:
            self._pending.pop(call_sid, None)
            if not bridge_fut.done():
                bridge_fut.set_exception(
                    TransportError(
                        f"WebSocket timeout for outbound call_sid={call_sid} "
                        f"(waited {self._accept_timeout}s)"
                    )
                )
            try:
                await loop.run_in_executor(
                    None,
                    functools.partial(
                        self._twilio_client.calls(call_sid).update,
                        status="completed",
                    ),
                )
            except Exception:
                pass
            return
        except asyncio.CancelledError:
            if not bridge_fut.done():
                bridge_fut.set_exception(TransportError("Call cancelled before stream connected"))
            return
        except Exception as exc:
            if not bridge_fut.done():
                bridge_fut.set_exception(exc)
            return

        bridge = TwilioCallBridge(
            ws=ws,
            stream_sid=stream_sid,
            capture_queue=resources.capture_q,
            playback_queue=resources.playback_q,
            phone_config=self._phone,
            state=resources.state,
            recorder=resources.recorder,
        )
        bridge._bridge_done = bridge_done
        log.info(
            "Outbound call connected: call_id=%s stream_sid=%s",
            call_id,
            stream_sid,
        )
        if not bridge_fut.done():
            bridge_fut.set_result(bridge)

    def _on_build_done(self, call_sid: str, bridge_fut: asyncio.Future, task: asyncio.Task) -> None:
        """Done-callback for the background build task: surface a crashed build by
        logging and failing ``bridge_fut``. Verbatim relocation of the former
        nested callback — same statements, same order. ``call_sid``/``bridge_fut``
        are bound via functools.partial so the original closure is preserved."""
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return
        if exc:
            log.error(
                "_await_stream_and_build crashed for call_sid=%s: %s",
                call_sid,
                exc,
                exc_info=exc,
            )
            if not bridge_fut.done():
                bridge_fut.set_exception(exc)

    async def place_call(
        self,
        number: str,
        call_id: str,
        resources: CallResources,
    ) -> CallBridge:
        """Place an outbound call via Twilio.

        1. Create a Future for the WebSocket rendezvous
        2. Initiate the call via REST API
        3. Wait for WebSocket connection
        4. Create and return a TwilioCallBridge
        """
        if not self._twilio_client:
            raise TransportError("Twilio REST client not initialized")

        public_url = self._config.public_url

        # Create call via REST API.
        # NOTE: Future is created immediately after we get call_sid.
        # Since asyncio is single-threaded, lines after run_in_executor
        # execute before any callback can fire on the same loop iteration.
        twilio_call = await self._initiate_twilio_call(number, public_url)
        loop = asyncio.get_running_loop()

        call_sid = twilio_call.sid
        # Register Future + mappings atomically (no await between these)
        fut = loop.create_future()
        self._pending[call_sid] = fut
        self._call_sid_map[call_id] = call_sid
        self._sid_to_call_id[call_sid] = call_id

        log.info(
            "Outbound call placed: call_id=%s call_sid=%s to=%s",
            call_id,
            call_sid,
            number,
        )

        # Wait for WebSocket rendezvous
        try:
            ws, stream_sid, bridge_done = await asyncio.wait_for(
                fut,
                timeout=self._accept_timeout,
            )
        except TimeoutError as err:
            self._pending.pop(call_sid, None)
            self._call_sid_map.pop(call_id, None)
            self._sid_to_call_id.pop(call_sid, None)
            # Try to cancel the call
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    functools.partial(
                        self._twilio_client.calls(call_sid).update,
                        status="completed",
                    ),
                )
            except Exception:
                pass
            raise TransportError(
                f"WebSocket timeout for outbound call_sid={call_sid} "
                f"(waited {self._accept_timeout}s)"
            ) from err

        # Create bridge
        bridge = TwilioCallBridge(
            ws=ws,
            stream_sid=stream_sid,
            capture_queue=resources.capture_q,
            playback_queue=resources.playback_q,
            phone_config=self._phone,
            state=resources.state,
            recorder=resources.recorder,
        )
        bridge._bridge_done = bridge_done

        log.info(
            "Outbound call connected: call_id=%s stream_sid=%s",
            call_id,
            stream_sid,
        )
        return bridge

    async def cancel_pending_call(self, call_sid: str) -> None:
        """Hang up a call that was never admitted (no call_id mapping exists)."""
        if not self._twilio_client or not call_sid:
            return
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                functools.partial(self._twilio_client.calls(call_sid).update, status="completed"),
            )
        except Exception as e:
            log.debug("Failed to cancel pending call %s: %s", call_sid, e)

    async def send_dtmf(self, call_id: str, digits: str) -> bool:
        """Send DTMF digits via improved in-band audio tones.

        Generates loud, long DTMF tones with silence padding for reliable
        detection by IVR systems after mulaw encoding. This approach avoids
        the complexity of Twilio TwiML updates which kill the media stream.
        """
        call_sid = self._call_sid_map.get(call_id)
        if not call_sid:
            log.warning("send_dtmf: no call_sid for call_id=%s", call_id)
            return False
        log.info("Sending DTMF via in-band audio: call_id=%s digits=%s", call_id, digits)
        # Delegate to in-band — the orchestrator handles this
        return False  # return False = orchestrator uses in-band fallback

    async def hang_up(self, call_id: str) -> None:
        """End a call via the Twilio REST API."""
        call_sid = self._call_sid_map.pop(call_id, None)
        self._sid_to_call_id.pop(call_sid, None) if call_sid else None

        if not call_sid:
            log.debug("hang_up: no call_sid for call_id=%s", call_id)
            return

        if self._twilio_client:
            try:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    functools.partial(
                        self._twilio_client.calls(call_sid).update,
                        status="completed",
                    ),
                )
                log.info("Call hung up: call_id=%s call_sid=%s", call_id, call_sid)
            except Exception as exc:
                log.warning("Failed to hang up call_sid=%s: %s", call_sid, exc)


def _strip_scheme(url: str) -> str:
    """Remove http:// or https:// from a URL for WebSocket construction."""
    for prefix in ("https://", "http://"):
        if url.startswith(prefix):
            return url[len(prefix) :]
    return url


def _build_stream_twiml(public_url: str) -> str:
    """Build the <Connect><Stream> TwiML that points Twilio at our Media
    Streams WebSocket. Used for both inbound redirect and outbound answer."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        "<Connect>"
        f'<Stream url="wss://{_strip_scheme(public_url)}/twilio/stream" />'
        "</Connect>"
        "</Response>"
    )


# Self-register with the transport registry
from src.telephony.transports import register_transport  # noqa: E402

register_transport("twilio", lambda phone_config: TwilioTransport(phone_config))
