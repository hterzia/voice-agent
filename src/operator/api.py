"""Operator console API — FastAPI router factory.

Builds a router that exposes call listing, per-call controls, and live
operator WebSockets. The router is parameterized by a CallRegistry
implementation (today: CallManager).
"""

from __future__ import annotations

import asyncio
import base64
import functools
import inspect
import logging
from pathlib import Path

import numpy as np
from fastapi import APIRouter, WebSocket
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

from src.audio.codec import float32_to_int16, int16_to_float32
from src.operator.protocols import CallRegistry

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"


# ----------------------------------------------------------------------
# Operator REST request bodies.
#
# Every field has a default so an empty ``{}`` body yields the same values
# the old ``request.get(..., default)`` reads produced. Unknown fields are
# ignored (Pydantic's default — no ``extra="forbid"``), matching the prior
# untyped-dict behaviour.
# ----------------------------------------------------------------------


class WhisperRequest(BaseModel):
    text: str = ""


class InjectRequest(BaseModel):
    text: str = ""


class SteerRequest(BaseModel):
    text: str = ""
    mode: str = "add"


class HandbackRequest(BaseModel):
    context: str = ""


async def _append_operator_transcript(call, text: str) -> None:
    """Broadcast an operator-authored transcript entry to live WS clients."""
    entry = {"role": "operator", "text": text}
    call.transcript.append(entry)
    msg = {"type": "transcript", "role": "operator", "text": text}
    dead = set()
    for c in list(call.operator_ws_clients):
        try:
            await c.send_json(msg)
        except Exception:
            log.debug("Dropping dead operator WS client", exc_info=True)
            dead.add(c)
    call.operator_ws_clients -= dead


async def _send_call_snapshot(ws: WebSocket, call) -> None:
    """Send the initial per-call state: call_info, agent state, transcript."""
    system_prompt = None
    if call.conversation:
        system_prompt = getattr(call.conversation, "_system_prompt", None)
    await ws.send_json(
        {
            "type": "call_info",
            "call_id": call.call_id,
            "direction": call.direction.value,
            "remote_number": call.remote_number,
            "active": True,
            "duration": int(call.duration_s),
            "system_prompt": system_prompt,
        }
    )

    # Current agent state
    if call.state:
        state_val = call.state.state
        await ws.send_json(
            {
                "type": "state",
                "value": state_val.value if hasattr(state_val, "value") else str(state_val),
            }
        )

    # Send existing transcript
    for entry in call.transcript:
        await ws.send_json(
            {
                "type": "transcript",
                "role": entry["role"],
                "text": entry["text"],
            }
        )


async def _operator_audio_sender(ws: WebSocket, monitor_q: asyncio.Queue | None) -> None:
    """Forward bridge monitor frames to the operator WS as binary audio.

    Frame format: a single ``type_byte`` followed by int16 PCM bytes.
    """
    while True:
        if monitor_q is None:
            await asyncio.sleep(0.1)
            continue
        try:
            type_byte, pcm = await asyncio.wait_for(
                monitor_q.get(),
                timeout=0.1,
            )
        except TimeoutError:
            continue
        pcm_int16 = float32_to_int16(pcm)
        await ws.send_bytes(bytes([type_byte]) + pcm_int16.tobytes())


async def _handle_operator_command(ws: WebSocket, call, data: dict) -> None:
    """Dispatch a single JSON operator command for a per-call WS channel."""
    cmd = data.get("cmd")

    if cmd == "takeover":
        await call.takeover()
        await ws.send_json({"type": "state", "value": "operator"})

    elif cmd == "handback":
        context = data.get("context", "")
        await call.handback(context)
        await ws.send_json({"type": "state", "value": "listening"})

    elif cmd == "audio":
        audio_b64 = data.get("audio", "")
        if audio_b64 and call.resources:
            pcm_bytes = base64.b64decode(audio_b64)
            pcm_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
            pcm_f32 = int16_to_float32(pcm_int16)
            await call.resources.playback_q.async_q.put(pcm_f32)

    elif cmd == "whisper":
        text = data.get("text", "")
        await call.whisper(text)
        await ws.send_json({"type": "ack", "cmd": "whisper"})
        await _append_operator_transcript(call, f"[Whisper] {text}")

    elif cmd == "inject":
        text = data.get("text", "")
        await ws.send_json({"type": "ack", "cmd": "inject"})
        await _append_operator_transcript(call, f"[Inject] {text}")
        asyncio.create_task(call.inject(text))

    elif cmd == "steer":
        text = data.get("text", "")
        mode = data.get("mode", "add")
        await call.steer(text, mode=mode)
        await ws.send_json({"type": "ack", "cmd": "steer"})
        await _append_operator_transcript(call, f"[Steer {mode}] {text}")

    elif cmd == "steer_remove":
        idx = data.get("index", 0)
        await call.steer_remove(idx)
        await ws.send_json({"type": "ack", "cmd": "steer_remove"})

    elif cmd == "steer_clear":
        await call.steer_clear()
        await ws.send_json({"type": "ack", "cmd": "steer_clear"})


async def _run_operator_ws_for_call(registry: CallRegistry, ws: WebSocket, call_id: str) -> None:
    """Per-call operator WebSocket: snapshot, audio forwarding, command loop."""
    call = registry.get_call(call_id)
    if call is None:
        await ws.accept()
        await ws.close(code=4004, reason="call_not_found")
        return

    await ws.accept()
    log.info("Operator WS connected for call %s", call_id)

    monitor_q: asyncio.Queue | None = None
    send_task: asyncio.Task | None = None

    try:
        call.operator_ws_clients.add(ws)

        await _send_call_snapshot(ws, call)

        # Subscribe to bridge audio monitor
        if call.bridge:
            monitor_q = await call.bridge.subscribe_monitor()

        send_task = asyncio.create_task(_operator_audio_sender(ws, monitor_q))

        # Receive loop: handle operator commands
        while True:
            data = await ws.receive_json()
            await _handle_operator_command(ws, call, data)

    except WebSocketDisconnect:
        log.info("Operator WS disconnected for call %s", call_id)
    except Exception as e:
        log.warning("Operator WS error for call %s: %s", call_id, e)
    finally:
        call.operator_ws_clients.discard(ws)
        if send_task and not send_task.done():
            send_task.cancel()
            try:
                await send_task
            except asyncio.CancelledError:
                pass
        if monitor_q and call.bridge:
            await call.bridge.unsubscribe_monitor(monitor_q)


async def _run_operator_ws_compat(registry: CallRegistry, ws: WebSocket) -> None:
    """Back-compat /ws/operator: bind to the first active call, else close."""
    first_id = registry.first_call_id()
    if first_id is not None:
        await _run_operator_ws_for_call(registry, ws, first_id)
    else:
        await ws.accept()
        await ws.close(code=4004, reason="no_active_calls")


async def _run_calls_ws(registry: CallRegistry, ws: WebSocket) -> None:
    """Global /ws/calls channel: snapshot then keep-open for list updates."""
    await ws.accept()
    broadcaster = registry.get_list_broadcaster()
    broadcaster.add(ws)
    try:
        subscriber_count = len(broadcaster._ws)  # type: ignore[attr-defined]
    except Exception:
        subscriber_count = -1
    log.info("/ws/calls connected (subscribers=%d)", subscriber_count)
    try:
        await ws.send_json(
            {
                "type": "snapshot",
                "calls": registry.list_calls(),
            }
        )
        while True:
            # No inbound messages expected; keep the socket open.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.warning("/ws/calls error: %s", e)
    finally:
        broadcaster.discard(ws)
        try:
            remaining = len(broadcaster._ws)  # type: ignore[attr-defined]
        except Exception:
            remaining = -1
        log.info("/ws/calls disconnected (subscribers=%d)", remaining)


def _with_first_call(registry: CallRegistry):
    """Decorator for "act on the first active call" REST handlers.

    Resolves the first active call_id and, if none exists, short-circuits with
    the canonical 404 ``{"error": "no_active_call"}`` (a fresh JSONResponse per
    call). Otherwise invokes the wrapped coroutine with the resolved call_id as
    its first argument; the handler keeps its own action body and
    transcript-append ordering.

    The decorated coroutine is written as ``fn(call_id, <route params>)``; the
    wrapper re-exposes the original signature *without* ``call_id`` so FastAPI
    body/query parsing for the route is unchanged.
    """

    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            call_id = registry.first_call_id()
            if call_id is None:
                return JSONResponse(status_code=404, content={"error": "no_active_call"})
            return await fn(call_id, *args, **kwargs)

        # Drop the leading ``call_id`` parameter so FastAPI sees only the
        # route-facing params (e.g. ``request: dict``) it must parse. Strip it
        # from both the signature and the copied annotations so FastAPI never
        # treats ``call_id`` as a request param.
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())[1:]
        wrapper.__signature__ = sig.replace(parameters=params)
        wrapper.__annotations__ = {
            k: v for k, v in wrapper.__annotations__.items() if k != "call_id"
        }
        return wrapper

    return decorator


async def _list_calls(registry: CallRegistry):
    return registry.list_calls()


async def _get_call(registry: CallRegistry, call_id: str):
    call = registry.get_call(call_id)
    if call is None:
        return JSONResponse(status_code=404, content={"error": "call_not_found"})
    return call.summary()


async def _hangup_call(registry: CallRegistry, call_id: str):
    await registry.hangup(call_id)
    return {"status": "hung_up", "call_id": call_id}


async def _operator_takeover(registry: CallRegistry, call_id: str):
    await registry.takeover(call_id)
    return {"status": "operator"}


async def _operator_handback(registry: CallRegistry, call_id: str, request: HandbackRequest | None):
    context = request.context if request else ""
    await registry.handback(call_id, context=context)
    return {"status": "listening"}


async def _operator_whisper(registry: CallRegistry, call_id: str, request: WhisperRequest):
    text = request.text
    await registry.whisper(call_id, text)
    call = registry.get_call(call_id)
    if call is not None:
        await _append_operator_transcript(call, f"[Whisper] {text}")
    return {"status": "ok"}


async def _operator_inject(registry: CallRegistry, call_id: str, request: InjectRequest):
    text = request.text
    call = registry.get_call(call_id)
    if call is not None:
        await _append_operator_transcript(call, f"[Inject] {text}")
    await registry.inject(call_id, text)
    return {"status": "ok"}


async def _operator_steer(registry: CallRegistry, call_id: str, request: SteerRequest):
    text = request.text
    mode = request.mode
    await registry.steer(call_id, text, mode=mode)
    call = registry.get_call(call_id)
    if call is not None:
        await _append_operator_transcript(call, f"[Steer {mode}] {text}")
    return {"status": "ok"}


def _mount_operator_static(router: APIRouter) -> None:
    """Mount the operator static assets at /static if the directory exists."""
    if STATIC.is_dir():
        router.mount("/static", StaticFiles(directory=str(STATIC)), name="operator-static")


def build_router(registry: CallRegistry) -> APIRouter:
    """Build the operator console router against a CallRegistry."""
    router = APIRouter()

    # ------------------------------------------------------------------
    # GET /calls — list all active calls
    # ------------------------------------------------------------------

    @router.get("/calls")
    async def list_calls():
        return await _list_calls(registry)

    # ------------------------------------------------------------------
    # GET /call/{call_id} — call details
    # ------------------------------------------------------------------

    @router.get("/call/{call_id}")
    async def get_call(call_id: str):
        return await _get_call(registry, call_id)

    # ------------------------------------------------------------------
    # POST /call/{call_id}/hangup — end a specific call
    # ------------------------------------------------------------------

    @router.post("/call/{call_id}/hangup")
    async def hangup_call(call_id: str):
        return await _hangup_call(registry, call_id)

    # ------------------------------------------------------------------
    # Operator WebSocket — scoped to a specific call
    # ------------------------------------------------------------------

    async def _operator_ws_for_call(ws: WebSocket, call_id: str):
        await _run_operator_ws_for_call(registry, ws, call_id)

    _operator_ws_for_call.__annotations__["ws"] = WebSocket
    _operator_ws_for_call.__annotations__["call_id"] = str
    router.websocket("/ws/operator/{call_id}")(_operator_ws_for_call)

    # Backward compat: /ws/operator (no call_id) connects to first active call
    async def _operator_ws_compat(ws: WebSocket):
        await _run_operator_ws_compat(registry, ws)

    _operator_ws_compat.__annotations__["ws"] = WebSocket
    router.websocket("/ws/operator")(_operator_ws_compat)

    # ------------------------------------------------------------------
    # /ws/calls — global list broadcaster (call_added, state, call_ended)
    # ------------------------------------------------------------------

    async def _calls_ws(ws: WebSocket):
        await _run_calls_ws(registry, ws)

    _calls_ws.__annotations__["ws"] = WebSocket
    router.websocket("/ws/calls")(_calls_ws)

    # ------------------------------------------------------------------
    # Operator REST endpoints — act on the first active call
    # ------------------------------------------------------------------

    on_first_call = _with_first_call(registry)

    @router.post("/operator/takeover")
    @on_first_call
    async def operator_takeover(call_id: str):
        return await _operator_takeover(registry, call_id)

    @router.post("/operator/handback")
    @on_first_call
    async def operator_handback(call_id: str, request: HandbackRequest | None = None):
        return await _operator_handback(registry, call_id, request)

    @router.post("/operator/whisper")
    @on_first_call
    async def operator_whisper(call_id: str, request: WhisperRequest):
        return await _operator_whisper(registry, call_id, request)

    @router.post("/operator/inject")
    @on_first_call
    async def operator_inject(call_id: str, request: InjectRequest):
        return await _operator_inject(registry, call_id, request)

    @router.post("/operator/steer")
    @on_first_call
    async def operator_steer(call_id: str, request: SteerRequest):
        return await _operator_steer(registry, call_id, request)

    # ------------------------------------------------------------------
    # HTML pages
    # ------------------------------------------------------------------

    @router.get("/")
    async def root_redirect():
        return RedirectResponse("/center")

    @router.get("/center")
    async def center_page():
        return FileResponse(STATIC / "recordings.html")

    @router.get("/live/{call_id}")
    async def live_call_page(call_id: str):
        return FileResponse(STATIC / "operator.html")

    # ------------------------------------------------------------------
    # Static files (operator assets)
    # ------------------------------------------------------------------

    _mount_operator_static(router)

    return router
