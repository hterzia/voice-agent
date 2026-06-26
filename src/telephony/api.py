"""Phone gateway REST API.

``create_call_manager_api(cm)`` — multi-call API bound to CallManager.
Non-operator endpoints (health, place-call, legacy single-call getters,
voices, reload-prompts, recordings) live here; the operator console
(call listing, /ws/calls, /ws/operator*, per-call hangup, /operator/*,
/, /center, /live/{id}, /static) is delegated to src.operator.api.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.telephony.protocols import ResourceError, TransportError

if TYPE_CHECKING:
    from src.telephony.call_manager import CallManager

log = logging.getLogger(__name__)


class PlaceCallRequest(BaseModel):
    number: str
    transport: str | None = None
    goal: str | None = None
    context: str | None = None
    voice: str | None = None
    no_hangup: bool = False


async def _place_call(call_manager: CallManager, req: PlaceCallRequest):
    metadata = {}
    if req.goal:
        metadata["goal"] = req.goal
    if req.context:
        metadata["context"] = req.context
    if req.voice:
        metadata["voice"] = req.voice
    if req.no_hangup:
        metadata["no_hangup"] = req.no_hangup
    try:
        call_id = await call_manager.place_call(
            number=req.number,
            transport_name=req.transport,
            metadata=metadata,
        )
    except ResourceError as exc:
        return JSONResponse(
            status_code=409,
            content={"error": str(exc)},
        )
    except TransportError as exc:
        # E.g. invalid number, Twilio REST validation failure. Return a
        # structured error so the UI can show a banner and skip the
        # optimistic card insertion.
        return JSONResponse(
            status_code=400,
            content={"error": str(exc)},
        )
    return {"status": "placing_call", "call_id": call_id, "number": req.number}


async def _hangup_first(call_manager: CallManager):
    calls = call_manager._calls
    if calls:
        call_id = next(iter(calls))
        await call_manager.end_call(call_id)
        return {"status": "hung_up", "call_id": call_id}
    return {"status": "no_active_call"}


async def _call_status_compat(call_manager: CallManager):
    calls = call_manager._calls
    if not calls:
        return {
            "direction": "none",
            "call_id": None,
            "caller_id": None,
            "call_start_epoch": None,
            "duration_seconds": 0,
            "turn_count": 0,
            "agent_state": "idle",
        }
    call = next(iter(calls.values()))
    turn_count = sum(1 for t in call.transcript if t.get("role") == "user")
    return {
        "direction": call.direction.value,
        "call_id": call.call_id,
        "caller_id": call.remote_number,
        "call_start_epoch": call.start_time,
        "duration_seconds": int(call.duration_s),
        "turn_count": turn_count,
        "agent_state": call.state.state.value if call.state else "idle",
    }


async def _call_result_compat(call_manager: CallManager):
    result = getattr(call_manager, "_last_result", None)
    if result is None:
        return {"result": None}
    return result


async def _call_recording_compat(call_manager: CallManager):
    result = getattr(call_manager, "_last_result", None)
    if result and "recording" in result:
        return result["recording"]
    return {"recording": None}


async def _reload_prompts():
    import importlib
    import sys

    # Reload prompts module and anything that imports from it
    for mod_name in list(sys.modules):
        if "prompts" in mod_name and "telephony" in mod_name:
            importlib.reload(sys.modules[mod_name])
    import src.telephony.prompts as prompts_mod

    return {
        "status": "reloaded",
        "outbound_preview": prompts_mod.OUTBOUND_PROMPT_TEMPLATE[:200],
    }


async def _get_voices():
    from src.config import LORA_VOICES, STOCK_VOICES

    return {"voices": sorted(LORA_VOICES) + STOCK_VOICES}


async def _debug_metrics():
    from src.diagnostics import get_metrics_sink

    return JSONResponse(get_metrics_sink().recent())


async def _debug_metrics_summary():
    from src.diagnostics import get_metrics_sink

    return JSONResponse(get_metrics_sink().summary())


async def _debug_infra():
    from src.diagnostics.infra_metrics import get_infra_collector

    collector = get_infra_collector()
    return JSONResponse(collector.recent() if collector is not None else [])


async def _health(call_manager: CallManager):
    transports = {}
    for name, t in call_manager._transports.items():
        transports[name] = "available" if t.is_available else "unavailable"
    return {
        "gateway": "ok",
        "active_calls": len(call_manager._calls),
        "transports": transports,
    }


def create_call_manager_api(call_manager: CallManager):
    """Build a FastAPI app for the multi-call phone system.

    Parameters
    ----------
    call_manager:
        The CallManager that owns all active calls and transports.

    Returns
    -------
    FastAPI
        Configured application with REST + per-call operator WebSocket.
    """
    from fastapi import Depends, FastAPI
    from fastapi.staticfiles import StaticFiles

    from src.common.debug_auth import debug_guard

    app = FastAPI(title="Phone Gateway (multi-call)")
    static_dir = Path(__file__).parent / "static"

    # ------------------------------------------------------------------
    # POST /call — place an outbound call
    # ------------------------------------------------------------------

    async def place_call(req: PlaceCallRequest):
        return await _place_call(call_manager, req)

    place_call.__annotations__["req"] = PlaceCallRequest
    app.post("/call")(place_call)

    # ------------------------------------------------------------------
    # POST /hangup — backward compat: end the first active call
    # ------------------------------------------------------------------

    @app.post("/hangup")
    async def hangup_first():
        return await _hangup_first(call_manager)

    # ------------------------------------------------------------------
    # GET /call/status — backward compat: status of first active call
    # ------------------------------------------------------------------

    @app.get("/call/status")
    async def call_status_compat():
        return await _call_status_compat(call_manager)

    # ------------------------------------------------------------------
    # GET /call/result — backward compat: result of last call
    # ------------------------------------------------------------------

    @app.get("/call/result")
    async def call_result_compat():
        return await _call_result_compat(call_manager)

    # ------------------------------------------------------------------
    # GET /call/recording — backward compat
    # ------------------------------------------------------------------

    @app.get("/call/recording")
    async def call_recording_compat():
        return await _call_recording_compat(call_manager)

    # ------------------------------------------------------------------
    # POST /reload-prompts — hot-reload prompt templates without restart
    # ------------------------------------------------------------------

    @app.post("/reload-prompts")
    async def reload_prompts():
        return await _reload_prompts()

    # ------------------------------------------------------------------
    # Voices
    # ------------------------------------------------------------------

    @app.get("/api/voices")
    async def get_voices():
        return await _get_voices()

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # GET /debug/metrics — read-only recent per-turn metrics
    # ------------------------------------------------------------------

    @app.get("/debug/metrics", dependencies=[Depends(debug_guard)])
    async def debug_metrics():
        """Read-only: recent per-turn metrics (ring buffer, newest last)."""
        return await _debug_metrics()

    @app.get("/debug/metrics/summary", dependencies=[Depends(debug_guard)])
    async def debug_metrics_summary():
        """Read-only: aggregate stats over the per-turn metrics ring buffer."""
        return await _debug_metrics_summary()

    @app.get("/debug/infra", dependencies=[Depends(debug_guard)])
    async def debug_infra():
        """Read-only: recent infra metrics snapshots (ring buffer, newest last)."""
        return await _debug_infra()

    @app.get("/health")
    async def health():
        return await _health(call_manager)

    # ------------------------------------------------------------------
    # Recordings API
    # ------------------------------------------------------------------

    from src.recordings_api import create_recordings_router

    app.include_router(create_recordings_router(call_manager._phone_config.recording_dir))

    # ------------------------------------------------------------------
    # Operator console router (call listing, /ws/calls, /ws/operator*,
    # /operator/*, /, /center, /live/{id}, /static — all mounted on this
    # app so the phone-gateway continues to serve every URL on :8090.)
    # ------------------------------------------------------------------

    from src.operator.api import build_router as build_operator_router

    app.include_router(build_operator_router(call_manager))

    # ------------------------------------------------------------------
    # Telephony-owned static assets (hold.wav for Twilio hold music).
    # Mounted at /static so the existing Twilio TwiML URL (/static/hold.wav)
    # continues to resolve. The operator router declares its own /static
    # mount too, but FastAPI's include_router drops starlette Mount nodes,
    # so this one is the effective /static handler.
    # ------------------------------------------------------------------

    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="telephony-static")

    return app
