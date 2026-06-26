import logging
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from src.common.debug_auth import debug_guard
from src.web.api import create_api_router
from src.web.events import WebEventBroadcaster
from src.web.rtc import WebRTCAudioHandler

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


class RTCOffer(BaseModel):
    sdp: str
    type: str


def create_app(
    rtc_handler: WebRTCAudioHandler,
    broadcaster: WebEventBroadcaster,
    model_ports: dict[str, int] | None = None,
    model_config: dict | None = None,
    orchestrator=None,
    config=None,
) -> FastAPI:
    app = FastAPI(title="Voice Agent")
    app.state.orchestrator = orchestrator
    _model_ports = model_ports or {}

    if model_config:
        app.include_router(
            create_api_router(model_config, orchestrator=orchestrator, config=config)
        )

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text())

    @app.post("/rtc/offer")
    async def rtc_offer(offer: RTCOffer):
        answer = await rtc_handler.handle_offer(offer.sdp, offer.type)
        return JSONResponse(answer)

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await broadcaster.connect(ws)
        try:
            while True:
                await ws.receive_text()  # Keep alive
        except WebSocketDisconnect:
            broadcaster.disconnect(ws)

    @app.get("/debug/metrics", dependencies=[Depends(debug_guard)])
    async def debug_metrics():
        """Read-only: recent per-turn metrics (ring buffer, newest last)."""
        from src.diagnostics import get_metrics_sink

        return JSONResponse(get_metrics_sink().recent())

    @app.get("/debug/metrics/summary", dependencies=[Depends(debug_guard)])
    async def debug_metrics_summary():
        """Read-only: aggregate stats over the per-turn metrics ring buffer."""
        from src.diagnostics import get_metrics_sink

        return JSONResponse(get_metrics_sink().summary())

    @app.get("/debug/infra", dependencies=[Depends(debug_guard)])
    async def debug_infra():
        """Read-only: recent infra metrics snapshots (ring buffer, newest last)."""
        from src.diagnostics.infra_metrics import get_infra_collector

        collector = get_infra_collector()
        return JSONResponse(collector.recent() if collector is not None else [])

    @app.get("/health")
    async def health():
        status = {"server": True}
        async with httpx.AsyncClient(timeout=3) as client:
            for name, url in _model_ports.items():
                try:
                    r = await client.get(f"{url}/health")
                    status[name] = r.status_code == 200
                except Exception:
                    status[name] = False
        return status

    return app
