"""Characterization tests pinning the operator console API surface.

These tests permanently pin the operator API contract: request paths,
response shapes, WebSocket envelope keys, and status-code semantics.
Routes live in src/operator/api.py via build_router(registry) following
the Task 5.2 extraction.

Intentionally loose where behaviour is implementation-specific
(e.g. 400 vs 404 for unknown call_id) — we pin "does not 5xx" rather than
a specific error code so future refactors remain free to keep current
semantics without the tests flagging cosmetic differences.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi.testclient import TestClient


def _make_phone_config():
    # Mirror tests/test_call_manager.py::_make_config.
    cfg = MagicMock()
    cfg.max_concurrent_calls = 2
    cfg.default_outbound_transport = "mock"
    cfg.recording_enabled = False
    cfg.recording_dir = "/tmp/test-recordings"
    cfg.max_call_duration_s = 900
    cfg.idle_timeout_s = 60
    cfg.loop_detection_window = 6
    return cfg


@pytest.fixture
def app():
    from src.telephony.api import create_call_manager_api
    from src.telephony.call_manager import CallManager

    phone_cfg = _make_phone_config()
    mgr = CallManager(phone_cfg, app_config=None)  # test mode — no provider wiring
    return create_call_manager_api(mgr)


@pytest.fixture
def client(app):
    return TestClient(app)


# ---------------------------------------------------------------------------
# GET /calls — list active calls
# ---------------------------------------------------------------------------


def test_get_calls_returns_list(client):
    r = client.get("/calls")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


# ---------------------------------------------------------------------------
# GET /call/{call_id} — single call status
# ---------------------------------------------------------------------------


def test_get_call_unknown_behavior(client):
    # Current impl returns 404 with {"error": "call_not_found"}. Relaxed
    # to 200-or-404 so the extraction keeps either semantic.
    r = client.get("/call/nonexistent")
    assert r.status_code in (200, 404)


# ---------------------------------------------------------------------------
# POST /operator/* — all "act on current call" endpoints
# ---------------------------------------------------------------------------
#
# Current impl ignores any call_id in the body and operates on the first
# active call; with no active calls it returns 404. After extraction these
# may accept a call_id param or keep the implicit-first-call behaviour — we
# only pin "does not 5xx" so the extraction has freedom.


def test_operator_takeover_unknown_call_no_5xx(client):
    r = client.post("/operator/takeover", json={"call_id": "nonexistent"})
    assert r.status_code < 500


def test_operator_handback_unknown_call_no_5xx(client):
    r = client.post("/operator/handback", json={"call_id": "nonexistent"})
    assert r.status_code < 500


def test_operator_whisper_unknown_call_no_5xx(client):
    r = client.post(
        "/operator/whisper",
        json={"call_id": "nonexistent", "text": "hi"},
    )
    assert r.status_code < 500


def test_operator_inject_unknown_call_no_5xx(client):
    r = client.post(
        "/operator/inject",
        json={"call_id": "nonexistent", "text": "hi"},
    )
    assert r.status_code < 500


def test_operator_steer_unknown_call_no_5xx(client):
    r = client.post(
        "/operator/steer",
        json={"call_id": "nonexistent", "text": "hi"},
    )
    assert r.status_code < 500


# ---------------------------------------------------------------------------
# GET /health — liveness
# ---------------------------------------------------------------------------


def test_health_returns_200(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert isinstance(r.json(), dict)


# ---------------------------------------------------------------------------
# Static HTML routes
# ---------------------------------------------------------------------------


def test_root_serves_html(client):
    # `/` currently 307-redirects to `/center`; TestClient follows by default.
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")


def test_center_serves_html(client):
    r = client.get("/center")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")


def test_live_call_page_serves_html(client):
    r = client.get("/live/any-call-id")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")


# ---------------------------------------------------------------------------
# WebSocket /ws/calls — global call-list broadcaster initial snapshot
# ---------------------------------------------------------------------------


def test_ws_calls_sends_initial_snapshot(client):
    with client.websocket_connect("/ws/calls") as ws:
        msg = ws.receive_json()
        # Pin structured envelope arrival, not exact schema.
        assert isinstance(msg, dict)
        assert len(msg) > 0
        # Current envelope uses a "type" key — extraction must preserve this.
        assert "type" in msg


# ---------------------------------------------------------------------------
# WebSocket /ws/operator/{call_id} — unknown call rejected (not a crash)
# ---------------------------------------------------------------------------


def test_ws_operator_unknown_call_closes_cleanly(client):
    from starlette.websockets import WebSocketDisconnect

    # Server currently accepts, then closes with a 4xxx application code.
    # Pin "closes cleanly via WebSocketDisconnect" rather than an exact code —
    # extraction is free to pick any application-level close code.
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/operator/nonexistent") as ws:
            ws.receive_json()
