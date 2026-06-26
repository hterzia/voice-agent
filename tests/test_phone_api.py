"""Tests for multi-call phone API endpoints."""

from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("fastapi", reason="requires the 'phone' extra")
from fastapi.testclient import TestClient


def _make_mock_call_manager():
    cm = MagicMock()
    cm.list_calls = MagicMock(return_value=[])
    cm.get_call = MagicMock(return_value=None)
    cm.first_call_id = MagicMock(return_value=None)
    cm.place_call = AsyncMock(return_value="call-001")
    cm.end_call = AsyncMock()
    cm.hangup = AsyncMock(return_value=True)
    cm._transports = {"adb": MagicMock(is_available=True)}
    cm._calls = {}
    cm._phone_config = MagicMock(recording_dir="recordings")
    return cm


def _make_app(cm):
    from src.telephony.api import create_call_manager_api

    return create_call_manager_api(cm)


# ------------------------------------------------------------------
# GET /calls
# ------------------------------------------------------------------


def test_get_calls_empty():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/calls")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_calls_with_active():
    cm = _make_mock_call_manager()
    cm.list_calls.return_value = [
        {
            "call_id": "c1",
            "transport": "twilio",
            "direction": "inbound",
            "remote_number": "+15551234567",
            "duration_s": 30,
            "agent_state": "listening",
            "turn_count": 2,
        }
    ]
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/calls")
    assert resp.status_code == 200
    assert len(resp.json()) == 1
    assert resp.json()[0]["call_id"] == "c1"


# ------------------------------------------------------------------
# POST /call
# ------------------------------------------------------------------


def test_post_call_with_transport():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call", json={"number": "+15559876543", "transport": "twilio"})
    assert resp.status_code == 200
    cm.place_call.assert_called_once()


def test_post_call_default_transport():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call", json={"number": "+15559876543"})
    assert resp.status_code == 200
    assert resp.json()["call_id"] == "call-001"


def test_post_call_with_goal():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call", json={"number": "+15559876543", "goal": "Schedule appointment"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "placing_call"


def test_post_call_at_capacity():
    from src.telephony.protocols import ResourceError

    cm = _make_mock_call_manager()
    cm.place_call = AsyncMock(side_effect=ResourceError("At capacity (4/4)"))
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call", json={"number": "+15559876543"})
    assert resp.status_code == 409
    assert "capacity" in resp.json()["error"].lower()


# ------------------------------------------------------------------
# POST /call/{call_id}/hangup
# ------------------------------------------------------------------


def test_hangup_specific_call():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.post("/call/call-001/hangup")
    assert resp.status_code == 200
    # Router delegates to the CallRegistry.hangup adapter (which itself
    # delegates to CallManager.end_call).
    cm.hangup.assert_called_once_with("call-001")


# ------------------------------------------------------------------
# GET /call/{call_id}
# ------------------------------------------------------------------


def test_get_call_found():
    cm = _make_mock_call_manager()
    mock_call = MagicMock()
    mock_call.summary.return_value = {
        "call_id": "c1",
        "transport": "adb",
        "direction": "outbound",
        "remote_number": "+15551234567",
        "duration_s": 10,
        "agent_state": "listening",
        "turn_count": 1,
    }
    cm.get_call.return_value = mock_call
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/call/c1")
    assert resp.status_code == 200
    assert resp.json()["call_id"] == "c1"


def test_get_call_not_found():
    cm = _make_mock_call_manager()
    cm.get_call.return_value = None
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/call/nonexistent")
    assert resp.status_code == 404


# ------------------------------------------------------------------
# GET /health
# ------------------------------------------------------------------


def test_health_includes_call_count():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "active_calls" in data
    assert data["active_calls"] == 0


def test_health_with_active_calls():
    cm = _make_mock_call_manager()
    cm._calls = {"c1": MagicMock(), "c2": MagicMock()}
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/health")
    data = resp.json()
    assert data["active_calls"] == 2


def test_health_transport_status():
    cm = _make_mock_call_manager()
    cm._transports = {
        "adb": MagicMock(is_available=True),
        "twilio": MagicMock(is_available=False),
    }
    app = _make_app(cm)
    client = TestClient(app)
    resp = client.get("/health")
    data = resp.json()
    assert "transports" in data
    assert data["transports"]["adb"] == "available"
    assert data["transports"]["twilio"] == "unavailable"


# ------------------------------------------------------------------
# Backward compat: old routes still accessible
# ------------------------------------------------------------------


def test_root_redirects():
    cm = _make_mock_call_manager()
    app = _make_app(cm)
    client = TestClient(app, follow_redirects=False)
    resp = client.get("/")
    assert resp.status_code == 307


# ------------------------------------------------------------------
# WebSocket /ws/operator/{call_id} — error path
# ------------------------------------------------------------------


def test_operator_ws_unknown_call_closes_4004():
    from starlette.websockets import WebSocketDisconnect

    cm = _make_mock_call_manager()
    cm.get_call.return_value = None
    app = _make_app(cm)
    client = TestClient(app)
    # Server accepts then immediately closes with 4004.
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws/operator/nonexistent") as ws:
            ws.receive_json()  # blocks until close frame arrives
    assert exc_info.value.code == 4004


# ------------------------------------------------------------------
# GET /debug/metrics/summary and /debug/infra (observability parity)
# ------------------------------------------------------------------


def test_debug_metrics_summary_route(monkeypatch):
    monkeypatch.setenv("VA_DEBUG_TOKEN", "secret")
    client = TestClient(_make_app(_make_mock_call_manager()))
    resp = client.get("/debug/metrics/summary", headers={"X-Debug-Token": "secret"})
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, dict)
    assert "n_turns" in body


def test_debug_infra_route_returns_list(monkeypatch):
    monkeypatch.setenv("VA_DEBUG_TOKEN", "secret")
    client = TestClient(_make_app(_make_mock_call_manager()))
    resp = client.get("/debug/infra", headers={"X-Debug-Token": "secret"})
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


def test_debug_endpoints_denied_without_token(monkeypatch):
    """The publicly-exposed phone gateway must reject /debug/* without auth."""
    monkeypatch.delenv("VA_DEBUG_TOKEN", raising=False)
    client = TestClient(_make_app(_make_mock_call_manager()))
    for path in ("/debug/metrics", "/debug/metrics/summary", "/debug/infra"):
        assert client.get(path).status_code == 403, path
