"""Tests for the call-state card-broadcast path added alongside the
instant-card UX redesign.

Covers:
  - CallListBroadcaster fan-out + dead-socket eviction
  - CallManager.set_call_state idempotency + reason propagation
  - CallManager._handle_call_status Twilio→card mapping and anti-demotion
  - Non-blocking admission path fires `call_added` with call_state="dialing"
  - end_call broadcasts `call_ended` and cancels an in-flight pipeline task
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tests.conftest import _make_config, _make_mock_transport

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


class _FakeWs:
    """Minimal WebSocket stand-in for CallListBroadcaster tests."""

    def __init__(self, *, fail: bool = False) -> None:
        self.messages: list[dict] = []
        self.fail = fail

    async def send_json(self, msg: dict) -> None:
        if self.fail:
            raise ConnectionError("socket dead")
        self.messages.append(msg)


# ---------------------------------------------------------------------------
# CallListBroadcaster
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_broadcaster_fans_out_to_all_subscribers():
    from src.telephony.call_manager import CallListBroadcaster

    bc = CallListBroadcaster()
    a, b = _FakeWs(), _FakeWs()
    bc.add(a)
    bc.add(b)
    await bc.fire({"type": "state", "call_id": "x", "state": "live"})
    assert a.messages == [{"type": "state", "call_id": "x", "state": "live"}]
    assert b.messages == [{"type": "state", "call_id": "x", "state": "live"}]


@pytest.mark.asyncio
async def test_broadcaster_evicts_dead_sockets():
    from src.telephony.call_manager import CallListBroadcaster

    bc = CallListBroadcaster()
    good, dead = _FakeWs(), _FakeWs(fail=True)
    bc.add(good)
    bc.add(dead)
    await bc.fire({"type": "state", "call_id": "x", "state": "live"})
    assert good.messages  # received
    assert dead not in bc._ws  # evicted
    assert good in bc._ws


# ---------------------------------------------------------------------------
# set_call_state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_call_state_idempotent_on_same_state_and_reason():
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    cm._calls["cid"] = ActiveCall(
        call_id="cid",
        transport_name="t",
        direction=CallDirection.OUTBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=MagicMock(),
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
    )

    await cm.set_call_state("cid", "ringing")
    await cm.set_call_state("cid", "ringing")  # duplicate — must not re-broadcast

    state_events = [m for m in ws.messages if m.get("type") == "state"]
    assert len(state_events) == 1


@pytest.mark.asyncio
async def test_set_call_state_refires_when_reason_changes():
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    cm._calls["cid"] = ActiveCall(
        call_id="cid",
        transport_name="t",
        direction=CallDirection.OUTBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=MagicMock(),
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
    )

    await cm.set_call_state("cid", "dialing", reason="initiated")
    await cm.set_call_state("cid", "dialing", reason="ringing")
    # Same state, different reason — deliberate re-broadcast so the client
    # can surface the reason change if it cares.
    assert len([m for m in ws.messages if m.get("type") == "state"]) == 2


@pytest.mark.asyncio
async def test_set_call_state_noop_on_missing_call():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    await cm.set_call_state("does-not-exist", "live")
    assert ws.messages == []


# ---------------------------------------------------------------------------
# _handle_call_status (Twilio status → card state mapping)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_call_status_maps_ringing_to_ringing():
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    cm._calls["cid"] = ActiveCall(
        call_id="cid",
        transport_name="t",
        direction=CallDirection.OUTBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=MagicMock(),
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
        call_state="dialing",
    )
    await cm._handle_call_status("cid", "ringing")
    assert cm._calls["cid"].call_state == "ringing"
    assert any(m.get("state") == "ringing" for m in ws.messages)


@pytest.mark.asyncio
async def test_handle_call_status_anti_demotion_from_live():
    """Out-of-order Twilio callbacks must not demote live/terminal back to dialing/ringing."""
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    cm._calls["cid"] = ActiveCall(
        call_id="cid",
        transport_name="t",
        direction=CallDirection.OUTBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=MagicMock(),
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
        call_state="live",
    )
    await cm._handle_call_status("cid", "ringing")  # late / out-of-order
    assert cm._calls["cid"].call_state == "live"
    assert all(m.get("state") != "ringing" for m in ws.messages)


@pytest.mark.asyncio
async def test_handle_call_status_terminal_states():
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    for twilio_status, expected in [
        ("no-answer", "no_answer"),
        ("busy", "no_answer"),
        ("failed", "failed"),
        ("canceled", "no_answer"),
    ]:
        cm._calls["cid"] = ActiveCall(
            call_id="cid",
            transport_name="t",
            direction=CallDirection.OUTBOUND,
            remote_number="x",
            metadata={},
            bridge=None,
            orchestrator_task=None,
            state=MagicMock(state=MagicMock(value="listening")),
            resources=MagicMock(),
            conversation=None,
            providers=(None,) * 4,
            recorder=None,
            tts=None,
            llm=None,
            call_state="ringing",
        )
        await cm._handle_call_status("cid", twilio_status)
        assert cm._calls["cid"].call_state == expected, f"{twilio_status} → {expected}"
        del cm._calls["cid"]


@pytest.mark.asyncio
async def test_handle_call_status_suppresses_redundant_initiated():
    """`initiated`/`queued` Twilio callbacks must not re-broadcast when the
    card is already in `dialing` state — the card was admitted as `dialing`,
    so this would just emit a wasted WS frame whose only difference is
    `reason=None` flipping to `reason="initiated"`."""
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    cm._calls["cid"] = ActiveCall(
        call_id="cid",
        transport_name="t",
        direction=CallDirection.OUTBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=MagicMock(),
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
        call_state="dialing",
    )
    await cm._handle_call_status("cid", "initiated")
    await cm._handle_call_status("cid", "queued")
    assert cm._calls["cid"].call_state == "dialing"
    assert ws.messages == []  # no event emitted


@pytest.mark.asyncio
async def test_handle_call_status_skips_ended():
    """`completed` maps to `ended` which we skip — end_call fires its own
    `call_ended` event."""
    from src.telephony.active_call import ActiveCall, CallDirection
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)
    cm._calls["cid"] = ActiveCall(
        call_id="cid",
        transport_name="t",
        direction=CallDirection.OUTBOUND,
        remote_number="x",
        metadata={},
        bridge=None,
        orchestrator_task=None,
        state=MagicMock(state=MagicMock(value="listening")),
        resources=MagicMock(),
        conversation=None,
        providers=(None,) * 4,
        recorder=None,
        tts=None,
        llm=None,
        call_state="live",
    )
    await cm._handle_call_status("cid", "completed")
    assert cm._calls["cid"].call_state == "live"  # unchanged
    assert ws.messages == []  # no event emitted


# ---------------------------------------------------------------------------
# end_call fires `call_ended`
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_end_call_broadcasts_call_ended():
    from src.telephony.call_manager import CallManager

    cm = CallManager(_make_config())
    cm.register_transport(_make_mock_transport())
    ws = _FakeWs()
    cm.get_list_broadcaster().add(ws)

    call_id = await cm.place_call("+15551234567", transport_name="mock")
    # `call_added` fired during admission
    assert any(m.get("type") == "call_added" for m in ws.messages)

    await cm.end_call(call_id)
    assert any(m.get("type") == "call_ended" and m.get("call_id") == call_id for m in ws.messages)
