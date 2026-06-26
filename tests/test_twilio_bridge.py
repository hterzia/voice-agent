"""Tests for src.benchmark.twilio_bridge — CallSession, TwilioBridge routes & helpers."""

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip("torch", reason="requires the 'phone' extra")
audioop = pytest.importorskip(
    "audioop", reason="requires Python <3.13 stdlib or the audioop-lts backport (phone extra)"
)
from src.benchmark.twilio_bridge import (  # noqa: E402 — import after importorskip (phone extra)
    MULAW_CHUNK_BYTES,
    CallSession,
    TwilioBridge,
)
from src.benchmark.twilio_config import TwilioConfig  # noqa: E402 — import after importorskip

# ---------------------------------------------------------------------------
# Helper to build a valid TwilioConfig for the bridge
# ---------------------------------------------------------------------------


def _cfg(**kw) -> TwilioConfig:
    defaults = dict(
        account_sid="AC" + "x" * 30,
        auth_token="a" * 32,
        phone_number="+15551234567",
        target_phone="+15559876543",
        webhook_port=19876,
    )
    defaults.update(kw)
    return TwilioConfig(**defaults)


# ---------------------------------------------------------------------------
# CallSession — received_pcm_8k / received_pcm_16k
# ---------------------------------------------------------------------------


def test_call_session_received_pcm_8k_empty():
    """No audio appended → empty int16 array."""
    session = CallSession()
    pcm = session.received_pcm_8k
    assert isinstance(pcm, np.ndarray)
    assert pcm.dtype == np.int16
    assert len(pcm) == 0


def test_call_session_received_pcm_8k_decode():
    """Mulaw bytes are correctly decoded to int16 PCM."""
    # Create known PCM → mulaw → PCM round-trip
    pcm_orig = np.array([0, 1000, -1000, 16000, -16000], dtype=np.int16)
    mulaw_bytes = audioop.lin2ulaw(pcm_orig.tobytes(), 2)

    session = CallSession()
    session.received_audio.append(mulaw_bytes)

    pcm = session.received_pcm_8k
    assert pcm.dtype == np.int16
    assert len(pcm) == len(pcm_orig)
    # Mulaw is lossy, but the sign and rough magnitude should survive
    assert pcm[0] == 0 or abs(pcm[0]) < 100  # silence stays near-zero
    assert pcm[3] > 0  # positive sample stays positive
    assert pcm[4] < 0  # negative sample stays negative


def test_call_session_received_pcm_16k_upsample():
    """16k resampling doubles the sample count."""
    # 160 mulaw bytes = 160 samples at 8kHz = 20ms
    pcm_8k = (np.sin(np.arange(160) * 0.1) * 8000).astype(np.int16)
    mulaw_bytes = audioop.lin2ulaw(pcm_8k.tobytes(), 2)

    session = CallSession()
    session.received_audio.append(mulaw_bytes)

    pcm_8k_out = session.received_pcm_8k
    pcm_16k_out = session.received_pcm_16k

    assert len(pcm_8k_out) == 160
    assert len(pcm_16k_out) == 320  # exactly 2x


def test_call_session_received_pcm_16k_empty():
    """Empty session returns empty array for 16k too."""
    session = CallSession()
    pcm = session.received_pcm_16k
    assert len(pcm) == 0


# ---------------------------------------------------------------------------
# TwilioBridge.send_audio
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_audio_resamples_16k_to_8k():
    """send_audio resamples 16k→8k, encodes mulaw, sends 20ms chunks via WS."""
    bridge = TwilioBridge(_cfg())
    mock_ws = AsyncMock()

    session = CallSession()
    session._ws = mock_ws
    session.stream_sid = "MZ_test_stream"
    session.connected = True
    bridge._session = session

    # 320 samples at 16kHz = 20ms → after 2:1 decimation = 160 samples at 8kHz
    pcm_16k = np.zeros(320, dtype=np.int16)
    pcm_16k[::2] = 5000  # put some signal in

    await bridge.send_audio(pcm_16k)

    # Should have sent exactly 1 chunk (160 mulaw bytes)
    assert mock_ws.send_json.call_count == 1

    sent_msg = mock_ws.send_json.call_args[0][0]
    assert sent_msg["event"] == "media"
    assert sent_msg["streamSid"] == "MZ_test_stream"

    payload_bytes = base64.b64decode(sent_msg["media"]["payload"])
    assert len(payload_bytes) == MULAW_CHUNK_BYTES


@pytest.mark.asyncio
async def test_send_audio_requires_session():
    """send_audio with no active session raises RuntimeError."""
    bridge = TwilioBridge(_cfg())
    bridge._session = None

    with pytest.raises(RuntimeError, match="No active Twilio session"):
        await bridge.send_audio(np.zeros(320, dtype=np.int16))


@pytest.mark.asyncio
async def test_send_audio_multiple_chunks():
    """Longer audio is split into multiple 20ms mulaw chunks."""
    bridge = TwilioBridge(_cfg())
    mock_ws = AsyncMock()

    session = CallSession()
    session._ws = mock_ws
    session.stream_sid = "MZ_multi"
    session.connected = True
    bridge._session = session

    # 3200 samples at 16kHz = 200ms → 1600 at 8kHz → 10 chunks of 160
    pcm_16k = np.zeros(3200, dtype=np.int16)
    await bridge.send_audio(pcm_16k)

    assert mock_ws.send_json.call_count == 10


# ---------------------------------------------------------------------------
# TwilioBridge.clear_received_audio
# ---------------------------------------------------------------------------


def test_clear_received_audio():
    """clear_received_audio empties the session buffer."""
    bridge = TwilioBridge(_cfg())
    session = CallSession()
    session.received_audio.append(b"\x00" * 160)
    session.received_audio.append(b"\x00" * 160)
    bridge._session = session

    assert len(session.received_audio) == 2
    bridge.clear_received_audio()
    assert len(session.received_audio) == 0


def test_clear_received_audio_no_session():
    """clear_received_audio is a no-op when there is no session."""
    bridge = TwilioBridge(_cfg())
    bridge._session = None
    bridge.clear_received_audio()  # should not raise


# ---------------------------------------------------------------------------
# FastAPI routes — /twiml
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_twiml_handler_returns_xml():
    """POST /twiml returns valid TwiML XML with <Connect><Stream>."""
    from httpx import ASGITransport, AsyncClient

    bridge = TwilioBridge(_cfg())
    transport = ASGITransport(app=bridge._app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/twiml", headers={"host": "example.com"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/xml")
    body = resp.text
    assert "<Response>" in body
    assert "<Connect>" in body
    assert "<Stream" in body
    assert "wss://example.com/ws" in body


# ---------------------------------------------------------------------------
# FastAPI routes — /ws  (WebSocket events)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_websocket_start_event_sets_stream_sid():
    """A 'start' event on the WebSocket sets session.stream_sid."""
    from starlette.testclient import TestClient

    bridge = TwilioBridge(_cfg())
    bridge._session = CallSession()

    client = TestClient(bridge._app)

    start_msg = json.dumps(
        {
            "event": "start",
            "start": {
                "streamSid": "MZ_abc123",
                "callSid": "CA_xyz789",
            },
        }
    )
    stop_msg = json.dumps({"event": "stop"})

    with client.websocket_connect("/ws") as ws:
        ws.send_text(start_msg)
        ws.send_text(stop_msg)

    assert bridge._session.stream_sid == "MZ_abc123"
    assert bridge._session.call_sid == "CA_xyz789"
    assert bridge._session_ready.is_set()


@pytest.mark.asyncio
async def test_websocket_media_event_appends_audio():
    """A 'media' event appends decoded audio to received_audio."""
    from starlette.testclient import TestClient

    bridge = TwilioBridge(_cfg())
    bridge._session = CallSession()

    raw_audio = b"\x80" * 160  # 160 bytes of mulaw
    payload = base64.b64encode(raw_audio).decode("ascii")

    start_msg = json.dumps(
        {
            "event": "start",
            "start": {"streamSid": "MZ_media", "callSid": "CA_media"},
        }
    )
    media_msg = json.dumps(
        {
            "event": "media",
            "media": {"payload": payload},
        }
    )
    stop_msg = json.dumps({"event": "stop"})

    client = TestClient(bridge._app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(start_msg)
        ws.send_text(media_msg)
        ws.send_text(stop_msg)

    assert len(bridge._session.received_audio) == 1
    assert bridge._session.received_audio[0] == raw_audio


# ---------------------------------------------------------------------------
# configure_twilio_number_webhook
# ---------------------------------------------------------------------------


def test_configure_webhook_calls_twilio_api():
    """configure_twilio_number_webhook calls the Twilio REST client update."""
    bridge = TwilioBridge(_cfg())

    mock_number = MagicMock()
    mock_client_instance = MagicMock()
    mock_client_instance.incoming_phone_numbers.list.return_value = [mock_number]

    # The method does `from twilio.rest import Client` locally,
    # so we inject a fake twilio.rest module into sys.modules.
    mock_twilio_rest = MagicMock()
    mock_twilio_rest.Client.return_value = mock_client_instance

    with patch.dict(
        "sys.modules",
        {
            "twilio": MagicMock(),
            "twilio.rest": mock_twilio_rest,
        },
    ):
        bridge.configure_twilio_number_webhook("https://my-tunnel.ngrok.io")

    mock_client_instance.incoming_phone_numbers.list.assert_called_once_with(
        phone_number="+15551234567"
    )
    mock_number.update.assert_called_once_with(
        voice_url="https://my-tunnel.ngrok.io/twiml",
        voice_method="POST",
    )
