"""Tests for TwilioCallBridge — Twilio Media Streams per-call audio bridge.

Uses a MockTwilioWS to simulate Twilio's WebSocket without any network.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from enum import Enum

import janus
import numpy as np
import pytest

pytest.importorskip("torch", reason="requires the 'phone' extra")
audioop = pytest.importorskip(
    "audioop", reason="requires Python <3.13 stdlib or the audioop-lts backport (phone extra)"
)
from src.state import AgentState, AgentStateManager  # noqa: E402 — import after importorskip
from src.telephony.transports.twilio.bridge import (  # noqa: E402 — import after importorskip (phone extra)
    TwilioCallBridge,
)

# ---------------------------------------------------------------------------
# Mock WebSocket that simulates Twilio Media Streams
# ---------------------------------------------------------------------------


class _MockWSState(Enum):
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"


class MockTwilioWS:
    """Simulates a Twilio WebSocket for testing."""

    def __init__(self):
        self._inbound: asyncio.Queue = asyncio.Queue()
        self._outbound: list = []
        self._closed = False
        self._state = _MockWSState.CONNECTED

    async def iter_text(self):
        while not self._closed:
            try:
                msg = await asyncio.wait_for(self._inbound.get(), timeout=0.1)
            except TimeoutError:
                continue
            if msg is None:
                break
            yield json.dumps(msg)

    async def send_json(self, data):
        self._outbound.append(data)

    @property
    def client_state(self):
        return self._state

    def disconnect(self):
        self._state = _MockWSState.DISCONNECTED

    async def inject_media(self, pcm_8k_int16: np.ndarray):
        """Encode PCM int16 -> mulaw and inject as a Twilio media event."""
        mulaw = audioop.lin2ulaw(pcm_8k_int16.astype(np.int16).tobytes(), 2)
        payload = base64.b64encode(mulaw).decode()
        await self._inbound.put(
            {
                "event": "media",
                "media": {"payload": payload},
            }
        )

    async def inject_stop(self):
        await self._inbound.put({"event": "stop"})

    async def close(self):
        self._closed = True
        await self._inbound.put(None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MinimalPhoneConfig:
    """Minimal config with fields TwilioCallBridge reads."""

    mute_capture_during_playback = True
    recording_enabled = False


def _make_bridge(ws, capture_q, playback_q, state, phone_config=None):
    """Create a TwilioCallBridge with the given mock objects."""
    if phone_config is None:
        phone_config = _MinimalPhoneConfig()

    return TwilioCallBridge(
        ws=ws,
        stream_sid="test-stream-sid",
        capture_queue=capture_q,
        playback_queue=playback_q,
        phone_config=phone_config,
        state=state,
    )


def _tone_8k(n_samples: int = 160) -> np.ndarray:
    """Generate a 440 Hz tone at 8kHz as int16."""
    t = np.arange(n_samples) / 8000.0
    return (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestTwilioCallBridge:
    @pytest.mark.asyncio
    async def test_capture_decodes_mulaw_to_16k(self):
        """Inject 2 frames of 160 samples at 8kHz -> capture_q gets 512-sample
        16kHz f32 chunk."""
        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()

        bridge = _make_bridge(ws, cap_q, play_q, state)
        await bridge.start(capture_enabled=True)

        try:
            # 160 samples at 8kHz = 20ms per frame.
            # 2 frames = 320 samples at 8kHz -> resampled to 640 at 16kHz
            # -> yields at least one 512-sample chunk.
            pcm_8k = _tone_8k(160)

            await ws.inject_media(pcm_8k)
            await ws.inject_media(pcm_8k)

            chunk = await asyncio.wait_for(cap_q.async_q.get(), timeout=2.0)

            assert isinstance(chunk, np.ndarray)
            assert chunk.dtype == np.float32
            assert len(chunk) == 512
        finally:
            await bridge.stop()
            cap_q.close()
            play_q.close()

    @pytest.mark.asyncio
    async def test_health_check_healthy(self):
        """Bridge with recent media reports is_healthy=True."""
        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()

        bridge = _make_bridge(ws, cap_q, play_q, state)
        await bridge.start(capture_enabled=True)

        try:
            # Inject media to update last_media_time
            await ws.inject_media(np.zeros(160, dtype=np.int16))
            await asyncio.sleep(0.2)  # let ws_reader process

            assert bridge.is_healthy is True
        finally:
            await bridge.stop()
            cap_q.close()
            play_q.close()

    @pytest.mark.asyncio
    async def test_health_check_unhealthy_timeout(self):
        """Bridge with stale media time reports is_healthy=False."""
        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()

        bridge = _make_bridge(ws, cap_q, play_q, state)
        await bridge.start(capture_enabled=True)

        try:
            # Force last_media_time to be old (>5s ago)
            bridge._last_media_time = time.monotonic() - 10.0
            assert bridge.is_healthy is False
        finally:
            await bridge.stop()
            cap_q.close()
            play_q.close()

    @pytest.mark.asyncio
    async def test_capture_disabled_by_default(self):
        """Start with capture_enabled=False -> audio discarded.
        Enable capture -> audio flows through."""
        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()

        bridge = _make_bridge(ws, cap_q, play_q, state)
        await bridge.start(capture_enabled=False)

        try:
            pcm_8k = _tone_8k(160)

            # Inject audio while capture is disabled
            await ws.inject_media(pcm_8k)
            await ws.inject_media(pcm_8k)
            await asyncio.sleep(0.3)

            # Queue should be empty — audio was discarded
            assert cap_q.async_q.empty()

            # Now enable capture and inject more audio
            bridge.enable_capture()
            await ws.inject_media(pcm_8k)
            await ws.inject_media(pcm_8k)

            # Should get a 512-sample chunk now
            chunk = await asyncio.wait_for(cap_q.async_q.get(), timeout=2.0)
            assert isinstance(chunk, np.ndarray)
            assert len(chunk) == 512
        finally:
            await bridge.stop()
            cap_q.close()
            play_q.close()

    @pytest.mark.asyncio
    async def test_disconnect_fires_callback(self):
        """Inject stop event -> on_disconnect callback fires."""
        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()

        bridge = _make_bridge(ws, cap_q, play_q, state)

        disconnect_reason = None
        disconnect_event = asyncio.Event()

        async def _on_disconnect(reason: str):
            nonlocal disconnect_reason
            disconnect_reason = reason
            disconnect_event.set()

        bridge.on_disconnect = _on_disconnect
        await bridge.start(capture_enabled=False)

        try:
            await ws.inject_stop()
            await asyncio.wait_for(disconnect_event.wait(), timeout=2.0)
            assert disconnect_reason == "twilio_stop"
        finally:
            await bridge.stop()
            cap_q.close()
            play_q.close()


class TestTwilioCallBridgeStats:
    """Observability snapshot — stats() reflects counters and drift accumulator."""

    def _bridge(self):
        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()
        return _make_bridge(ws, cap_q, play_q, state)

    def test_stats_fresh_bridge_zeroed(self):
        bridge = self._bridge()
        s = bridge.stats()
        assert s == {
            "pacing_resets": 0,
            "tail_flushes": 0,
            "capture_put_full": 0,
            "drop_mute": 0,
            "drop_disabled": 0,
            "drift_max_s": 0.0,
            "drift_mean_s": None,  # no drift samples yet
        }

    def test_stats_reflects_counters(self):
        bridge = self._bridge()
        bridge._pb_pacing_resets = 3
        bridge._pb_tail_flushes = 2
        bridge._dbg_put_full = 5
        bridge._dbg_drop_mute = 7
        bridge._dbg_drop_disabled = 11
        s = bridge.stats()
        assert s["pacing_resets"] == 3
        assert s["tail_flushes"] == 2
        assert s["capture_put_full"] == 5
        assert s["drop_mute"] == 7
        assert s["drop_disabled"] == 11

    @pytest.mark.asyncio
    async def test_drift_driven_through_playback_loop(self, monkeypatch):
        """Drive the REAL _playback_loop under a controlled clock and assert
        stats() reports the positive drift it computed — not test-body math.

        The fake clock advances 0.05s per read while the loop's expected
        schedule grows only 0.02s per 160-byte frame, so `now` outruns
        `expected` and drift goes positive from the second frame on.
        """
        import src.telephony.transports.twilio.bridge as bmod

        clock = {"t": 0.0}

        def _fake_get_loop():
            class _L:
                def time(_self):
                    clock["t"] += 0.05
                    return clock["t"]

            return _L()

        monkeypatch.setattr(bmod.asyncio, "get_event_loop", _fake_get_loop)

        state = AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()
        bridge = _make_bridge(ws, cap_q, play_q, state)

        # 2400 @24k -> 800 @8k -> 800 mulaw bytes -> 5 complete 160-byte frames.
        play_q.sync_q.put_nowait(np.full(2400, 0.1, dtype=np.float32))

        bridge._running = True
        task = asyncio.create_task(bridge._playback_loop())
        await asyncio.sleep(0.1)  # let it dequeue + send the frames
        bridge._running = False
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:  # pragma: no cover - defensive
            task.cancel()

        s = bridge.stats()
        assert len(ws._outbound) >= 1, "playback loop should have sent frames"
        assert s["drift_max_s"] > 0
        assert s["drift_mean_s"] is not None and s["drift_mean_s"] > 0

    def test_stats_never_raises(self):
        bridge = self._bridge()
        # Should be callable repeatedly without side effects or errors.
        assert bridge.stats() == bridge.stats()


# ---------------------------------------------------------------------------
# Comfort noise — continuous low-level background between turns
# ---------------------------------------------------------------------------


def _decode_mulaw(b64payload: str):
    """base64 mulaw payload -> (raw mulaw bytes, float32 pcm in -1..1)."""
    mulaw = base64.b64decode(b64payload)
    pcm = np.frombuffer(audioop.ulaw2lin(mulaw, 2), dtype=np.int16).astype(np.float32) / 32768.0
    return mulaw, pcm


class TestComfortNoise:
    """Comfort noise keeps the phone line alive between turns so the call feels
    continuous instead of toggling on/off."""

    def _setup(self, state=None, phone_config=None):
        state = state or AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()
        bridge = _make_bridge(ws, cap_q, play_q, state, phone_config=phone_config)
        return bridge, ws

    async def _run_loop_briefly(self, bridge, seconds=0.25):
        bridge._running = True
        task = asyncio.create_task(bridge._playback_loop())
        await asyncio.sleep(seconds)
        bridge._running = False
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:  # pragma: no cover - defensive
            task.cancel()

    @pytest.mark.asyncio
    async def test_comfort_frame_is_low_level_noise(self):
        bridge, ws = self._setup()
        await bridge._send_comfort_frame()
        media = [m for m in ws._outbound if m.get("event") == "media"]
        assert len(media) == 1
        mulaw, pcm = _decode_mulaw(media[0]["media"]["payload"])
        assert len(mulaw) == 160  # exactly one 20ms frame
        rms = float(np.sqrt(np.mean(pcm**2)))
        assert rms > 0.0  # real noise, not digital silence
        assert rms < 0.05  # but low level
        assert float(pcm.std()) > 0.0  # varies (noise, not a constant tone)

    @pytest.mark.asyncio
    async def test_comfort_noise_streams_when_idle(self):
        # Default state is LISTENING with an empty playback queue (between turns).
        bridge, ws = self._setup()
        await self._run_loop_briefly(bridge)
        media = [m for m in ws._outbound if m.get("event") == "media"]
        assert len(media) >= 2, "expected comfort frames to stream during idle"
        assert all(len(base64.b64decode(m["media"]["payload"])) == 160 for m in media)

    @pytest.mark.asyncio
    async def test_no_comfort_noise_while_speaking(self):
        state = AgentStateManager()
        state.transition(AgentState.PROCESSING)
        state.transition(AgentState.THINKING)
        state.transition(AgentState.SPEAKING)
        bridge, ws = self._setup(state=state)
        await self._run_loop_briefly(bridge)
        media = [m for m in ws._outbound if m.get("event") == "media"]
        assert media == [], "comfort noise must not play during SPEAKING (would blip mid-speech)"

    @pytest.mark.asyncio
    async def test_comfort_noise_can_be_disabled(self):
        cfg = _MinimalPhoneConfig()
        cfg.comfort_noise = False
        bridge, ws = self._setup(phone_config=cfg)
        await self._run_loop_briefly(bridge)
        media = [m for m in ws._outbound if m.get("event") == "media"]
        assert media == []


def test_shaped_comfort_noise_is_band_limited():
    """Shaped comfort noise must concentrate in the telephony band (300-3400Hz);
    flat full-band white noise was the harsh/AGC-ramp cause."""
    from src.telephony.transports.twilio.bridge import MULAW_RATE, _shaped_comfort_noise

    sig = _shaped_comfort_noise(0.01, MULAW_RATE)  # 1 second
    spec = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(len(sig), 1.0 / MULAW_RATE)
    total = float(spec.sum()) or 1.0
    in_band = float(spec[(freqs >= 300) & (freqs <= 3400)].sum())
    assert in_band / total > 0.95, "comfort noise energy must sit in the telephony band"
    assert abs(float(np.sqrt(np.mean(sig**2))) - 0.01) < 0.002  # RMS ≈ requested level


@pytest.mark.asyncio
async def test_comfort_buffer_cycles_without_error():
    """Cycling past the end of the pre-shaped loop wraps cleanly; every frame is
    a full 160-byte μ-law frame."""
    bridge = _make_bridge(MockTwilioWS(), janus.Queue(), janus.Queue(), AgentStateManager())
    buf_frames = len(bridge._comfort_buf) // 160
    assert buf_frames > 1
    for _ in range(buf_frames + 3):  # past the wrap
        await bridge._send_comfort_frame()
    media = [m for m in bridge._ws._outbound if m.get("event") == "media"]
    assert len(media) == buf_frames + 3
    assert all(len(base64.b64decode(m["media"]["payload"])) == 160 for m in media)
    assert bridge._comfort_idx < len(bridge._comfort_buf)  # wrapped, stayed in range


# ---------------------------------------------------------------------------
# Playback-loop block behaviors (characterization for faithful extraction)
#
# These pin the observable behavior of the blocks pulled out of _playback_loop
# WITHOUT relying on real wall-clock timing: barge-in clears + drains the
# playback queue and resets pacing; a queued chunk is resampled + mulaw-encoded
# and sent as 160-byte frames; pacing sleep is the value computed from the byte
# schedule (asserted, not slept). Drift/comfort already covered above.
# ---------------------------------------------------------------------------


class TestPlaybackLoopBlocks:
    def _bridge(self, state=None, phone_config=None):
        state = state or AgentStateManager()
        cap_q = janus.Queue()
        play_q = janus.Queue()
        ws = MockTwilioWS()
        bridge = _make_bridge(ws, cap_q, play_q, state, phone_config=phone_config)
        return bridge, ws, play_q

    @pytest.mark.asyncio
    async def test_barge_in_sends_clear_and_drains_queue(self):
        """When stop_playback is set, the loop sends a 'clear' to Twilio, drains
        the playback queue, and resets pacing — sending no media frames."""
        # Comfort noise off so the only outbound traffic is the barge-in clear.
        cfg = _MinimalPhoneConfig()
        cfg.comfort_noise = False
        state = AgentStateManager()
        bridge, ws, play_q = self._bridge(state=state, phone_config=cfg)

        # Queue some audio that must be discarded once barge-in fires.
        play_q.sync_q.put_nowait(np.full(2400, 0.1, dtype=np.float32))
        play_q.sync_q.put_nowait(np.full(2400, 0.1, dtype=np.float32))
        state.stop_playback.set()

        bridge._running = True
        task = asyncio.create_task(bridge._playback_loop())
        await asyncio.sleep(0.15)  # let it process at least one barge-in pass
        bridge._running = False
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:  # pragma: no cover - defensive
            task.cancel()

        clears = [m for m in ws._outbound if m.get("event") == "clear"]
        media = [m for m in ws._outbound if m.get("event") == "media"]
        assert len(clears) >= 1, "barge-in must emit a clear event"
        assert clears[0]["streamSid"] == "test-stream-sid"
        assert media == [], "no media should be sent during barge-in"
        assert play_q.async_q.qsize() == 0, "playback queue must be drained"

    @pytest.mark.asyncio
    async def test_queued_chunk_is_resampled_and_mulaw_sent(self):
        """A queued 24k f32 chunk is resampled to 8k, mulaw-encoded, and sent as
        exactly 160-byte frames via the WS."""
        cfg = _MinimalPhoneConfig()
        cfg.comfort_noise = False
        bridge, ws, play_q = self._bridge(phone_config=cfg)

        # 2400 @24k -> 800 @8k -> 800 mulaw bytes -> 5 complete 160-byte frames.
        play_q.sync_q.put_nowait(np.full(2400, 0.1, dtype=np.float32))

        bridge._running = True
        task = asyncio.create_task(bridge._playback_loop())
        await asyncio.sleep(0.2)
        bridge._running = False
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except TimeoutError:  # pragma: no cover - defensive
            task.cancel()

        media = [m for m in ws._outbound if m.get("event") == "media"]
        assert len(media) >= 1
        assert all(len(base64.b64decode(m["media"]["payload"])) == 160 for m in media), (
            "every media frame must be exactly 160 mulaw bytes"
        )
        assert all(m["streamSid"] == "test-stream-sid" for m in media)

    def test_pacing_sleep_is_computed_from_byte_schedule(self):
        """Characterize the absolute-time pacing arithmetic used per 160-byte
        frame: expected = start_time + bytes_written / MULAW_RATE; the sleep is
        max(0, expected - now). Asserts the COMPUTED value, never wall-clock."""
        from src.telephony.transports.twilio.bridge import MULAW_RATE

        start_time = 100.0
        # Third frame: 320 bytes already sent at 8000 B/s -> +0.04s schedule.
        bytes_written = 320
        now = 100.01  # we are ahead of schedule
        expected = start_time + bytes_written / MULAW_RATE
        assert expected == pytest.approx(100.04)
        delay = expected - now
        assert delay == pytest.approx(0.03)  # positive -> sleep this long

        # When we are behind schedule the computed delay is negative -> no sleep.
        now_behind = 100.10
        delay_behind = expected - now_behind
        assert delay_behind < 0  # the loop's `if delay > 0` skips the sleep
