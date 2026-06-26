"""Tests for observability stats on src.web.rtc — PlaybackAudioTrack drift
accumulator + underrun snapshot, and WebRTCAudioHandler capture-drop counter.

The drift and capture-drop tests DRIVE the real production code paths (recv()
and _consume_track) under a controlled clock / pre-full queue, rather than
re-implementing the arithmetic in the test body — so a regression in the
production accumulator fails the test. The pacing/sleep logic itself is untouched.
No network or live WebRTC is used.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("aiortc", reason="requires aiortc (Orb WebRTC extra)")
pytest.importorskip("av", reason="requires av (Orb WebRTC extra)")
import janus

import src.web.rtc as rtc_mod
from src.web.rtc import PlaybackAudioTrack, WebRTCAudioHandler


class _FakeLoop:
    """A loop stand-in whose time() the test controls (for recv() pacing)."""

    def __init__(self, clock):
        self._clock = clock

    def time(self):
        return self._clock["t"]


class _FakeLayout:
    name = "mono"
    channels = (object(),)  # len 1 -> mono path


class _FakeFormat:
    name = "flt"


class _FakeFrame:
    """Minimal stand-in for an av.AudioFrame consumed by _consume_track."""

    def __init__(self, arr: np.ndarray, rate: int = 16000):
        self._arr = arr
        self.sample_rate = rate
        self.samples = arr.size
        self.format = _FakeFormat()
        self.layout = _FakeLayout()

    def to_ndarray(self):
        return self._arr.reshape(1, -1)


class _FakeTrack:
    kind = "audio"

    def __init__(self, frames):
        self._frames = list(frames)

    async def recv(self):
        if self._frames:
            return self._frames.pop(0)
        raise RuntimeError("track ended")  # _consume_track breaks on any exception


# ---------------------------------------------------------------------------
# PlaybackAudioTrack.stats() — drift accumulator + underruns
# ---------------------------------------------------------------------------


def _track() -> PlaybackAudioTrack:
    q = janus.Queue()
    return PlaybackAudioTrack(q)


def test_playback_stats_fresh_track():
    track = _track()
    s = track.stats()
    assert s == {"underruns": 0, "drift_max_s": 0.0, "drift_mean_s": None}


def test_playback_stats_reflects_underruns():
    track = _track()
    track._underruns = 4
    assert track.stats()["underruns"] == 4


async def test_playback_drift_driven_through_recv(monkeypatch):
    """Drive the REAL recv() pacing block under a controlled clock and assert
    stats() reflects the drift it computed — not test-body arithmetic.

    Frame 1 at t=0: expected=0, elapsed=0 -> drift 0.
    Frame 2 at t=0.05: expected=960/48000=0.02, elapsed=0.05 -> drift 0.03.
    """
    clock = {"t": 0.0}
    monkeypatch.setattr(rtc_mod.asyncio, "get_event_loop", lambda: _FakeLoop(clock))

    q = janus.Queue()
    track = PlaybackAudioTrack(q)
    # 480 samples @24k -> 960 @48k == exactly one emitted frame each.
    for _ in range(2):
        q.sync_q.put_nowait(np.full(480, 0.1, dtype=np.float32))

    await track.recv()  # t=0 -> drift 0, _pts 0->960
    clock["t"] = 0.05
    await track.recv()  # t=0.05 -> drift 0.03, _pts 960->1920

    s = track.stats()
    assert s["drift_max_s"] == pytest.approx(0.03, abs=1e-6)
    assert s["drift_mean_s"] == pytest.approx(0.015, abs=1e-6)  # (0 + 0.03) / 2
    assert track._pts == 1920  # 960/frame — proves the emit/pacing path really ran


def test_playback_drift_mean_none_without_samples():
    track = _track()
    assert track.stats()["drift_mean_s"] is None


def test_playback_stats_never_raises():
    track = _track()
    assert track.stats() == track.stats()


# ---------------------------------------------------------------------------
# WebRTCAudioHandler.stats() — capture drops
# ---------------------------------------------------------------------------


def _handler() -> WebRTCAudioHandler:
    return WebRTCAudioHandler(janus.Queue(), janus.Queue())


def test_handler_stats_fresh():
    h = _handler()
    assert h.stats() == {"capture_drops": 0}


def test_handler_stats_reflects_capture_drops():
    h = _handler()
    h._capture_drops = 9
    assert h.stats()["capture_drops"] == 9


async def test_capture_drop_driven_through_consume_track():
    """Drive the REAL _consume_track put path against a pre-full capture queue
    and assert the production except-branch bumps capture_drops.

    A 600-sample 16kHz frame needs no resampler and fills one 512-sample chunk,
    whose put_nowait hits SyncQueueFull on the maxsize=1 (pre-filled) queue.
    """
    cap_q = janus.Queue(maxsize=1)
    cap_q.sync_q.put_nowait(np.zeros(512, dtype=np.float32))  # pre-fill -> next put fails
    h = WebRTCAudioHandler(cap_q, janus.Queue())

    frame = _FakeFrame(np.full(600, 0.05, dtype=np.float32), rate=16000)
    await h._consume_track(_FakeTrack([frame]))

    assert h.stats()["capture_drops"] >= 1
