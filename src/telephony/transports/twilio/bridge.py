"""TwilioCallBridge — per-call audio bridge for Twilio Media Streams.

Implements the CallBridge protocol. Bridges a Twilio WebSocket to the
pipeline's janus queues with mulaw<->PCM conversion and resampling.

Audio pipeline:
  Capture:  Twilio WS (mulaw 8kHz) -> decode -> resample 16kHz -> chunk 512 -> AGC -> capture_q
  Playback: playback_q (24kHz f32) -> resample 8kHz -> encode mulaw -> Twilio WS
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable

import janus
import numpy as np
import torch
import torchaudio

from src.audio.codec import float32_to_int16, int16_to_float32
from src.audio.mulaw import pcm16_to_ulaw, ulaw_to_pcm16
from src.preprocessing.agc import AutomaticGainControl
from src.state import AgentState, AgentStateManager
from src.telephony.monitor import AUDIO_TYPE_AI, AUDIO_TYPE_CALLER, AudioMonitorMixin

log = logging.getLogger(__name__)

# Twilio Media Streams: mulaw 8kHz, 20ms chunks = 160 samples
MULAW_RATE = 8000
PIPELINE_RATE = 16000
TTS_RATE = 24000
CHUNK_TARGET = 512  # pipeline expects 512 samples at 16kHz
HEALTH_TIMEOUT_S = 5.0  # max seconds without media before unhealthy
COMFORT_FRAME_S = 0.02  # comfort-noise frame cadence (20ms)
COMFORT_FRAME_SAMPLES = 160  # 20ms @ 8kHz; mulaw is 1 byte/sample so also 160 bytes
COMFORT_BUFFER_S = 2.0  # length of the pre-shaped noise loop (>=1s so the cycle is inaudible)
COMFORT_NOISE_LEVEL_DEFAULT = (
    0.004  # fallback RMS level when phone_config omits comfort_noise_level
)
DBG_LOG_INTERVAL_S = 2.0  # min seconds between CAPTURE_DBG debug-log emissions


def _shaped_comfort_noise(level: float, n_samples: int, rate: int = MULAW_RATE) -> np.ndarray:
    """White noise shaped to the telephony band (300–3400 Hz) with a pink (1/√f)
    tilt and normalised to RMS ``level``. Returns float32 in -1..1.

    Flat full-band white noise sounds harsh on an 8 kHz μ-law channel and tends
    to make the far end's AGC chase it (the noise seems to ramp up). Band-limited,
    pink-tilted noise reads as natural line hiss and is gentle to AGC — this is
    what real comfort-noise generators do (RFC 3389 / G.711 App II)."""
    white = np.random.randn(n_samples).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, 1.0 / rate)
    shape = np.zeros_like(freqs)
    band = (freqs >= 300.0) & (freqs <= 3400.0)
    shape[band] = 1.0 / np.sqrt(np.maximum(freqs[band], 1.0))  # pink tilt within the band
    shaped = np.fft.irfft(spec * shape, n_samples)
    rms = float(np.sqrt(np.mean(shaped**2))) or 1.0
    return (shaped * (level / rms)).astype(np.float32)


def _build_comfort_mulaw(
    level: float, seconds: float = COMFORT_BUFFER_S, rate: int = MULAW_RATE
) -> bytes:
    """Pre-encode a frame-aligned loop of shaped comfort noise as μ-law bytes.

    Built once per call; the playback loop slices 160-byte frames from it and
    wraps, so per-frame cost is just a byte slice + base64."""
    n = max(
        COMFORT_FRAME_SAMPLES,
        (int(seconds * rate) // COMFORT_FRAME_SAMPLES) * COMFORT_FRAME_SAMPLES,
    )
    return pcm16_to_ulaw(float32_to_int16(_shaped_comfort_noise(level, n, rate)))


class TwilioCallBridge(AudioMonitorMixin):
    """Per-call audio bridge between a Twilio Media Stream WebSocket and
    the voice pipeline's janus capture/playback queues.

    Conforms to the CallBridge protocol defined in src/telephony/protocols.py.
    """

    # Class-level default so CallBridge protocol conformance checks pass
    on_disconnect: Callable[[str], Awaitable[None]] | None = None

    def __init__(
        self,
        ws,
        stream_sid: str,
        capture_queue: janus.Queue,
        playback_queue: janus.Queue,
        phone_config,
        state: AgentStateManager,
        recorder=None,
    ) -> None:
        self._ws = ws
        self._stream_sid = stream_sid
        self._capture_q = capture_queue
        self._playback_q = playback_queue
        self._config = phone_config
        self._state = state
        self._recorder = recorder

        # Pre-create resamplers (Kaiser-windowed sinc filter coefficients
        # are expensive to compute, so we do it once in the constructor)
        self._capture_resampler = torchaudio.transforms.Resample(MULAW_RATE, PIPELINE_RATE)
        self._playback_resampler = torchaudio.transforms.Resample(TTS_RATE, MULAW_RATE)
        # For recording: resample TTS audio (24kHz) to 16kHz
        self._recording_resampler = torchaudio.transforms.Resample(TTS_RATE, PIPELINE_RATE)

        # Preprocessing
        self._agc = AutomaticGainControl(target_rms=0.08)

        # State
        self._running = False
        self._capture_enabled = False
        self._last_media_time: float = time.monotonic()
        self._capture_buffer = np.array([], dtype=np.float32)

        # Tasks
        self._ws_reader_task: asyncio.Task | None = None
        self._playback_task: asyncio.Task | None = None

        # Callback for disconnect notification
        self.on_disconnect: Callable[[str], Awaitable[None]] | None = None

        # Guard against on_disconnect firing twice (both loops have finally blocks)
        self._disconnect_fired = False

        # Comfort noise: low-level band-limited background streamed between turns
        # so the line never goes dead-silent (which feels like the call toggles
        # on/off). Pre-shaped once into a μ-law loop; frames are sliced + cycled.
        self._comfort_noise = bool(getattr(phone_config, "comfort_noise", True))
        self._comfort_level = float(
            getattr(phone_config, "comfort_noise_level", COMFORT_NOISE_LEVEL_DEFAULT)
        )
        self._comfort_buf = (
            _build_comfort_mulaw(self._comfort_level)
            if (self._comfort_noise and self._comfort_level > 0.0)
            else b""
        )
        self._comfort_idx = 0

        self._dbg_drop_disabled = 0
        self._dbg_drop_mute = 0
        self._dbg_put_ok = 0
        self._dbg_put_full = 0
        self._dbg_last_log = time.monotonic()

        # Playback-underrun counters (logged on teardown). A pacing reset is a
        # gap between TTS segments where the playback queue starved for >100ms;
        # a tail flush is the padded final sub-160-byte frame at such a gap.
        # See docs/audio-debugging.md §3.
        self._pb_pacing_resets = 0
        self._pb_tail_flushes = 0

        # Sampled pacing-drift accumulator (observation only — never feeds back
        # into the sleep/leftover-carry logic). drift = now - expected at each
        # paced send: positive means we are running behind the ideal schedule.
        self._pb_drift_max = 0.0
        self._pb_drift_sum = 0.0
        self._pb_drift_samples = 0

        # Signaled when the call is fully torn down so the WS handler can return
        self._bridge_done: asyncio.Event | None = None

        # Optional debug capture (off by default). Mirrors the Orb tap in
        # src/web/rtc.py: when VA_DEBUG_AUDIO_DUMP is set OR /tmp/orb-audio-debug
        # exists, dump the pre-bridge TTS feed (24k, exactly as pulled from the
        # playback queue) and the post-resample 8k PCM actually sent to Twilio,
        # as raw float32 .f32 files. Zero overhead when unset.
        self._dump_tts = None
        self._dump_sent = None
        dump_dir = os.environ.get("VA_DEBUG_AUDIO_DUMP")
        if not dump_dir and os.path.isdir("/tmp/orb-audio-debug"):
            dump_dir = "/tmp/orb-audio-debug"  # marker-dir enable (no env edit needed)
        if dump_dir:
            try:
                os.makedirs(dump_dir, exist_ok=True)
                self._dump_tts = open(os.path.join(dump_dir, "phone_tts_24k.f32"), "ab")
                self._dump_sent = open(os.path.join(dump_dir, "phone_sent_8k.f32"), "ab")
                log.info("TwilioCallBridge: dumping debug audio to %s", dump_dir)
            except Exception as e:  # pragma: no cover - debug aid only
                log.warning("Audio dump open failed: %s", e)
                self._dump_tts = self._dump_sent = None

        # Monitor subscriber system (from AudioMonitorMixin)
        self._init_monitor()

    def _dbg_maybe_log(self) -> None:
        if not log.isEnabledFor(logging.DEBUG):
            return
        now = time.monotonic()
        if now - self._dbg_last_log < DBG_LOG_INTERVAL_S:
            return
        self._dbg_last_log = now
        log.debug(
            "CAPTURE_DBG sid=%s state=%s enabled=%s buf=%d q=%d drops(disabled=%d mute=%d full=%d) put_ok=%d",
            self._stream_sid,
            self._state.state.value
            if hasattr(self._state.state, "value")
            else str(self._state.state),
            self._capture_enabled,
            len(self._capture_buffer),
            self._capture_q.async_q.qsize() if self._capture_q else -1,
            self._dbg_drop_disabled,
            self._dbg_drop_mute,
            self._dbg_put_full,
            self._dbg_put_ok,
        )

    # -- CallBridge protocol ---------------------------------------------------

    async def start(self, capture_enabled: bool = False) -> None:
        """Start WS reader and playback loops."""
        self._running = True
        self._capture_enabled = capture_enabled
        self._last_media_time = time.monotonic()

        self._ws_reader_task = asyncio.create_task(self._ws_reader_loop())
        self._playback_task = asyncio.create_task(self._playback_loop())

        log.info(
            "TwilioCallBridge started (stream_sid=%s, capture_enabled=%s)",
            self._stream_sid,
            capture_enabled,
        )

    async def stop(self) -> None:
        """Shutdown: cancel tasks, drain queues."""
        if not self._running:
            return
        self._running = False

        for task in [self._ws_reader_task, self._playback_task]:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._drain_queues()

        # Signal the WS handler so it can return and close the WebSocket
        if self._bridge_done is not None:
            self._bridge_done.set()

        if self._pb_pacing_resets or self._pb_tail_flushes:
            s = self.stats()
            log.info(
                "AUDIO_UNDERRUN phone playback (stream_sid=%s): pacing_resets=%d "
                "tail_flushes=%d drift_max_s=%.4f drift_mean_s=%s",
                self._stream_sid,
                self._pb_pacing_resets,
                self._pb_tail_flushes,
                s["drift_max_s"],
                "n/a" if s["drift_mean_s"] is None else f"{s['drift_mean_s']:.4f}",
            )

        # Flush and close debug capture files if open.
        for f in (self._dump_tts, self._dump_sent):
            if f is not None:
                try:
                    f.flush()
                    f.close()
                except Exception:  # pragma: no cover - debug aid only
                    pass
        self._dump_tts = None
        self._dump_sent = None

        log.info("TwilioCallBridge stopped (stream_sid=%s)", self._stream_sid)

    def enable_capture(self) -> None:
        """Enable audio capture (called after models are ready)."""
        self._capture_enabled = True
        log.info("Twilio capture enabled (stream_sid=%s)", self._stream_sid)

    @property
    def is_healthy(self) -> bool:
        """Running, WS connected, and received media within timeout."""
        if not self._running:
            return False

        # Check WebSocket state
        try:
            from starlette.websockets import WebSocketState

            if hasattr(self._ws, "client_state"):
                if self._ws.client_state == WebSocketState.DISCONNECTED:
                    return False
        except (ImportError, AttributeError):
            pass

        # Check media timeout
        if time.monotonic() - self._last_media_time > HEALTH_TIMEOUT_S:
            return False

        return True

    def stats(self) -> dict:
        """Read-only snapshot of bridge observability counters. Never raises."""
        mean = self._pb_drift_sum / self._pb_drift_samples if self._pb_drift_samples else None
        return {
            "pacing_resets": self._pb_pacing_resets,
            "tail_flushes": self._pb_tail_flushes,
            "capture_put_full": self._dbg_put_full,
            "drop_mute": self._dbg_drop_mute,
            "drop_disabled": self._dbg_drop_disabled,
            "drift_max_s": self._pb_drift_max,
            "drift_mean_s": mean,
        }

    # -- Internal helpers ------------------------------------------------------

    def _drain_queues(self) -> None:
        """Discard all buffered audio in both queues."""
        for q in [self._capture_q, self._playback_q]:
            try:
                while True:
                    q.async_q.get_nowait()
            except asyncio.QueueEmpty:
                pass

    def _fire_disconnect(self, reason: str) -> None:
        """Fire on_disconnect exactly once, even if both loops exit."""
        if self._disconnect_fired or not self.on_disconnect:
            return
        self._disconnect_fired = True
        asyncio.create_task(self.on_disconnect(reason))

    # -- WS reader loop --------------------------------------------------------

    async def _ws_reader_loop(self) -> None:
        """Single task that reads all WS messages and dispatches media to capture."""
        try:
            async for raw in self._ws.iter_text():
                if not self._running:
                    break

                msg = json.loads(raw)
                event = msg.get("event")

                if event == "media":
                    self._last_media_time = time.monotonic()
                    self._process_media(msg)

                elif event == "stop":
                    log.info("Twilio stream stopped (stream_sid=%s)", self._stream_sid)
                    self._running = False
                    self._fire_disconnect("twilio_stop")
                    break

        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.error("WS reader error (stream_sid=%s): %s", self._stream_sid, e)
        finally:
            if self._running:
                self._running = False
                self._fire_disconnect("ws_closed")

    def _process_media(self, msg: dict) -> None:
        """Decode mulaw, resample to 16kHz, AGC, chunk to 512, enqueue.

        # TODO: At high concurrency (5+ calls), consider running _process_media
        # in an executor to avoid blocking the event loop. Each call processes
        # ~50 chunks/sec and each chunk takes <1ms, so this is fine for 2-4 calls.
        """
        payload_b64 = msg["media"]["payload"]
        mulaw_bytes = base64.b64decode(payload_b64)

        # Decode mulaw -> int16 PCM at 8kHz
        pcm_int16 = ulaw_to_pcm16(mulaw_bytes)
        pcm_f32 = int16_to_float32(pcm_int16)

        # Resample 8kHz -> 16kHz
        tensor = torch.from_numpy(pcm_f32).unsqueeze(0)
        resampled = self._capture_resampler(tensor)
        pcm_16k = resampled.squeeze(0).numpy()

        # Discard if capture is disabled (but still update last_media_time above)
        if not self._capture_enabled:
            self._dbg_drop_disabled += 1
            self._dbg_maybe_log()
            return

        # Feed recorder BEFORE AGC (AGC levels are too hot for recording)
        if self._recorder:
            self._recorder.feed_capture(pcm_16k)

        # AGC
        pcm_16k = self._agc.process(pcm_16k)

        # Monitor tap
        if self._monitor_subscribers:
            self._notify_monitors(AUDIO_TYPE_CALLER, pcm_16k)

        # Echo suppression: discard during AI speech
        if (
            getattr(self._config, "mute_capture_during_playback", True)
            and self._state.state == AgentState.SPEAKING
        ):
            self._dbg_drop_mute += 1
            self._dbg_maybe_log()
            return

        # Accumulate and emit 512-sample chunks (preserve residual buffer)
        self._capture_buffer = np.concatenate([self._capture_buffer, pcm_16k])
        while len(self._capture_buffer) >= CHUNK_TARGET:
            chunk = self._capture_buffer[:CHUNK_TARGET]
            self._capture_buffer = self._capture_buffer[CHUNK_TARGET:]
            try:
                self._capture_q.async_q.put_nowait(chunk)
                self._dbg_put_ok += 1
            except asyncio.QueueFull:
                self._dbg_put_full += 1
        self._dbg_maybe_log()

    # -- Playback loop ---------------------------------------------------------

    async def _send_comfort_frame(self) -> None:
        """Send one 20ms frame of band-limited comfort noise, sliced from the
        pre-shaped μ-law loop and cycled.

        Keeps the line from dropping to absolute digital silence between turns.
        Self-paced by the caller (one frame per COMFORT_FRAME_S). Deliberately
        bypasses speech pacing (start_time/bytes_written) and the recorder/monitor
        taps — comfort noise isn't AI speech. Best-effort; never raises into the
        playback loop."""
        buf = self._comfort_buf
        if not buf:
            return
        try:
            i = self._comfort_idx
            frame = buf[i : i + COMFORT_FRAME_SAMPLES]  # 160 μ-law bytes (buffer is frame-aligned)
            self._comfort_idx = (i + COMFORT_FRAME_SAMPLES) % len(buf)
            payload = base64.b64encode(frame).decode("ascii")
            await self._ws.send_json(
                {
                    "event": "media",
                    "streamSid": self._stream_sid,
                    "media": {"payload": payload},
                }
            )
        except Exception as e:  # pragma: no cover - best-effort
            log.debug("comfort-noise send failed (stream_sid=%s): %s", self._stream_sid, e)

    async def _handle_barge_in(self, clear_sent: bool) -> bool:
        """Barge-in pass: send the one-shot 'clear' and drain the playback queue.
        Returns the updated ``clear_sent`` guard. Verbatim relocation of the head
        of the barge-in branch — same statements, same order. The caller keeps the
        pending/pacing resets and the 0.05s back-off sleep in their original
        position so nothing about timing or carry-byte handling changes."""
        # Send clear only once per barge-in event
        if not clear_sent:
            try:
                await self._ws.send_json(
                    {
                        "event": "clear",
                        "streamSid": self._stream_sid,
                    }
                )
            except Exception:
                pass
            clear_sent = True

        # Drain the playback queue and discard any pending carry bytes
        try:
            while True:
                self._playback_q.async_q.get_nowait()
        except asyncio.QueueEmpty:
            pass
        return clear_sent

    async def _stream_comfort_noise_until_audio(self) -> None:
        """Comfort noise: keep the line alive between turns so the call
        doesn't feel like it toggles on/off. Stream 20ms low-level
        frames ONLY while not actively speaking (never blip inside a
        TTS burst) and not mid-barge-in; exit the instant real audio
        is queued, the agent starts speaking, or we shut down.

        Verbatim relocation of the inter-turn comfort loop — same while
        condition, same per-frame send + COMFORT_FRAME_S pacing sleep."""
        while (
            self._comfort_noise
            and self._running
            and self._state.state != AgentState.SPEAKING
            and not self._state.stop_playback.is_set()
            and self._playback_q.async_q.qsize() == 0
        ):
            await self._send_comfort_frame()
            await asyncio.sleep(COMFORT_FRAME_S)

    async def _apply_pacing(self, start_time: float | None, bytes_written: int) -> float:
        """Absolute-time pacing for one 160-byte frame (reset on barge-in drain).
        Computes the expected send time from the byte schedule, records read-only
        drift, and sleeps the residual delay. Returns the (possibly newly set)
        ``start_time``. Verbatim relocation — same arithmetic, same drift sampling,
        same ``if delay > 0`` sleep."""
        now = asyncio.get_event_loop().time()
        if start_time is None:
            start_time = now
        expected = start_time + bytes_written / MULAW_RATE
        delay = expected - now
        # Observe pacing drift (read-only; does not affect delay/sleep).
        drift = now - expected
        if drift > self._pb_drift_max:
            self._pb_drift_max = drift
        self._pb_drift_sum += drift
        self._pb_drift_samples += 1
        if delay > 0:
            await asyncio.sleep(delay)
        return start_time

    def _tap_and_resample(self, audio: np.ndarray) -> np.ndarray:
        """Best-effort debug/monitor/recorder taps, then resample 24kHz f32 ->
        8kHz f32. Returns the 8kHz float32 PCM. Verbatim relocation of the
        pre-encode side-effect block — same statements, same order, same
        resampling math. Pure synchronous side-effects; no awaits, so it cannot
        perturb playback pacing."""
        # Debug tap: dump the pre-bridge TTS feed (24k) exactly as
        # pulled from the playback queue. Best-effort, never break call.
        if self._dump_tts is not None:
            try:
                self._dump_tts.write(np.asarray(audio, dtype=np.float32).tobytes())
            except Exception:  # pragma: no cover - debug aid only
                pass

        # Monitor tap: send AI audio to operator subscribers
        if self._monitor_subscribers:
            self._notify_monitors(AUDIO_TYPE_AI, audio)

        # Feed recorder at 16kHz before resampling
        if self._recorder:
            rec_tensor = torch.from_numpy(audio).unsqueeze(0)
            rec_16k = self._recording_resampler(rec_tensor).squeeze(0).numpy()
            self._recorder.feed_playback(rec_16k)

        # Resample 24kHz f32 -> 8kHz f32
        tensor = torch.from_numpy(audio).unsqueeze(0)
        pcm_8k_f = self._playback_resampler(tensor).squeeze(0).numpy()

        # Debug tap: dump the post-resample 8k PCM actually sent to Twilio.
        if self._dump_sent is not None:
            try:
                self._dump_sent.write(np.asarray(pcm_8k_f, dtype=np.float32).tobytes())
            except Exception:  # pragma: no cover - debug aid only
                pass

        return pcm_8k_f

    async def _handle_playback_gap(
        self, start_time: float | None, bytes_written: int, pending: bytes
    ) -> tuple[float | None, int, bytes]:
        """Gap between TTS segments (playback queue starved for >100ms): flush any
        pending carry as a padded tail frame, reset pacing, then stream comfort
        noise until real audio is queued. Returns the new
        ``(start_time, bytes_written, pending)``. Verbatim relocation of the
        ``except TimeoutError`` body — same statements, same order, same pacing
        arithmetic and sleeps."""
        # Gap between TTS segments — flush any pending carry, then reset pacing
        if pending:
            self._pb_tail_flushes += 1
            # Pad the tail frame to 160 bytes with mulaw silence
            tail = pending + b"\xff" * (160 - len(pending))
            pending = b""
            payload = base64.b64encode(tail).decode("ascii")
            msg = {
                "event": "media",
                "streamSid": self._stream_sid,
                "media": {"payload": payload},
            }
            now = asyncio.get_event_loop().time()
            if start_time is None:
                start_time = now
            expected = start_time + bytes_written / MULAW_RATE
            delay = expected - now
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                await self._ws.send_json(msg)
            except Exception as e:
                log.warning("Playback WS send failed (tail): %s", e)
            bytes_written += 160
        if start_time is not None:
            self._pb_pacing_resets += 1
            start_time = None
            bytes_written = 0
        await self._stream_comfort_noise_until_audio()
        return start_time, bytes_written, pending

    async def _playback_loop(self) -> None:
        """Dequeue TTS audio, resample to 8kHz mulaw, send via WS with pacing."""
        start_time: float | None = None
        bytes_written = 0  # total mulaw bytes sent since last pacing reset
        clear_sent = False  # guard against repeated clear messages per barge-in
        pending = b""  # leftover mulaw bytes < 160 carried across chunks

        try:
            while self._running:
                # Check for barge-in
                if self._state.stop_playback.is_set():
                    clear_sent = await self._handle_barge_in(clear_sent)
                    pending = b""

                    # Reset pacing
                    start_time = None
                    bytes_written = 0
                    await asyncio.sleep(0.05)  # back off while waiting for clear
                    continue
                else:
                    clear_sent = False  # reset for next barge-in

                # Get next audio chunk from pipeline
                try:
                    audio = await asyncio.wait_for(
                        self._playback_q.async_q.get(),
                        timeout=0.1,
                    )
                except TimeoutError:
                    start_time, bytes_written, pending = await self._handle_playback_gap(
                        start_time, bytes_written, pending
                    )
                    continue

                # Tap (dump/monitor/recorder) + resample 24k f32 -> 8k f32
                pcm_8k_f = self._tap_and_resample(audio)

                # Convert to int16 then encode mulaw; prepend any leftover carry bytes
                pcm_8k_int16 = float32_to_int16(pcm_8k_f)
                mulaw_bytes = pending + pcm16_to_ulaw(pcm_8k_int16)
                pending = b""

                # Send only COMPLETE 160-byte frames; carry the remainder (<160) forward
                log.debug("Playback: sending %d mulaw bytes to Twilio", len(mulaw_bytes))
                n_complete = (len(mulaw_bytes) // 160) * 160
                for i in range(0, n_complete, 160):
                    if not self._running:
                        break

                    chunk = mulaw_bytes[i : i + 160]  # always exactly 160 bytes

                    payload = base64.b64encode(chunk).decode("ascii")
                    msg = {
                        "event": "media",
                        "streamSid": self._stream_sid,
                        "media": {"payload": payload},
                    }

                    # Absolute-time pacing (reset on barge-in drain)
                    start_time = await self._apply_pacing(start_time, bytes_written)

                    try:
                        await self._ws.send_json(msg)
                    except Exception as e:
                        log.warning("Playback WS send failed: %s", e)
                        break

                    bytes_written += 160

                # Save trailing bytes (< 160) for the next iteration
                pending = mulaw_bytes[n_complete:]

        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.error("Playback loop error (stream_sid=%s): %s", self._stream_sid, e)
        finally:
            if self._running:
                self._running = False
                self._fire_disconnect("playback_died")
