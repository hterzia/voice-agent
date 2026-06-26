#!/usr/bin/env python3
"""End-to-end WebUI test for the voice agent pipeline.

Tests the full browser flow: WebRTC audio -> VAD -> ASR -> LLM -> TTS -> WebRTC playback.

Modes:
  monitor (default)  Connect via WebSocket, watch pipeline events while you talk
                     through the browser UI. Validates state transitions, transcripts,
                     and latency for each conversational turn.

  autonomous         Fully automated multi-turn conversation: generates speech via
                     TTS, sends it through WebRTC (acting as a browser), validates
                     state transitions, ASR transcription, LLM response content,
                     TTS audio playback, and latency for each turn.

Requires:
  - Running model servers:  docker compose up -d
  - Running app:            python -m src.main --web --port 8088

Examples:
  python scripts/e2e/test_webui_e2e.py                            # Monitor mode
  python scripts/e2e/test_webui_e2e.py --autonomous               # Full auto conversation
  python scripts/e2e/test_webui_e2e.py --autonomous --turns 2     # Fewer turns
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import ssl
import sys
import time
from dataclasses import dataclass, field

import httpx
import numpy as np

# Optional: aiortc for autonomous mode
try:
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.mediastreams import AudioStreamTrack
    from av import AudioFrame

    HAS_AIORTC = True
except ImportError:
    HAS_AIORTC = False

# Optional: websockets for monitor
try:
    import websockets
    import websockets.exceptions

    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False

log = logging.getLogger(__name__)


# ── Conversation script ──────────────────────────────────────────────────

CONVERSATION_SCRIPT: list[dict] = [
    {
        "say": "Hello, how are you doing today?",
        "asr_expect": ["hello", "how are you"],
        "response_expect": [
            "hello",
            "hi",
            "hey",
            "good",
            "great",
            "doing",
            "fine",
            "well",
            "thank",
        ],
        "description": "Greeting - agent should respond conversationally",
    },
    {
        "say": "What is two plus two?",
        "asr_expect": ["two", "plus"],
        "response_expect": ["four", "4"],
        "description": "Simple math - agent should answer correctly",
    },
    {
        "say": "Can you tell me a very short joke?",
        "asr_expect": ["joke"],
        "response_expect": None,  # Any non-empty response is fine
        "description": "Open-ended request - agent should give some response",
    },
]


# ── SSL context (self-signed certs) ──────────────────────────────────────


def _ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


# ── Data structures ──────────────────────────────────────────────────────


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class TurnReport:
    """Events collected during one conversational turn."""

    states: list[str] = field(default_factory=list)
    user_text: str = ""
    agent_text: str = ""
    latency: dict = field(default_factory=dict)
    vad_peaks: list[float] = field(default_factory=list)
    audio_frames_received: int = 0
    tts_transcription: str = ""  # ASR of the received TTS audio (WebRTC round-trip)
    tts_direct_transcription: str = ""  # ASR of directly generated TTS audio (no WebRTC)
    start_time: float = 0
    end_time: float = 0

    def checks(
        self,
        asr_expect: list[str] | None = None,
        response_expect: list[str] | None = None,
    ) -> list[CheckResult]:
        """Validate this turn. Optional keyword expectations for ASR and response."""
        results = []

        # 1. State transitions
        required = ["PROCESSING", "THINKING", "SPEAKING"]
        seen = [s for s in self.states if s in required + ["LISTENING"]]
        results.append(
            CheckResult(
                "State flow",
                all(s in self.states for s in required),
                f"{' -> '.join(seen) or '(none)'}",
            )
        )

        # 2. VAD detected speech
        peak = max(self.vad_peaks) if self.vad_peaks else 0.0
        results.append(
            CheckResult(
                "VAD speech detected",
                peak > 0.5,
                f"peak={peak:.2f}" if self.vad_peaks else "no VAD events",
            )
        )

        # 3. ASR transcript
        asr_ok = bool(self.user_text.strip())
        asr_detail = f'"{self.user_text}"' if self.user_text else "empty"
        if asr_ok and asr_expect:
            lower = self.user_text.lower()
            matched = [kw for kw in asr_expect if kw.lower() in lower]
            asr_ok = len(matched) > 0
            asr_detail += (
                f" (matched: {matched})" if matched else f" (expected any of: {asr_expect})"
            )
        results.append(CheckResult("ASR transcript", asr_ok, asr_detail))

        # 4. LLM response non-empty
        agent_preview = (
            self.agent_text[:100] + "..." if len(self.agent_text) > 100 else self.agent_text
        )
        results.append(
            CheckResult(
                "LLM response",
                bool(self.agent_text.strip()),
                f'"{agent_preview}"' if self.agent_text else "empty",
            )
        )

        # 5. Response content validation
        if response_expect is not None and self.agent_text.strip():
            lower = self.agent_text.lower()
            matched = [kw for kw in response_expect if kw.lower() in lower]
            results.append(
                CheckResult(
                    "Response relevance",
                    len(matched) > 0,
                    f"matched: {matched}" if matched else f"expected any of: {response_expect}",
                )
            )

        # 6. TTS audio received
        results.append(
            CheckResult(
                "TTS audio received",
                self.audio_frames_received > 0,
                f"{self.audio_frames_received} frames"
                if self.audio_frames_received > 0
                else "no audio",
            )
        )

        # 7. TTS audio legibility (round-trip: TTS audio -> ASR -> compare with agent text)
        if self.tts_transcription and self.agent_text.strip():
            overlap = _word_overlap(self.agent_text, self.tts_transcription)
            results.append(
                CheckResult(
                    "TTS audio legible",
                    overlap >= 0.4,
                    f'{overlap:.0%} word overlap — ASR heard: "{self.tts_transcription}"',
                )
            )
        elif (
            self.audio_frames_received > 0
            and self.agent_text.strip()
            and not self.tts_transcription
        ):
            results.append(
                CheckResult(
                    "TTS audio legible",
                    False,
                    "could not transcribe received audio",
                )
            )

        # 8. Direct TTS legibility (TTS -> ASR, no WebRTC)
        if self.tts_direct_transcription and self.agent_text.strip():
            overlap = _word_overlap(self.agent_text, self.tts_direct_transcription)
            results.append(
                CheckResult(
                    "TTS legible (direct)",
                    overlap >= 0.4,
                    f'{overlap:.0%} word overlap — ASR heard: "{self.tts_direct_transcription}"',
                )
            )

        # 9. Latency (values are in seconds from LatencyTracker)
        if self.latency:
            total = self.latency.get("total", 0)
            results.append(
                CheckResult(
                    "Latency",
                    total > 0,
                    f"total={total * 1000:.0f}ms",
                )
            )

        return results


# ── Word overlap for legibility check ─────────────────────────────────────


def _word_overlap(reference: str, hypothesis: str) -> float:
    """Fraction of reference words found in hypothesis (case-insensitive).

    Simple bag-of-words overlap. Not a proper WER metric, but sufficient
    to check if the TTS audio is legible (i.e. ASR can understand it).
    """
    import re

    ref_words = set(re.findall(r"[a-z']+", reference.lower()))
    hyp_words = set(re.findall(r"[a-z']+", hypothesis.lower()))
    if not ref_words:
        return 1.0 if not hyp_words else 0.0
    return len(ref_words & hyp_words) / len(ref_words)


async def transcribe_audio(audio_48k: np.ndarray) -> str:
    """Run 48kHz audio through the ASR server and return the transcript."""
    import torch
    import torchaudio

    from src.asr.qwen3 import Qwen3ASR

    # Resample 48kHz -> 16kHz for ASR
    tensor = torch.from_numpy(audio_48k).unsqueeze(0)
    audio_16k = torchaudio.transforms.Resample(48000, 16000)(tensor).squeeze(0).numpy()

    asr = Qwen3ASR(base_url="http://localhost:8003")
    await asr.start_stream()
    await asr.feed_audio(audio_16k)
    result = await asr.finalize()
    await asr.close()
    return result.strip()


def save_wav(audio: np.ndarray, sample_rate: int, path: str):
    """Save float32 audio to a 16-bit WAV file."""
    import wave

    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


async def direct_tts_legibility(
    text: str, tts, save_dir: str | None = None, turn_num: int = 0
) -> str:
    """Test TTS legibility directly: text -> TTS -> ASR -> compare.

    Bypasses WebRTC/Opus entirely. Generates audio via TTS, runs it through
    ASR, and returns the ASR transcript. This isolates TTS audio quality
    from transport issues.
    """
    import torch
    import torchaudio

    from src.asr.qwen3 import Qwen3ASR

    # Generate TTS audio (24kHz)
    chunks = []
    async for pcm in tts.synthesize_stream(text):
        chunks.append(pcm)
    if not chunks:
        return ""

    audio_24k = np.concatenate(chunks)

    # Save if requested
    if save_dir:
        import os

        os.makedirs(save_dir, exist_ok=True)
        save_wav(audio_24k, 24000, os.path.join(save_dir, f"turn_{turn_num}_tts_direct.wav"))

    # Resample 24kHz -> 16kHz for ASR
    tensor = torch.from_numpy(audio_24k).unsqueeze(0)
    audio_16k = torchaudio.transforms.Resample(24000, 16000)(tensor).squeeze(0).numpy()

    asr = Qwen3ASR(base_url="http://localhost:8003")
    await asr.start_stream()
    await asr.feed_audio(audio_16k)
    result = await asr.finalize()
    await asr.close()
    return result.strip()


# ── WebSocket Pipeline Monitor ───────────────────────────────────────────


class PipelineMonitor:
    """Monitors WebSocket events from the voice agent and collects turn data.

    Tracks individual "sub-turns" (VAD may split one utterance into multiple)
    and provides a settled-state detector for the autonomous mode.
    """

    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.current_turn: TurnReport = TurnReport()
        self.turns: list[TurnReport] = []
        self._turn_complete = asyncio.Event()
        self._last_event_time: float = 0
        self._ws = None

    async def connect(self):
        self._ws = await websockets.connect(
            self.ws_url,
            ssl=_ssl_ctx(),
            ping_interval=20,
            ping_timeout=10,
        )
        self.current_turn = TurnReport(start_time=time.time())
        self._last_event_time = time.time()
        print(f"   Connected to {self.ws_url}")

    async def listen_forever(self):
        try:
            async for raw in self._ws:
                data = json.loads(raw)
                self._handle_event(data)
        except websockets.exceptions.ConnectionClosed:
            log.info("WebSocket closed")
        except asyncio.CancelledError:
            pass

    async def wait_for_turn(self, timeout: float = 60) -> TurnReport | None:
        """Wait for one complete turn (SPEAKING -> LISTENING)."""
        self._turn_complete.clear()
        try:
            await asyncio.wait_for(self._turn_complete.wait(), timeout=timeout)
        except TimeoutError:
            print("   Timed out waiting for turn completion")
            return None
        return self.turns[-1] if self.turns else None

    async def wait_until_settled(
        self, idle_seconds: float = 4.0, timeout: float = 90
    ) -> list[TurnReport]:
        """Wait until pipeline has been idle (LISTENING, no events) for idle_seconds.

        Returns all turns completed since this method was called.
        VAD may split one utterance into multiple sub-turns, so this aggregates them.
        """
        baseline = len(self.turns)
        deadline = time.time() + timeout
        last_check_turns = baseline

        while time.time() < deadline:
            await asyncio.sleep(0.5)

            # Check if new turns completed since last check
            if len(self.turns) > last_check_turns:
                last_check_turns = len(self.turns)
                continue  # Reset idle timer — still active

            idle_for = time.time() - self._last_event_time
            latest_state = self.current_turn.states[-1] if self.current_turn.states else None

            # Normal settle: pipeline returned to LISTENING and quiet
            if latest_state in ("LISTENING", None):
                if idle_for >= idle_seconds and len(self.turns) > baseline:
                    break

            # Dead connection: no events for a long time while stuck in another
            # state (e.g. SPEAKING when WebRTC died). Treat as settled.
            if idle_for >= 10 and len(self.turns) > baseline:
                log.info(
                    "No events for %.0fs (state=%s), treating as settled", idle_for, latest_state
                )
                break

        return self.turns[baseline:]

    async def close(self):
        if self._ws:
            await self._ws.close()

    def reset(self):
        """Reset state for a new intended turn."""
        self.current_turn = TurnReport(start_time=time.time())
        self._turn_complete.clear()

    def _finalize_turn(self):
        self.current_turn.end_time = time.time()
        self.turns.append(self.current_turn)
        self._turn_complete.set()
        self.current_turn = TurnReport(start_time=time.time())

    def _handle_event(self, data: dict):
        msg_type = data.get("type")
        turn = self.current_turn

        # Track event timing for settled detection (ignore vad_level — too frequent)
        if msg_type != "vad_level":
            self._last_event_time = time.time()

        if msg_type == "state":
            state = data["value"].upper()
            prev_states = list(turn.states)
            turn.states.append(state)
            ts = time.strftime("%H:%M:%S")
            print(f"   [{ts}] State: {state}")

            if state == "LISTENING" and "SPEAKING" in prev_states:
                self._finalize_turn()
                self.current_turn.states.append("LISTENING")

        elif msg_type == "transcript":
            role, text = data["role"], data["text"]
            ts = time.strftime("%H:%M:%S")
            if role == "user":
                turn.user_text = text
                print(f'   [{ts}] User: "{text}"')
            elif role == "agent":
                turn.agent_text = text
                preview = text[:120] + "..." if len(text) > 120 else text
                print(f'   [{ts}] Agent: "{preview}"')

        elif msg_type == "latency":
            turn.latency = data.get("data", {})
            report = turn.latency
            ts = time.strftime("%H:%M:%S")
            parts = []
            for key, label in (
                ("vad_end_to_asr_done", "vad->asr"),
                ("asr_done_to_llm_start", "asr->llm"),
                ("llm_start_to_llm_first_token", "llm_ttft"),
                ("tts_start_to_tts_first_audio", "tts_ttfa"),
                ("total", "total"),
            ):
                if key in report:
                    parts.append(f"{label}={report[key] * 1000:.0f}ms")
            print(f"   [{ts}] Latency: {', '.join(parts)}")

        elif msg_type == "vad_level":
            turn.vad_peaks.append(data["value"])

        elif msg_type == "health":
            status = {k: v for k, v in data.items() if k != "type"}
            ts = time.strftime("%H:%M:%S")
            print(f"   [{ts}] Health: {status}")


# ── Dynamic WebRTC Audio Track ───────────────────────────────────────────


class ConversationAudioTrack(AudioStreamTrack):
    """WebRTC audio track that plays queued speech segments with silence between.

    Behaves like a browser mic: silence when idle, speech when audio is queued.
    """

    kind = "audio"

    def __init__(self):
        super().__init__()
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._current: np.ndarray | None = None
        self._pos = 0
        self._frame_size = 960  # 20ms at 48kHz
        self._pts = 0
        self._start_time: float | None = None

    def send_audio(self, audio_48k: np.ndarray):
        self._queue.put_nowait(audio_48k.astype(np.float32))

    async def recv(self) -> AudioFrame:
        if self._start_time is None:
            self._start_time = time.monotonic()
        expected = self._pts / 48000
        elapsed = time.monotonic() - self._start_time
        if expected > elapsed:
            await asyncio.sleep(expected - elapsed)

        if self._current is None or self._pos >= len(self._current):
            try:
                self._current = self._queue.get_nowait()
                self._pos = 0
            except asyncio.QueueEmpty:
                self._current = None

        if self._current is not None and self._pos < len(self._current):
            end = self._pos + self._frame_size
            chunk = self._current[self._pos : end]
            if len(chunk) < self._frame_size:
                chunk = np.pad(chunk, (0, self._frame_size - len(chunk)))
            self._pos = end
        else:
            chunk = np.zeros(self._frame_size, dtype=np.float32)

        pcm_int16 = (chunk * 32767).clip(-32768, 32767).astype(np.int16)
        frame = AudioFrame(format="s16", layout="mono", samples=self._frame_size)
        frame.sample_rate = 48000
        frame.pts = self._pts
        self._pts += self._frame_size
        frame.planes[0].update(pcm_int16.tobytes())
        return frame


# ── WebRTC connection manager ────────────────────────────────────────────


class WebRTCSession:
    """Manages a WebRTC connection with auto-reconnection.

    When the connection drops (aiortc drops after ~25s on localhost), it
    automatically reconnects. This is critical because the server's
    PlaybackAudioTrack stops consuming the playback queue when the connection
    dies, which blocks the orchestrator's _speak() method. Reconnecting
    quickly creates a new consumer and unblocks the pipeline.
    """

    def __init__(self, base_url: str):
        self._base_url = base_url
        self.pc: RTCPeerConnection | None = None
        self.audio_track: ConversationAudioTrack | None = None
        self.playback_frames = 0
        self._turn_frames = 0
        self._turn_audio: list[np.ndarray] = []  # recorded audio for round-trip ASR
        self._playback_task: asyncio.Task | None = None
        self._auto_reconnect = False
        self._reconnect_lock = asyncio.Lock()

    @property
    def turn_frames(self) -> int:
        return self._turn_frames

    @property
    def turn_audio(self) -> np.ndarray | None:
        """Return concatenated audio captured this turn (48kHz float32), or None."""
        if not self._turn_audio:
            return None
        return np.concatenate(self._turn_audio)

    def reset_turn(self):
        self._turn_frames = 0
        self._turn_audio.clear()

    @property
    def connected(self) -> bool:
        return self.pc is not None and self.pc.connectionState == "connected"

    async def connect(self) -> bool:
        """Create a new WebRTC connection. Returns True on success."""
        async with self._reconnect_lock:
            return await self._do_connect()

    async def _do_connect(self) -> bool:
        # Clean up old connection without triggering auto-reconnect
        old_auto = self._auto_reconnect
        self._auto_reconnect = False
        if self.pc is not None:
            if self._playback_task:
                self._playback_task.cancel()
                try:
                    await self._playback_task
                except (asyncio.CancelledError, Exception):
                    pass
            try:
                await self.pc.close()
            except Exception:
                pass
            self.pc = None
        self._auto_reconnect = old_auto

        pc = RTCPeerConnection()
        # Always create a fresh audio track — reusing one across connections
        # corrupts pts/timestamps and garbles audio.
        self.audio_track = ConversationAudioTrack()
        pc.addTrack(self.audio_track)

        @pc.on("track")
        def on_track(track):
            if track.kind == "audio":
                self._playback_task = asyncio.ensure_future(self._consume_playback(track))

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        async with httpx.AsyncClient(verify=False) as client:
            r = await client.post(
                f"{self._base_url}/rtc/offer",
                json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
                timeout=10,
            )
            answer = r.json()

        await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))

        connected_event = asyncio.Event()

        @pc.on("connectionstatechange")
        async def on_state():
            state = pc.connectionState
            print(f"   WebRTC state: {state}")
            if state == "connected":
                connected_event.set()
            elif state in ("closed", "failed") and self._auto_reconnect:
                # Auto-reconnect to keep the playback queue consumer alive
                asyncio.ensure_future(self._handle_disconnect())

        try:
            await asyncio.wait_for(connected_event.wait(), timeout=10)
            self.pc = pc
            return True
        except TimeoutError:
            print(f"   WebRTC timed out (state={pc.connectionState})")
            return False

    async def _handle_disconnect(self):
        """Auto-reconnect when connection drops."""
        if self._reconnect_lock.locked():
            return  # Already reconnecting
        await asyncio.sleep(0.3)
        print("   WebRTC dropped, auto-reconnecting...")
        async with self._reconnect_lock:
            await self._do_connect()

    async def close(self):
        self._auto_reconnect = False
        if self._playback_task:
            self._playback_task.cancel()
            try:
                await self._playback_task
            except (asyncio.CancelledError, Exception):
                pass
        if self.pc:
            try:
                await self.pc.close()
            except Exception:
                pass
            self.pc = None
        self.audio_track = None

    async def _consume_playback(self, track):
        while True:
            try:
                frame = await asyncio.wait_for(track.recv(), timeout=120)
                raw = frame.to_ndarray().flatten()
                # Normalize to float32 [-1, 1] based on actual dtype
                if raw.dtype in (np.int16, np.int32):
                    audio = raw.astype(np.float32) / 32768.0
                else:
                    audio = raw.astype(np.float32)
                energy = float(np.mean(audio**2))
                if energy > 1e-6:
                    self.playback_frames += 1
                    self._turn_frames += 1
                    self._turn_audio.append(audio.copy())
            except asyncio.CancelledError:
                break
            except Exception:
                break


# ── Audio generation ─────────────────────────────────────────────────────


async def text_to_audio_48k(text: str, tts) -> np.ndarray:
    """Synthesize text to 48kHz audio ready for WebRTC."""
    import torch
    import torchaudio

    chunks = []
    async for pcm in tts.synthesize_stream(text):
        chunks.append(pcm)

    if not chunks:
        raise RuntimeError(f"TTS produced no audio for: {text!r}")

    audio_24k = np.concatenate(chunks)
    tensor = torch.from_numpy(audio_24k).unsqueeze(0)
    resampler = torchaudio.transforms.Resample(24000, 48000)
    audio_48k = resampler(tensor).squeeze(0).numpy()

    # Pad with silence: 0.5s before for clean onset, 20s after to keep the
    # WebRTC connection alive through the entire pipeline processing window.
    # Without enough post-silence, the audio track runs out of data, aiortc
    # drops the connection, the server's playback consumer dies, the bounded
    # playback queue (maxsize=50) fills up, and the orchestrator blocks on
    # put() — delaying the transcript by ~60s.
    pre = np.zeros(int(48000 * 0.5), dtype=np.float32)
    post = np.zeros(int(48000 * 20), dtype=np.float32)
    return np.concatenate([pre, audio_48k, post])


async def prepare_conversation(script: list[dict]) -> list[tuple[dict, np.ndarray]]:
    """Pre-generate all speech audio for the conversation script."""
    from src.tts.qwen3_tts import Qwen3TTS

    tts = Qwen3TTS(
        base_url="http://localhost:8013",
        voice="hrag",
    )

    prepared = []
    for i, turn in enumerate(script):
        text = turn["say"]
        print(f'   [{i + 1}/{len(script)}] "{text}"')
        audio = await text_to_audio_48k(text, tts)
        dur = len(audio) / 48000
        print(f"           -> {dur:.1f}s audio")
        prepared.append((turn, audio))

    await tts.close()
    return prepared


# ── Aggregate sub-turns ──────────────────────────────────────────────────


def aggregate_sub_turns(sub_turns: list[TurnReport], audio_frames: int) -> TurnReport:
    """Merge multiple sub-turns (from VAD splitting) into one logical turn.

    Uses the LAST sub-turn's agent response (the most complete interaction)
    and merges all user transcripts, states, VAD data, and latencies.
    """
    if not sub_turns:
        return TurnReport()

    all_states = []
    all_user_texts = []
    all_vad = []
    last_agent = ""
    best_latency = {}
    t_start = sub_turns[0].start_time
    t_end = sub_turns[-1].end_time

    for st in sub_turns:
        all_states.extend(st.states)
        if st.user_text.strip():
            all_user_texts.append(st.user_text.strip())
        all_vad.extend(st.vad_peaks)
        if st.agent_text.strip():
            last_agent = st.agent_text
        if st.latency:
            best_latency = st.latency  # use latest latency report

    return TurnReport(
        states=all_states,
        user_text=" | ".join(all_user_texts),
        agent_text=last_agent,
        latency=best_latency,
        vad_peaks=all_vad,
        audio_frames_received=audio_frames,
        start_time=t_start,
        end_time=t_end or time.time(),
    )


# ── Health Check ─────────────────────────────────────────────────────────


async def check_health(base_url: str) -> dict | None:
    async with httpx.AsyncClient(verify=False) as client:
        try:
            r = await client.get(f"{base_url}/health", timeout=5)
            return r.json()
        except Exception as e:
            print(f"   ERROR: Cannot reach {base_url}/health -- {e}")
            return None


def print_health(health: dict) -> bool:
    all_ok = True
    for svc, ok in health.items():
        status = "PASS" if ok else "FAIL"
        print(f"   [{status}] {svc}")
        if not ok:
            all_ok = False
    return all_ok


# ── Monitor Mode ─────────────────────────────────────────────────────────


async def run_monitor(host: str, port: int):
    base_url = f"https://{host}:{port}"
    ws_url = f"wss://{host}:{port}/ws"

    if not HAS_WEBSOCKETS:
        print("ERROR: 'websockets' required. Install: pip install websockets")
        sys.exit(1)

    print("\n1. Checking server health...")
    health = await check_health(base_url)
    if health is None:
        return
    print_health(health)

    print("\n2. Monitoring pipeline events via WebSocket...")
    print(f"   Open https://{host}:{port} in your browser and start talking.")
    print("   Press Ctrl+C to stop and see results.\n")

    monitor = PipelineMonitor(ws_url)
    await monitor.connect()

    try:
        await monitor.listen_forever()
    except KeyboardInterrupt:
        pass
    finally:
        await monitor.close()

    _print_session_summary(monitor.turns)


def _print_session_summary(turns: list[TurnReport]):
    if not turns:
        print("\nNo complete turns captured.")
        return

    print(f"\n{'=' * 60}")
    print(f"Session Summary: {len(turns)} turn(s)")
    print(f"{'=' * 60}")

    total_checks = 0
    total_passed = 0

    for i, turn in enumerate(turns, 1):
        print(f"\n-- Turn {i} --")
        checks = turn.checks()
        for c in checks:
            status = "PASS" if c.passed else "FAIL"
            print(f"  [{status}] {c.name}: {c.detail}")
            total_checks += 1
            if c.passed:
                total_passed += 1

        if turn.latency:
            print("  Latency breakdown:")
            for key, label in (
                ("vad_end_to_asr_done", "vad->asr"),
                ("asr_done_to_llm_start", "asr->llm"),
                ("llm_start_to_llm_first_token", "llm_ttft"),
                ("tts_start_to_tts_first_audio", "tts_ttfa"),
                ("total", "total"),
            ):
                if key in turn.latency:
                    print(f"    {label}: {turn.latency[key] * 1000:.0f}ms")

    print(f"\n{'=' * 60}")
    verdict = "PASS" if total_passed == total_checks else "FAIL"
    print(f"[{verdict}] {total_passed}/{total_checks} checks passed")


# ── Autonomous Mode ──────────────────────────────────────────────────────


async def _run_autonomous_turn(
    i,
    script_turn,
    audio_48k,
    conversation,
    base_url,
    monitor,
    legibility_tts,
    turn_timeout,
    save_audio_dir,
    turn_results,
) -> int:
    """Run a single autonomous conversation turn; returns playback frames captured."""
    turn_num = i + 1
    say_text = script_turn["say"]
    audio_dur = len(audio_48k) / 48000

    print(f"   {'=' * 50}")
    print(f'   Turn {turn_num}/{len(conversation)}: "{say_text}" ({audio_dur:.1f}s)')
    print(f"   {'=' * 50}")

    # Fresh WebRTC per turn — aiortc connections drop after ~25s, so a
    # fresh one gives each turn a full window. Auto-reconnect keeps the
    # server's playback queue consumer alive if it drops mid-turn.
    rtc = WebRTCSession(base_url)
    if not await rtc.connect():
        print(f"   FATAL: Cannot establish WebRTC for turn {turn_num}")
        turn_results.append((script_turn, TurnReport()))
        return 0
    rtc._auto_reconnect = True
    await asyncio.sleep(0.5)

    # Queue audio
    rtc.audio_track.send_audio(audio_48k)

    # Wait until pipeline processes everything and settles
    sub_turns = await monitor.wait_until_settled(
        idle_seconds=4.0,
        timeout=turn_timeout,
    )

    if not sub_turns:
        print(f"   Pipeline did not settle within {turn_timeout}s")
        # Capture whatever partial state exists
        if monitor.current_turn.user_text or monitor.current_turn.agent_text:
            sub_turns = [monitor.current_turn]
            monitor.current_turn = TurnReport(start_time=time.time())

    # Aggregate sub-turns into one logical turn
    merged = aggregate_sub_turns(sub_turns, rtc.turn_frames)

    # Round-trip legibility check: run received TTS audio through ASR
    received = rtc.turn_audio
    if received is not None and len(received) > 4800 and merged.agent_text.strip():
        # Save audio to WAV if requested
        if save_audio_dir:
            import os

            os.makedirs(save_audio_dir, exist_ok=True)
            wav_path = os.path.join(save_audio_dir, f"turn_{turn_num}_tts.wav")
            save_wav(received, 48000, wav_path)
            print(f"   Saved TTS audio: {wav_path} ({len(received) / 48000:.1f}s)")
        try:
            print(f"   Transcribing received TTS audio ({len(received) / 48000:.1f}s)...")
            merged.tts_transcription = await transcribe_audio(received)
            print(f'   Round-trip ASR: "{merged.tts_transcription}"')
        except Exception as e:
            print(f"   Round-trip ASR failed: {e}")

    # Direct TTS legibility check (bypasses WebRTC — reliable)
    if merged.agent_text.strip():
        try:
            print("   Direct TTS legibility check...")
            merged.tts_direct_transcription = await direct_tts_legibility(
                merged.agent_text,
                legibility_tts,
                save_dir=save_audio_dir,
                turn_num=turn_num,
            )
            print(f'   Direct ASR: "{merged.tts_direct_transcription}"')
        except Exception as e:
            print(f"   Direct TTS check failed: {e}")

    turn_results.append((script_turn, merged))

    n_sub = len(sub_turns)
    if n_sub > 1:
        print(f"   (VAD split into {n_sub} sub-turns, aggregated)")

    # Cleanup this turn's connection
    rtc._auto_reconnect = False
    await rtc.close()

    # Gap between turns for pipeline to fully reset
    if i < len(conversation) - 1:
        await asyncio.sleep(2)

    return rtc.playback_frames


async def run_autonomous(
    host: str, port: int, num_turns: int, turn_timeout: float, save_audio_dir: str | None = None
):
    """Fully autonomous multi-turn conversation test.

    Flow per turn:
      1. Ensure WebRTC is connected (reconnect if dropped)
      2. Queue speech audio into the WebRTC track
      3. Wait until pipeline settles (handles VAD splitting into sub-turns)
      4. Aggregate all sub-turns into one logical turn
      5. Validate: ASR, LLM response content, TTS audio, latency
    """
    base_url = f"https://{host}:{port}"
    ws_url = f"wss://{host}:{port}/ws"

    if not HAS_AIORTC:
        print("ERROR: 'aiortc' required. Install: pip install aiortc")
        sys.exit(1)
    if not HAS_WEBSOCKETS:
        print("ERROR: 'websockets' required. Install: pip install websockets")
        sys.exit(1)

    # ── Step 1: Health check ──
    print("\n1. Checking server health...")
    health = await check_health(base_url)
    if health is None:
        return False
    if not print_health(health):
        print("\n   Aborting -- not all services are healthy.")
        return False

    # ── Step 2: Prepare conversation audio ──
    script = CONVERSATION_SCRIPT[:num_turns]
    print(f"\n2. Pre-generating speech for {len(script)} turns via TTS...")
    try:
        conversation = await prepare_conversation(script)
    except Exception as e:
        print(f"   ERROR generating audio: {e}")
        return False
    print("   All audio ready.")

    # ── Step 3: Connect WebSocket ──
    print("\n3. Connecting WebSocket monitor...")
    monitor = PipelineMonitor(ws_url)
    await monitor.connect()
    listen_task = asyncio.create_task(monitor.listen_forever())

    # ── Step 4: Wait for pipeline to settle ──
    print("\n4. Waiting for pipeline to settle...")
    await asyncio.sleep(3)
    monitor.turns.clear()
    monitor.current_turn = TurnReport(start_time=time.time())
    monitor._last_event_time = time.time()

    # ── Step 5: Run conversation ──
    print(f"\n5. Running {len(conversation)}-turn conversation...")
    print(f"   (per-turn timeout: {turn_timeout}s)\n")

    # TTS instance for direct legibility checks (reused across turns)
    from src.tts.qwen3_tts import Qwen3TTS

    legibility_tts = Qwen3TTS(
        base_url="http://localhost:8013",
        voice="hrag",
    )

    turn_results: list[tuple[dict, TurnReport]] = []
    total_playback_frames = 0

    for i, (script_turn, audio_48k) in enumerate(conversation):
        total_playback_frames += await _run_autonomous_turn(
            i,
            script_turn,
            audio_48k,
            conversation,
            base_url,
            monitor,
            legibility_tts,
            turn_timeout,
            save_audio_dir,
            turn_results,
        )

    # ── Step 6: Cleanup ──
    await legibility_tts.close()
    listen_task.cancel()
    try:
        await listen_task
    except asyncio.CancelledError:
        pass
    await monitor.close()

    # ── Step 7: Print results ──
    return _print_conversation_results(turn_results, total_playback_frames)


def _print_conversation_results(
    turn_results: list[tuple[dict, TurnReport]],
    total_audio_frames: int,
) -> bool:
    print(f"\n{'=' * 64}")
    print("  CONVERSATION RESULTS")
    print(f"{'=' * 64}")

    total_checks = 0
    total_passed = 0

    for i, (script_turn, report) in enumerate(turn_results, 1):
        say = script_turn["say"]
        desc = script_turn["description"]
        asr_expect = script_turn.get("asr_expect")
        resp_expect = script_turn.get("response_expect")

        print(f"\n  Turn {i}: {desc}")
        print(f'  Sent: "{say}"')
        if report.user_text:
            print(f'  ASR heard: "{report.user_text}"')
        if report.agent_text:
            preview = (
                report.agent_text[:120] + "..."
                if len(report.agent_text) > 120
                else report.agent_text
            )
            print(f'  Agent said: "{preview}"')

        checks = report.checks(asr_expect=asr_expect, response_expect=resp_expect)

        print()
        for c in checks:
            status = "PASS" if c.passed else "FAIL"
            print(f"    [{status}] {c.name}: {c.detail}")
            total_checks += 1
            if c.passed:
                total_passed += 1

        if report.latency:
            parts = []
            for key, label in (
                ("vad_end_to_asr_done", "vad->asr"),
                ("asr_done_to_llm_start", "asr->llm"),
                ("llm_start_to_llm_first_token", "llm_ttft"),
                ("tts_start_to_tts_first_audio", "tts_ttfa"),
                ("total", "total"),
            ):
                if key in report.latency:
                    parts.append(f"{label}={report.latency[key] * 1000:.0f}ms")
            if parts:
                print(f"    Latency: {', '.join(parts)}")

    print(f"\n{'=' * 64}")
    print("  SUMMARY")
    print(f"{'=' * 64}")
    print(
        f"  Turns completed: {sum(1 for _, r in turn_results if r.agent_text)}/{len(turn_results)}"
    )
    print(f"  Total audio frames received: {total_audio_frames}")
    print(f"  Checks: {total_passed}/{total_checks} passed")
    print()

    all_passed = total_passed == total_checks
    verdict = "ALL TESTS PASSED" if all_passed else "SOME TESTS FAILED"
    print(f"  >>> {verdict} <<<")
    print()
    return all_passed


# ── Entry point ──────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end WebUI test for the voice agent pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              Monitor mode (talk through browser)
  %(prog)s --autonomous                 Full autonomous 3-turn conversation
  %(prog)s --autonomous --turns 2       Only run first 2 turns
  %(prog)s --host 0.0.0.0 --port 8088  Custom server address
        """,
    )
    parser.add_argument(
        "--autonomous",
        action="store_true",
        help="Run fully automated conversation test (no browser)",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=len(CONVERSATION_SCRIPT),
        help=f"Number of conversation turns (default: {len(CONVERSATION_SCRIPT)})",
    )
    parser.add_argument("--host", default="localhost", help="Server host (default: localhost)")
    parser.add_argument("--port", type=int, default=8088, help="Server port (default: 8088)")
    parser.add_argument(
        "--turn-timeout", type=float, default=60, help="Per-turn timeout in seconds (default: 60)"
    )
    parser.add_argument(
        "--save-audio", type=str, metavar="DIR", help="Save captured TTS audio to WAV files in DIR"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    for name in ("aiortc", "aioice", "httpx", "httpcore", "hpack"):
        logging.getLogger(name).setLevel(logging.WARNING)

    print("=" * 64)
    print("  Voice Agent -- WebUI End-to-End Test")
    print("=" * 64)

    if args.autonomous:
        print("  Mode: AUTONOMOUS CONVERSATION")
        print(f"  Server: https://{args.host}:{args.port}")
        print(f"  Turns: {args.turns} | Per-turn timeout: {args.turn_timeout}s")
        success = asyncio.run(
            run_autonomous(
                args.host, args.port, args.turns, args.turn_timeout, save_audio_dir=args.save_audio
            )
        )
        sys.exit(0 if success else 1)
    else:
        print("  Mode: MONITOR")
        print(f"  Server: https://{args.host}:{args.port}")
        asyncio.run(run_monitor(args.host, args.port))


if __name__ == "__main__":
    main()
