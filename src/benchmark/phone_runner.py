"""Phone call test runner — orchestrates automated phone call testing.

Five modes:
  bench    — offline pipeline benchmark (delegates to BenchmarkHarness)
  loopback — pipeline + bridge preprocessing on server (no phone needed)
  twilio-outbound — phone calls Twilio number (real VoLTE, tests outbound flow)
  twilio-inbound  — Twilio calls phone (real VoLTE, tests inbound flow)
  twilio-operator — operator takeover/handback during a real Twilio call
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

from src.audio.codec import write_wav
from src.benchmark.twilio_config import TwilioConfig
from src.preprocessing.agc import AutomaticGainControl

log = logging.getLogger(__name__)

GATEWAY_BASE = "https://localhost:8090"


def _save_response_audio(
    pcm: np.ndarray,
    turn_num: int,
    sample_rate: int,
    prefix: str = "",
) -> str:
    """Write captured response PCM to a timestamped WAV. Returns the path."""
    path = f"benchmarks/results/audio/{prefix}{int(time.monotonic())}_{turn_num}_received.wav"
    write_wav(path, pcm, sample_rate)
    return path


@asynccontextmanager
async def _gateway_client():
    """Shared httpx client for gateway calls (self-signed cert)."""
    import httpx

    async with httpx.AsyncClient(verify=False) as client:
        yield client


@dataclass
class TurnResult:
    """Result of a single conversation turn."""

    turn_num: int
    sent_text: str  # what was sent (ground truth)
    asr_transcript: str = ""  # what ASR heard from the AI
    ai_response: str = ""  # LLM response text
    latency_ms: float = 0.0  # end-to-end for this turn
    tts_round_trip_wer: float | None = None
    sent_audio_path: str | None = None
    received_audio_path: str | None = None
    error: str | None = None


@dataclass
class SessionResult:
    """Result of a full test session."""

    mode: str
    run_id: str
    turns: list[TurnResult] = field(default_factory=list)
    bridge_startup_ms: float = 0.0
    cellular_rtt_ms: float | None = None
    carrier_signal_dbm: float | None = None
    total_duration_s: float = 0.0
    infra_failures: int = 0
    test_failures: int = 0


@dataclass
class PhoneScenario:
    """A multi-turn test scenario."""

    name: str
    turns: list[
        dict
    ]  # [{audio: path, expect_transcript: [...], expect_response: [...], max_latency_ms: int}]


class PhoneTestRunner:
    """Orchestrates phone call testing across all modes."""

    def __init__(
        self,
        app_config: Any = None,
        twilio_config: TwilioConfig | None = None,
    ) -> None:
        self._app_config = app_config
        self._twilio_config = twilio_config

        # Bridge preprocessing (for loopback mode)
        self._agc = AutomaticGainControl(target_rms=0.08)

    # -- Pre-flight checks --------------------------------------------------

    async def preflight_phone(self) -> list[str]:
        """Check phone readiness. Returns list of issues (empty = OK)."""
        issues = []
        try:
            from tests.harness.adb import ADBController, CallState

            adb = ADBController()

            if not await adb.is_connected():
                issues.append("Phone not connected via ADB")
                return issues

            if not await adb.is_rooted():
                issues.append("Phone not rooted (Magisk required)")

            state = await adb.get_call_state()
            if state != CallState.IDLE:
                issues.append(f"Phone already in a call (state={state.value})")

            # Check signal strength
            try:
                out = await adb.shell(
                    "dumpsys telephony.registry | grep mSignalStrength | head -1",
                    timeout=5.0,
                )
                if "mSignalStrength" not in out:
                    issues.append("Cannot read signal strength")
            except Exception:
                issues.append("ADB command failed — check USB connection")

        except Exception as e:
            issues.append(f"Pre-flight error: {e}")

        return issues

    async def preflight_twilio(self) -> list[str]:
        """Check Twilio readiness."""
        issues = []
        if not self._twilio_config:
            issues.append("No Twilio config provided")
            return issues

        try:
            self._twilio_config.validate()
        except ValueError as e:
            issues.append(str(e))

        # Check ngrok (used by TwilioBridge for Twilio WebSocket compatibility)
        found_ngrok = False
        for binary in ["ngrok", str(Path.home() / ".local/bin/ngrok"), "/usr/local/bin/ngrok"]:
            try:
                proc = await asyncio.create_subprocess_exec(
                    binary,
                    "version",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await proc.communicate()
                if proc.returncode == 0:
                    found_ngrok = True
                    break
            except FileNotFoundError:
                continue
        if not found_ngrok:
            issues.append("ngrok not installed (required for Twilio WebSocket streams)")

        return issues

    # -- Loopback mode ------------------------------------------------------

    async def run_loopback(
        self,
        scenario: PhoneScenario,
        repeat: int = 1,
    ) -> SessionResult:
        """Run loopback test: bridge preprocessing + full pipeline, no phone."""
        import janus

        from src.config import load_settings
        from src.llm.conversation import ConversationManager
        from src.pipeline.orchestrator import Orchestrator
        from src.providers import create_providers
        from src.state import AgentStateManager

        config = self._app_config or load_settings()
        run_id = f"loopback-{uuid.uuid4().hex[:8]}"
        result = SessionResult(mode="loopback", run_id=run_id)

        log.info(
            "Loopback test: %s (%d turns, %d repeats)", scenario.name, len(scenario.turns), repeat
        )

        for _rep in range(repeat):
            # Fresh pipeline per repeat
            state = AgentStateManager()
            capture_q = janus.Queue(maxsize=config.queues.vad_audio_maxsize)
            playback_q = janus.Queue(maxsize=0)
            vad, asr, llm, tts = create_providers(config)
            conversation = ConversationManager(
                system_prompt="You are a helpful voice assistant on a phone call. Keep responses short."
            )

            orchestrator = Orchestrator(
                config=config,
                state=state,
                vad=vad,
                asr=asr,
                llm=llm,
                tts=tts,
                capture_queue=capture_q,
                playback_queue=playback_q,
                conversation=conversation,
            )
            orch_task = asyncio.create_task(orchestrator.run())

            try:
                for turn_num, turn_def in enumerate(scenario.turns):
                    turn_result = await self._run_loopback_turn(
                        turn_num,
                        turn_def,
                        capture_q,
                        playback_q,
                        state,
                        config,
                    )
                    result.turns.append(turn_result)

            except Exception as e:
                log.error("Loopback error: %s", e)
                result.infra_failures += 1
            finally:
                orch_task.cancel()
                try:
                    await orch_task
                except asyncio.CancelledError:
                    pass

        result.total_duration_s = sum(t.latency_ms for t in result.turns) / 1000
        return result

    async def _run_loopback_turn(
        self,
        turn_num: int,
        turn_def: dict,
        capture_q: Any,
        playback_q: Any,
        state: Any,
        config: Any,
    ) -> TurnResult:
        """Run a single loopback turn: feed audio → wait for response."""

        audio_path = turn_def.get("audio", "")
        sent_text = turn_def.get("text", audio_path)

        # Load and preprocess audio (same as bridge capture loop)
        pcm_16k = self._load_and_preprocess(audio_path)
        if pcm_16k is None:
            return TurnResult(turn_num=turn_num, sent_text=sent_text, error="Failed to load audio")

        # Feed 512-sample chunks into capture queue
        start = time.monotonic()
        chunk_size = 512
        for i in range(0, len(pcm_16k), chunk_size):
            chunk = pcm_16k[i : i + chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
            try:
                capture_q.sync_q.put_nowait(chunk)
            except Exception as e:
                log.debug("Dropped capture chunk (queue full?): %s", e)
            await asyncio.sleep(0.032)  # ~32ms per chunk

        # Add silence for VAD to detect speech end
        silence_chunks = int(1.5 * config.vad.min_silence_duration_ms / 32)
        for _ in range(silence_chunks):
            capture_q.sync_q.put_nowait(np.zeros(chunk_size, dtype=np.float32))
            await asyncio.sleep(0.032)

        # Wait for pipeline to respond (collect playback audio)
        response_audio = []
        try:
            while True:
                audio = await asyncio.wait_for(playback_q.async_q.get(), timeout=5.0)
                response_audio.append(audio)
        except TimeoutError:
            pass

        latency_ms = (time.monotonic() - start) * 1000

        # Concatenate response audio
        if response_audio:
            full_response = np.concatenate(response_audio)
            received_path = _save_response_audio(full_response, turn_num, 24000)
        else:
            received_path = None

        return TurnResult(
            turn_num=turn_num,
            sent_text=sent_text,
            latency_ms=latency_ms,
            received_audio_path=received_path,
        )

    def _load_and_preprocess(self, audio_path: str) -> np.ndarray | None:
        """Load WAV and apply bridge capture preprocessing (AGC, DC removal)."""
        try:
            with wave.open(audio_path, "r") as w:
                sr = w.getframerate()
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

            pcm_f32 = pcm.astype(np.float32) / 32768.0

            # Resample to 16kHz if needed
            if sr != 16000:
                tensor = torch.from_numpy(pcm_f32).unsqueeze(0)
                resampler = torchaudio.transforms.Resample(sr, 16000)
                pcm_f32 = resampler(tensor).squeeze(0).numpy()

            # DC removal
            pcm_f32 = pcm_f32 - np.mean(pcm_f32)

            # AGC
            pcm_f32 = self._agc.process(pcm_f32)

            return pcm_f32
        except Exception as e:
            log.error("Failed to load audio %s: %s", audio_path, e)
            return None

    # -- Twilio modes -------------------------------------------------------

    async def run_twilio_outbound(
        self,
        scenario: PhoneScenario,
        repeat: int = 1,
    ) -> SessionResult:
        """Phone calls Twilio number. Tests real outbound VoLTE flow."""
        from src.benchmark.twilio_bridge import TwilioBridge

        bridge = TwilioBridge(self._twilio_config)
        run_id = f"twilio-out-{uuid.uuid4().hex[:8]}"
        result = SessionResult(mode="twilio-outbound", run_id=run_id)

        try:
            webhook_url = await bridge.start()
            log.info("Twilio bridge ready: %s", webhook_url)

            for rep in range(repeat):
                log.info("Rep %d: placing outbound call to Twilio", rep + 1)

                if not await self._place_outbound_call(bridge, result):
                    continue

                rtt = await bridge.calibrate_rtt()
                result.cellular_rtt_ms = rtt

                await self._run_turns(bridge, scenario.turns, rtt, result)
                await self._finish_repeat(bridge, result, len(scenario.turns))

        except Exception as e:
            log.exception("Twilio outbound error: %s", e)
            result.infra_failures += 1
        finally:
            await bridge.stop()

        result.total_duration_s = sum(t.latency_ms for t in result.turns) / 1000
        return result

    async def run_twilio_inbound(
        self,
        scenario: PhoneScenario,
        repeat: int = 1,
    ) -> SessionResult:
        """Twilio calls the phone. Tests real inbound VoLTE flow."""
        from src.benchmark.twilio_bridge import TwilioBridge
        from tests.harness.adb import ADBController, CallState

        bridge = TwilioBridge(self._twilio_config)
        adb = ADBController()
        run_id = f"twilio-in-{uuid.uuid4().hex[:8]}"
        result = SessionResult(mode="twilio-inbound", run_id=run_id)

        try:
            await bridge.start()

            for rep in range(repeat):
                log.info("Rep %d: Twilio calling phone", rep + 1)

                await bridge.place_inbound_call()

                # Wait for phone to go OFFHOOK (gateway auto-answers)
                for _ in range(20):
                    state = await adb.get_call_state()
                    if state == CallState.OFFHOOK:
                        log.info("Phone answered (OFFHOOK)")
                        break
                    await asyncio.sleep(1)
                await asyncio.sleep(2)  # stabilization

                # Calibrate RTT (gracefully handle if WS already closed)
                rtt = None
                try:
                    if bridge._session and bridge._session.connected:
                        rtt = await bridge.calibrate_rtt()
                except Exception as e:
                    log.warning("RTT calibration failed: %s", e)
                result.cellular_rtt_ms = rtt

                await self._run_turns(bridge, scenario.turns, rtt, result)
                await self._finish_repeat(bridge, result, len(scenario.turns))

        except Exception as e:
            log.exception("Twilio inbound error: %s", e)
            result.infra_failures += 1
        finally:
            await bridge.stop()

        result.total_duration_s = sum(t.latency_ms for t in result.turns) / 1000
        return result

    async def run_twilio_operator(
        self,
        scenario_path: str,
        repeat: int = 1,
    ) -> SessionResult:
        """Operator takeover/handback during a real Twilio phone call.

        Phases:
          1. Place outbound call and run normal AI turns.
          2. Connect to /ws/operator, send takeover, inject operator audio.
          3. Handback to AI with context.
          4. Run resume turns and verify AI responds.
        """
        import ssl as ssl_mod

        from src.benchmark.twilio_bridge import TwilioBridge

        scenario = self.load_operator_scenario(scenario_path)
        ai_turns = scenario["ai_turns"]
        operator_cfg = scenario["operator"]
        resume_turns = scenario["resume_turns"]

        bridge = TwilioBridge(self._twilio_config)
        run_id = f"twilio-op-{uuid.uuid4().hex[:8]}"
        result = SessionResult(mode="twilio-operator", run_id=run_id)

        ssl_ctx = ssl_mod.SSLContext(ssl_mod.PROTOCOL_TLS_CLIENT)
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl_mod.CERT_NONE

        try:
            webhook_url = await bridge.start()
            log.info("Twilio bridge ready: %s", webhook_url)

            for rep in range(repeat):
                log.info("Rep %d: placing outbound call (operator test)", rep + 1)

                if not await self._place_outbound_call(bridge, result):
                    continue

                rtt = await bridge.calibrate_rtt()
                result.cellular_rtt_ms = rtt

                # Phase 1: AI conversation turns
                log.info("=== PHASE 1: AI conversation turns ===")
                turn_num = await self._run_turns(bridge, ai_turns, rtt, result)

                # Phase 2+3: Operator takeover → handback
                log.info("=== PHASE 2: Operator takeover ===")
                op_success = await self._run_operator_phase(
                    ssl_ctx,
                    operator_cfg,
                    result,
                )

                await asyncio.sleep(2.0)

                # Phase 4: Resume AI turns
                log.info("=== PHASE 4: Resume AI turns ===")
                await self._run_turns(bridge, resume_turns, rtt, result, turn_num)

                turns_per_rep = len(ai_turns) + len(resume_turns)
                await self._finish_repeat(bridge, result, turns_per_rep)

                log.info("Operator test: takeover=%s", "OK" if op_success else "FAIL")

        except Exception as e:
            log.exception("Twilio operator error: %s", e)
            result.infra_failures += 1
        finally:
            await bridge.stop()

        result.total_duration_s = sum(t.latency_ms for t in result.turns) / 1000
        return result

    async def _run_operator_phase(
        self,
        ssl_ctx,
        operator_cfg: dict,
        result: SessionResult,
    ) -> bool:
        """Execute operator takeover + handback. Returns True if takeover confirmed."""
        import websockets

        op_success = False
        try:
            async with websockets.connect("wss://localhost:8090/ws/operator", ssl=ssl_ctx) as op_ws:
                # Drain initial messages (call_info, state, transcript)
                drain_deadline = time.monotonic() + 3.0
                while time.monotonic() < drain_deadline:
                    try:
                        msg = await asyncio.wait_for(op_ws.recv(), timeout=0.5)
                        if isinstance(msg, bytes):
                            continue
                        data = json.loads(msg)
                        log.info("Operator WS init: %s", data.get("type", "?"))
                    except TimeoutError:
                        break

                await op_ws.send(json.dumps({"cmd": "takeover"}))
                log.info("Sent takeover command")

                if await self._wait_for_operator_state(op_ws, "operator", timeout=5.0):
                    op_success = True
                    log.info("Takeover confirmed")

                    takeover_audio = operator_cfg.get("takeover_audio", "")
                    if takeover_audio and Path(takeover_audio).exists():
                        await self._send_operator_audio(op_ws, takeover_audio)
                        await asyncio.sleep(2.0)
                else:
                    log.error("Takeover not confirmed within 5s")
                    result.infra_failures += 1

                # Handback
                log.info("=== PHASE 3: Operator handback ===")
                handback_context = operator_cfg.get("handback_context", "")
                await op_ws.send(
                    json.dumps(
                        {
                            "cmd": "handback",
                            "context": handback_context,
                        }
                    )
                )
                log.info("Sent handback (context: %s)", handback_context[:60])

                if await self._wait_for_operator_state(op_ws, "listening", timeout=5.0):
                    log.info("Handback confirmed")
                else:
                    log.warning("Handback state=listening not confirmed within 5s")

        except Exception as e:
            log.exception("Operator WebSocket error: %s", e)
            result.infra_failures += 1

        return op_success

    # -- Shared helpers for Twilio modes ------------------------------------

    @staticmethod
    async def _wait_for_operator_state(
        ws,
        expected_value: str,
        timeout: float = 5.0,
    ) -> bool:
        """Wait for a state message on the operator WebSocket."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                if isinstance(msg, bytes):
                    continue
                data = json.loads(msg)
                if data.get("type") == "state" and data.get("value") == expected_value:
                    return True
            except TimeoutError:
                continue
        return False

    @staticmethod
    async def _send_operator_audio(ws, audio_path: str) -> None:
        """Load a WAV, resample to 24kHz, and send as operator audio chunks."""
        import base64

        pcm_24k = PhoneTestRunner._load_audio_24k(audio_path)
        if pcm_24k is None:
            return
        chunk_size = 4800  # 200ms at 24kHz
        chunks_sent = 0
        for i in range(0, len(pcm_24k), chunk_size):
            chunk = pcm_24k[i : i + chunk_size]
            audio_b64 = base64.b64encode(chunk.tobytes()).decode("ascii")
            await ws.send(json.dumps({"cmd": "audio", "audio": audio_b64}))
            chunks_sent += 1
            await asyncio.sleep(0.19)
        log.info("Sent %d operator audio chunks (%.1fs)", chunks_sent, len(pcm_24k) / 24000)

    @staticmethod
    def _load_audio_24k(audio_path: str) -> np.ndarray | None:
        """Load a WAV file and resample to 24kHz int16."""
        try:
            with wave.open(audio_path, "r") as w:
                sr = w.getframerate()
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if sr != 24000:
                pcm_f32 = pcm.astype(np.float32) / 32768.0
                tensor = torch.from_numpy(pcm_f32).unsqueeze(0)
                resampled = torchaudio.transforms.Resample(sr, 24000)(tensor)
                pcm_f32 = resampled.squeeze(0).numpy()
                pcm = (pcm_f32 * 32768.0).clip(-32768, 32767).astype(np.int16)
            return pcm
        except Exception as e:
            log.error("Failed to load audio %s: %s", audio_path, e)
            return None

    async def _place_outbound_call(self, bridge, result: SessionResult) -> bool:
        """Place an outbound call via the gateway and wait for Twilio media stream.

        Returns True if the call was established, False on infra failure.
        """
        async with _gateway_client() as client:
            r = await client.post(
                f"{GATEWAY_BASE}/call",
                json={
                    "number": self._twilio_config.phone_number,
                    "goal": (
                        "Have a friendly, casual conversation. "
                        "Respond naturally to whatever the other person says. "
                        "Be warm and brief. Do NOT introduce yourself formally. "
                        "Do NOT mention claims, appointments, or business topics. "
                        "You MUST reply to every message — including farewells. "
                        "When someone says goodbye, respond with a warm farewell. "
                        "Never output DONE: or FAILED: signals."
                    ),
                    "context": "This is a casual social call, not a business call. Always respond, even to short messages or goodbyes.",
                    "no_hangup": True,
                },
                timeout=10,
            )
            if r.status_code != 200:
                log.error("Gateway /call failed: %s", r.text)
                result.infra_failures += 1
                return False

        try:
            await bridge.wait_for_media_stream(timeout=30)
        except RuntimeError as e:
            log.error("Media stream failed: %s", e)
            result.infra_failures += 1
            return False

        await self._wait_for_bridge_ready()
        await asyncio.sleep(2)
        return True

    async def _run_turns(
        self,
        bridge,
        turns: list[dict],
        rtt: float | None,
        result: SessionResult,
        start_turn_num: int = 0,
    ) -> int:
        """Run a list of conversation turns. Returns the next turn number."""
        turn_num = start_turn_num
        for turn_def in turns:
            turn_result = await self._run_twilio_turn(
                bridge,
                turn_num,
                turn_def,
                rtt,
            )
            result.turns.append(turn_result)
            turn_num += 1
            await asyncio.sleep(2.0)
        return turn_num

    @staticmethod
    async def _finish_repeat(bridge, result: SessionResult, turns_this_rep: int) -> None:
        """Wait for AI to finish responding, hang up, enrich current repeat's turns."""
        await PhoneTestRunner._wait_for_final_response(turns_this_rep)
        await PhoneTestRunner._gateway_hangup()
        await bridge.hangup()
        await asyncio.sleep(2)
        await PhoneTestRunner._enrich_turns_from_gateway(result.turns[-turns_this_rep:])

    @staticmethod
    async def _wait_for_final_response(n_turns: int, timeout: float = 15.0) -> None:
        """Wait for the AI to finish responding to all turns we sent.

        Polls GET /call/status (live mid-call endpoint) which reports:
          - turn_count: number of user messages in the transcript
          - agent_state: current pipeline state (listening/processing/thinking/speaking)

        Waits until the pipeline has processed all turns (turn_count >= n_turns)
        and returned to "listening" (idle). Falls back to timeout if the AI
        never responds (e.g., to "Goodbye").
        """
        deadline = time.monotonic() + timeout
        saw_all_turns = False
        while time.monotonic() < deadline:
            try:
                async with _gateway_client() as client:
                    r = await client.get(f"{GATEWAY_BASE}/call/status", timeout=3)
                    if r.status_code == 200:
                        data = r.json()
                        turn_count = data.get("turn_count", 0)
                        agent_state = data.get("agent_state", "")

                        if turn_count >= n_turns:
                            saw_all_turns = True

                        # Pipeline processed all our turns and is idle
                        if saw_all_turns and agent_state == "listening":
                            log.info(
                                "AI responded to all %d turns (state=%s)", n_turns, agent_state
                            )
                            return
            except Exception as e:
                log.debug("Poll of /call/status failed (retrying): %s", e)
            await asyncio.sleep(0.5)
        log.warning("Timed out waiting for AI to finish responding (%.0fs)", timeout)

    @staticmethod
    async def _wait_for_bridge_ready() -> None:
        """Poll gateway health until VoLTE bridge reports an active call."""
        log.info("Waiting for VoLTE bridge to start...")
        for i in range(30):
            try:
                async with _gateway_client() as client:
                    r = await client.get(f"{GATEWAY_BASE}/health", timeout=3)
                    data = r.json()
                    if data.get("call_state") not in ("none", None):
                        log.info("VoLTE bridge ready after %ds", i)
                        return
            except Exception as e:
                log.debug("Gateway health poll failed (retrying): %s", e)
            await asyncio.sleep(1)
        log.warning("VoLTE bridge did not report active call within 30s")

    @staticmethod
    async def _gateway_hangup() -> None:
        """Tell the gateway to hang up."""
        try:
            async with _gateway_client() as client:
                await client.post(f"{GATEWAY_BASE}/hangup", timeout=5)
        except Exception as e:
            log.debug("Gateway hangup request failed: %s", e)

    @staticmethod
    def load_operator_scenario(path: str) -> dict:
        """Load an operator takeover scenario from YAML."""
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f)
        return {
            "name": data.get("name", "operator_test"),
            "ai_turns": data.get("ai_turns", []),
            "operator": data.get("operator", {}),
            "resume_turns": data.get("resume_turns", []),
        }

    async def _run_twilio_turn(
        self,
        bridge,
        turn_num: int,
        turn_def: dict,
        rtt_ms: float | None,
    ) -> TurnResult:
        """Send audio via Twilio, wait for AI response, capture it."""
        audio_path = turn_def.get("audio", "")
        sent_text = turn_def.get("text", Path(audio_path).stem if audio_path else "")
        max_wait = turn_def.get("max_latency_ms", 10000) / 1000

        # Check if session is still alive
        if not bridge._session or not bridge._session.connected:
            return TurnResult(turn_num=turn_num, sent_text=sent_text, error="Call ended")

        # Drain any residual audio from previous turn's response still
        # arriving through the PSTN path before starting this turn.
        # Check RMS energy, not sample count — PSTN comfort noise means
        # samples always arrive, but low energy means no real speech.
        for _ in range(10):  # up to 2s
            bridge.clear_received_audio()
            await asyncio.sleep(0.2)
            pcm = await bridge.get_received_audio()
            if len(pcm) == 0:
                break
            rms = np.sqrt(np.mean(pcm.astype(float) ** 2))
            if rms < 100:  # comfort noise floor
                break
        bridge.clear_received_audio()

        # Send test audio
        try:
            if audio_path and Path(audio_path).exists():
                await bridge.send_audio_file(audio_path)
            else:
                log.warning("Turn %d: no audio file at %s", turn_num, audio_path)
                return TurnResult(
                    turn_num=turn_num, sent_text=sent_text, error="Audio file not found"
                )

            # Send trailing silence for VAD
            silence = np.zeros(int(16000 * 1.5), dtype=np.int16)
            await bridge.send_audio(silence)
        except Exception as e:
            return TurnResult(turn_num=turn_num, sent_text=sent_text, error=f"Send failed: {e}")

        # Start timer after trailing silence sent. This approximates when the
        # user stopped talking. Note: streaming ASR may have already started
        # processing during send, so this slightly undercounts true end-to-end
        # latency for long utterances. RTT is subtracted at the end to
        # compensate for Twilio network delay.
        start = time.monotonic()

        # Wait for AI to respond (detect by monitoring received audio energy)
        response_started = False
        silence_after_response = 0
        while time.monotonic() - start < max_wait:
            await asyncio.sleep(0.2)
            pcm = await bridge.get_received_audio()
            if len(pcm) > 1600:  # at least 100ms of audio
                recent = pcm[-1600:]
                rms = np.sqrt(np.mean(recent.astype(float) ** 2))
                if rms > 200:
                    response_started = True
                    silence_after_response = 0
                elif response_started:
                    silence_after_response += 1
                    if silence_after_response > 5:  # 1s of silence after response
                        break

        latency_ms = (time.monotonic() - start) * 1000
        if rtt_ms:
            latency_ms -= rtt_ms  # subtract network round-trip

        # Capture response audio
        received_pcm = await bridge.get_received_audio()
        received_path = None
        if len(received_pcm) > 0:
            received_path = _save_response_audio(received_pcm, turn_num, 16000, prefix="twilio_")

        return TurnResult(
            turn_num=turn_num,
            sent_text=sent_text,
            latency_ms=latency_ms,
            received_audio_path=received_path,
        )

    # -- Gateway integration ------------------------------------------------

    @staticmethod
    async def _fetch_gateway_transcript(retries: int = 5) -> list[dict]:
        """Poll the gateway /call/result for the conversation transcript.

        Retries a few times — the gateway may still be writing the result
        after the bridge disconnect / hangup. Returns the transcript list
        (empty if none became available).
        """
        for _attempt in range(retries):
            try:
                async with _gateway_client() as client:
                    r = await client.get(f"{GATEWAY_BASE}/call/result", timeout=5)
                    if r.status_code != 200:
                        continue
                    data = r.json()
                    transcript = data.get("transcript", [])
                    if transcript:
                        return transcript
            except Exception as e:
                log.debug("Fetch of /call/result failed (retrying): %s", e)
            await asyncio.sleep(1)
        return []

    @staticmethod
    def _build_transcript_pairs(transcript: list[dict]) -> list[tuple[str, str]]:
        """Build chronological (user_text, assistant_text) pairs from a transcript.

        Pairs a user message with the next assistant message that follows it.
        Skips unpaired entries (AI greetings, duplicate assistant messages).
        """
        pairs: list[tuple[str, str]] = []
        pending_user: str | None = None
        for entry in transcript:
            role = entry.get("role", "")
            text = entry.get("text", "")
            if role == "user":
                pending_user = text
            elif role in ("assistant", "agent") and pending_user is not None:
                pairs.append((pending_user, text))
                pending_user = None
        return pairs

    @staticmethod
    def _match_turns_to_pairs(turns: list[TurnResult], pairs: list[tuple[str, str]]) -> None:
        """Enrich turns in place by matching them to transcript pairs.

        Sequential content matching: scan forward through pairs for each turn.
        Match by word overlap between sent_text and the transcript's user text.
        Consume matched pairs to prevent duplicates. Falls back to the next
        available pair by index when no content match is found.
        """
        pair_idx = 0
        for turn in turns:
            sent_words = set(turn.sent_text.lower().split())
            matched = False
            for j in range(pair_idx, len(pairs)):
                transcript_words = set(pairs[j][0].lower().split())
                if sent_words & transcript_words:
                    turn.asr_transcript = pairs[j][0]
                    turn.ai_response = pairs[j][1]
                    pair_idx = j + 1
                    matched = True
                    break
            # Fallback: if no content match, use next available pair by index
            if not matched and pair_idx < len(pairs):
                turn.asr_transcript = pairs[pair_idx][0]
                turn.ai_response = pairs[pair_idx][1]
                pair_idx += 1

    @staticmethod
    async def _enrich_turns_from_gateway(turns: list[TurnResult]) -> None:
        """Fetch the conversation transcript from the gateway and enrich turns.

        The gateway records what ASR actually heard and what the LLM responded
        — this is ground truth from the phone's VoLTE audio, not from Twilio.
        """
        transcript = await PhoneTestRunner._fetch_gateway_transcript()
        if not transcript:
            return

        pairs = PhoneTestRunner._build_transcript_pairs(transcript)
        PhoneTestRunner._match_turns_to_pairs(turns, pairs)

    # -- Helpers ------------------------------------------------------------

    @staticmethod
    async def analyze_turn_audio(
        turn: TurnResult,
        scenario_turn: dict,
        asr_url: str = "https://localhost:8088/api/asr",
    ) -> dict:
        """ASR the captured response audio and validate against expected keywords.

        Args:
            asr_url: ASR endpoint. Defaults to main app server; pass a direct
                     vLLM URL (e.g. http://localhost:8003/v1/audio/transcriptions)
                     to decouple from the app.

        Returns a dict with: asr_text, keyword_matches, keyword_misses, pass.
        """
        result = {
            "asr_text": "",
            "keyword_matches": [],
            "keyword_misses": [],
            "pass": False,
            "error": None,
        }

        if not turn.received_audio_path:
            result["error"] = "No captured audio"
            return result

        # Check if audio has content (not silence)
        try:
            with wave.open(turn.received_audio_path) as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            rms = np.sqrt(np.mean(pcm.astype(float) ** 2))
            if rms < 50:
                result["error"] = f"AI did not respond (silence, RMS={rms:.0f})"
                return result  # pass stays False — no response is a failure
        except Exception as e:
            log.debug("Silence pre-check failed, proceeding to ASR: %s", e)

        try:
            import httpx

            # Send captured audio to ASR endpoint (verify=False for self-signed certs)
            async with httpx.AsyncClient(verify=False) as client:
                with open(turn.received_audio_path, "rb") as f:
                    r = await client.post(
                        asr_url,
                        files={"audio": ("response.wav", f, "audio/wav")},
                        timeout=15,
                    )
                if r.status_code == 200:
                    data = r.json()
                    result["asr_text"] = (
                        data.get("transcript", data.get("text", "")).lower().strip()
                    )
                else:
                    result["error"] = f"ASR HTTP {r.status_code}"
                    return result
        except Exception as e:
            result["error"] = f"ASR failed: {e}"
            return result

        # Check expected keywords against both Twilio-captured ASR and
        # the gateway's own AI response text (ground truth)
        expected = scenario_turn.get("expect_response", [])
        twilio_text = result["asr_text"]
        gateway_text = (turn.ai_response or "").lower()
        combined = f"{twilio_text} {gateway_text}"
        for kw in expected:
            if kw.lower() in combined:
                result["keyword_matches"].append(kw)
            else:
                result["keyword_misses"].append(kw)

        # Pass if at least one keyword matched (or no keywords expected)
        result["pass"] = len(result["keyword_matches"]) > 0 or len(expected) == 0

        return result

    @staticmethod
    def load_scenario(path: str) -> PhoneScenario:
        """Load a phone scenario from YAML."""
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f)
        return PhoneScenario(name=data["name"], turns=data["turns"])
