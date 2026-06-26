"""Twilio Media Streams bridge for automated phone call testing.

Provides bidirectional audio over a real PSTN call via Twilio's WebSocket
Media Streams. Handles mulaw↔PCM conversion, Cloudflare Tunnel lifecycle,
and per-call RTT calibration.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torchaudio
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import Response

from src.audio.mulaw import pcm16_to_ulaw, ulaw_to_pcm16
from src.benchmark.twilio_config import TwilioConfig

log = logging.getLogger(__name__)

# Twilio Media Streams: mulaw 8kHz, 20ms chunks = 160 samples
MULAW_RATE = 8000
MULAW_CHUNK_SAMPLES = 160  # 20ms at 8kHz
MULAW_CHUNK_BYTES = 160  # 1 byte per mulaw sample


@dataclass
class CallSession:
    """State for a single Twilio call."""

    stream_sid: str | None = None
    call_sid: str | None = None
    connected: bool = False
    start_time: float = 0.0
    received_audio: list[bytes] = field(default_factory=list)  # mulaw chunks
    rtt_ms: float | None = None
    _ws: WebSocket | None = None

    @property
    def received_pcm_8k(self) -> np.ndarray:
        """All received audio as 8kHz int16 PCM."""
        if not self.received_audio:
            return np.array([], dtype=np.int16)
        mulaw_bytes = b"".join(self.received_audio)
        return ulaw_to_pcm16(mulaw_bytes)

    @property
    def received_pcm_16k(self) -> np.ndarray:
        """All received audio resampled to 16kHz with anti-aliasing."""
        pcm_8k = self.received_pcm_8k
        if len(pcm_8k) == 0:
            return pcm_8k
        tensor = torch.from_numpy(pcm_8k.astype(np.float32) / 32768.0).unsqueeze(0)
        resampled = torchaudio.transforms.Resample(8000, 16000)(tensor)
        return (resampled.squeeze(0).numpy() * 32768.0).clip(-32768, 32767).astype(np.int16)


class TwilioBridge:
    """Manages Twilio Media Streams for automated phone testing."""

    def __init__(self, config: TwilioConfig) -> None:
        self._config = config
        self._app = FastAPI(title="Twilio Test Bridge")
        self._session: CallSession | None = None
        self._session_ready = asyncio.Event()
        self._tunnel_proc: asyncio.subprocess.Process | None = None
        self._tunnel_url: str | None = None
        self._server_task: asyncio.Task | None = None
        self._tunnel_drain_task: asyncio.Task | None = None
        self._setup_routes()

    # -- Public API ---------------------------------------------------------

    async def start(self) -> str:
        """Start webhook server + tunnel. Returns the public webhook URL."""
        # Start FastAPI server
        import uvicorn

        server_config = uvicorn.Config(
            self._app,
            host="0.0.0.0",
            port=self._config.webhook_port,
            log_level="warning",
        )
        server = uvicorn.Server(server_config)
        self._server_task = asyncio.create_task(server.serve())
        await asyncio.sleep(1)  # let server bind

        # Start ngrok tunnel
        self._tunnel_url = await self._start_tunnel()

        # Update Twilio number's webhook to our tunnel (for outbound tests)
        try:
            self.configure_twilio_number_webhook(self._tunnel_url)
        except Exception as e:
            log.warning("Failed to configure Twilio webhook (inbound-only will still work): %s", e)

        log.info("TwilioBridge ready: %s", self._tunnel_url)
        return self._tunnel_url

    @staticmethod
    async def _cancel_and_wait(task: asyncio.Task | None) -> None:
        """Cancel a task and await its teardown, swallowing CancelledError."""
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def stop(self) -> None:
        """Shut down tunnel + server. Hangs up any active Twilio call first."""
        await self.hangup()
        if self._tunnel_drain_task:
            await self._cancel_and_wait(self._tunnel_drain_task)
            self._tunnel_drain_task = None
        if self._tunnel_proc:
            self._tunnel_proc.kill()
            await self._tunnel_proc.wait()
            self._tunnel_proc = None
        if self._server_task:
            await self._cancel_and_wait(self._server_task)

    async def place_inbound_call(self) -> CallSession:
        """Twilio calls the target phone. Returns session when WebSocket connects."""
        from twilio.rest import Client

        client = Client(self._config.account_sid, self._config.auth_token)

        self._session = CallSession()
        self._session_ready.clear()

        twiml_url = f"{self._tunnel_url}/twiml"
        call = client.calls.create(
            to=self._config.target_phone,
            from_=self._config.phone_number,
            url=twiml_url,
        )
        self._session.call_sid = call.sid
        log.info(
            "Placed inbound call %s → %s (SID: %s)",
            self._config.phone_number,
            self._config.target_phone,
            call.sid,
        )

        # Wait for WebSocket to connect
        try:
            await asyncio.wait_for(self._session_ready.wait(), timeout=30.0)
        except TimeoutError as err:
            raise RuntimeError("Twilio WebSocket did not connect within 30s") from err

        return self._session

    async def wait_for_media_stream(self, timeout: float = 30.0) -> CallSession:
        """Wait for an outbound call (phone → Twilio) to establish WebSocket."""
        self._session = CallSession()
        self._session_ready.clear()

        try:
            await asyncio.wait_for(self._session_ready.wait(), timeout=timeout)
        except TimeoutError as err:
            raise RuntimeError(f"No Twilio WebSocket connection within {timeout}s") from err

        return self._session

    async def send_audio(self, pcm_16k: np.ndarray) -> None:
        """Send PCM audio (16kHz int16) to the call. Resamples to 8kHz mulaw."""
        if not self._session or not self._session._ws:
            raise RuntimeError("No active Twilio session")

        # Resample 16k → 8k with anti-aliasing (Kaiser-windowed sinc)
        tensor = torch.from_numpy(pcm_16k.astype(np.float32) / 32768.0).unsqueeze(0)
        pcm_8k_f = torchaudio.transforms.Resample(16000, 8000)(tensor).squeeze(0).numpy()
        pcm_8k = (pcm_8k_f * 32768.0).clip(-32768, 32767).astype(np.int16)

        # Encode to mulaw
        mulaw_bytes = pcm16_to_ulaw(pcm_8k)

        # Send in 20ms chunks (160 mulaw bytes each)
        ws = self._session._ws
        stream_sid = self._session.stream_sid
        for i in range(0, len(mulaw_bytes), MULAW_CHUNK_BYTES):
            chunk = mulaw_bytes[i : i + MULAW_CHUNK_BYTES]
            if len(chunk) < MULAW_CHUNK_BYTES:
                chunk = chunk + b"\xff" * (MULAW_CHUNK_BYTES - len(chunk))  # mulaw silence

            payload = base64.b64encode(chunk).decode("ascii")
            msg = {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": payload},
            }
            await ws.send_json(msg)
            await asyncio.sleep(0.018)  # ~20ms pacing

    async def send_audio_file(self, wav_path: str) -> None:
        """Send a WAV file to the call."""
        import wave

        with wave.open(wav_path, "r") as w:
            sr = w.getframerate()
            nch = w.getnchannels()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

        if nch == 2:
            pcm = pcm.reshape(-1, 2).mean(axis=1).astype(np.int16)

        # Resample to 16kHz if needed
        if sr != 16000:
            ratio = 16000 / sr
            new_len = int(len(pcm) * ratio)
            idx = (np.arange(new_len) / ratio).astype(int)
            idx = np.clip(idx, 0, len(pcm) - 1)
            pcm = pcm[idx]

        await self.send_audio(pcm)

    async def get_received_audio(self) -> np.ndarray:
        """Get all audio received from the call so far (16kHz PCM)."""
        if not self._session:
            return np.array([], dtype=np.int16)
        return self._session.received_pcm_16k

    def clear_received_audio(self) -> None:
        """Clear the received audio buffer (between conversation turns)."""
        if self._session:
            self._session.received_audio.clear()

    async def hangup(self) -> None:
        """End the current call."""
        if self._session and self._session.call_sid:
            try:
                from twilio.rest import Client

                client = Client(self._config.account_sid, self._config.auth_token)
                client.calls(self._session.call_sid).update(status="completed")
            except Exception as e:
                log.warning("Failed to hang up via Twilio API: %s", e)
        self._session = None

    async def calibrate_rtt(self) -> float | None:
        """Estimate Twilio round-trip time using mark events.

        Sends a silent audio chunk followed by a mark. Twilio echoes
        the mark back when the audio finishes playing on the phone.
        The round-trip time of the mark approximates network latency.
        """
        if not self._session or not self._session._ws or not self._session.stream_sid:
            return None

        self._mark_received = asyncio.Event()
        self._mark_time: float | None = None

        # Send 200ms of silence + a mark
        silence = np.zeros(int(16000 * 0.2), dtype=np.int16)
        await self.send_audio(silence)
        send_time = time.monotonic()  # measure from after audio sent

        # Send mark
        await self._session._ws.send_json(
            {
                "event": "mark",
                "streamSid": self._session.stream_sid,
                "mark": {"name": "rtt_calibration"},
            }
        )

        # Wait for mark echo (up to 5s)
        try:
            await asyncio.wait_for(self._mark_received.wait(), timeout=5.0)
            if self._mark_time:
                rtt = (self._mark_time - send_time) * 1000
                self._session.rtt_ms = rtt
                log.info("Calibrated Twilio RTT: %.0fms", rtt)
                return rtt
        except TimeoutError:
            log.warning("RTT calibration timed out — mark not echoed")

        return None

    # -- FastAPI routes -----------------------------------------------------

    def _setup_routes(self):
        @self._app.post("/twiml")
        async def twiml_handler(request: Request):
            """Return TwiML that starts a bidirectional Media Stream."""
            ws_url = f"wss://{request.headers.get('host', 'localhost')}/ws"
            twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Connect>
        <Stream url="{ws_url}" />
    </Connect>
</Response>"""
            return Response(content=twiml, media_type="application/xml")

        @self._app.websocket("/ws")
        async def websocket_handler(ws: WebSocket):
            """Handle Twilio Media Streams WebSocket."""
            await ws.accept()
            log.info("Twilio WebSocket connected")

            if self._session is None:
                self._session = CallSession()

            self._session._ws = ws
            self._session.start_time = time.monotonic()

            try:
                async for raw in ws.iter_text():
                    msg = json.loads(raw)
                    event = msg.get("event")

                    if event == "connected":
                        log.info("Twilio stream connected (protocol: %s)", msg.get("protocol"))

                    elif event == "start":
                        self._session.stream_sid = msg["start"]["streamSid"]
                        self._session.call_sid = msg["start"].get("callSid")
                        self._session.connected = True
                        self._session_ready.set()
                        log.info("Twilio stream started (SID: %s)", self._session.stream_sid)

                    elif event == "media":
                        if self._session is not None:
                            payload = msg["media"]["payload"]
                            audio_bytes = base64.b64decode(payload)
                            self._session.received_audio.append(audio_bytes)

                    elif event == "mark":
                        mark_name = msg.get("mark", {}).get("name", "")
                        if mark_name == "rtt_calibration" and hasattr(self, "_mark_received"):
                            self._mark_time = time.monotonic()
                            self._mark_received.set()

                    elif event == "stop":
                        log.info("Twilio stream stopped")
                        break

            except Exception as e:
                log.warning("Twilio WebSocket error: %s", e)
            finally:
                if self._session:
                    self._session.connected = False
                log.info("Twilio WebSocket closed")

    def configure_twilio_number_webhook(self, webhook_url: str) -> None:
        """Update the Twilio phone number's Voice URL to point to our webhook.
        Required for outbound tests (phone calls Twilio number)."""
        from twilio.rest import Client

        client = Client(self._config.account_sid, self._config.auth_token)

        # Find the phone number SID
        numbers = client.incoming_phone_numbers.list(phone_number=self._config.phone_number)
        if not numbers:
            raise RuntimeError(f"Twilio number {self._config.phone_number} not found in account")

        twiml_url = f"{webhook_url}/twiml"
        numbers[0].update(voice_url=twiml_url, voice_method="POST")
        log.info("Updated Twilio number %s voice_url → %s", self._config.phone_number, twiml_url)

    # -- ngrok Tunnel -------------------------------------------------------
    # Note: Cloudflare Tunnel has a known bug with Twilio WebSocket streams
    # (rewrites Accept-Encoding header, breaks WS handshake — cloudflare/cloudflared#1465).
    # ngrok works reliably with Twilio WebSockets.

    @staticmethod
    async def _find_ngrok_binary() -> str:
        """Locate an installed ngrok binary. Raises RuntimeError if none found."""
        for binary in ["ngrok", str(Path.home() / ".local/bin/ngrok"), "/usr/local/bin/ngrok"]:
            try:
                proc = await asyncio.create_subprocess_exec(
                    binary,
                    "version",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                await proc.communicate()
                return binary
            except FileNotFoundError:
                continue
        raise RuntimeError(
            "ngrok not installed. Install: "
            "curl -sL https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz | tar xz -C ~/.local/bin/"
        )

    @staticmethod
    def _parse_ngrok_log_line(text: str) -> str | None:
        """Extract a public ngrok URL from a single ngrok log line, or None."""
        try:
            log_entry = json.loads(text)
            # ngrok outputs {"url": "https://xxxx.ngrok-free.app"} in the start-tunnel log
            if "url" in log_entry and "ngrok" in log_entry.get("url", ""):
                return log_entry["url"]
            # Also check msg field
            if log_entry.get("msg") == "started tunnel" and "url" in log_entry:
                return log_entry["url"]
        except (json.JSONDecodeError, KeyError):
            # Fallback: look for https URL in plain text
            if "https://" in text and "ngrok" in text:
                for word in text.split():
                    if word.startswith("https://") and "ngrok" in word:
                        return word.strip('"').rstrip("/")
        return None

    async def _read_tunnel_url_from_log(self, timeout: float = 15.0) -> str | None:
        """Read ngrok's JSON log output until a tunnel URL appears (or timeout)."""
        start_t = time.monotonic()
        while time.monotonic() - start_t < timeout:
            try:
                line = await asyncio.wait_for(
                    self._tunnel_proc.stdout.readline(),
                    timeout=2.0,
                )
            except TimeoutError:
                continue
            if not line:
                break
            url = self._parse_ngrok_log_line(line.decode(errors="replace").strip())
            if url:
                return url
        return None

    @staticmethod
    async def _lookup_tunnel_url_via_api() -> str | None:
        """Fall back to the ngrok local API (:4040) to find the https tunnel URL."""
        await asyncio.sleep(2)
        try:
            import httpx

            async with httpx.AsyncClient() as client:
                r = await client.get("http://127.0.0.1:4040/api/tunnels", timeout=5)
                tunnels = r.json().get("tunnels", [])
                for t in tunnels:
                    if t.get("proto") == "https":
                        return t["public_url"]
        except Exception as e:
            log.debug("ngrok API tunnel lookup failed: %s", e)
        return None

    async def _start_tunnel(self) -> str:
        """Start ngrok tunnel and return the public URL."""
        port = self._config.webhook_port

        ngrok_bin = await self._find_ngrok_binary()

        # Start ngrok as async subprocess (non-blocking readline, prevents pipe exhaustion)
        self._tunnel_proc = await asyncio.create_subprocess_exec(
            ngrok_bin,
            "http",
            str(port),
            "--log",
            "stdout",
            "--log-format",
            "json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        url = await self._read_tunnel_url_from_log()

        # Drain stdout forever so the pipe buffer never fills (prevents ngrok freeze)
        async def _drain_stdout():
            try:
                while True:
                    line = await self._tunnel_proc.stdout.readline()
                    if not line:
                        break
            except asyncio.CancelledError:
                pass
            except Exception as e:
                log.debug("ngrok stdout drain stopped: %s", e)

        self._tunnel_drain_task = asyncio.create_task(_drain_stdout())

        if not url:
            url = await self._lookup_tunnel_url_via_api()

        if not url:
            raise RuntimeError("Failed to start ngrok tunnel within 15s")

        log.info("ngrok tunnel: %s", url)
        return url
