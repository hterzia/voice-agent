"""ADB controller for phone call management and audio streaming."""

from __future__ import annotations

import asyncio
import logging
import re
from enum import Enum

log = logging.getLogger(__name__)


class CallState(Enum):
    IDLE = "idle"
    RINGING = "ringing"
    OFFHOOK = "offhook"
    UNKNOWN = "unknown"


class ADBTimeoutError(Exception):
    """ADB command timed out."""


class ADBCommandError(Exception):
    """ADB command returned non-zero exit code."""

    def __init__(self, returncode: int, stderr: str) -> None:
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(f"ADB command failed (rc={returncode}): {stderr}")


class ADBController:
    """Async wrapper over ADB shell commands. All phone interaction goes through this class."""

    DEFAULT_TIMEOUT = 5.0

    def __init__(self, device_id: str | None = None) -> None:
        self._device_id = device_id

    def _adb_args(self) -> list[str]:
        """Base ADB command args, optionally targeting a specific device."""
        if self._device_id:
            return ["adb", "-s", self._device_id]
        return ["adb"]

    async def shell(self, cmd: str, timeout: float | None = None) -> str:
        """Run an ADB shell command with timeout."""
        timeout = timeout or self.DEFAULT_TIMEOUT
        args = self._adb_args() + ["shell", cmd]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError as err:
            proc.kill()
            await proc.wait()
            raise ADBTimeoutError(f"ADB command timed out after {timeout}s: {cmd}") from err

        if proc.returncode != 0:
            raise ADBCommandError(proc.returncode, stderr.decode())

        return stdout.decode().strip()

    # ── Call control ─────────────────────────────────────────

    async def get_call_state(self) -> CallState:
        """Poll the phone's current call state."""
        try:
            output = await self.shell("dumpsys telephony.registry | grep mCallState")
        except (ADBTimeoutError, ADBCommandError):
            return CallState.UNKNOWN

        match = re.search(r"mCallState=(\d+)", output)
        if match:
            state_int = int(match.group(1))
            return {
                0: CallState.IDLE,
                1: CallState.RINGING,
                2: CallState.OFFHOOK,
            }.get(state_int, CallState.UNKNOWN)

        upper = output.upper()
        if "RINGING" in upper:
            return CallState.RINGING
        if "OFFHOOK" in upper:
            return CallState.OFFHOOK
        if "IDLE" in upper:
            return CallState.IDLE

        return CallState.UNKNOWN

    async def get_caller_id(self) -> str:
        """Get the incoming caller's number from the call log.

        Uses content://call_log/calls (type=1 = incoming) which is more
        reliable than dumpsys telephony.registry mCallIncomingNumber.
        """
        try:
            output = await self.shell(
                "content query --uri content://call_log/calls"
                " --projection number:type:date"
                " --sort 'date DESC'"
                ' --where "type=1"'
            )
            # Parse first row: "Row: 0 number=+17345550150, type=1, date=..."
            for line in output.splitlines():
                if "number=" in line:
                    # Extract number=VALUE from the line
                    idx = line.index("number=")
                    rest = line[idx:]  # "number=+17345550150, type=1, ..."
                    number = rest.split(",")[0].split("=", 1)[1].strip()
                    if number:
                        return number
                    break
        except (ADBTimeoutError, ADBCommandError):
            pass
        return "unknown"

    async def answer_call(self) -> None:
        """Answer an incoming call."""
        await self.shell("input keyevent 5")

    async def place_call(self, number: str) -> None:
        """Place an outgoing call."""
        await self.shell(f"am start -a android.intent.action.CALL -d tel:{number}")

    async def hang_up(self) -> None:
        """End the current call."""
        await self.shell("input keyevent 6")

    # ── Device management ────────────────────────────────────

    async def keep_awake(self, enabled: bool) -> None:
        """Prevent/allow the phone from sleeping."""
        if enabled:
            await self.shell("svc power stayon true")
            await self.shell("settings put global stay_on_while_plugged_in 3")
        else:
            await self.shell("svc power stayon false")

    async def is_connected(self) -> bool:
        """Check if an ADB device is connected."""
        try:
            args = self._adb_args() + ["get-state"]
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            return "device" in stdout.decode()
        except (TimeoutError, Exception):
            return False

    async def is_rooted(self) -> bool:
        """Check if the device has root access."""
        try:
            output = await self.shell("su -c 'id'")
            return "uid=0" in output
        except (ADBTimeoutError, ADBCommandError):
            return False

    # ── Audio (long-running subprocesses) ────────────────────

    async def start_capture(
        self, card: int, device: int, rate: int, channels: int
    ) -> asyncio.subprocess.Process:
        """Start tinycap for audio capture. Returns the subprocess."""
        args = self._adb_args() + [
            "shell",
            f"su -c 'tinycap /proc/self/fd/1 -D {card} -d {device} -c {channels} -r {rate} -b 16'",
        ]
        return await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def start_playback(
        self, card: int, device: int, rate: int, channels: int
    ) -> asyncio.subprocess.Process:
        """Start tinyplay for audio playback. Returns the subprocess."""
        args = self._adb_args() + [
            "shell",
            f"su -c 'tinyplay /proc/self/fd/0 -D {card} -d {device} -c {channels} -r {rate} -b 16'",
        ]
        return await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    # ── VoLTE audio (Java DEX processes) ────────────────────

    async def start_volte_capture(
        self, dex_path: str = "/data/local/tmp/volte.dex"
    ) -> asyncio.subprocess.Process:
        """Start VoLTECapture for VOICE_DOWNLINK streaming to stdout. Runs as root."""
        args = self._adb_args() + [
            "shell",
            f"su -c 'CLASSPATH={dex_path} app_process / VoLTECapture'",
        ]
        return await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def start_volte_inject(
        self, dex_path: str = "/data/local/tmp/volte.dex"
    ) -> asyncio.subprocess.Process:
        """Start VoLTEInject for stdin-to-Telephony-TX playback. Runs as uid 1001."""
        args = self._adb_args() + [
            "shell",
            f"""su -c "su 1001 sh -c 'CLASSPATH={dex_path} app_process / VoLTEInject'" """,
        ]
        return await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    async def mute_microphone(self, dex_path: str = "/data/local/tmp/volte.dex") -> None:
        """Mute the phone mic via AudioSystem. Persists until unmuted."""
        await self.shell(
            f"su -c 'CLASSPATH={dex_path} app_process / VoLTEInject --mute'",
            timeout=8.0,
        )

    async def unmute_microphone(self, dex_path: str = "/data/local/tmp/volte.dex") -> None:
        """Unmute the phone mic."""
        await self.shell(
            f"su -c 'CLASSPATH={dex_path} app_process / VoLTEInject --unmute'",
            timeout=8.0,
        )

    async def push_dex(self, local_path: str, remote_path: str) -> None:
        """Push a DEX file to the phone."""
        args = self._adb_args() + ["push", local_path, remote_path]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=10.0)

    # ── ALSA discovery ───────────────────────────────────────

    async def list_sound_cards(self) -> str:
        """List ALSA sound cards."""
        return await self.shell("su -c 'cat /proc/asound/cards'")

    async def list_pcm_devices(self) -> str:
        """List ALSA PCM devices."""
        return await self.shell("su -c 'cat /proc/asound/pcm'")

    async def dump_mixer(self, card: int) -> str:
        """Dump mixer controls for a sound card."""
        return await self.shell(f"su -c 'tinymix -D {card}'")
