#!/usr/bin/env python3
"""Phone call gateway: place call, capture caller audio, run ASR→LLM→TTS, inject via Telephony TX.

Uses setPreferredDevice(TYPE_TELEPHONY) to route TTS into the call uplink.
Mic is muted once at call start and stays muted until call ends.
"""

import asyncio
import io
import logging
import re
import subprocess
import sys
import wave

import httpx
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("phone_call")

API_BASE = "https://localhost:8088"
DEX = "/data/local/tmp/call_capture.dex"
LLM_MODEL = "gemma-4-e4b"

# Android TelephonyManager.CALL_STATE_OFFHOOK — an active (connected) call.
CALL_STATE_OFFHOOK = 2


def adb(cmd: str, timeout: float = 15) -> str:
    r = subprocess.run(f"adb {cmd}", shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def get_call_state() -> int:
    out = adb("shell dumpsys telephony.registry 2>/dev/null | grep mCallState | head -1")
    m = re.search(r"mCallState=(\d+)", out)
    return int(m.group(1)) if m else -1


def place_call(number: str):
    adb(f'shell "am start -a android.intent.action.CALL -d tel:{number}"')


def hang_up():
    adb("shell input keyevent KEYCODE_ENDCALL")


def phone_mute_mic():
    """Mute mic — persists until explicitly unmuted."""
    adb(f'shell su -c "CLASSPATH={DEX} app_process / CallAudioInjector --mute"', timeout=8)
    log.info("Mic muted")


def phone_unmute_mic():
    """Unmute mic."""
    try:
        adb(f'shell su -c "CLASSPATH={DEX} app_process / CallAudioInjector --unmute"', timeout=8)
    except Exception:
        log.warning("Unmute command failed (continuing)", exc_info=True)
    log.info("Mic unmuted")


def inject_audio_file(raw_path_on_phone: str):
    """Play a raw PCM file (48kHz mono 16-bit) into the call uplink via Telephony TX.
    Runs as uid 1001 for MODIFY_PHONE_STATE permission."""
    result = adb(
        f"shell su -c \"su 1001 sh -c 'CLASSPATH={DEX} app_process / CallAudioInjector -f {raw_path_on_phone} -r 48000 -M'\"",
        timeout=30,
    )
    log.debug("Inject: %s", result)


def capture_downlink(duration_s: int = 4) -> np.ndarray | None:
    """Capture VOICE_DOWNLINK (source 3) as root. Returns 16kHz PCM."""
    phone_raw = "/data/local/tmp/call_chunk.raw"
    adb(
        f'shell su -c "CLASSPATH={DEX} app_process / MicTest -s 3 -t {duration_s} -o {phone_raw}"',
        timeout=duration_s + 10,
    )
    local_raw = "/tmp/call_chunk.raw"
    adb(f"pull {phone_raw} {local_raw}")
    try:
        data = np.fromfile(local_raw, dtype=np.int16)
        return data if len(data) > 500 else None
    except Exception:
        log.warning("Failed to read captured downlink chunk", exc_info=True)
        return None


def tts_wav_to_phone_raw(wav_bytes: bytes) -> str:
    """Convert TTS WAV to 48kHz mono raw PCM on the phone. Returns phone path."""
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "r") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)

    if nch == 2:
        pcm = pcm.reshape(-1, 2).mean(axis=1)

    # Resample to 48kHz
    if sr != 48000:
        ratio = 48000 / sr
        new_len = int(len(pcm) * ratio)
        idx = np.arange(new_len) / ratio
        i0 = np.clip(idx.astype(int), 0, len(pcm) - 1)
        i1 = np.minimum(i0 + 1, len(pcm) - 1)
        frac = idx - i0
        pcm = pcm[i0] * (1 - frac) + pcm[i1] * frac

    pcm_16 = np.clip(pcm, -32768, 32767).astype(np.int16)
    local = "/tmp/tts_inject.raw"
    pcm_16.tofile(local)
    adb(f"push {local} /data/local/tmp/tts_inject.raw")
    return "/data/local/tmp/tts_inject.raw"


def pcm_to_wav(pcm: np.ndarray, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.clip(-32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


async def asr(wav_bytes: bytes) -> str:
    async with httpx.AsyncClient(verify=False) as c:
        r = await c.post(
            f"{API_BASE}/api/asr", files={"audio": ("a.wav", wav_bytes, "audio/wav")}, timeout=15
        )
        return r.json().get("transcript", "")


async def llm(transcript: str, history: list) -> tuple[str, list]:
    msgs = (
        [
            {
                "role": "system",
                "content": (
                    "You are a helpful voice assistant on a phone call. "
                    "Keep responses to 1-2 short sentences. Be conversational. "
                    "No markdown. /no_think"
                ),
            }
        ]
        + history
        + [{"role": "user", "content": transcript}]
    )

    async with httpx.AsyncClient(verify=False) as c:
        r = await c.post(
            "http://localhost:8012/v1/chat/completions",
            json={
                "model": LLM_MODEL,
                "messages": msgs,
                "max_tokens": 150,
                "temperature": 0.7,
            },
            timeout=30,
        )
        text = strip_think(r.json()["choices"][0]["message"]["content"])

    history.append({"role": "user", "content": transcript})
    history.append({"role": "assistant", "content": text})
    return text, history


async def tts(text: str) -> bytes:
    async with httpx.AsyncClient(verify=False) as c:
        r = await c.post(f"{API_BASE}/api/tts", json={"text": text}, timeout=30)
        return r.content


async def say(text: str):
    """TTS + inject into call."""
    wav = await tts(text)
    phone_raw = await asyncio.get_event_loop().run_in_executor(None, tts_wav_to_phone_raw, wav)
    await asyncio.get_event_loop().run_in_executor(None, inject_audio_file, phone_raw)


async def run_call(number: str):
    log.info("=" * 50)
    log.info("  PHONE CALL — Calling %s", number)
    log.info("=" * 50)

    place_call(number)

    log.info("Waiting for offhook...")
    for _ in range(30):
        await asyncio.sleep(1)
        if get_call_state() == CALL_STATE_OFFHOOK:
            break
    else:
        log.error("Call didn't connect")
        hang_up()
        return

    # Mute mic IMMEDIATELY
    log.info("Call dialing — muting mic NOW")
    await asyncio.get_event_loop().run_in_executor(None, phone_mute_mic)

    log.info(">>> ANSWER YOUR PHONE — you have 15 seconds <<<")
    await asyncio.sleep(15)

    if get_call_state() != CALL_STATE_OFFHOOK:
        log.error("Call dropped")
        phone_unmute_mic()
        hang_up()
        return

    # Greeting
    log.info("Sending greeting...")
    await say("Hello! I'm an AI voice assistant. How can I help you today?")

    log.info("Conversation started. Listening...")
    history = []
    silence_count = 0

    try:
        for turn in range(1, 100):
            if get_call_state() != CALL_STATE_OFFHOOK:
                log.info("Call ended")
                break

            log.info("--- Turn %d: Listening (4s) ---", turn)
            audio = await asyncio.get_event_loop().run_in_executor(None, capture_downlink, 4)

            if audio is None:
                silence_count += 1
                if silence_count > 8:
                    log.info("Too much silence")
                    break
                continue

            rms = float(np.sqrt(np.mean(audio.astype(float) ** 2)))
            log.info("RMS=%.0f (%d samples)", rms, len(audio))

            if rms < 50:
                silence_count += 1
                if silence_count > 8:
                    break
                continue

            silence_count = 0
            wav_bytes = pcm_to_wav(audio.astype(float), rate=16000)

            log.info("ASR...")
            transcript = await asr(wav_bytes)
            if not transcript.strip():
                continue

            log.info(">>> User: %s", transcript)

            if any(
                kw in transcript.lower() for kw in ["goodbye", "bye bye", "hang up", "end call"]
            ):
                await say("Goodbye! Have a great day.")
                await asyncio.sleep(3)
                break

            log.info("LLM...")
            response, history = await llm(transcript, history)
            log.info("<<< AI: %s", response)

            log.info("Speaking...")
            await say(response)

    except KeyboardInterrupt:
        log.info("Interrupted")
    except Exception:
        log.exception("Error")
    finally:
        log.info("Cleaning up...")
        phone_unmute_mic()
        hang_up()
        log.info("Done.")


if __name__ == "__main__":
    number = sys.argv[1] if len(sys.argv) > 1 else "3135550177"
    asyncio.run(run_call(number))
