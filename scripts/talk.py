#!/usr/bin/env python3
"""Push-to-talk voice agent client.

Records audio from your microphone, sends it to the voice agent server,
prints the transcript and response, and plays back the agent's audio.

Dependencies: pip install sounddevice httpx numpy

Usage:
    python scripts/talk.py --server 192.168.1.100:8088
    python scripts/talk.py --server localhost:8088 --no-audio
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import wave

import httpx
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000


def record_until_enter() -> np.ndarray:
    """Record from mic until Enter is pressed. Returns float32 16kHz mono."""
    chunks = []
    stop = threading.Event()

    def callback(indata, frames, _time_info, status):
        if not stop.is_set():
            chunks.append(indata[:, 0].copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=1024, callback=callback
    )
    stream.start()
    input()  # Block until Enter
    stop.set()
    stream.stop()
    stream.close()

    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks)


def audio_to_wav(audio: np.ndarray) -> bytes:
    """Encode float32 audio to WAV bytes."""
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_wav_b64(audio_b64: str):
    """Decode base64 WAV and play through speakers."""
    if not audio_b64:
        return
    wav_bytes = base64.b64decode(audio_b64)
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    sd.play(audio, samplerate=sr)
    sd.wait()


def _print_latency(latency: dict):
    """Print the latency summary line plus LLM and TTS detail breakdowns."""
    # Summary line
    print(
        f"       [ASR {latency.get('asr_ms', '?')}ms | LLM {latency.get('llm_ms', '?')}ms | TTS {latency.get('tts_ms', '?')}ms | Total {latency.get('total_ms', '?')}ms]"
    )

    # LLM detail
    llm_parts = []
    if latency.get("llm_first_token_ms") is not None:
        llm_parts.append(f"first_token={latency['llm_first_token_ms']}ms")
    if latency.get("llm_generation_ms") is not None:
        llm_parts.append(f"gen={latency['llm_generation_ms']}ms")
    if latency.get("llm_tokens") is not None:
        llm_parts.append(f"{latency['llm_tokens']}tok")
    if latency.get("llm_tokens_per_sec") is not None:
        llm_parts.append(f"{latency['llm_tokens_per_sec']}tok/s")
    if llm_parts:
        print(f"        LLM: {' | '.join(llm_parts)}")

    # TTS detail
    tts_parts = []
    if latency.get("tts_first_token_ms") is not None:
        tts_parts.append(f"first_tok={latency['tts_first_token_ms']}ms")
    if latency.get("tts_first_audio_ms") is not None:
        tts_parts.append(f"first_audio={latency['tts_first_audio_ms']}ms")
    if latency.get("tts_model_ms") is not None:
        tts_parts.append(f"model={latency['tts_model_ms']}ms")
    if latency.get("tts_tokens") is not None:
        tts_parts.append(f"{latency['tts_tokens']}tok")
    if tts_parts:
        print(f"        TTS: {' | '.join(tts_parts)}")


def _record_and_send(client: httpx.Client, base_url: str, args, history: list[dict]) -> bool:
    """Record one push-to-talk turn, send it, print results, update history.

    Returns False when the user asked to quit, True to keep looping.
    """
    line = input("[Press ENTER to talk] ")
    if line.strip().lower() == "q":
        return False

    print("Recording... (press ENTER to stop)")
    audio = record_until_enter()
    duration = len(audio) / SAMPLE_RATE
    if duration < 0.3:
        print("Too short, try again.\n")
        return True
    print(f"Recorded {duration:.1f}s, sending...")

    wav_bytes = audio_to_wav(audio)
    data = {"history": json.dumps(history[-20:])}
    if args.voice:
        data["voice"] = args.voice

    try:
        resp = client.post(
            f"{base_url}/api/chat",
            files={"audio": ("recording.wav", wav_bytes, "audio/wav")},
            data=data,
        )
        resp.raise_for_status()
    except httpx.HTTPError as e:
        print(f"Error: {e}\n")
        return True

    result = resp.json()
    transcript = result.get("transcript", "")
    response = result.get("response", "")
    latency = result.get("latency", {})

    print(f"\nYou:   {transcript}")
    print(f"Agent: {response}")
    if latency:
        _print_latency(latency)

    if transcript:
        history.append({"role": "user", "content": transcript})
    if response:
        history.append({"role": "assistant", "content": response})

    if not args.no_audio and result.get("audio_base64"):
        play_wav_b64(result["audio_base64"])

    print()
    return True


def main():
    parser = argparse.ArgumentParser(description="Push-to-talk voice agent client")
    parser.add_argument("--server", default="localhost:8088", help="Server host:port")
    parser.add_argument("--voice", default=None, help="TTS voice (default: server config)")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio playback")
    parser.add_argument("--no-tls", action="store_true", help="Use http instead of https")
    args = parser.parse_args()

    scheme = "http" if args.no_tls else "https"
    base_url = f"{scheme}://{args.server}"
    history: list[dict] = []

    print("Voice Agent — Push to Talk")
    print(f"Server: {base_url}")
    print("Press Enter to start recording, Enter again to send.")
    print("Type 'q' + Enter to quit.\n")

    client = httpx.Client(verify=False, timeout=httpx.Timeout(60.0, read=None))

    while True:
        if not _record_and_send(client, base_url, args, history):
            break

    client.close()
    print("Bye!")


if __name__ == "__main__":
    main()
