# Automated Bidirectional Phone Call Testing Research

**Date:** 2026-03-30
**Goal:** Automated test harness: server places call to phone, sends test audio, captures AI response, measures latency/quality.
**Setup:** Linux server (Python 3.12, Docker, ADB) + rooted Android phone (T-Mobile SIM) connected via USB.

---

## Table of Contents

1. [Executive Summary & Recommendation](#1-executive-summary--recommendation)
2. [Twilio Programmable Voice](#2-twilio-programmable-voice)
3. [pjsip / pjsua2 on the Server](#3-pjsip--pjsua2-on-the-server)
4. [FreeSWITCH / Asterisk Quick Setup](#4-freeswitch--asterisk-quick-setup)
5. [SIP App on Phone (Linphone / Obi-Fi)](#5-sip-app-on-phone-linphone--obi-fi)
6. [Linphone Server + Phone (SIP-to-SIP)](#6-linphone-server--phone-sip-to-sip)
7. [Python SIP Libraries](#7-python-sip-libraries)
8. [Auto-Answer on Android via ADB](#8-auto-answer-on-android-via-adb)
9. [Audio Path Analysis: SIP vs Cellular](#9-audio-path-analysis-sip-vs-cellular)
10. [RECOMMENDED: Twilio (fastest) + Linphone SIP-to-SIP (free)](#10-recommended-solutions)
11. [Complete Implementation: Twilio Approach](#11-complete-implementation-twilio-approach)
12. [Complete Implementation: Linphone SIP-to-SIP Approach](#12-complete-implementation-linphone-sip-to-sip-approach)

---

## 1. Executive Summary & Recommendation

**Two viable approaches, depending on whether you need real PSTN (cellular) calls:**

| Approach | Cost | Setup Time | Real PSTN? | Audio Path | Complexity |
|----------|------|------------|------------|------------|------------|
| **Twilio Media Streams** | ~$0.02/min + $1.15/mo | 30 min | YES (T-Mobile cellular) | Cellular modem (real call) | Medium |
| **Linphone SIP-to-SIP** | FREE | 45 min | No (SIP over WiFi) | Android media stack (VoIP) | Low |
| FreeSWITCH + SIP trunk | $0.01/min + setup | 2-4 hours | YES | Cellular modem | High |
| pjsua2 + SIP trunk | $0.01/min + setup | 2-3 hours | YES | Cellular modem | High |
| pyVoIP | Free | 1 hour | No (SIP only) | Android media stack | Medium |

### Primary Recommendation: Twilio (for real cellular testing)

- Real PSTN call over T-Mobile VoLTE -- tests the actual audio path users experience
- Inline TwiML means no webhook server needed for call setup
- BUT: WebSocket URL for Media Streams must be publicly accessible (need ngrok/tunnel)
- Cost: ~$0.02/min ($1.20/hour of testing). 100 test calls of 30 seconds = ~$1.00
- Trial account gives free credits to start

### Secondary Recommendation: Linphone SIP-to-SIP (for free, fast iteration)

- No PSTN, no cost -- server and phone both register on sip.linphone.org
- Server calls phone's SIP address directly
- Audio goes through Android media stack but NOT through cellular modem/VoLTE
- Best for rapid iteration on the test harness before spending money on Twilio

---

## 2. Twilio Programmable Voice

### How It Works

1. Server uses Twilio REST API to place outbound call to the Android phone's real number
2. TwiML instructions tell Twilio to open a bidirectional WebSocket (Media Stream) to your server
3. Server receives caller audio via WebSocket, sends test audio back via WebSocket
4. Audio format: **mu-law (audio/x-mulaw), 8000 Hz, mono, base64 encoded over JSON/WebSocket**

### Pricing (US, 2026)

| Item | Cost |
|------|------|
| Outbound call to US mobile | $0.014/min |
| Media Streams surcharge | $0.004/min |
| **Total per minute** | **$0.018/min** |
| Phone number (monthly) | $1.15/mo |
| Trial credits | ~$15 free |

For testing: 100 calls x 30 seconds each = 50 minutes = **$0.90 total**

### Architecture

```
Server (FastAPI+WebSocket) <--wss--> Twilio Cloud <--PSTN--> T-Mobile <--VoLTE--> Android Phone
                                                                                      |
                                                                             Voice AI Pipeline
                                                                          (mic -> VAD -> ASR -> LLM -> TTS -> speaker)
```

### Audio Format Details

- **Receiving from phone:** JSON WebSocket messages, `media.payload` = base64-encoded mu-law, 8kHz
- **Sending to phone:** Same format -- mu-law, 8kHz, base64, no WAV headers
- **Conversion:** PCM 16-bit -> mu-law via `audioop.lin2ulaw()` (Python 3.12 has audioop; for 3.13+ use `audioop-lts`)
- **Messages are buffered** and played in order; send a `clear` message to interrupt

### WebSocket Message Formats

**Receiving audio from phone:**
```json
{
  "event": "media",
  "sequenceNumber": "4",
  "media": {
    "track": "inbound",
    "chunk": "2",
    "timestamp": "5",
    "payload": "<base64-encoded-mulaw>"
  },
  "streamSid": "MZXXX..."
}
```

**Sending audio to phone:**
```json
{
  "event": "media",
  "streamSid": "MZXXX...",
  "media": {
    "payload": "<base64-encoded-mulaw>"
  }
}
```

**Clear buffered audio:**
```json
{
  "event": "clear",
  "streamSid": "MZXXX..."
}
```

**Stream start event (received on connect):**
```json
{
  "event": "start",
  "start": {
    "streamSid": "MZXXX...",
    "callSid": "CAXXX...",
    "mediaFormat": {
      "encoding": "audio/x-mulaw",
      "sampleRate": 8000,
      "channels": 1
    }
  }
}
```

### Critical Constraint

The WebSocket URL in `<Connect><Stream url="wss://..." />` **must be publicly accessible**. Twilio's cloud initiates the connection TO your server. Options:
1. **ngrok** (`ngrok http 5000` gives you `wss://xxxx.ngrok.io`) -- easiest for testing
2. **Cloudflare Tunnel** -- free, stable URLs, no bandwidth limits
3. **Direct public IP** -- if your server has one, just use it with a self-signed cert
4. **localhost.run** -- `ssh -R 80:localhost:5000 nokey@localhost.run` -- zero install

### Inline TwiML (No Webhook Server for Call Setup)

You can pass TwiML directly in the API call (max 4000 chars), avoiding the need for a webhook to serve TwiML:

```python
twiml = f'''<Response><Connect><Stream url="wss://{PUBLIC_HOST}/media-stream" /></Connect></Response>'''
call = client.calls.create(
    from_=TWILIO_NUMBER,
    to=PHONE_NUMBER,
    twiml=twiml
)
```

Only the WebSocket endpoint needs to be publicly accessible.

---

## 3. pjsip / pjsua2 on the Server

### Overview

pjsip is the gold-standard SIP library, powering Asterisk and many commercial products. pjsua2 provides Python bindings via SWIG.

### Installation

```bash
# Option 1: pip (may be outdated -- v2.12 from 2023)
pip install pjsua2

# Option 2: Build from source (recommended)
sudo apt install build-essential python3-dev swig
git clone https://github.com/pjsip/pjproject.git
cd pjproject
./configure --with-python CFLAGS=-fPIC
make dep && make
cd pjsip-apps/src/swig && make && make install
```

### Capabilities

- Full SIP client: register with any SIP server, make/receive calls
- Play WAV files into calls, record received audio
- Custom AudioMediaPort for real-time audio injection/capture
- SRTP support for encrypted calls
- PCMU/PCMA/Opus codecs

### Outbound PSTN Calls

Requires a SIP trunk provider (VoIP.ms, Twilio SIP, etc.) to bridge to PSTN:

```python
import pjsua2 as pj

ep = pj.Endpoint()
ep.libCreate()
ep.libInit(pj.EpConfig())
tp = pj.TransportConfig()
tp.port = 5060
ep.transportCreate(pj.PJSIP_TRANSPORT_UDP, tp)
ep.libStart()

acc_cfg = pj.AccountConfig()
acc_cfg.idUri = "sip:user@voipms.example.com"
acc_cfg.regConfig.registrarUri = "sip:voipms.example.com"
cred = pj.AuthCredInfo("digest", "*", "user", 0, "password")
acc_cfg.sipConfig.authCreds.append(cred)

acc = pj.Account()
acc.create(acc_cfg)

call = pj.Call(acc)
call.makeCall("sip:+1XXXXXXXXXX@voipms.example.com", pj.CallOpParam())
```

### Verdict

- **Pros:** Most powerful and flexible SIP library, production-grade
- **Cons:** Building from source is painful, Python bindings are SWIG-generated (not Pythonic), learning curve is steep
- **Setup time:** 2-3 hours
- **Best for:** If you already have pjsip experience or need maximum control

---

## 4. FreeSWITCH / Asterisk Quick Setup

### FreeSWITCH Docker

```yaml
# docker-compose.yml
services:
  freeswitch:
    image: bettervoice/freeswitch-container:latest
    ports:
      - "5060:5060/udp"    # SIP
      - "5060:5060/tcp"
      - "8021:8021/tcp"    # ESL
      - "16384-20000:16384-20000/udp"  # RTP
    volumes:
      - ./freeswitch-config:/etc/freeswitch
```

### Python Control via ESL

```python
# pip install greenswitch
import greenswitch

fs = greenswitch.InboundESL(host='127.0.0.1', port=8021, password='ClueCon')
fs.connect()

# Originate call to phone via SIP trunk
fs.send(
    'api originate {origination_caller_id_number=+15551234567}'
    'sofia/gateway/my_trunk/+1XXXXXXXXXX &playback(/tmp/test_audio.wav)'
)
```

### Audio Injection

- `playback` application: play WAV files into call
- `record` application: record call audio
- `uuid_broadcast`: inject audio into an active call
- `mod_audio_stream`: stream audio to/from WebSocket (newer FreeSWITCH)

### Verdict

- **Pros:** Full PBX capabilities, ESL provides good Python control
- **Cons:** Configuration is complex (XML hell), Docker image is large, SIP trunk still needed for PSTN
- **Setup time:** 2-4 hours for a working outbound call
- **Can you do this in 30 minutes?** No. Configuration alone takes longer than that unless you've done it before.

---

## 5. SIP App on Phone (Linphone / Obi-Fi)

### Linphone on Android

- Install from Play Store or F-Droid
- Register with sip.linphone.org (free account) or any SIP server
- **Auto-answer:** Settings -> enable auto-answer (answers all incoming SIP calls automatically)
- Audio goes through Android's media stack (speaker + mic)

### Obi-Fi

- Similar concept, but less commonly used
- SIP client that registers with a SIP server
- Auto-answer capability depends on the app

### Critical Question: Does SIP Audio Activate the Same Path as a Real Call?

**No, it does not.**

- **Cellular call (VoLTE):** Audio goes through the cellular modem and radio interface. The OS uses the telephony audio path with hardware-optimized AEC/AGC/NS. This is what real users experience.
- **SIP/VoIP call:** Audio goes through the Android media stack (OpenSL ES / AAudio). The app controls audio routing. It does NOT go through the cellular modem.

**Implications for testing:**
- SIP testing validates your AI pipeline end-to-end (latency, ASR accuracy, TTS quality)
- SIP testing does NOT validate cellular audio quality (codec compression, network jitter, VoLTE quirks)
- For comprehensive testing, use both: SIP for fast iteration, Twilio/PSTN for final validation

---

## 6. Linphone Server + Phone (SIP-to-SIP)

### Architecture

```
Server (linphonec CLI)  ----SIP----> sip.linphone.org <----SIP---- Linphone App (Android)
       |                                                                    |
  Plays WAV files                                                  Auto-answers, routes
  Records response                                                 audio to speaker+mic
       |                                                                    |
  Test harness                                                      Voice AI Pipeline
  (Python subprocess)                                            (hears TTS through speaker,
                                                                  speaks into mic -> VAD -> ASR...)
```

### Server Setup

```bash
# Install linphone CLI
sudo apt install linphone-cli

# Or use linphone-sip-audio-injector (HTTP API wrapper)
git clone https://github.com/rathnavel/linphone-sip-audio-injector.git
pip install -r requirements.txt
```

### linphonec Commands

```bash
linphonec
> register sip:testserver@sip.linphone.org sip.linphone.org password123
> call sip:testphone@sip.linphone.org
> play /path/to/test_audio.wav     # play WAV to remote party
> record /path/to/response.wav     # record from remote party
> terminate                        # hang up
```

### linphone-sip-audio-injector (HTTP API)

```bash
# Start server
python -m app.main

# Place call
curl -X POST http://localhost:8000/api/v1/call/start \
  -H "Content-Type: application/json" \
  -d '{"destination": "sip:testphone@sip.linphone.org"}'

# Inject audio
curl -X POST http://localhost:8000/api/v1/call/playAudio \
  -H "Content-Type: application/json" \
  -d '{"filename": "test_audio.wav"}'

# End call
curl -X POST http://localhost:8000/api/v1/call/end
```

### Limitations

- `linphone-sip-audio-injector` only sends audio -- it does NOT capture/record the response
- `linphonec` can record but control is via interactive CLI (needs `linphonecsh` for scripted control)
- WAV files must be 8-48kHz, mono/stereo, 16-bit
- No real-time streaming -- file-based playback only

### Verdict

- **Pros:** Free, no PSTN costs, simple setup, good for rapid iteration
- **Cons:** No real cellular audio path, limited programmatic audio capture, linphonec is clunky
- **Setup time:** 45 minutes
- **Cost:** Free

---

## 7. Python SIP Libraries

### pyVoIP

```python
from pyVoIP.VoIP import VoIPPhone, CallState
import time, wave

phone = VoIPPhone(
    server='sip.linphone.org',
    port=5060,
    username='testserver',
    password='password123',
    myIP='192.168.1.100'
)
phone.start()

# Place outbound call
call = phone.call('testphone@sip.linphone.org')

# Wait for answer
while call.state != CallState.ANSWERED:
    time.sleep(0.1)

# Send audio
with wave.open('test.wav', 'rb') as f:
    data = f.readframes(f.getnframes())
    call.write_audio(data)

# Read response audio
response_audio = b''
while call.state == CallState.ANSWERED:
    chunk = call.read_audio(160)  # 160 bytes = 20ms of PCMU
    response_audio += chunk
    time.sleep(0.02)

phone.stop()
```

**Limitations:**
- PCMU only (8kHz, 8-bit) for outbound calls
- Bidirectional audio has NAT issues (needs single-socket patch)
- Audio quality "isn't the best"
- Still in development
- `audioop` dependency (deprecated in Python 3.11, removed in 3.13 -- use `audioop-lts`)

### PySIP

- Newer library, focuses on SIP signaling
- Has `call_handler.say()` for TTS but no raw audio streaming documented
- Not suitable for our use case (no bidirectional raw audio)

### Verdict

- pyVoIP is the only pure-Python option that can do bidirectional audio
- Good enough for SIP-to-SIP testing but fragile
- Not recommended for PSTN calls

---

## 8. Auto-Answer on Android via ADB

### Method 1: Persistent Auto-Answer Property (Best)

```bash
# Enable auto-answer after 2 seconds (persists across reboots)
adb shell setprop persist.sys.tel.autoanswer.ms 2000

# Disable
adb shell setprop persist.sys.tel.autoanswer.ms 0
```

**Note:** This property may not be available on all Android builds. Works on AOSP-based ROMs. On a rooted phone, you can set it regardless.

### Method 2: Answer via Key Event

```bash
# Answer ringing call
adb shell input keyevent KEYCODE_CALL     # keycode 5
# or
adb shell input keyevent 5
```

### Method 3: Telecom Service

```bash
adb shell service call phone 5
```

### Method 4: For Android Automotive/AOSP

```bash
adb shell am broadcast -a com.android.car.dialer.intent.action.adb \
  --es "action" "rcvCall" --es "id" "PHONE_NUMBER"
```

### Recommended: Method 1 + Method 2 as Fallback

Set persistent auto-answer, and also have the test harness poll for ringing state and send keyevent 5 as backup:

```python
import subprocess, time

def setup_auto_answer():
    subprocess.run(['adb', 'shell', 'setprop', 'persist.sys.tel.autoanswer.ms', '2000'])

def wait_and_answer(timeout=10):
    """Fallback: monitor call state and answer via keyevent"""
    for _ in range(timeout * 10):
        result = subprocess.run(
            ['adb', 'shell', 'dumpsys', 'telephony.registry'],
            capture_output=True, text=True
        )
        if 'RINGING' in result.stdout:
            time.sleep(0.5)
            subprocess.run(['adb', 'shell', 'input', 'keyevent', '5'])
            return True
        time.sleep(0.1)
    return False
```

### Speaker + Audio Routing via ADB

```bash
# Enable speakerphone during call (so phone's speaker plays audio for the room/mic)
adb shell input keyevent KEYCODE_VOLUME_UP   # ensure volume is up
adb shell media volume --stream 0 --set 15   # voice call stream to max

# For SIP calls (Linphone), audio routing is app-controlled
```

---

## 9. Audio Path Analysis: SIP vs Cellular

### Cellular Call (VoLTE / T-Mobile)

```
Server audio -> Twilio -> PSTN -> T-Mobile VoLTE -> Cellular modem -> Telephony audio path
                                                                           |
                                                                    HW AEC/AGC/NS
                                                                           |
                                                                    Speaker output
                                                                           |
                                                              Phone's microphone picks up
                                                                    AI voice response
                                                                           |
                                                                    Cellular modem -> VoLTE -> PSTN -> Twilio -> Server
```

- Tests the REAL audio path including: VoLTE codec (EVS/AMR-WB), cellular AEC, network jitter, T-Mobile audio processing
- This is what actual phone callers will experience

### SIP/VoIP Call (Linphone)

```
Server audio -> SIP server -> Internet -> Linphone app -> Android AudioTrack -> Speaker
                                                                                   |
                                                                          Phone's mic picks up
                                                                             AI voice response
                                                                                   |
                                                              Linphone app -> Android AudioRecord -> SIP -> Server
```

- Tests the AI pipeline but through a different audio path
- Misses: VoLTE compression artifacts, cellular AEC behavior, T-Mobile network conditions
- Gets: End-to-end pipeline latency, ASR accuracy with clean audio, TTS quality

### Recommendation

Use **SIP for development/iteration** (free, fast, good enough for pipeline testing) and **Twilio/PSTN for validation** (real audio path, small cost).

---

## 10. RECOMMENDED Solutions

### Option A: Twilio (Real Cellular Calls) -- RECOMMENDED FOR VALIDATION

**Why:** Only way to test the real VoLTE audio path. Inline TwiML avoids webhook complexity. Cost is minimal for testing.

**Requirements:**
- Twilio account (free trial has ~$15 credit)
- A Twilio phone number ($1.15/mo)
- Public WebSocket endpoint (ngrok for testing)
- Python packages: `twilio`, `fastapi`, `uvicorn`, `websockets`

**Setup time:** 30 minutes
**Cost:** ~$0.02/min, or ~$1 per 100 test calls

### Option B: Linphone SIP-to-SIP (Free, No PSTN) -- RECOMMENDED FOR DEVELOPMENT

**Why:** Zero cost, quick setup, good enough for pipeline testing.

**Requirements:**
- `linphone-cli` on server (apt install)
- Linphone app on Android phone
- Two free accounts on sip.linphone.org
- Python for orchestration (subprocess to control linphonec)

**Setup time:** 45 minutes
**Cost:** Free

---

## 11. Complete Implementation: Twilio Approach

### Step 1: Install Dependencies

```bash
cd /mnt/nvme_fast/workspace/stt
source .venv/bin/activate
pip install twilio fastapi uvicorn websockets audioop-lts
```

### Step 2: Set Up Twilio

1. Create account at https://www.twilio.com/try-twilio
2. Get a phone number from the console
3. Note your Account SID, Auth Token, and phone number

### Step 3: Phone Auto-Answer

```bash
# On the Android phone (via ADB)
adb shell setprop persist.sys.tel.autoanswer.ms 2000
```

### Step 4: Start Tunnel

```bash
# Option 1: ngrok
ngrok http 5000
# Note the https://xxxx.ngrok-free.app URL

# Option 2: localhost.run (zero install)
ssh -R 80:localhost:5000 nokey@localhost.run
```

### Step 5: Test Harness Server

```python
#!/usr/bin/env python3
"""
Twilio bidirectional call test harness.
Places a call to the phone, streams test audio, captures AI response.
"""

import asyncio
import base64
import json
import os
import struct
import time
import wave
from pathlib import Path

import audioop
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket
from twilio.rest import Client

# ── Configuration ──────────────────────────────────────────────
TWILIO_ACCOUNT_SID = os.environ["TWILIO_ACCOUNT_SID"]
TWILIO_AUTH_TOKEN = os.environ["TWILIO_AUTH_TOKEN"]
TWILIO_PHONE_NUMBER = os.environ["TWILIO_PHONE_NUMBER"]  # +1XXXXXXXXXX
TARGET_PHONE_NUMBER = os.environ["TARGET_PHONE_NUMBER"]   # +1XXXXXXXXXX (Android)
PUBLIC_HOST = os.environ["PUBLIC_HOST"]                    # xxxx.ngrok-free.app

MULAW_RATE = 8000
MULAW_CHANNELS = 1
CHUNK_DURATION_MS = 20  # Send audio in 20ms chunks
CHUNK_SAMPLES = MULAW_RATE * CHUNK_DURATION_MS // 1000  # 160 samples

app = FastAPI()


def wav_to_mulaw_chunks(wav_path: str) -> list[bytes]:
    """Convert a WAV file to mu-law encoded chunks for Twilio."""
    with wave.open(wav_path, 'rb') as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        pcm_data = wf.readframes(wf.getnframes())

    # Convert to mono if stereo
    if channels == 2:
        pcm_data = audioop.tomono(pcm_data, sample_width, 1, 1)

    # Resample to 8000 Hz if needed
    if sample_rate != MULAW_RATE:
        pcm_data, _ = audioop.ratecv(
            pcm_data, sample_width, 1,
            sample_rate, MULAW_RATE, None
        )

    # Convert to 16-bit if needed
    if sample_width != 2:
        pcm_data = audioop.lin2lin(pcm_data, sample_width, 2)

    # Convert PCM to mu-law
    mulaw_data = audioop.lin2ulaw(pcm_data, 2)

    # Split into chunks
    chunks = []
    for i in range(0, len(mulaw_data), CHUNK_SAMPLES):
        chunk = mulaw_data[i:i + CHUNK_SAMPLES]
        if len(chunk) == CHUNK_SAMPLES:
            chunks.append(chunk)
    return chunks


def mulaw_to_pcm_16k(mulaw_data: bytes) -> np.ndarray:
    """Convert mu-law 8kHz to PCM 16-bit 16kHz numpy array."""
    # mu-law to 16-bit PCM
    pcm_8k = audioop.ulaw2lin(mulaw_data, 2)
    # Resample 8kHz -> 16kHz
    pcm_16k, _ = audioop.ratecv(pcm_8k, 2, 1, 8000, 16000, None)
    return np.frombuffer(pcm_16k, dtype=np.int16)


class CallTestSession:
    """Manages a single test call session."""

    def __init__(self, test_wav: str, result_dir: str):
        self.test_wav = test_wav
        self.result_dir = result_dir
        self.stream_sid = None
        self.call_sid = None
        self.received_audio = bytearray()
        self.send_complete = asyncio.Event()
        self.audio_chunks = wav_to_mulaw_chunks(test_wav)
        self.t_call_start = None
        self.t_stream_connected = None
        self.t_send_start = None
        self.t_send_end = None
        self.t_first_response = None

    def report(self) -> dict:
        return {
            "test_wav": self.test_wav,
            "call_setup_ms": (
                (self.t_stream_connected - self.t_call_start) * 1000
                if self.t_stream_connected and self.t_call_start else None
            ),
            "audio_send_ms": (
                (self.t_send_end - self.t_send_start) * 1000
                if self.t_send_end and self.t_send_start else None
            ),
            "first_response_ms": (
                (self.t_first_response - self.t_send_end) * 1000
                if self.t_first_response and self.t_send_end else None
            ),
            "response_audio_bytes": len(self.received_audio),
            "response_duration_s": len(self.received_audio) / MULAW_RATE,
        }


# Global session (one test at a time)
current_session: CallTestSession | None = None


@app.websocket("/media-stream")
async def media_stream(ws: WebSocket):
    """Handle bidirectional Twilio Media Stream."""
    global current_session
    await ws.accept()
    session = current_session
    if not session:
        await ws.close()
        return

    session.t_stream_connected = time.time()
    print(f"[STREAM] Connected. Call setup: "
          f"{(session.t_stream_connected - session.t_call_start)*1000:.0f}ms")

    async def send_audio():
        """Send test audio chunks at real-time pace."""
        # Small delay to let the call fully establish
        await asyncio.sleep(1.0)
        session.t_send_start = time.time()
        for i, chunk in enumerate(session.audio_chunks):
            payload = base64.b64encode(chunk).decode('utf-8')
            msg = json.dumps({
                "event": "media",
                "streamSid": session.stream_sid,
                "media": {"payload": payload}
            })
            await ws.send_text(msg)
            await asyncio.sleep(CHUNK_DURATION_MS / 1000)  # Real-time pacing
        session.t_send_end = time.time()
        session.send_complete.set()
        print(f"[SEND] Sent {len(session.audio_chunks)} chunks "
              f"({len(session.audio_chunks) * CHUNK_DURATION_MS}ms of audio)")

    send_task = asyncio.create_task(send_audio())

    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            event = msg.get("event")

            if event == "start":
                session.stream_sid = msg["start"]["streamSid"]
                session.call_sid = msg["start"]["callSid"]
                print(f"[STREAM] Stream started: {session.stream_sid}")

            elif event == "media":
                audio_bytes = base64.b64decode(msg["media"]["payload"])
                if session.t_first_response is None and session.send_complete.is_set():
                    session.t_first_response = time.time()
                session.received_audio.extend(audio_bytes)

            elif event == "stop":
                print(f"[STREAM] Stream stopped")
                break

    except Exception as e:
        print(f"[STREAM] Error: {e}")
    finally:
        send_task.cancel()

    # Save received audio
    if session.received_audio:
        pcm = mulaw_to_pcm_16k(bytes(session.received_audio))
        out_path = Path(session.result_dir) / "response.wav"
        with wave.open(str(out_path), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        print(f"[SAVE] Response audio saved: {out_path}")

    # Print report
    report = session.report()
    print(f"\n[REPORT] {json.dumps(report, indent=2)}")


def place_call():
    """Place an outbound call via Twilio."""
    global current_session
    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

    twiml = (
        f'<Response>'
        f'<Connect>'
        f'<Stream url="wss://{PUBLIC_HOST}/media-stream" />'
        f'</Connect>'
        f'</Response>'
    )

    current_session.t_call_start = time.time()
    call = client.calls.create(
        from_=TWILIO_PHONE_NUMBER,
        to=TARGET_PHONE_NUMBER,
        twiml=twiml,
    )
    print(f"[CALL] Placed call: {call.sid} -> {TARGET_PHONE_NUMBER}")
    return call.sid


async def run_test(test_wav: str, result_dir: str):
    """Run a single test: place call, stream audio, capture response."""
    global current_session
    os.makedirs(result_dir, exist_ok=True)
    current_session = CallTestSession(test_wav, result_dir)
    call_sid = place_call()

    # Wait for stream to complete (timeout after 60s)
    for _ in range(600):
        if current_session.t_first_response is not None:
            # Wait a bit more for the full response
            await asyncio.sleep(5)
            break
        await asyncio.sleep(0.1)

    # Hang up
    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    try:
        client.calls(call_sid).update(status="completed")
    except Exception:
        pass

    return current_session.report()


# ── Entrypoint ─────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
```

### Step 6: Run Test Corpus

```python
#!/usr/bin/env python3
"""Run test corpus through Twilio call test harness."""

import asyncio
import json
import httpx
from pathlib import Path

HARNESS_URL = "http://localhost:5000"
TEST_CORPUS = Path("tests/audio_corpus")
RESULTS_DIR = Path("tests/call_results")

async def run_corpus():
    results = []
    for wav_file in sorted(TEST_CORPUS.glob("*.wav")):
        print(f"\n{'='*60}")
        print(f"Testing: {wav_file.name}")
        print(f"{'='*60}")

        result_dir = RESULTS_DIR / wav_file.stem
        # Trigger test via the harness (you'd add an HTTP endpoint for this)
        # For now, modify run_test() to accept HTTP triggers

        # Wait between tests for call teardown
        await asyncio.sleep(10)

    print(f"\nAll tests complete. Results in {RESULTS_DIR}")

asyncio.run(run_corpus())
```

---

## 12. Complete Implementation: Linphone SIP-to-SIP Approach

### Step 1: Create SIP Accounts

1. Go to https://subscribe.linphone.org
2. Create two accounts:
   - `voicetest-server` (for the Linux server)
   - `voicetest-phone` (for the Android phone)

### Step 2: Set Up Android Phone

1. Install Linphone from Play Store
2. Log in with `voicetest-phone@sip.linphone.org`
3. Settings -> Call -> Enable "Auto-answer incoming calls"
4. Settings -> Audio -> Set speaker as default output
5. Ensure phone is connected to WiFi

### Step 3: Set Up Server

```bash
sudo apt install -y linphone-cli

# Test registration
linphonecsh init
linphonecsh register --identity sip:voicetest-server@sip.linphone.org \
  --proxy sip:sip.linphone.org --password YOUR_PASSWORD
linphonecsh status register
```

### Step 4: Python Test Harness (Linphone)

```python
#!/usr/bin/env python3
"""
Linphone SIP-to-SIP call test harness.
Uses linphonecsh to control linphonec daemon.
"""

import subprocess
import time
import wave
import os
from pathlib import Path


SIP_TARGET = "sip:voicetest-phone@sip.linphone.org"
RECORD_DIR = Path("/tmp/call_test_results")


def linphonecsh(*args) -> str:
    """Send command to linphonec daemon."""
    result = subprocess.run(
        ["linphonecsh"] + list(args),
        capture_output=True, text=True, timeout=10
    )
    return result.stdout.strip()


def init_linphone():
    """Start linphonec daemon and register."""
    subprocess.run(["linphonecsh", "exit"], capture_output=True)
    time.sleep(1)
    linphonecsh("init")
    time.sleep(2)
    linphonecsh(
        "register",
        "--identity", "sip:voicetest-server@sip.linphone.org",
        "--proxy", "sip:sip.linphone.org",
        "--password", os.environ["SIP_PASSWORD"]
    )
    time.sleep(3)
    status = linphonecsh("status", "register")
    print(f"Registration status: {status}")


def run_call_test(test_wav: str, output_dir: str) -> dict:
    """
    Place call, play test audio, record response.
    Returns timing metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    record_path = os.path.join(output_dir, "response.wav")

    t_start = time.time()

    # Place call
    linphonecsh("generic", f"call {SIP_TARGET}")
    t_call = time.time()

    # Wait for call to connect (Linphone auto-answer on phone)
    time.sleep(4)
    t_connected = time.time()

    # Start recording from remote party
    linphonecsh("generic", f"record {record_path}")

    # Play test audio
    linphonecsh("generic", f"play {test_wav}")
    t_play_start = time.time()

    # Get duration of test WAV
    with wave.open(test_wav, 'rb') as wf:
        duration = wf.getnframes() / wf.getframerate()

    # Wait for playback to complete + time for AI response
    time.sleep(duration + 10)  # WAV duration + 10s for response
    t_done = time.time()

    # Stop recording and hang up
    linphonecsh("generic", "record stop")
    linphonecsh("generic", "terminate")

    return {
        "test_wav": test_wav,
        "call_setup_ms": (t_connected - t_call) * 1000,
        "playback_duration_s": duration,
        "total_time_s": t_done - t_start,
        "response_file": record_path,
    }


def run_corpus(corpus_dir: str):
    """Run all WAV files in corpus through call test."""
    corpus = Path(corpus_dir)
    results = []

    init_linphone()

    for wav_file in sorted(corpus.glob("*.wav")):
        print(f"\n{'='*60}")
        print(f"Testing: {wav_file.name}")
        result_dir = RECORD_DIR / wav_file.stem
        result = run_call_test(str(wav_file), str(result_dir))
        results.append(result)
        print(f"Result: {result}")
        time.sleep(3)  # Gap between calls

    # Summary
    print(f"\n{'='*60}")
    print(f"CORPUS TEST COMPLETE: {len(results)} tests")
    for r in results:
        print(f"  {Path(r['test_wav']).name}: setup={r['call_setup_ms']:.0f}ms")

    linphonecsh("exit")


if __name__ == "__main__":
    import sys
    corpus = sys.argv[1] if len(sys.argv) > 1 else "tests/audio_corpus"
    run_corpus(corpus)
```

### Step 5: Audio Routing on Android

The Voice AI pipeline on the phone needs to hear audio from the speaker and respond through the mic. Two sub-scenarios:

**Scenario A: Phone runs the AI pipeline directly**
- Linphone receives SIP audio -> plays through speaker -> mic picks up ambient
- This tests the "acoustic loop" (speaker -> air -> mic) which adds reverb/noise
- More realistic but harder to control

**Scenario B: Phone forwards audio to AI pipeline via loopback**
- On rooted Android, use audio loopback to route SIP audio directly to the AI pipeline's input
- Eliminates acoustic loop, cleaner signal
- Requires root + audio routing app (e.g., AAudio loopback)

---

## Summary: Decision Matrix

| Question | Twilio | Linphone SIP |
|----------|--------|-------------|
| Tests real cellular audio path? | YES | No |
| Free? | No (~$1/100 tests) | YES |
| Setup complexity? | Medium (tunnel needed) | Low |
| Audio quality testing? | VoLTE-realistic | Clean SIP |
| Latency testing? | Includes PSTN latency | App-only latency |
| Auto-answer? | ADB setprop + keyevent | Linphone setting |
| Server audio control? | Full (WebSocket) | Limited (file-based) |
| Response capture? | Full (WebSocket) | Via record command |
| Automation quality? | Excellent (Python SDK) | Decent (subprocess) |

**Start with Linphone SIP-to-SIP** to build and debug the test harness (free, fast). **Switch to Twilio** for final validation of the real cellular audio path.
