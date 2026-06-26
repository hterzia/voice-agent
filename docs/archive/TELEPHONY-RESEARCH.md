# Telephony Integration Research: Connecting Voice AI Pipeline to Phone Numbers

**Date:** 2026-03-26
**Pipeline:** FastAPI (8088) -> VAD -> ASR (16kHz Qwen3) -> LLM (Qwen3-32B) -> TTS (24kHz Orpheus-3B) -> Speaker
**Constraint:** All inference is local (GPU servers via vLLM). No cloud AI APIs.

---

## Table of Contents

1. [Executive Summary & Recommendation](#1-executive-summary--recommendation)
2. [Twilio Media Streams / ConversationRelay](#2-twilio-media-streams--conversationrelay)
3. [Telnyx Voice API + Media Streaming](#3-telnyx-voice-api--media-streaming)
4. [Asterisk + AudioSocket (Self-Hosted PBX)](#4-asterisk--audiosocket-self-hosted-pbx)
5. [FreeSWITCH + mod_audio_stream](#5-freeswitch--mod_audio_stream)
6. [Jambonz (Open-Source CPaaS)](#6-jambonz-open-source-cpaas)
7. [LiveKit + SIP Bridge](#7-livekit--sip-bridge)
8. [Pipecat + Daily.co Telephony](#8-pipecat--dailyco-telephony)
9. [SignalWire](#9-signalwire)
10. [Direct SIP in Python (sip-to-ai / pjsua2)](#10-direct-sip-in-python)
11. [WebRTC-to-SIP Gateway (Kamailio + rtpengine)](#11-webrtc-to-sip-gateway)
12. [Vonage / Bandwidth / Plivo / Flowroute](#12-other-cloud-telephony-providers)
13. [Audio Format Conversion Reference](#13-audio-format-conversion-reference)
14. [Latency Budget Analysis](#14-latency-budget-analysis)
15. [Cost Comparison Table](#15-cost-comparison-table)
16. [Final Recommendation Matrix](#16-final-recommendation-matrix)

---

## 1. Executive Summary & Recommendation

### Top 3 Picks for This Project

| Rank | Option | Why |
|------|--------|-----|
| **1** | **Telnyx Media Streaming** | Cheapest cloud option, supports L16 16kHz natively (no mulaw transcoding), bidirectional WebSocket, FastAPI-friendly. ~$15/mo for 1000 min. |
| **2** | **Asterisk + AudioSocket** | Fully self-hosted, zero per-minute cloud fees, direct TCP PCM streaming to Python. Pairs with any cheap SIP trunk ($5-10/mo). Most control, most work. |
| **3** | **Twilio Media Streams** | Most documented, largest ecosystem, reliable. ~$27/mo for 1000 min. Mulaw 8kHz requires transcoding. |

### Why Not The Others

- **LiveKit**: Great framework but forces you into their agent SDK; your custom pipeline doesn't fit cleanly. Adds unnecessary abstraction layer.
- **Jambonz**: Excellent but Node.js-centric SDKs. Self-hosting requires license. Good if you want a managed voice gateway without per-minute AI charges.
- **SignalWire**: Their AI Agent bundles STT/LLM/TTS at $0.16/min -- you don't need that since you run your own models. Their raw voice transport is fine but less documented for BYOAI.
- **ConversationRelay**: Handles STT/TTS for you -- wrong fit when you have your own pipeline. Good if you only need text-level integration with your LLM.
- **Direct SIP (pjsua2/sip-to-ai)**: Promising but fragile; SIP is complex and you'll spend weeks on edge cases.

---

## 2. Twilio Media Streams / ConversationRelay

### Architecture

```
Phone (PSTN) ──► Twilio ──► WebSocket ──► Your FastAPI Server
                                              │
              ◄── Twilio ◄── WebSocket ◄──────┘
                   │                    (mulaw 8kHz base64)
                   ▼
              Phone (PSTN)

Your Server Internal:
  WS receive ──► decode base64 ──► mulaw→PCM ──► resample 8k→16k ──► ASR
  ASR ──► LLM ──► TTS (24kHz PCM) ──► resample 24k→8k ──► PCM→mulaw ──► base64 ──► WS send
```

### Two Options

#### A) Media Streams (Raw Audio)
- **What:** Bidirectional WebSocket streaming of raw audio
- **Audio format:** `audio/x-mulaw`, 8000 Hz, mono, base64-encoded
- **You handle:** All audio processing (decode, resample, ASR, LLM, TTS, encode)
- **Pricing:** $0.004/min (Media Streams) + voice minutes
- **Best for:** Full pipeline control (this is your case)

#### B) ConversationRelay (Managed STT/TTS)
- **What:** Twilio handles STT and TTS; you get/send text over WebSocket
- **Audio format:** You never touch audio -- text only
- **Pricing:** $0.07/min + voice minutes
- **Best for:** When you only need LLM integration (NOT your case -- you run your own ASR/TTS)

### Media Streams: Key Technical Details

**WebSocket Messages from Twilio:**
```json
{"event": "connected", "protocol": "Call", "version": "1.0.0"}

{"event": "start", "start": {
    "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}
}}

{"event": "media", "media": {
    "track": "inbound", "payload": "<base64 mulaw audio>"
}}
```

**Sending Audio Back (bidirectional):**
```json
{"event": "media", "streamSid": "MZ...", "media": {"payload": "<base64 mulaw audio>"}}
{"event": "clear", "streamSid": "MZ..."}  // clear playback buffer (for interruption)
{"event": "mark", "streamSid": "MZ...", "mark": {"name": "end-of-response"}}
```

**TwiML to start bidirectional stream:**
```xml
<Response>
  <Connect>
    <Stream url="wss://your-server.com/twilio-ws" />
  </Connect>
</Response>
```

**FastAPI WebSocket endpoint skeleton:**
```python
@app.websocket("/twilio-ws")
async def twilio_ws(ws: WebSocket):
    await ws.accept()
    stream_sid = None

    async for msg in ws.iter_text():
        data = json.loads(msg)

        if data["event"] == "start":
            stream_sid = data["streamSid"]

        elif data["event"] == "media":
            # Decode: base64 -> mulaw bytes -> PCM int16 -> resample 8k->16k
            mulaw_bytes = base64.b64decode(data["media"]["payload"])
            pcm_8k = audioop.ulaw2lin(mulaw_bytes, 2)  # -> int16 PCM @ 8kHz
            pcm_16k = resample(pcm_8k, 8000, 16000)    # -> int16 PCM @ 16kHz
            # Feed to your ASR pipeline...

        elif data["event"] == "stop":
            break

    # To send TTS audio back:
    # pcm_24k from Orpheus -> resample 24k->8k -> PCM->mulaw -> base64
    # await ws.send_text(json.dumps({"event":"media","streamSid":sid,"media":{"payload":b64}}))
```

### Pricing (1000 min/month, US local number)

| Item | Cost |
|------|------|
| Local phone number | $1.15/mo |
| Inbound voice minutes (1000 min) | $8.50 (at $0.0085/min) |
| Media Streams (1000 min) | $4.00 (at $0.004/min) |
| **Total** | **~$13.65/mo** |

If mostly outbound: voice minutes at $0.014/min = $14.00, total ~$19.15/mo.

### Difficulty: **Easy-Medium**

### Latency Impact
- Twilio adds ~40-80ms for PSTN ingress/egress
- WebSocket hop adds ~10-20ms
- Mulaw encode/decode + resampling: ~5ms
- **Total telephony overhead: ~55-100ms on top of your pipeline latency**

### Pros
- Most documented option with extensive Python examples
- Handles all PSTN complexity (number provisioning, routing, compliance)
- Global phone numbers available
- Mark events for tracking playback position (useful for interruption)
- Clear event for instant audio buffer flush (barge-in support)
- Massive community and support

### Cons
- Mulaw 8kHz is low quality -- your 24kHz Orpheus TTS gets downsampled to 8kHz
- Per-minute charges add up at scale
- Twilio is a dependency (vendor lock-in)
- Must expose a public HTTPS endpoint for TwiML webhook + WSS

### References
- [Media Streams Overview](https://www.twilio.com/docs/voice/media-streams)
- [WebSocket Messages](https://www.twilio.com/docs/voice/media-streams/websocket-messages)
- [Python Flask Tutorial](https://www.twilio.com/docs/voice/tutorials/consume-real-time-media-stream-using-websockets-python-and-flask)
- [ConversationRelay Docs](https://www.twilio.com/docs/voice/twiml/connect/conversationrelay)
- [Twilio Voice AI Blog](https://www.twilio.com/en-us/blog/voice-ai-assistant-openai-realtime-api-python)

---

## 3. Telnyx Voice API + Media Streaming

### Architecture

```
Phone (PSTN) ──► Telnyx ──► WebSocket ──► Your FastAPI Server
                                              │
              ◄── Telnyx ◄── WebSocket ◄──────┘
                   │                    (L16 16kHz or PCMU 8kHz)
                   ▼
              Phone (PSTN)

With L16 codec:
  WS receive ──► decode base64 ──► raw PCM int16 @ 16kHz ──► directly to ASR ✓
  ASR ──► LLM ──► TTS (24kHz) ──► resample 24k→16k ──► base64 ──► WS send
```

### Key Technical Details

**Supported codecs for streaming:**
- PCMU 8kHz (default, same as Twilio)
- PCMA 8kHz
- G722 8kHz
- OPUS 8/16kHz
- AMR-WB 8/16kHz
- **L16 16kHz** (recommended for AI -- native linear PCM, no transcoding!)

**The L16 advantage:** Your ASR expects 16kHz PCM. With Telnyx L16, the audio arrives already in that format. No mulaw decoding, no resampling on the input side. This eliminates transcoding latency and quality loss.

**WebSocket message format (similar to Twilio):**
```json
{"event": "start", "start": {
    "media_format": {"encoding": "L16", "sample_rate": 16000, "channels": 1}
}}

{"event": "media", "media": {
    "track": "inbound", "payload": "<base64 L16 PCM>"
}}
```

**Starting a bidirectional stream:**
```bash
curl -X POST https://api.telnyx.com/v2/calls \
  -H "Authorization: Bearer $TELNYX_KEY" \
  -d '{
    "connection_id": "...",
    "to": "+18005550199",
    "from": "+18005550100",
    "stream_url": "wss://your-server.com/telnyx-ws",
    "stream_track": "both_tracks",
    "stream_bidirectional_mode": "rtp",
    "stream_bidirectional_codec": "L16"
  }'
```

**Sending audio back:**
```json
{"event": "media", "media": {"payload": "<base64 L16 PCM>"}}
{"event": "clear"}
{"event": "mark", "mark": {"name": "end-of-response"}}
```

### Pricing (1000 min/month, US local number)

| Item | Cost |
|------|------|
| Local phone number | ~$1.00/mo |
| Inbound voice minutes | ~$5.00 (est. $0.005/min) |
| Outbound voice minutes | ~$8.00 (est. $0.008/min) |
| Media streaming | included with voice |
| **Total (mixed in/out)** | **~$10-15/mo** |

Telnyx is consistently 30-50% cheaper than Twilio for US voice.

### Difficulty: **Easy-Medium**

### Latency Impact
- Telnyx PSTN: ~30-60ms (they own their network -- slightly better than Twilio)
- L16 codec: no transcoding overhead (0ms vs ~5ms for mulaw)
- WebSocket hop: ~10-20ms
- **Total telephony overhead: ~40-80ms**

### Pros
- **L16 16kHz native support** -- audio arrives in your ASR's native format
- Telnyx owns their carrier network (lower latency, higher quality)
- Cheaper than Twilio
- Same WebSocket pattern (easy to switch from Twilio)
- Call control API for transfers, hold, etc.
- Mark/clear events for interruption handling

### Cons
- Smaller community than Twilio
- Fewer Python examples (but pattern is identical to Twilio)
- 8kHz PSTN limitation still applies on the phone side (L16 16kHz is between Telnyx and your server; the phone still hears 8kHz-equivalent quality)

### References
- [Telnyx Media Streaming Docs](https://developers.telnyx.com/docs/voice/programmable-voice/media-streaming)
- [Bidirectional Streaming Launch](https://telnyx.com/release-notes/voice-api-bidirectional-streaming)
- [Telnyx Voice API Pricing](https://telnyx.com/pricing/voice-api)
- [Telnyx LiveKit Config Guide](https://developers.telnyx.com/docs/voice/sip-trunking/livekit-configuration-guide)

---

## 4. Asterisk + AudioSocket (Self-Hosted PBX)

### Architecture

```
Phone (PSTN) ──► SIP Trunk Provider ──► Asterisk PBX ──► AudioSocket (TCP) ──► Python App
                                              │                                      │
              ◄── SIP Trunk ◄── Asterisk ◄── AudioSocket ◄──────────────────────────┘
                                        (slin16 PCM @ 8kHz, 320-byte frames)

Your Python App:
  TCP recv ──► raw PCM int16 @ 8kHz ──► resample 8k→16k ──► ASR
  ASR ──► LLM ──► TTS (24kHz) ──► resample 24k→8k ──► TCP send (320-byte frames)
```

### Key Technical Details

**AudioSocket protocol:**
- Simple TCP connection with 3-byte header + payload
- Header: 1 byte type (0x10=audio, 0x01=UUID, 0x00=hangup) + 2 bytes length (big-endian)
- Audio: **16-bit signed linear PCM @ 8kHz, mono**
- Frame size: **320 bytes = 20ms of audio**
- Bidirectional: same format in both directions

**Asterisk dialplan (extensions.conf):**
```
[incoming]
exten => _X.,1,Answer()
 same => n,AudioSocket(your-uuid,your-python-server:9090)
 same => n,Hangup()
```

**Python AudioSocket server:**
```python
from audiosocket import Audiosocket

server = Audiosocket(("0.0.0.0", 9090))
connection = server.listen()  # blocks until call arrives

while connection.connected:
    audio_8k = connection.read()       # 320 bytes of slin16 @ 8kHz
    pcm_16k = resample(audio_8k, 8000, 16000)
    # Feed to ASR...

    # Send TTS back:
    tts_24k = get_tts_audio()
    tts_8k = resample(tts_24k, 24000, 8000)
    connection.write(tts_8k)           # must be 320-byte chunks
```

**Alternative: ARI + ExternalMedia (RTP-based):**
```python
# Uses Asterisk REST Interface for call control + RTP streaming
# More complex but supports multiple codecs and distributed deployment
# ExternalMedia streams RTP on a configurable port (e.g., 18080)
```

**SIP trunk providers for Asterisk:**

| Provider | Inbound/min | Outbound/min | DID/month | Notes |
|----------|------------|-------------|-----------|-------|
| VoIP.ms | $0.0052 | $0.01 | $0.85 | Cheapest, great for dev |
| Flowroute | $0.005 | $0.0083 | $0.50 | Good US coverage |
| Telnyx SIP | ~$0.005 | ~$0.008 | ~$1.00 | Own network |
| Twilio SIP | $0.0085 | $0.014 | $1.15 | Most expensive |

### Pricing (1000 min/month, VoIP.ms trunk)

| Item | Cost |
|------|------|
| VoIP.ms DID | $0.85/mo |
| Inbound minutes (1000 min) | $5.20 |
| Asterisk server | $0 (runs on same GPU server) |
| **Total** | **~$6.05/mo** |

### Difficulty: **Medium-Hard**

### Latency Impact
- SIP trunk PSTN: ~30-60ms
- AudioSocket TCP (local): ~1ms
- Resampling 8k<->16k/24k: ~3ms
- **Total telephony overhead: ~35-65ms** (lowest of all options since PBX is local)

### Pros
- **Cheapest option** -- only SIP trunk costs, no cloud platform fees
- **Lowest latency** -- Asterisk runs on your server, no cloud hop
- Full control over call routing, IVR, transfers, recording
- Mature, battle-tested (Asterisk has 20+ years of production use)
- AudioSocket is dead simple (TCP + raw PCM)
- Docker images available for Asterisk
- Active community building AI voice agents on Asterisk (AVA project, Agent Voice Response)

### Cons
- Must manage Asterisk (configuration, security, updates)
- SIP trunk configuration requires telecom knowledge
- AudioSocket audio is 8kHz -- quality loss from your 24kHz TTS
- Need to handle SRTP/TLS for secure SIP
- NAT traversal can be tricky
- 320-byte frame alignment required (can't send arbitrary chunk sizes)

### References
- [AudioSocket Protocol (GitHub)](https://github.com/CyCoreSystems/audiosocket)
- [Python AudioSocket Server](https://github.com/silentindark/audiosocket_server)
- [AVA - AI Voice Agent for Asterisk](https://github.com/hkjarral/Asterisk-AI-Voice-Agent)
- [Agent Voice Response](https://github.com/agentvoiceresponse)
- [Asterisk AudioSocket + AI Medium Article](https://medium.com/@shubhanshutiwari74156/real-time-ai-voice-agents-with-asterisk-audiosocket-build-conversational-telephony-systems-in-4768a7a80a76)
- [Asterisk VoiceBridge](https://www.asterisk.org/asterisk-voicebridge/)

---

## 5. FreeSWITCH + mod_audio_stream

### Architecture

```
Phone (PSTN) ──► SIP Trunk ──► FreeSWITCH ──► mod_audio_stream ──► WebSocket ──► Python App
                                    │                                                  │
              ◄── SIP Trunk ◄── FreeSWITCH ◄── mod_audio_stream ◄── WebSocket ◄───────┘
                                          (L16 PCM @ configurable rate)
```

### Key Technical Details

**mod_audio_stream:**
- FreeSWITCH module that streams L16 audio over WebSocket
- Bidirectional: receives audio back via WebSocket
- Configurable sample rate (8kHz, 16kHz)
- Uses media bugs to tap into the RTP stream

**Dialplan configuration:**
```xml
<extension name="audio_stream_ai">
  <condition field="destination_number" expression="^9999$">
    <action application="set" data="STREAM_PLAYBACK=true"/>
    <action application="set" data="STREAM_SAMPLE_RATE=16000"/>
    <action application="set" data="api_on_answer=uuid_audio_stream ${uuid} start ws://127.0.0.1:8080 mono 16k"/>
    <action application="answer"/>
    <action application="park"/>
  </condition>
</extension>
```

**ESL (Event Socket Library) for Python control:**
```python
# Using greenswitch or FreeSWITCH-ESL-Python
import greenswitch

fs = greenswitch.InboundESL(host='127.0.0.1', port=8021, password='ClueCon')
fs.connect()
# Originate calls, control audio streams, etc.
```

### Pricing
Same as Asterisk -- just SIP trunk costs. ~$6-10/mo.

### Difficulty: **Hard**

### Latency Impact
- Similar to Asterisk: ~35-65ms telephony overhead
- mod_audio_stream adds ~5-10ms for WebSocket framing

### Pros
- Can stream at 16kHz (better than Asterisk AudioSocket's 8kHz)
- More sophisticated media handling than Asterisk
- Better performance at scale (handles more concurrent calls)
- mod_audio_stream sends over WebSocket (vs Asterisk's raw TCP)

### Cons
- FreeSWITCH is harder to configure than Asterisk
- mod_audio_stream is a third-party module (not in core FreeSWITCH)
- Must compile/install the module manually
- Less community support for AI voice agents vs Asterisk
- SignalWire (FreeSWITCH's commercial maintainer) is pushing their paid platform

### References
- [mod_audio_stream GitHub](https://github.com/amigniter/mod_audio_stream)
- [FreeSWITCH ESL Python](https://pypi.org/project/FreeSWITCH-ESL-Python/)
- [FreeSWITCH + AI Voice Agent Guide](https://www.cyberpunk.tools/jekyll/update/2025/11/18/add-ai-voice-agent-to-freeswitch.html)
- [FreeSWITCH Audio Stream PoC](https://github.com/sptmru/freeswitch_audio_stream_poc)

---

## 6. Jambonz (Open-Source CPaaS)

### Architecture

```
Phone (PSTN) ──► SIP Trunk ──► Jambonz (SBC + Feature Server) ──► WebSocket ──► Your App
                                         │                                          │
              ◄── SIP Trunk ◄── Jambonz ◄── WebSocket (bidirectional audio) ◄──────┘

Jambonz handles: SIP, RTP, media processing, codec conversion
Your app handles: Receiving PCM audio, ASR, LLM, TTS, sending PCM audio back
```

### Key Technical Details

**Listen verb for bidirectional audio:**
```json
{
  "verb": "listen",
  "url": "wss://your-server.com/jambonz-audio",
  "bidirectionalAudio": {
    "enabled": true,
    "streaming": true,
    "sampleRate": 16000
  },
  "sampleRate": 16000,
  "mixType": "mono"
}
```

**Audio format:**
- Linear 16-bit PCM
- **Configurable sample rate: 8000, 16000, 24000, 48000, or 64000 Hz**
- Input and output sample rates can differ
- Binary WebSocket frames
- Recommended frame sizes: 320 bytes @ 8kHz, 640 bytes @ 16kHz

**WebSocket subprotocol:** `audio.jambonz.org`

**The huge advantage:** Jambonz can send you 16kHz or even 24kHz PCM directly. You can tell it to receive 24kHz back from your TTS. This means zero resampling in your pipeline.

### Pricing

| Deployment | Cost |
|-----------|------|
| Self-hosted trial | Free (1 month, 10 sessions) |
| Self-hosted per-session | $7/session (not per-minute!) |
| Self-hosted flat-rate | Custom (unlimited sessions on one cluster) |
| Cloud hosted | $8/concurrent session |
| + SIP trunk (VoIP.ms) | ~$6/mo for 1000 min |

For light usage (1 concurrent call), self-hosted: ~$7/mo + SIP trunk = ~$13/mo.

### Difficulty: **Medium**

### Latency Impact
- Jambonz adds ~10-20ms for media processing
- SIP trunk: ~30-60ms
- WebSocket to your app (local network): ~2ms
- **Total: ~42-82ms**

### Pros
- **Configurable sample rates** (16kHz, 24kHz) -- best audio quality match for your pipeline
- Full-featured voice platform (recording, transfers, conferencing, IVR)
- Self-hosted option keeps data on-prem
- Handles all SIP complexity
- Active development, voice AI focused
- Works with ANY SIP trunk provider
- Built on proven stack (drachtio, rtpengine, FreeSWITCH)

### Cons
- Node.js SDKs (no Python SDK -- but the WebSocket protocol is language-agnostic)
- Self-hosting requires license (even for self-hosted)
- More infrastructure to manage (SBC, feature server, MySQL, Redis)
- Smaller community than Asterisk/Twilio

### References
- [Jambonz Overview](https://docs.jambonz.org/guides/get-started/jambonz-overview)
- [Listen Verb Docs](https://docs.jambonz.org/verbs/verbs/listen)
- [Developer Quickstart](https://docs.jambonz.org/guides/get-started/developer-quickstart)
- [Self-Hosting Guide](https://docs.jambonz.org/self-hosting/overview)
- [Jambonz Pricing](https://www.jambonz.org/pricing)
- [Test Listen Server (example)](https://github.com/jambonz/test-listen-server)

---

## 7. LiveKit + SIP Bridge

### Architecture

```
Phone (PSTN) ──► SIP Trunk ──► LiveKit SIP Service ──► LiveKit Room ──► LiveKit Agent
                                                              │
              ◄── SIP Trunk ◄── LiveKit SIP ◄── LiveKit Room ◄──── Agent sends audio
                                                              │
                                                        Your Agent:
                                                        (receives audio track,
                                                         runs ASR/LLM/TTS,
                                                         sends audio track back)
```

### Key Technical Details

**How it works:**
1. Phone call arrives via SIP trunk → LiveKit SIP service
2. Dispatch rules route call to a LiveKit Room
3. A SIP Participant is auto-created (represents the caller)
4. Your Agent (Python process) joins the same Room
5. Agent receives caller's audio track, sends response audio track
6. LiveKit handles all media transport (WebRTC between room participants)

**LiveKit Agent code pattern:**
```python
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli
from livekit.agents.voice_assistant import VoiceAssistant

async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    # Use your own STT, LLM, TTS plugins
    assistant = VoiceAssistant(
        stt=YourCustomSTT(),      # wraps your Qwen3-ASR
        llm=YourCustomLLM(),      # wraps your Qwen3-32B
        tts=YourCustomTTS(),      # wraps your Orpheus-3B
        vad=silero.VAD.load(),
    )
    assistant.start(ctx.room)

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
```

**Custom plugin interface (you'd implement these):**
```python
# STT Plugin: implement livekit.agents.stt.STT
# LLM Plugin: implement livekit.agents.llm.LLM
# TTS Plugin: implement livekit.agents.tts.TTS
```

**SIP Trunk setup:**
- Create inbound/outbound trunks via LiveKit API
- Supports Twilio, Telnyx, Plivo, etc. as SIP providers
- Or use LiveKit Phone Numbers (US only, inbound only as of early 2026)

### Pricing (LiveKit Cloud)

| Item | Cost |
|------|------|
| Free tier | 1000 agent min/mo, 50 inbound min, 1 phone number |
| Agent sessions | $0.01/min (after free tier) |
| US local inbound | $0.01/min |
| Third-party SIP | $0.003-0.004/min |
| Phone number | $1.00/mo (1 free) |
| **1000 min estimate** | **$20-25/mo** (Ship plan at $50/mo includes 5000 min) |

Self-hosted LiveKit server: free (open source), but SIP service deployment is more complex.

### Difficulty: **Medium-Hard**

### Latency Impact
- LiveKit adds ~20-40ms for room media routing
- SIP trunk: ~30-60ms
- Custom plugin overhead: depends on your implementation
- **Total: ~50-100ms**

### Pros
- Full framework for voice AI agents
- Handles VAD, turn detection, interruption out of the box
- Extensible plugin system for custom STT/TTS/LLM
- LiveKit Phone Numbers: zero SIP trunk config needed
- Active development, well-funded company
- Self-hostable (open source server)
- Noise cancellation (Krisp) built in

### Cons
- **Forces you into LiveKit's agent framework** -- your existing Orchestrator/pipeline would need significant refactoring
- Custom STT/TTS/LLM plugins require implementing LiveKit's interfaces
- LiveKit Cloud costs add up (agent minutes + telephony minutes)
- Self-hosted SIP service is complex to deploy
- LiveKit Phone Numbers: US only, inbound only (as of early 2026)
- Outbound calling via Phone Numbers not yet available

### References
- [LiveKit Telephony Intro](https://docs.livekit.io/telephony/)
- [Agent Telephony Integration](https://docs.livekit.io/agents/voice-agent/telephony/)
- [LiveKit Phone Numbers](https://docs.livekit.io/telephony/start/phone-numbers/)
- [SIP Trunk Setup](https://docs.livekit.io/telephony/start/sip-trunk-setup/)
- [LiveKit Pricing](https://livekit.com/pricing)
- [Python Agent Examples](https://github.com/livekit-examples/python-agents-examples)

---

## 8. Pipecat + Daily.co Telephony

### Architecture

```
Phone (PSTN) ──► Daily.co / Twilio ──► Pipecat Transport ──► Pipecat Pipeline
                                                                    │
              ◄── Daily.co / Twilio ◄── Pipecat Transport ◄────────┘

Pipecat Pipeline:
  Transport ──► VAD Frame ──► STT Frame ──► LLM Frame ──► TTS Frame ──► Transport
```

### Key Technical Details

**Pipecat telephony supports:**
- **WebSocket transports:** Twilio, Telnyx, Plivo, Exotel
- **WebRTC transport:** Daily.co (with SIP/PSTN dial-in)
- **SIP interconnect:** Daily + SIP for enterprise integrations

**Daily.co dial-in flow:**
1. Purchase phone number via Daily dashboard
2. User calls the number → Daily receives call
3. Webhook triggers room creation
4. Pipecat agent joins the room
5. Audio flows through Pipecat's Frame pipeline

**The problem for your use case:** Pipecat has its own pipeline abstraction (Frames). You'd need to either:
- Rewrite your pipeline as Pipecat Frames (major refactoring), OR
- Use only Pipecat's transport layer and bypass its pipeline (awkward)

### Pricing
- Daily.co: Usage-based (similar to LiveKit)
- Twilio/Telnyx transport: Same as using those directly
- Pipecat Cloud: Managed hosting available

### Difficulty: **Medium** (if using their pipeline) / **Hard** (if bypassing it)

### Pros
- Well-designed framework for voice AI
- Multiple telephony providers supported
- Open source, vendor-neutral
- Active community (backed by Daily.co)

### Cons
- **Designed around its own Frame pipeline** -- doesn't fit your existing architecture well
- Using just the transport layer loses most of Pipecat's value
- Daily.co WebRTC transport adds a hop you don't need
- Better suited for new projects than retrofitting

### References
- [Pipecat Telephony Overview](https://docs.pipecat.ai/guides/telephony/overview)
- [Daily Telephony Overview](https://docs.pipecat.daily.co/pipecat-in-production/telephony/daily-telephony-overview)
- [Pipecat GitHub](https://github.com/pipecat-ai/pipecat)

---

## 9. SignalWire

### Architecture

```
Phone (PSTN) ──► SignalWire ──► AI Agent API ──► Your Backend (via SWAIG)
                                or
Phone (PSTN) ──► SignalWire ──► WebSocket ──► Your App
```

### Key Technical Details

**Two integration modes:**

1. **AI Agent API ($0.16/min):** SignalWire handles STT/LLM/TTS. You can call external functions via SWAIG (SignalWire AI Gateway) during conversations. NOT suitable -- you want to run your own models.

2. **Raw Voice API:** SIP trunking + call control. Similar to Twilio/Telnyx but less documented for BYOAI (bring-your-own-AI).

**Pricing:**
- AI Runtime: $0.16/min (includes STT + LLM + TTS -- you don't need this)
- Voice Transport only: SIP $0.003/min, PSTN inbound $0.0066/min, outbound $0.008/min
- Phone numbers: Standard rates

### Difficulty: **Medium**

### Pros
- Founded by FreeSWITCH creators (deep telephony expertise)
- Native PSTN/SIP/WebRTC support
- Python Agents SDK available
- ~800ms round-trip latency with their AI stack

### Cons
- **Pricing model is wrong for BYOAI** -- their value prop is the bundled AI at $0.16/min
- Raw voice transport is fine but you'd be paying just for transport (same as Telnyx for more money)
- Less documented than Twilio/Telnyx for custom AI pipelines
- Newer platform, smaller community

### References
- [SignalWire AI Agent](https://signalwire.com/products/ai-agent)
- [SignalWire Pricing](https://signalwire.com/pricing/ai-agent-pricing)
- [SignalWire Agents SDK](https://signalwire.com/blogs/developers/introducing-signalwire-ai-agents-sdk)

---

## 10. Direct SIP in Python

### Option A: sip-to-ai (Pure Python, No PBX)

```
Phone (PSTN) ──► SIP Trunk ──► sip-to-ai (Python asyncio) ──► Your AI Backend
                                    │                                │
              ◄── SIP Trunk ◄── sip-to-ai ◄─────────────────────────┘
                            (G.711 µ-law @ 8kHz ──► PCM16)
```

**Key details:**
- Pure Python asyncio SIP+RTP implementation -- no C dependencies
- Handles SIP INVITE, RTP media, G.711 codec conversion
- 20ms frames with precise timing using drift correction
- Apache 2.0 license
- Supports OpenAI Realtime, Deepgram, Gemini backends
- Modular: you could add your own backend

**Audio pipeline:**
- Uplink: G.711 (160 bytes, 20ms) → PCM16 (320 bytes) → WebSocket
- Downlink: WebSocket → PCM16 buffer → 320-byte frames → G.711 → RTP

### Option B: pjsua2 (PJSIP Python Bindings)

```
Phone (PSTN) ──► SIP Trunk ──► pjsua2 (Python) ──► Your Pipeline
```

**Key details:**
- Mature SIP library (PJSIP) with Python bindings via SWIG
- Available on PyPI: `pip install pjsua2`
- Handles SIP registration, call control, media, NAT traversal
- Requires understanding of SIP protocol
- More robust than sip-to-ai but much more complex

### Pricing
Just SIP trunk costs: ~$6-10/mo.

### Difficulty: **Hard** (sip-to-ai) / **Very Hard** (pjsua2)

### Latency Impact
- Lowest possible: SIP trunk only, no cloud platform hop
- ~30-60ms total telephony overhead

### Pros
- **Zero platform dependencies** -- just Python + SIP trunk
- Cheapest possible (only trunk costs)
- Full control over everything
- sip-to-ai is small enough to understand completely (~1000 lines)

### Cons
- **SIP is complex** -- edge cases in NAT, codec negotiation, timing
- sip-to-ai is new/unproven (not battle-tested)
- pjsua2 Python bindings can be flaky
- No call routing, IVR, transfers, recording (must build everything)
- aiosip (the other option) is DEPRECATED
- Production reliability is a concern
- Must handle SRTP, STUN/TURN yourself

### References
- [sip-to-ai GitHub](https://github.com/aicc2025/sip-to-ai)
- [pjsua2 Python Docs](https://docs.pjsip.org/en/latest/pjsua2/intro.html)
- [pjsua2 on PyPI](https://pypi.org/project/pjsua2/)

---

## 11. WebRTC-to-SIP Gateway

### Architecture

```
Phone (PSTN) ──► SIP Trunk ──► Kamailio + rtpengine ──► WebRTC ──► Your Existing App
                                    │                                     │
              ◄── SIP Trunk ◄── Kamailio ◄── rtpengine ◄── WebRTC ◄─────┘

rtpengine handles:
  SIP side:  RTP, G.711/G.722
  WebRTC side: SRTP, DTLS, ICE, opus
  Bridges between them transparently
```

### Key Technical Details

Since your app already has WebRTC via aiortc, a WebRTC-to-SIP gateway could bridge phone calls to your existing WebRTC endpoint without modifying your pipeline at all.

**Components:**
- **Kamailio:** SIP proxy/router -- handles SIP signaling
- **rtpengine:** Media proxy -- bridges RTP↔SRTP, handles codec transcoding
- **TURN server:** For NAT traversal

**The idea:** Phone → SIP → Kamailio → rtpengine (converts to WebRTC-compatible SRTP) → your aiortc endpoint

### Difficulty: **Very Hard**

### Latency Impact
- Adds Kamailio + rtpengine processing: ~10-20ms
- Plus SIP trunk: ~30-60ms
- **Total: ~40-80ms**

### Pros
- **Reuses your existing WebRTC pipeline** with zero code changes
- Full SIP routing capabilities
- Production-grade, carrier-grade components
- Open source

### Cons
- **Extremely complex to set up** (Kamailio config is notoriously difficult)
- Three separate services to deploy and maintain (Kamailio, rtpengine, TURN)
- Overkill for a single voice agent
- Your aiortc already has stability issues (drops after 10-25s) -- adding a gateway won't help
- The WebRTC-to-SIP direction is the hard direction (SIP-to-WebRTC is easier)

### References
- [WEBRTC-to-SIP GitHub](https://github.com/havfo/WEBRTC-to-SIP)
- [webrtc-sip-gw](https://github.com/florian-h05/webrtc-sip-gw)
- [Drachtio SIP-to-WebRTC Bridge](https://dev.to/deepak_mishra_35863517037/bridging-worlds-building-a-sip-to-webrtc-gateway-with-python-and-drachtio-5668)

---

## 12. Other Cloud Telephony Providers

### Vonage (Nexmo)

| Feature | Detail |
|---------|--------|
| WebSocket audio | L16 PCM, 16kHz, 640-byte frames (20ms) |
| Bidirectional | Yes |
| Pricing | ~$0.005/min WebSocket + voice minutes |
| Phone number | ~$1.00/mo |
| Python SDK | Yes |
| **1000 min estimate** | ~$10-15/mo |

Good alternative to Twilio/Telnyx. 16kHz PCM is nice. Smaller community.

### Bandwidth

| Feature | Detail |
|---------|--------|
| WebSocket audio | 2-way media streaming |
| Pricing | Inbound $0.0055/min, outbound $0.01/min |
| Phone number | ~$1.00/mo |
| Own carrier network | Yes (like Telnyx) |
| **1000 min estimate** | ~$10-15/mo |

Good for enterprise. Owns its own carrier infrastructure. 20-40% cheaper than Twilio at scale.

### Plivo

| Feature | Detail |
|---------|--------|
| SIP trunking (Zentrunk) | Inbound from $0.0025/min |
| Voice API | From $0.01/min |
| WebSocket streaming | Available |
| **1000 min estimate** | ~$8-12/mo |

Cheapest for raw SIP trunking.

### Flowroute (now part of Intrado)

| Feature | Detail |
|---------|--------|
| Inbound | $0.005/min |
| Outbound | $0.0083/min |
| Phone number | $0.50/mo |
| **1000 min estimate** | ~$6-9/mo |

Simple, cheap, reliable SIP trunking. No fancy WebSocket streaming -- use with Asterisk.

---

## 13. Audio Format Conversion Reference

Your pipeline uses:
- **ASR input:** 16kHz, 16-bit PCM, float32 numpy arrays
- **TTS output:** 24kHz, 16-bit PCM, float32 numpy arrays

Telephony standards:
- **PSTN G.711:** 8kHz, 8-bit µ-law (mulaw)
- **HD Voice G.722:** 16kHz, but still narrowband codec
- **L16:** Raw linear PCM at specified sample rate (no compression)

### Conversion Paths

```
INBOUND (phone → your ASR):
  G.711 mulaw 8kHz → audioop.ulaw2lin() → PCM16 8kHz → resample 8k→16k → float32
  L16 16kHz (Telnyx/Vonage) → direct PCM16 → float32 ✓ (no conversion needed!)
  L16 24kHz (Jambonz) → resample 24k→16k → float32

OUTBOUND (your TTS → phone):
  float32 24kHz → int16 → resample 24k→8k → audioop.lin2ulaw() → G.711 mulaw
  float32 24kHz → int16 → resample 24k→16k → L16 (for Telnyx/Vonage)
  float32 24kHz → int16 → direct L16 24kHz (for Jambonz) ✓ (no conversion!)
```

### Python Conversion Code

```python
import audioop
import numpy as np

# --- INBOUND: mulaw → your ASR format ---
def mulaw_to_pipeline(mulaw_bytes: bytes) -> np.ndarray:
    """Convert G.711 µ-law bytes to float32 numpy array at 16kHz."""
    # µ-law → 16-bit linear PCM
    pcm_8k = audioop.ulaw2lin(mulaw_bytes, 2)

    # Resample 8kHz → 16kHz (simple linear interpolation or use soxr)
    pcm_16k, _ = audioop.ratecv(pcm_8k, 2, 1, 8000, 16000, None)

    # Convert to float32 numpy array
    samples = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float32) / 32768.0
    return samples

# --- OUTBOUND: your TTS → mulaw ---
def pipeline_to_mulaw(audio_f32: np.ndarray, src_rate: int = 24000) -> bytes:
    """Convert float32 numpy array to G.711 µ-law bytes at 8kHz."""
    # float32 → int16
    pcm = (audio_f32 * 32768.0).clip(-32768, 32767).astype(np.int16).tobytes()

    # Resample to 8kHz
    pcm_8k, _ = audioop.ratecv(pcm, 2, 1, src_rate, 8000, None)

    # PCM → µ-law
    mulaw = audioop.lin2ulaw(pcm_8k, 2)
    return mulaw

# --- For L16 16kHz (Telnyx/Vonage) ---
def l16_to_pipeline(pcm_bytes: bytes) -> np.ndarray:
    """Convert L16 16kHz bytes directly to float32 numpy."""
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

def pipeline_to_l16(audio_f32: np.ndarray, src_rate: int = 24000, target_rate: int = 16000) -> bytes:
    """Convert float32 numpy to L16 PCM bytes at target rate."""
    pcm = (audio_f32 * 32768.0).clip(-32768, 32767).astype(np.int16).tobytes()
    if src_rate != target_rate:
        pcm, _ = audioop.ratecv(pcm, 2, 1, src_rate, target_rate, None)
    return pcm
```

### Quality Impact

| Path | Quality Loss | Notes |
|------|-------------|-------|
| 24kHz Orpheus → 8kHz mulaw | **Significant** | Loses all frequencies above 4kHz. Telephony standard. |
| 24kHz Orpheus → 16kHz L16 | **Moderate** | Loses frequencies above 8kHz. Still good for voice. |
| 24kHz Orpheus → 24kHz L16 (Jambonz) | **None** | Perfect fidelity. But phone can't reproduce it anyway. |
| 8kHz mulaw → 16kHz ASR | **Minor** | Upsampling doesn't add info, but ASR handles it fine. |

**Reality check:** PSTN phones are limited to ~3.4kHz bandwidth regardless. Your 24kHz TTS quality is wasted on a phone call. The bottleneck is the phone network, not your pipeline.

---

## 14. Latency Budget Analysis

### Your Current Pipeline Latency (estimated)

| Stage | Time |
|-------|------|
| VAD detection + end-of-speech | ~200-500ms |
| ASR (Qwen3-ASR, local GPU) | ~200-400ms |
| LLM first token (Qwen3-32B, local GPU) | ~200-500ms |
| TTS first audio (Orpheus-3B, local GPU) | ~100-200ms |
| **Total pipeline (speech-to-first-audio)** | **~700-1600ms** |

### Telephony Overhead Added

| Option | Added Latency | Total Est. |
|--------|--------------|-----------|
| Telnyx L16 | ~40-80ms | ~740-1680ms |
| Twilio Media Streams | ~55-100ms | ~755-1700ms |
| Asterisk AudioSocket (local) | ~35-65ms | ~735-1665ms |
| Jambonz (self-hosted) | ~42-82ms | ~742-1682ms |
| LiveKit Cloud | ~50-100ms | ~750-1700ms |
| Direct SIP (sip-to-ai) | ~30-60ms | ~730-1660ms |

### Industry Benchmarks

| Metric | Target | Acceptable | Poor |
|--------|--------|-----------|------|
| Mouth-to-ear turn gap | <800ms | <1200ms | >1500ms |
| Platform turn gap | <600ms | <900ms | >1200ms |
| User perception | Natural | Noticeable pause | Awkward |

**Your pipeline at ~1000ms median is in the "acceptable" range.** Adding telephony overhead of 40-100ms is negligible compared to the pipeline itself. The telephony choice won't make or break latency -- optimize your ASR/LLM/TTS first.

---

## 15. Cost Comparison Table

### Monthly Cost for 1 US Phone Number + 1000 Minutes

| Option | Phone # | Minutes | Platform | Total/mo | Difficulty |
|--------|---------|---------|----------|----------|------------|
| Asterisk + VoIP.ms | $0.85 | $5.20 | $0 | **$6.05** | Medium-Hard |
| Asterisk + Flowroute | $0.50 | $6.65 | $0 | **$7.15** | Medium-Hard |
| Direct SIP (sip-to-ai) | $0.85 | $5.20 | $0 | **$6.05** | Hard |
| Telnyx Media Streaming | $1.00 | $6.50 | $0 | **$7.50** | Easy-Medium |
| Plivo Zentrunk + Asterisk | $1.00 | $3.50 | $0 | **$4.50** | Medium-Hard |
| Vonage WebSocket | $1.00 | $5.00 | $5.00 | **$11.00** | Easy-Medium |
| Jambonz + VoIP.ms | $0.85 | $5.20 | $7.00 | **$13.05** | Medium |
| Twilio Media Streams | $1.15 | $8.50 | $4.00 | **$13.65** | Easy-Medium |
| LiveKit (Ship plan) | $1.00 | incl. | $50.00 | **$51.00** | Medium-Hard |
| SignalWire Voice Only | $1.00 | $6.60 | $0 | **$7.60** | Medium |
| SignalWire AI Agent | $1.00 | $6.60 | $160.00 | **$167.60** | Easy (but wrong fit) |

---

## 16. Final Recommendation Matrix

### For Your Specific Use Case

**You have:** Local GPU inference (ASR/LLM/TTS), existing FastAPI app, existing WebRTC, asyncio pipeline.
**You need:** PSTN connectivity with minimal pipeline changes, lowest latency, best audio quality match.

### Decision Matrix

| Factor | Weight | Telnyx | Twilio | Asterisk | Jambonz | LiveKit |
|--------|--------|--------|--------|----------|---------|---------|
| Ease of integration | 25% | 9 | 9 | 6 | 7 | 5 |
| Cost | 15% | 8 | 6 | 10 | 7 | 4 |
| Audio quality match | 20% | 9 (L16 16kHz) | 5 (mulaw 8kHz) | 5 (8kHz) | 10 (24kHz!) | 7 |
| Latency | 15% | 8 | 7 | 9 | 8 | 7 |
| Pipeline compatibility | 25% | 9 | 9 | 8 | 8 | 4 |
| **Weighted Score** | | **8.85** | **7.45** | **7.35** | **8.05** | **5.25** |

### Recommended Implementation Plan

**Phase 1 (Day 1-2): Telnyx Media Streaming**
1. Sign up for Telnyx, buy a phone number
2. Add a `/telephony-ws` WebSocket endpoint to your FastAPI server
3. Wire up L16 16kHz audio to your existing ASR/LLM/TTS pipeline
4. Handle bidirectional audio with mark/clear events for interruption
5. Test inbound calls

**Phase 2 (Week 2, optional): Asterisk Fallback**
1. Add Asterisk Docker container to your compose stack
2. Configure AudioSocket pointing to a Python TCP server
3. Register a cheap SIP trunk (VoIP.ms)
4. This gives you a self-hosted fallback with zero cloud dependency

**Phase 3 (If scaling): Jambonz**
1. Deploy jambonz for multi-number, multi-concurrent-call support
2. Use 24kHz bidirectional audio for best quality
3. Add IVR, call transfers, recording as needed

### The Telnyx Integration Sketch

Here's what the integration would look like in your codebase:

```python
# src/web/telephony.py  (new file)

import asyncio
import audioop
import base64
import json
import logging

import numpy as np
from fastapi import APIRouter, WebSocket

from src.asr.qwen3 import Qwen3ASR
from src.llm.vllm_client import VLLMClient
from src.tts.orpheus import OrpheusTTS

log = logging.getLogger(__name__)
router = APIRouter()

@router.websocket("/telephony-ws")
async def telephony_stream(ws: WebSocket):
    """Handle bidirectional audio from Telnyx media streaming."""
    await ws.accept()
    stream_id = None
    sample_rate = 16000  # L16

    # Fresh providers per call (they are stateful)
    asr = Qwen3ASR(...)
    llm = VLLMClient(...)
    tts = OrpheusTTS(...)
    await asr.start_stream()

    try:
        async for raw_msg in ws.iter_text():
            msg = json.loads(raw_msg)

            if msg["event"] == "start":
                stream_id = msg["stream_id"]
                encoding = msg["start"]["media_format"]["encoding"]
                sample_rate = msg["start"]["media_format"]["sample_rate"]
                log.info("Telnyx stream started: %s %dHz", encoding, sample_rate)

            elif msg["event"] == "media":
                # Decode incoming audio
                pcm_bytes = base64.b64decode(msg["media"]["payload"])
                audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

                # If not 16kHz, resample for ASR
                if sample_rate != 16000:
                    audio = resample(audio, sample_rate, 16000)

                # Feed to ASR
                transcript = await asr.feed_audio(audio)
                if transcript:
                    # Got a complete utterance — run LLM + TTS
                    final = await asr.finalize()
                    await process_and_respond(ws, stream_id, final, llm, tts, sample_rate)
                    await asr.start_stream()

            elif msg["event"] == "stop":
                break

    except Exception as e:
        log.error("Telephony WS error: %s", e)
    finally:
        await ws.close()


async def process_and_respond(ws, stream_id, transcript, llm, tts, target_rate):
    """Run LLM → TTS and stream audio back."""
    messages = [{"role": "user", "content": transcript}]

    full_response = ""
    async for token in llm.chat_stream(messages):
        full_response += token

    async for audio_chunk in tts.synthesize_stream(full_response):
        # Convert from 24kHz float32 to target rate int16
        pcm_int16 = (audio_chunk * 32768.0).clip(-32768, 32767).astype(np.int16)
        if target_rate != 24000:
            pcm_bytes = pcm_int16.tobytes()
            pcm_bytes, _ = audioop.ratecv(pcm_bytes, 2, 1, 24000, target_rate, None)
        else:
            pcm_bytes = pcm_int16.tobytes()

        payload = base64.b64encode(pcm_bytes).decode()
        await ws.send_text(json.dumps({
            "event": "media",
            "media": {"payload": payload}
        }))

    # Mark end of response
    await ws.send_text(json.dumps({
        "event": "mark",
        "mark": {"name": "end-of-response"}
    }))
```

**Note:** This sketch omits VAD integration, streaming TTS (sentence-by-sentence), and interruption handling. The real implementation would use your existing Orchestrator pattern with janus queues bridging the WebSocket to your pipeline, similar to how `rtc.py` bridges WebRTC.

---

## Sources

### Twilio
- [Media Streams Overview](https://www.twilio.com/docs/voice/media-streams)
- [WebSocket Messages](https://www.twilio.com/docs/voice/media-streams/websocket-messages)
- [Python Tutorial](https://www.twilio.com/docs/voice/tutorials/consume-real-time-media-stream-using-websockets-python-and-flask)
- [ConversationRelay](https://www.twilio.com/docs/voice/twiml/connect/conversationrelay)
- [Voice Pricing US](https://www.twilio.com/en-us/voice/pricing/us)
- [Latency Guide](https://www.twilio.com/en-us/blog/developers/best-practices/guide-core-latency-ai-voice-agents)

### Telnyx
- [Media Streaming Docs](https://developers.telnyx.com/docs/voice/programmable-voice/media-streaming)
- [Bidirectional Streaming](https://telnyx.com/release-notes/voice-api-bidirectional-streaming)
- [Voice API Pricing](https://telnyx.com/pricing/voice-api)
- [SIP Trunking](https://telnyx.com/pricing/elastic-sip)

### Asterisk
- [AudioSocket Protocol](https://github.com/CyCoreSystems/audiosocket)
- [Python AudioSocket Server](https://github.com/silentindark/audiosocket_server)
- [AVA AI Voice Agent](https://github.com/hkjarral/Asterisk-AI-Voice-Agent)
- [Agent Voice Response](https://github.com/agentvoiceresponse)

### FreeSWITCH
- [mod_audio_stream](https://github.com/amigniter/mod_audio_stream)
- [ESL Python](https://pypi.org/project/FreeSWITCH-ESL-Python/)
- [AI Voice Agent Guide](https://www.cyberpunk.tools/jekyll/update/2025/11/18/add-ai-voice-agent-to-freeswitch.html)

### Jambonz
- [Overview](https://docs.jambonz.org/guides/get-started/jambonz-overview)
- [Listen Verb](https://docs.jambonz.org/verbs/verbs/listen)
- [Pricing](https://www.jambonz.org/pricing)
- [Self-Hosting](https://docs.jambonz.org/self-hosting/overview)

### LiveKit
- [Telephony Intro](https://docs.livekit.io/telephony/)
- [Agent Telephony](https://docs.livekit.io/agents/voice-agent/telephony/)
- [Phone Numbers](https://docs.livekit.io/telephony/start/phone-numbers/)
- [Pricing](https://livekit.com/pricing)

### Pipecat
- [Telephony Overview](https://docs.pipecat.ai/guides/telephony/overview)
- [Daily Telephony](https://docs.pipecat.daily.co/pipecat-in-production/telephony/daily-telephony-overview)

### SignalWire
- [AI Agent](https://signalwire.com/products/ai-agent)
- [Pricing](https://signalwire.com/pricing/ai-agent-pricing)

### Direct SIP
- [sip-to-ai](https://github.com/aicc2025/sip-to-ai)
- [pjsua2 Docs](https://docs.pjsip.org/en/latest/pjsua2/intro.html)

### WebRTC-to-SIP
- [WEBRTC-to-SIP](https://github.com/havfo/WEBRTC-to-SIP)
- [Drachtio Server](https://github.com/drachtio/drachtio-server)

### Other Providers
- [Vonage WebSocket](https://developer.vonage.com/en/voice/voice-api/concepts/websockets)
- [Bandwidth Voice API](https://www.bandwidth.com/products/voice-api/)
- [Plivo Voice](https://www.plivo.com/voice/pricing/us/)
- [Flowroute Pricing](https://flowroute.com/pricing-details/)
- [VoIP.ms Pricing](https://voip.ms/pricing)
