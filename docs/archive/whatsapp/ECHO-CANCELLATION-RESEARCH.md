# Echo Cancellation Research: WhatsApp Voice Call Audio Bridge

**Date:** 2026-03-31
**Context:** Frida-hooked WhatsApp audio bridge — capturing downlink via `AudioTrack::write()`, injecting AI audio into uplink via `AudioRecord::obtainBuffer()`
**Goal:** Determine if echo cancellation is needed, and if so, the simplest approach

---

## Table of Contents

1. [Executive Summary and Recommendation](#1-executive-summary-and-recommendation)
2. [Do We Actually Need Echo Cancellation?](#2-do-we-actually-need-echo-cancellation)
3. [Speaker Muting Approaches](#3-speaker-muting-approaches)
4. [Software AEC Options](#4-software-aec-options)
5. [The "Mute Speaker + Capture in Hook" Approach](#5-the-mute-speaker--capture-in-hook-approach)
6. [Android Audio Routing Tricks](#6-android-audio-routing-tricks)
7. [What PhantomMic and Similar Projects Do About Echo](#7-what-phantommic-and-similar-projects-do-about-echo)
8. [Duplex Audio Considerations](#8-duplex-audio-considerations)
9. [Nuclear Options: Separate Devices](#9-nuclear-options-separate-devices)
10. [Implementation Plan](#10-implementation-plan)

---

## 1. Executive Summary and Recommendation

### The Answer: Zero Out the AudioTrack Write Buffer

**Echo cancellation is NOT needed if we zero out WhatsApp's AudioTrack::write() buffer in our Frida hook.** This is the simplest, most reliable approach. Here's why:

```
Echo only exists when there is an acoustic path:
  Speaker plays audio → Sound travels through air → Mic picks it up → Sent back to remote party

If the speaker never plays the audio:
  No sound in the air → No acoustic path → No echo → No AEC needed
```

Our Frida hook on `AudioTrack::write()` gives us the remote party's audio BEFORE it reaches the speaker hardware. We can:
1. Copy the buffer (capture the downlink for our ASR pipeline)
2. Zero out the buffer (prevent the audio from reaching the speaker)
3. Return normally (WhatsApp thinks the write succeeded)

**Result: We have the downlink audio, no sound plays on the speaker, no echo exists, no AEC required.**

### Recommendation Priority

| Priority | Approach | Complexity | Echo Risk | Recommendation |
|----------|----------|------------|-----------|----------------|
| **1** | **Zero AudioTrack::write() buffer in Frida hook** | Trivial | None | **DO THIS** |
| 2 | Mute capture during AI playback (half-duplex) | Trivial | None | Already implemented, keep as fallback |
| 3 | Software AEC (speexdsp / LiveKit APM) | Medium | Low | Only if full duplex needed AND speaker must play |
| 4 | Hardware/routing tricks | High | Variable | Not needed |

---

## 2. Do We Actually Need Echo Cancellation?

### 2.1 If We Fully Replace the Mic Buffer (100% Injection, 0% Real Mic)

**No echo from the injected audio itself.** Our AI-generated TTS audio is synthesized on the server — it has no correlation with what's playing on the phone's speaker. The hardware AEC would actually HELP us here by canceling any ambient noise, but since we're overwriting the entire obtainBuffer, the AEC-processed buffer gets discarded anyway.

The echo concern is specifically about the DOWNLINK: the remote party's voice plays on the phone's speaker/earpiece, the physical mic picks it up, and our `obtainBuffer` hook captures that mic data (which includes the echo) BEFORE we overwrite it. But since we DO overwrite it with our AI audio, **the echo never gets sent back** — it's replaced entirely.

**Verdict: With 100% buffer replacement in obtainBuffer, there is NO echo sent to the remote party, regardless of speaker state.**

### 2.2 Does the Physical Mic Pick Up Speaker/Earpiece Audio?

Yes, always. Even with earpiece mode at minimum volume:
- **Earpiece at minimum volume:** Still produces audible sound. Android's STREAM_VOICE_CALL has a non-zero minimum volume floor — carriers and device makers enforce this for emergency call audibility. The baseband/voice DSP limits minimum volume to maintain echo cancellation and codec operation.
- **Speaker mode:** Obviously loud, mic picks up everything.
- **Even at "zero" volume:** The hardware volume scaling on the voice call path is quantized with coarse steps. The lowest step still produces ~40-50dB SPL at the earpiece, which the adjacent mic can capture.

**But this doesn't matter for us** — we overwrite the mic buffer completely, so even if the mic captures echo, it gets replaced with our AI audio.

### 2.3 If We Mute the Speaker Entirely (Volume=0)

On Android, `STREAM_VOICE_CALL` volume **cannot be set to true zero**. The UI control is rescaled so the progress bar doesn't reach zero and doesn't show the mute icon. This is by design — Android prevents muting the voice call stream for safety reasons.

For WhatsApp specifically, the audio uses `MODE_IN_COMMUNICATION` which may map to `STREAM_VOICE_CALL` or `STREAM_MUSIC` depending on device and Android version. WebRTC (which WhatsApp's PJSIP layer uses) prefers `STREAM_VOICE_CALL` when the audio manager is in communication mode.

### 2.4 Does WhatsApp's Own AEC Run Before or After obtainBuffer()?

**AEC runs BEFORE the app gets the buffer.** The Android audio preprocessing pipeline works like this:

```
Physical Mic → ADC → Audio HAL → [AEC → NS → AGC] → AudioFlinger RecordThread → obtainBuffer() → App
                                   ↑
                                   AEC reference signal from AudioTrack playback
```

Key technical details from AOSP:
- Preprocessing effects (AEC, NS, AGC) are applied in the Audio HAL layer
- The HAL's preprocessing library applies AEC using the speaker output as a reference signal
- The processed (echo-cancelled) audio is what AudioFlinger's RecordThread provides to `obtainBuffer()`
- `VOICE_COMMUNICATION` audio source automatically enables hardware AEC on most devices (Android 10+ requirement)
- The app can check AEC state via `AcousticEchoCanceler.getEnable()` on the AudioRecord session

**For our Frida hook:** The buffer returned by `obtainBuffer()` has ALREADY been through AEC. But since we overwrite it entirely, this is irrelevant — the AEC output is discarded and replaced with our AI audio.

### 2.5 What About setPreferredDevice to Earpiece at Min Volume?

Setting `AudioManager.setSpeakerphoneOn(false)` routes to earpiece. Minimum volume on earpiece is quieter than speaker but not silent. Since we're overwriting obtainBuffer anyway, this doesn't affect echo. However, if we want the phone to be truly silent (for an unattended phone-as-gateway scenario), zeroing the AudioTrack write buffer is better than volume control.

---

## 3. Speaker Muting Approaches

### 3.1 Can We Mute Just WhatsApp's Audio While Still Capturing Downlink?

**Yes — this is the recommended approach.** Our Frida hook on `AudioTrack::write()` intercepts the buffer BEFORE it reaches AudioFlinger and the speaker hardware. We can:

```javascript
// Frida hook on AudioTrack::write(const void* buffer, size_t size, bool blocking)
Interceptor.attach(audioTrackWriteAddr, {
    onEnter: function(args) {
        const buffer = args[1];
        const size = args[2].toInt32();

        if (size > 0) {
            // 1. CAPTURE: Copy buffer to our downlink pipe
            const writeFunc = new NativeFunction(
                Module.findExportByName(null, 'write'),
                'int', ['int', 'pointer', 'int']
            );
            writeFunc(downlinkFd, buffer, size);

            // 2. MUTE: Zero out the buffer BEFORE write() processes it
            Memory.writeByteArray(buffer, new Array(size).fill(0));
        }
    }
});
```

This approach:
- Captures 100% of the downlink audio (before any modification)
- Prevents ANY audio from reaching the speaker
- Does not require any volume control APIs
- WhatsApp's `write()` call succeeds (returns the correct byte count)
- AudioFlinger receives silence, speaker outputs silence

### 3.2 AudioManager.setStreamVolume(STREAM_VOICE_CALL, 0)

**Does NOT work for VoIP.** Android blocks setting voice call volume to zero. Additionally, WhatsApp in `MODE_IN_COMMUNICATION` may use a different stream mapping. Even if it worked, the minimum volume is non-zero.

### 3.3 Which Audio Stream Does WhatsApp Use?

WhatsApp sets `AudioManager.setMode(MODE_IN_COMMUNICATION)` during calls and creates AudioTrack with:
- `AudioAttributes.USAGE_VOICE_COMMUNICATION` (2)
- `AudioAttributes.CONTENT_TYPE_SPEECH` (1)

When the audio manager is in `MODE_IN_COMMUNICATION`, the stream type is `STREAM_VOICE_CALL`. If not in communication mode, it falls back to `STREAM_MUSIC`. So WhatsApp uses `STREAM_VOICE_CALL` during active calls.

### 3.4 Would Zeroing the Write Buffer Cause WhatsApp to Think There Are Audio Issues?

**Almost certainly not.** Here's why:

1. **AudioTrack::write() return value:** Our hook lets the original write() execute with zero data. It will return the number of bytes written (the size parameter). WhatsApp checks this return value for errors (negative values like -6), not for the content of the buffer. A successful write of silence is indistinguishable from a successful write of audio at the API level.

2. **Opus DTX (Discontinuous Transmission):** WhatsApp uses Opus codec which detects silence and switches to comfort noise frames (~every 400ms). This is a bandwidth optimization, not an error condition. If Opus DTX detects silence on the rendered output, it may reduce bandwidth, but this affects the downlink direction (remote → phone), which is already decoded by the time it reaches AudioTrack::write(). The uplink direction (our injected audio) is independent.

3. **RTCP quality feedback:** WhatsApp uses RTCP for quality metrics (packet loss, RTT). Zeroing the playback buffer doesn't affect any RTCP metrics since RTCP measures network-level transport, not audio content.

4. **No audio content verification:** No VoIP application checks whether the audio samples written to AudioTrack are silence vs. speech. The write operation is a fire-and-forget buffer push to the audio hardware.

5. **WhatsApp already handles silence:** Normal calls have periods of silence. WhatsApp doesn't disconnect or flag an error when one party is silent. The 2015 webrtcHacks analysis of WhatsApp confirmed that "the codec bandwidth of about 20kbit/s and the bandwidth was the same when muted" — meaning WhatsApp at that time didn't even enable DTX and continued sending constant-bitrate frames during silence.

### 3.5 Bluetooth/Headset as Virtual Sink

Routing audio to a non-existent Bluetooth device would cause the audio path to fail entirely. Android's Bluetooth A2DP sink requires a paired and connected device. If the audio route changes to Bluetooth and the device disconnects, AudioFlinger drops back to speaker/earpiece — it doesn't silently discard audio. **Not viable as a muting strategy.**

---

## 4. Software AEC Options (If Needed)

Software AEC would only be needed in a scenario where:
- We WANT the phone speaker to play the remote party's audio (for a human to hear)
- AND we're simultaneously injecting AI audio into the uplink
- AND the mic picks up the speaker output, contaminating our capture

This is NOT our primary use case (the phone is an unattended gateway), but documenting the options for completeness.

### 4.1 SpeexDSP Echo Cancellation (Python)

**Most practical option if software AEC is ever needed.**

```bash
# Install
sudo apt install libspeexdsp-dev
pip install speexdsp
```

```python
from speexdsp import EchoCanceller

# Parameters
FRAME_SIZE = 256      # samples per frame (16ms at 16kHz)
FILTER_LENGTH = 2048  # adaptive filter length (128ms at 16kHz)
SAMPLE_RATE = 16000

aec = EchoCanceller.create(FRAME_SIZE, FILTER_LENGTH, SAMPLE_RATE)

# Process in real-time loop
# near_data = mic input (what we captured from obtainBuffer, 512 bytes)
# far_data  = speaker output (what we captured from AudioTrack::write, 512 bytes)
clean_audio = aec.process(near_data, far_data)
```

**Specs:**
- Frame size: 256 samples = 16ms at 16kHz (recommended range: 128-512)
- Filter length: 2048 samples = 128ms (covers typical room reverb tail)
- Latency added: ~16ms per frame (determined by frame size)
- Sample rate: Any (8k, 16k, 44.1k, 48k) — must match audio data
- Format: Mono, 16-bit PCM only
- CPU: Negligible for single-channel 16kHz

**Limitations:**
- Mono channel only
- Need synchronized far-end and near-end frames (same frame boundaries)
- Far-end signal must arrive BEFORE or simultaneously with the echo in near-end
- Convergence time: ~100ms for the adaptive filter to learn the echo path
- No dynamic reconfiguration — must recreate for parameter changes

### 4.2 LiveKit WebRTC Audio Processing Module (Python)

**More modern, actively maintained, includes AEC3.**

```bash
pip install livekit
```

```python
from livekit.rtc.apm import AudioProcessingModule

apm = AudioProcessingModule(
    echo_cancellation=True,
    noise_suppression=True,
    high_pass_filter=True,
    auto_gain_control=True
)

# Set delay between speaker output and mic capture
apm.set_stream_delay_ms(50)  # Estimate of acoustic delay

# Process in loop:
# 1. Feed the far-end (speaker) audio as reference
apm.process_reverse_stream(speaker_audio_frame)  # 10ms frame

# 2. Process the near-end (mic) audio — modified in place
apm.process_stream(mic_audio_frame)  # 10ms frame, cleaned output
```

**Specs:**
- Frame size: MUST be exactly 10ms (non-negotiable)
- Sample rate: Flexible (inherits from AudioFrame)
- Latency: ~10-15ms per frame
- Includes AEC3 (Google's latest echo canceller), NS, AGC
- `set_stream_delay_ms()` critical for AEC accuracy — must estimate (t_render - t_analyze) + (t_process - t_capture)

**Advantages over SpeexDSP:**
- AEC3 is significantly better than Speex's MDF-based AEC, especially for double-talk
- Includes noise suppression (no separate library needed)
- Maintained by LiveKit (active development)

**Disadvantages:**
- Heavier dependency (full livekit SDK)
- 10ms fixed frame size is inflexible
- Stream delay estimation is critical and tricky to get right

### 4.3 Standalone webrtc-audio-processing (Python)

Package on PyPI: `pip install webrtc-audio-processing`
**Last release: 2018.** Likely stale and not recommended. Use LiveKit's APM instead.

### 4.4 PJSIP's Built-in AEC

WhatsApp uses PJSIP internally. PJSIP integrates Speex AEC or WebRTC AEC depending on build configuration. We cannot access WhatsApp's internal AEC since it operates within WhatsApp's process, but this is worth noting — WhatsApp already has AEC running at the application level in addition to whatever hardware AEC the platform provides.

### 4.5 Do We Need to Know the Exact Speaker-to-Mic Delay?

**For software AEC: Yes, it's important but not critical.**

The speaker-to-mic delay on a phone is typically:
- **Earpiece:** 1-5ms (very close to mic)
- **Speaker:** 5-20ms (further from mic, plus room reflections)

For the AEC's adaptive filter to work, the delay must be LESS than the filter length. With a 128ms filter length (2048 samples at 16kHz), any delay under 128ms is fine — the filter adapts to find the echo within that window.

The `set_stream_delay_ms()` in LiveKit or the implicit delay handling in SpeexDSP provides an initial estimate that speeds up convergence. An inaccurate estimate means slower convergence (~200-500ms) but not failure.

**But again: if we zero the AudioTrack::write() buffer, there's no speaker output, no acoustic path, no echo, and no need for AEC or delay estimation.**

---

## 5. The "Mute Speaker + Capture in Hook" Approach

### 5.1 Detailed Analysis

This is the recommended approach. The complete audio flow:

```
DOWNLINK (Remote party → Our AI pipeline):
  Remote Party → Internet → WhatsApp Opus decoder
    → AudioTrack::write(buffer, size) ← Frida Hook HERE
      1. Copy buffer → named pipe → ADB → Server → ASR
      2. Zero buffer → AudioTrack writes silence → Speaker plays silence

UPLINK (Our AI pipeline → Remote party):
  Server TTS → ADB → named pipe → Frida Hook
    → AudioRecord::obtainBuffer() returns buffer
      1. Overwrite buffer with AI audio
      2. WhatsApp reads buffer → Opus encode → Internet → Remote Party
```

### 5.2 Is This Approach Viable?

**Yes, completely viable.** Analysis:

| Concern | Assessment |
|---------|-----------|
| Downlink capture quality | Perfect — we capture the raw PCM BEFORE any processing |
| Speaker silence | Guaranteed — zeros written to AudioFlinger produce no output |
| Echo risk | Zero — no acoustic path exists |
| WhatsApp detection | None — write() succeeds, returns correct byte count |
| Uplink injection quality | Same as current VoLTE approach — direct buffer overwrite |
| Call stability | Unaffected — call signaling (SIP/SRTP) is independent of audio content |
| Opus DTX behavior | May activate (detecting silence on render path) but this is on the downlink which is already decoded — doesn't affect uplink |

### 5.3 Downsides

1. **No human can hear the call on the phone.** The speaker is silent. This is fine for an unattended AI gateway. If a human needs to monitor, they'd need to listen via the server's ASR feed or a separate monitoring stream.

2. **If the Frida hook crashes or detaches**, the buffer zeroing stops and audio suddenly plays on the speaker. This is a failure mode, not a steady-state concern.

3. **Timing of zero-out:** We zero the buffer in `onEnter` (before `write()` executes). This is correct — the buffer pointer in `args[1]` points to memory we can modify, and `write()` reads from that memory during execution.

### 5.4 Would WhatsApp Detect That Audio Isn't Being Played?

**No.** There is no feedback mechanism from the speaker to WhatsApp:

1. **AudioTrack has no playback verification API.** There is no callback or return value that indicates whether audio was actually rendered by the hardware. `write()` returns the number of bytes accepted into the buffer, not whether the DAC output non-zero samples.

2. **AudioFlinger doesn't distinguish silence from speech.** It mixes audio streams and sends them to the HAL. A stream of zeros is processed identically to a stream of speech samples.

3. **WhatsApp's RTCP feedback measures network quality** (packet loss, jitter, RTT), not audio content quality. There's no mechanism to detect that the rendered audio is silence.

4. **Meta's own AEC (Beryl) runs on the capture side**, not the playback side. Beryl processes the microphone input, using the speaker output as a reference signal. If the speaker output is silence, Beryl's AEC has nothing to cancel — it just passes through the mic input (which we're overwriting anyway).

5. **WhatsApp does NOT use audio energy detection for call health.** Call health is determined by:
   - ICE/STUN connectivity checks
   - RTCP sender/receiver reports
   - RTP sequence number gaps (packet loss)
   - SRTP authentication
   None of these are affected by audio content.

---

## 6. Android Audio Routing Tricks

These are documented for completeness but are **not needed** with the buffer-zeroing approach.

### 6.1 AudioManager.setMode()

WhatsApp already sets `MODE_IN_COMMUNICATION`. Changing it would disrupt WhatsApp's audio path. Not useful.

### 6.2 setPreferredDevice to /dev/null Equivalent

Android has no `/dev/null` audio device. You could try routing to a disconnected USB audio device, but Android falls back to speaker when USB disconnects. Not useful.

### 6.3 Creating a Virtual Audio Sink

Would require a custom Audio HAL module — massive effort for something the Frida buffer-zero approach handles trivially. Not useful.

### 6.4 USB Audio Device as Dummy Sink

Technically possible: connect a USB DAC, route WhatsApp audio to it, don't connect speakers. But this adds hardware dependency and complexity. Also, some phones restrict routing voice call audio to USB. Not practical.

### 6.5 Disabling Hardware AEC via AudioManager

Not needed. With buffer zeroing, there's no echo to cancel. Disabling AEC might actually hurt quality if we ever stop zeroing the buffer.

---

## 7. What PhantomMic and Similar Projects Do About Echo

### 7.1 PhantomMic

PhantomMic hooks `AudioRecord::obtainBuffer()` to inject pre-recorded audio files. **It does NOT address echo cancellation at all.**

From analysis of the PhantomMic source code and XDA/GitHub discussions:
- The module replaces mic input but does nothing about speaker output
- XDA users confirmed "it works" with WhatsApp but no discussion of echo
- GitHub Issue #11 reports "noise issue on telegram and whatsapp" — likely related to sample rate mismatch, not echo
- No echo cancellation code exists in the module

**Why PhantomMic doesn't have echo problems:**
- Users typically play a pre-recorded file (not real-time duplex)
- The remote party hears the injected audio, not echo
- If the speaker is playing the remote party's voice and the mic is being overwritten with file audio, the echo (mic picking up speaker) gets overwritten — same principle as our approach

### 7.2 BoldBeast VoIP Call Recorder

BoldBeast captures both sides of VoIP calls on rooted Android. Their echo handling:
- **"System internal" recording:** Captures audio data directly from the system (likely CAPTURE_AUDIO_OUTPUT or AudioPlaybackCapture)
- **Echo prevention for recordings:** They recommend decreasing speaker volume or using headsets
- **"Stop recording from system internal" when loudspeaker is on:** Avoids recording the same audio twice
- **Magisk module (CallRecordingFix):** Modifies system audio configuration to enable capture. The module includes shell scripts and binaries but the exact mechanism is undocumented.

BoldBeast solves a different problem (recording) than ours (bidirectional bridge), but their approach confirms: **capturing audio from the system internal (before speaker) avoids echo entirely.**

### 7.3 Commercial VoIP Testing Tools

Commercial tools (Opalsoft, GL Communications, Empirix) typically use:
- **SIP trunking:** Bridge the call at the network level, never touching audio hardware
- **USB audio interfaces:** Dedicate hardware for clean audio I/O
- **Software AEC (WebRTC/Speex):** When acoustic coupling is unavoidable

None of these tools face our specific constraint (intercepting audio inside a running VoIP app's process).

---

## 8. Duplex Audio Considerations

### 8.1 Our Pipeline's Duplex Requirements

In our AI voice pipeline:
- **AI speaks (TTS → inject into uplink):** Continuous during SPEAKING state
- **AI listens (capture downlink → ASR):** Continuous during all states
- **Barge-in:** Remote party speaks while AI is speaking — AI must hear this for interruption detection

### 8.2 How Buffer Zeroing Affects Duplex

With our recommended approach (zero AudioTrack::write buffer):

| Scenario | Downlink Capture | Uplink Injection | Works? |
|----------|-----------------|-------------------|--------|
| Remote speaks, AI listens | Captured via hook (before zeroing) | Silence or greeting | Yes |
| AI speaks, remote listens | Captured (remote is silent, we get silence/comfort noise) | AI TTS audio injected | Yes |
| Both speak simultaneously | Captured via hook | AI TTS audio injected | Yes |
| Remote interrupts AI | Captured via hook — VAD detects speech | AI stops, switches to listening | Yes |

**The zeroing happens on the PLAYBACK path (AudioTrack::write). The CAPTURE path (AudioRecord::obtainBuffer) is entirely separate.** Zeroing playback does not affect our ability to capture downlink, because we capture the buffer BEFORE zeroing it.

### 8.3 The "Mute Capture During Playback" Approach (Current Implementation)

Our current VoLTE bridge (`bridge.py` line 292-298) implements half-duplex:

```python
if (self._config.mute_capture_during_playback
    and self._state.state == AgentState.SPEAKING):
    continue  # Discard captured audio during AI speech
```

This prevents the AI from hearing the remote party while it's speaking (no barge-in detection during speech). For WhatsApp, this approach still works as a fallback:
- During AI speech: Discard downlink capture (no interruption detection)
- During AI listening: Process downlink capture normally

**But with buffer zeroing, this is unnecessary** — there's no echo to cause problems, so we can capture downlink continuously even during AI speech, enabling proper barge-in/interruption detection.

### 8.4 Full Duplex Without Buffer Zeroing (If Speaker Must Play)

If we ever need the phone speaker to play the remote party's audio (human monitoring scenario), we'd need software AEC:

```python
from speexdsp import EchoCanceller

aec = EchoCanceller.create(256, 2048, 16000)

# In capture loop:
# near_data = what AudioRecord::obtainBuffer returned (mic input with echo)
# far_data = what AudioTrack::write received (speaker output = remote party audio)
# Both resampled to 16kHz, same frame size
clean_near = aec.process(near_data, far_data)

# clean_near now has echo removed — but we're overwriting obtainBuffer anyway,
# so this is only relevant if we want to HEAR the remote party on the mic
# for monitoring purposes.
```

In practice, this scenario is unlikely. The phone is an unattended gateway.

---

## 9. Nuclear Options: Separate Devices

### 9.1 Two-Phone Setup

- Phone 1: WhatsApp call, speaker output → acoustic coupling → Phone 2's mic
- Phone 2: Mic captures speaker output, sends to server; server TTS plays on Phone 2's speaker → acoustic coupling → Phone 1's mic

**Terrible quality.** Two layers of acoustic coupling. Not worth considering.

### 9.2 USB Audio Interface

- Connect USB audio interface to phone
- Route WhatsApp audio to USB output
- Capture USB output digitally on server
- Play TTS on USB input, route to WhatsApp mic

**Feasible but unnecessary** with the Frida approach. Would require:
- USB audio interface that works with Android
- Audio policy modifications to route voice call audio to USB
- Additional hardware

### 9.3 Bluetooth Audio Routing to Server

- Phone connects to Bluetooth audio "device" that's actually our server
- Server receives downlink audio over Bluetooth A2DP
- Server sends TTS audio over Bluetooth HFP (hands-free profile)

**Technically interesting but impractical:**
- Bluetooth adds 100-300ms latency (A2DP encoding + transmission)
- HFP is limited to 8kHz mono
- Requires implementing a Bluetooth audio profile server
- Much more complex than Frida hook

---

## 10. Implementation Plan

### Phase 1: Implement Buffer Zeroing (30 minutes)

Modify the Frida hook script to zero out AudioTrack::write() buffer after capturing:

```javascript
// In hook_whatsapp_audio.js

Interceptor.attach(audioTrackWriteAddr, {
    onEnter: function(args) {
        const buffer = args[1];
        const size = args[2].toInt32();

        if (size > 0 && downlinkFd > 0) {
            // 1. Capture: Write original buffer to downlink pipe
            nativeWrite(downlinkFd, buffer, size);

            // 2. Mute: Zero out buffer to prevent speaker output
            // Using Memory.writeByteArray with zeros
            const zeros = new Uint8Array(size);  // initialized to 0
            Memory.writeByteArray(buffer, zeros);
        }
    }
});
```

### Phase 2: Verify No Echo (15 minutes)

1. Place WhatsApp call with Frida hook active
2. Confirm remote party hears injected AI audio (not echo)
3. Confirm phone speaker is silent
4. Confirm downlink capture contains remote party's audio
5. Confirm call stays stable (no disconnect, no quality warnings)

### Phase 3: Enable Full Duplex (Optional)

Since there's no echo, we can remove `mute_capture_during_playback` for WhatsApp mode:
- Capture downlink continuously (even during AI speech)
- This enables barge-in/interruption detection
- The `mute_capture_during_playback` flag stays for VoLTE mode where we use TYPE_TELEPHONY for injection (different echo characteristics)

### Phase 4: Software AEC Fallback (Only If Needed)

If for some reason buffer zeroing causes issues (e.g., WhatsApp detects and rejects silence), fall back to:

```python
# In WhatsAppAudioBridge
from speexdsp import EchoCanceller

class WhatsAppAudioBridge:
    def __init__(self, ...):
        self._aec = EchoCanceller.create(256, 2048, 16000)

    def process_capture(self, near_data, far_data):
        # near_data: from AudioRecord::obtainBuffer (mic + echo)
        # far_data: from AudioTrack::write (remote party audio)
        clean = self._aec.process(near_data, far_data)
        return clean
```

But this is almost certainly unnecessary.

---

## Key Insight: Why This Is Simpler Than Expected

The fundamental insight is that **echo requires an acoustic path**. When you hook at the software level (before audio reaches hardware), you can eliminate the acoustic path entirely by zeroing the playback buffer. This is categorically different from:

- **Phone speakerphone echo:** Acoustic path exists (speaker → air → mic)
- **Conference room echo:** Acoustic path exists (loudspeaker → room → microphone)
- **WebRTC browser echo:** Acoustic path exists (computer speakers → room → computer mic)

In all these cases, AEC is needed because audio physically travels through the air. In our Frida hook scenario, we intercept the audio BEFORE it becomes physical sound. **Software interception eliminates the need for echo cancellation entirely.**

This is the same reason that SIP trunking (network-level call interception) never needs echo cancellation — the audio never reaches a speaker.

---

## Sources

- [AcousticEchoCanceler API (Android)](https://developer.android.com/reference/android/media/audiofx/AcousticEchoCanceler)
- [Configure Preprocessing Effects (AOSP)](https://source.android.com/docs/core/audio/implement-pre-processing)
- [Echo Cancellation on Android and AudioRecord (SoliCall)](https://solicall.com/echo-cancellation-on-android-and-audiorecord/)
- [WhatsApp Protocol Analysis (webrtcHacks)](https://webrtchacks.com/whats-up-with-whatsapp-and-webrtc/)
- [WhatsApp Exposed Report](https://webrtchacks.com/wp-content/uploads/2015/04/WhatsappReport.pdf)
- [Improving Audio Quality for Calling Across Meta's Family of Apps](https://atscaleconference.com/improving-audio-quality-for-calling-across-metas-family-of-apps/)
- [Opus DTX (GetStream)](https://getstream.io/resources/projects/webrtc/advanced/dtx/)
- [PhantomMic (GitHub)](https://github.com/Mino260806/PhantomMic)
- [PhantomMic XDA Thread](https://xdaforums.com/t/mod-xposed-phantom-mic-simulate-microphone-input-from-audio-file.4682767/)
- [speexdsp-python (GitHub)](https://github.com/xiongyihui/speexdsp-python)
- [speexdsp-python Usage Guide (DeepWiki)](https://deepwiki.com/xiongyihui/speexdsp-python/5-usage-guide)
- [speexdsp (PyPI)](https://pypi.org/project/speexdsp/)
- [LiveKit AudioProcessingModule API](https://docs.livekit.io/reference/python/v1/livekit/rtc/apm.html)
- [LiveKit Noise & Echo Cancellation](https://docs.livekit.io/transport/media/noise-cancellation/)
- [webrtc-audio-processing (PyPI)](https://pypi.org/project/webrtc-audio-processing/)
- [WebRTC AEC3 Source (GitHub)](https://github.com/webrtc-uwp/webrtc/blob/master/modules/audio_processing/aec3/echo_canceller3.h)
- [WebRTC VoiceEngine Wrapper (GitHub)](https://github.com/garyyu/WebRTC_VoiceEngine)
- [Deepgram Voice Agent Echo Cancellation](https://developers.deepgram.com/docs/voice-agent-echo-cancellation)
- [BoldBeast VoIP Call Recorder](https://www.boldbeast.com/android/voip_call_recorder.html)
- [CallRecordingFix (GitHub)](https://github.com/boldbeastsoft/CallRecordingFix)
- [BoldBeast VoIP Troubleshooting](https://www.boldbeast.com/android/voip_call_recording_troubleshooting.html)
- [Android Audio HAL (AOSP)](https://source.android.com/docs/core/audio/implement)
- [AudioTrack API Reference (Android)](https://developer.android.com/reference/android/media/AudioTrack)
- [AudioRecord API Reference (Android)](https://developer.android.com/reference/android/media/AudioRecord)
- [Frida JavaScript API](https://frida.re/docs/javascript-api/)
- [Frida Memory Operations (8kSec)](https://8ksec.io/advanced-frida-usage-part-7-frida-memory-operations/)
- [Android USB Digital Audio (AOSP)](https://source.android.com/docs/core/audio/usb)
- [PJSIP AEC Documentation](https://docs.pjsip.org/en/latest/specific-guides/audio/aec.html)
- [Acoustic Echo Cancellation in Android using WebRTC](http://gopinaths.gitlab.io/post/acoustic_echo_cancellation_in_android_using_webrtc/)
- [Connecting LiveKit Voice AI Agents over WhatsApp Call (PypeAI)](https://pypeai.com/blog/whatsapp%20call)
- [Android Volume Management (AOSP)](https://source.android.com/docs/automotive/audio/volume-management)
- [SpeexDSP Source (GitHub)](https://github.com/xiph/speexdsp)
- [Speex Manual — Echo Cancellation](https://speex.org/docs/manual/speex-manual/node7.html)
