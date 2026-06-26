# Acoustic Echo Cancellation Research for WhatsApp Audio Bridge

**Date:** 2026-03-31
**Context:** Intercepting WhatsApp's AudioRecord (mic) via Frida hooks and replacing with AI-generated TTS audio. The phone speaker may play the remote party's audio, which could leak back into the captured audio path.

---

## Table of Contents

1. [Why Hardware AEC Fails](#1-why-hardware-aec-fails)
2. [Software AEC Libraries](#2-software-aec-libraries)
3. [The "Just Mute the Speaker" Approach](#3-the-just-mute-the-speaker-approach)
4. [Earpiece vs Speaker Mode](#4-earpiece-vs-speaker-mode)
5. [The "Replace Both Directions" Approach](#5-the-replace-both-directions-approach)
6. [Hybrid Approaches](#6-hybrid-approaches)
7. [Noise Suppression for the Pipeline](#7-noise-suppression-for-the-pipeline)
8. [What Does PhantomMic Do?](#8-what-does-phantommic-do)
9. [Recommended Strategy](#9-recommended-strategy)

---

## 1. Why Hardware AEC Fails

### How Android Hardware AEC Normally Works

Android's built-in AEC is implemented in the audio HAL (hardware abstraction layer) or as a software effect in AudioFlinger. The system works like this:

1. WhatsApp creates `AudioRecord` with `AudioSource.VOICE_COMMUNICATION` (source ID 7)
2. This tells the audio framework to attach preprocessing effects: AEC, AGC, and NS
3. The AEC effect gets a **reference signal** from the corresponding `AudioTrack` playback path
4. AudioFlinger internally knows which playback stream is associated with the same audio session
5. The AEC subtracts the estimated echo (derived from the playback reference) from the mic capture

The critical piece: **the AEC reference signal comes from the audio data flowing through AudioFlinger to the speaker/earpiece**. The AEC's adaptive filter models the acoustic path from speaker to microphone and cancels the echo.

### Why It Breaks When We Replace Mic Audio

When we hook `AudioRecord.obtainBuffer()` or `AudioRecord.read()` via Frida and overwrite the buffer with TTS audio:

1. **The AEC has already processed the buffer before we get it.** The AEC runs in AudioFlinger's processing chain, before the buffer reaches the app. By the time our Frida hook fires on `obtainBuffer()`, the buffer contains AEC-processed mic audio. We then throw that away and write TTS audio instead.

2. **The AEC reference signal is still active.** The AEC is still receiving the playback reference from WhatsApp's AudioTrack (the remote party's voice playing on the speaker). It is still trying to cancel echo from the real mic signal. But we are discarding the real mic signal entirely.

3. **Net result: The AEC is irrelevant.** Since we replace the entire mic buffer, it does not matter whether AEC ran on it or not. The TTS audio we inject has never been through a speaker-to-mic path, so there is no echo TO cancel in our injected signal.

**The actual problem is the reverse direction:** When our TTS audio plays through the phone's speaker (via WhatsApp's AudioTrack -> earpiece/speaker), that sound could be picked up by the physical microphone. But we are not using the physical microphone. We are injecting synthetic audio. So **there is no echo feedback loop in the injected direction.**

### The Real Echo Problem

The echo problem is actually on the **remote party's side**, not ours:

```
Our side:                                    Remote side:
TTS audio -> inject into AudioRecord         Remote hears our TTS clearly (no echo issue)
           -> WhatsApp encodes & sends ->    Remote's speaker plays our audio
                                             Remote's mic picks up their own speaker
                                             Remote's AEC handles this (their problem)

Remote speaks -> WhatsApp sends ->
WhatsApp AudioTrack plays on our speaker
Our speaker makes sound in the room
Our physical mic picks up that sound
BUT: We are NOT using the physical mic!
We are injecting TTS, so this echo is
never captured by our pipeline.
```

**However**, there IS an echo problem if:
- We capture the downlink audio (remote party's voice) from `AudioTrack.write()` via Frida
- WhatsApp simultaneously plays that audio on the speaker/earpiece
- That speaker audio leaks into any secondary AudioRecord we might be using
- Or if we ever switch back to using the real mic (e.g., for pass-through mode)

### Does Hardware AEC Work If We Mix Instead of Replace?

If instead of fully replacing the AudioRecord buffer, we **mix** our TTS audio with the real mic audio:

- **Partially yes.** The AEC would still cancel echo from the speaker in the original mic signal. But our mixed-in TTS audio would not have echo cancelled from it (the AEC does not know about our injected content).
- **This creates a worse situation** because the AEC's adaptive filter would be confused by the non-acoustic signal (TTS) appearing in what it thinks is the mic path. The filter would try to adapt to cancel this "unknown" signal, degrading performance.
- **Verdict: Do not mix. Full replacement is cleaner.**

### Does VOICE_COMMUNICATION Source Still Apply AEC to Injected Buffers?

No. The AEC processes the buffer **before** `obtainBuffer()` returns. Our Frida hook overwrites the buffer **after** AEC processing. The injected TTS audio never goes through AEC. This is actually desirable -- we do not want AEC modifying our clean TTS audio.

---

## 2. Software AEC Libraries

### 2.1 WebRTC AEC3

**The gold standard for software echo cancellation.**

WebRTC's AEC3 (the third generation of their AEC algorithm) is the same echo canceller used in Chrome, Firefox, and every major browser for WebRTC calls. It replaced the older AEC2 around 2017.

**How to use standalone:**

The `webrtc-audio-processing` project extracts the AudioProcessing module from Chromium's WebRTC:
- Source: https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing/
- Maintained by the PulseAudio team at freedesktop.org
- Builds with Meson/Ninja on Linux
- Used by PipeWire and PulseAudio for their echo cancellation

**C++ API (simplified):**
```cpp
#include <modules/audio_processing/include/audio_processing.h>

auto apm = AudioProcessingBuilder().Create();

// Configure
AudioProcessing::Config config;
config.echo_canceller.enabled = true;
config.echo_canceller.mobile_mode = false;  // use full AEC3
apm->ApplyConfig(config);

// Process far-end (speaker/playback) audio first
StreamConfig stream_config(sample_rate, num_channels);
apm->ProcessReverseStream(far_end_buffer, stream_config, stream_config, far_end_buffer);

// Then process near-end (mic/capture) audio
apm->ProcessStream(near_end_buffer, stream_config, stream_config, near_end_buffer);
// near_end_buffer now has echo removed
```

**Python bindings:**
- `pip install webrtc-audio-processing` -- Python wrapper by xiongyihui
- Supports noise suppression and VAD out of the box
- **AEC is NOT exposed in the Python bindings** as of the last release. There is an open issue (#18) requesting it since 2020, still unresolved.
- The `process_reverse_stream` method exists in the C++ code but the Python wrapper does not expose it properly for AEC use.

**Performance:**
- Processes 10ms frames at 16kHz/32kHz/48kHz
- CPU cost: ~1-3ms per 10ms frame on modern x86 (negligible)
- Tail length: Adaptive, handles up to ~500ms of echo path delay
- Convergence: 1-3 seconds to fully adapt to the echo path

**Verdict:** Best quality, but getting it into Python requires either building custom bindings or using PJSIP's wrapper.

### 2.2 SpeexDSP AEC

**Mature, lightweight, well-documented echo canceller.**

SpeexDSP is the signal processing library split off from the Speex codec project. It includes a capable AEC.

**Python library:** `speexdsp-python` (https://github.com/xiongyihui/speexdsp-python)
```bash
sudo apt-get install libspeexdsp-dev
pip install speexdsp
```

**Python usage:**
```python
from speexdsp import EchoCanceller

# frame_size=160 (20ms at 8kHz), filter_length=1024 (128ms tail)
ec = EchoCanceller.create(frame_size=160, filter_length=1024, sample_rate=8000)

# Process: provide mic audio AND the speaker reference
out = ec.process(mic_frame, speaker_frame)  # returns echo-cancelled audio
```

**Key parameters:**
- `frame_size`: 20ms recommended (matches codec frames). At 16kHz = 320 samples.
- `filter_length`: Echo tail length. ~100ms for a small room (1600 samples at 16kHz). Do NOT set too long -- longer tail = slower convergence.
- Works at 8kHz, 16kHz, 32kHz, 48kHz

**Quality assessment:**
- Good for telephony-grade audio (8kHz/16kHz)
- Noticeably worse than WebRTC AEC3 for wideband (32kHz/48kHz)
- Handles moderate echo well, struggles with high-volume speaker echo
- The adaptive filter can diverge if the reference signal has poor alignment

**Performance:**
- Very lightweight: <0.5ms per frame on any modern CPU
- Runs comfortably on Raspberry Pi and embedded devices
- The `voice-engine/ec` project uses SpeexDSP on Raspberry Pi for smart speaker echo cancellation

**Verdict:** Good enough for our use case if we need AEC. Easy Python integration. The quality gap vs WebRTC AEC3 matters less when the echo path is short (earpiece) or when we can control echo via other means.

### 2.3 RNNoise (librnnoise)

**Noise suppression ONLY. Does NOT handle echo.**

RNNoise is a recurrent neural network for noise reduction by Jean-Marc Valin (same author as Opus and Speex). It is specifically designed to suppress stationary and non-stationary background noise (fans, traffic, keyboard, crowd).

**What it does:**
- Removes background noise from speech
- Uses 22-band spectral gating driven by a GRU neural network
- Hybrid DSP + deep learning approach
- Extremely lightweight: runs in real-time on a Raspberry Pi

**What it does NOT do:**
- Echo cancellation -- RNNoise has no concept of a reference signal
- It cannot distinguish between echo (your own voice coming back) and speech from another person
- The paper mentions potential for "residual echo suppression" as a post-filter after an AEC, but RNNoise itself is not an AEC

**Our project already uses it:** `src/preprocessing/rnnoise.py` wraps `rnnoise-python` for noise suppression.

**Verdict:** Complementary to AEC, not a replacement. Use RNNoise AFTER AEC (or instead of AEC if there is no echo to cancel). Already integrated in our pipeline.

### 2.4 PJSIP Echo Cancellation

**Can be used standalone via pjmedia APIs, supports WebRTC AEC3 backend.**

PJSIP's echo cancellation framework wraps multiple backends:
- **WebRTC AEC3**: Best quality. Enable with `--enable-libwebrtc-aec3` at build time.
- **Speex AEC**: Default fallback.
- **Simple echo suppressor**: Lightweight, lower quality.

**Standalone C API:**
```c
#include <pjmedia/echo.h>

pjmedia_echo_state *ec;
pjmedia_echo_create(pool,
    clock_rate,       // 16000
    channel_count,    // 1
    samples_per_frame,// 160 (10ms)
    tail_ms,          // 200 (echo tail in ms)
    latency_ms,       // 0
    PJMEDIA_ECHO_WEBRTC_AEC3,  // or PJMEDIA_ECHO_SPEEX
    &ec);

// Feed playback reference
pjmedia_echo_playback(ec, playback_samples);

// Process capture (removes echo)
pjmedia_echo_capture(ec, capture_samples, 0);
```

**Python integration:** PJSIP has Python bindings (`pjsua2`), but they are oriented toward SIP/VoIP apps, not standalone audio processing. Using PJSIP just for AEC is overkill -- better to use SpeexDSP directly or build WebRTC AEC3 bindings.

**Verdict:** Best option if you want WebRTC AEC3 quality with a cleaner C API. But for Python, SpeexDSP is simpler.

### 2.5 Python Libraries for Real-Time AEC

| Library | Backend | Quality | Ease of Use | Real-Time? |
|---------|---------|---------|-------------|------------|
| `speexdsp` (pip) | SpeexDSP | Good | Easy | Yes |
| `pyaec` (pip) | Adaptive filters (NLMS, RLS, Kalman) | Fair | Easy | Yes (but pure Python) |
| `webrtc-audio-processing` (pip) | WebRTC | Best | Hard (AEC not exposed) | Yes |
| `voice-engine/ec` | SpeexDSP | Good | Medium (requires ALSA) | Yes |

**Recommended for our pipeline:** `speexdsp` Python package. It has the best balance of quality, simplicity, and real-time performance. If we need AEC at all (see section 5 for why we might not).

### 2.6 Performance Requirements for Server-Side AEC

Our server has 4 GPUs and a multicore CPU. AEC runs on CPU only.

- **Latency budget:** Must process a 20ms audio frame in <5ms to avoid adding perceptible delay
- **SpeexDSP:** <0.5ms per frame -- trivially meets requirement
- **WebRTC AEC3:** 1-3ms per frame -- comfortably meets requirement
- **pyaec (pure Python NLMS):** 2-5ms per frame -- marginal, but workable at 16kHz
- **Memory:** <10MB for any AEC implementation
- **Verdict:** All options work for server-side processing. CPU is not a constraint.

---

## 3. The "Just Mute the Speaker" Approach

### Concept

If the phone speaker is muted, there is no acoustic path for echo. The remote party's audio never enters the physical space, so there is nothing for a microphone (real or virtual) to pick up. This eliminates the echo problem entirely without any AEC.

### Methods to Mute via ADB

**Method 1: `media volume` command (Android 10+)**
```bash
# STREAM_VOICE_CALL = stream type 0
# Set volume to 0
adb shell media volume --stream 0 --set 0

# Or using the newer cmd syntax:
adb shell cmd media_session volume --stream 0 --set 0
```

**Method 2: `service call audio` (works on all Android versions)**
```bash
# setStreamVolume(streamType=0, index=0, flags=0)
# Method index varies by Android version. For Android 12:
adb shell service call audio 4 i32 0 i32 0 i32 0
```

**CRITICAL CAVEAT:** Android enforces a **minimum volume** for STREAM_VOICE_CALL. On most devices, the minimum index is 1, not 0. You literally cannot set voice call volume to zero through the standard AudioManager API. This is a safety feature to prevent users from accidentally silencing calls.

**Method 3: Root-level override with AudioSystem**
```bash
# Using app_process as root to call AudioSystem directly:
adb shell su -c "app_process / android.media.AudioSystem setStreamVolumeIndex 0 0 2"
# streamType=0 (VOICE_CALL), index=0, device=2 (earpiece)
```
This may bypass the minimum volume check, but behavior is device-specific.

**Method 4: tinymix (requires root)**
```bash
# Mute the speech DL (downlink) path directly in the audio HAL mixer
adb shell su -c '/data/local/tmp/tinymix "Speech_DL_Mute" 1'
# Or on MediaTek devices:
adb shell su -c '/data/local/tmp/tinymix "Speech_Mixer_DL_Mute" 1'
```
This is the most reliable method on rooted devices since it operates below Android's volume safety checks.

### Does WhatsApp Detect Muted Audio?

**Short answer: No, WhatsApp does not detect or react to muted speaker audio.**

WhatsApp's VoIP stack (PJSIP-based) operates at the application layer. It sends RTP packets and writes decoded audio to its AudioTrack. It has no way to know whether the audio is actually audible on the speaker -- that is handled by AudioFlinger and the audio HAL below it.

WhatsApp does monitor:
- **Network connectivity** (RTP packet loss, jitter)
- **Call quality indicators** (based on codec stats, not playback volume)
- **Microphone input** (if it gets sustained silence from AudioRecord, it may show a "mic muted" indicator to the remote party)

But it does NOT monitor:
- Speaker volume level
- Whether audio is actually reaching the speaker hardware
- Whether the user has muted the call volume

**Risk assessment:** Muting the speaker is safe. WhatsApp will not drop the call or show warnings.

### Screen Staying On During Calls

WhatsApp uses the proximity sensor to turn off the screen during calls. If the phone is lying flat (not near a face), the screen stays on. This is not affected by muting the speaker.

For automated operation, keep the screen on with:
```bash
adb shell svc power stayon true
# Or use a wake lock:
adb shell settings put global stay_on_while_plugged_in 3
```

### Virtual Display

Not needed for audio purposes. If you want to hide WhatsApp's UI or prevent screen burn-in, you can use:
```bash
adb shell settings put system screen_brightness 0
```

---

## 4. Earpiece vs Speaker Mode

### Echo Characteristics

| Parameter | Earpiece Mode | Speakerphone Mode |
|-----------|--------------|-------------------|
| Speaker-to-mic distance | 2-3cm (through phone body) | 8-15cm (open air) |
| Acoustic coupling | Very low (dampened by phone chassis) | High (direct air path) |
| Max volume | ~65-70 dB SPL at ear | ~85-95 dB SPL |
| Echo level relative to mic | -40 to -50 dB (barely detectable) | -10 to -20 dB (clearly audible) |
| AEC difficulty | Easy (short path, low echo) | Hard (long path, high echo, room reflections) |

### Is Earpiece Echo Small Enough to Ignore?

**In most cases, yes.** The earpiece is a tiny, low-power speaker pressed against the ear. Its acoustic coupling to the microphone (which is at the bottom of the phone) is heavily attenuated by the phone's chassis. At typical earpiece volumes:

- The echo signal at the mic is 40-50 dB below the speech level
- This is below the noise floor of most phone microphones
- Hardware AEC on Android phones is specifically tuned for this easy case and handles it effortlessly

**However, in our scenario:**
- We are not using the real mic (we inject TTS into AudioRecord)
- So even if the earpiece leaks, our injected audio is unaffected
- The only concern is if we capture downlink audio AND the earpiece leak simultaneously through some secondary capture mechanism

### Can We Force WhatsApp to Use Earpiece via ADB?

WhatsApp uses `AudioManager.setMode(MODE_IN_COMMUNICATION)` and routes to earpiece by default. Speakerphone is only activated when the user taps the speaker icon.

**Force earpiece via ADB/root:**
```bash
# Method 1: Use service call to setSpeakerphoneOn(false)
# AudioManager.setSpeakerphoneOn = method 30 (approx, varies by Android version)
adb shell service call audio 30 i32 0

# Method 2: Via app_process
adb shell su -c "app_process / android.media.AudioManager setSpeakerphoneOn false"

# Method 3: Key event to toggle (unreliable)
adb shell input keyevent KEYCODE_MEDIA_AUDIO_TRACK
```

**WhatsApp behavior:** WhatsApp respects the system audio routing. If we force earpiece mode, WhatsApp will use the earpiece. It does not override this. However, WhatsApp may reset audio routing when call state changes (e.g., when the remote party answers). We may need to re-apply the earpiece setting after call connection.

**Recommendation:** Always force earpiece mode. Even if echo is not our primary problem (we inject audio, not capture from mic), it reduces any potential audio leakage in hybrid scenarios and is the most natural configuration for a phone call.

---

## 5. The "Replace Both Directions" Approach

### The Cleanest Solution

This is the **recommended approach** because it eliminates the echo problem entirely at the architectural level:

```
                    Frida Hooks in WhatsApp Process
                    ================================

AudioRecord.read()  ──> Hook: Replace buffer with TTS audio
                        (AI voice goes to remote party)
                        Also: capture original mic buffer (discard or log)

AudioTrack.write()  ──> Hook: Capture buffer (remote party's voice)
                        Then: Zero out the buffer before it reaches AudioFlinger
                        (Remote party's voice goes to our pipeline, NOT to speaker)

Result:
- Uplink: Our TTS audio -> WhatsApp encodes -> remote party hears AI
- Downlink: Remote party's audio -> captured by our hook -> sent to pipeline
- Speaker: Silence (zeroed buffer) -> no sound from phone -> no echo path
- Mic: Original mic audio discarded -> no feedback loop
```

### Implementation via Frida

```javascript
// Hook AudioTrack::write - capture downlink AND mute speaker
Interceptor.attach(audioTrackWriteAddr, {
    onEnter: function(args) {
        const buffer = args[1];
        const size = args[2].toInt32();

        if (size > 0) {
            // 1. Capture the audio data for our pipeline
            const captured = Memory.readByteArray(buffer, size);
            sendDownlinkToPipeline(captured);

            // 2. Zero out the buffer so nothing plays on the speaker
            Memory.writeByteArray(buffer, new ArrayBuffer(size));
            // WhatsApp's AudioTrack.write() will write silence to AudioFlinger
        }
    }
});
```

### Does Zeroing the AudioTrack Buffer Break WhatsApp?

**No.** WhatsApp's AudioTrack.write() does not validate the audio content. It writes whatever buffer it receives to AudioFlinger. Writing zeros (silence) is perfectly valid -- it is equivalent to the remote party being silent.

WhatsApp's internal state tracking:
- **Call state:** Based on SIP/RTP signaling, not audio content. Call stays active.
- **Audio playback:** WhatsApp considers the write successful (it wrote N bytes, got no error).
- **Quality metrics:** WhatsApp may track RTP packet loss and jitter, but not playback buffer content.
- **Connection indicator:** Stays "connected" regardless of what the AudioTrack plays.

**One potential issue:** WhatsApp might use the AudioTrack's playback position or underrun count for synchronization. Zeroing the buffer does not affect these -- the AudioTrack still consumes frames at the configured rate. No underruns occur because we are still writing data (just silent data).

### Advantages

1. **No echo path exists.** No speaker output, no acoustic coupling, no AEC needed.
2. **Full control of both directions.** We capture the exact downlink audio WhatsApp decoded.
3. **No volume hacks needed.** No tinymix, no service calls, no device-specific workarounds.
4. **Works on any device.** Only depends on Frida hooks, which are device-agnostic.
5. **Simpler pipeline.** No AEC processing step on the server.

### Disadvantages

1. **No human monitoring.** No one can listen to the call on the phone. This is fine for fully automated AI calls but problematic if someone needs to hear what is happening.
2. **No fallback to human.** If the AI fails and a human needs to take over, they cannot hear the remote party until we stop zeroing the buffer.
3. **Debugging is harder.** Cannot listen to the call from the phone during development.

### Mitigation for Disadvantages

- Stream the captured downlink audio to the server and play it there for monitoring
- Add a "passthrough mode" flag that stops zeroing the AudioTrack buffer when set
- Log all captured audio (already implemented in our CallRecorder)

---

## 6. Hybrid Approaches

### 6.1 Low Volume + Secondary Capture for Reference

**Concept:** Let WhatsApp play audio normally but at the lowest possible volume. Use a secondary AudioRecord to capture the speaker output as an AEC reference signal.

**Implementation:**
```bash
# Set voice call volume to minimum (index 1)
adb shell media volume --stream 0 --set 1

# Start a secondary AudioRecord on the server side to capture loopback
# (Not trivial -- see below)
```

**Problem:** Android does not easily allow capturing the speaker output as a reference signal. Options:
- `AudioPlaybackCapture` API (Android 10+) -- but WhatsApp blocks capture via `setAllowedCapturePolicy(ALLOW_CAPTURE_BY_NONE)`
- XAudioCapture LSPosed module can bypass this restriction
- Use another Frida hook on a second AudioTrack instance to capture the far-end audio

**Verdict:** Overly complex. If we are already hooking AudioTrack.write() to get the reference signal, we might as well zero the buffer (Approach 5) and skip AEC entirely.

### 6.2 AEC with Frida-Captured Reference

If we choose NOT to zero the AudioTrack buffer (e.g., for debugging or human monitoring), we can apply software AEC on the server:

```
Phone side (Frida hooks):
  AudioRecord.read() -> capture mic buffer -> send to server as "near end"
  AudioTrack.write() -> capture playback buffer -> send to server as "far end"
  (Do NOT modify either buffer)

Server side (Python):
  from speexdsp import EchoCanceller
  ec = EchoCanceller.create(frame_size=320, filter_length=3200, sample_rate=16000)

  # For each audio frame pair:
  clean = ec.process(near_end_frame, far_end_frame)
  # clean now has echo removed, feed to VAD -> ASR pipeline
```

**Timing challenge:** The near-end and far-end signals must be time-aligned. The Frida hooks capture them at slightly different times. The server must buffer and align them. SpeexDSP's AEC can handle small misalignment (up to ~20ms) but degrades with larger delays.

**Verdict:** Workable as a fallback. More complex than Approach 5 but preserves phone speaker output.

### 6.3 Volume Ramp for Smooth Transitions

During AI speech (SPEAKING state), mute the speaker entirely. During listening (LISTENING state), restore volume so a human monitor can hear the remote party's responses:

```python
async def on_state_change(new_state):
    if new_state == AgentState.SPEAKING:
        # Mute speaker to prevent echo of our TTS
        await adb.shell("media volume --stream 0 --set 0")
    elif new_state == AgentState.LISTENING:
        # Restore volume for monitoring
        await adb.shell("media volume --stream 0 --set 3")
```

**Problem:** Volume changes have latency (10-50ms via ADB) and may produce audible pops.

**Verdict:** Too fragile for production. Use Approach 5 (zero both buffers) or Approach 6.2 (AEC) instead.

---

## 7. Noise Suppression for the Pipeline

### The Problem

Even without echo, audio quality matters:
- **TTS output quality:** Our TTS (Qwen3-TTS at 24kHz) produces clean synthetic speech. No noise suppression needed for the uplink.
- **Downlink capture quality:** The remote party's audio captured from AudioTrack.write() is clean PCM decoded from Opus. No noise suppression needed for digital capture.
- **Mic capture quality (if used):** If we ever use the real mic (passthrough mode, monitoring), it picks up room noise. RNNoise helps here.

### Sample Rate Considerations

| Source | Native Rate | Target Rate | Resampling Needed? |
|--------|-------------|-------------|-------------------|
| Our TTS (Qwen3-TTS) | 24kHz | WhatsApp expects 8/16/48kHz | Yes |
| WhatsApp downlink (Opus) | 8 or 16kHz | Pipeline expects 16kHz | Maybe |
| WhatsApp mic (AudioRecord) | Typically 16 or 48kHz | N/A (we replace it) | N/A |

**WhatsApp's Opus codec settings:**
- Voice calls: Usually 16kHz (wideband) or 8kHz (narrowband fallback)
- Video calls: 48kHz
- The `AudioRecord` is typically configured at 16kHz or 48kHz

**Our TTS at 24kHz -> WhatsApp injection:**
- We must resample 24kHz -> 48kHz (WhatsApp's AudioRecord sample rate) before injection
- Our bridge already does this: `playback_resampler = torchaudio.transforms.Resample(24000, 48000)`
- The Frida hook must inject audio at whatever sample rate WhatsApp's AudioRecord is configured for
- Detect this in the Frida hook from `AudioRecord.getSampleRate()`

### Noise Suppression Tools

| Tool | Type | Quality | Real-Time? | Python? | Notes |
|------|------|---------|------------|---------|-------|
| RNNoise | NN-based denoiser | Excellent | Yes (<1ms/frame) | Yes (`rnnoise-python`) | Already in our pipeline |
| WebRTC NS | Traditional + ML | Good | Yes | Via `webrtc-audio-processing` pip | Included in WebRTC AP module |
| Speex denoiser | Spectral subtraction | Fair | Yes | Via `speexdsp` pip | Older, less effective |
| noisereduce | Spectral gating | Good | Marginal (Python overhead) | Yes (`pip install noisereduce`) | Better for offline use |

**Recommendation:** Continue using RNNoise (already integrated). It handles the noise suppression case well. No additional noise suppression is needed for the WhatsApp bridge since captured audio is digital (not acoustic).

---

## 8. What Does PhantomMic Do About Echo?

### PhantomMic's Approach

After analyzing the PhantomMic source code and documentation:

**PhantomMic does absolutely nothing about echo.** It ignores the problem entirely.

**Why:**
1. PhantomMic is designed for **pranks and fun** -- playing pre-recorded audio files (music, sound effects, voice changers) into the mic during calls
2. In prank scenarios, the "caller" is holding the phone to their ear (earpiece mode), so echo is minimal
3. The audio being injected is typically a short clip, not a real-time conversation
4. Echo from the earpiece playing the remote party's voice is faint enough to be acceptable for a prank call
5. PhantomMic users are not having bidirectional AI conversations -- they play a clip and the remote party reacts

**PhantomMic's hooks:**
```cpp
// obtainBuffer_hook: replaces AudioRecord buffer with file audio
// That's it. No echo cancellation. No reference signal processing.
// No AudioTrack hooks. No speaker muting.
```

**What this means for us:**
- PhantomMic proves the hook mechanism works (AudioRecord.obtainBuffer in libaudioclient.so)
- But we cannot copy their echo handling strategy (they have none)
- We need our own solution because we have a bidirectional conversation with the remote party

### PhantomMic Limitations for Our Use Case

1. **File-based input:** Reads from a pre-selected audio file, not a real-time stream
2. **No downlink capture:** Does not hook AudioTrack at all -- cannot capture what the remote party says
3. **No IPC mechanism:** No pipes, sockets, or shared memory for streaming audio to/from an external process
4. **LSPosed dependency:** Requires LSPosed framework (heavier than Frida)
5. **No echo awareness:** As described above

---

## 9. Recommended Strategy

### Primary: Replace Both Directions (Approach 5)

This is the cleanest, most reliable approach:

1. **Hook `AudioRecord.read()`** in WhatsApp via Frida: Replace the mic buffer with TTS audio from our pipeline (via named pipe/socket)
2. **Hook `AudioTrack.write()`** in WhatsApp via Frida: Capture the buffer (remote party's audio) and send to pipeline. Then zero out the buffer before it reaches AudioFlinger.
3. **No speaker output.** No echo path. No AEC needed.
4. **Server-side monitoring:** Stream captured downlink audio to a monitoring endpoint for debugging.

### Fallback: Earpiece + Mute During Playback

If we need audio on the phone (debugging, human monitoring):

1. **Force earpiece mode** (not speakerphone)
2. **Set volume to minimum** (index 1)
3. **Mute capture during AI speech** (already implemented: `mute_capture_during_playback: true`)
4. Echo from earpiece at minimum volume is typically -45 to -55 dB -- below noise floor

### Nuclear Fallback: SpeexDSP AEC on Server

If echo somehow becomes a problem despite the above:

1. Capture both near-end (AudioRecord) and far-end (AudioTrack) via Frida hooks
2. Send both to server with timestamps
3. Apply SpeexDSP echo cancellation on server before feeding to VAD/ASR

```python
from speexdsp import EchoCanceller

# 20ms frames at 16kHz
ec = EchoCanceller.create(frame_size=320, filter_length=3200, sample_rate=16000)

def process_with_aec(mic_frame, speaker_frame):
    """Remove echo of speaker audio from mic capture."""
    return ec.process(mic_frame, speaker_frame)
```

### Decision Tree

```
Q: Are we using real mic at all?
├── NO (inject TTS into AudioRecord)
│   └── Q: Is speaker playing remote audio?
│       ├── NO (zero AudioTrack buffer) -> NO AEC NEEDED [Approach 5]
│       └── YES (speaker plays audio)
│           └── Q: Does leaked echo matter?
│               ├── Earpiece mode, low volume -> ECHO NEGLIGIBLE [Approach 4]
│               └── Speaker mode, high volume -> USE AEC [Approach 6.2]
└── YES (passthrough/monitoring mode)
    └── Q: Is speaker playing audio?
        ├── NO -> NO AEC NEEDED
        └── YES -> USE AEC (SpeexDSP on server)
```

### Implementation Priority

1. **Implement Approach 5 first** (zero both buffers). This is the simplest and eliminates echo architecturally.
2. **Add a passthrough flag** to the Frida script that stops zeroing AudioTrack (for debugging).
3. **Integrate SpeexDSP** on the server side as an optional AEC step, activated only when passthrough is enabled.
4. **RNNoise** (already integrated) handles noise if we ever use real mic audio.

---

## Sources

### Android Audio Architecture
- [Android Audio Preprocessing Configuration (AOSP)](https://source.android.com/docs/core/audio/implement-pre-processing)
- [AcousticEchoCanceler API (Android Developers)](https://developer.android.com/reference/android/media/audiofx/AcousticEchoCanceler)
- [AudioRecord API Reference](https://developer.android.com/reference/android/media/AudioRecord)
- [Echo Cancellation on Android and AudioRecord (SoliCall)](https://solicall.com/echo-cancellation-on-android-and-audiorecord/)
- [Android Audio Architecture Overview (einfochips)](https://www.einfochips.com/blog/android-audio-architecture-overview/)

### WebRTC AEC
- [WebRTC AudioProcessing (freedesktop.org)](https://freedesktop.org/software/pulseaudio/webrtc-audio-processing/)
- [WebRTC AEC3 Source (Chromium)](https://chromium.googlesource.com/external/webrtc/+/master/modules/audio_processing/aec3/)
- [WebRTC Voice Engine Wrapper (GitHub)](https://github.com/garyyu/WebRTC_VoiceEngine)
- [wav-aec: Applying WebRTC AEC to Files (GitHub)](https://github.com/lschilli/wav-aec)
- [python-webrtc-audio-processing (GitHub)](https://github.com/xiongyihui/python-webrtc-audio-processing)
- [AEC Issue #18 - python-webrtc-audio-processing](https://github.com/xiongyihui/python-webrtc-audio-processing/issues/18)

### SpeexDSP
- [speexdsp-python (GitHub)](https://github.com/xiongyihui/speexdsp-python)
- [SpeexDSP Echo Cancellation API](https://github.com/xiph/speexdsp/blob/master/include/speex/speex_echo.h)
- [Speex Manual - Echo Cancellation](https://speex.org/docs/manual/speex-manual/node7.html)
- [EasyEffects Echo Canceller (SpeexDSP-based)](https://wwmm.github.io/easyeffects/echocanceller.html)

### RNNoise
- [RNNoise: Learning Noise Suppression (Jean-Marc Valin)](https://jmvalin.ca/demo/rnnoise/)
- [rnnoise (GitHub)](https://github.com/xiph/rnnoise)
- [Noise Suppression Plugin for Voice (werman/noise-suppression-for-voice)](https://github.com/werman/noise-suppression-for-voice)

### PJSIP AEC
- [PJSIP AEC Documentation (v2.16)](https://docs.pjsip.org/en/latest/specific-guides/audio/aec.html)
- [PJSIP Echo Cancel API](https://docs.pjsip.org/en/latest/api/generated/pjmedia/group/group__PJMEDIA__Echo__Cancel.html)
- [WebRTC AEC3 Support PR (#2722)](https://github.com/pjsip/pjproject/pull/2722)

### Python AEC Libraries
- [pyaec - Adaptive Filter AEC (PyPI)](https://pypi.org/project/pyaec/)
- [pyaec - Source (GitHub)](https://github.com/ewan-xu/pyaec)
- [Python AEC Library (Keyvanhardani)](https://github.com/Keyvanhardani/Python-Acoustic-Echo-Cancellation-Library)
- [webrtc-audio-processing (PyPI)](https://pypi.org/project/webrtc-audio-processing/)

### Voice-Engine Echo Canceller
- [voice-engine/ec (GitHub)](https://github.com/voice-engine/ec)
- [rhasspy/echo-canceller (GitHub)](https://github.com/rhasspy/echo-canceller)

### PhantomMic
- [PhantomMic (GitHub - Mino260806)](https://github.com/Mino260806/PhantomMic)
- [PhantomMic XDA Thread](https://xdaforums.com/t/mod-xposed-phantom-mic-simulate-microphone-input-from-audio-file.4682767/)

### Android Volume Control
- [ADB Volume Commands (Issue Tracker)](https://issuetracker.google.com/issues/283470658)
- [ADB Useful Commands (webos21)](https://webos21.github.io/2018/03/06/adb-commands/)
- [Android ADB Serial Port Volume Commands](https://cdmana.com/2021/12/202112280351553707.html)
- [XDA - Mute Mic via ADB](https://xdaforums.com/t/command-to-mute-mic-via-adb.4519353/)

### Voice Agent Echo Handling
- [Deepgram Voice Agent Echo Cancellation](https://developers.deepgram.com/docs/voice-agent-echo-cancellation)
- [LiveKit Noise & Echo Cancellation](https://docs.livekit.io/transport/media/noise-cancellation/)

### Echo Cancellation General
- [All You Wanted to Know About AEC (Ittiam)](https://www.ittiam.com/wp-content/uploads/2017/12/AEC-All_You_Wanted_To_Know-TechOnline.pdf)
- [Echo Suppression and Cancellation (Wikipedia)](https://en.wikipedia.org/wiki/Echo_suppression_and_cancellation)
- [Acoustic Echo Cancellation Tutorial (Walter Fan)](https://walterfan.github.io/webrtc_note/3.media/audio_aec.html)
