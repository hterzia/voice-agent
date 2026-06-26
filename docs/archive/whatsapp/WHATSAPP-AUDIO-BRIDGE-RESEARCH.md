# WhatsApp Voice Call Audio Bridge Research

Deep technical research for bidirectional audio bridge between WhatsApp calls and our AI voice pipeline on rooted Android via ADB.

**Goal**: Capture WhatsApp call downlink (what the remote party says) and inject AI-generated audio into the uplink (replacing our mic), the same way VoLTECapture/VoLTEInject work for VoLTE calls.

**Current VoLTE approach**: Java DEX via `app_process` using `AudioRecord(VOICE_DOWNLINK)` for capture and `AudioTrack(setPreferredDevice(TYPE_TELEPHONY))` for injection. This works because VoLTE calls use the telephony audio path, which has dedicated VOICE_DOWNLINK/VOICE_UPLINK sources and a TYPE_TELEPHONY output device.

**WhatsApp difference**: WhatsApp is a VoIP app. It does NOT use the telephony audio path. There is no VOICE_DOWNLINK/VOICE_UPLINK for WhatsApp calls. There is no TYPE_TELEPHONY device. WhatsApp owns its own AudioRecord (mic capture) and AudioTrack (speaker playback) instances.

---

## Table of Contents
1. [WhatsApp Audio Path on Android](#1-whatsapp-audio-path-on-android)
2. [Approach A: Frida Native Hook (RECOMMENDED)](#2-approach-a-frida-native-hook)
3. [Approach B: Xposed/LSPosed Module (PhantomMic-style)](#3-approach-b-xposedlsposed-module)
4. [Approach C: scrcpy Voice Source + AudioPolicy API](#4-approach-c-scrcpy-voice-source--audiopolicy-api)
5. [Approach D: AudioPlaybackCapture via AudioPolicy](#5-approach-d-audioplaycapture-via-audiopolicy)
6. [Approach E: Audio HAL / audio_policy_configuration.xml](#6-approach-e-audio-hal--audio_policy_configurationxml)
7. [Approach F: ALSA-level (tinyalsa)](#7-approach-f-alsa-level-tinyalsa)
8. [Approach G: Modified AudioFlinger](#8-approach-g-modified-audioflinger)
9. [WhatsApp Anti-Tamper Considerations](#9-whatsapp-anti-tamper-considerations)
10. [UI Automation for Call Setup](#10-ui-automation-for-call-setup)
11. [Feasibility Ranking](#11-feasibility-ranking)
12. [Recommended Implementation Plan](#12-recommended-implementation-plan)

---

## 1. WhatsApp Audio Path on Android

### Audio Mode
WhatsApp sets `AudioManager.setMode(MODE_IN_COMMUNICATION)` during voice calls. This is the standard VoIP mode (not `MODE_IN_CALL` which is telephony-only).

Verify during a live call:
```bash
adb shell dumpsys audio | grep -i "mode"
# Should show: MODE_IN_COMMUNICATION (3) while WhatsApp call is active
```

### Audio Source
WhatsApp uses `AudioRecord` with `MediaRecorder.AudioSource.VOICE_COMMUNICATION` (7) for mic capture. This source enables hardware AEC (Acoustic Echo Cancellation) and AGC, which are critical for VoIP quality.

### Audio Playback
WhatsApp uses `AudioTrack` with:
- `AudioAttributes.USAGE_VOICE_COMMUNICATION` (2)
- `AudioAttributes.CONTENT_TYPE_SPEECH` (1)

This tells the Android audio policy to route through the voice communication path (earpiece by default, speaker on speakerphone).

### Native Library Stack
WhatsApp uses **PJSIP** (an open-source multimedia library) inside `libwhatsapp.so`. The audio codec is **Opus** at 8kHz and 16kHz. PJSIP internally uses OpenSL ES (on older Android) or AAudio (Android 8.1+) for low-latency audio I/O.

However, WhatsApp also uses the Java `AudioRecord`/`AudioTrack` APIs in some paths. The native PJSIP layer ultimately goes through `libaudioclient.so` -> `AudioFlinger` -> `Audio HAL` regardless of whether Java or native APIs are used.

### Verify with dumpsys
During an active WhatsApp call:
```bash
# Audio policy state
adb shell dumpsys audio | grep -A5 "Audio mode"

# AudioFlinger active tracks (requires root for full output)
adb shell dumpsys media.audio_flinger | grep -A20 "Thread\|AudioRecord\|AudioTrack"

# Active audio recording configurations
adb shell dumpsys audio | grep -A10 "Recording"
```

### Key Difference from VoLTE
| Aspect | VoLTE Call | WhatsApp Call |
|--------|-----------|---------------|
| Audio Mode | MODE_IN_CALL | MODE_IN_COMMUNICATION |
| Downlink Source | VOICE_DOWNLINK (3) | Not available |
| Uplink Device | TYPE_TELEPHONY (18) | Regular MIC |
| Audio Owner | Telephony framework | WhatsApp process |
| Capture Strategy | `AudioRecord(VOICE_DOWNLINK)` | Must hook WhatsApp's audio |

---

## 2. Approach A: Frida Native Hook

**Viability: HIGH | Effort: MEDIUM | Both capture AND injection**

Hook `AudioRecord::obtainBuffer()` and `AudioTrack::write()` in WhatsApp's process space using Frida. This is the same approach PhantomMic uses (via Xposed), but done dynamically with Frida.

### How It Works

Every Android app's audio goes through `libaudioclient.so` in the app's process. The key functions:

```
AudioRecord::obtainBuffer(Buffer*, timespec*, timespec*, size_t*)
  -> Returns a buffer containing captured mic audio (PCM)
  -> CAPTURE: Read this buffer to get what WhatsApp's mic is picking up
  -> INJECT: Overwrite this buffer with our AI audio to replace the mic

AudioTrack::write(const void*, size_t, bool)
  -> Writes audio to the speaker/earpiece
  -> CAPTURE: Copy this buffer to get the remote party's audio (downlink)
```

### Frida Script for Capturing WhatsApp Downlink Audio

```javascript
// hook_whatsapp_audio.js
// Capture downlink (remote party audio) from AudioTrack::write()
// Inject uplink (AI audio) into AudioRecord::obtainBuffer()

'use strict';

const PIPE_PATH_DOWNLINK = '/data/local/tmp/wa_downlink.pipe';
const PIPE_PATH_UPLINK = '/data/local/tmp/wa_uplink.pipe';

// Open named pipes for IPC with our pipeline
let downlinkFd = null;
let uplinkFd = null;
let frameCount = 0;

function openPipes() {
    try {
        // Open for writing (downlink capture -> our pipeline)
        downlinkFd = new NativeFunction(
            Module.findExportByName(null, 'open'),
            'int', ['pointer', 'int']
        )(Memory.allocUtf8String(PIPE_PATH_DOWNLINK), 1 /* O_WRONLY | O_NONBLOCK would be 0x801 */);

        // Open for reading (our pipeline -> uplink injection)
        uplinkFd = new NativeFunction(
            Module.findExportByName(null, 'open'),
            'int', ['pointer', 'int']
        )(Memory.allocUtf8String(PIPE_PATH_UPLINK), 0 /* O_RDONLY | O_NONBLOCK */);

        console.log('[*] Pipes opened: downlink=' + downlinkFd + ' uplink=' + uplinkFd);
    } catch (e) {
        console.log('[!] Failed to open pipes: ' + e);
    }
}

// --- Hook AudioTrack::write to CAPTURE DOWNLINK ---
// This captures what the remote party is saying (played through earpiece/speaker)

const libaudioclient = Process.findModuleByName('libaudioclient.so');
if (libaudioclient) {
    // Find AudioTrack::write - signature varies by Android version
    // Android 10+: _ZN7android10AudioTrack5writeEPKvjb
    const writeSymbols = [
        '_ZN7android10AudioTrack5writeEPKvjb',  // write(const void*, size_t, bool)
        '_ZN7android10AudioTrack5writeEPKvmb',   // write(const void*, size_t, bool) - 64-bit size_t
    ];

    let writeAddr = null;
    for (const sym of writeSymbols) {
        writeAddr = Module.findExportByName('libaudioclient.so', sym);
        if (writeAddr) break;
    }

    if (writeAddr) {
        Interceptor.attach(writeAddr, {
            onEnter: function(args) {
                // args[0] = this (AudioTrack*)
                // args[1] = buffer (const void*)
                // args[2] = size (size_t)
                // args[3] = blocking (bool)
                const buffer = args[1];
                const size = args[2].toInt32();

                if (size > 0 && downlinkFd > 0) {
                    // Write captured audio to pipe
                    const writeFunc = new NativeFunction(
                        Module.findExportByName(null, 'write'),
                        'int', ['int', 'pointer', 'int']
                    );
                    writeFunc(downlinkFd, buffer, size);
                }

                if (frameCount++ % 500 === 0) {
                    console.log('[AudioTrack::write] size=' + size + ' frames=' + frameCount);
                }
            }
        });
        console.log('[+] Hooked AudioTrack::write at ' + writeAddr);
    }
}

// --- Hook AudioRecord::obtainBuffer to INJECT UPLINK ---
// This replaces WhatsApp's mic audio with our AI-generated audio

if (libaudioclient) {
    const obtainSymbols = [
        '_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm',
        '_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj',
    ];

    let obtainAddr = null;
    for (const sym of obtainSymbols) {
        obtainAddr = Module.findExportByName('libaudioclient.so', sym);
        if (obtainAddr) break;
    }

    if (obtainAddr) {
        Interceptor.attach(obtainAddr, {
            onLeave: function(retval) {
                // After obtainBuffer returns, the Buffer struct is filled:
                // Buffer layout (approximate):
                //   offset 0: frameCount (size_t)
                //   offset 8: size (size_t)  [or offset 4 on 32-bit]
                //   offset 16: raw (void*)   [or offset 8 on 32-bit]

                const bufferPtr = this.context.x0; // arm64: first arg in x0
                // Actually need to read from the Buffer* arg, which was args[1]
                // This is tricky - need to save args[1] in onEnter

                // Alternative: hook AudioRecord::read() instead (simpler)
            }
        });
    }
}

// --- Simpler alternative: Hook Java-level AudioRecord.read() ---

Java.perform(function() {
    const AudioRecord = Java.use('android.media.AudioRecord');

    // Hook read(byte[], int, int)
    AudioRecord.read.overload('[B', 'int', 'int').implementation = function(buffer, offset, size) {
        const result = this.read(buffer, offset, size);

        if (result > 0 && uplinkFd > 0) {
            // Read AI audio from pipe and overwrite the buffer
            const readFunc = new NativeFunction(
                Module.findExportByName(null, 'read'),
                'int', ['int', 'pointer', 'int']
            );

            const nativeBuf = Memory.alloc(result);
            const bytesRead = readFunc(uplinkFd, nativeBuf, result);

            if (bytesRead > 0) {
                // Overwrite the Java byte array with our audio
                const env = Java.vm.getEnv();
                env.setByteArrayRegion(buffer.$handle, offset, bytesRead, nativeBuf);
            }
        }

        return result;
    };

    console.log('[+] Hooked AudioRecord.read()');
});
```

### Launching Frida

```bash
# Install frida-server on rooted device
adb push frida-server-16.x.x-android-arm64 /data/local/tmp/frida-server
adb shell "su -c 'chmod 755 /data/local/tmp/frida-server'"
adb shell "su -c '/data/local/tmp/frida-server &'"

# Create named pipes on device
adb shell "su -c 'mkfifo /data/local/tmp/wa_downlink.pipe'"
adb shell "su -c 'mkfifo /data/local/tmp/wa_uplink.pipe'"

# Attach to WhatsApp
frida -U com.whatsapp -l hook_whatsapp_audio.js

# On the server side, read downlink audio:
adb shell "su -c 'cat /data/local/tmp/wa_downlink.pipe'" | python3 process_audio.py

# Write uplink (AI TTS) audio:
python3 generate_audio.py | adb shell "su -c 'cat > /data/local/tmp/wa_uplink.pipe'"
```

### Identifying WhatsApp's AudioRecord/AudioTrack Instances

WhatsApp may have multiple AudioTrack instances (notifications, media playback). To identify the VoIP one:

```javascript
Java.perform(function() {
    const AudioTrack = Java.use('android.media.AudioTrack');

    AudioTrack.$init.overload(
        'android.media.AudioAttributes', 'android.media.AudioFormat',
        'int', 'int', 'int'
    ).implementation = function(attrs, format, bufSize, mode, sessionId) {
        const usage = attrs.getUsage();
        const contentType = attrs.getContentType();
        console.log('[AudioTrack] usage=' + usage + ' contentType=' + contentType +
                    ' rate=' + format.getSampleRate() + ' sessionId=' + sessionId);
        // USAGE_VOICE_COMMUNICATION = 2, CONTENT_TYPE_SPEECH = 1
        // This is the VoIP track we want
        return this.$init(attrs, format, bufSize, mode, sessionId);
    };
});
```

### Performance Considerations

- Frida's Interceptor adds ~1-5us per hook call
- At 48kHz stereo 16-bit, AudioTrack::write() is called ~47 times/sec (1024 frames per call)
- Total overhead: ~50-250us/sec -- negligible for real-time audio
- Named pipes add ~50us of latency per read/write
- **Total expected latency: <5ms** (well within real-time requirements)

### Frida Limitations
- Must be reattached after WhatsApp restart
- WhatsApp updates may move symbols (but libaudioclient.so is an Android system library, not WhatsApp's)
- Cannot survive app process death without reattachment

---

## 3. Approach B: Xposed/LSPosed Module (PhantomMic-style)

**Viability: HIGH | Effort: HIGH | Both capture AND injection**

PhantomMic (https://github.com/Mino260806/PhantomMic) is an existing LSPosed module that hooks `AudioRecord.obtainBuffer()` in `libaudioclient.so` to inject pre-recorded audio files as microphone input. It works with WhatsApp.

### PhantomMic Internals (from source code analysis)

The hooking mechanism targets three native functions:

```cpp
// 1. AudioRecord::set() - called when AudioRecord is configured
// Used to learn sample rate, format, channel mask
hook_func((void*) set_symbol, (void*) set_hook, (void**) &set_backup);

// 2. AudioRecord::obtainBuffer() - called to get mic audio buffers
// This is where audio injection happens - overwrite the buffer
hook_func((void*) obtainBuffer_symbol, (void*) obtainBuffer_hook, (void**) &obtainBuffer_backup);

// 3. AudioRecord::stop() - cleanup
hook_func((void*) stop_symbol, (void*) stop_hook, (void**) &stop_backup);
```

Symbol resolution handles Android 7-14 with version-specific mangled names:
```cpp
// Android 7-8:  libmedia.so
// Android 9+:   libaudioclient.so

// obtainBuffer symbols:
"_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj"  // Android <= 28
"_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm"  // Android >= 29
```

The `obtainBuffer_hook` overwrites the raw PCM buffer after it's been filled:
```cpp
int32_t obtainBuffer_hook(void* v0, void* v1, void* v2, void* v3, void* v4) {
    int32_t status = obtainBuffer_backup(v0, v1, v2, v3, v4);
    // Buffer struct layout:
    // v1+0:  frameCount (size_t)
    // v1+8:  size (size_t)
    // v1+16: raw (char*)
    size_t size = *(size_t*)((uintptr_t)v1 + sizeof(size_t));
    char* raw = *(char**)((uintptr_t)v1 + sizeof(size_t) * 2);

    // Overwrite mic audio with our audio
    g_phantomBridge->overwrite_buffer(raw, size);
    return status;
}
```

### Adapting PhantomMic for Real-Time Streaming

PhantomMic reads from audio files. For our use case, we'd modify it to:

1. Read audio from a Unix domain socket or named pipe instead of a file
2. Add an AudioTrack hook to capture downlink audio and write it to another pipe/socket
3. Stream bidirectionally between the pipes and our Python pipeline via ADB

This requires forking PhantomMic and modifying the native code, but the hooking infrastructure is proven to work with WhatsApp on Android 7-14.

### XAudioCapture Module

Another useful LSPosed module: **XAudioCapture** (https://github.com/wzhy90/XAudioCapture).

It bypasses AudioPlaybackCapture restrictions by:
1. Injecting `PRIVATE_FLAG_ALLOW_AUDIO_PLAYBACK_CAPTURE` into the target app's ApplicationInfo
2. Hooking `AudioAttributes.Builder#setAllowedCapturePolicy()` to override the app's capture policy

This makes WhatsApp's audio capturable by other apps using the AudioPlaybackCapture API.

---

## 4. Approach C: scrcpy Voice Source + AudioPolicy API

**Viability: MEDIUM | Effort: LOW | Capture only (no injection)**

scrcpy 3.2+ supports `--audio-source=voice-call-downlink` which uses `MediaRecorder.AudioSource.VOICE_DOWNLINK`. The scrcpy server runs as shell (uid 2000) and gets `CAPTURE_AUDIO_OUTPUT` via the `com.android.shell` package.

### Will It Work for WhatsApp?

**Probably not directly.** `VOICE_DOWNLINK` (source 3) is designed for telephony calls, not VoIP. WhatsApp doesn't use the telephony audio path.

However, scrcpy also supports:
- `--audio-source=playback` -- uses the AudioPolicy API with `voiceCommunicationCaptureAllowed(true)`
- This might capture WhatsApp's AudioTrack output (the downlink audio being played to the speaker)

### scrcpy AudioPolicy Approach (Android 13+)

From scrcpy's `AudioPlaybackCapture.java`, the key is:

```java
// Build AudioMixingRule that includes VOICE_COMMUNICATION audio
AudioMixingRule.Builder ruleBuilder = new AudioMixingRule.Builder();
ruleBuilder.setTargetMixRole(AudioMixingRule.MIX_ROLE_PLAYERS);
ruleBuilder.addMixRule(AudioMixingRule.RULE_MATCH_ATTRIBUTE_USAGE,
    new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build());
ruleBuilder.voiceCommunicationCaptureAllowed(true);  // KEY LINE

// Register with AudioManager (requires MODIFY_AUDIO_ROUTING)
AudioPolicy policy = new AudioPolicy.Builder(context).addMix(mix).build();
AudioManager.registerAudioPolicyStatic(policy);

// Create AudioRecord from the policy
AudioRecord recorder = policy.createAudioRecordSink(mix);
```

**The problem**: Even with `voiceCommunicationCaptureAllowed(true)`, apps can opt out by calling `setAllowedCapturePolicy(ALLOW_CAPTURE_BY_NONE)`. WhatsApp likely does this.

### Testing

```bash
# Test if scrcpy can capture WhatsApp call audio
scrcpy --audio-source=playback --no-video --record=test.opus
# Start a WhatsApp call and check if test.opus contains the call audio

# Also try direct voice source
scrcpy --audio-source=voice-call --no-video --record=test2.opus
```

### Limitations
- **Capture only** -- no way to inject audio back into WhatsApp's mic
- Requires Android 13+ for AudioPolicy approach
- WhatsApp may block capture via `setAllowedCapturePolicy`

---

## 5. Approach D: AudioPlaybackCapture via AudioPolicy

**Viability: LOW-MEDIUM | Effort: MEDIUM | Capture only**

### The Core Problem

Android's AudioPlaybackCapture API can only capture audio from apps that use these usages:
- `USAGE_MEDIA`
- `USAGE_GAME`
- `USAGE_UNKNOWN`

**`USAGE_VOICE_COMMUNICATION` is explicitly EXCLUDED from capture.**

### Bypassing with XAudioCapture (LSPosed)

The XAudioCapture module hooks two things:
1. `ApplicationInfo.privateFlags` -- adds `PRIVATE_FLAG_ALLOW_AUDIO_PLAYBACK_CAPTURE`
2. `AudioAttributes.Builder.setAllowedCapturePolicy()` -- forces `ALLOW_CAPTURE_BY_ALL`

After installing XAudioCapture and enabling it for WhatsApp:
- WhatsApp's audio would become capturable by the AudioPlaybackCapture API
- Combined with scrcpy's `--audio-source=playback`, this could capture WhatsApp call audio

### Testing with XAudioCapture + scrcpy

```bash
# 1. Install LSPosed (requires Magisk or KernelSU)
# 2. Install XAudioCapture module
# 3. Enable XAudioCapture for com.whatsapp scope
# 4. Reboot
# 5. Test capture:
scrcpy --audio-source=playback --no-video --record=test.opus
# Start WhatsApp call, check if audio captured
```

---

## 6. Approach E: Audio HAL / audio_policy_configuration.xml

**Viability: LOW | Effort: VERY HIGH | Both capture AND injection possible**

### Concept

On a rooted phone, modify `/vendor/etc/audio_policy_configuration.xml` (or `/system/etc/`) to add a virtual audio device that routes VoIP audio through a loopback:

```xml
<!-- Add to audio_policy_configuration.xml -->
<module name="virtual_voip" halVersion="3.0">
    <mixPort name="voip_loopback_out" role="source" flags="AUDIO_OUTPUT_FLAG_VOIP_RX">
        <profile name="" format="AUDIO_FORMAT_PCM_16_BIT"
                 samplingRates="16000" channelMasks="AUDIO_CHANNEL_OUT_MONO"/>
    </mixPort>
    <mixPort name="voip_loopback_in" role="sink" flags="AUDIO_INPUT_FLAG_VOIP_TX">
        <profile name="" format="AUDIO_FORMAT_PCM_16_BIT"
                 samplingRates="16000" channelMasks="AUDIO_CHANNEL_IN_MONO"/>
    </mixPort>
    <devicePort tagName="VoIP Loopback Out" type="AUDIO_DEVICE_OUT_BUS" role="sink">
        <profile name="" format="AUDIO_FORMAT_PCM_16_BIT"
                 samplingRates="16000" channelMasks="AUDIO_CHANNEL_OUT_MONO"/>
    </devicePort>
    <route type="mix" sink="VoIP Loopback Out" sources="voip_loopback_out"/>
</module>
```

### Why This Is Hard

1. `audio_policy_configuration.xml` is on read-only partitions (need Magisk overlay or remount)
2. Need a matching Audio HAL module (`.so` library) that implements the virtual device
3. The HAL must create pipes/shared memory for IPC
4. Android's audio policy manager must be convinced to route WhatsApp's audio through the virtual device
5. Different phones have wildly different audio HAL implementations
6. Any OTA update will break it

### REMOTE_SUBMIX as Alternative

Android has a built-in virtual audio device: `REMOTE_SUBMIX`. It captures audio output and makes it available as audio input (used for Chromecast, etc.).

```bash
# Check if REMOTE_SUBMIX is available on the phone
adb shell dumpsys audio | grep -i "remote_submix\|r_submix"
```

On rooted devices, you might be able to route WhatsApp's audio through REMOTE_SUBMIX, but:
- Requires `CAPTURE_AUDIO_OUTPUT` permission
- WhatsApp might not follow the routing if it explicitly selects devices
- Only captures output (no injection path)

---

## 7. Approach F: ALSA-level (tinyalsa)

**Viability: LOW | Effort: MEDIUM | Capture only**

### Concept

During a VoLTE call, the codec PCM nodes are active and tinycap can read from them. During a WhatsApp call, the audio goes through a different path.

### Exploration Commands

```bash
# List sound cards and PCM devices
adb shell su -c 'cat /proc/asound/cards'
adb shell su -c 'cat /proc/asound/pcm'

# List active PCM streams during a WhatsApp call
adb shell su -c 'cat /proc/asound/card0/pcm*/sub*/status'

# Try tinycap on each active device
adb shell su -c 'tinycap /dev/null -D 0 -d 0 -c 1 -r 48000 -b 16 -T 2'
```

### Why This Probably Won't Work

WhatsApp's audio goes through:
```
WhatsApp -> AudioTrack -> AudioFlinger -> Audio HAL -> ALSA (codec)
```

By the time it reaches ALSA, it's mixed with all other audio (notifications, etc.) and you can't isolate WhatsApp's stream. Also, the codec PCM devices for playback are write-only from the app's perspective.

For capture, ALSA mic devices would only give you the actual microphone input, not WhatsApp's remote audio.

### snd-aloop Kernel Module

On standard Linux, `snd-aloop` creates virtual ALSA loopback devices. On Android:
- Android kernels typically don't include `snd-aloop`
- Would need to compile the kernel module for the specific phone's kernel
- Even if loaded, Android's audio framework doesn't know about it
- Would need audio_policy_configuration.xml changes (see Approach E)

---

## 8. Approach G: Modified AudioFlinger

**Viability: VERY LOW | Effort: EXTREME | Both capture AND injection**

### Concept

Modify `AudioFlinger.cpp` to tee (duplicate) audio streams to files or pipes:

```cpp
// In AudioFlinger::PlaybackThread::threadLoop_write():
// After writing to HAL, also write to a file
std::ofstream audioData("/data/audiodata.raw", std::fstream::binary);
audioData.write((char*)mSinkBuffer + offset, count);
```

A working proof-of-concept exists: https://gist.github.com/namchuai/e782ec8006fc0bc79b774a1d2e34cab5

### Why This Is Impractical

1. Requires building AOSP or a custom ROM for your specific phone
2. Different SoCs need different builds (Qualcomm, MediaTek, Samsung Exynos)
3. Bootloader must be unlockable
4. Any Android update breaks it
5. 10-100x more work than Frida approach for same result

---

## 9. WhatsApp Anti-Tamper Considerations

### Root Detection
WhatsApp uses Google Play Integrity API (formerly SafetyNet) to verify device integrity. On rooted phones:
- **Magisk with Zygisk + DenyList** hides root from WhatsApp
- **Shamiko** module provides additional root hiding
- WhatsApp still functions on rooted phones with these measures

### Frida Detection
WhatsApp does **not** appear to actively detect Frida (as of 2025). However:
- Frida server listens on port 27042 by default (detectable via port scanning)
- Use `frida-server -l 0.0.0.0:CUSTOM_PORT` to change the port
- The Frida gadget (injected library) is named `frida-agent.so` in `/proc/pid/maps`
- If detection becomes an issue, use the "stalker" mode or rename the agent

### SSL Pinning
Not relevant -- we're hooking audio, not network traffic.

### Anti-Hooking
WhatsApp uses **libwhatsapp.so** which may have integrity checks on its own code, but:
- We're hooking `libaudioclient.so` (a system library), not WhatsApp's own libraries
- System library hooks are harder to detect because every app uses them
- WhatsApp would have to specifically check if AudioRecord methods are hooked

---

## 10. UI Automation for Call Setup

### Placing a WhatsApp Call via ADB

```bash
# Method 1: Deep link (requires contact in phone)
adb shell am start -a android.intent.action.VIEW \
  -d "https://wa.me/PHONE_NUMBER" \
  --es "action" "voice_call"

# Method 2: Direct intent (need contact's WhatsApp ID from contacts DB)
adb shell am start -a android.intent.action.VIEW \
  -d "content://com.android.contacts/data/CONTACT_ID" \
  -t "vnd.android.cursor.item/vnd.com.whatsapp.voip.call" \
  -n com.whatsapp/com.whatsapp.VoipActivity
```

### Answering an Incoming WhatsApp Call

```bash
# Method 1: Key event (may work on some devices)
adb shell input keyevent KEYCODE_HEADSETHOOK

# Method 2: Tap the accept button via coordinates (fragile)
# First, dump UI to find button position:
adb shell uiautomator dump /sdcard/ui.xml
adb pull /sdcard/ui.xml

# Then find accept button coordinates and tap:
adb shell input tap X Y

# Method 3: AutoNotification approach via notification actions
# WhatsApp incoming call creates a notification with "Answer" action
# Can use `cmd notification` on newer Android versions
```

### Using uiautomator2 (Python)

```python
import uiautomator2 as u2

d = u2.connect()  # connect via USB

# Answer WhatsApp call - look for the accept button
# Resource IDs may change between WhatsApp versions!
# Common patterns:
answer_btn = d(resourceId="com.whatsapp:id/accept_call_btn")
if answer_btn.exists:
    answer_btn.click()

# Alternative: find by content description
answer_btn = d(description="Accept")
if answer_btn.exists:
    answer_btn.click()

# Or swipe up to answer (for locked screen)
d.swipe(0.5, 0.8, 0.5, 0.2)  # swipe up from center-bottom

# Decline call
decline_btn = d(resourceId="com.whatsapp:id/reject_call_btn")
if decline_btn.exists:
    decline_btn.click()

# Place outbound call
# 1. Open chat with contact
d.shell("am start -a android.intent.action.VIEW -d 'https://wa.me/PHONE'")
import time; time.sleep(2)

# 2. Find and tap the call button
call_btn = d(description="Voice call")
if not call_btn.exists:
    call_btn = d(resourceId="com.whatsapp:id/menuitem_call")
if call_btn.exists:
    call_btn.click()
```

### Detecting Call State

```python
# Monitor WhatsApp notifications for call state
import subprocess, re

def get_wa_call_state():
    result = subprocess.run(
        ['adb', 'shell', 'dumpsys', 'notification', '--noredact'],
        capture_output=True, text=True
    )
    if 'Incoming voice call' in result.stdout:
        return 'RINGING'
    elif 'Ongoing voice call' in result.stdout:
        return 'ACTIVE'
    return 'IDLE'
```

---

## 11. Feasibility Ranking

| # | Approach | Capture | Inject | Effort | Reliability | Android Req |
|---|----------|---------|--------|--------|-------------|-------------|
| A | **Frida native hook** | YES | YES | Medium | High | 7+ |
| B | **Xposed/PhantomMic fork** | YES | YES | High | High | 7+ |
| C | scrcpy voice source | Maybe | NO | Low | Low | 13+ |
| D | AudioPlaybackCapture + XAudioCapture | Maybe | NO | Medium | Medium | 10+ |
| E | Audio HAL modification | YES | YES | Very High | Medium | Any |
| F | ALSA/tinyalsa | Unlikely | NO | Medium | Low | Any |
| G | Modified AudioFlinger | YES | YES | Extreme | High | Any |

**Clear winner: Approach A (Frida)** for prototyping, then possibly **Approach B (Xposed)** for production stability.

---

## 12. Recommended Implementation Plan

> **Revised 2026-04-01** — Updated based on follow-up research into persistence,
> AudioTrack filtering, echo cancellation, IPC transport, and update resilience.
> See companion docs in this directory for full details on each area.

### Corrections to Initial Plan

| Area | Initial Plan | Corrected Approach | Why |
|------|-------------|-------------------|-----|
| IPC | Named pipes | Abstract UDS + `adb forward` | No filesystem paths, 3x lower latency, natural message boundaries, proven by scrcpy |
| Echo | "Add AEC in Phase 3" | Zero the AudioTrack buffer after capture — no AEC needed | No sound reaches speaker = no acoustic echo path. Enables full-duplex barge-in |
| Persistence | frida-server + watchdog + auto-reattach | ZygiskFrida (injects at Zygote fork) | Zero race condition, survives restarts/reboots, already open-source |
| Hook targets | libaudioclient.so only | Three layers: Java + libaudioclient.so + libaaudio.so | WhatsApp may use AAudio MMAP via PJSIP Oboe, bypassing libaudioclient.so |
| Sample rates | Not addressed | 48kHz capture → 16kHz pipeline; 24kHz TTS → 48kHz injection | WhatsApp AudioTrack runs at device native rate (48kHz) |

### Phase 1: Proof of Concept (~2-3 days)

1. **Install ZygiskFrida** on rooted phone (Magisk module, config file, reboot)
2. **Write Frida script** that hooks `AudioTrack.write()` — filter by `USAGE_VOICE_COMMUNICATION (2)` via constructor hook registry
3. **Verify downlink capture**: Write PCM to abstract UDS → `adb forward tcp:9876 localabstract:wa_audio_out` → save as WAV on server, play back
4. **Test uplink injection**: Hook `AudioRecord.read()`, overwrite buffer with silence, verify remote party hears nothing
5. **Test speaker zeroing**: Zero the `AudioTrack.write()` buffer after capturing it — confirm no sound from phone speaker and no echo

### Phase 2: Integration (~2-3 days)

1. **Create `WhatsAppAudioBridge`** (new class in `src/telephony/`)
   - Similar structure to `PhoneAudioBridge` but reads/writes via TCP sockets (tunneled from abstract UDS via `adb forward`)
   - Capture path: abstract UDS → `adb forward` → TCP socket → resample 48kHz→16kHz → AGC → capture_queue
   - Playback path: playback_queue → resample 24kHz→48kHz → TCP socket → `adb forward` → abstract UDS → inject into AudioRecord buffer
   - **Full duplex** — no `mute_capture_during_playback` needed (zeroed speaker = no echo)

2. **Create `frida_manager.py`**
   - Manages ZygiskFrida config deployment
   - Verifies hooks are active (health check via Frida message channel)
   - Detects call start/end via AudioRecord constructor hooks (audioSource == VOICE_COMMUNICATION)

3. **UI automation for WhatsApp call control**
   - Place call: `adb shell am start -a android.intent.action.VIEW -d "https://wa.me/PHONE_NUMBER"` + `uiautomator2` tap on voice call button
   - Answer call: `uiautomator2` tap accept button or `adb shell input keyevent KEYCODE_HEADSETHOOK`
   - Detect call state: monitor WhatsApp notifications via `dumpsys notification`

4. **Add `audio_mode: "whatsapp"` to gateway** alongside existing `"volte"` mode

### Phase 3: Hardening

1. **Add AAudio hooks** for MMAP-capable devices (`AAudioStream_write`/`AAudioStream_read` in `libaaudio.so` — stable NDK APIs)
2. **Audio flow watchdog**: Detect silence > N seconds in capture stream → force-stop WhatsApp → ZygiskFrida auto-reinjects on relaunch
3. **Pin WhatsApp version** with Zygisk Detach to block Play Store auto-updates; manual update every 2-3 months
4. **Symbol fallback chains**: Try multiple mangled names for different Android versions, fall back to export enumeration
5. **Optionally port to LSPosed module** for maximum production reliability (no Frida runtime overhead)

### Architecture Diagram

```
[Remote WhatsApp User]
        |
        | (internet, Opus/SRTP)
        v
[WhatsApp on Phone]
  AudioTrack::write()  -- ZygiskFrida hook --> capture buffer + zero it (no speaker output)
                                            --> abstract UDS (SOCK_DGRAM)
                                            --> adb forward tcp:9876
                                            --> Server: resample 48k→16k → VAD→ASR→LLM→TTS
                                            --> resample 24k→48k
                                            --> adb forward tcp:9877
                                            --> abstract UDS (SOCK_DGRAM)
  AudioRecord::read()  <-- ZygiskFrida hook <-- inject TTS audio into buffer
```

No echo cancellation needed. No speaker output. No mic input. Pure digital audio interception.

### Key Files to Create/Modify

```
src/telephony/
  whatsapp_bridge.py    # New: WhatsApp audio bridge (abstract UDS via adb forward)
  frida_manager.py      # New: ZygiskFrida config management + hook health checks
  gateway.py            # Modify: Add WhatsApp call mode alongside VoLTE

scripts/
  frida/
    hook_whatsapp_audio.js  # Frida script: AudioTrack/AudioRecord hooks + UDS IPC

config/
  phone.yaml            # Add whatsapp mode config
```

### End-to-End Latency Budget (Audio Transport Only)

| Stage | Latency |
|-------|---------|
| ZygiskFrida hook overhead | ~1-6 us |
| Audio buffer copy | ~1-5 us |
| UDS sendto() (SOCK_DGRAM) | ~1.4 us |
| ADB USB transfer | 1-3 ms |
| Server socket read | <0.1 ms |
| **Total per direction** | **2-5 ms** |

Well within the 20ms frame period (640 bytes at 16kHz or 1920 bytes at 48kHz).

---

## Sources

- [Android Audio Debugging](https://source.android.com/docs/core/audio/debugging)
- [Android Sharing Audio Input](https://developer.android.com/media/platform/sharing-audio-input)
- [Android Concurrent Capture](https://source.android.com/docs/core/audio/concurrent)
- [Android AudioPlaybackCapture](https://developer.android.com/media/platform/av-capture)
- [Analyzing WhatsApp Calls (Schirrmacher)](https://medium.com/@schirrmacher/analyzing-whatsapp-calls-176a9e776213)
- [PhantomMic (Xposed module)](https://github.com/Mino260806/PhantomMic)
- [XAudioCapture (Xposed module)](https://github.com/wzhy90/XAudioCapture)
- [scrcpy Audio Sources](https://github.com/Genymobile/scrcpy/blob/master/doc/audio.md)
- [scrcpy AudioPlaybackCapture.java](https://github.com/Genymobile/scrcpy/blob/master/server/src/main/java/com/genymobile/scrcpy/audio/AudioPlaybackCapture.java)
- [scrcpy AudioDirectCapture.java](https://github.com/Genymobile/scrcpy/blob/master/server/src/main/java/com/genymobile/scrcpy/audio/AudioDirectCapture.java)
- [scrcpy Voice Call PR #5870](https://github.com/Genymobile/scrcpy/pull/5870)
- [scrcpy Alternative Audio Capture API #4380](https://github.com/Genymobile/scrcpy/issues/4380)
- [CallRecordingFix Magisk Module](https://github.com/boldbeastsoft/CallRecordingFix)
- [BCR (Basic Call Recorder)](https://github.com/chenxiaolong/BCR)
- [BoldBeast VoIP Call Recorder](https://www.boldbeast.com/android/voip_call_recorder.html)
- [Modified AudioFlinger (tee sink)](https://gist.github.com/namchuai/e782ec8006fc0bc79b774a1d2e34cab5)
- [Low Latency Mic Capture via ADB](https://dzx.fr/blog/low-latency-microphone-audio-android/)
- [Android AudioRecord.cpp (AOSP)](https://android.googlesource.com/platform/frameworks/av/+/master/media/libaudioclient/AudioRecord.cpp)
- [snd-aloop ALSA Loopback](https://www.alsa-project.org/wiki/Matrix:Module-aloop)
- [XDA VoIP Call Recording Thread](https://xdaforums.com/t/app-5-0-android-voip-call-recording-record-calls-from-whatsapp-viber-skype-etc.4067819/)
- [Frida Cheatsheet](https://awakened1712.github.io/hacking/hacking-frida/)
- [uiautomator2](https://github.com/openatx/uiautomator2)
