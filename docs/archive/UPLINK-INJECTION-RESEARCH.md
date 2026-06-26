# VoLTE Uplink Audio Injection Research

**Date:** 2026-03-29
**Device:** Cloud Mobile Stratus C7, Android 12 Go, MT6761 Helio A22, Magisk root
**Carrier:** T-Mobile/TruConnect, VoLTE forced
**Goal:** Replace phone mic audio with TTS audio so remote caller hears AI voice

---

## Table of Contents

1. [Executive Summary & Recommended Attack Order](#1-executive-summary--recommended-attack-order)
2. [Approach 1: BCP (Basic Call Player) — AudioTrack to Telephony Output](#2-approach-1-bcp-basic-call-player--audiotrack-to-telephony-output)
3. [Approach 2: Audio Policy Configuration Mod](#3-approach-2-audio-policy-configuration-mod)
4. [Approach 3: PhantomMic / Zygisk Native Hook](#4-approach-3-phantommic--zygisk-native-hook)
5. [Approach 4: MediaTek BGS / Speech Mixer](#5-approach-4-mediatek-bgs--speech-mixer)
6. [Approach 5: Kernel-Level ALSA Interception](#6-approach-5-kernel-level-alsa-interception)
7. [Approach 6: Android InCallService / Telecom API](#7-approach-6-android-incallservice--telecom-api)
8. [Approach 7: Remote Submix / Virtual Audio Device](#8-approach-7-remote-submix--virtual-audio-device)
9. [Approach 8: VoIP/SIP On-Device Replacement](#9-approach-8-voipsip-on-device-replacement)
10. [Approach 9: ADB Service Calls & Undocumented APIs](#10-approach-9-adb-service-calls--undocumented-apis)
11. [Approach 10: Speakerphone Acoustic Coupling (Fallback)](#11-approach-10-speakerphone-acoustic-coupling-fallback)
12. [Diagnostic Commands to Run First](#12-diagnostic-commands-to-run-first)

---

## 1. Executive Summary & Recommended Attack Order

### Verdict

VoLTE uplink audio injection on Android is an unsolved hard problem. Unlike circuit-switched calls (where audio flows through the modem's PCM bus and can be intercepted at /dev/ccci_aud), VoLTE audio flows through Android's AudioFlinger and the IMS stack as IP packets. This actually makes it MORE interceptable from userspace — the audio goes through standard Android audio framework APIs before being encoded and sent over IP.

### Recommended Order of Attack

| Priority | Approach | Effort | Probability | Why |
|----------|----------|--------|-------------|-----|
| **1** | **BCP (AudioTrack→Telephony TX)** | Low (flash Magisk module) | 40-60% | If the device implements AUDIO_DEVICE_OUT_TELEPHONY_TX, this is trivially easy. Flash, test, done. |
| **2** | **Audio Policy Config Mod** | Medium (edit XML, reboot) | 50-70% | Add incall_music_uplink → Telephony Tx route if missing. Makes BCP work even if it fails out-of-box. |
| **3** | **tinymix BGS/Speech mixer** | Low (tinymix commands) | 30-50% | MediaTek-specific: activate the Background Sound mixer path for the uplink during calls. |
| **4** | **Zygisk native hook (PhantomMic-style)** | High (C++ module dev) | 60-80% | Hook AudioRecord.read() in the IMS process to replace mic data. Most reliable if VoLTE uses AudioRecord. |
| **5** | **Kernel ALSA interception** | Very High (kernel module) | 70-90% | Intercept PCM data at the ALSA driver level. Nuclear option — will definitely work but requires kernel module compilation. |
| **6** | **Speakerphone coupling** | Zero | 90% (works, bad quality) | Immediate fallback: speakerphone + play TTS through STREAM_MUSIC, let physical mic pick it up. |

---

## 2. Approach 1: BCP (Basic Call Player) — AudioTrack to Telephony Output

### What It Is

[BCP](https://github.com/chenxiaolong/BCP) (Basic Call Player) by chenxiaolong (same author as BCR call recorder) is a Magisk module that plays audio files to the remote party during phone calls. It's a tech demo proving the concept works.

### How It Works (Exact Mechanism)

```kotlin
// 1. Create AudioAttributes for voice communication
val attributes = AudioAttributes.Builder()
    .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
    .build()

// 2. Find the telephony output device
val telephonyOutput = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
    .find { it.type == AudioDeviceInfo.TYPE_TELEPHONY }
    ?: throw Exception("No telephony output audio device found")

// 3. Create AudioTrack and route to telephony device
val audioTrack = AudioTrack.Builder()
    .setBufferSizeInBytes(minBufSize)
    .setAudioAttributes(attributes)
    .setAudioFormat(audioFormat)
    .build()
audioTrack.setPreferredDevice(telephonyOutput)

// 4. Write PCM data — it goes into the call uplink
audioTrack.write(buffer, size, AudioTrack.WRITE_BLOCKING)
```

### Required Permissions (Declared in AndroidManifest.xml)

- `MODIFY_PHONE_STATE` — privileged system permission, required to route audio to telephony output
- `CONTROL_INCALL_EXPERIENCE` — allows InCallService binding without being default dialer
- `FOREGROUND_SERVICE`
- `POST_NOTIFICATIONS` (Android 13+)

### How It Gets Permissions

BCP is installed as a **Magisk module** (goes into `/system/priv-app/`), which makes it a privileged system app. It also needs a **privileged permissions allowlist** XML in `/etc/permissions/` to whitelist `MODIFY_PHONE_STATE`. The Magisk module handles both.

### Key Limitation

**"It only works on devices that implement the telephony audio output device."**

Not all devices expose `AudioDeviceInfo.TYPE_TELEPHONY` as an output. Newer Google Pixel devices do (for call screening). MediaTek devices — unclear. Must test.

### Feasibility on This Device

- **Probability: 40-60%** — Unknown if MT6761 exposes TYPE_TELEPHONY output
- **Effort: Very Low** — Flash the Magisk module, test during a call
- **Blocker: If the device doesn't advertise TYPE_TELEPHONY output**, this fails immediately with "No telephony output audio device found"

### Implementation Steps

1. Download BCP release APK from https://github.com/chenxiaolong/BCP/releases
2. Flash as Magisk module: `adb push BCP-*.zip /sdcard/ && adb shell su -c 'magisk --install-module /sdcard/BCP-*.zip'`
3. Reboot
4. **Before even trying BCP**, run the diagnostic to check if TYPE_TELEPHONY exists (see Section 12)
5. If TYPE_TELEPHONY exists: open BCP, select a WAV file, place a call, remote party should hear it
6. **For our use case**: Fork BCP to accept PCM from a TCP socket instead of a file, feeding it real-time TTS output

### If TYPE_TELEPHONY Doesn't Exist

Move to Approach 2 (modify audio_policy_configuration.xml to add the device/route) or Approach 3 (hook at a different level).

---

## 3. Approach 2: Audio Policy Configuration Mod

### What It Is

Modify `/vendor/etc/audio_policy_configuration.xml` to add or fix the incall_music_uplink → Telephony Tx routing. This tells AudioPolicyManager that an incall_music output exists and routes to the telephony transmit path.

### Background: How Android Routes Incall Music

In AOSP, the audio policy configuration defines:

```xml
<!-- Output mix port for incall music -->
<mixPort name="incall_music_uplink" role="source"
         flags="AUDIO_OUTPUT_FLAG_DIRECT|AUDIO_OUTPUT_FLAG_INCALL_MUSIC">
    <profile name="" format="AUDIO_FORMAT_PCM_16_BIT"
             samplingRates="8000,16000,48000"
             channelMasks="AUDIO_CHANNEL_OUT_STEREO"/>
</mixPort>

<!-- Telephony transmit device port -->
<devicePort tagName="Telephony Tx" type="AUDIO_DEVICE_OUT_TELEPHONY_TX" role="sink"/>

<!-- Route connecting them -->
<route type="mix" sink="Telephony Tx"
       sources="voice_tx,incall_music_uplink"/>
```

This is the standard AOSP pattern. Many MediaTek devices include these definitions, but the MT6761 may not — especially on a budget Go Edition phone.

### What To Check First

Pull the current config from the phone:
```bash
adb shell su -c 'cat /vendor/etc/audio_policy_configuration.xml' > phone_audio_policy.xml
```

Search for:
- `incall_music` — Does the mixPort exist?
- `TELEPHONY_TX` or `Telephony Tx` — Does the device port exist?
- Any route with `telephony` as a sink

### What To Add If Missing

If the mixPort and devicePort are absent, add them. Create a Magisk module:

```
module_dir/
├── module.prop
├── system/
│   └── vendor/
│       └── etc/
│           └── audio_policy_configuration.xml  (modified copy)
```

The modified XML adds the three sections above (mixPort, devicePort, route).

### Feasibility

- **Probability: 50-70%** — If the audio HAL actually implements the TELEPHONY_TX output stream, adding the config will enable it. If the HAL doesn't implement it (no code to handle that output), the config alone won't help.
- **Effort: Medium** — Pull XML, edit, create Magisk module, reboot, test
- **Blocker: The HAL must implement the incall_music output stream.** MediaTek's proprietary audio HAL may or may not.

### Implementation Steps

1. Pull current audio policy XML (command in Section 12)
2. Check if `incall_music_uplink` mixPort exists
3. Check if `Telephony Tx` devicePort exists
4. If missing: add them, create Magisk module overlay
5. Reboot, verify `dumpsys audio` shows the new device
6. Test BCP or custom AudioTrack app

---

## 4. Approach 3: PhantomMic / Zygisk Native Hook

### What It Is

Use LSPosed/Zygisk to hook `AudioRecord.read()` at the native level inside the IMS process, replacing the mic audio buffer with our TTS audio.

### PhantomMic Project

[PhantomMic](https://github.com/Mino260806/PhantomMic) is an LSPosed module that does exactly this — hooks AudioRecord.cpp native code to replace mic input with audio from a file. It works for VoIP apps (WhatsApp, Telegram, Discord).

**Critical Limitation:** XDA forum users confirm "Hooks AudioRecord.cpp — which VoIP apps use, but regular phone calls don't." This means it works for VoIP-based calls but NOT for the native telephony dialer.

### Why This Might Still Work for VoLTE

Here's the key insight: **VoLTE IS a VoIP call.** Unlike circuit-switched calls where the modem handles audio directly (bypassing AudioFlinger), VoLTE calls go through the IMS stack which IS a VoIP application running in the `com.android.phone` process. The IMS stack uses AudioRecord to capture mic audio and sends it as RTP packets over the LTE data network.

So the question is: **Does the IMS stack on this MT6761 device use AudioRecord for mic capture?**

If yes → PhantomMic approach works (hook AudioRecord in the IMS/phone process)
If no (modem handles audio internally even for VoLTE) → This approach fails

### Evidence From Our Testing

From the session notes: "MIC AudioRecord returns silence during VoLTE calls (IMS owns the mic)" — This tells us SOMETHING in the IMS stack has opened AudioRecord for the mic. Our test app can't get mic data because the IMS process already has exclusive access. This is actually GOOD news — it means the IMS process IS using AudioRecord, which means hooking AudioRecord.read() in that process would intercept the mic data.

### Custom Zygisk Module Architecture

Rather than using PhantomMic (which reads from files), build a custom Zygisk module:

```
Architecture:
┌─────────────────────────────────────────┐
│ com.android.phone (IMS process)         │
│                                         │
│  IMS Stack → AudioRecord.read() ──┐    │
│                                    │    │
│  Zygisk Module:                    ▼    │
│  ┌──────────────────────────────────┐   │
│  │ Hook: AudioRecord::read()        │   │
│  │ 1. Check if audio source = MIC   │   │
│  │ 2. Read from shared memory/pipe  │   │
│  │    instead of real mic           │   │
│  │ 3. Return TTS PCM data           │   │
│  └──────────────────────────────────┘   │
│                                         │
└─────────────────────────────────────────┘
         ▲
         │ shared memory / unix socket
         │
┌─────────────────────────────────────────┐
│ TTS Feeder Process                      │
│ - Receives TTS PCM from server via TCP  │
│ - Writes to shared memory/pipe          │
└─────────────────────────────────────────┘
```

### Implementation Outline

```cpp
// Zygisk module: hook AudioRecord::read in libaudioclient.so
#include <dlfcn.h>

// Original function pointer
static ssize_t (*original_read)(void* thiz, void* buffer,
                                 size_t size, bool blocking) = nullptr;

// Hook function
ssize_t hooked_read(void* thiz, void* buffer, size_t size, bool blocking) {
    // Check if this is a MIC source AudioRecord
    // If yes, read from our shared buffer instead
    int bytes_read = read_from_tts_pipe(buffer, size);
    if (bytes_read > 0) {
        return bytes_read;
    }
    // Fallback to original
    return original_read(thiz, buffer, size, blocking);
}

// In module init:
void onModuleLoaded() {
    void* handle = dlopen("libaudioclient.so", RTLD_NOW);
    // Find AudioRecord::read symbol and hook via PLT/inline hooking
    // Use frameworks like xhook, bhook, or shadowhook
}
```

### Feasibility

- **Probability: 60-80%** — If VoLTE audio goes through AudioRecord (evidence suggests yes), this will work
- **Effort: HIGH** — Requires C++ Zygisk module development, NDK toolchain, testing
- **Blocker: Must target correct process** (`com.android.phone` or the IMS process) and correct AudioRecord instance

### Existing Tools

- [PhantomMic](https://github.com/Mino260806/PhantomMic) — Reference implementation (LSPosed, file-based)
- [Zygisk-Loader](https://github.com/HanSoBored/Zygisk-Loader) — Generic .so injection framework
- [ReZygisk](https://github.com/PerformanC/ReZygisk) — Standalone Zygisk implementation
- [shadowhook](https://github.com/nickelyang/shadowhook) — Android inline hooking library
- [xhook](https://github.com/nickelyang/xhook) — PLT hooking library
- [bhook](https://github.com/nickelyang/bhook) — ByteDance's hooking library

---

## 5. Approach 4: MediaTek BGS / Speech Mixer

### What It Is

MediaTek audio HALs have an internal "BGS" (Background Sound) mixer that can mix audio into the speech uplink path. This is used for features like playing hold music or tones into the call. If we can activate this mixer from userspace, we can inject audio.

### MediaTek Audio Architecture

The MT6761 audio HAL (in `/vendor/lib/hw/audio.primary.mt6761.so`) contains proprietary speech handling classes:

- `SpeechDriverNormal` — Main speech driver for VoLTE
- `SpeechDriverOpenDSP` — DSP-accelerated speech processing
- `SpeechPcmMixerTelephonyTx` — PCM mixer for telephony transmit path
- `SpeechPcmMixerBGSPlayer` — Background sound player that mixes into speech

These are controlled via AudioSystem parameters and tinymix controls.

### Tinymix Controls to Investigate

From the session notes, we already have tinymix on the device. Key controls:

```bash
# Check all mixer controls
adb shell su -c '/data/local/tmp/tinymix'

# Look for BGS-related controls:
# - Speech_BGS_Switch or similar
# - Speech_Mixer_Enable
# - Telephony_Tx_Mixer or similar

# Known working controls:
adb shell su -c '/data/local/tmp/tinymix "Speech_Mic_Mute" 1'  # Mute real mic
adb shell su -c '/data/local/tmp/tinymix "USB_Voice_UL_Select" usb'  # Route UL from USB
```

### AudioSystem Parameters

MediaTek HALs respond to custom parameters set via `AudioSystem.setParameters()`:

```bash
# From root shell, try:
adb shell su -c 'service call audio 22 s16 "SET_BGS_ON=1"'
adb shell su -c 'service call audio 22 s16 "MTK_AUDIO_SPH_BGS_ON=1"'
```

(The parameter names are speculative — would need to reverse-engineer the HAL binary)

### Reverse Engineering Approach

```bash
# Pull the audio HAL library
adb shell su -c 'cp /vendor/lib/hw/audio.primary.mt6761.so /data/local/tmp/'
adb pull /data/local/tmp/audio.primary.mt6761.so

# Search for BGS/speech strings
strings audio.primary.mt6761.so | grep -i -E "bgs|background|speech|mixer|uplink"
```

### Feasibility

- **Probability: 30-50%** — MediaTek's BGS mixer exists but may only be activatable from within the HAL, not from external processes
- **Effort: Medium** — tinymix commands are easy to try; reverse engineering the HAL is harder
- **Blocker: The BGS mixer may not be exposed via tinymix controls or AudioSystem parameters on VoLTE calls (only on CS calls)**

---

## 6. Approach 5: Kernel-Level ALSA Interception

### What It Is

Build a kernel module that intercepts PCM data at the ALSA SoC (ASoC) driver level, replacing mic capture buffers with our audio before they reach the audio HAL.

### Linux snd_aloop Module

The standard Linux kernel includes `snd-aloop`, a virtual ALSA loopback device. Any audio written to one side appears as input on the other. However, Android's audio HAL uses hardcoded PCM device numbers — simply adding a loopback device won't automatically redirect the HAL's mic input.

### Custom Kernel Module Approach

A more targeted approach: hook the specific MediaTek ASoC capture PCM operations to intercept the mic data:

```c
// Kernel module to intercept MT6761 audio capture
#include <linux/module.h>
#include <sound/soc.h>
#include <sound/pcm.h>

// Hook the copy_user callback of the capture PCM substream
// that the audio HAL opens for the microphone

static int (*original_copy)(struct snd_pcm_substream *substream,
                            int channel, snd_pcm_uframes_t pos,
                            void __user *buf, snd_pcm_uframes_t count);

static int hooked_copy(struct snd_pcm_substream *substream,
                       int channel, snd_pcm_uframes_t pos,
                       void __user *buf, snd_pcm_uframes_t count) {
    // Replace buf with our TTS audio from a char device or shared memory
    if (injection_active && tts_buffer_available()) {
        copy_to_user(buf, tts_buffer + pos, frames_to_bytes(count));
        return 0;
    }
    return original_copy(substream, channel, pos, buf, count);
}
```

### MT6761 ALSA Device Layout

From the kernel source (github.com/deadman96385/android_kernel_zte_mt6761):

```
Card 0: mt6765-snd-card
  Device 0: MultiMedia1 (playback/capture)
  Device 1: MultiMedia2 (deep buffer)
  Device 2: Voice_MD1 (modem voice)
  Device 3: ...
  ...
```

The key target is whichever PCM device carries mic data to the IMS stack during VoLTE calls.

### Feasibility

- **Probability: 70-90%** — Kernel modules can intercept anything. The kernel source for MT6761 is available.
- **Effort: VERY HIGH** — Requires cross-compiling a kernel module for the exact kernel version on the device, dealing with kernel symbol verification, SELinux, etc.
- **Blocker: Kernel version must match exactly. May need to recompile the entire kernel.**

### Steps

1. Get exact kernel version: `adb shell uname -r`
2. Find matching kernel source (android_kernel_zte_mt6761 or similar)
3. Set up cross-compilation environment (aarch64-linux-android toolchain)
4. Write the interception module
5. Load via `insmod` as root (may need to disable module signature verification)

---

## 7. Approach 6: Android InCallService / Telecom API

### What It Is

Register as an InCallService (like a dialer replacement) to get call audio control. The Android Telecom framework gives InCallService implementations access to call state, audio routing, and muting.

### What InCallService Can Do

- Detect call state changes (ringing, active, disconnected)
- Mute/unmute microphone: `setMuted(true/false)`
- Change audio route: `setAudioRoute(ROUTE_SPEAKER/ROUTE_EARPIECE/ROUTE_BLUETOOTH)`
- Get call audio state: `getCallAudioState()`

### What InCallService CANNOT Do

- **Inject audio into the uplink** — No API for this
- **Replace microphone input** — No API for this
- **Access raw audio streams** — InCallService has no audio data access

### How BCP Uses InCallService

BCP registers as an InCallService purely for **call detection** (knowing when a call is active). The actual audio injection is done separately via AudioTrack → TYPE_TELEPHONY.

### Feasibility

- **Probability: 0% for audio injection** — InCallService provides no audio data access
- **Useful for: Call state detection** (when to start/stop feeding audio)
- **Verdict: Use as a helper, not a solution**

### ConnectionService Alternative

Android's `ConnectionService` API allows implementing a VoIP calling service that integrates with the native dialer. An app implementing ConnectionService has full control over call audio via `AudioManager.setMode(MODE_IN_COMMUNICATION)` and standard AudioRecord/AudioTrack. However:
- It's for VoIP calls initiated BY the app, not for intercepting carrier calls
- Cannot hijack an existing VoLTE call's audio

---

## 8. Approach 7: Remote Submix / Virtual Audio Device

### What It Is

Android's `remote_submix` audio module creates a virtual audio device where app playback is redirected and can be captured by another app. The idea: redirect mic input to come from this virtual device.

### Why It Doesn't Work for This Use Case

`remote_submix` is designed for **output capture** (capturing what apps play), not **input injection** (feeding data into what appears as mic input). It's the reverse of what we need.

### Could We Hack It?

Theoretically, modifying the audio HAL to create a custom virtual input device that reads from a pipe/socket:
- Create a custom audio HAL module (like `audio.usb` but virtual)
- Register it as a mic input source
- Have the IMS stack use it instead of the real mic

This is effectively the same as Approach 2 (audio policy mod) combined with writing a custom audio HAL — massive effort for uncertain gain.

### Feasibility

- **Probability: 20%** — Would require custom audio HAL development
- **Effort: VERY HIGH**
- **Verdict: Not worth pursuing**

---

## 9. Approach 8: VoIP/SIP On-Device Replacement

### What It Is

Instead of using the carrier's VoLTE for calls, install a SIP client on the phone that handles calls through standard Android VoIP APIs. The SIP client would use AudioRecord/AudioTrack through the normal media stack, making audio interception trivial.

### Options

1. **Linphone** — Open-source SIP client
2. **Obi200 + Google Voice** — Hardware ATA + free calling
3. **IMSDroid** — Open-source IMS client (partially implements VoLTE profile)
4. **SipDroid** — Free SIP client

### The Problem

We need to handle INCOMING calls to the phone's actual number. A SIP client would give us a different number. To keep the same number, we'd need:
- SIP trunking service that forwards the carrier number
- Or: Use the phone purely as an audio bridge (carrier handles signaling, SIP handles audio)

### Carrier IMS Registration

Could we register a custom SIP client with T-Mobile's IMS? This is blocked by:
- **Carrier Privileges**: T-Mobile locks IMS registration to their own IMS stack
- **ARA-M on SIM**: SIM card has access rules restricting which apps can use IMS
- **CoIMS** can override carrier config but still can't register a third-party SIP client with the carrier's P-CSCF

### Feasibility

- **Probability: 10% for same-number calls** — Can't easily register custom SIP with carrier IMS
- **Probability: 80% for different-number calls** — SIP with any VoIP provider works easily, but defeats the purpose of using this phone's number
- **Verdict: Not practical unless we're OK with a different phone number**

---

## 10. Approach 9: ADB Service Calls & Undocumented APIs

### What It Is

Use `adb shell service call` to invoke internal AudioService/AudioSystem methods that may enable incall music playback.

### IAudioService Interface

Audio service methods can be called by index. The interface changes between Android versions. For Android 12:

```bash
# The 'service call audio' command invokes IAudioService methods by index
# Must find the correct index for the target method in Android 12

# Example: Set master mute
adb shell service call audio 8 i32 1

# Set stream volume (index varies by Android version)
adb shell service call audio 4 i32 0 i32 15 i32 0

# The key method we'd want is something like:
# openOutput() or getDevices() to check for telephony output
```

### AudioManager Shell Commands

```bash
# Android 12 has `cmd audio` commands:
adb shell cmd audio help
adb shell cmd audio list-microphones
adb shell cmd audio get-mode
```

### AudioSystem.setParameters

Some useful parameters (rootable):

```bash
# Via service call (method index for setParameters varies):
adb shell su -c 'service call audio 22 s16 "routing=32768"'
# 32768 = AUDIO_DEVICE_OUT_TELEPHONY_TX (0x8000)
```

### Feasibility

- **Probability: 15%** — Undocumented APIs are fragile and device-specific
- **Effort: Medium** — Lots of trial and error
- **Verdict: Worth trying the diagnostic commands but not a reliable strategy**

---

## 11. Approach 10: Speakerphone Acoustic Coupling (Fallback)

### What It Is

The simplest possible approach:
1. Put the call on speakerphone
2. Mute the real mic (via AudioSystem.muteMicrophone or tinymix)
3. Play TTS audio through STREAM_MUSIC on the phone's speaker
4. The phone's own mic picks up the speaker output and feeds it into the call

### Implementation

```bash
# During active call:
# 1. Enable speakerphone
adb shell input keyevent 227  # KEYCODE_CALL (to bring up in-call UI)
# Or use service call to toggle speaker

# 2. Mute mic to eliminate background noise
adb shell su -c '/data/local/tmp/tinymix "Speech_Mic_Mute" 1'

# 3. Play TTS audio file
adb shell am start -a android.intent.action.VIEW -d file:///data/local/tmp/tts_output.wav -t audio/wav
```

### Problems

- Audio quality is terrible (speaker → mic acoustic path adds reverb, noise, distortion)
- Echo from the remote party's voice playing on speaker, picked up by mic
- Volume/gain calibration is finicky
- Latency from the acoustic round-trip

### When To Use

This is the **last resort fallback**. If nothing else works, this at least proves the concept end-to-end while we work on better approaches.

### Feasibility

- **Probability: 90%** — Physically guaranteed to work (sound travels through air)
- **Quality: POOR** — Acoustic coupling adds significant degradation
- **Effort: Zero** — Can test immediately

---

## 12. Diagnostic Commands to Run First

Before attempting any approach, run these commands to understand the device's audio topology:

### Check for Telephony Output Device

```bash
# Method 1: dumpsys audio (look for TYPE_TELEPHONY in output devices)
adb shell su -c 'dumpsys audio' | grep -A5 -i "telephony"

# Method 2: Check audio policy config for telephony_tx
adb shell su -c 'cat /vendor/etc/audio_policy_configuration.xml' | grep -i -E "telephony|incall_music"

# Method 3: Quick Java one-liner via app_process
adb shell su -c 'app_process / android.media.AudioManager 2>&1' | grep -i telephony
```

### Pull Audio Policy Configuration

```bash
adb shell su -c 'cat /vendor/etc/audio_policy_configuration.xml' > /tmp/phone_audio_policy.xml
adb shell su -c 'cat /vendor/etc/audio_policy_engine_configuration.xml' > /tmp/phone_audio_engine.xml
```

### List All Mixer Controls

```bash
adb shell su -c '/data/local/tmp/tinymix' > /tmp/phone_tinymix_all.txt
# Look for anything with Speech, BGS, Background, Uplink, Voice, Telephony
grep -i -E "speech|bgs|background|uplink|voice|telephony|usb_voice|mixer" /tmp/phone_tinymix_all.txt
```

### Check Audio HAL for BGS Support

```bash
# Pull and inspect the audio HAL binary
adb shell su -c 'cp /vendor/lib/hw/audio.primary.mt6761.so /data/local/tmp/'
adb pull /data/local/tmp/audio.primary.mt6761.so /tmp/
strings /tmp/audio.primary.mt6761.so | grep -i -E "bgs|background|speech|mixer|uplink|incall"
```

### Check IMS Process Audio Usage

```bash
# During an active VoLTE call, check what audio streams are open
adb shell su -c 'dumpsys audio' | grep -A20 "AudioRecord"
adb shell su -c 'dumpsys media.audio_flinger' | grep -A10 "record"

# Check which process has the mic
adb shell su -c 'dumpsys audio' | grep -B5 -A5 "com.android.phone"
```

### List PCM Devices

```bash
adb shell su -c '/data/local/tmp/tinypcminfo -D 0'
# List all cards
adb shell su -c 'cat /proc/asound/cards'
adb shell su -c 'cat /proc/asound/pcm'
```

### Check Audio Mode During Call

```bash
# During active VoLTE call:
adb shell su -c 'dumpsys audio' | grep -i "mode"
# Should show MODE_IN_CALL (3) or MODE_IN_COMMUNICATION (3)
```

---

## Key Architectural Insight

**VoLTE audio flow on Android (unlike CS calls):**

```
                    ┌─ AudioFlinger ────────────────────┐
                    │                                    │
Mic Hardware ──►    │  AudioRecord (capture)             │
  PCM data          │     ↓                              │
                    │  AudioFlinger mixer                 │
                    │     ↓                              │
                    │  IMS Stack (com.android.phone)     │ ──► RTP packets ──► LTE network
                    │     ↑                              │
                    │  AudioTrack (playback)              │
                    │     ↑                              │
Speaker Hardware ◄──│  AudioFlinger mixer                 │
                    └────────────────────────────────────┘
```

Unlike CS calls (where the modem's DSP handles audio directly via CCCI), VoLTE calls route mic audio through the Android audio framework. This means:

1. **AudioRecord.read()** in the IMS process returns real mic PCM data
2. **AudioFlinger** is the routing hub
3. **There IS a userspace interception point** — either at AudioRecord level (Approach 3) or AudioFlinger level (Approach 1/2)

This is fundamentally different from CS calls and is WHY audio injection is possible on VoLTE.

---

## Sources

- [BCP - Basic Call Player (GitHub)](https://github.com/chenxiaolong/BCP)
- [BCR - Basic Call Recorder (GitHub)](https://github.com/chenxiaolong/BCR)
- [PhantomMic - LSPosed Module (GitHub)](https://github.com/Mino260806/PhantomMic)
- [PhantomMic XDA Thread](https://xdaforums.com/t/mod-xposed-phantom-mic-simulate-microphone-input-from-audio-file.4682767/)
- [Zygisk-Loader (GitHub)](https://github.com/HanSoBored/Zygisk-Loader)
- [Android Audio Architecture Overview](https://www.einfochips.com/blog/android-audio-architecture-overview/)
- [Android Audio Policy Configuration (AOSP)](https://source.android.com/docs/core/audio/implement-policy)
- [AOSP audio_policy_configuration.xml](https://android.googlesource.com/platform/frameworks/av/+/dc46286/services/audiopolicy/config/audio_policy_configuration.xml)
- [MediaTek MT6761 Kernel Source](https://github.com/deadman96385/android_kernel_zte_mt6761)
- [MediaTek MT6761 Audio SoC Drivers](https://github.com/deadman96385/android_kernel_zte_mt6761/tree/master/sound/soc/mediatek/mt6765)
- [MediaTek Audio DSP Vulnerabilities (Checkpoint Research)](https://research.checkpoint.com/2021/looking-for-vulnerabilities-in-mediatek-audio-dsp/)
- [MediaTek Proprietary Audio HAL](https://github.com/iykex/vendor_mediatek_proprietary_hardware)
- [Begonia (MT Helio G90T) Audio Config with incall_music](https://github.com/NusantaraROM-Devices/device_redmi_begonia/blob/eleven/configs/audio/audio_policy_configuration.xml)
- [CoIMS Wiki - Carrier Privilege Override](https://github.com/herlesupreeth/CoIMS_Wiki)
- [VoLTE/VoWiFi Research (worthdoingbadly.com)](https://worthdoingbadly.com/vowifi/)
- [Android Privileged Permission Allowlist](https://source.android.com/docs/core/permissions/perms-allowlist)
- [App Systemizer Magisk Module](https://magiskzip.gitlab.io/post/appsystemizer/)
- [Magisk OverlayFS Module](https://github.com/Magisk-Modules-Alt-Repo/magisk_overlayfs)
- [Zygisk Official Site](https://zygisk.com/)
- [LSPosed Native Hook Documentation](https://github.com/LSPosed/LSPosed/wiki/Native-Hook)
- [Android AudioFlinger Source](https://android.googlesource.com/platform/frameworks/av/+/master/media/libaudioclient/AudioRecord.cpp)
- [Android InCallService API](https://developer.android.com/reference/android/telecom/InCallService)
- [Android AudioDeviceInfo API](https://developer.android.com/reference/android/media/AudioDeviceInfo)
- [snd-aloop ALSA Loopback Module](https://www.alsa-project.org/wiki/Matrix:Module-aloop)
- [Android IMS Implementation (AOSP)](https://source.android.com/docs/core/connect/ims)
- [OSMOcom VoLTE IMS Android Carrier Privileges](https://projects.osmocom.org/projects/cellular-infrastructure/wiki/VoLTE_IMS_Android_Carrier_Privileges)
- [M.A.O Magisk Audio Policy Overlay](https://github.com/Nicklas373/M.A.O-MAGISK-/blob/master/system/vendor/etc/audio_policy_configuration.xml)
- [Audio Debugging (AOSP)](https://source.android.com/docs/core/audio/debugging)
