# WhatsApp Audio Hook Resilience Research

**Date:** 2026-03-31
**Context:** Hooking `AudioTrack::write()` and `AudioRecord::obtainBuffer()` in `libaudioclient.so` via Frida/LSPosed inside WhatsApp's process on rooted Android. This document covers long-term resilience against WhatsApp updates, Android OS updates, and API changes.

**Companion docs:**
- [WHATSAPP-AUDIO-BRIDGE-RESEARCH.md](WHATSAPP-AUDIO-BRIDGE-RESEARCH.md) -- hook architecture and approaches
- [PERSISTENT-FRIDA-HOOKS-RESEARCH.md](PERSISTENT-FRIDA-HOOKS-RESEARCH.md) -- persistence mechanisms (ZygiskFrida, LSPosed, etc.)

---

## Table of Contents

1. [System Library Stability](#1-system-library-stability)
2. [WhatsApp Update Impact](#2-whatsapp-update-impact)
3. [AAudio vs AudioRecord](#3-aaudio-vs-audiorecord)
4. [Android OS Update Impact](#4-android-os-update-impact)
5. [Defensive Hooking Strategies](#5-defensive-hooking-strategies)
6. [Pinning WhatsApp Version](#6-pinning-whatsapp-version)
7. [Monitoring and Alerting](#7-monitoring-and-alerting)

---

## 1. System Library Stability

### libaudioclient.so Is a Platform Library, Not NDK

**Critical fact:** `libaudioclient.so` is a platform-internal library, NOT part of the stable NDK. Android's NDK stability guarantees ("forever" for public C APIs) do NOT apply to it. Google is free to change function signatures, rename symbols, restructure the library, or even split it into multiple libraries between any two Android releases.

However, in practice, the symbols we care about have been remarkably stable across Android 10-15.

### AudioTrack::write() Symbol Stability

The `write()` method has had the **same signature since at least Android 5** and remains unchanged through Android 15:

```cpp
ssize_t AudioTrack::write(const void* buffer, size_t size, bool blocking = true);
```

Mangled C++ symbol names (arm64):
```
_ZN7android10AudioTrack5writeEPKvmb   // size_t is 'unsigned long' on arm64 -> 'm'
_ZN7android10AudioTrack5writeEPKvjb   // size_t is 'unsigned int' on arm32 -> 'j'
```

**Verdict: STABLE.** The `write()` signature has not changed across Android 10-15. The only variation is the `size_t` mangling between 32-bit and 64-bit ABIs, which is a compile-time constant, not a version difference.

### AudioRecord::obtainBuffer() Symbol Stability

Two overloads exist. The **private** overload (the one PhantomMic hooks) has been stable:

```cpp
// This signature is identical across Android 10, 11, 12, 13, 14, 15:
status_t AudioRecord::obtainBuffer(
    Buffer* audioBuffer,
    const struct timespec *requested,
    struct timespec *elapsed = NULL,
    size_t *nonContig = NULL
);
```

Mangled symbol names:
```
_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm  // arm64 (Android 10+)
_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj  // arm32 (Android 10+)
```

The `Pm` vs `Pj` suffix reflects `size_t*` on 64-bit vs 32-bit. On Android <= 9, the `Pj` (unsigned int) variant was used even on 64-bit.

**Verdict: STABLE.** The function signature has not changed across Android 10-15.

### THE CRITICAL BREAK: Buffer Struct Layout Changed in Android 13

While the `obtainBuffer()` function signature is stable, the **Buffer struct it operates on** has changed. This is the biggest resilience risk.

**Android 10, 11, 12 (API 29-32) -- All fields PUBLIC:**
```cpp
class Buffer {
public:
    size_t  frameCount;  // offset 0
    size_t  size;        // offset 8  (arm64)
    union {
        void*    raw;    // offset 16 (arm64)
        int16_t* i16;
        int8_t*  i8;
    };
    uint32_t sequence;   // offset 24 (arm64)
};
```

**Android 13, 14, 15 (API 33+) -- `size` and `raw` are now PRIVATE:**
```cpp
class Buffer {
    friend AudioRecord;
public:
    size_t size() const { return mSize; }        // getter method
    size_t getFrameCount() const { return frameCount; }
    uint8_t* data() const { return ui8; }         // getter method
    size_t frameCount;   // offset 0  -- still public
private:
    size_t  mSize;       // offset 8  -- was 'size', now 'mSize'
    union {
        void*    raw;    // offset 16 -- now private
        int16_t* i16;
        uint8_t* ui8;    // was int8_t* i8
    };
    uint32_t sequence;   // offset 24
};
```

The commit that changed this was **`0307927` "Consolidate libaudioclient buffers p1"** by Atneya Nair, landed between Android 12 and Android 13.

**Impact on hooks:** The in-memory layout is actually identical -- `frameCount` is at offset 0, `mSize`/`size` is at offset 8, `raw` is at offset 16. The change is in C++ access control (public vs private), not in binary layout. So **offset-based hooking still works the same way on all versions.** The PhantomMic approach of reading `*(size_t*)(v1 + sizeof(size_t))` for size and `*(char**)(v1 + sizeof(size_t) * 2)` for raw works on Android 10-15.

**However:** If Google ever reorders these fields or adds new ones, hooks break. The `uint8_t*` rename from `int8_t*` in the union is ABI-compatible (same pointer size).

### Library Name Change: libmedia.so vs libaudioclient.so

| Android Version | Library Name |
|----------------|-------------|
| Android 7 (API 24-25) | `libmedia.so` |
| Android 8+ (API 26+) | `libaudioclient.so` |

Code must check both:
```javascript
var mod = Process.findModuleByName('libaudioclient.so');
if (!mod) mod = Process.findModuleByName('libmedia.so');
```

### AIDL Migration (Android 14+)

Android 14 migrated the Audio HAL from HIDL to Stable AIDL. The `IAudioFlingerService.aidl` now lives in `libaudioclient/aidl/`. However, this change is below our hook point -- the `AudioTrack::write()` and `AudioRecord::obtainBuffer()` functions in `libaudioclient.so` remain the client-side entry points regardless of whether the backend uses HIDL or AIDL. No impact on our hooks.

### Summary: Symbol Stability Across Android 10-15

| Symbol | Android 10 | 11 | 12 | 13 | 14 | 15 |
|--------|-----------|----|----|----|----|-----|
| `AudioTrack::write()` | Same | Same | Same | Same | Same | Same |
| `obtainBuffer()` (private) | Same | Same | Same | Same | Same | Same |
| Buffer struct binary layout | Same | Same | Same | Same | Same | Same |
| Buffer struct C++ API | public | public | public | **private** | private | private |
| Library name | libaudioclient.so | Same | Same | Same | Same | Same |

---

## 2. WhatsApp Update Impact

### Does a Play Store Update Restart WhatsApp?

**YES.** When the Play Store updates an app:
1. The app process is killed
2. The new APK is installed (replacing the old one)
3. The app is NOT automatically restarted -- the user must re-open it

**Impact on Frida attach-mode:** The Frida session is lost when the process is killed. Must reattach to the new process.

**Impact on ZygiskFrida / LSPosed:** No impact. These hook at Zygote fork time, so the next WhatsApp launch automatically gets hooked regardless of which APK version is installed.

### Can We Disable Auto-Updates for WhatsApp?

Three methods, from least to most aggressive:

**Method 1: Play Store Per-App Setting (weakest)**
- Open WhatsApp in Play Store -> three-dot menu -> uncheck "Enable auto update"
- Problem: Play Store can still update during "update all" operations, and the setting sometimes resets

**Method 2: Zygisk Detach (recommended for rooted)**
- [j-hc/zygisk-detach](https://github.com/j-hc/zygisk-detach) -- Magisk module that hooks the Play Store's binder IPC to make specific apps invisible to the update system
- Works by intercepting the `getPackageVersionCodes()` call from Play Store and filtering out detached apps
- Changes apply immediately, no reboot needed
- **Warning:** WhatsApp may register as "unofficial" and trigger bans in rare cases (see [issue #62](https://github.com/j-hc/zygisk-detach/issues/62))

**Method 3: Re-sign APK with Custom Key (strongest)**
- Re-sign the WhatsApp APK with your own keystore
- Play Store cannot update an app whose signature doesn't match
- **Major drawback:** Breaks WhatsApp Web pairing, Google Drive backups, and potentially triggers WhatsApp's unofficial app detection

### Does WhatsApp Change Its Audio Implementation Between Versions?

WhatsApp uses PJSIP (open-source SIP library) inside `libwhatsapp.so` for VoIP. The audio path through Android's framework is:

```
WhatsApp native code (PJSIP in libwhatsapp.so)
  -> OpenSL ES / Oboe / AAudio (native audio API)
    -> libaudioclient.so (AudioTrack/AudioRecord)
      -> AudioFlinger (system service)
        -> Audio HAL -> Hardware
```

**We hook at the libaudioclient.so level**, which is below WhatsApp's code and below the native audio API layer. WhatsApp could switch between OpenSL ES, Oboe, and AAudio without affecting our hooks, because all three paths converge to `libaudioclient.so` in non-MMAP mode (see Section 3).

WhatsApp's `libwhatsapp.so` is rebuilt with every version, but we never hook into it. Our hooks target system libraries that WhatsApp loads but does not control.

**Known WhatsApp audio characteristics:**
- Uses `AudioAttributes.USAGE_VOICE_COMMUNICATION` (2)
- Uses `MediaRecorder.AudioSource.VOICE_COMMUNICATION` (7)
- Opus codec at 8kHz and 16kHz
- Hardware AEC enabled by default
- PJSIP handles all encoding/decoding in native code

### Risk from WhatsApp Internal Changes

| Change WhatsApp Could Make | Does It Break Our Hooks? |
|---------------------------|------------------------|
| Update PJSIP version | No |
| Switch from OpenSL ES to AAudio | Maybe -- see Section 3 |
| Change Opus codec parameters | No |
| Change sample rate (e.g., 16kHz -> 48kHz) | No (hooks see raw PCM at whatever rate) |
| Enable E2E audio encryption | No (we hook pre-encryption PCM) |
| Add root/hook detection | Possible -- see anti-tamper notes |
| Switch to a custom audio path | Very unlikely, but would break hooks |

---

## 3. AAudio vs AudioRecord

### The Two Audio Paths in Android

Android has two fundamentally different paths for app audio:

**Legacy Path (AudioTrack/AudioRecord via AudioFlinger):**
```
App -> AudioTrack::write() -> AudioFlinger (shared memory) -> Audio HAL
App <- AudioRecord::obtainBuffer() <- AudioFlinger <- Audio HAL
```

**MMAP Path (AAudio Exclusive Mode):**
```
App -> shared memory-mapped buffer -> ALSA driver (direct)
App <- shared memory-mapped buffer <- ALSA driver (direct)
```

The MMAP path **bypasses AudioFlinger entirely** and writes/reads directly to/from a memory-mapped buffer shared with the ALSA kernel driver.

### Which Path Does WhatsApp Use?

WhatsApp uses PJSIP, which uses Oboe (Google's C++ audio library). Oboe's path selection:
- Android 8.1+ (API 27+): Tries AAudio first, falls back to OpenSL ES
- AAudio tries MMAP first (if supported), falls back to Legacy

The critical question: **Is MMAP mode active on the target device?**

MMAP requires:
1. Device audio HAL must implement `AUDIO_OUTPUT_FLAG_MMAP_NOIRQ`
2. System property `aaudio.mmap_policy` must be `2` (AUTO) or `3` (ALWAYS)
3. The device must support AAudio MMAP (most budget phones do NOT)

**On our Cloud Mobile Stratus C7 (MT6761):** MMAP is almost certainly NOT supported. This is a budget MediaTek Go Edition device. MMAP support is typically found only on flagship devices (Pixel, Samsung Galaxy S series).

Check on device:
```bash
adb shell getprop aaudio.mmap_policy
# Empty or 1 (NEVER) = no MMAP
# 2 (AUTO) or 3 (ALWAYS) = MMAP possible
```

### AAudio Legacy Mode Uses AudioTrack/AudioRecord Internally

This is confirmed by AOSP source code. In `AudioStreamRecord.cpp` (the AAudio legacy implementation):

```cpp
// From frameworks/av/media/libaaudio/src/legacy/AudioStreamRecord.cpp
mAudioRecord = new AudioRecord(attributionSource);
mAudioRecord->set(
    AUDIO_SOURCE_DEFAULT,
    getSampleRate(),
    requestedInternalFormat,
    channelMask,
    frameCount,
    callback,
    notificationFrames,
    false, // threadCanCallJava
    sessionId,
    streamTransferType,
    flags,
    ...
);
```

And `AudioStreamTrack.cpp` for playback:
```cpp
mAudioTrack = new AudioTrack();
mAudioTrack->set(...);
```

**Confirmed: AAudio Legacy mode creates AudioRecord/AudioTrack objects internally, which go through `libaudioclient.so`.** Our hooks on `AudioTrack::write()` and `AudioRecord::obtainBuffer()` will catch AAudio traffic in Legacy mode.

### If WhatsApp Switches to AAudio MMAP Mode

If WhatsApp ever runs on a device with MMAP support and AAudio successfully opens an MMAP stream, the audio **bypasses libaudioclient.so entirely**. Our hooks would see nothing.

**Hooking AAudio functions directly (defense against MMAP):**

AAudio symbols live in `libaaudio.so` (NOT `libaudioclient.so`):

```javascript
// Hook AAudio read/write in libaaudio.so
var aaRead = Module.findExportByName('libaaudio.so', 'AAudioStream_read');
var aaWrite = Module.findExportByName('libaaudio.so', 'AAudioStream_write');

if (aaRead) {
    Interceptor.attach(aaRead, {
        onEnter: function(args) {
            // args[0] = AAudioStream*
            // args[1] = void* buffer
            // args[2] = int32_t numFrames
            // args[3] = int64_t timeoutNanoseconds
            this.buffer = args[1];
            this.numFrames = args[2].toInt32();
        },
        onLeave: function(retval) {
            var framesRead = retval.toInt32();
            if (framesRead > 0) {
                // Capture or replace the audio buffer
            }
        }
    });
}

if (aaWrite) {
    Interceptor.attach(aaWrite, {
        onEnter: function(args) {
            var buffer = args[1];
            var numFrames = args[2].toInt32();
            // Capture downlink audio
        }
    });
}
```

AAudio function signatures (stable NDK API since Android 8.1):
```c
// These ARE stable NDK symbols -- guaranteed by Google
AAUDIO_API aaudio_result_t AAudioStream_read(
    AAudioStream* stream,
    void *buffer,
    int32_t numFrames,
    int64_t timeoutNanoseconds);

AAUDIO_API aaudio_result_t AAudioStream_write(
    AAudioStream* stream,
    const void *buffer,
    int32_t numFrames,
    int64_t timeoutNanoseconds);
```

**These symbols are part of the public NDK and are guaranteed stable.** Unlike `libaudioclient.so` symbols, `libaaudio.so` exports are officially supported.

### Hook at Both Levels for Maximum Coverage

```javascript
// Defense in depth: hook BOTH libaudioclient AND libaaudio
function hookAllAudioPaths() {
    var hooked = false;

    // Level 1: libaudioclient.so (catches Legacy + AAudio Legacy)
    var writeAddr = Module.findExportByName('libaudioclient.so',
        '_ZN7android10AudioTrack5writeEPKvmb');
    if (writeAddr) {
        Interceptor.attach(writeAddr, { /* ... */ });
        hooked = true;
    }

    // Level 2: libaaudio.so (catches AAudio MMAP)
    var aaWrite = Module.findExportByName('libaaudio.so', 'AAudioStream_write');
    if (aaWrite) {
        Interceptor.attach(aaWrite, { /* ... */ });
        hooked = true;
    }

    // Level 3: Java AudioRecord.read() (fallback, always available)
    Java.perform(function() {
        var AudioRecord = Java.use('android.media.AudioRecord');
        AudioRecord.read.overload('[B', 'int', 'int').implementation =
            function(buffer, offset, size) {
                var result = this.read(buffer, offset, size);
                // Capture or inject audio
                return result;
            };
        hooked = true;
    });

    return hooked;
}
```

### Summary

| Audio Path | Library | Symbols Stable? | Our Hooks Catch It? |
|-----------|---------|-----------------|-------------------|
| Java AudioTrack/AudioRecord | framework.jar | YES (SDK API) | Only with Java hooks |
| Native AudioTrack/AudioRecord | libaudioclient.so | Practically yes (10-15) | YES |
| AAudio Legacy mode | libaaudio.so -> libaudioclient.so | YES | YES (via libaudioclient hooks) |
| AAudio MMAP mode | libaaudio.so -> ALSA directly | YES (NDK API) | NO -- need libaaudio.so hooks |
| OpenSL ES | libOpenSLES.so -> libaudioclient.so | YES | YES (via libaudioclient hooks) |

---

## 4. Android OS Update Impact

### When Android Updates, Does libaudioclient.so Get Replaced?

**Major version updates (e.g., Android 14 -> 15): YES.** The entire `/system` partition is replaced. `libaudioclient.so` will be a new build with potentially different symbols.

**Monthly security patches:** Potentially. Security patches can touch any system library. Android security bulletins occasionally patch media framework components:
- January 2026 patched a critical Dolby audio decoder vulnerability (CVE-2025-54957)
- March 2026 included 129 fixes, one zero-day
- Audio framework patches are uncommon but do happen

**Google Play system updates (Mainline):** The audio framework is NOT a Mainline module. It cannot be updated independently via Play Store. Only full OTA updates change `libaudioclient.so`.

### Hook Point Stability Across Android 10-15

Based on AOSP source code analysis across release tags:

| Android | API | obtainBuffer signature | write signature | Buffer layout | Library |
|---------|-----|----------------------|-----------------|---------------|---------|
| 10 | 29 | `...timespec...Pm` | `...PkvPKvmb` | public fields | libaudioclient.so |
| 11 | 30 | Same | Same | Same | Same |
| 12 | 31-32 | Same | Same | Same | Same |
| 13 | 33 | Same | Same | **fields made private** (same offsets) | Same |
| 14 | 34 | Same | Same | Same as 13 | Same |
| 15 | 35 | Same | Same | Same as 13 | Same |

**The function signatures have not changed across 6 major Android versions.** The only change was the Buffer struct's C++ access modifiers in Android 13, which does NOT affect binary layout.

### How to Detect Android Version and Adjust Dynamically

```javascript
// In Frida script:
function getAndroidVersion() {
    var Build = Java.use('android.os.Build$VERSION');
    return {
        sdk: Build.SDK_INT.value,
        release: Build.RELEASE.value
    };
}

// In Zygisk/native code:
#include <sys/system_properties.h>
int get_sdk_int() {
    char value[PROP_VALUE_MAX];
    __system_property_get("ro.build.version.sdk", value);
    return atoi(value);
}

// Symbol resolution with version awareness:
function resolveSymbols() {
    var sdk = getAndroidVersion().sdk;
    var lib = sdk >= 26 ? 'libaudioclient.so' : 'libmedia.so';

    // obtainBuffer: Pm (64-bit size_t*) on API 29+, Pj (32-bit) on API <= 28
    var obtainSymbol = Process.pointerSize === 8
        ? '_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm'
        : '_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj';

    return {
        write: Module.findExportByName(lib, '_ZN7android10AudioTrack5writeEPKvmb'),
        obtainBuffer: Module.findExportByName(lib, obtainSymbol),
    };
}
```

### What Happens After an Android OTA Update

1. `/system` partition is replaced with new Android version
2. Magisk is removed (unless using Magisk's OTA survival feature)
3. All Magisk modules (ZygiskFrida, LSPosed, Zygisk Detach) stop working
4. Frida hooks are gone

**Recovery:**
1. Re-root with Magisk (may require patching new boot image)
2. Re-enable Zygisk
3. Re-flash ZygiskFrida / LSPosed module
4. Config files in `/data/local/tmp/` survive OTA (data partition is preserved)
5. Hook scripts survive OTA

**Practical mitigation:** Disable OTA updates on the dedicated phone:
```bash
# Block OTA update server
adb shell su -c 'echo "127.0.0.1 android.clients.google.com" >> /system/etc/hosts'
adb shell su -c 'echo "127.0.0.1 android.googleapis.com" >> /system/etc/hosts'

# Or disable the OTA updater app
adb shell su -c 'pm disable com.google.android.gms/.update.SystemUpdateService'
```

---

## 5. Defensive Hooking Strategies

### Strategy 1: Symbol Fallback Chains

Try multiple symbol names in order. If the first fails, try the next:

```javascript
function findSymbolWithFallback(libName, symbols) {
    for (var i = 0; i < symbols.length; i++) {
        var addr = Module.findExportByName(libName, symbols[i]);
        if (addr) {
            console.log('[+] Found ' + symbols[i] + ' at ' + addr);
            return addr;
        }
    }
    // Try alternate library names
    var altLibs = ['libaudioclient.so', 'libmedia.so', 'libaudioclient_aidl_conversion.so'];
    for (var j = 0; j < altLibs.length; j++) {
        if (altLibs[j] === libName) continue;
        for (var i = 0; i < symbols.length; i++) {
            var addr = Module.findExportByName(altLibs[j], symbols[i]);
            if (addr) {
                console.log('[+] Found ' + symbols[i] + ' in ' + altLibs[j]);
                return addr;
            }
        }
    }
    console.log('[-] No symbol found!');
    return null;
}

// Usage:
var writeAddr = findSymbolWithFallback('libaudioclient.so', [
    '_ZN7android10AudioTrack5writeEPKvmb',   // arm64 size_t
    '_ZN7android10AudioTrack5writeEPKvjb',   // arm32 size_t
]);
```

### Strategy 2: Pattern Scanning (Byte Signature Matching)

If symbol names change, fall back to scanning for the function prologue:

```javascript
function findByPattern(moduleName, patterns) {
    var mod = Process.findModuleByName(moduleName);
    if (!mod) return null;

    for (var i = 0; i < patterns.length; i++) {
        var matches = Memory.scanSync(mod.base, mod.size, patterns[i]);
        if (matches.length > 0) {
            console.log('[+] Pattern match at ' + matches[0].address);
            return matches[0].address;
        }
    }
    return null;
}

// Example: AudioTrack::write() function prologue on arm64
// (This is version-specific and must be updated per Android version)
var writeAddr = findByPattern('libaudioclient.so', [
    'ff 03 03 d1 fd 7b 0b a9 f6 57 0c a9',  // Android 14 prologue
    'ff 43 03 d1 fd 7b 0c a9 f8 5f 0d a9',  // Android 13 variant
]);
```

**Warning:** Byte patterns are more fragile than symbol names. They change with every recompilation. Use this only as a last resort when symbols are stripped.

### Strategy 3: Hook at Java Level (Most Stable)

The Java `AudioRecord.read()` and `AudioTrack.write()` APIs are part of the stable Android SDK and have not changed since API level 3. Hooking at the Java level is the most version-resilient approach:

```javascript
Java.perform(function() {
    var AudioRecord = Java.use('android.media.AudioRecord');
    var AudioTrack = Java.use('android.media.AudioTrack');

    // Hook all read() overloads for capture
    AudioRecord.read.overload('[B', 'int', 'int').implementation =
        function(buffer, offset, size) {
            var result = this.read(buffer, offset, size);
            if (result > 0) {
                // Inject: overwrite buffer with our audio
                var aiAudio = getAiAudioFromPipe(result);
                if (aiAudio) {
                    var env = Java.vm.getEnv();
                    env.setByteArrayRegion(buffer.$handle, offset, result, aiAudio);
                }
            }
            return result;
        };

    AudioRecord.read.overload('[S', 'int', 'int').implementation =
        function(buffer, offset, size) {
            var result = this.read(buffer, offset, size);
            // Same pattern for short[] buffers
            return result;
        };

    // ByteBuffer variant (Android 23+)
    AudioRecord.read.overload('java.nio.ByteBuffer', 'int').implementation =
        function(buffer, size) {
            var result = this.read(buffer, size);
            // Capture or inject
            return result;
        };

    // Hook write() for downlink capture
    AudioTrack.write.overload('[B', 'int', 'int').implementation =
        function(buffer, offset, size) {
            // Capture downlink audio before it plays
            sendDownlinkAudio(buffer, offset, size);
            return this.write(buffer, offset, size);
        };
});
```

**Limitation:** WhatsApp uses PJSIP which calls native audio APIs directly (OpenSL ES / AAudio), bypassing the Java `AudioRecord.read()` / `AudioTrack.write()` methods. Java hooks will NOT work if WhatsApp uses native audio exclusively.

**However:** You CAN verify whether Java or native path is used during a live call:
```javascript
Java.perform(function() {
    var AudioRecord = Java.use('android.media.AudioRecord');
    AudioRecord.read.overload('[B', 'int', 'int').implementation =
        function(buf, off, sz) {
            console.log('[*] Java AudioRecord.read called! size=' + sz);
            return this.read(buf, off, sz);
        };
});
// If you see log output during a WhatsApp call, Java path is used.
// If silent, native path (OpenSL ES / AAudio) is used.
```

### Strategy 4: Multi-Layer Hook with Deduplication

Hook at ALL levels simultaneously and deduplicate:

```javascript
var capturedFrames = {};
var frameSeq = 0;

function captureAudio(buffer, size, source) {
    var hash = hashBuffer(buffer, Math.min(size, 32));
    if (capturedFrames[hash]) {
        // Already captured this frame at a different layer, skip
        return;
    }
    capturedFrames[hash] = true;
    frameSeq++;

    // Clean old entries periodically
    if (frameSeq % 100 === 0) {
        capturedFrames = {};
    }

    // Forward to pipeline
    send({type: 'audio', source: source, size: size, seq: frameSeq},
         buffer.readByteArray(size));
}

// Install hooks at all available levels
hookNativeAudioTrackWrite(captureAudio);   // libaudioclient.so
hookAAudioStreamWrite(captureAudio);        // libaaudio.so
hookJavaAudioTrackWrite(captureAudio);      // Java API
```

### Strategy 5: Self-Healing Hooks

Detect when hooks break and attempt to re-resolve symbols:

```javascript
var lastAudioTimestamp = 0;
var watchdogInterval = null;

function startWatchdog() {
    watchdogInterval = setInterval(function() {
        var now = Date.now();
        if (lastAudioTimestamp > 0 && (now - lastAudioTimestamp) > 5000) {
            // No audio for 5 seconds during active call
            console.log('[!] Audio hooks may be broken, attempting re-resolve');
            reinstallHooks();
        }
    }, 2000);
}

function reinstallHooks() {
    // Re-scan for modules (library might have been reloaded)
    var mod = Process.findModuleByName('libaudioclient.so');
    if (!mod) {
        console.log('[-] libaudioclient.so not loaded, waiting...');
        // Set up a module load watcher
        Process.setExceptionHandler(function(details) {
            // Not ideal but shows the concept
        });
        return;
    }

    // Re-resolve symbols
    try {
        var writeAddr = findSymbolWithFallback('libaudioclient.so', [
            '_ZN7android10AudioTrack5writeEPKvmb',
            '_ZN7android10AudioTrack5writeEPKvjb',
        ]);
        if (writeAddr) {
            Interceptor.attach(writeAddr, { /* ... */ });
            console.log('[+] Re-hooked AudioTrack::write');
        }
    } catch(e) {
        console.log('[-] Re-hook failed: ' + e);
    }
}
```

### Strategy 6: Export Enumeration (No Hardcoded Symbol Names)

Scan all exports and find functions by signature pattern:

```javascript
function findAudioTrackWrite() {
    var mod = Process.findModuleByName('libaudioclient.so');
    if (!mod) return null;

    var exports = mod.enumerateExports();
    for (var i = 0; i < exports.length; i++) {
        var name = exports[i].name;
        // Look for AudioTrack::write with any parameter mangling
        if (name.indexOf('AudioTrack') !== -1 &&
            name.indexOf('write') !== -1 &&
            name.indexOf('5write') !== -1) {
            console.log('[+] Found write variant: ' + name);
            return exports[i].address;
        }
    }
    return null;
}
```

This is more resilient than hardcoded symbol names because it will find `write` regardless of parameter type mangling changes.

---

## 6. Pinning WhatsApp Version

### Is It Practical?

**Yes, with caveats.** For a dedicated phone running an AI voice bridge, pinning is the most reliable strategy.

### Method: Zygisk Detach (Recommended)

```bash
# 1. Install Zygisk Detach module via Magisk
# 2. Open Zygisk Detach app, select com.whatsapp
# 3. That's it -- Play Store can no longer update WhatsApp

# Verify:
# Open Play Store -> WhatsApp should NOT show "Update" button
# Or check in My Apps -> WhatsApp should not appear in updates list
```

How it works internally: Zygisk Detach hooks the Play Store's binder call `getPackageVersionCodes()` and removes detached packages from the response. The Play Store literally cannot see that WhatsApp is installed, so it never offers an update.

### WhatsApp Version Expiry: How Long Before It Stops Working?

WhatsApp enforces client-side version expiry. Based on community research:

**Mechanism:** Each WhatsApp APK contains a hardcoded expiry timestamp. The app checks `current_date > expiry_timestamp` on startup. If expired, it shows "This version of WhatsApp has expired" and blocks usage.

**Timeline:** WhatsApp does NOT publish exact expiry windows. From community observations:
- APK versions typically expire **3-6 months** after a newer stable version is released
- Beta versions expire faster (~1-2 months)
- The expiry is enforced client-side (checking against device clock) AND server-side (XMPP connection rejection with "software-expired" error)
- Setting the device clock backwards is a temporary workaround for client-side check, but the server-side check cannot be bypassed

**Protocol compatibility:** Beyond version expiry, WhatsApp occasionally makes breaking protocol changes that make old versions non-functional regardless of expiry status. This typically happens with major feature releases.

### Bypassing Version Expiry (Xposed/Frida)

The expiry check is in WhatsApp's Java code (obfuscated). It can be hooked:

```javascript
// Conceptual -- actual class/method names are obfuscated and change per version
Java.perform(function() {
    // Find the expiry check method (requires reverse engineering per version)
    // Hook it to always return false (not expired)
    // This is fragile and breaks with every WhatsApp update
});
```

**Not recommended** as a long-term strategy. The effort of reverse engineering the expiry check for each version exceeds the effort of just updating WhatsApp periodically.

### Practical Pinning Strategy

1. Install latest stable WhatsApp
2. Apply Zygisk Detach to block updates
3. Set a calendar reminder for 2 months out
4. When reminder fires: temporarily remove Detach, update WhatsApp, re-apply Detach
5. Verify hooks still work after update (they should, since we hook system libraries)

This gives you a predictable, controlled update cadence (every 2-3 months) instead of surprise auto-updates.

---

## 7. Monitoring and Alerting

### Detecting That Hooks Stopped Working

#### Method 1: Audio Flow Watchdog (In-Hook)

```javascript
var lastDownlinkTs = 0;
var lastUplinkTs = 0;
var AUDIO_TIMEOUT_MS = 10000;  // 10 seconds

// In AudioTrack::write hook:
onEnter: function(args) {
    lastDownlinkTs = Date.now();
    // ... capture audio ...
}

// In AudioRecord::obtainBuffer hook:
onLeave: function(retval) {
    lastUplinkTs = Date.now();
    // ... inject audio ...
}

// Watchdog timer
setInterval(function() {
    var now = Date.now();
    var status = {
        downlink_alive: (now - lastDownlinkTs) < AUDIO_TIMEOUT_MS,
        uplink_alive: (now - lastUplinkTs) < AUDIO_TIMEOUT_MS,
        downlink_last_ms: now - lastDownlinkTs,
        uplink_last_ms: now - lastUplinkTs,
    };

    // Send heartbeat to server
    send({type: 'heartbeat', status: status});

    if (!status.downlink_alive && !status.uplink_alive) {
        send({type: 'alert', msg: 'BOTH audio paths silent for ' +
              AUDIO_TIMEOUT_MS + 'ms'});
    }
}, 5000);
```

#### Method 2: Server-Side Pipeline Watchdog

On the GPU server, monitor the audio bridge for silence:

```python
import time
import asyncio

class AudioBridgeWatchdog:
    """Monitors WhatsApp audio bridge for hook failures."""

    def __init__(self, bridge, timeout_seconds=15):
        self.bridge = bridge
        self.timeout = timeout_seconds
        self.last_capture_time = 0
        self.last_playback_time = 0
        self._running = False

    async def start(self):
        self._running = True
        asyncio.create_task(self._monitor_loop())

    async def _monitor_loop(self):
        while self._running:
            await asyncio.sleep(5)

            now = time.time()
            capture_gap = now - self.last_capture_time
            playback_gap = now - self.last_playback_time

            if self.last_capture_time > 0 and capture_gap > self.timeout:
                log.warning(
                    "WhatsApp capture silent for %.1fs -- hooks may be broken",
                    capture_gap
                )
                await self._attempt_recovery()

    async def _attempt_recovery(self):
        """Kill WhatsApp and let ZygiskFrida re-inject hooks."""
        log.info("Attempting hook recovery: force-stopping WhatsApp")
        await self.bridge.adb.shell(
            "su -c 'am force-stop com.whatsapp'"
        )
        # Wait for user to re-open WhatsApp or trigger via automation
        await asyncio.sleep(3)
        await self.bridge.adb.shell(
            "su -c 'am start -n com.whatsapp/.Main'"
        )
```

#### Method 3: Periodic Audio Path Test

Inject a known test tone and verify it appears on the other side:

```python
async def test_audio_path(bridge):
    """Send a 440Hz test tone and verify capture picks it up."""
    import numpy as np

    # Generate 100ms of 440Hz sine wave
    t = np.linspace(0, 0.1, int(16000 * 0.1))
    test_tone = (np.sin(2 * np.pi * 440 * t) * 0.1).astype(np.float32)

    # Write to playback pipe (goes into WhatsApp uplink)
    bridge.write_playback(test_tone)

    # Wait and check if capture pipe received audio
    await asyncio.sleep(0.5)
    captured = bridge.read_capture(timeout=1.0)

    if captured is None or len(captured) == 0:
        return False  # Hooks are broken

    # Check for energy (not silence)
    rms = np.sqrt(np.mean(captured ** 2))
    return rms > 0.001  # Some audio was captured
```

#### Method 4: Hook Installation Verification

Verify hooks are actually installed at startup:

```javascript
// At end of hook script, verify everything is hooked
function verifyHooks() {
    var checks = {
        'libaudioclient.so loaded': !!Process.findModuleByName('libaudioclient.so'),
        'AudioTrack::write hooked': writeHookInstalled,
        'AudioRecord::obtainBuffer hooked': obtainBufferHookInstalled,
    };

    // Also check libaaudio.so
    var aaudioMod = Process.findModuleByName('libaaudio.so');
    if (aaudioMod) {
        checks['libaaudio.so loaded'] = true;
        checks['AAudioStream_write hooked'] = aaudioWriteHooked;
        checks['AAudioStream_read hooked'] = aaudioReadHooked;
    }

    var allOk = true;
    for (var check in checks) {
        if (!checks[check]) {
            console.log('[FAIL] ' + check);
            allOk = false;
        } else {
            console.log('[OK] ' + check);
        }
    }

    send({type: 'hook_status', checks: checks, all_ok: allOk});
    return allOk;
}

// Run verification after all hooks are installed
setTimeout(verifyHooks, 1000);
```

### Auto-Recovery: Detect Failure, Kill WhatsApp, Reattach

With ZygiskFrida, the recovery is simple: kill WhatsApp, and the next launch automatically re-injects hooks.

```bash
#!/system/bin/sh
# /data/local/tmp/hook_recovery.sh
# Run via Magisk service.sh on boot

HEALTH_FILE="/data/local/tmp/wa_hook_health"

while true; do
    sleep 30

    # Check if WhatsApp is running
    PID=$(pidof com.whatsapp)
    if [ -z "$PID" ]; then
        continue  # WhatsApp not running, nothing to monitor
    fi

    # Check hook health file (updated by Frida script heartbeat)
    if [ -f "$HEALTH_FILE" ]; then
        LAST_UPDATE=$(stat -c %Y "$HEALTH_FILE" 2>/dev/null || echo 0)
        NOW=$(date +%s)
        AGE=$((NOW - LAST_UPDATE))

        if [ "$AGE" -gt 30 ]; then
            echo "[RECOVERY] Hook health stale (${AGE}s), restarting WhatsApp"
            am force-stop com.whatsapp
            sleep 2
            am start -n com.whatsapp/.Main
        fi
    fi
done
```

And the Frida script writes the health file:

```javascript
// Write heartbeat to health file every 10 seconds
setInterval(function() {
    var f = new File('/data/local/tmp/wa_hook_health', 'w');
    f.write(Date.now().toString());
    f.close();
}, 10000);
```

---

## Summary: Resilience Tier List

| Threat | Risk Level | Mitigation |
|--------|-----------|------------|
| WhatsApp Play Store auto-update | **HIGH** | Zygisk Detach blocks updates |
| WhatsApp version expiry | **MEDIUM** | Update every 2-3 months on schedule |
| Android OS OTA update | **HIGH** | Block OTA via hosts file; re-root after update |
| Monthly security patch | **LOW** | Rarely touches audio framework |
| `libaudioclient.so` symbol changes | **VERY LOW** | Stable for 6 versions (Android 10-15) |
| Buffer struct binary layout change | **VERY LOW** | Same offsets for 6 versions |
| WhatsApp switches to AAudio MMAP | **LOW** | Hook libaaudio.so as well |
| WhatsApp adds hook detection | **LOW** | We hook system libs, not WhatsApp code |
| Device reboot breaks hooks | **NONE** | ZygiskFrida re-injects on every app launch |
| WhatsApp crash/restart breaks hooks | **NONE** | ZygiskFrida re-injects on every app launch |

### The Winning Strategy

1. **Use ZygiskFrida** for persistent, automatic hook injection
2. **Hook at both libaudioclient.so AND libaaudio.so** for coverage
3. **Use Zygisk Detach** to prevent uncontrolled WhatsApp updates
4. **Block Android OTA updates** on the dedicated device
5. **Use symbol fallback chains** (not single hardcoded names)
6. **Run a server-side watchdog** that monitors audio flow
7. **Auto-recover** by force-stopping and relaunching WhatsApp
8. **Update WhatsApp manually** every 2-3 months on a controlled schedule
9. **Test hooks after every update** with the verification script

---

## Sources

- [AOSP AudioTrack.h (master)](https://android.googlesource.com/platform/frameworks/av/+/master/media/libaudioclient/include/media/AudioTrack.h)
- [AOSP AudioRecord.h (master)](https://android.googlesource.com/platform/frameworks/av/+/master/media/libaudioclient/include/media/AudioRecord.h)
- [AOSP AudioRecord.h (Android 10)](https://android.googlesource.com/platform/frameworks/av/+/android-10.0.0_r1/media/libaudioclient/include/media/AudioRecord.h)
- [AOSP AudioRecord.h (Android 12)](https://android.googlesource.com/platform/frameworks/av/+/android-12.0.0_r1/media/libaudioclient/include/media/AudioRecord.h)
- [AOSP AudioRecord.h (Android 13)](https://android.googlesource.com/platform/frameworks/av/+/android-13.0.0_r1/media/libaudioclient/include/media/AudioRecord.h)
- [AOSP AudioRecord.h (Android 15)](https://android.googlesource.com/platform/frameworks/av/+/android-15.0.0_r1/media/libaudioclient/include/media/AudioRecord.h)
- [AOSP AudioStreamRecord.cpp (AAudio legacy path)](https://android.googlesource.com/platform/frameworks/av/+/refs/heads/main/media/libaaudio/src/legacy/AudioStreamRecord.cpp)
- [AOSP AAudioAudio.cpp (AAudio API implementation)](https://android.googlesource.com/platform/frameworks/av/+/master/media/libaaudio/src/core/AAudioAudio.cpp)
- [AOSP AAudio and MMAP documentation](https://source.android.com/docs/core/audio/aaudio)
- [AOSP AIDL Audio HAL documentation](https://source.android.com/docs/core/audio/aidl-implement)
- [Android NDK API Guidelines](https://android.googlesource.com/platform/developers/docs/+/refs/heads/master/api-guidelines/ndk.md)
- [Android NDK Platform APIs](https://android.googlesource.com/platform/ndk/+/refs/heads/ndk-release-r21/docs/PlatformApis.md)
- [PhantomMic (LSPosed mic injection module)](https://github.com/Mino260806/PhantomMic)
- [ZygiskFrida](https://github.com/lico-n/ZygiskFrida)
- [ZygiskFrida Advanced Config](https://github.com/lico-n/ZygiskFrida/blob/main/docs/advanced_config.md)
- [Zygisk Detach](https://github.com/j-hc/zygisk-detach)
- [Zygisk Detach WhatsApp issue](https://github.com/j-hc/zygisk-detach/issues/62)
- [Zygisk-Loader (hot-swap native injection)](https://github.com/HanSoBored/Zygisk-Loader)
- [magisk-frida (frida-server on boot)](https://github.com/ViRb3/magisk-frida)
- [magisk-frida-inject (auto-inject scripts)](https://github.com/nitanmarcel/magisk-frida-inject)
- [MagiskFrida (frida-server daemon)](https://github.com/AeonLucid/MagiskFrida)
- [WaEnhancer (WhatsApp LSPosed module)](https://github.com/Dev4Mod/WaEnhancer)
- [xposed-whatsapp version expiry discussion](https://github.com/jaysh/xposed-whatsapp/issues/12)
- [Frida Memory Scanning (8ksec)](https://8ksec.io/advanced-frida-usage-part-9-memory-scanning-in-android/)
- [Frida JavaScript API](https://frida.re/docs/javascript-api/)
- [Frida Gadget documentation](https://frida.re/docs/gadget/)
- [Frida Modes of Operation](https://frida.re/docs/modes/)
- [Android Security Bulletins](https://source.android.com/docs/security/bulletin)
- [Android January 2026 Bulletin (Dolby audio CVE)](https://source.android.com/docs/security/bulletin/2026/2026-01-01)
- [XDA: Stop Updates by Re-Signing APK](https://www.xda-developers.com/stop-updates-android-application/)
- [XDA: Block Play Store Updates](https://xdaforums.com/t/how-to-block-an-app-from-updating-via-playstore-permanently.4459249/)
- [WhatsApp Help: About Rooted Phones](https://faq.whatsapp.com/649203676836357/)
- [WhatsApp PJSIP Analysis (webrtcHacks)](https://webrtchacks.com/whats-up-with-whatsapp-and-webrtc/)
- [Google Oboe Library](https://github.com/google/oboe)
- [Oboe AAudio MMAP crash traces](https://github.com/google/oboe/issues/1076)
- [Android Audio Architecture Overview (einfochips)](https://www.einfochips.com/blog/android-audio-architecture-overview/)
- [Android Audio Stack Analysis (nift4)](https://nift4.org/2025/08/09/android-audio-stack-music-player/)
- [LSPosed vs Frida stability comparison](https://promon.io/resources/knowledge-center/hooking-framework-hooking-techniques)
- [Zygisk Architecture](https://zygisk.com/how-does-zygisk-inject-code-into-the-zygote-process/)
