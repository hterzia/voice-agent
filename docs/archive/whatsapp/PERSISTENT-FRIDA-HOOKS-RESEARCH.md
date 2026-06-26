# Persistent Frida Hooks on Rooted Android: Exhaustive Research

**Date:** 2026-03-31
**Goal:** Hook `AudioTrack::write()` and `AudioRecord::obtainBuffer()` in WhatsApp's process for a voice AI bridge. Hooks must survive WhatsApp restarts and ideally device reboots.

---

## Table of Contents

1. [Approach 1: ZygiskFrida (RECOMMENDED)](#1-zygiskfrida-recommended)
2. [Approach 2: Frida Gadget Injection into APK](#2-frida-gadget-injection-into-apk)
3. [Approach 3: Magisk Module (frida-server on boot)](#3-magisk-module-frida-server-on-boot)
4. [Approach 4: LSPosed / Xposed Module](#4-lsposed--xposed-module)
5. [Approach 5: Frida-Server Spawn Gating + Watchdog](#5-frida-server-spawn-gating--watchdog)
6. [Approach 6: Android init.d / Service-based](#6-android-initd--service-based)
7. [Comparison Matrix](#7-comparison-matrix)
8. [Recommendation](#8-recommendation)

---

## 1. ZygiskFrida (RECOMMENDED)

**Project:** [lico-n/ZygiskFrida](https://github.com/lico-n/ZygiskFrida) -- 939 stars
**How it works:** Zygisk (part of Magisk) runs code in every Android app's process at Zygote fork time. ZygiskFrida hooks `postAppSpecialize()` in the Zygote lifecycle, checks if the spawned process matches a target package, and injects `frida-gadget.so` via `xdl_open()` / `dlopen()`.

### Architecture

```
Zygote fork
  -> postAppSpecialize("com.whatsapp")
    -> matches config.json target
    -> spawns injection thread
    -> waits for process init (polls /proc/self/cmdline)
    -> optional delay (start_up_delay_ms)
    -> xdl_open("/data/local/tmp/re.zyg.fri/libgadget.so")
    -> remaps memory regions (anti-detection)
    -> gadget starts, loads script from config
```

### Setup

```bash
# 1. Install ZygiskFrida module
adb push ZygiskFrida-v1.x.x-release.zip /sdcard/
# Install via Magisk Manager, reboot

# 2. Configure target
adb shell 'su -c cat > /data/local/tmp/re.zyg.fri/config.json << EOF
{
    "targets": [
        {
            "app_name": "com.whatsapp",
            "enabled": true,
            "start_up_delay_ms": 0,
            "injected_libraries": [
                {
                    "path": "/data/local/tmp/re.zyg.fri/libgadget.so"
                }
            ]
        }
    ]
}
EOF'

# 3. Configure gadget for auto-script loading (Script mode)
adb shell 'su -c cat > /data/local/tmp/re.zyg.fri/libgadget.config.so << EOF
{
    "interaction": {
        "type": "script",
        "path": "/data/local/tmp/re.zyg.fri/audio_bridge.js",
        "on_change": "reload"
    }
}
EOF'

# 4. Push your hook script
adb push audio_bridge.js /data/local/tmp/re.zyg.fri/audio_bridge.js
adb shell 'su -c chmod 644 /data/local/tmp/re.zyg.fri/audio_bridge.js'

# 5. Launch WhatsApp -- hooks load automatically
```

### The Hook Script (`audio_bridge.js`)

```javascript
rpc.exports = {
    init(stage, parameters) {
        console.log('[AudioBridge] init stage=' + stage);

        // Hook AudioTrack::write() for playback capture (downlink)
        var libaudioclient = Module.findBaseAddress('libaudioclient.so');
        if (!libaudioclient) {
            // Fallback for older Android
            libaudioclient = Module.findBaseAddress('libmedia.so');
        }

        // AudioTrack::write(const void* buffer, size_t size, bool blocking)
        var write_syms = [
            '_ZN7android10AudioTrack5writeEPKvjb',   // Android 10+
            '_ZN7android10AudioTrack5writeEPKvmb',   // size_t variant
        ];

        for (var i = 0; i < write_syms.length; i++) {
            var addr = Module.findExportByName('libaudioclient.so', write_syms[i]);
            if (addr) {
                Interceptor.attach(addr, {
                    onEnter: function(args) {
                        var buffer = args[1];
                        var size = args[2].toInt32();
                        // Send PCM data to bridge via socket/pipe
                        send({type: 'audiotrack_write', size: size},
                             buffer.readByteArray(size));
                    }
                });
                console.log('[AudioBridge] Hooked AudioTrack::write at ' + addr);
                break;
            }
        }

        // AudioRecord::obtainBuffer() for mic capture (uplink)
        var obtainBuffer_syms = [
            '_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm',
            '_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj',
        ];

        for (var i = 0; i < obtainBuffer_syms.length; i++) {
            var addr = Module.findExportByName('libaudioclient.so', obtainBuffer_syms[i]);
            if (addr) {
                Interceptor.attach(addr, {
                    onLeave: function(retval) {
                        // Read buffer after obtainBuffer fills it
                        var bufferPtr = this.context.x0; // arm64: first arg
                        // Extract frame data from Buffer struct
                    }
                });
                console.log('[AudioBridge] Hooked AudioRecord::obtainBuffer at ' + addr);
                break;
            }
        }
    },
    dispose() {
        console.log('[AudioBridge] dispose');
    }
};
```

### Key Properties

- **Survives WhatsApp restarts:** YES -- hooks at Zygote fork, every new WhatsApp process gets injected
- **Survives device reboots:** YES -- Zygisk module loads on boot
- **Survives WhatsApp updates:** YES -- injection is by package name, not APK signature
- **Survives Android updates:** PARTIAL -- Magisk must be re-applied after OTA
- **Anti-detection:** Built-in memory remapping hides gadget from `/proc/maps`
- **No ptrace:** Unlike frida-server, no ptrace attachment (avoids ptrace-based detection)
- **APK integrity:** Untouched -- no APK modification needed
- **Script hot-reload:** Supported with `"on_change": "reload"` in gadget config
- **Child gating:** Supports freeze/kill/inject modes for WhatsApp's child processes

### Latency Impact

Minimal. The gadget `dlopen()` adds ~50-100ms to app startup. Once loaded, Interceptor hooks are inline (trampoline-based), adding <1us per call. For audio buffers at 20ms granularity, this is negligible.

### Also See

- [hackcatml/zygisk-gadget](https://github.com/hackcatml/zygisk-gadget) -- 83 stars, simpler alternative with CLI tool
- [qiang/Riru-ModuleFridaGadget](https://github.com/qiang/Riru-ModuleFridaGadget) -- 177 stars, Riru-based (older, pre-Zygisk)

---

## 2. Frida Gadget Injection into APK

**Tools:**
- [ksg97031/frida-gadget](https://github.com/ksg97031/frida-gadget) -- 395 stars, `pip install frida-gadget`
- [NickstaDB/patch-apk](https://github.com/NickstaDB/patch-apk) -- 410 stars (archived, fork at TheDauntless/patch-apk)

### How It Works

1. Decompile WhatsApp APK with `apktool`
2. Inject `System.loadLibrary("frida-gadget")` into smali of main Activity's `onCreate()`
3. Place `libfrida-gadget.so` in `lib/arm64-v8a/`
4. Place config file `libfrida-gadget.config.so` alongside it
5. Recompile, resign, reinstall

### Gadget Config for Auto-Script

```json
{
    "interaction": {
        "type": "script",
        "path": "/data/local/tmp/audio_bridge.js",
        "on_change": "reload"
    }
}
```

Or for directory-based multi-script loading:

```json
{
    "interaction": {
        "type": "script-directory",
        "path": "/data/local/tmp/frida_scripts",
        "on_change": "rescan"
    }
}
```

With a filter config (`/data/local/tmp/frida_scripts/audio_bridge.config`):
```json
{
    "filter": {
        "executables": ["com.whatsapp"]
    }
}
```

### Automated Injection

```bash
# Using frida-gadget pip package
pip install frida-gadget
frida-gadget com.whatsapp --arch arm64 \
    --config gadget.config.json \
    --js audio_bridge.js \
    --sign
```

### Critical Problems for WhatsApp

- **DOES NOT survive WhatsApp updates** -- Play Store updates replace the patched APK
- **Breaks APK signature** -- WhatsApp verifies its own signature; re-signing breaks:
  - WhatsApp Web pairing
  - Google Drive backup
  - Some features that check signature
- **Split APK complexity** -- WhatsApp uses split APKs, requiring recombination before patching
- **Must disable auto-update** in Play Store
- **Re-patching required** after every WhatsApp update

### When to Use

Only viable if you freeze WhatsApp at a specific version and disable auto-updates. Not suitable for 24/7 production use.

---

## 3. Magisk Module (frida-server on boot)

**Projects:**
- [ViRb3/magisk-frida](https://github.com/ViRb3/magisk-frida) -- 1361 stars
- [Exo1i/MagiskHluda](https://github.com/Exo1i/MagiskHluda) -- 362 stars (anti-detection variant)

### How It Works

Installs `frida-server` binary to `/system/bin/` via Magisk overlay. A `service.sh` script runs at boot:

```bash
#!/bin/sh
# service.sh from magisk-frida
MODPATH=${0%/*}
. $MODPATH/utils.sh || exit $?
wait_for_boot          # polls getprop sys.boot_completed
frida-server -D        # daemonize
check_frida_is_up      # verify PID exists
```

The `wait_for_boot` function:
```bash
wait_for_boot() {
    while true; do
        local result="$(getprop sys.boot_completed)"
        if [ "$result" = "1" ]; then break; fi
        sleep 3
    done
}
```

### Persistence Model

frida-server itself does NOT auto-attach to WhatsApp. You need a separate client script (on the phone or over USB/network) that:

1. Uses `frida.get_usb_device().attach("WhatsApp")` to attach
2. Loads and injects the hook script
3. Handles detachment/reattachment

**This requires a companion watchdog** (see Approach 5 below). frida-server alone just provides the instrumentation server -- it does not automatically inject into processes.

### MagiskHluda (Anti-Detection Variant)

Based on [Florida](https://github.com/Ylarod/Florida), a modified frida-server that:
- Renames the server binary and thread names
- Patches artifact strings that detection tools look for
- Auto-updates every 12 hours

### Key Properties

- **Survives reboots:** YES -- service.sh runs on boot
- **Auto-hooks WhatsApp:** NO -- needs companion script
- **ptrace-based:** YES -- frida-server uses ptrace to inject
- **Detection risk:** HIGH for stock frida-server, MEDIUM for Florida/Hluda

---

## 4. LSPosed / Xposed Module

**Key project:** [Mino260806/PhantomMic](https://github.com/Mino260806/PhantomMic) -- 66 stars
**Reference:** [djkcyl/SoundIntact](https://github.com/djkcyl/SoundIntact) -- 5 stars (audio routing hooks)

### How LSPosed Hooks Work

LSPosed (successor to Xposed Framework) uses [LSPlant](https://github.com/LSPosed/LSPlant) for ART method hooking. The lifecycle:

1. **Module registers** via `xposed_init` file pointing to hook class
2. **LSPosed loads module** into target app's process at app startup
3. **`handleLoadPackage()`** callback fires -- this is where you install hooks
4. **Hooks persist** for the lifetime of the process
5. **On WhatsApp restart:** LSPosed automatically re-loads the module and re-hooks

This is the **only approach where persistence is a built-in first-class feature**.

### PhantomMic Architecture (Real Working Example)

PhantomMic does exactly what we need but for mic input. It hooks:

- `AudioRecord::obtainBuffer()` -- native hook via `libaudioclient.so`
- `AudioRecord::set()` -- captures audio format parameters
- `AudioRecord::stop()` -- cleanup

**Hook chain:**
```
LSPosed -> handleLoadPackage()
  -> System.loadLibrary("xposedlab")  // loads native JNI lib
  -> nativeHook() via JNI
    -> ElfScanner scans libaudioclient.so for symbols
    -> hook_func(obtainBuffer_symbol, obtainBuffer_hook, &obtainBuffer_backup)
    -> hook_func(set_symbol, set_hook, &set_backup)
    -> hook_func(stop_symbol, stop_hook, &stop_backup)
```

**Symbol resolution** (from PhantomMic's `hook_compat.h`):

```cpp
// Library name varies by Android version
std::string get_library_name() {
    if (get_sdk_int() <= 24) return "libmedia.so";
    else return "libaudioclient.so";
}

// obtainBuffer symbol varies by Android version
uintptr_t get_obtainBuffer_symbol(ElfScanner elfScanner) {
    return get_symbol(elfScanner, {
        "_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj",
        "_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm",
    });
}

// AudioRecord::set() has MANY variants across Android 7-14
uintptr_t get_set_symbol(ElfScanner elfScanner) {
    return get_symbol(elfScanner, {
        // Android 7,8 (two variants)
        "_ZN7android11AudioRecord3setE14audio_source_tj14audio_format_tjmPFviPvS3_ES3_...",
        // Android 9
        "_ZN7android11AudioRecord3setE14audio_source_tj14audio_format_tjmPFviPvS3_ES3_...",
        // Android 10,11
        // Android 12
        // Android 13
        // Android 14
        // ... (13 total symbol variants!)
    });
}
```

**The obtainBuffer hook** (from PhantomMic's `main.cpp`):

```cpp
int32_t (*obtainBuffer_backup)(void*, void*, void*, void*, void*);
int32_t obtainBuffer_hook(void* v0, void* v1, void* v2, void* v3, void* v4) {
    int32_t status = obtainBuffer_backup(v0, v1, v2, v3, v4);
    size_t frameCount = *(size_t*) v1;
    size_t size = *(size_t*) ((uintptr_t) v1 + sizeof(size_t));
    char* raw = *(char**) ((uintptr_t) v1 + sizeof(size_t) * 2);

    // Overwrite the buffer with our audio data
    g_phantomBridge->overwrite_buffer(raw, size);
    return status;
}
```

### Writing Our Own LSPosed Module

Based on PhantomMic and the LSPosed module template, here is the minimal structure:

```
VoiceAIBridge/
  app/
    src/main/
      AndroidManifest.xml          # declares xposedmodule metadata
      assets/
        xposed_init                # "com.voiceai.bridge.MainHook"
      java/com/voiceai/bridge/
        MainHook.java              # implements IXposedHookLoadPackage
        AudioBridge.java           # manages socket to GPU server
      cpp/
        CMakeLists.txt
        main.cpp                   # native hooks for AudioTrack/AudioRecord
        bridge.cpp                 # Unix socket to send/receive PCM
    build.gradle                   # compileOnly 'de.robv.android.xposed:api:82'
```

**MainHook.java (minimal):**

```java
public class MainHook implements IXposedHookLoadPackage {
    @Override
    public void handleLoadPackage(XC_LoadPackage.LoadPackageParam lpparam) {
        if (!lpparam.packageName.equals("com.whatsapp")) return;

        System.loadLibrary("voiceai_bridge");
        nativeHook();  // installs native hooks on libaudioclient.so
    }

    private native void nativeHook();
}
```

**Scope file (`scope.list` for new LSPosed API, or enable in LSPosed Manager UI):**
```
com.whatsapp
```

### Key Properties

- **Survives WhatsApp restarts:** YES -- automatic, built into framework
- **Survives device reboots:** YES -- LSPosed loads on boot via Magisk/Zygisk
- **Survives WhatsApp updates:** YES -- hooks by package name
- **Survives Android updates:** PARTIAL -- Magisk must be re-applied after OTA
- **No ptrace:** YES -- uses ART hooking (LSPlant) and inline native hooks
- **APK integrity:** Untouched
- **Latency overhead:** Minimal (<1us per hooked call)
- **Complexity:** MEDIUM -- requires Android Studio, Java/Kotlin + NDK C++ code
- **Debugging:** Harder than Frida (no REPL, must rebuild APK for changes)

### How PhantomMic Stays Persistent

PhantomMic stays persistent because:
1. It is an LSPosed module registered via `xposed_init`
2. LSPosed hooks into Zygote via Zygisk
3. When WhatsApp's process is forked from Zygote, LSPosed loads the module
4. `handleLoadPackage()` fires, which calls `System.loadLibrary()` and `nativeHook()`
5. The native hooks (inline function hooking) persist for the process lifetime
6. On WhatsApp crash/restart, steps 3-5 repeat automatically

---

## 5. Frida-Server Spawn Gating + Watchdog

### Frida Spawn Gating API

Frida's Python API supports spawn gating -- monitoring and intercepting new process spawns:

```python
import frida
import sys

def on_spawned(spawn):
    print(f'[*] Spawned: {spawn.identifier} (pid={spawn.pid})')
    if 'whatsapp' in spawn.identifier.lower():
        session = device.attach(spawn.pid)
        script = session.create_script(open('audio_bridge.js').read())
        script.on('message', on_message)
        script.load()
        device.resume(spawn.pid)
    else:
        device.resume(spawn.pid)

def on_message(message, data):
    if message['type'] == 'send':
        payload = message['payload']
        if payload.get('type') == 'audiotrack_write':
            # Forward PCM data to GPU server
            bridge_socket.send(data)

device = frida.get_usb_device()
device.on('spawn-added', on_spawned)
device.enable_spawn_gating()

print('[*] Spawn gating enabled, waiting for WhatsApp...')
sys.stdin.read()
```

### Watchdog Script (Process Monitor)

If not using spawn gating, a simpler watchdog approach:

```bash
#!/system/bin/sh
# /data/local/tmp/whatsapp_watchdog.sh
# Run this as a persistent service

SCRIPT="/data/local/tmp/audio_bridge.js"
PACKAGE="com.whatsapp"
LAST_PID=0

while true; do
    PID=$(pidof $PACKAGE)
    if [ -n "$PID" ] && [ "$PID" != "$LAST_PID" ]; then
        echo "[*] WhatsApp detected at PID $PID, attaching..."
        frida -U -p $PID -l $SCRIPT --no-pause &
        LAST_PID=$PID
    fi
    sleep 2
done
```

Or monitoring via inotify on `/proc`:

```python
#!/usr/bin/env python3
"""Watchdog that auto-attaches Frida to WhatsApp on restart."""
import frida
import time
import subprocess

PACKAGE = "com.whatsapp"
SCRIPT_PATH = "/data/local/tmp/audio_bridge.js"

def get_pid(package):
    try:
        result = subprocess.check_output(
            ["adb", "shell", "pidof", package], text=True
        ).strip()
        return int(result) if result else None
    except:
        return None

def attach_and_hook(device, pid):
    session = device.attach(pid)
    with open(SCRIPT_PATH) as f:
        script = session.create_script(f.read())
    script.on('message', on_message)
    script.load()
    print(f"[+] Hooked WhatsApp pid={pid}")
    return session

device = frida.get_usb_device()
current_session = None
last_pid = None

while True:
    pid = get_pid(PACKAGE)
    if pid and pid != last_pid:
        if current_session:
            try: current_session.detach()
            except: pass
        try:
            current_session = attach_and_hook(device, pid)
            last_pid = pid
        except Exception as e:
            print(f"[-] Attach failed: {e}")
    elif not pid:
        last_pid = None
        current_session = None
    time.sleep(1)
```

### Key Properties

- **Survives WhatsApp restarts:** YES (with watchdog) or YES (with spawn gating)
- **Survives device reboots:** Only if frida-server and watchdog run on boot
- **Uses ptrace:** YES -- frida-server injects via ptrace
- **Detection risk:** HIGH -- ptrace is easily detected
- **Latency:** 1-2 second gap between WhatsApp restart and hook attachment
- **Reliability:** MEDIUM -- race condition between app startup and attachment
- **Complexity:** LOW -- just Python/shell scripts
- **Requires:** Separate device (PC/Mac) for spawn gating, or on-device for watchdog

### Problem: The Attachment Gap

With frida-server + watchdog, there is always a window (1-5 seconds) between WhatsApp starting and hooks being installed. During this window:
- Audio calls could start without hooks
- The first few audio frames would be missed
- This is unacceptable for a real-time voice AI bridge

Spawn gating partially solves this (process is paused until hooks are ready), but requires the Python client to be running.

---

## 6. Android init.d / Service-based

### Using Magisk `service.sh` + Broadcast Receiver

```bash
# service.sh -- runs on boot
#!/system/bin/sh
MODPATH=${0%/*}

# Wait for boot
while [ "$(getprop sys.boot_completed)" != "1" ]; do sleep 3; done

# Start frida-server
frida-server -D &

# Start watchdog
/data/local/tmp/whatsapp_watchdog.sh &
```

### Using Android `am` Broadcast to Detect App Launch

Android doesn't broadcast when arbitrary apps launch. However, you can use:

1. **`logcat` monitoring:**
```bash
logcat -v brief ActivityManager:I *:S | while read line; do
    if echo "$line" | grep -q "Start proc.*com.whatsapp"; then
        PID=$(echo "$line" | grep -oP 'pid=\K[0-9]+')
        sleep 1  # wait for process init
        frida -U -p $PID -l audio_bridge.js --no-pause &
    fi
done
```

2. **`/proc` polling** (as shown in watchdog above)

3. **`inotifyd` on `/proc`:**
```bash
# Not reliable -- /proc entries are virtual, inotify doesn't work well
```

### Key Properties

- Simple but fragile
- Depends on frida-server (ptrace-based)
- Has attachment gap
- Good as a fallback, not as primary approach

---

## 7. Comparison Matrix

| Criterion | ZygiskFrida + Gadget Script | APK Gadget Inject | Magisk frida-server | LSPosed Module | Frida Spawn Gating | init.d Watchdog |
|---|---|---|---|---|---|---|
| **Auto-hooks on WhatsApp start** | YES (at fork) | YES (at loadLibrary) | NO (needs client) | YES (at fork) | YES (pauses spawn) | PARTIAL (1-5s gap) |
| **Survives WhatsApp restart** | YES | YES | needs watchdog | YES | YES | needs watchdog |
| **Survives WhatsApp update** | YES | NO | YES | YES | YES | YES |
| **Survives device reboot** | YES | YES | YES | YES | needs boot script | YES |
| **Survives Android OTA** | need re-root | need re-patch | need re-root | need re-root | need re-root | need re-root |
| **No APK modification** | YES | NO | YES | YES | YES | YES |
| **No ptrace** | YES | YES | NO | YES | NO | NO |
| **Attachment gap** | NONE | NONE | 1-5s | NONE | <100ms | 1-5s |
| **Script hot-reload** | YES | YES | N/A | NO (rebuild) | YES | YES |
| **Detection resistance** | HIGH | MEDIUM | LOW | HIGH | LOW | LOW |
| **Setup complexity** | LOW | MEDIUM | LOW | MEDIUM-HIGH | LOW | LOW |
| **Latency overhead** | <1us/call | <1us/call | <1us/call | <1us/call | <1us/call | <1us/call |
| **24/7 reliability** | HIGH | LOW | MEDIUM | HIGHEST | MEDIUM | LOW |
| **Requires external device** | NO | NO | NO | NO | YES (for spawn gate) | NO |
| **Debug/iterate speed** | FAST (edit .js) | SLOW (re-patch) | FAST (edit .js) | SLOW (rebuild APK) | FAST (edit .js) | FAST (edit .js) |

---

## 8. Recommendation

### Best Overall: ZygiskFrida + Gadget Script Mode

**Why:** It combines the best of all worlds:
- Hooks at Zygote fork time (zero attachment gap)
- Uses Frida Gadget in Script mode (auto-loads JS, no client needed)
- No APK modification (survives WhatsApp updates)
- No ptrace (avoids detection)
- Script hot-reload during development
- Single config file setup
- Well-maintained project (939 stars, active development)

**Setup summary:**
1. Install Magisk + enable Zygisk
2. Flash ZygiskFrida module
3. Create `/data/local/tmp/re.zyg.fri/config.json` targeting `com.whatsapp`
4. Create `/data/local/tmp/re.zyg.fri/libgadget.config.so` with `type: "script"`
5. Write `audio_bridge.js` with AudioTrack/AudioRecord hooks
6. Launch WhatsApp -- hooks active automatically, forever

### Runner-Up: LSPosed Module (for maximum reliability)

If you need absolute maximum reliability for 24/7 production:
- PhantomMic proves this exact pattern works for WhatsApp audio
- LSPosed's hook lifecycle is the most battle-tested
- But: requires writing a proper Android module (Java + C++), harder to iterate

**Hybrid approach:** Start with ZygiskFrida for rapid prototyping and testing. Once the hook logic is proven, port to an LSPosed module for production deployment.

### What to Avoid

- **APK injection** -- breaks on every WhatsApp update, signature issues
- **Bare frida-server + polling** -- ptrace detection, attachment gap, unreliable
- **init.d scripts alone** -- too fragile, no proper process lifecycle management

---

## Appendix: Key Symbol Names for Audio Hooks

From PhantomMic's source code, these are the exact mangled C++ symbols to hook in `libaudioclient.so`:

### AudioRecord::obtainBuffer (mic/uplink)
```
_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pj  (Android <= 9)
_ZN7android11AudioRecord12obtainBufferEPNS0_6BufferEPK8timespecPS3_Pm  (Android >= 10)
```

### AudioRecord::stop
```
_ZN7android11AudioRecord4stopEv
```

### AudioRecord::set (13 variants across Android 7-14)
See PhantomMic `hook_compat.h` for full list.

### AudioTrack::write (speaker/downlink)
```
_ZN7android10AudioTrack5writeEPKvjb   (size as uint32)
_ZN7android10AudioTrack5writeEPKvmb   (size as size_t)
```

### Library location
- Android >= 8 (API 26+): `libaudioclient.so`
- Android <= 7 (API 24-25): `libmedia.so`

---

## Appendix: Key GitHub Projects Referenced

| Project | Stars | Purpose |
|---------|-------|---------|
| [lico-n/ZygiskFrida](https://github.com/lico-n/ZygiskFrida) | 939 | Zygisk-based frida-gadget injection |
| [ViRb3/magisk-frida](https://github.com/ViRb3/magisk-frida) | 1361 | frida-server on boot via Magisk |
| [Exo1i/MagiskHluda](https://github.com/Exo1i/MagiskHluda) | 362 | Anti-detection frida-server (Florida) |
| [Mino260806/PhantomMic](https://github.com/Mino260806/PhantomMic) | 66 | LSPosed mic injection (working WhatsApp example!) |
| [djkcyl/SoundIntact](https://github.com/djkcyl/SoundIntact) | 5 | LSPosed audio routing hooks |
| [hackcatml/zygisk-gadget](https://github.com/hackcatml/zygisk-gadget) | 83 | Simpler zygisk gadget loader |
| [ksg97031/frida-gadget](https://github.com/ksg97031/frida-gadget) | 395 | APK gadget injection tool |
| [qiang/Riru-ModuleFridaGadget](https://github.com/qiang/Riru-ModuleFridaGadget) | 177 | Riru-based gadget (ScriptDirectory mode, production use) |
| [NickstaDB/patch-apk](https://github.com/NickstaDB/patch-apk) | 410 | APK patcher (archived) |
