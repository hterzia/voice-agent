# WhatsApp VoIP AudioTrack/AudioRecord Filtering: Deep Research

How to correctly identify and filter WhatsApp's VoIP call audio instances from its non-call audio (notifications, media, ringtones) when hooking on Android.

**Problem**: WhatsApp creates multiple AudioTrack and AudioRecord instances throughout its lifecycle. Only the VoIP call audio should be hooked. Hooking the wrong instance means capturing notification sounds or injecting into a media player.

---

## Table of Contents
1. [AudioTrack/AudioRecord Attributes for VoIP](#1-audiotrackaudidorecord-attributes-for-voip)
2. [Hooking AudioTrack Constructor to Track Instances](#2-hooking-audiotrack-constructor-to-track-instances)
3. [Native-Level Identification](#3-native-level-identification)
4. [AudioManager/AudioPolicy Stream Identification](#4-audiomanageraudioplicy-stream-identification)
5. [Timing-Based Heuristics](#5-timing-based-heuristics)
6. [Frida-Specific Techniques](#6-frida-specific-techniques)
7. [PJSIP Internal Audio Path](#7-pjsip-internal-audio-path)
8. [Multiple Simultaneous Streams](#8-multiple-simultaneous-streams)
9. [Complete Production Frida Script](#9-complete-production-frida-script)

---

## 1. AudioTrack/AudioRecord Attributes for VoIP

### AudioAttributes Used by WhatsApp for Each Audio Type

WhatsApp uses different AudioAttributes for different audio streams. These are the primary discriminator for filtering:

| Audio Type | Usage | ContentType | Stream Type (legacy) | Sample Rate | Channels |
|---|---|---|---|---|---|
| **VoIP call playback** | `USAGE_VOICE_COMMUNICATION` (2) | `CONTENT_TYPE_SPEECH` (1) | `STREAM_VOICE_CALL` (0) | 48000 Hz* | Mono |
| **VoIP call capture** | N/A (AudioRecord) | N/A | N/A | 48000 Hz* | Mono |
| **Notification sounds** | `USAGE_NOTIFICATION` (5) | `CONTENT_TYPE_SONIFICATION` (4) | `STREAM_NOTIFICATION` (5) | 44100 Hz | Stereo |
| **Ringtone (incoming call)** | `USAGE_NOTIFICATION_RINGTONE` (6) | `CONTENT_TYPE_SONIFICATION` (4) | `STREAM_RING` (2) | 44100 Hz | Stereo |
| **Media playback** | `USAGE_MEDIA` (1) | `CONTENT_TYPE_MUSIC` (2) | `STREAM_MUSIC` (3) | 44100/48000 Hz | Stereo |
| **Voice message preview** | `USAGE_MEDIA` (1) | `CONTENT_TYPE_SPEECH` (1) | `STREAM_MUSIC` (3) | Varies | Mono |
| **DTMF tones** | `USAGE_VOICE_COMMUNICATION_SIGNALLING` (3) | `CONTENT_TYPE_SONIFICATION` (4) | `STREAM_DTMF` (8) | 8000 Hz | Mono |

*WhatsApp's VoIP uses Opus codec internally at 8-16 kHz, but Android's audio pipeline typically resamples to the device's native rate (usually 48 kHz) before the AudioTrack. The actual AudioTrack may be created at 48 kHz even though the source codec is 16 kHz.

### AudioRecord Source for VoIP Capture

For microphone capture during a call, WhatsApp uses:
- **AudioSource**: `VOICE_COMMUNICATION` (7) -- this is the key identifier
- Regular mic capture (voice messages etc.) uses `MIC` (1) or `DEFAULT` (0)

```
AudioSource enum values:
  DEFAULT = 0
  MIC = 1
  VOICE_UPLINK = 2        (telephony only)
  VOICE_DOWNLINK = 3      (telephony only)
  VOICE_CALL = 4           (telephony only)
  CAMCORDER = 5
  VOICE_RECOGNITION = 6
  VOICE_COMMUNICATION = 7  <-- WhatsApp VoIP uses this
  UNPROCESSED = 9
  VOICE_PERFORMANCE = 10
```

### The Definitive Filter

The single most reliable way to identify WhatsApp's VoIP audio:

**For AudioTrack (downlink/playback)**:
```
usage == USAGE_VOICE_COMMUNICATION (2)
```
This is necessary AND sufficient. No other WhatsApp audio uses this usage value.

**For AudioRecord (uplink/capture)**:
```
audioSource == VOICE_COMMUNICATION (7)
```

### Earpiece vs Speakerphone

When the user switches between earpiece and speakerphone during a call:
- The AudioAttributes do NOT change (still `USAGE_VOICE_COMMUNICATION`)
- The AudioManager routing changes (different output device)
- WhatsApp may destroy and recreate the AudioTrack with different buffer parameters
- The same filtering criteria applies regardless of output device

### AudioFormat Details

WhatsApp VoIP AudioTrack format:
```
Encoding: ENCODING_PCM_16BIT (2)     -- 16-bit signed PCM
Channel:  CHANNEL_OUT_MONO (0x4)     -- single channel
Rate:     48000 Hz (typical)          -- device native rate
```

WhatsApp VoIP AudioRecord format:
```
Encoding: ENCODING_PCM_16BIT (2)
Channel:  CHANNEL_IN_MONO (0x10)
Rate:     48000 Hz (typical)
Source:   VOICE_COMMUNICATION (7)
```

---

## 2. Hooking AudioTrack Constructor to Track Instances

### Strategy: Build a Registry of Active Instances

Hook all AudioTrack constructors to tag each instance as it is created. Maintain a set of "VoIP instances" that we care about. When `write()` is called, check if `this` is in our VoIP set.

### Hooking All Constructor Overloads

AudioTrack has three public constructors:

```java
// Constructor 1: Legacy (deprecated)
AudioTrack(int streamType, int sampleRateInHz, int channelConfig,
           int audioFormat, int bufferSizeInBytes, int mode)

// Constructor 2: Legacy with session ID (deprecated)
AudioTrack(int streamType, int sampleRateInHz, int channelConfig,
           int audioFormat, int bufferSizeInBytes, int mode, int sessionId)

// Constructor 3: Modern (AudioAttributes-based)
AudioTrack(AudioAttributes attributes, AudioFormat format,
           int bufferSizeInBytes, int mode, int sessionId)
```

### Frida Script: Constructor Hook Registry

```javascript
'use strict';

// Registry of VoIP AudioTrack/AudioRecord instances
const voipTracks = new Set();     // AudioTrack instances for VoIP playback
const voipRecords = new Set();    // AudioRecord instances for VoIP capture
const trackInfo = new Map();      // instance -> metadata

Java.perform(function() {
    const AudioTrack = Java.use('android.media.AudioTrack');
    const AudioRecord = Java.use('android.media.AudioRecord');
    const AudioAttributes = Java.use('android.media.AudioAttributes');
    const AudioFormat = Java.use('android.media.AudioFormat');

    // ---- AudioTrack Constructor 3 (modern, AudioAttributes-based) ----
    // This is the one WhatsApp uses for VoIP on modern Android
    AudioTrack.$init.overload(
        'android.media.AudioAttributes',
        'android.media.AudioFormat',
        'int', 'int', 'int'
    ).implementation = function(attrs, format, bufSize, mode, sessionId) {
        const usage = attrs.getUsage();
        const contentType = attrs.getContentType();
        const sampleRate = format.getSampleRate();
        const channelCount = format.getChannelCount();
        const encoding = format.getEncoding();

        this.$init(attrs, format, bufSize, mode, sessionId);

        const info = {
            usage: usage,
            contentType: contentType,
            sampleRate: sampleRate,
            channelCount: channelCount,
            encoding: encoding,
            bufferSize: bufSize,
            sessionId: sessionId,
            createdAt: Date.now(),
            isVoIP: (usage === 2) // USAGE_VOICE_COMMUNICATION
        };
        trackInfo.set(this.hashCode(), info);

        if (usage === 2) { // USAGE_VOICE_COMMUNICATION
            voipTracks.add(this.hashCode());
            console.log('[VOIP-TRACK] Created VoIP AudioTrack:' +
                ' rate=' + sampleRate +
                ' ch=' + channelCount +
                ' enc=' + encoding +
                ' buf=' + bufSize +
                ' session=' + sessionId);
        } else {
            console.log('[NON-VOIP] AudioTrack created:' +
                ' usage=' + usage +
                ' contentType=' + contentType +
                ' rate=' + sampleRate);
        }
    };

    // ---- AudioTrack Constructor 1 (legacy, stream type) ----
    AudioTrack.$init.overload(
        'int', 'int', 'int', 'int', 'int', 'int'
    ).implementation = function(streamType, sampleRate, channelConfig,
                                audioFormat, bufSize, mode) {
        this.$init(streamType, sampleRate, channelConfig,
                   audioFormat, bufSize, mode);

        const info = {
            streamType: streamType,
            sampleRate: sampleRate,
            channelConfig: channelConfig,
            encoding: audioFormat,
            bufferSize: bufSize,
            createdAt: Date.now(),
            // STREAM_VOICE_CALL = 0
            isVoIP: (streamType === 0)
        };
        trackInfo.set(this.hashCode(), info);

        if (streamType === 0) { // STREAM_VOICE_CALL
            voipTracks.add(this.hashCode());
            console.log('[VOIP-TRACK] Legacy VoIP AudioTrack:' +
                ' streamType=' + streamType +
                ' rate=' + sampleRate);
        }
    };

    // ---- AudioTrack Constructor 2 (legacy with session) ----
    AudioTrack.$init.overload(
        'int', 'int', 'int', 'int', 'int', 'int', 'int'
    ).implementation = function(streamType, sampleRate, channelConfig,
                                audioFormat, bufSize, mode, sessionId) {
        this.$init(streamType, sampleRate, channelConfig,
                   audioFormat, bufSize, mode, sessionId);

        const info = {
            streamType: streamType,
            sampleRate: sampleRate,
            sessionId: sessionId,
            createdAt: Date.now(),
            isVoIP: (streamType === 0)
        };
        trackInfo.set(this.hashCode(), info);

        if (streamType === 0) {
            voipTracks.add(this.hashCode());
            console.log('[VOIP-TRACK] Legacy+session VoIP AudioTrack:' +
                ' streamType=' + streamType +
                ' session=' + sessionId);
        }
    };

    // ---- AudioTrack.release() -- clean up registry ----
    AudioTrack.release.implementation = function() {
        const hash = this.hashCode();
        voipTracks.delete(hash);
        trackInfo.delete(hash);
        this.release();
    };

    // ---- AudioRecord Constructor (modern) ----
    AudioRecord.$init.overload(
        'android.media.AudioAttributes',
        'android.media.AudioFormat',
        'int', 'int'
    ).implementation = function(attrs, format, bufSize, sessionId) {
        this.$init(attrs, format, bufSize, sessionId);

        // For AudioRecord, check the capture preset / source
        const source = this.getAudioSource();
        if (source === 7) { // VOICE_COMMUNICATION
            voipRecords.add(this.hashCode());
            console.log('[VOIP-RECORD] Created VoIP AudioRecord:' +
                ' source=' + source +
                ' rate=' + format.getSampleRate() +
                ' ch=' + format.getChannelCount());
        }
    };

    // ---- AudioRecord Legacy Constructor ----
    AudioRecord.$init.overload(
        'int', 'int', 'int', 'int', 'int'
    ).implementation = function(audioSource, sampleRate, channelConfig,
                                audioFormat, bufSize) {
        this.$init(audioSource, sampleRate, channelConfig,
                   audioFormat, bufSize);

        if (audioSource === 7) { // VOICE_COMMUNICATION
            voipRecords.add(this.hashCode());
            console.log('[VOIP-RECORD] Legacy VoIP AudioRecord:' +
                ' source=' + audioSource +
                ' rate=' + sampleRate);
        }
    };

    // ---- Now hook write() to only capture VoIP audio ----
    // Hook write(byte[], int, int)
    AudioTrack.write.overload('[B', 'int', 'int').implementation =
        function(audioData, offsetInBytes, sizeInBytes) {
            if (voipTracks.has(this.hashCode())) {
                // This is VoIP audio -- capture it
                // (send to pipe, socket, etc.)
            }
            return this.write(audioData, offsetInBytes, sizeInBytes);
        };

    // Hook write(short[], int, int)
    AudioTrack.write.overload('[S', 'int', 'int').implementation =
        function(audioData, offsetInShorts, sizeInShorts) {
            if (voipTracks.has(this.hashCode())) {
                // VoIP audio
            }
            return this.write(audioData, offsetInShorts, sizeInShorts);
        };

    // Hook write(float[], int, int, int)
    AudioTrack.write.overload('[F', 'int', 'int', 'int').implementation =
        function(audioData, offsetInFloats, sizeInFloats, writeMode) {
            if (voipTracks.has(this.hashCode())) {
                // VoIP audio
            }
            return this.write(audioData, offsetInFloats,
                              sizeInFloats, writeMode);
        };

    // Hook write(ByteBuffer, int, int)
    AudioTrack.write.overload(
        'java.nio.ByteBuffer', 'int', 'int'
    ).implementation = function(audioData, sizeInBytes, writeMode) {
        if (voipTracks.has(this.hashCode())) {
            // VoIP audio
        }
        return this.write(audioData, sizeInBytes, writeMode);
    };

    console.log('[+] AudioTrack/AudioRecord constructor hooks installed');
    console.log('[+] write() hooks with VoIP filtering active');
});
```

### Getting Session ID, Stream Type, and Audio Session

From a live AudioTrack instance, these Java methods are available:

```javascript
// On any AudioTrack instance 'track':
track.getAudioSessionId()    // int: shared audio session ID
track.getStreamType()        // int: legacy stream type (deprecated but works)
track.getSampleRate()        // int: sample rate in Hz
track.getChannelCount()      // int: number of channels
track.getPlayState()         // int: 1=STOPPED, 2=PAUSED, 3=PLAYING
track.getState()             // int: 0=UNINITIALIZED, 1=INITIALIZED
track.getAudioFormat()       // int: encoding (2=PCM_16BIT, 3=PCM_8BIT, 4=PCM_FLOAT)
track.getBufferSizeInFrames() // int: buffer size
track.getAudioAttributes()   // AudioAttributes object (API 29+, hidden before)
```

For AudioRecord:
```javascript
record.getAudioSource()      // int: 7=VOICE_COMMUNICATION, 1=MIC, etc.
record.getSampleRate()       // int
record.getChannelCount()     // int
record.getState()            // int
record.getAudioSessionId()   // int
```

---

## 3. Native-Level Identification

### The Native AudioTrack in libaudioclient.so

Every Java `AudioTrack` and `AudioRecord` ultimately delegates to C++ counterparts in `libaudioclient.so`. The native `android::AudioTrack` class stores attributes in member variables.

### Key Member Variables (from AOSP AudioTrack.h)

```cpp
class AudioTrack {
    // ...
    audio_attributes_t  mAttributes;       // usage, content_type, source, flags, tags
    audio_stream_type_t mStreamType;       // AUDIO_STREAM_VOICE_CALL (0), etc.
    audio_stream_type_t mOriginalStreamType;
    audio_session_t     mSessionId;
    uint32_t            mSampleRate;
    uint32_t            mChannelCount;
    audio_channel_mask_t mChannelMask;
    audio_format_t      mFormat;           // AUDIO_FORMAT_PCM_16_BIT, etc.
    audio_output_flags_t mFlags;
    transfer_type       mTransfer;         // TRANSFER_CALLBACK, TRANSFER_SYNC, etc.
    State               mState;            // STATE_ACTIVE, STATE_STOPPED, etc.
    // ...
};
```

### The audio_attributes_t Struct

Defined in `system/audio.h`:

```c
typedef struct {
    audio_content_type_t content_type;     // offset 0:  4 bytes
    audio_usage_t        usage;            // offset 4:  4 bytes
    audio_source_t       source;           // offset 8:  4 bytes
    audio_flags_mask_t   flags;            // offset 12: 4 bytes
    char tags[AUDIO_ATTRIBUTES_TAGS_MAX_SIZE]; // offset 16: 256 bytes
} audio_attributes_t;                      // total: 272 bytes
```

Enum values:
```c
// audio_usage_t
AUDIO_USAGE_UNKNOWN = 0
AUDIO_USAGE_MEDIA = 1
AUDIO_USAGE_VOICE_COMMUNICATION = 2        // <-- VoIP
AUDIO_USAGE_VOICE_COMMUNICATION_SIGNALLING = 3
AUDIO_USAGE_ALARM = 4
AUDIO_USAGE_NOTIFICATION = 5
AUDIO_USAGE_NOTIFICATION_TELEPHONY_RINGTONE = 6
AUDIO_USAGE_GAME = 14
AUDIO_USAGE_ASSISTANT = 16

// audio_content_type_t
AUDIO_CONTENT_TYPE_UNKNOWN = 0
AUDIO_CONTENT_TYPE_SPEECH = 1              // <-- VoIP
AUDIO_CONTENT_TYPE_MUSIC = 2
AUDIO_CONTENT_TYPE_MOVIE = 3
AUDIO_CONTENT_TYPE_SONIFICATION = 4

// audio_stream_type_t
AUDIO_STREAM_VOICE_CALL = 0               // <-- Maps from USAGE_VOICE_COMMUNICATION
AUDIO_STREAM_SYSTEM = 1
AUDIO_STREAM_RING = 2
AUDIO_STREAM_MUSIC = 3
AUDIO_STREAM_ALARM = 4
AUDIO_STREAM_NOTIFICATION = 5
AUDIO_STREAM_DTMF = 8
```

### Reading Attributes from Native AudioTrack* in a Hook

The problem: `mAttributes` has no public getter in native AudioTrack. It is a private member. But we can read it from the `this` pointer if we know the offset.

**WARNING**: Member offsets vary between Android versions and architectures (arm64 vs arm32). You must determine the offset empirically for your target device.

#### Method 1: Use streamType() Getter (Safe)

The native AudioTrack exposes `streamType()` as a public method. This is the safest native-level check:

```javascript
// In a native Interceptor.attach on AudioTrack::write
Interceptor.attach(writeAddr, {
    onEnter: function(args) {
        const thisPtr = args[0]; // AudioTrack* this

        // Call streamType() on the AudioTrack instance
        // First find the vtable entry or the exported symbol
        const streamTypeFunc = new NativeFunction(
            Module.findExportByName('libaudioclient.so',
                '_ZNK7android10AudioTrack10streamTypeEv'),
            'int', ['pointer']
        );
        const streamType = streamTypeFunc(thisPtr);

        // AUDIO_STREAM_VOICE_CALL = 0
        if (streamType === 0) {
            // This is VoIP audio
            const buffer = args[1];
            const size = args[2].toInt32();
            // ... capture the buffer ...
        }
    }
});
```

#### Method 2: Read mAttributes Directly (Fragile but Complete)

```javascript
// Determine mAttributes offset empirically by hooking AudioTrack::set()
// and comparing known values. Typical offsets on Android 13 arm64:
// mAttributes is often at offset ~168-200 bytes from this pointer,
// but this changes between Android versions.

// APPROACH: Hook set() to discover the offset at runtime
const setAddr = Module.findExportByName('libaudioclient.so',
    '_ZN7android10AudioTrack3setE19audio_stream_type_tjjjj13transfer_typePK20audio_offload_info_tRKNS_7content16AttributionSourceEPK18audio_attributes_tbi');

if (setAddr) {
    Interceptor.attach(setAddr, {
        onEnter: function(args) {
            // pAttributes is typically the 10th or 11th argument
            // depending on Android version. It's audio_attributes_t*
            const pAttributes = args[10]; // adjust index per version
            if (!pAttributes.isNull()) {
                const contentType = pAttributes.readU32();        // offset 0
                const usage = pAttributes.add(4).readU32();       // offset 4
                console.log('[set] usage=' + usage +
                            ' contentType=' + contentType);

                // Now scan this pointer to find where these values
                // get stored, to determine the mAttributes offset
                const thisPtr = args[0];
                // ... scan memory after set() completes ...
            }
        }
    });
}
```

#### Method 3: Hook at set() Time and Tag the Pointer

The most practical native approach: hook `AudioTrack::set()`, check the `pAttributes` parameter, and if it is VOICE_COMMUNICATION, record the `this` pointer in a native Set. Then in the `write()` hook, check if `this` is in the set.

```javascript
'use strict';

const voipNativeTracks = {};

// Hook AudioTrack::set() to identify VoIP instances
// Mangled name varies by Android version. This is Android 10+ arm64.
const setSymbols = [
    // Android 10-12:
    '_ZN7android10AudioTrack3setE19audio_stream_type_tjjj15audio_format_tj13transfer_typePK20audio_offload_info_tRKNS_7content16AttributionSourceEPK18audio_attributes_tbbi',
    // Simpler overload:
    '_ZN7android10AudioTrack3setE19audio_stream_type_tjjjj13transfer_typePK20audio_offload_info_tRKNS_7content16AttributionSourceEPK18audio_attributes_tbi',
];

let setAddr = null;
for (const sym of setSymbols) {
    setAddr = Module.findExportByName('libaudioclient.so', sym);
    if (setAddr) {
        console.log('[+] Found AudioTrack::set at ' + setAddr + ' (' + sym + ')');
        break;
    }
}

// If exact symbol not found, scan exports
if (!setAddr) {
    const exports = Module.enumerateExportsSync('libaudioclient.so');
    for (const exp of exports) {
        if (exp.name.indexOf('AudioTrack') !== -1 &&
            exp.name.indexOf('set') !== -1 &&
            exp.name.indexOf('audio_attributes') !== -1) {
            setAddr = exp.address;
            console.log('[+] Found AudioTrack::set via scan: ' + exp.name);
            break;
        }
    }
}

if (setAddr) {
    Interceptor.attach(setAddr, {
        onEnter: function(args) {
            this.thisPtr = args[0];
            // Find pAttributes -- scan args for audio_attributes_t*
            // The pAttributes arg is usually one of the later arguments.
            // We can identify it by checking if the memory it points to
            // contains plausible usage/contentType values.
            for (let i = 2; i < 15; i++) {
                try {
                    const candidate = args[i];
                    if (candidate.isNull()) continue;
                    const ct = candidate.readU32();
                    const us = candidate.add(4).readU32();
                    // Plausibility check
                    if (ct <= 4 && us <= 16 && (ct > 0 || us > 0)) {
                        this.usage = us;
                        this.contentType = ct;
                        break;
                    }
                } catch(e) { /* invalid pointer */ }
            }
        },
        onLeave: function(retval) {
            if (this.usage === 2) { // AUDIO_USAGE_VOICE_COMMUNICATION
                voipNativeTracks[this.thisPtr.toString()] = {
                    usage: this.usage,
                    contentType: this.contentType,
                    taggedAt: Date.now()
                };
                console.log('[VOIP] Tagged native AudioTrack: ' +
                            this.thisPtr);
            }
        }
    });
}

// Hook AudioTrack::write with VoIP filter
const writeSymbols = [
    '_ZN7android10AudioTrack5writeEPKvjb',   // 32-bit size_t
    '_ZN7android10AudioTrack5writeEPKvmb',   // 64-bit size_t
];

let writeAddr = null;
for (const sym of writeSymbols) {
    writeAddr = Module.findExportByName('libaudioclient.so', sym);
    if (writeAddr) break;
}

if (!writeAddr) {
    const exports = Module.enumerateExportsSync('libaudioclient.so');
    for (const exp of exports) {
        if (exp.name.indexOf('AudioTrack') !== -1 &&
            exp.name.indexOf('writeE') !== -1) {
            writeAddr = exp.address;
            console.log('[+] Found write via scan: ' + exp.name);
            break;
        }
    }
}

if (writeAddr) {
    Interceptor.attach(writeAddr, {
        onEnter: function(args) {
            const thisPtr = args[0].toString();
            if (voipNativeTracks[thisPtr]) {
                // THIS IS VOIP AUDIO
                const buffer = args[1];
                const size = args[2].toInt32();
                // ... capture ...
            }
        }
    });
    console.log('[+] Hooked AudioTrack::write at ' + writeAddr);
}
```

### Symbol Discovery Helper

When exact mangled names do not match, enumerate all relevant exports:

```javascript
function findAudioSymbols() {
    const lib = 'libaudioclient.so';
    const exports = Module.enumerateExportsSync(lib);
    const interesting = exports.filter(e =>
        e.name.indexOf('AudioTrack') !== -1 ||
        e.name.indexOf('AudioRecord') !== -1
    );

    console.log('=== AudioTrack/AudioRecord exports ===');
    for (const exp of interesting) {
        // Demangle if possible
        const demangled = DebugSymbol.fromAddress(exp.address);
        console.log(exp.type + ' ' + exp.name +
                    (demangled ? ' -> ' + demangled : ''));
    }

    // Specifically find write and set methods
    const writeExports = interesting.filter(e =>
        e.name.indexOf('write') !== -1 ||
        e.name.indexOf('set') !== -1 ||
        e.name.indexOf('obtainBuffer') !== -1 ||
        e.name.indexOf('streamType') !== -1
    );

    console.log('\n=== Key methods ===');
    for (const exp of writeExports) {
        console.log(exp.name + ' @ ' + exp.address);
    }
}

findAudioSymbols();
```

---

## 4. AudioManager/AudioPolicy Stream Identification

### AudioManager.getMode() -- Detect Active VoIP State

The simplest global check: WhatsApp sets `AudioManager.setMode(MODE_IN_COMMUNICATION)` when a VoIP call starts.

```javascript
Java.perform(function() {
    const Context = Java.use('android.content.Context');
    const AudioManager = Java.use('android.media.AudioManager');

    // Hook setMode to detect call start/end
    AudioManager.setMode.implementation = function(mode) {
        // MODE_NORMAL = 0
        // MODE_RINGTONE = 1
        // MODE_IN_CALL = 2 (telephony)
        // MODE_IN_COMMUNICATION = 3 (VoIP)
        console.log('[AudioManager] setMode(' + mode + ')');
        if (mode === 3) {
            console.log('[VOIP] Call STARTED (MODE_IN_COMMUNICATION)');
        } else if (mode === 0) {
            console.log('[VOIP] Call ENDED (MODE_NORMAL)');
        }
        this.setMode(mode);
    };

    // Proactive check
    function checkAudioMode() {
        Java.scheduleOnMainThread(function() {
            try {
                const ctx = Java.use('android.app.ActivityThread')
                    .currentApplication()
                    .getApplicationContext();
                const am = Java.cast(
                    ctx.getSystemService('audio'),
                    AudioManager
                );
                const mode = am.getMode();
                console.log('[Poll] AudioManager mode=' + mode +
                    (mode === 3 ? ' (IN_COMMUNICATION)' : ''));
            } catch(e) {}
        });
    }
});
```

### AudioPlaybackConfiguration -- Identify VoIP by PID/UID

`AudioManager.getActivePlaybackConfigurations()` returns live info about all active audio players on the device, including their AudioAttributes, PID, UID, and player type.

```javascript
Java.perform(function() {
    const AudioManager = Java.use('android.media.AudioManager');
    const AudioPlaybackConfiguration = Java.use(
        'android.media.AudioPlaybackConfiguration');

    function dumpActivePlayback() {
        Java.scheduleOnMainThread(function() {
            try {
                const ctx = Java.use('android.app.ActivityThread')
                    .currentApplication()
                    .getApplicationContext();
                const am = Java.cast(
                    ctx.getSystemService('audio'),
                    AudioManager
                );

                const configs = am.getActivePlaybackConfigurations();
                const count = configs.size();
                console.log('=== Active Playback Configurations (' +
                            count + ') ===');

                for (let i = 0; i < count; i++) {
                    const config = Java.cast(configs.get(i),
                        AudioPlaybackConfiguration);
                    const attrs = config.getAudioAttributes();
                    const usage = attrs.getUsage();
                    const contentType = attrs.getContentType();

                    // getClientPid() and getClientUid() are @SystemApi
                    // but accessible via reflection
                    let pid = -1, uid = -1;
                    try {
                        const getPid = config.getClass()
                            .getMethod('getClientPid');
                        getPid.setAccessible(true);
                        pid = getPid.invoke(config);

                        const getUid = config.getClass()
                            .getMethod('getClientUid');
                        getUid.setAccessible(true);
                        uid = getUid.invoke(config);
                    } catch(e) {}

                    const isVoIP = (usage === 2); // USAGE_VOICE_COMMUNICATION
                    console.log(
                        '  [' + i + '] usage=' + usage +
                        ' contentType=' + contentType +
                        ' pid=' + pid +
                        ' uid=' + uid +
                        (isVoIP ? ' <<< VOIP' : '')
                    );
                }
            } catch(e) {
                console.log('Error: ' + e);
            }
        });
    }

    // Register callback for real-time notifications
    // (requires running on main thread with Looper)
    function registerPlaybackCallback() {
        Java.scheduleOnMainThread(function() {
            try {
                const ctx = Java.use('android.app.ActivityThread')
                    .currentApplication()
                    .getApplicationContext();
                const am = Java.cast(
                    ctx.getSystemService('audio'),
                    AudioManager
                );
                const Handler = Java.use('android.os.Handler');
                const Looper = Java.use('android.os.Looper');
                const handler = Handler.$new(Looper.getMainLooper());

                const Callback = Java.use(
                    'android.media.AudioManager$AudioPlaybackCallback');
                const cb = Java.registerClass({
                    name: 'com.frida.PlaybackCallback',
                    superClass: Callback,
                    methods: {
                        onPlaybackConfigChanged: function(configs) {
                            console.log('[Callback] Playback config changed,' +
                                        ' count=' + configs.size());
                            dumpActivePlayback();
                        }
                    }
                });
                am.registerAudioPlaybackCallback(cb.$new(), handler);
                console.log('[+] AudioPlaybackCallback registered');
            } catch(e) {
                console.log('Callback registration failed: ' + e);
            }
        });
    }

    // Export for manual calling
    rpc.exports.dumpPlayback = dumpActivePlayback;
    rpc.exports.registerCallback = registerPlaybackCallback;
});
```

### dumpsys Commands During a WhatsApp Call

These commands show VoIP stream state from outside the app:

```bash
# Show audio mode (should be 3 = MODE_IN_COMMUNICATION during call)
adb shell dumpsys audio | grep -i "mode"

# Show active players with usage info
adb shell dumpsys audio | grep -A15 "PlaybackActivityMonitor"

# AudioFlinger active tracks with PID, session, and format details
adb shell dumpsys media.audio_flinger | grep -B2 -A10 "Active Tracks"

# Show all output threads and their tracks
adb shell dumpsys media.audio_flinger | grep -A30 "Thread\|Output thread"

# Show audio recording sessions
adb shell dumpsys audio | grep -A10 "Recording"

# Show audio focus stack (WhatsApp holds focus during calls)
adb shell dumpsys audio | grep -A20 "Audio Focus"
```

Expected output during a WhatsApp call:
```
Audio Mode: MODE_IN_COMMUNICATION
```

In the AudioFlinger output, look for tracks with:
```
stream type: AUDIO_STREAM_VOICE_CALL (0)
usage: USAGE_VOICE_COMMUNICATION (2)
```

---

## 5. Timing-Based Heuristics

### Stream Lifetime Characteristics

| Audio Type | Typical Duration | Creation Pattern |
|---|---|---|
| VoIP call AudioTrack | Minutes to hours | Created once at call start, lives until call ends |
| VoIP call AudioRecord | Minutes to hours | Created once at call start |
| Notification sound | 0.5 - 3 seconds | Created, played, released quickly |
| Ringtone | 5 - 30 seconds | Created when call arrives, released on answer/decline |
| Media playback | Variable | Created when playing voice message/video |
| DTMF tone | < 1 second | Very short, bursty |

### Data Rate Heuristics

VoIP audio has a characteristic continuous data rate:

```javascript
// Track write frequency per AudioTrack instance
const writeStats = {};

AudioTrack.write.overload('[B', 'int', 'int').implementation =
    function(data, offset, size) {
        const hash = this.hashCode();
        if (!writeStats[hash]) {
            writeStats[hash] = {
                firstWrite: Date.now(),
                writeCount: 0,
                totalBytes: 0,
                usage: -1
            };
            try {
                writeStats[hash].usage =
                    this.getAudioAttributes().getUsage();
            } catch(e) {}
        }

        const stats = writeStats[hash];
        stats.writeCount++;
        stats.totalBytes += size;

        // Every 100 writes, report stats
        if (stats.writeCount % 100 === 0) {
            const elapsed = (Date.now() - stats.firstWrite) / 1000;
            const bytesPerSec = stats.totalBytes / elapsed;
            const writesPerSec = stats.writeCount / elapsed;

            console.log('[Stats] hash=' + hash +
                ' usage=' + stats.usage +
                ' writes/s=' + writesPerSec.toFixed(1) +
                ' bytes/s=' + bytesPerSec.toFixed(0) +
                ' alive=' + elapsed.toFixed(1) + 's');

            // VoIP heuristic:
            // - Mono 16-bit 48kHz = 96000 bytes/sec
            // - Mono 16-bit 16kHz = 32000 bytes/sec
            // - Continuous writes (not bursty)
            // - Lives for > 10 seconds
            if (elapsed > 10 &&
                writesPerSec > 20 &&
                (bytesPerSec > 25000 && bytesPerSec < 200000)) {
                console.log('[HEURISTIC] Looks like VoIP audio!');
            }
        }

        return this.write(data, offset, size);
    };
```

### Buffer Size Heuristics

VoIP apps typically use small buffers for low latency:

```
VoIP typical buffer:     960 frames at 48kHz = 20ms
                         320 frames at 16kHz = 20ms
                         160 frames at 8kHz  = 20ms

Notification typical:    44100 frames (1 second) or larger
Media playback typical:  4096+ frames
```

The callback interval for VoIP is typically 10-20ms, while notification/media audio uses larger intervals (50-100ms+).

---

## 6. Frida-Specific Techniques

### Java.choose() -- Enumerate Live AudioTrack Instances on the Heap

Scan the Java heap to find all existing AudioTrack instances and classify them:

```javascript
Java.perform(function() {
    function enumerateAudioTracks() {
        console.log('=== Scanning heap for AudioTrack instances ===');
        Java.choose('android.media.AudioTrack', {
            onMatch: function(instance) {
                try {
                    const state = instance.getState();
                    const playState = instance.getPlayState();
                    const rate = instance.getSampleRate();
                    const channels = instance.getChannelCount();
                    const sessionId = instance.getAudioSessionId();
                    let usage = -1;
                    let contentType = -1;

                    try {
                        const attrs = instance.getAudioAttributes();
                        usage = attrs.getUsage();
                        contentType = attrs.getContentType();
                    } catch(e) {
                        // getAudioAttributes() may not be available
                        // on older API levels
                    }

                    // Fallback: try getStreamType()
                    let streamType = -1;
                    try {
                        streamType = instance.getStreamType();
                    } catch(e) {}

                    const isVoIP = (usage === 2) ||
                                   (streamType === 0);
                    const playStateStr = ['', 'STOPPED', 'PAUSED',
                                          'PLAYING'][playState] || '?';

                    console.log(
                        '  AudioTrack hash=' + instance.hashCode() +
                        ' state=' + (state === 1 ? 'INIT' : 'UNINIT') +
                        ' playState=' + playStateStr +
                        ' usage=' + usage +
                        ' contentType=' + contentType +
                        ' streamType=' + streamType +
                        ' rate=' + rate +
                        ' ch=' + channels +
                        ' session=' + sessionId +
                        (isVoIP ? ' <<< VOIP' : '')
                    );
                } catch(e) {
                    console.log('  AudioTrack (error reading: ' + e + ')');
                }
            },
            onComplete: function() {
                console.log('=== Heap scan complete ===');
            }
        });
    }

    function enumerateAudioRecords() {
        console.log('=== Scanning heap for AudioRecord instances ===');
        Java.choose('android.media.AudioRecord', {
            onMatch: function(instance) {
                try {
                    const source = instance.getAudioSource();
                    const rate = instance.getSampleRate();
                    const channels = instance.getChannelCount();
                    const state = instance.getState();
                    const isVoIP = (source === 7);

                    console.log(
                        '  AudioRecord hash=' + instance.hashCode() +
                        ' source=' + source +
                        ' rate=' + rate +
                        ' ch=' + channels +
                        ' state=' + state +
                        (isVoIP ? ' <<< VOIP' : '')
                    );
                } catch(e) {}
            },
            onComplete: function() {
                console.log('=== Heap scan complete ===');
            }
        });
    }

    // Export for manual triggering
    rpc.exports.enumTracks = enumerateAudioTracks;
    rpc.exports.enumRecords = enumerateAudioRecords;

    // Auto-scan on load
    setTimeout(enumerateAudioTracks, 1000);
    setTimeout(enumerateAudioRecords, 2000);
});
```

### Hooking getPlayState() to Find Active Tracks

```javascript
Java.perform(function() {
    const AudioTrack = Java.use('android.media.AudioTrack');

    // Find which track transitions to PLAYING state
    AudioTrack.play.implementation = function() {
        let usage = -1;
        try {
            usage = this.getAudioAttributes().getUsage();
        } catch(e) {}

        console.log('[play()] hash=' + this.hashCode() +
                    ' usage=' + usage +
                    ' rate=' + this.getSampleRate());

        if (usage === 2) {
            console.log('[VOIP] VoIP AudioTrack started playing!');
        }
        this.play();
    };

    AudioTrack.stop.implementation = function() {
        let usage = -1;
        try {
            usage = this.getAudioAttributes().getUsage();
        } catch(e) {}

        if (usage === 2) {
            console.log('[VOIP] VoIP AudioTrack stopped!');
        }
        this.stop();
    };

    AudioTrack.pause.implementation = function() {
        let usage = -1;
        try {
            usage = this.getAudioAttributes().getUsage();
        } catch(e) {}

        if (usage === 2) {
            console.log('[VOIP] VoIP AudioTrack paused (hold?)');
        }
        this.pause();
    };
});
```

### Selective Interceptor Based on Instance

For native hooks where you need per-instance filtering, the pattern is:

```javascript
// Maintain a native pointer set
const voipTrackPtrs = new Set();

// Tag at construction/set time
Interceptor.attach(setAddr, {
    onEnter: function(args) {
        this.thisPtr = args[0];
        // ... identify VoIP from attributes ...
    },
    onLeave: function(retval) {
        if (isVoIP) {
            voipTrackPtrs.add(this.thisPtr.toString());
        }
    }
});

// Filter at write time
Interceptor.attach(writeAddr, {
    onEnter: function(args) {
        if (voipTrackPtrs.has(args[0].toString())) {
            // Process VoIP audio only
        }
        // else: skip silently (notification, media, etc.)
    }
});
```

---

## 7. PJSIP Internal Audio Path

### Which API Does WhatsApp/PJSIP Use?

PJSIP supports three Android audio backends:

| Backend | Library | Default? | When Used |
|---|---|---|---|
| **JNI** (`android_jni_dev.c`) | Java AudioTrack/AudioRecord via JNI | Yes (historically) | Android 7+ |
| **OpenSL ES** (`opensl_dev.c`) | `libOpenSLES.so` | No (deprecated) | Older Android |
| **Oboe** (`oboe_dev.cpp`) | Oboe -> AAudio or OpenSL ES | Yes (modern) | Android 8.1+ |

**WhatsApp's current behavior (2025-2026)**:

WhatsApp bundles its own modified PJSIP inside `libwhatsapp.so`. Based on reverse engineering:
- On Android 8.1+ (API 27+): Likely uses Oboe/AAudio path for lowest latency
- On older devices: Falls back to JNI (Java AudioTrack/AudioRecord)
- The Oboe path calls AAudio when available, OpenSL ES otherwise

### PJSIP JNI Path (android_jni_dev.c)

When PJSIP uses the JNI backend, it creates Java AudioTrack/AudioRecord instances from C++:

```c
// AudioRecord creation in android_jni_dev.c
mic_source = 7;  // VOICE_COMMUNICATION (SDK > 10)

stream->record = (*jni_env)->NewObject(jni_env,
    stream->record_class,
    constructor_method,
    mic_source,           // 7 = VOICE_COMMUNICATION
    param->clock_rate,    // Sample rate (e.g., 16000)
    channelInCfg,         // CHANNEL_IN_MONO
    sampleFormat,         // ENCODING_PCM_16BIT
    inputBuffSizeRec);    // Buffer size

// AudioTrack creation
stream->track = (*jni_env)->NewObject(jni_env,
    stream->track_class,
    constructor_method,
    0,                    // STREAM_VOICE_CALL
    param->clock_rate,    // Sample rate
    channelOutCfg,        // CHANNEL_OUT_MONO
    sampleFormat,         // ENCODING_PCM_16BIT
    inputBuffSizePlay,    // Buffer size
    1);                   // MODE_STREAM
```

**Key insight**: When PJSIP uses JNI, our Java-level AudioTrack/AudioRecord hooks will catch these instances. The constructor parameters clearly identify them as VoIP (streamType=0, source=7).

### PJSIP Oboe Path (oboe_dev.cpp)

When PJSIP uses Oboe, audio goes directly through AAudio (C++ API), bypassing Java entirely:

```cpp
// From oboe_dev.cpp
oboe::AudioStreamBuilder sb;
sb.setUsage(oboe::Usage::VoiceCommunication);       // = 2
sb.setInputPreset(oboe::InputPreset::VoiceCommunication); // = 7
sb.setContentType(oboe::ContentType::Speech);        // = 1
sb.setChannelCount(stream->param.channel_count);     // usually 1
sb.setSampleRate(stream->param.clock_rate);           // 16000 or 48000
sb.setFormat(oboe::AudioFormat::I16);                // PCM 16-bit
sb.setPerformanceMode(oboe::PerformanceMode::LowLatency);
```

**Critical**: When WhatsApp uses the Oboe/AAudio path, Java-level hooks on AudioTrack constructors will NOT see the VoIP audio. The stream goes directly through native AAudio APIs.

### Hooking AAudio (for Oboe/AAudio path)

If WhatsApp uses AAudio directly, hook these functions in `libaaudio.so`:

```javascript
'use strict';

const voipAAudioStreams = new Set();

// Hook AAudioStreamBuilder_setUsage to identify VoIP stream builders
const setUsageAddr = Module.findExportByName('libaaudio.so',
    'AAudioStreamBuilder_setUsage');

if (setUsageAddr) {
    Interceptor.attach(setUsageAddr, {
        onEnter: function(args) {
            // args[0] = AAudioStreamBuilder*
            // args[1] = aaudio_usage_t (int32_t)
            const builder = args[0];
            const usage = args[1].toInt32();

            if (usage === 2) { // AAUDIO_USAGE_VOICE_COMMUNICATION
                console.log('[AAudio] Builder ' + builder +
                            ' setUsage(VOICE_COMMUNICATION)');
                // Tag this builder so we can tag the stream it creates
                this.isVoIP = true;
                this.builder = builder.toString();
            }
        }
    });
    console.log('[+] Hooked AAudioStreamBuilder_setUsage');
}

// Hook AAudioStreamBuilder_openStream to link builder -> stream
const openStreamAddr = Module.findExportByName('libaaudio.so',
    'AAudioStreamBuilder_openStream');

// Map builder ptr -> isVoIP
const voipBuilders = new Set();

if (setUsageAddr) {
    Interceptor.attach(setUsageAddr, {
        onEnter: function(args) {
            const usage = args[1].toInt32();
            if (usage === 2) {
                voipBuilders.add(args[0].toString());
            }
        }
    });
}

if (openStreamAddr) {
    Interceptor.attach(openStreamAddr, {
        onEnter: function(args) {
            this.builder = args[0].toString();
            this.streamPtrPtr = args[1]; // AAudioStream**
        },
        onLeave: function(retval) {
            if (voipBuilders.has(this.builder)) {
                // Read the stream pointer from the output param
                const streamPtr = this.streamPtrPtr.readPointer();
                voipAAudioStreams.add(streamPtr.toString());
                console.log('[AAudio] VoIP stream opened: ' + streamPtr);
                voipBuilders.delete(this.builder);
            }
        }
    });
    console.log('[+] Hooked AAudioStreamBuilder_openStream');
}

// Hook AAudioStream_write to capture VoIP audio
const streamWriteAddr = Module.findExportByName('libaaudio.so',
    'AAudioStream_write');

if (streamWriteAddr) {
    Interceptor.attach(streamWriteAddr, {
        onEnter: function(args) {
            // args[0] = AAudioStream*
            // args[1] = buffer (const void*)
            // args[2] = numFrames (int32_t)
            // args[3] = timeoutNanos (int64_t)
            const stream = args[0].toString();
            if (voipAAudioStreams.has(stream)) {
                const buffer = args[1];
                const numFrames = args[2].toInt32();
                // Capture the audio buffer here
                // numFrames * channelCount * bytesPerSample = buffer size
            }
        }
    });
    console.log('[+] Hooked AAudioStream_write');
}

// Hook AAudioStream_read for capture (mic) side
const streamReadAddr = Module.findExportByName('libaaudio.so',
    'AAudioStream_read');

if (streamReadAddr) {
    Interceptor.attach(streamReadAddr, {
        onLeave: function(retval) {
            // After read completes, the buffer contains mic audio
            // We can overwrite it with our AI audio for injection
        }
    });
}

// Also hook the callback mechanism (most VoIP apps use callbacks)
const setDataCallbackAddr = Module.findExportByName('libaaudio.so',
    'AAudioStreamBuilder_setDataCallback');

if (setDataCallbackAddr) {
    Interceptor.attach(setDataCallbackAddr, {
        onEnter: function(args) {
            // args[0] = builder
            // args[1] = callback function pointer
            // args[2] = userData
            const builder = args[0].toString();
            if (voipBuilders.has(builder)) {
                const callbackPtr = args[1];
                console.log('[AAudio] VoIP data callback set: ' +
                            callbackPtr);
                // We can replace this callback with our own wrapper
                // that intercepts the audio data
            }
        }
    });
}
```

### Hooking AAudio Data Callbacks (Intercept at Source)

If WhatsApp uses AAudio callbacks (likely for lowest latency), the audio never goes through `AAudioStream_write()` or `AAudioStream_read()`. Instead, AAudio calls a callback function directly. To intercept:

```javascript
// The callback signature is:
// aaudio_data_callback_result_t callback(
//     AAudioStream* stream, void* userData,
//     void* audioData, int32_t numFrames)

// Strategy: Replace the callback with our wrapper
const origCallbacks = {};

const setDataCallbackAddr = Module.findExportByName('libaaudio.so',
    'AAudioStreamBuilder_setDataCallback');

if (setDataCallbackAddr) {
    Interceptor.attach(setDataCallbackAddr, {
        onEnter: function(args) {
            const builder = args[0].toString();
            const origCallback = args[1];
            const userData = args[2];

            if (voipBuilders.has(builder)) {
                // Create a wrapper callback
                const wrappedCallback = new NativeCallback(
                    function(stream, ud, audioData, numFrames) {
                        // Call original callback first
                        const origFn = new NativeFunction(origCallback,
                            'int', ['pointer', 'pointer',
                                    'pointer', 'int']);
                        const result = origFn(stream, ud,
                                              audioData, numFrames);

                        // Now audioData contains the audio to be played
                        // (for output) or has been filled with mic data
                        // (for input). We can read or modify it here.

                        // For output (playback/downlink capture):
                        // Read audioData to capture remote party audio
                        // Size = numFrames * channelCount * 2 (16-bit)

                        // For input (mic/uplink injection):
                        // Overwrite audioData with our AI audio

                        return result;
                    },
                    'int', ['pointer', 'pointer', 'pointer', 'int']
                );

                // Replace the callback pointer
                args[1] = wrappedCallback;
                console.log('[AAudio] Wrapped VoIP data callback');
            }
        }
    });
}
```

### Hooking OpenSL ES (Legacy Fallback)

On older devices where Oboe falls back to OpenSL ES:

```javascript
// Hook the buffer queue callback registration
const registerCallbackAddr = Module.findExportByName(
    'libOpenSLES.so',
    'IBufferQueue_RegisterCallback'
);

// Or hook at the engine level
const createAudioPlayerAddr = Module.findExportByName(
    'libOpenSLES.so',
    'IEngine_CreateAudioPlayer'
);

// OpenSL ES uses SLDataSource/SLDataSink structures
// The stream type is embedded in the SLDataSource configuration
// but is harder to extract than with AAudio

// Simpler approach: Hook at libaudioclient.so level instead
// OpenSL ES ultimately creates an android::AudioTrack internally
// So the libaudioclient hooks will catch it regardless
```

**Practical recommendation**: Do NOT hook OpenSL ES directly. OpenSL ES internally creates `android::AudioTrack` objects through `libaudioclient.so`. The native `AudioTrack::set()` / `AudioTrack::write()` hooks in libaudioclient.so will catch OpenSL ES audio. This is true for both the OpenSL ES path and the direct Java path -- they all converge at libaudioclient.so.

### Decision Tree: Which Layer to Hook

```
WhatsApp audio
    |
    +-- PJSIP JNI backend (android_jni_dev.c)
    |     |
    |     +-- Java AudioTrack / AudioRecord
    |     |     |
    |     |     +-- JNI -> libaudioclient.so AudioTrack::write()
    |     |     |
    |     |     Hook at: Java level OR native libaudioclient level
    |     |
    |
    +-- PJSIP Oboe backend (oboe_dev.cpp)
          |
          +-- AAudio (Android 8.1+)
          |     |
          |     +-- libaaudio.so -> libaudioflinger -> HAL
          |     |
          |     Hook at: libaaudio.so level
          |     (Java hooks will NOT see this audio)
          |
          +-- OpenSL ES fallback (Android < 8.1)
                |
                +-- libOpenSLES.so -> libaudioclient.so -> libaudioflinger
                |
                Hook at: libaudioclient.so level (same as JNI path)

CONCLUSION: Hook at BOTH Java AND libaaudio.so levels to cover all paths.
            libaudioclient.so covers JNI + OpenSL ES paths.
            libaaudio.so covers the Oboe/AAudio direct path.
```

---

## 8. Multiple Simultaneous Streams

### Voice Message During a Call

If someone sends a voice message during an active call:
- The voice message is decoded and played through a separate AudioTrack
- The voice message AudioTrack uses `USAGE_MEDIA` (1), NOT `USAGE_VOICE_COMMUNICATION` (2)
- Our filter correctly ignores it because usage != 2

### Incoming Notification During a Call

- Notification sounds use `USAGE_NOTIFICATION` (5)
- Our filter correctly ignores them

### Group Calls

WhatsApp group calls use a server-side mixer. The client receives a single mixed audio stream from the server (all participants mixed together), not individual streams per participant. Therefore:
- Still only ONE AudioTrack with `USAGE_VOICE_COMMUNICATION`
- Still only ONE AudioRecord with source `VOICE_COMMUNICATION`
- No additional complexity for group calls

### Audio Focus During Calls

WhatsApp requests audio focus when a call starts:
```java
AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
    .setAudioAttributes(new AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build())
    .build();
```

`AUDIOFOCUS_GAIN_TRANSIENT` (not `GAIN_TRANSIENT_EXCLUSIVE`) means other apps can duck but are not silenced. This is why you can still hear notification sounds during a WhatsApp call, just quieter.

Hooking `requestAudioFocus` provides another signal for call start/end:

```javascript
Java.perform(function() {
    const AudioManager = Java.use('android.media.AudioManager');

    AudioManager.requestAudioFocus.overload(
        'android.media.AudioFocusRequest'
    ).implementation = function(request) {
        const attrs = request.getAudioAttributes();
        const usage = attrs.getUsage();

        if (usage === 2) {
            console.log('[VOIP] Audio focus requested for VoIP call');
        }

        return this.requestAudioFocus(request);
    };

    AudioManager.abandonAudioFocusRequest.implementation =
        function(request) {
            const attrs = request.getAudioAttributes();
            const usage = attrs.getUsage();

            if (usage === 2) {
                console.log('[VOIP] Audio focus abandoned (call ended?)');
            }

            return this.abandonAudioFocusRequest(request);
        };
});
```

### Earpiece/Speaker Switch Mid-Call

When the user toggles speakerphone:
1. WhatsApp calls `AudioManager.setSpeakerphoneOn(true/false)` (deprecated) or `AudioManager.setCommunicationDevice(device)`
2. The AudioTrack MAY be destroyed and recreated (depends on Android version and device)
3. If recreated, the constructor hook catches the new instance and tags it as VoIP
4. The new instance will have the same `USAGE_VOICE_COMMUNICATION` attribute

Hook the switch to be aware:
```javascript
Java.perform(function() {
    const AudioManager = Java.use('android.media.AudioManager');

    AudioManager.setSpeakerphoneOn.implementation = function(on) {
        console.log('[AudioManager] setSpeakerphoneOn(' + on + ')');
        this.setSpeakerphoneOn(on);
    };

    // Modern API (Android 12+)
    try {
        AudioManager.setCommunicationDevice.implementation =
            function(device) {
                console.log('[AudioManager] setCommunicationDevice(' +
                    device.getType() + ')');
                return this.setCommunicationDevice(device);
            };
    } catch(e) {}
});
```

---

## 9. Complete Production Frida Script

This combines all techniques into a single robust script that handles both Java and native paths:

```javascript
// whatsapp_voip_filter.js
// Complete VoIP AudioTrack/AudioRecord identification and filtering
// Covers: Java AudioTrack, native AudioTrack (libaudioclient), AAudio
'use strict';

// ================================================================
// State
// ================================================================
const State = {
    callActive: false,
    voipJavaTracks: new Set(),     // Java AudioTrack hashCodes
    voipJavaRecords: new Set(),    // Java AudioRecord hashCodes
    voipNativeTracks: new Set(),   // native AudioTrack* pointers
    voipAAudioStreams: new Set(),   // AAudioStream* pointers
    voipAAudioBuilders: new Set(), // AAudioStreamBuilder* pending
    stats: {
        downlinkBytes: 0,
        uplinkBytes: 0,
        downlinkWrites: 0,
        uplinkReads: 0
    }
};

// ================================================================
// Layer 1: Java-Level Hooks
// ================================================================
Java.perform(function() {
    const AudioTrack = Java.use('android.media.AudioTrack');
    const AudioRecord = Java.use('android.media.AudioRecord');
    const AudioManager = Java.use('android.media.AudioManager');

    // ---- Detect call start/end via AudioManager mode ----
    AudioManager.setMode.implementation = function(mode) {
        if (mode === 3 && !State.callActive) {
            State.callActive = true;
            console.log('[CALL] VoIP call STARTED');
        } else if (mode === 0 && State.callActive) {
            State.callActive = false;
            console.log('[CALL] VoIP call ENDED');
            console.log('[STATS] downlink=' +
                State.stats.downlinkBytes + ' bytes (' +
                State.stats.downlinkWrites + ' writes), uplink=' +
                State.stats.uplinkBytes + ' bytes (' +
                State.stats.uplinkReads + ' reads)');
            // Clear registries
            State.voipJavaTracks.clear();
            State.voipJavaRecords.clear();
        }
        this.setMode(mode);
    };

    // ---- AudioTrack modern constructor ----
    AudioTrack.$init.overload(
        'android.media.AudioAttributes', 'android.media.AudioFormat',
        'int', 'int', 'int'
    ).implementation = function(attrs, fmt, buf, mode, sess) {
        this.$init(attrs, fmt, buf, mode, sess);
        const usage = attrs.getUsage();
        if (usage === 2) {
            State.voipJavaTracks.add(this.hashCode());
            console.log('[JAVA] VoIP AudioTrack created: hash=' +
                this.hashCode() + ' rate=' + fmt.getSampleRate() +
                ' ch=' + fmt.getChannelCount() + ' session=' + sess);
        }
    };

    // ---- AudioTrack legacy constructors ----
    try {
        AudioTrack.$init.overload('int','int','int','int','int','int')
            .implementation = function(st,sr,cc,af,bs,m) {
                this.$init(st,sr,cc,af,bs,m);
                if (st === 0) { // STREAM_VOICE_CALL
                    State.voipJavaTracks.add(this.hashCode());
                    console.log('[JAVA] Legacy VoIP AudioTrack: rate=' + sr);
                }
            };
    } catch(e) {}

    try {
        AudioTrack.$init.overload('int','int','int','int','int','int','int')
            .implementation = function(st,sr,cc,af,bs,m,si) {
                this.$init(st,sr,cc,af,bs,m,si);
                if (st === 0) {
                    State.voipJavaTracks.add(this.hashCode());
                }
            };
    } catch(e) {}

    // ---- AudioTrack.release cleanup ----
    AudioTrack.release.implementation = function() {
        State.voipJavaTracks.delete(this.hashCode());
        this.release();
    };

    // ---- AudioTrack.write hooks (all overloads) ----
    function hookWrite(overloadSig, sizeArgIndex) {
        try {
            AudioTrack.write.overload.apply(AudioTrack.write, overloadSig)
                .implementation = function() {
                    const isVoIP = State.voipJavaTracks.has(this.hashCode());
                    const result = this.write.apply(this, arguments);
                    if (isVoIP && result > 0) {
                        State.stats.downlinkWrites++;
                        State.stats.downlinkBytes += result;
                        // TODO: Send arguments[0] (audio data) to pipe/socket
                    }
                    return result;
                };
        } catch(e) {}
    }

    hookWrite(['[B', 'int', 'int'], 2);
    hookWrite(['[S', 'int', 'int'], 2);
    hookWrite(['[F', 'int', 'int', 'int'], 2);
    hookWrite(['java.nio.ByteBuffer', 'int', 'int'], 1);

    // ---- AudioRecord constructors ----
    try {
        AudioRecord.$init.overload(
            'android.media.AudioAttributes', 'android.media.AudioFormat',
            'int', 'int'
        ).implementation = function(attrs, fmt, buf, sess) {
            this.$init(attrs, fmt, buf, sess);
            if (this.getAudioSource() === 7) {
                State.voipJavaRecords.add(this.hashCode());
                console.log('[JAVA] VoIP AudioRecord: rate=' +
                    fmt.getSampleRate());
            }
        };
    } catch(e) {}

    try {
        AudioRecord.$init.overload('int','int','int','int','int')
            .implementation = function(src,sr,cc,af,bs) {
                this.$init(src,sr,cc,af,bs);
                if (src === 7) {
                    State.voipJavaRecords.add(this.hashCode());
                    console.log('[JAVA] Legacy VoIP AudioRecord: rate=' + sr);
                }
            };
    } catch(e) {}

    // ---- AudioRecord.read hooks ----
    function hookRead(overloadSig) {
        try {
            AudioRecord.read.overload.apply(AudioRecord.read, overloadSig)
                .implementation = function() {
                    const result = this.read.apply(this, arguments);
                    if (State.voipJavaRecords.has(this.hashCode()) &&
                        result > 0) {
                        State.stats.uplinkReads++;
                        State.stats.uplinkBytes += result;
                        // TODO: Overwrite arguments[0] with AI audio
                        // for uplink injection
                    }
                    return result;
                };
        } catch(e) {}
    }

    hookRead(['[B', 'int', 'int']);
    hookRead(['[S', 'int', 'int']);
    hookRead(['java.nio.ByteBuffer', 'int']);

    // ---- Heap scan export ----
    rpc.exports.scan = function() {
        Java.perform(function() {
            console.log('\n=== LIVE AUDIO INSTANCES ===');
            Java.choose('android.media.AudioTrack', {
                onMatch: function(t) {
                    try {
                        const u = t.getAudioAttributes().getUsage();
                        const ps = t.getPlayState();
                        const r = t.getSampleRate();
                        const v = State.voipJavaTracks.has(t.hashCode());
                        console.log('  Track hash=' + t.hashCode() +
                            ' usage=' + u + ' play=' + ps +
                            ' rate=' + r + (v ? ' [VOIP]' : ''));
                    } catch(e) {}
                },
                onComplete: function() {}
            });
            Java.choose('android.media.AudioRecord', {
                onMatch: function(r) {
                    try {
                        const s = r.getAudioSource();
                        const sr = r.getSampleRate();
                        const v = State.voipJavaRecords.has(r.hashCode());
                        console.log('  Record hash=' + r.hashCode() +
                            ' source=' + s + ' rate=' + sr +
                            (v ? ' [VOIP]' : ''));
                    } catch(e) {}
                },
                onComplete: function() {
                    console.log('=== END ===\n');
                }
            });
        });
    };

    console.log('[+] Java-level hooks installed');
});

// ================================================================
// Layer 2: Native libaudioclient.so Hooks
// ================================================================

(function() {
    const lib = 'libaudioclient.so';
    if (!Process.findModuleByName(lib)) {
        console.log('[-] ' + lib + ' not loaded yet, skipping native hooks');
        return;
    }

    // Find write symbol
    let writeAddr = null;
    const writeCandidates = [
        '_ZN7android10AudioTrack5writeEPKvjb',
        '_ZN7android10AudioTrack5writeEPKvmb',
    ];
    for (const sym of writeCandidates) {
        writeAddr = Module.findExportByName(lib, sym);
        if (writeAddr) break;
    }

    // Find streamType getter
    const streamTypeAddr = Module.findExportByName(lib,
        '_ZNK7android10AudioTrack10streamTypeEv');

    if (writeAddr && streamTypeAddr) {
        const getStreamType = new NativeFunction(streamTypeAddr,
            'int', ['pointer']);

        Interceptor.attach(writeAddr, {
            onEnter: function(args) {
                const thisPtr = args[0];
                const streamType = getStreamType(thisPtr);

                // AUDIO_STREAM_VOICE_CALL = 0
                if (streamType === 0) {
                    if (!State.voipNativeTracks.has(thisPtr.toString())) {
                        State.voipNativeTracks.add(thisPtr.toString());
                        console.log('[NATIVE] VoIP AudioTrack::write ' +
                            'detected: ' + thisPtr);
                    }
                    const buffer = args[1];
                    const size = args[2].toInt32();
                    // TODO: Read buffer for downlink capture
                }
            }
        });
        console.log('[+] Native AudioTrack::write hooked at ' + writeAddr);
    } else {
        // Fallback: scan exports
        const exps = Module.enumerateExportsSync(lib);
        for (const e of exps) {
            if (e.name.indexOf('AudioTrack') !== -1 &&
                e.name.indexOf('write') !== -1) {
                console.log('[SCAN] ' + e.name + ' @ ' + e.address);
            }
        }
    }
})();

// ================================================================
// Layer 3: AAudio Hooks (for Oboe/AAudio path)
// ================================================================

(function() {
    const lib = 'libaaudio.so';
    if (!Process.findModuleByName(lib)) {
        console.log('[-] libaaudio.so not loaded, skipping AAudio hooks');
        return;
    }

    // Tag builders with VOICE_COMMUNICATION usage
    const setUsage = Module.findExportByName(lib,
        'AAudioStreamBuilder_setUsage');
    if (setUsage) {
        Interceptor.attach(setUsage, {
            onEnter: function(args) {
                if (args[1].toInt32() === 2) {
                    State.voipAAudioBuilders.add(args[0].toString());
                }
            }
        });
    }

    // Link builder -> stream
    const openStream = Module.findExportByName(lib,
        'AAudioStreamBuilder_openStream');
    if (openStream) {
        Interceptor.attach(openStream, {
            onEnter: function(args) {
                this.builder = args[0].toString();
                this.streamOut = args[1];
            },
            onLeave: function(retval) {
                if (State.voipAAudioBuilders.has(this.builder)) {
                    const stream = this.streamOut.readPointer();
                    State.voipAAudioStreams.add(stream.toString());
                    State.voipAAudioBuilders.delete(this.builder);
                    console.log('[AAUDIO] VoIP stream: ' + stream);
                }
            }
        });
    }

    // Hook AAudioStream_write for downlink capture
    const streamWrite = Module.findExportByName(lib,
        'AAudioStream_write');
    if (streamWrite) {
        Interceptor.attach(streamWrite, {
            onEnter: function(args) {
                if (State.voipAAudioStreams.has(args[0].toString())) {
                    const buf = args[1];
                    const frames = args[2].toInt32();
                    State.stats.downlinkWrites++;
                    // TODO: capture buf
                }
            }
        });
    }

    // Hook AAudioStream_read for uplink capture/injection
    const streamRead = Module.findExportByName(lib,
        'AAudioStream_read');
    if (streamRead) {
        Interceptor.attach(streamRead, {
            onLeave: function(retval) {
                // After read, buffer contains mic audio
                // Can overwrite for injection
            }
        });
    }

    // Hook AAudioStream_close for cleanup
    const streamClose = Module.findExportByName(lib,
        'AAudioStream_close');
    if (streamClose) {
        Interceptor.attach(streamClose, {
            onEnter: function(args) {
                const key = args[0].toString();
                if (State.voipAAudioStreams.has(key)) {
                    State.voipAAudioStreams.delete(key);
                    console.log('[AAUDIO] VoIP stream closed');
                }
            }
        });
    }

    console.log('[+] AAudio hooks installed');
})();

console.log('[*] WhatsApp VoIP filter script loaded');
console.log('[*] Waiting for call... (check with rpc.exports.scan())');
```

### Usage

```bash
# Start frida-server on rooted device
adb shell "su -c '/data/local/tmp/frida-server -D &'"

# Attach to WhatsApp
frida -U com.whatsapp -l whatsapp_voip_filter.js

# During a call, trigger a heap scan:
# In Frida REPL:
#   rpc.exports.scan()

# Or from Python:
# import frida
# session = frida.get_usb_device().attach('com.whatsapp')
# script = session.create_script(open('whatsapp_voip_filter.js').read())
# script.load()
# script.exports.scan()
```

---

## Key Takeaways

1. **Primary filter**: `USAGE_VOICE_COMMUNICATION` (2) for AudioTrack, `AudioSource.VOICE_COMMUNICATION` (7) for AudioRecord. This is the single most reliable discriminator.

2. **Hook at multiple layers**: WhatsApp may use Java AudioTrack (PJSIP JNI path) or AAudio directly (PJSIP Oboe path). Hook both to be safe.

3. **libaudioclient.so is the convergence point** for Java AudioTrack, OpenSL ES, and legacy paths. But AAudio bypasses it, going directly through libaaudio.so.

4. **Native `streamType()` getter** is the safest way to check at the C++ level. `AUDIO_STREAM_VOICE_CALL` (0) maps from `USAGE_VOICE_COMMUNICATION`.

5. **Group calls are simple**: WhatsApp mixes on the server side, so the client still has only one AudioTrack/AudioRecord pair.

6. **Voice messages, notifications, and ringtones** all use different usage values (1, 5, 6) and are automatically filtered out by the usage check.

7. **AudioManager.getMode() == MODE_IN_COMMUNICATION (3)** is a reliable global signal that a VoIP call is active, but does not identify which specific AudioTrack instance is the VoIP one.

8. **Timing heuristics are secondary**: VoIP audio is continuous (>10s lifetime, 30-50 writes/sec). Notifications are bursty (<3s). But attribute-based filtering is always preferred.

9. **Constructor hooks + registry pattern** is the cleanest architecture: tag instances at creation time based on attributes, then filter cheaply at write/read time using a Set lookup.
