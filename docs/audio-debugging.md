# Audio Debugging Guide

How to capture, analyze, and quantify voice-quality problems (stutter, gaps,
clipping, mid-speech pauses) in Orb and the phone gateway.

The audio observability code lives in `src/diagnostics/` — a low-level leaf
package that may import only numpy, the stdlib, and `src.audio.codec`. It never
imports the pipeline, products (web/telephony), or stage packages; higher layers
import *from* it. Everything here is **off by default** and gated so the live
hot path pays nothing when disabled.

> **Integrator TODO:** This guide is drafted ahead of full integration. Items
> marked `TODO(integrator)` depend on code that is still being wired in — verify
> and fill them once the analyzer and metrics endpoint land.

---

## 1. Audio capture tap (Orb / WebRTC)

The tap lives in `PlaybackAudioTrack` (`src/web/rtc.py:194`). It is **disabled
by default** — zero overhead when off. Enable it either way:

- **Marker directory:** create `/tmp/orb-audio-debug` (no env var, no restart of
  the unit file needed — the next call picks it up).
  ```bash
  mkdir -p /tmp/orb-audio-debug
  ```
- **Env var:** set `VA_DEBUG_AUDIO_DUMP` to any writable directory.
  ```bash
  VA_DEBUG_AUDIO_DUMP=/tmp/orb-audio-debug python -m src.web --port 8088
  ```

When enabled, each call **appends** two raw `float32` little-endian (`.f32`)
streams (mono, no header):

| File | Rate | What it is |
|------|------|------------|
| `orb_tts_24k.f32`    | 24000 Hz | The clean TTS feed, exactly as queued for playback. |
| `orb_emitted_48k.f32`| 48000 Hz | What the browser actually received — the resampled 48k stream **including underrun silence frames** padded in when the queue starved. |

Comparing the two isolates *where* a stutter comes from: if `orb_tts_24k` is
smooth but `orb_emitted_48k` has silence gaps, the synthesis was fine and the
problem is playback starvation (queue underrun / pacing), not TTS.

Files are flushed and closed on `PlaybackAudioTrack.stop()` (`src/web/rtc.py:259`).
They accumulate across calls — delete the directory between runs to keep streams
clean. Remove `/tmp/orb-audio-debug` (or unset the env var) to disable.

### Phone gateway (Twilio mulaw 8k bridge)

The Twilio bridge has the **same tap**, gated identically (`VA_DEBUG_AUDIO_DUMP`
env var *or* the `/tmp/orb-audio-debug` marker directory — both products read the
same switch, so enabling one enables both). It lives in the playback loop of
`TwilioCallBridge` (`src/telephony/transports/twilio/bridge.py`). When enabled,
each call **appends** two raw `float32` little-endian (`.f32`) streams (mono, no
header):

| File | Rate | What it is |
|------|------|------------|
| `phone_tts_24k.f32` | 24000 Hz | The clean TTS feed, exactly as pulled from the playback queue (pre-bridge). |
| `phone_sent_8k.f32` | 8000 Hz  | The post-resample 8 kHz PCM actually sent to Twilio (after the 24k→8k resampler, before mulaw encoding). |

Comparing the two isolates the bridge's downsample/mulaw path: if `phone_tts_24k`
is smooth but `phone_sent_8k` has artifacts, the resampler/pacing in the bridge
is the culprit, not synthesis. Files are flushed and closed on bridge teardown
(`TwilioCallBridge.stop()`). Analyze them with the same CLI:

```bash
.venv/bin/python -m src.diagnostics.audio_quality /tmp/orb-audio-debug/phone_tts_24k.f32 --rate 24000
.venv/bin/python -m src.diagnostics.audio_quality /tmp/orb-audio-debug/phone_sent_8k.f32 --rate 8000
```

The bridge also logs playback-underrun counters on teardown with a stable
`AUDIO_UNDERRUN` prefix (pacing resets + tail flushes — gaps where the playback
queue starved between TTS segments); the Orb track logs `AUDIO_UNDERRUN web
playback padded N silence frame(s)` on `stop()`. Grep server logs for
`AUDIO_UNDERRUN` to quantify starvation without enabling the tap.

---

## 2. Analyzer: `src.diagnostics.audio_quality`

Run the offline analyzer on any raw `.f32` (or WAV) capture:

```bash
.venv/bin/python -m src.diagnostics.audio_quality /tmp/orb-audio-debug/orb_tts_24k.f32 --rate 24000
.venv/bin/python -m src.diagnostics.audio_quality /tmp/orb-audio-debug/orb_emitted_48k.f32 --rate 48000
```

`--rate` must match the file (24000 for the Orb TTS feed, 48000 for the emitted
stream, 24000/8000 for the phone taps). Defaults to 24000. The only other flag is
`--gap-min-ms` (minimum silent-run duration to count as a mid-speech gap; default
60). The package exports `analyze`, `load_audio`, and `AudioQuality`
(`src/diagnostics/__init__.py`); `analyze(audio, sample_rate, gap_min_ms=60.0)`
returns an `AudioQuality` with `duration_s`, `peak`, `rms`, `clip_count`,
`clip_pct`, `gap_count`, `gap_total_s`, `gap_pct`, `gaps`, and a
`gaps_per_second` property.

### Reading the report

| Field | Meaning | Healthy |
|-------|---------|---------|
| **gaps per second** | Count of silence gaps (below a low RMS threshold) per second of audio. High on `orb_emitted_48k` but low on `orb_tts_24k` ⇒ playback starvation, not synthesis. | ~0 in the TTS feed |
| **clip percent** | Fraction of samples at/near full scale (|x| ≈ 1.0). Indicates the TTS or resampler is driving the signal into hard clipping (audible distortion / crackle). | < 0.1% |
| **mid-speech pauses** | Silence gaps that fall *inside* a speech region rather than at sentence boundaries — the signature of stutter. Distinguished from natural pauses by their position and short duration. | few / short |

Natural punctuation produces some internal silence; see §4 for expected levels.
Focus on mid-speech pauses and emitted-vs-fed gap deltas, not raw silence ratio.

---

## 3. Per-turn metrics

The orchestrator (`src/pipeline/orchestrator.py`) records one
`TurnMetrics` (`src/diagnostics/turn_metrics.py`) per completed turn, plus a
minimal `asr_empty=true` row for any turn skipped by the empty-ASR guard (§5).
Recording runs **after** the turn's audio is produced and is fully wrapped in
try/except, so it can never break a call. The `surface` field is `web` (Orb /
benchmark), `phone` (Twilio), or `native` (mic/speaker entrypoint).

Each conversation turn emits one JSON object (one line) to a JSONL file:

- Default path: `/tmp/voice-agent-metrics.jsonl`
- Override with env var `VA_METRICS_LOG=/path/to/file.jsonl`

Tail it live:

```bash
tail -f /tmp/voice-agent-metrics.jsonl | .venv/bin/python -m json.tool
```

A read-only endpoint exposes the most recent turns (the in-process ring buffer,
newest last) over HTTP. **Both products serve it** at the same path:

```bash
curl -sk https://localhost:8088/debug/metrics | python -m json.tool   # Orb
curl -sk https://localhost:8090/debug/metrics | python -m json.tool   # phone gateway
```

The endpoint returns a JSON array of turn objects (the same shape as the JSONL
lines). It reflects the ring buffer (last 50 turns by default), independent of
the file log.

A second endpoint returns an **aggregate summary** over the same ring buffer
(`MetricsSink.summary()` in `src/diagnostics/turn_metrics.py`): p50/p95 for
latency fields, per-turn rates (`empty_asr_rate`, `dropped_non_english_rate`,
`backchannel_rate`, `interrupt_rate`, `underrun_turn_rate`), `n_turns`, and
`n_turns_by_surface`. Useful for a quick health read without eyeballing rows:

```bash
curl -sk https://localhost:8088/debug/metrics/summary | python -m json.tool   # Orb
curl -sk https://localhost:8090/debug/metrics/summary | python -m json.tool   # phone gateway
```

### Metric reference

Exact field keys (all optional; a producer fills only what it measured):

| Field | Meaning | Healthy range |
|-------|---------|---------------|
| `ttfa_ms` (time to first audio) | **Milliseconds** from end of user speech (ASR done) to the first TTS sample reaching playback. The headline latency number. | ~300–800 ms |
| `total_ms` | **Milliseconds** for the whole tracked turn (first latency mark → last). | — |
| `llm_first_token_ms` | Milliseconds from LLM request start to first streamed token. | — |
| `llm_total_ms` | Approx LLM contribution (start → first TTS audio; no explicit LLM-end mark exists). | — |
| `llm_chars` | Characters in the full LLM response for the turn. | — |
| `tts_synth_calls` | Number of `synthesize_stream` invocations (text flushes) in the turn. | — |
| `tts_audio_s` | Seconds of TTS audio produced this turn. | — |
| `tts_gap_pct` | Percent of the turn's audio timeline that was mid-speech silence gaps (starvation, not punctuation). High ⇒ stutter. | < 5% |
| `tts_gap_count` | Count of mid-speech gaps in the turn's TTS audio. | few |
| `tts_peak` / `tts_clip_pct` | Peak sample level / percent of clipped samples in the turn's TTS audio. | peak < 1.0, clip < 0.1% |
| `asr_empty` | Whether ASR returned an empty transcript for the turn (true = nothing recognized; spurious VAD trigger or dead mic — see §5). | false |
| `asr_detected_lang` | Language ASR detected for the utterance, *if the provider exposes it via `get_timings()`* (Qwen3ASR does not today, so this is usually `null`). | expected locale (e.g. `en`) |

Other always-present fields: `turn_id` (currently `null`), `ts` (epoch
seconds), `surface` (`web`/`phone`/`native`). `playback_underruns` is reserved in
the schema but not wired across object boundaries — playback starvation is logged
separately with the `AUDIO_UNDERRUN` prefix (see §1) rather than threaded into
each turn record.

---

## 4. Voice facts

- **Production base voice is now the stock voice `aiden` on port 8014**
  (TTS-stock, built-in voices). This is the default after commit `74253348d`.
- The **custom LoRA voice `hrag` on port 8013 is deferred** — not on the default
  path. Voices in `LORA_VOICES` still route to `:8013`; everything else to the
  stock server `:8014` (see `src/tts/factory.py`).
- **Roughly 15–20% internal silence is expected and partly natural** — sentence
  and clause punctuation produce real pauses. Do not chase silence ratio alone;
  a turn can be ~15–20% silence and sound perfectly smooth. The stutter signal
  is **mid-speech pauses** (§2) and a gap delta between the clean TTS feed and
  the emitted stream (§1), not total silence.

---

## 5. Empty-ASR guard

Qwen3-ASR occasionally returns an **empty string** — usually when it mis-detects
the language on short or ambiguous audio. Before this guard, a spurious VAD
trigger that produced an empty transcript would still start an LLM turn on
nothing, and the agent could go dead. The orchestrator's VAD/ASR loop
(`src/pipeline/orchestrator.py`) now drops any transcript that is empty or
whitespace-only **before** it reaches the LLM: it logs `ASR returned empty
transcript — skipping LLM turn, still listening`, records a minimal
`TurnMetrics(asr_empty=true)` row, and keeps listening. Normal short utterances
(any non-whitespace content) still go through unchanged.

To spot it in the field: grep logs for `skipping LLM turn`, or look for
`asr_empty: true` rows at `/debug/metrics` / in the JSONL log.

---

## 6. Infra scraper

`src/diagnostics/infra_metrics.py` (`InfraMetricsCollector`) polls
**already-running infrastructure** on a background task every **5 seconds** and
appends one JSON snapshot per poll to a JSONL file:

- vLLM Prometheus `/metrics` for the **LLM** (`:8012`) and **ASR** (`:8003`)
  servers — running-request counts, queue depth, KV-cache usage, throughput.
- `nvidia-smi` — per-GPU utilization, memory, power, temperature.

> **GPU caveat:** the `web` and `phone-gateway` containers are CPU-only
> (`python:3.12-slim`), so `nvidia-smi` is not present and the `gpu` array comes
> back empty (`[]`). The vLLM `/metrics` (KV-cache usage, queue depth, throughput,
> cache-hit rate) are the GPU-pressure signals that DO flow. To capture raw
> hardware GPU stats, run `nvidia-smi` on the host, or add the NVIDIA runtime +
> binary to these containers.

Every scrape is best-effort: a server being down, a missing `nvidia-smi`, or
malformed Prometheus text degrades to nulls/`[]` rather than raising. The
collector is started by both `src/web/__main__.py` and `src/telephony/__main__.py`
(`InfraMetricsCollector.run(5.0)`), so `/debug/infra` is populated on both
:8088 (Orb) and :8090 (phone gateway).

- Default path: `/tmp/voice-agent-infra.jsonl`
- Override with env var `VA_INFRA_LOG=/path/to/file.jsonl`

A read-only endpoint exposes the most recent snapshots (ring buffer, newest
last). **Both products serve it** at the same path:

```bash
curl -sk https://localhost:8088/debug/infra | python -m json.tool   # Orb
curl -sk https://localhost:8090/debug/infra | python -m json.tool   # phone gateway
```

---

## 7. Persistence (where the files live)

In Docker the pipeline services (`web`, `phone-gateway`) write diagnostics into
a **host bind-mount** so they survive `docker compose restart` (the previous
`/tmp` default lived inside the ephemeral container filesystem and was lost on
every restart). `docker-compose.yml` mounts `./diagnostics:/app/diagnostics` on
both services and sets:

- `VA_METRICS_LOG=/app/diagnostics/turn-metrics.jsonl`
- `VA_INFRA_LOG=/app/diagnostics/infra-metrics.jsonl`

So on the host:

```bash
tail -f diagnostics/turn-metrics.jsonl  | .venv/bin/python -m json.tool
tail -f diagnostics/infra-metrics.jsonl | .venv/bin/python -m json.tool
```

The `diagnostics/` directory is gitignored except for `.gitkeep`.

**Bounding growth.** Two independent caps apply (they cover different things):

- **The JSONL files themselves** are size-rotated by the app (`src/diagnostics/_jsonl.py`):
  once a file exceeds the cap it is renamed to `<file>.1` (one generation kept)
  before the next append. The cap defaults to ~100 MB and is tunable with
  `VA_DIAG_LOG_MAX_BYTES`. The infra collector polls every 5s 24/7 (~24 MB/day),
  so this matters on a long-running host. Note: `web` and `phone-gateway` write
  the *same* bind-mounted files, each via its own process — the rotation is not
  cross-process locked, so a rotation boundary may drop one generation early
  (the in-process ring buffers are the authoritative recent window).
- **Docker stdout/stderr** is capped separately (`json-file`, `max-size: 50m`,
  `max-file: 5`). This bounds `docker logs` only — by Docker's design it has **no**
  effect on the app-written JSONL files above (that's why the app-side rotation
  exists).

### Persisting audio dumps (opt-in)

The audio capture tap (§1) is **heavy and continuous**, so it is **not** enabled
by default. To capture and persist raw audio dumps, set the dump dir to a path
under the bind-mount on the service — e.g. add to the `web` or `phone-gateway`
environment in `docker-compose.yml`:

```yaml
    environment:
      - VA_DEBUG_AUDIO_DUMP=/app/diagnostics/audio-debug
```

Dumps then land in `diagnostics/audio-debug/` on the host. These are **not**
size-rotated (unlike the JSONL files) — they grow for as long as the env var is
set, so remove it (and restart the service) when done; do not leave it on in
normal operation.

---

## 8. Access control for `/debug/*`

The `/debug/metrics`, `/debug/metrics/summary`, and `/debug/infra` endpoints
expose operational telemetry, and the phone gateway is reachable on a **public**
ngrok URL, so the endpoints are gated (`src/common/debug_auth.py`):

- Set **`VA_DEBUG_TOKEN`** and send a matching `X-Debug-Token` header to reach
  them from anywhere (the way to scrape them remotely):

  ```bash
  curl -sk -H "X-Debug-Token: $VA_DEBUG_TOKEN" https://host:8090/debug/infra
  ```

- With no token set, only **direct on-box** requests are allowed — the client
  must be loopback *and* the request must not carry a proxy header. ngrok adds
  `X-Forwarded-For` even when tunnelling to a `localhost` upstream, so public
  traffic is rejected while `curl localhost:8088/debug/...` on the host still works.

---

## Quick recipe

```bash
# 1. Enable the tap and reproduce the issue in the browser
mkdir -p /tmp/orb-audio-debug
# ... make a call / speak a turn ...

# 2. Analyze both streams
.venv/bin/python -m src.diagnostics.audio_quality /tmp/orb-audio-debug/orb_tts_24k.f32   --rate 24000
.venv/bin/python -m src.diagnostics.audio_quality /tmp/orb-audio-debug/orb_emitted_48k.f32 --rate 48000

# 3. Correlate with per-turn metrics
tail -n 5 /tmp/voice-agent-metrics.jsonl | .venv/bin/python -m json.tool

# 4. Disable when done
rm -rf /tmp/orb-audio-debug
```

If the TTS feed is clean but the emitted stream has gaps and the logs show
`AUDIO_UNDERRUN` counts > 0, the bug is in playback pacing/queueing, not synthesis.

---

## 9. Comfort noise (phone calls)

A Twilio call used to go to absolute digital silence between turns, which feels
like the line toggles on/off versus the noise floor heard during speech. The
Twilio bridge now streams **band-limited comfort noise** during genuine idle so
the background is continuous (the standard telephony fix — cf. RFC 3389 / G.711
Appendix II comfort-noise generation).

- The noise is shaped to the telephony band (300–3400 Hz) with a pink tilt and
  pre-encoded once into a μ-law loop (`_shaped_comfort_noise` / `_build_comfort_mulaw`
  in `bridge.py`); the playback loop cycles 20 ms frames. Flat full-band white
  noise was avoided — it sounds harsh on an 8 kHz μ-law channel and makes the far
  end's AGC chase it (the noise seems to gradually ramp up).
- It plays **only while not SPEAKING**, not during a barge-in, and only when the
  playback queue is empty — so it never blips inside a TTS burst and (since the
  mic echo-mute is `SPEAKING`-gated) never blocks the caller.
- Config (`config/settings.yaml` → `phone`): `comfort_noise` (on/off) and
  `comfort_noise_level` (RMS, default tuned low). Raise for more presence, set to
  0 / `false` to disable. Change + `docker compose restart phone-gateway`.

### Gotcha: comfort settings must reach the bridge via the full `PhoneConfig`

`comfort_noise` / `comfort_noise_level` live on **`PhoneConfig`**, not on the
`phone.twilio` sub-config (`TwilioTransportConfig`). The bridge reads them with
`getattr(phone_config, "comfort_noise", True)` — note the **`True` default**.

The transport originally received `config.phone.twilio` and passed *that* to each
bridge as `phone_config`. Since `TwilioTransportConfig` has no comfort fields, the
`getattr` fell through to its defaults (**on, level 0.004**) and **`settings.yaml`
was ignored entirely** — comfort noise streamed at 0.004 no matter what, which
presented as a burst of "static" right after every AI utterance (and after the
greeting), on any voice. `load_settings().phone.comfort_noise` looked correct
because that inspects an object the bridge never reads.

Fix: `TwilioTransport.__init__` now takes the full `PhoneConfig`, keeps both views
(`self._phone` for bridges, `self._config = config.twilio` for creds), and passes
`self._phone` to the bridge; `__main__` calls `get_transport("twilio", config.phone)`.
Regression tests in `tests/test_twilio_transport.py`
(`test_transport_hands_bridge_the_phone_config`, `test_twilio_transport_config_has_no_comfort_field`).
General lesson: a `getattr(cfg, field, default)` on a config passed across a seam
silently hides a wrong-object bug — pass the object that actually owns the field.

## 10. Deferred polish (audio backlog)

Known, non-urgent audio refinements — captured here so they aren't lost. None
is shipped; each is independent.

- **TTS inter-segment silence trim (~83 ms lead / ~62 ms trail).** Each TTS
  segment carries a little leading and trailing silence; across the several
  segments of a turn it sums into audible dead time *within* a turn (distinct
  from the between-turn floor handled by comfort noise in §9). A per-segment trim
  on the TTS output (in `src/tts/qwen3_tts.py`, before chunks reach the playback
  queue) would tighten the cadence. Measure on a real turn first via the §1 dump
  taps; keep a few ms of pad so words don't clip. Deferred: cosmetic, and the
  trim thresholds want tuning by ear.
- **Orb comfort-noise parity — confirm before building.** §9 covers the Twilio
  (PSTN) line only. Orb uses WebRTC/Opus, which has built-in DTX + comfort-noise
  (CNG), so the browser path most likely does *not* have the dead-air on/off feel
  the phone line did. Action: make a browser call and listen between turns before
  porting comfort noise to `src/web/rtc.py` — probably a no-op.
- **hrag voice fidelity at full strength.** Deployed at LoRA merge-scale 0.5
  (0.7/1.0 drift off-accent). To get a faithful clone at full strength, re-record
  natural conversational speech and retrain with a lower `lora_alpha` — see
  `docs/voice-cloning.md` (it carries the full rationale and the retrain recipe).
