# Observability Layer — Implementation Plan

**Date:** 2026-06-14
**Branch:** `feat/observability` (off `fix/twilio-voice-stutter-latency`)
**Goal:** Measure *everything tuneable* in the voice pipeline. Today the per-turn
JSONL captures ~1/3 of available signal, several declared fields are never
populated, providers compute data we discard, and the vLLM Prometheus endpoints
(60+ free metrics) are scraped zero times. This plan closes those gaps across
three sinks: enriched per-turn metrics, an infra scraper, and transport stats.

## Design principles

- **Best-effort, never on the hot path.** Recording must never raise into the
  caller and must stay cheap (dict build + one line append, or a background
  task). High-frequency signals (per-token, per-frame) are **sampled/aggregated**,
  never logged per event.
- **`src/diagnostics/` stays a leaf.** It may import stdlib + numpy + httpx (a
  core dep, for the infra collector) + the `src.audio.codec` util + its own
  intra-package modules — never the pipeline, products, or stage packages
  (enforced by `tests/test_modularity.py::test_diagnostics_is_a_leaf`).
- **One `turn_id` correlates all sinks.** Per-turn metrics, infra snapshots, and
  transport stats can be joined after the fact.
- **Additive only.** Existing `get_timings()` keys and TurnMetrics fields keep
  their names/semantics; we only add. No behavior change to the pipeline.
- **TDD for every task.** Pure units (schema, prom parser, summary math) get real
  unit tests; wiring gets tests with fakes that assert behavior, not mocks.

## Sinks

1. **Per-turn `TurnMetrics` v2** → `VA_METRICS_LOG` JSONL + ring buffer + `/debug/metrics` (+ `/debug/metrics/summary`).
2. **Infra scraper** (vLLM `/metrics` for LLM+ASR, `nvidia-smi`) → own timeseries JSONL + ring + `/debug/infra`. Background asyncio task.
3. **Transport stats** (WebRTC + Twilio bridge) → counters folded into the per-turn record and exposed in the live event stream.

---

## Task 1 — `TurnMetrics` v2 schema + `MetricsSink.summary()`

**Files:** `src/diagnostics/turn_metrics.py`, `tests/test_turn_metrics.py` (new or extend).

**What to build:**

Add fields to the `TurnMetrics` dataclass (all `Optional`, defaulted — producers
fill what they measured). Group with comments:

- **Identity:** `turn_id: Optional[str]` (already declared — keep).
- **ASR (fill the dead fields + add):** `asr_duration_s`, `asr_rms`, `asr_peak`,
  `asr_clip_pct`, `asr_detected_lang` (already declared); add `asr_dropped_reason:
  Optional[str]` (`"empty"|"non_english"|"backchannel"|None`).
- **LLM (add):** `llm_prompt_tokens`, `llm_completion_tokens`, `llm_cached_tokens`,
  `llm_tokens_per_sec`, `llm_finish_reason: Optional[str]`, and the sampling params
  actually used this turn: `llm_temperature`, `llm_max_tokens`, `llm_top_p`,
  `llm_repetition_penalty`. (Without per-turn params, A/B analysis is impossible.)
- **TTS (add):** `tts_chunks`, `tts_total_samples`, `tts_voice: Optional[str]`,
  `tts_sample_rate`, `tts_first_audio_ms`.
- **Flushing (add):** `flush_count` (segments sent to TTS this turn),
  `first_flush_trigger: Optional[str]` (`"boundary"|"word_cap"`).
- **Interruption (add):** `interrupt_count`, `backchannel_count`.
- **Queue depth snapshot at turn end (add):** `q_capture_depth`, `q_asr_depth`,
  `q_playback_depth`.
- **`playback_underruns`** — already declared; keep (Task 3/5 fills it).

Add `MetricsSink.summary() -> dict`: compute over the ring buffer —
- p50/p95 for `ttfa_ms`, `total_ms`, `llm_first_token_ms`, `llm_tokens_per_sec`;
- rates: `empty_asr_rate`, `dropped_non_english_rate`, `backchannel_rate`,
  `interrupt_rate`, `underrun_turn_rate` (fraction of turns with >0 underruns);
- counts: `n_turns`, and per-surface breakdown of `n_turns`.
- Must tolerate an empty ring (return zeros / `None`s, never divide by zero) and
  records missing any field (treat as absent, skip in percentile inputs).

**Acceptance:**
- New fields exist with `Optional` defaults; `to_dict()`/`to_json()` still work.
- `summary()` returns correct percentiles/rates on a hand-built ring; empty ring
  returns a well-formed zero summary.
- `tests/test_modularity.py` still passes (no new imports beyond numpy/stdlib).

**Notes:** Pure leaf module. No orchestrator dependency. Independent of all other
tasks. Use `numpy` for percentiles (already a dep). TDD: write the summary tests
first against the documented shape.

---

## Task 2 — Provider `get_timings()` enrichment (LLM usage/params, ASR audio, TTS detail)

**Files:** `src/llm/vllm_client.py`, `src/asr/qwen3.py`, `src/tts/qwen3_tts.py`,
and their tests (`tests/test_vllm_client.py`, `tests/test_asr_*`, `tests/test_tts_*`
— extend existing or add).

**What to build:**

1. **VLLMClient** (`chat_stream` + `get_timings`):
   - Send `stream_options: {"include_usage": true}` in the request body so vLLM
     emits a final usage chunk.
   - Capture from the stream: `usage.prompt_tokens`, `usage.completion_tokens`,
     and cached-token fields if present (`prompt_tokens_details.cached_tokens` or
     vLLM's equivalent — store whatever the server sends, else `None`), and the
     delta `finish_reason`.
   - Store the **sampling params actually used** (temperature, max_tokens, top_p,
     repetition_penalty, frequency_penalty) on the instance during `chat_stream`.
   - Extend `get_timings()` to include: `prompt_tokens`, `completion_tokens`,
     `cached_tokens`, `finish_reason`, `temperature`, `max_tokens`, `top_p`,
     `repetition_penalty`. Keep all existing keys.
   - Be robust: usage chunk may be absent on older servers → fields are `None`,
     no crash. The final `[DONE]`/empty-choices chunk must not break token loop.

2. **Qwen3ASR** (`get_timings` currently returns `{}`):
   - During `finalize()`, compute on the buffered audio: `duration_s`, `rms`,
     `peak`, `clip_pct` (fraction of |sample| >= 0.99). Capture `detected_lang`
     parsed from the model output (already extracted, currently discarded).
   - Return them from `get_timings()` as `duration_s`, `rms`, `peak`, `clip_pct`,
     `detected_lang`. Empty/again-callable safety preserved.

3. **Qwen3TTS** (`get_timings` already has `chunks`, `total_samples`):
   - Add `voice` (the voice used) and `sample_rate` (server-reported
     `X-Sample-Rate`, currently read then dropped). Keep existing keys.

**Acceptance:**
- vLLM client unit test with a fake SSE stream that includes a usage chunk →
  `get_timings()` exposes token counts + finish_reason + the params passed in.
- Same test with **no** usage chunk → those fields are `None`, no exception.
- ASR test feeds known audio (e.g. a synthetic array) → rms/peak/clip/duration
  match expected within tolerance; detected_lang surfaced.
- TTS test asserts `voice` + `sample_rate` appear in timings.

**Notes:** Independent of Task 1 (only expands dicts). Independent of Task 3.
Follow each provider's existing test style. Do not change ASR/LLM/TTS behavior —
only what `get_timings()` reports + the one `stream_options` request field.

---

## Task 3 — Orchestrator integration: populate `TurnMetrics` v2 + behavioral counters

**Files:** `src/pipeline/orchestrator.py` (+ `src/pipeline/streaming.py` if a
flush counter/trigger needs to surface), `tests/test_orchestrator.py` (extend).

**Depends on:** Task 1 (schema), Task 2 (provider timings).

**What to build:**

- In `_record_turn_metrics` (and the empty/drop helpers), populate the new fields
  from the now-richer `llm.get_timings()`, `asr.get_timings()`, `tts.get_timings()`:
  LLM tokens/tps/finish_reason/params, ASR rms/peak/clip/duration/detected_lang,
  TTS chunks/samples/voice/sample_rate/first_audio_ms.
- Generate a `turn_id` per turn (monotonic counter or short uid via existing
  seams — **do not** use `time`/random in a way that breaks tests; a per-instance
  incrementing integer formatted as string is fine) and stamp it on the record.
- **Behavioral counters per turn:**
  - `flush_count` and `first_flush_trigger`: have `TextFlusher` expose how many
    flushes occurred and whether the first flush fired on a boundary vs word cap
    (add a tiny counter/last-trigger attribute on TextFlusher; read it at turn end).
  - `interrupt_count` / `backchannel_count`: count classification outcomes during
    the turn (the orchestrator already calls `classify_text`; tally results).
  - `asr_dropped_reason`: set on the empty / non-English / backchannel drop paths
    (records that today only log).
- **Queue depth snapshot** at turn end: sample `qsize()` of capture/asr/playback
  queues into `q_*_depth`. Guard for queues that don't expose size.
- **`playback_underruns`**: plumb the count from the playback sink if available on
  this surface (web track / phone bridge expose it via Task 5); otherwise leave
  `None`. Wire the read point even if the value arrives in Task 5.

**Acceptance:**
- Orchestrator test drives a fake turn with fake providers returning enriched
  timings → the recorded `TurnMetrics` has the new fields populated.
- A non-English / empty / backchannel turn → `asr_dropped_reason` set correctly
  and counters reflect it.
- `flush_count` > 0 and `first_flush_trigger` is one of the expected values on a
  multi-segment response.
- Existing orchestrator + modularity tests still pass.

**Notes:** This is the integration task — most coupling lives here. Keep the
recording best-effort (wrap in the existing try/except discipline). Don't change
pipeline timing/latency behavior.

---

## Task 4 — Infra scraper sidecar (vLLM `/metrics` + `nvidia-smi`)

**Files:** `src/diagnostics/infra_metrics.py` (new), `tests/test_infra_metrics.py`
(new), wiring in `src/web/__main__.py` / `src/web/server.py` (+ phone bootstrap if
trivial), `/debug/infra` route in `src/web/server.py`.

**What to build:**

- A `parse_prometheus(text: str) -> dict` that extracts the metrics we care about
  from a vLLM `/metrics` text exposition: `time_to_first_token_seconds` (sum/count
  → mean), `request_queue_time_seconds`, `prefix_cache_hits_total` &
  `prefix_cache_queries_total` (→ hit rate), `kv_cache_usage_perc`,
  `num_requests_running`, `num_requests_waiting`, `num_preemptions_total`,
  `generation_tokens_total`, `prompt_tokens_total`, and
  `request_success_total{finished_reason=...}` breakdown. Parser is pure/testable.
- A `gpu_stats() -> list[dict]` that shells `nvidia-smi
  --query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu
  --format=csv,noheader,nounits` and parses rows. Tolerate `nvidia-smi` absent
  (return `[]`).
- An `InfraMetricsCollector` with an async `poll_once()` (httpx GET both vLLM
  endpoints from config urls + gpu_stats) and a `run(interval_s)` background loop
  that appends a snapshot (timestamped, with `turn_id=None`) to a JSONL
  (`VA_INFRA_LOG`, default alongside the metrics log) and a ring buffer; exposes
  `recent()`. All network/subprocess best-effort — a failing scrape logs once and
  continues.
- Start the collector as a background task on web startup (interval e.g. 5s),
  cancel cleanly on shutdown. Add `GET /debug/infra` returning `recent()`.

**Acceptance:**
- `parse_prometheus` test against a captured sample of real vLLM `/metrics` text
  (paste a trimmed fixture) → expected keys/values, including the finished_reason
  breakdown and computed cache-hit rate.
- `gpu_stats` parses a sample CSV line; returns `[]` when the command is missing
  (simulate via a seam).
- Collector loop test: with a fake fetcher, one `poll_once()` appends one ring
  entry; failures don't raise.
- Modularity test passes (infra_metrics may import httpx + stdlib + subprocess;
  it must NOT import pipeline/products/stages).

**Notes:** Zero hot-path cost (separate task). Independent of Tasks 1–3 except it
reuses the JSONL/ring conventions — mirror `MetricsSink` style. Config: read vLLM
urls from `config.llm.url` / `config.asr.url`.

---

## Task 5 — Transport instrumentation (pacing drift, queue drops, underruns surfaced)

**Files:** `src/web/rtc.py`, `src/telephony/transports/twilio/bridge.py`,
relevant tests (`tests/test_twilio_bridge.py`, web rtc tests if present).

**What to build:**

- **WebRTC `PlaybackAudioTrack`:** maintain aggregate pacing-drift stats (max and
  mean of `elapsed - expected` over the session, sampled — do not log per frame),
  count capture-queue `put_nowait` drops in `WebRTCAudioHandler._consume_track`
  (currently silently swallowed), and expose `underruns` + drift + drop counts via
  a small `stats() -> dict` method on the track/handler.
- **Twilio bridge:** expose the already-tracked `_pb_pacing_resets`,
  `_pb_tail_flushes`, capture `put_full` drops, and mute drops via a `stats()`
  method; add pacing-drift aggregate the same way.
- These stats are read by the orchestrator/products at turn end (for
  `playback_underruns` and a compact `transport` sub-dict on the record) and/or
  surfaced through the existing event broadcaster. Keep it best-effort and
  sampled — **no per-frame logging or per-frame metric rows.**

**Acceptance:**
- A bridge test simulates underruns/pacing resets and asserts `stats()` reflects
  them.
- A web track test (or a focused unit on the drift accumulator) asserts drift
  aggregation math and drop counting.
- No change to audio pacing behavior (the existing pacing/leftover-carry tests
  still pass).

**Notes:** This is the stutter root-cause layer. Highest risk of touching
hot-path code — only ADD counters/accumulators; do not alter the send/pacing
logic. If exposing to the orchestrator cleanly requires more than a `stats()`
read, report DONE_WITH_CONCERNS rather than reworking the pipeline contract.

---

## Task 6 — Persistence, log rotation, debug endpoints, docs

**Files:** `docker-compose.yml`, `Dockerfile.web`, `config/settings.yaml` (only if
a path/interval belongs there), `docs/audio-debugging.md` (extend), `src/web/server.py`
(ensure `/debug/metrics/summary` + `/debug/infra` are mounted).

**What to build:**

- **Persist diagnostics out of the ephemeral container:** add a host bind-mount
  `./diagnostics:/app/diagnostics` to the `web` and `phone-gateway` services; set
  env so `VA_METRICS_LOG`, `VA_INFRA_LOG`, and the audio-dump dir point under
  `/app/diagnostics`. Create `diagnostics/` with a `.gitkeep` and gitignore its
  contents (like `recordings/`). This restores persistence lost when Orb moved
  into Docker.
- **Cap docker logs:** add `logging: {driver: json-file, options: {max-size:
  "50m", max-file: "5"}}` to `web` and `phone-gateway`.
- **Endpoints:** `GET /debug/metrics/summary` → `get_metrics_sink().summary()`;
  confirm `GET /debug/infra` (from Task 4) is mounted. (`/debug/metrics` exists.)
- **Docs:** extend `docs/audio-debugging.md` with the new metrics fields, the
  summary/infra endpoints, where files persist now, and the scrape interval.

**Acceptance:**
- `docker compose config` validates; the `web`/`phone-gateway` services show the
  bind-mount, env, and logging options.
- `curl -sk https://localhost:8088/debug/metrics/summary` returns the summary
  shape; `/debug/infra` returns infra snapshots after the scraper has run.
- `.gitignore` ignores `diagnostics/*` but keeps `.gitkeep`.
- Docs updated.

**Notes:** Mostly plumbing. Do this last so it wires together Tasks 1/4. Verify by
restarting the containers and cur​ling the endpoints.

---

## Sequencing

1 → 2 → 3 (schema, then providers, then integration that needs both) → 4 (infra,
independent) → 5 (transport) → 6 (plumbing that ties 1+4 together). Each task:
implementer (TDD, commit) → spec review → code-quality review → next.

## Out of scope (explicitly not building now)

- Per-token latency histograms and per-frame `getStats()` streaming (sample only).
- A Prometheus/Grafana stack — JSONL + `/debug/*` endpoints are enough for solo
  tuning. (Revisit if we want dashboards.)
- TTS-server-side Prometheus (the Qwen3-TTS server exposes none; app timings cover it).
- ASR WER/confidence (model doesn't expose it).
