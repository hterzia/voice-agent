# BLOCKED.md — recommendations & deferred items (final state)

The deep-cleanup pass (`refactor/deep-cleanup`) **completed almost everything that was
originally deferred here.** What follows records (1) what got done and how it was verified,
and (2) the small residual that genuinely needs a human decision or live infrastructure.

## Originally-deferred items — now DONE

| # | Item | Outcome |
|---|------|---------|
| B1 | `_pipeline_loop` (CC 36) | **Done** — 36→9 via verbatim extraction (`_drain_operator_transcripts`, `_batch_interruption_segments`, `_run_turn`) + 4 characterization tests verified against pre-refactor code. |
| B2 | twilio `_playback_loop` (CC 29) | **Done** — 29→10, verbatim (`_handle_barge_in`, `_stream_comfort_noise_until_audio`, `_apply_pacing`, `_handle_playback_gap`, `_tap_and_resample`); pacing asserted by computed schedule. No constant/timing changed. |
| B5 | twilio call-setup/bridge construction | **Done** — `place_call_initiate` 16→2; `_initiate_twilio_call`/`_build_stream_twiml` extracted; `_register_outbound_pending`/`_await_stream_and_build`/`_on_build_done`. |
| B6 | `record_web.py` 5110-line monolith | **Done** — 5232→775 lines. HTML (133 KB) → `templates/record_web.html` (byte-identical render); Python → `audio_utils`/`text_norm`/`voice_analysis`/`training_job`. UI *refactor*, output unchanged. |
| B7 | `scripts/optimize.py:run_sweep` | **Done** — `optimize()` 26→7, `run_sweep()` 9→2; +23 unit tests. |
| B8 | `qwen3_tts._check_stream_support` → `__init__` | **Decided: keep lazy.** Provider construction must stay network-free (the HTTP API builds providers per-request; `__init__` network calls would add per-request latency / construction failures). The one-time first-synth check is correct. |
| B9 | operator `request: dict` → Pydantic | **Done** — typed `WhisperRequest`/`InjectRequest`/`SteerRequest`/`HandbackRequest`; accepted inputs preserved (defaulted fields, unknown ignored). |
| B10 | `_strip_completion_signals` unify | **Left intentional** — the two variants take different input types (`str` vs `list[dict]`); not duplication. |
| B11 | training scoring-path unification | **Left intentional** — distinct judges/prompts/parsers serve different purposes; merging would change scoring. (The byte-identical retry policy + parser *were* unified.) |
| B12 | TTS timing-dict normalization | **Resolved** — extracted a shared `build_tts_timings` builder; the per-provider key set (the metrics contract) was deliberately left unchanged. |
| B13 | `run_bench` stub | **Done** — it was dead (zero callers; the e2e script has its own); removed. |

## Genuine residual (needs a human / live infra)

1. **Live sanity-check the hot-path extractions before production.** B1/B2/B5 were faithful
   (verbatim) extractions covered by characterization + unit tests, but the unit suite mocks
   audio I/O. A single real inbound + outbound Twilio call and one WebRTC browser session, with
   a glance at TTFA/pacing, is prudent before shipping. This is **verification, not more refactoring.**
2. **`src/web/rtc.py:PlaybackAudioTrack.recv()`** — left as-is. It's under every gate (CC < 10,
   file 321 lines) and is real-time-paced WebRTC code that can't be verified without a live
   browser session; refactoring it would be risk without a threshold violation to justify it.
3. **`bridge._process_media` executor offload** — the in-code note that media processing could be
   pushed to an executor "above 4 concurrent calls" is a **performance/scaling decision**, not a
   cleanup. It's correct for the documented `max_concurrent_calls: 4`.
4. **`vastai_benchmark.PHONE_PARAMS`** is still hardcoded (max_tokens=512, temperature=0.2) rather
   than loaded from `config/settings.yaml`. The drifted outbound *prompt* was fixed (now imports
   the live one); the sampling params are a **benchmark-config choice** — left for the owner to
   decide whether the remote benchmark should track live settings.
5. **Standalone dev TTS servers** (`scripts/kokoro_tts_server.py`, `scripts/qwen3_tts_server.py`)
   keep their own `encode_wav` — they don't put repo root on `sys.path`, and they're superseded by
   the containerized prod TTS. De-duping them would add import fragility for ~9 lines; low value.

## Complexity / size still over threshold (justified)

- **`_run_turn`** (`src/pipeline/orchestrator.py`, CC 18) — the irreducible per-token streaming
  core extracted from `_pipeline_loop`; splitting further would reorder hot-path `await`s.
- **Files > 400 lines** are all CC-clean (short, focused functions) and cohesive: real-time
  hot-path modules, CLI/dispatch entrypoints, dataset-converter registries, benchmark harnesses,
  and standalone e2e drivers. Length without per-function complexity is not a maintenance hazard;
  forcing splits would be churn. See `REFACTOR_SUMMARY.md` for the list.
