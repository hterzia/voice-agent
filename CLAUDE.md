# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Voice Agent — a local, self-hosted voice-to-voice AI agent. Inference runs on local GPUs via vLLM. Optional Anthropic API for offline scoring (Opus judge + training data generation). No cloud model ever touches a live call.

Pipeline: `Mic/Browser/PSTN → VAD → ASR → LLM → TTS → Speaker/Browser/PSTN`

Two products share one model backend:
- **Orb** (`src/web`) — browser voice assistant on :8088 (WebRTC + HTTP API).
- **Phone gateway** (`src/telephony`) — AI call center on :8090, inbound/outbound via Twilio (exposed publicly through ngrok).

`README.md` and `ARCHITECTURE.md` are brief pointers; this file is the detailed reference.

## Commands

```bash
# Install (in venv). Pick the extras you need — defined in pyproject.toml:
#   dev       → pytest, pytest-asyncio
#   phone     → FastAPI/Twilio/ngrok stack required to import src.telephony
#                (without it ~21 test files skip gracefully via importorskip; install it to run the full suite)
#   asr       → nemo_toolkit (legacy; prod ASR runs in its own vLLM container)
#   benchmark → jiwer, ruamel.yaml
#   finetune  → transformers/peft/accelerate/tensorboard
#   evaluate  → speechbrain, jiwer
#   rag       → sentence-transformers (knowledge-base RAG tool; bge-small embeddings,
#                auto-download to the HF cache; reuses the web/phone torch — no new torch)
pip install -e ".[dev,phone]"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install aiortc  # only if running Orb WebRTC locally

# Start model servers
docker compose up -d
docker compose logs -f          # watch startup / model downloads
watch docker compose ps         # wait for healthy status

# Run agent — PRODUCTION runs in Docker. Check `docker compose ps` before assuming bare-metal.
# web (Orb), phone-gateway, asr, llm-gemma-e4b, tts, tts-stock, ngrok all run as containers.
# ./src is bind-mounted into both `web` and `phone-gateway` — code edits are live, just
# `docker compose restart web` (or `phone-gateway`).
# Direct python entrypoints below are for DEV/DEBUG only on a fresh checkout:
python -m src.web --port 8088           # Orb — web voice assistant (https://localhost:8088)
python -m src.telephony                 # Phone gateway — AI call center (:8090)
python -m src.main                      # native mode (mic/speakers)
python -m src.main --web --port 8088    # backward-compat dispatcher

# Tests (pytest auto-collects under tests/; asyncio_mode=auto; ~1060 tests across 78 files)
pytest tests/ -v                        # unit tests — no GPU or servers needed
pytest tests/test_modularity.py -v      # import-graph invariants — run before/after any refactor
pytest tests/test_api.py -v             # HTTP API endpoint tests
pytest tests/test_twilio_bridge.py -v   # Twilio transport tests
pytest tests/ -k "not e2e" -v           # skip anything that hits the network
python scripts/e2e/test_pipeline_e2e.py             # e2e providers (requires servers)
python scripts/e2e/test_webui_e2e.py --autonomous   # full WebUI e2e (WebRTC, 3-turn conversation)
python scripts/e2e/test_phone_e2e.py preflight      # validate phone + Twilio readiness
python scripts/e2e/test_phone_e2e.py twilio-outbound --repeat 1   # live outbound call
python scripts/e2e/test_audio.py                    # audio device check
# Twilio correctness driver (places a live call; needs rooted Android + USB + cellular):
python -m tests.harness.twilio_e2e inbound --twilio-number +1...
python -m tests.harness.twilio_e2e outbound --target +1...

# HTTP API (no WebRTC needed — works from any device)
curl -sk https://localhost:8088/api/asr -F audio=@test.wav
curl -sk https://localhost:8088/api/tts -H "Content-Type: application/json" -d '{"text":"Hello"}' -o out.wav
curl -sk https://localhost:8088/api/chat -F audio=@test.wav -F 'history=[]' | python -m json.tool

# Push-to-talk from Mac (deps: pip install sounddevice httpx numpy)
python scripts/talk.py --server <gpu-ip>:8088

# Docker
docker compose up -d                    # start ASR, LLM (gemma-e4b), TTS, TTS-stock, phone-gateway, ngrok
docker compose logs -f <service>        # asr | llm-gemma-e4b | tts | tts-stock | phone-gateway | ngrok
docker compose restart phone-gateway    # pick up src/ edits (./src is bind-mounted)
curl -sk https://localhost:8088/health  # web health check
curl -sk https://localhost:8090/health  # phone gateway health check
curl -s  http://localhost:8012/health   # Gemma 4 E4B LLM health check
curl -X POST -sk https://localhost:8090/reload-prompts  # hot-reload phone prompts (no restart)

# Training (top-level module paths work via shim in training/__init__.py that
# redirects to training.data_pipeline.* / training.eval.* / training.trainers.*)
python -m training.convert_all_datasets  # convert public datasets to chat format
python -m training.self_play --scenarios training/scenarios --num-runs 100
python -m training.score --conversations training/data/self-play
python -m training.eval_phone regression --model <checkpoint> --suite training/regression
python -m training.eval_phone compare --model-a <hf-id> --model-b <checkpoint> --scenarios training/scenarios

# Benchmark harness (src/benchmark/ — SQLite store at benchmarks/results/benchmark.db)
python -m src.benchmark baseline --suite basic --repeat 5   # baseline with current config
python -m src.benchmark run path/to/experiment.yaml         # hypothesis or sweep experiment
python -m src.benchmark analyze <run_id>                    # bottleneck breakdown of TTFA
python -m src.benchmark compare <run_a> <run_b>
python -m src.benchmark best --metric time_to_first_audio --top 5
# also: history, export, corpus {list|validate|generate}, apply <run_id>, live

# Debugging / monitoring
# WebSocket monitor (real-time pipeline events while someone uses the browser)
python scripts/e2e/test_webui_e2e.py        # monitor mode — shows state/transcripts/latency
# Server log filtering
strings /tmp/voice-agent-web.log | grep -E "SPEECH|ASR|User:|Latency|Error|WebRTC state"
```

## Architecture

Current prod stack uses **two of four 5090s** (GPU 0 for ASR+TTS; GPU 1 for the LLM; GPU 2+3 spare) plus CPU FastAPI apps. **DO NOT change GPU assignments or memory settings below unless the user explicitly asks to.**

| GPU | Service | Model | Port | Notes |
|-----|---------|-------|------|-------|
| 0 | ASR | Qwen3-ASR-1.7B (BF16) | 8003 | vLLM, `gpu-memory-utilization 0.20`, `max-model-len 2048` |
| 0 | TTS | Qwen3-TTS-12Hz-1.7B + LoRA (BF16) | 8013 | Custom server (`Dockerfile.tts`), speaker `hrag` |
| 0 | TTS-stock | Qwen3-TTS-12Hz-1.7B-CustomVoice | 8014 | Built-in voices |
| 1 | **Phone brain LLM** | **Gemma 4 26B-A4B MoE (fp8)** | 8012 | vLLM single-GPU, `--quantization fp8`, `gpu-memory-utilization 0.95`, `max-model-len 4096`, `enable-prefix-caching`, `async-scheduling`, `max-num-seqs 16`. ~40ms TTFT / 198 tok/s. Served under alias `gemma-4-e4b`. |
| 2,3 | _(spare)_ | — | — | Freed by the fp8 single-GPU LLM; a TP-capable pair, headroom for a future model (e.g. intake 31B) |
| — | Phone gateway | FastAPI + Twilio (CPU) | 8090 | Container, `network_mode: host`. Calls, operator console, recordings |
| — | ngrok | tunnel | — | Container. Exposes :8090 at a pinned ngrok URL for Twilio webhooks |
| — | Orb (web UI) | FastAPI + VAD (CPU) | 8088 | Container `web` (`Dockerfile.web`), `network_mode: host` for WebRTC. `./src` bind-mounted; `docker compose restart web` for code edits |

The previous Qwen3-30B-A3B primary / Qwen3-4B fallback / Qwen3-8B manager stack was **retired** (commit `70b38b5`). The phone brain then ran on stock **Gemma 4 E4B** (single GPU) until **2026-06-24**, when it was upgraded to the **Gemma 4 26B-A4B MoE**, served **fp8 on a single 5090** (~40ms TTFT / 198 tok/s) — a much smarter 26B-class model at ≈the same latency as a fairly-tuned E4B (~42ms on 1 GPU), because only ~4B of its 26B params are active per token. It first shipped BF16 across 2 GPUs (TP=2), then moved to **fp8 single-GPU** the same day after a serving-optimization sweep — same latency on half the hardware, freeing GPU 2+3. fp8 quality was validated equal to BF16: the regression suite passed 3/3 across 3 runs plus a 6/6 direct A/B on representative phone turns. (The old single-GPU E4B prod measured 58ms only because it ran at the throttling `max-num-seqs 4`; see the gotcha below.) See `docs/model-comparison.md`.

> ⚠️ **vLLM serving gotcha (cost a lot of debugging):** `--max-num-seqs 4` throttles the prefill token budget and roughly *doubles* TTFT (84ms → 40ms when raised to 16). The phone only does ≤4 concurrent calls, but the cap must still be ≥~16 for good single-turn latency. Also: the pinned `vllm/vllm-openai:gemma4` image's MoE loader rejects 3rd-party FP8 checkpoints (`KeyError` on `experts.*`) — use official BF16 (TP=2) or on-the-fly `--quantization fp8`. GPU `topo -m` shows all PHB but is symmetric here (pair choice didn't matter).

### Intelligence Tiers

Only the **Gemma 4 26B-A4B MoE** runs on live calls. No wrapper tiers.

- **Phone brain (Gemma 4 26B-A4B MoE)** — the only LLM on the hot path. Stock, no fine-tune. 26B total / ~4B active per token; **fp8 on a single 5090** (GPU 1). Served under the alias `gemma-4-e4b` so app/config/training refs are unchanged. ~40ms TTFT / 198 tok/s.
- **Opus** — used offline only for scoring and DPO pair generation via `training/eval/score.py`. Never touches a live call.

The previous supervisor (8B inline manager) and director (Sonnet async layer) tiers were **deleted** in the 2026-04-19 modularity refactor (commit `5f76bbb36` removed `src/llm/supervisor.py` and `src/llm/director.py`; no `supervisor.*` config keys exist). See `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md` for rationale.

Code: `src/llm/vllm_client.py` (primary client), `src/llm/anthropic_client.py` (offline/optional).

### Pipeline Composition & Hooks (core post-refactor design)

The Orchestrator is **product-agnostic**; products customize it through hooks, not parameters.

- **Orchestrator** (`src/pipeline/orchestrator.py`): runs two concurrent loops — `_vad_asr_loop` (audio→VAD→ASR→transcript queue) and `_pipeline_loop` (transcript→LLM→TTS→playback). Knows nothing about phones; reads only `config.llm.*`.
- **PipelineHooks** (`src/pipeline/hooks.py`): the extension interface — `on_state_change`, `on_transcript`, `on_latency`, `on_health`, `on_vad_level`, `gate_audio()→bool`, `sampling_overrides()→dict`, `filter_token(tok)→str|None`, `on_tick()→str|None`, `transform_response(text)→str`.
- **CompositeHooks** composes multiple hook listeners: `gate_audio` is AND, `sampling_overrides` merges dicts, `filter_token` chains and short-circuits on None (token dropped), `on_tick` returns first non-None, `transform_response` chains.
- **PhoneOrchestrator** (`src/telephony/phone_orchestrator.py`): composition wrapper = deep-copied config with phone overrides (VAD silence, `first_flush_words ≥3`) + inner Orchestrator + **PhonePipelineHooks**, which wires the phone collaborators: HoldDetector→`gate_audio`, phone sampling (stop sequences, repetition penalty, `phone.llm_temperature`/`llm_max_tokens`)→`sampling_overrides`, CompletionSignalFilter (DONE:/FAILED: suppression)→`filter_token`, CallTimeoutManager→`on_tick`, DTMF tone injection→`transform_response`.
- **WebEventBroadcaster** (`src/web/events.py`) implements the same hooks interface to stream state/transcript/latency events to browser WebSocket clients.
- `transform_response` fires only on the **final** flush of a turn, not mid-stream chunks (fine for DTMF, its only consumer).

### Provider Protocol Pattern

Each stage has a Protocol in `src/<stage>/base.py` and a registry-based factory in `src/<stage>/factory.py`:

- **VADProvider**: `process_chunk(chunk) → float` (speech probability), `reset()`
- **ASRProvider**: `start_stream()`, `feed_audio(chunk) → str|None`, `finalize() → str` (+ `sample_rate()`, `get_timings()`, `close()`)
- **LLMProvider**: `chat_stream(messages, temperature, max_tokens, ...) → AsyncIterator[str]`, `cancel()` (+ `get_timings()`, `close()`)
- **TTSProvider**: `synthesize_stream(text) → AsyncIterator[np.ndarray]`, `cancel()` (+ `output_sample_rate()`, `get_timings()`, `close()`)

**To add a VAD/ASR/LLM provider**: implement the protocol in a new module under `src/<stage>/`, call `register_<stage>(name, cls)` at module end (self-registration), and make sure the module is imported in `src/providers.py:create_providers()` so registration triggers. **TTS is the exception**: no registry — add a branch to the `if/elif` in `src/tts/factory.py:create_tts_provider()`. TTS voice routing: voices in `LORA_VOICES` (`hrag`) go to `base_url` (LoRA server :8013); everything else to `stock_url` (:8014).

Implementations: SileroVAD; Qwen3ASR (batch-per-utterance — buffers chunks, transcribes the full WAV on `finalize()`, not token-streaming); VLLMClient + AnthropicClient; Qwen3TTS (prod) / Kokoro (alternative, non-prod).

### Concurrency Model

- asyncio event loop orchestrates the pipeline (`src/pipeline/orchestrator.py`)
- Audio I/O runs in dedicated threads via `sounddevice` callbacks
- `janus` queues bridge sync (audio threads) ↔ async (pipeline)
- `AgentStateManager` (`src/state.py`) is thread-safe with mutex locks
- State flow: `LISTENING → PROCESSING → THINKING → SPEAKING → LISTENING` (with `INTERRUPTED` on barge-in and `OPERATOR` when a human operator has taken the call). Enum in `src/state.py` → `AgentState`.

### Key Subsystems

- **Orchestrator** (`src/pipeline/orchestrator.py`): wires VAD→ASR→LLM→TTS→playback with interruption handling. Phone behavior arrives via hooks (see above), never via Orchestrator params.
- **TextFlusher** (`src/pipeline/streaming.py`): buffers LLM tokens into word-level chunks for TTS — first flush after `first_flush_words`, then sentence boundaries. (`src/common/streaming.py` is different: `CancellableStreamMixin` + SSE parsing for httpx providers.)
- **Interruption** (`src/pipeline/interruption.py`): smart filtering — backchannels ("uh-huh", "yeah") are ignored, interrupt keywords ("stop", "wait") trigger immediate cutoff
- **WebRTC** (`src/web/rtc.py`): browser audio via aiortc; `server.py` handles HTTP + WebSocket + RTC
- **HTTP API** (`src/web/api.py`): stateless `/api/chat`, `/api/asr`, `/api/tts` — fresh provider instances per request, isolated from the WebRTC orchestrator. `POST /api/tts-provider` hot-swaps the TTS provider on the live orchestrator.

### Telephony subsystem (`src/telephony/`)

- **CallManager** (`call_manager.py`): central registry. Non-blocking admission with per-call asyncio tasks, enforces `phone.max_concurrent_calls` (4), inbound wait queue with TTL, and ordered teardown (cancel pipeline task → stop bridge → cancel orchestrator → close providers → hang up → save recording). Builds the per-call PhoneOrchestrator + collaborators in `_build_pipeline_for_call`.
- **ActiveCall** (`active_call.py`): per-call first-class object — owns bridge, orchestrator task, conversation, providers, recorder, transcript, and the operator methods `takeover()/handback()/whisper()/inject()/steer()`.
- **Transport registry** (`transports/__init__.py`): `register_transport(name, factory)` / `get_transport(name, phone_config)`. Transports self-register at import; bootstrap (`__main__.py`) imports the Twilio module and injects the transport into CallManager. Twilio lives in `transports/twilio/{transport,bridge,routes}.py` — Future-based webhook rendezvous, mulaw 8kHz ↔ 16/24kHz resampling bridge, routes at `/twilio/*`. Outbound uses a fast-path: `place_call_initiate()` returns immediately; a background task completes the pipeline when the call connects. `default_outbound_transport: "twilio"` in `config/settings.yaml`.
- **ADB transport** is test-only: `tests/harness/adb.py` (removed from production, commit `47bfa2b`).
- **Phone collaborators**: HoldDetector (hold-music gating), CompletionSignalFilter (strips `DONE:`/`FAILED:`), CallTimeoutManager (max duration / idle / Jaccard loop detection), PhoneCallConversationManager (goal-preserving pruning; also carries operator steers + pending whisper), DTMF (`dtmf.py` — bare-digit responses become tones via the `transform_response` hook).
- **Prompts** (`prompts.py`): `INBOUND_PROMPT`, `OUTBOUND_PROMPT_TEMPLATE` + `build_outbound_prompt(number, goal, context)`, pre-synthesized greetings. Hot-reload via `POST /reload-prompts`.
- **Gateway API** (`api.py`): `create_call_manager_api()` — `POST /call`, `/health`, `/reload-prompts`, `/api/voices`; mounts the operator router (from `src/operator`), recordings router (from `src/recordings_api.py`), and Twilio routes.
- **Ngrok tunnel**: `docker-compose.yml` pins a free-tier persistent domain so Twilio webhooks don't need reconfiguring. Configured in `phone.twilio.public_url`.
- **Recordings**: every call auto-records to `recordings/` (bind-mounted into the container, gitignored) — `{caller,ai,mixed}.wav` + `transcript.json` + `metadata.json` per call.

### Operator console (`src/operator/`)

Extracted from telephony (commit `1175330ba`); decoupled via the **CallRegistry** protocol (`src/operator/protocols.py`), duck-typed by CallManager.

- `src/operator/api.py` → `build_router(registry)`; UI in `src/operator/static/` (operator.html, recordings.html) at `https://localhost:8090/`.
- Three WebSocket channels: `/ws/calls` (global list: snapshot + state updates), `/ws/operator/{call_id}` (per-call: call_info, state, transcripts, binary audio frames `type_byte + int16 PCM`, and JSON commands), `/ws/operator` (back-compat: first active call).
- REST actions `POST /operator/{takeover,handback,whisper,inject,steer}` act on the **first active call** (implicit); the per-call WS channel takes the same commands scoped to a call_id.
- Semantics: takeover → state `OPERATOR`; handback optionally appends context; **whisper** is queued and injected as a system message on the next LLM turn only (fire-and-forget — lost if the call ends first); **inject** TTS-synthesizes into the playback queue in a background task (errors only logged); **steer** add/replace/remove operator directives rebuilt into the system prompt each turn.
- Recordings API (`src/recordings_api.py`): `/api/recordings`, `/api/recordings/{call_id}/{caller|ai|mixed}`, `.../transcript`, `.../metadata`.

### Modularity invariants (enforced by tests)

`tests/test_modularity.py` AST-parses imports and **fails CI on layering violations**: pipeline must stay product-agnostic (no telephony/web imports), stages must not import each other or upward, web ↔ telephony stay independent, supervisor/director must not exist. Run it before and after any refactor. `tests/test_refactor_safety_net.py` (13 classes) locks down behavior of refactor-touched paths (TTS lifecycle, SSE parsing, audio encoding).

### Configuration

- `config/settings.yaml` — **single unified config**: audio, VAD, interruption, queues, streaming, model servers (ASR/LLM/TTS), phone gateway
- Env var overrides with `VA_` prefix and `__` nesting: `VA_LLM__TEMPERATURE=0.5`, `VA_TTS__URL=http://gpu2:8013`
- `src/config.py` — Pydantic Settings: `load_settings(path, include_phone=...)`, typed `ASRConfig`/`LLMConfig`/`TTSConfig`/`PhoneConfig`
- **settings.yaml beats Pydantic defaults** — e.g. effective `phone.llm_temperature` is **0.1** and `llm_max_tokens` **80** (from YAML), while `PhoneConfig` defaults say 0.2/512. Check the YAML, not the dataclass, for live values.
- `src/providers.py` — `create_providers(config)` → `(vad, asr, llm, tts)`; the single instantiation entry point for web, telephony, native, and benchmark.

### Planned: outbound-call intake (designed, NOT built)

`docs/superpowers/specs/2026-05-19-outbound-chat-intake-design.md` — conversational text intake producing a structured CallBrief (`src/intake/` seam, `src/common/call_brief.py` contract, gemma-4-31B-it 4-bit on GPU 2 :8015). No `src/intake/` exists yet; the model serve-spike is a mandatory gate before feature code.

### Training Pipeline

The prod phone brain is **stock Gemma 4 26B-A4B MoE** (upgraded from E4B on 2026-06-24) — no fine-tune is currently deployed. Earlier Qwen3-4B and Qwen3-30B LoRA/SFT/DPO experiments both degraded perf vs the stock Gemma baseline (commits `70b38b5`, `7af432c`); that training infrastructure is kept for future experiments.

Typical loop (commands assume the target base is configurable — substitute Gemma or Qwen as appropriate):

```bash
# Step 1: Convert public datasets to unified chat format
python -m training.convert_all_datasets --output training/data/converted

# Step 2: Fine-tune with Unsloth (single GPU, fastest — see project_training_infra_rules memory)
python -m training.train_unsloth \
  --base-model <hf-id> \
  --data training/data/converted/train.jsonl \
  --output training/checkpoints/sft --full-finetune --gpu 0

# Step 3: Merge LoRA into base
python -m training.finetune --method merge \
  --base-model <hf-id> \
  --lora-path training/checkpoints/sft \
  --output training/checkpoints/sft-merged

# Step 4: DPO (after scoring self-play with Opus)
python -m training.finetune --method dpo \
  --base-model training/checkpoints/sft-merged \
  --data training/data/prepared/dpo_train.jsonl \
  --output training/checkpoints/dpo --gpu 3

# Step 5: Self-play for evaluation and more training data (--mode text|pipeline)
python -m training.self_play --scenarios training/scenarios --num-runs 100

# Step 6: Score with Opus
python -m training.score --conversations training/data/self-play \
  --output training/data/scored

# Step 7: Regression tests — must pass before any new checkpoint ships
python -m training.eval_phone regression \
  --model training/checkpoints/latest --suite training/regression
```

**Dataset conversion** (`training/data_pipeline/convert_all_datasets.py`):
- `CONVERTER_REGISTRY` registers **10** sources: SGD, Customer Service 200K, SpokenWOZ, MultiWOZ, Taskmaster, ABCD, DealOrNoDeal, AirDialogue, PersuasionForGood, real_calls
- `quality_filter()` drops short/long/empty/looping/chatbot-style conversations (removes 70–80% of raw data); 30% coach injection (`--coach-rate`); phone-style system prompts per domain
- v3 balanced dataset (`training/data/converted_v3/`): 164,536 train / 8,660 val, no source >14% (v1 was 69% AirDialogue — caused training failure). A newer `converted_v5/` exists with multiple split variants; no canonical "current" is marked in code.
- `prepare_sft_dpo.py:build_datasets()` skips real calls that lack a `score.json` sibling (containing `{"overall_score": <float>}`) by default and warns; pass `--real-calls-assume-gold` to include them as score-1.0 data.

**Self-play** (`training/eval/self_play.py`): text mode (pure LLM, 500–2000 convos/hr) or pipeline mode (full TTS→audio→ASR, 50–100/hr); reads phone sampling params from `config/settings.yaml`. Unsupervised — the 8B manager path was deleted.

**Scenarios** (`training/scenarios/`): 27 YAML files across 6 categories (standard, adversarial, asr-stress, multi-step, recovery, edge-cases). Fields: `agent_goal`, `agent_context`, `human_persona`, optional `scripted_turns` — no parse-time validation.

**Regression tests** (`training/regression/`): 3 tests from real failed calls (F-150 loop, pink moon, no-goal). New model cannot deploy if regressions fail.

**AI Trainer skill** (`.claude/skills/ai-trainer/SKILL.md`): orchestration guide for the full training loop.

### Testing

pytest with `asyncio_mode = "auto"`. Unit tests under `tests/` are pure — no GPU or running servers. E2E lives under `scripts/e2e/` (standalone scripts, not pytest — Playwright UX tests, pipeline, phone modes) and `tests/harness/twilio_e2e.py` (places a real Twilio call; requires a rooted Android phone on USB with cellular). Bare `.[dev]` installs collect AND run green (importorskip skips ~21 files); install `.[phone]` for the full 760.

### UI Design

**New** UI design — new pages, new components, redesigns, or any change to the visual/UX output —
**must** use the `UX Designer` agent (`subagent_type: "UX Designer"`) as the master source of
design direction. Get the design spec from the UX Designer first, then implement it. No *new
design* without a design pass.

This rule does **not** cover refactoring existing UI: extracting an inline HTML/CSS/JS blob into a
template/asset file, restructuring frontend code, renaming, or de-duplicating — as long as the
rendered output and behavior are unchanged — is ordinary refactoring and needs no design pass.

### Known Gotchas

See `docs/ISSUES-AND-LESSONS.md` for full details. Key ones:
- **Phone LLM params live in `phone.llm_temperature` / `phone.llm_max_tokens`** (effective: 0.1 / 80 from `config/settings.yaml`) — NOT top-level `llm:`. Post-refactor they flow through `PhonePipelineHooks.sampling_overrides()`, never Orchestrator params. Verify with: `grep -n 'sampling_overrides' src/telephony/phone_orchestrator.py`.
- **Phone call sampling requires stop sequences** — `stop=["\nUser:","\nThem:","\nHuman:","\nAgent:"]` + `repetition_penalty` + low temperature. Without these the LLM hallucinates dialogue. See `docs/llm-sampling-params.md`.
- **Playback queue must be unbounded** (`playback_maxsize: 0` in config) — bounded queue deadlocks the orchestrator when WebRTC drops
- **PlaybackAudioTrack needs real-time pacing** — without `asyncio.sleep` in `recv()`, aiortc sends audio in bursts (slow start, fast end)
- **ASR/LLM/TTS providers are stateful** — never share across concurrent requests. HTTP API uses per-request instances; the WebRTC orchestrator is safe because it processes sequentially.
- **aiortc connections drop after 10-25s** — use HTTP API (`/api/chat`) for reliable testing instead of WebRTC.
- **WebRTC requires HTTPS for mobile mic access** — self-signed certs in `certs/`; both entrypoints auto-enable TLS when `certs/cert.pem` + `key.pem` exist
- **Docker container code mismatch** — editing source on host updates the phone-gateway via bind mount (`docker compose restart phone-gateway`), but other containers (asr, llm, tts) need `docker compose build` then `up -d`.
- **Hot-reload prompts without Docker restart** — `curl -X POST -sk https://localhost:8090/reload-prompts` re-imports the prompts module. Next call uses new prompt (~2s iteration vs ~60s restart).
- **Operator REST actions target the first active call implicitly** — use the per-call WS channel when multiple calls are live. Operator audio monitor drops frames when its queue (maxsize 200) fills; whisper/inject are fire-and-forget with no error feedback.
- **Twilio signature validation is disabled for ngrok testing** — `phone.twilio.validate_signatures: false` in `config/settings.yaml`. Re-enable before pointing at a stable public URL.
- vLLM `max_tokens` must be less than `max-model-len` minus prompt length (ASR container is tight: `max-model-len 2048`)
- Qwen3 thinking mode (`/think`) must be explicitly disabled
- **Training data quality is critical** — self-play conversations frequently contain repetition loops. Always run `quality_filter()` before training. 80% of our first training data was contaminated.
- **`do_not_say` in prompts backfires** — telling LLMs "don't say X" draws attention to X. Use positive steering ("approach: rephrase your goal") instead.
- **LLM role framing: "help the user" beats "you are the caller"** — base LLMs resist "you are X, not Y" framings. Tell them to help a specific person ("Your job is to help Hrag by handling this call"). See `docs/prompt-engineering.md`.
- **Unsloth is single-GPU only** — its speed comes from kernel fusion within one GPU. Multi-GPU adds communication overhead that negates the gains.
- **SFTConfig vs TrainingArguments** — `TrainingArguments` silently ignores `packing=True`. Always use `SFTConfig` from TRL.
- **Benchmark runs are file-locked** — stale `benchmarks/results/benchmark.lock` must be deleted manually. TTFA excludes VAD onset (metadata only).

### Documentation Index

| Topic | Document |
|-------|----------|
| **Project organization, roadmap & north star (B3 resume anchor)** | `docs/project-organization.md` |
| Modularity refactor (current architecture rationale) | `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md` |
| Outbound intake design (planned, not built) | `docs/superpowers/specs/2026-05-19-outbound-chat-intake-design.md` |
| Training & fine-tuning | `docs/training-blueprint.md` |
| Custom voice (TTS LoRA) — scale/alpha tuning | `docs/voice-cloning.md` |
| Prompt engineering | `docs/prompt-engineering.md` |
| LLM sampling params | `docs/llm-sampling-params.md` |
| Sonnet vs local model comparison | `docs/model-comparison.md` |
| Known issues & lessons | `docs/ISSUES-AND-LESSONS.md` |
| Benchmark methodology | `docs/benchmark-guide.md` |
| Phone recovery patterns | `docs/PHONE-RECOVERY-GUIDE.md` |
| Services & ports | `docs/SERVICES.md` |

`README.md` (public-facing intro) and `ARCHITECTURE.md` (one-paragraph overview) are kept current as brief pointers back to this file. Historical/superseded docs live in `docs/archive/`.
