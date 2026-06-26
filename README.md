# Voice Agent

> A local, self-hosted **voice-to-voice AI agent** — speak, get a spoken response, with every model running on local GPUs. Ships as two products on one backend: a browser voice assistant and an AI **phone gateway** that places and answers real phone calls.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Inference](https://img.shields.io/badge/inference-100%25%20local-orange) ![Status](https://img.shields.io/badge/status-research%20project-lightgrey)

No cloud model ever touches a live call. The only external dependencies are telephony (Twilio) and an *optional, offline* LLM judge used for scoring training data.

<!-- TODO(demo): drop a short GIF of the Orb browser UI and/or the operator console here — a clickable demo is the highest-leverage thing this README is missing. -->

```mermaid
flowchart LR
  subgraph In[" "]
    direction TB
    M[Mic]
    B[Browser · WebRTC]
    P[Phone / PSTN · Twilio]
  end
  In --> VAD[VAD<br/>Silero · CPU]
  VAD --> ASR[ASR<br/>Qwen3-ASR-1.7B]
  ASR --> LLM[LLM<br/>Gemma 4 26B-A4B MoE · fp8<br/>~40ms TTFT]
  LLM --> TTS[TTS<br/>Qwen3-TTS + cloned voice]
  TTS --> Out[Speaker / Browser / Phone]
  VAD -. barge-in: interrupt mid-response .-> LLM
```

## What it is

A single product-agnostic **Orchestrator** runs the `VAD → ASR → LLM → TTS` pipeline with real-time barge-in. Two products are built on top of it through a **hooks/composition interface** — they customize behavior without the core knowing they exist:

- **Orb** (`src/web`) — a browser voice assistant (`:8088`, WebRTC + a plain HTTP API).
- **Phone gateway** (`src/telephony`) — an AI call center (`:8090`) that does inbound and outbound calls over Twilio, with a **live operator console** (a human can take over, whisper, or steer a call mid-conversation) and per-call recordings.

## Engineering highlights

The interesting problems, and where to read the code:

- **Sub-100ms LLM latency on a full voice loop.** The phone brain is a **Gemma 4 26B-A4B Mixture-of-Experts** model served **fp8 on a single GPU** at **~40ms time-to-first-token / ~198 tok/s** — 26B-class quality at the latency of a 4B model, because only ~4B of its params are active per token. Getting there meant a real serving-optimization pass: e.g. vLLM's `--max-num-seqs 4` silently *doubles* TTFT by throttling the prefill budget — raising it to 16 cut TTFT 84ms→40ms. (`src/llm/vllm_client.py`, `docs/model-comparison.md`)
- **Barge-in that knows the difference between "uh-huh" and "stop."** Naive interruption cuts the agent off on every backchannel. This filters them: backchannels (`"uh-huh"`, `"yeah"`) are ignored, real interrupt cues (`"stop"`, `"wait"`) trigger an immediate cutoff. (`src/pipeline/interruption.py`)
- **One core, two products, enforced by tests.** The Orchestrator is product-agnostic; phone behavior is injected via composed hooks (`gate_audio`, `sampling_overrides`, `filter_token`, `on_tick`, `transform_response`), never parameters. `tests/test_modularity.py` AST-parses the import graph and **fails CI on layering violations** (pipeline may not import telephony/web; web and telephony stay independent). (`src/pipeline/{orchestrator,hooks}.py`, `src/telephony/phone_orchestrator.py`)
- **Real telephony, not a toy.** The Twilio transport bridges **μ-law 8kHz ↔ 16/24kHz** audio in real time, rendezvous's async webhooks with a `Future`, and uses an outbound fast-path that returns immediately and finishes wiring the pipeline when the call connects. A `CallManager` does non-blocking admission control (≤4 concurrent calls), an inbound wait-queue with TTL, and ordered teardown. (`src/telephony/transports/twilio/`)
- **A human-in-the-loop operator console.** Over three WebSocket channels an operator can `takeover` / `handback` / `whisper` (inject a system message on the next turn) / `inject` (TTS straight into the playback queue) / `steer` (rewrite the system prompt live). (`src/operator/`)
- **A training + evaluation flywheel.** Self-play generates conversations (10 dataset converters, aggressive quality-filtering of looping/degenerate dialogue), an **Opus judge scores them offline** for SFT/DPO pairs, and a **regression suite built from real failed calls** must pass before any new checkpoint can ship. (`training/`)

> The current production brain is **stock** Gemma 4 26B-A4B — earlier fine-tunes underperformed the stock baseline, so the training infra is kept for experiments rather than shipping a fine-tune. That's documented honestly in `docs/`, including the experiments that *didn't* work.

## Model stack

Runs on 2× RTX 5090. VAD is Silero on CPU.

| GPU | Service | Model | Port |
|-----|---------|-------|------|
| 0 | ASR | Qwen3-ASR-1.7B (vLLM) | 8003 |
| 0 | TTS | Qwen3-TTS-1.7B + cloned-voice LoRA | 8013 |
| 0 | TTS (stock voices) | Qwen3-TTS-1.7B-CustomVoice | 8014 |
| 1 | LLM | Gemma 4 26B-A4B MoE (vLLM, fp8) | 8012 |
| — | Orb web UI | FastAPI + VAD (CPU) | 8088 |
| — | Phone gateway | FastAPI + Twilio (CPU) | 8090 |

## Quick start

> **Hardware:** this is built for a 2× RTX 5090 workstation. It is not a laptop project — the model servers need real GPUs. Everything below the model servers (the orchestration, API, telephony, tests) is plain CPU Python.

```bash
# 1. Start the model servers + phone gateway
docker compose up -d
watch docker compose ps          # wait for healthy

# 2. Install the app (extras are defined in pyproject.toml)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,phone]"
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 3. Run Orb (browser voice assistant)
python -m src.web --port 8088
# open https://localhost:8088   (self-signed certs)
```

The HTTP API works from any device, no WebRTC required:

```bash
curl -sk https://localhost:8088/api/asr  -F audio=@test.wav
curl -sk https://localhost:8088/api/tts  -H "Content-Type: application/json" -d '{"text":"Hello"}' -o out.wav
curl -sk https://localhost:8088/api/chat -F audio=@test.wav -F 'history=[]'
```

## Tests & checks

```bash
pytest tests/ -v                 # large unit suite — no GPU or servers needed
pytest tests/ -k "not e2e" -v    # skip anything that hits the network
ruff check . && ruff format --check .
```

Unit tests are pure (no GPU, no running servers). E2E scripts live under `scripts/e2e/` and `tests/harness/` and require running servers (and, for telephony, a live Twilio call). See **`CONTRIBUTING.md`** for conventions.

## Project layout

```
src/
  pipeline/      product-agnostic orchestrator, hooks, interruption, streaming
  vad/ asr/      provider protocols + implementations (Silero, Qwen3-ASR)
  llm/ tts/      vLLM client, Qwen3-TTS server client, factories
  web/           Orb: FastAPI + WebRTC + HTTP API
  telephony/     phone gateway, Twilio transport, call manager
  operator/      live operator console (WebSocket)
training/        self-play, scoring, SFT/DPO, scenarios, regression suite
docs/            architecture, prompt engineering, gotchas, benchmarks
```

`ARCHITECTURE.md` is a one-paragraph overview; `CLAUDE.md` is the deep reference (full architecture, every command, and a hard-won list of gotchas).

## Responsible use

The phone gateway can place automated outbound calls. Using it that way is **your responsibility** and is regulated — comply with the TCPA and your local robocall/telemarketing and call-recording consent laws, disclose that the caller is automated where required, and only call parties who have consented. This project is provided for research and authorized use.

## License

[MIT](LICENSE) © 2026 Hrag
