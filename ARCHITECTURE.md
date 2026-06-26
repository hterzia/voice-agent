# Architecture

Voice Agent is a local, self-hosted voice-to-voice AI agent. Audio flows through a
VAD (Silero) → ASR (Qwen3-ASR-1.7B) → LLM (Gemma 4 E4B) → TTS (Qwen3-TTS-12Hz-1.7B)
pipeline, all served from two RTX 5090s via vLLM and a custom TTS server. A
product-agnostic Orchestrator runs the pipeline; products customize it through a
hooks interface rather than parameters — the Phone gateway composes
`PhoneOrchestrator` + `PhonePipelineHooks` on top of the same core that drives the
Orb browser assistant. Two products share the one model backend: **Orb** (browser
voice assistant, :8088, WebRTC + HTTP API, bare-metal) and the **Phone gateway**
(AI call center, :8090, Docker, Twilio via a pinned ngrok domain, with operator
console and call recordings).

For details, see:

- `CLAUDE.md` — full architecture reference, commands, gotchas, doc index
- `docs/superpowers/specs/2026-04-19-modularity-refactor-design.md` — current design rationale (hooks, layering, registries)
- `docs/SERVICES.md` — services, ports, and health checks
- `docs/archive/ARCHITECTURE-2026-03-initial-design.md` — the original (superseded) design document
