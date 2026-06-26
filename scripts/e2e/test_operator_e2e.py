#!/usr/bin/env python3
"""End-to-end test for operator takeover/handback — no Twilio or phone needed.

Runs the full pipeline (VAD -> ASR -> LLM -> TTS) in loopback mode and
exercises the operator takeover -> speak -> handback -> AI resumes flow.

Requires model servers running (vLLM ASR + LLM + TTS):
    docker compose up -d
    # wait until all services are healthy

Usage:
    python scripts/e2e/test_operator_e2e.py
    python scripts/e2e/test_operator_e2e.py --scenario operator_takeover
"""

import argparse
import asyncio
import logging
import sys
import time
import wave
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
for name in ["httpcore", "httpx", "asyncio", "uvicorn", "uvicorn.access"]:
    logging.getLogger(name).setLevel(logging.WARNING)

log = logging.getLogger("test_operator")


# -- Helpers ----------------------------------------------------------------


def load_wav_f32(path, target_sr=16000):
    """Load a WAV file and return float32 samples at target_sr."""
    with wave.open(path, "r") as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    pcm_f32 = pcm.astype(np.float32) / 32768.0
    if sr != target_sr:
        import torch
        import torchaudio

        tensor = torch.from_numpy(pcm_f32).unsqueeze(0)
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        pcm_f32 = resampler(tensor).squeeze(0).numpy()
    return pcm_f32


async def feed_audio(capture_q, pcm_f32, chunk_size=512, interval=0.032):
    """Feed float32 audio into the capture queue as chunks."""
    for i in range(0, len(pcm_f32), chunk_size):
        chunk = pcm_f32[i : i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        try:
            capture_q.sync_q.put_nowait(chunk)
        except Exception:
            pass
        await asyncio.sleep(interval)


async def feed_silence(capture_q, num_chunks, chunk_size=512, interval=0.032):
    """Feed silence chunks into the capture queue."""
    for _ in range(num_chunks):
        capture_q.sync_q.put_nowait(np.zeros(chunk_size, dtype=np.float32))
        await asyncio.sleep(interval)


async def drain_playback(playback_q, timeout=5.0):
    """Collect all audio from the playback queue until timeout. Returns list of chunks."""
    chunks = []
    try:
        while True:
            chunk = await asyncio.wait_for(playback_q.async_q.get(), timeout=timeout)
            chunks.append(chunk)
            # After first chunk, use shorter timeout for remaining
            timeout = 1.0
    except TimeoutError:
        pass
    return chunks


def load_scenario(path):
    """Load a scenario YAML file."""
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


# -- Test phases ------------------------------------------------------------


async def phase1_ai_greeting(capture_q, playback_q, state, config, scenario):
    """Phase 1: Feed audio, verify AI responds."""
    turn = scenario["ai_turns"][0]
    audio_path = turn["audio"]

    log.info("Phase 1: Feeding %s", audio_path)
    t0 = time.monotonic()

    pcm = load_wav_f32(audio_path)
    await feed_audio(capture_q, pcm)

    silence_chunks = int(1.5 * config.vad.min_silence_duration_ms / 32)
    await feed_silence(capture_q, silence_chunks)

    # Wait for AI response
    chunks = await drain_playback(playback_q, timeout=10.0)
    latency_ms = (time.monotonic() - t0) * 1000

    if not chunks:
        return False, latency_ms, "No playback audio received — AI did not respond"

    total_samples = sum(len(c) for c in chunks)
    log.info(
        "Phase 1: Got %d audio chunks (%d samples) in %.0fms",
        len(chunks),
        total_samples,
        latency_ms,
    )
    return True, latency_ms, "AI responded"


async def phase2_operator_takeover(capture_q, playback_q, state, config, scenario):
    """Phase 2: Takeover, verify pipeline is paused."""
    from src.state import AgentState

    op = scenario["operator"]
    audio_path = op.get("takeover_audio", "benchmarks/corpus/short/hello.wav")

    log.info("Phase 2: Operator takeover")

    # Wait for the orchestrator to finish Phase 1's turn.  The
    # orchestrator checks for OPERATOR both before and after getting
    # a transcript, so we can set it at any time.
    for _ in range(50):  # up to 5s
        if state.state == AgentState.LISTENING:
            break
        await asyncio.sleep(0.1)
    else:
        log.warning("Pipeline did not return to LISTENING (state=%s)", state.state.value)

    t0 = time.monotonic()

    # Takeover sequence (mirrors gateway._operator_takeover)
    state.request_stop_playback()
    state.transition(AgentState.OPERATOR)

    # Drain any in-flight TTS audio
    try:
        while True:
            playback_q.async_q.get_nowait()
    except asyncio.QueueEmpty:
        pass

    # Feed audio while in operator mode.  The VAD/ASR loop still runs and
    # will produce a transcript, but the pipeline loop should pick up the
    # OPERATOR state on its next iteration (after the transcript arrives
    # from _asr_output_q.get()) and drain it instead of feeding to LLM.
    pcm = load_wav_f32(audio_path)
    await feed_audio(capture_q, pcm)

    silence_chunks = int(1.5 * config.vad.min_silence_duration_ms / 32)
    await feed_silence(capture_q, silence_chunks)

    # Wait for ASR to process + verify no LLM/TTS response leaks through
    await asyncio.sleep(3.0)
    leaked_chunks = []
    try:
        while True:
            leaked_chunks.append(playback_q.async_q.get_nowait())
    except asyncio.QueueEmpty:
        pass

    latency_ms = (time.monotonic() - t0) * 1000

    if leaked_chunks:
        total_samples = sum(len(c) for c in leaked_chunks)
        return (
            False,
            latency_ms,
            (
                f"Pipeline leaked {len(leaked_chunks)} audio chunks "
                f"({total_samples} samples) during operator mode"
            ),
        )

    current = state.state
    if current != AgentState.OPERATOR:
        return False, latency_ms, f"State drifted to {current.value} (expected OPERATOR)"

    log.info("Phase 2: Pipeline correctly paused in %.0fms", latency_ms)
    return True, latency_ms, "Pipeline paused during operator mode"


async def phase3_handback(capture_q, playback_q, state, config, scenario, conversation):
    """Phase 3: Handback, verify AI resumes."""
    from src.state import AgentState

    op = scenario["operator"]
    context = op.get("handback_context", "Operator handled the call")
    resume_turn = scenario["resume_turns"][0]
    audio_path = resume_turn["audio"]

    log.info("Phase 3: Operator handback (context: %s)", context[:60])
    t0 = time.monotonic()

    # Handback sequence (mirrors gateway._operator_handback)
    conversation.add_assistant(f"[Operator spoke to the caller: {context}]")
    state.clear_stop_playback()
    state.transition(AgentState.LISTENING)

    # Brief pause for orchestrator to notice the state change
    await asyncio.sleep(0.5)

    # Feed audio — AI should process this and respond
    pcm = load_wav_f32(audio_path)
    await feed_audio(capture_q, pcm)

    silence_chunks = int(1.5 * config.vad.min_silence_duration_ms / 32)
    await feed_silence(capture_q, silence_chunks)

    # Wait for AI response
    chunks = await drain_playback(playback_q, timeout=10.0)
    latency_ms = (time.monotonic() - t0) * 1000

    if not chunks:
        return False, latency_ms, "No playback audio after handback — AI did not resume"

    total_samples = sum(len(c) for c in chunks)
    log.info(
        "Phase 3: Got %d audio chunks (%d samples) in %.0fms",
        len(chunks),
        total_samples,
        latency_ms,
    )
    return True, latency_ms, "AI resumed after handback"


# -- Main -------------------------------------------------------------------


async def run_test(scenario_path):
    """Run the full operator takeover e2e test."""
    import janus

    from src.config import load_settings
    from src.llm.conversation import ConversationManager
    from src.pipeline.orchestrator import Orchestrator
    from src.providers import create_providers
    from src.state import AgentStateManager

    scenario = load_scenario(scenario_path)
    log.info("Loaded scenario: %s", scenario["name"])

    config = load_settings()
    state = AgentStateManager()
    capture_q = janus.Queue(maxsize=config.queues.vad_audio_maxsize)
    playback_q = janus.Queue(maxsize=0)
    vad, asr, llm, tts = create_providers(config)

    if tts is None:
        log.error("TTS provider not created — check config and model servers")
        return False

    conversation = ConversationManager(
        system_prompt="You are a helpful voice assistant on a phone call. Keep responses short."
    )

    orchestrator = Orchestrator(
        config=config,
        state=state,
        vad=vad,
        asr=asr,
        llm=llm,
        tts=tts,
        capture_queue=capture_q,
        playback_queue=playback_q,
        conversation=conversation,
    )
    orch_task = asyncio.create_task(orchestrator.run())

    results = []

    try:
        # Phase 1: AI greeting
        ok, lat, msg = await phase1_ai_greeting(capture_q, playback_q, state, config, scenario)
        results.append(("Phase 1 — AI greeting", ok, lat, msg))

        if not ok:
            log.warning("Phase 1 failed — skipping subsequent phases")
            results.append(("Phase 2 — Operator takeover", False, 0, "Skipped (Phase 1 failed)"))
            results.append(("Phase 3 — Handback + AI resume", False, 0, "Skipped (Phase 1 failed)"))
        else:
            # Phase 2: Operator takeover
            ok2, lat2, msg2 = await phase2_operator_takeover(
                capture_q, playback_q, state, config, scenario
            )
            results.append(("Phase 2 — Operator takeover", ok2, lat2, msg2))

            # Phase 3: Handback
            ok3, lat3, msg3 = await phase3_handback(
                capture_q, playback_q, state, config, scenario, conversation
            )
            results.append(("Phase 3 — Handback + AI resume", ok3, lat3, msg3))

    except Exception as e:
        log.exception("Test error: %s", e)
        results.append(("ERROR", False, 0, str(e)))
    finally:
        orch_task.cancel()
        try:
            await orch_task
        except asyncio.CancelledError:
            pass

    # -- Report --
    print()
    print("=" * 60)
    print("  Operator Takeover E2E Results")
    print("=" * 60)

    all_pass = True
    for name, ok, lat, msg in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        lat_str = f"{lat:.0f}ms" if lat > 0 else "--"
        print(f"  [{status}] {name}  ({lat_str})")
        print(f"         {msg}")

    print()
    total_lat = sum(r[2] for r in results)
    passes = sum(1 for r in results if r[1])
    total = len(results)
    print(f"  {passes}/{total} phases passed  |  Total time: {total_lat / 1000:.1f}s")
    print("=" * 60)
    print()

    return all_pass


def parse_args():
    p = argparse.ArgumentParser(description="Operator takeover/handback e2e test (no phone needed)")
    p.add_argument(
        "--scenario",
        default="operator_takeover",
        help="Scenario YAML name from benchmarks/phone_scenarios/ (default: operator_takeover)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    scenario_path = f"benchmarks/phone_scenarios/{args.scenario}.yaml"
    if not Path(scenario_path).exists():
        log.error("Scenario not found: %s", scenario_path)
        sys.exit(1)

    ok = asyncio.run(run_test(scenario_path))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
