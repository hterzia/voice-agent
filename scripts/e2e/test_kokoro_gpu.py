#!/usr/bin/env python3
"""
Test Kokoro TTS on RTX 5090 (cuda:3).

Usage:
    python scripts/e2e/test_kokoro_gpu.py
"""

import time

import soundfile as sf
import torch

DEVICE = "cuda:3"
VOICE = "af_heart"
SAMPLE_RATE = 24000

TEST_SENTENCES = [
    "Hello, this is a test of the Kokoro text to speech system.",
    "The quick brown fox jumps over the lazy dog.",
    "Voice agents need fast text to speech to feel natural and responsive.",
    "I can generate speech very quickly on modern GPU hardware.",
    "This sentence tests longer input with multiple clauses, commas, and pauses.",
]


def benchmark_pipeline(pipeline, text, label="", n_repeats=10):
    """Run n_repeats of a single sentence and report latency stats."""
    latencies = []
    audio = None
    for _r in range(n_repeats):
        torch.cuda.synchronize(device=DEVICE)
        t0 = time.perf_counter()
        for result in pipeline(text, voice=VOICE, speed=1):
            if result.audio is not None:
                audio = result.audio
        torch.cuda.synchronize(device=DEVICE)
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)

    if audio is None:
        print(f"{label}: No audio produced")
        return

    audio_dur = len(audio) / SAMPLE_RATE
    latencies.sort()
    mean = sum(latencies) / len(latencies)
    print(f"{label} ({n_repeats} runs):")
    print(f"  Audio: {audio_dur:.2f}s")
    print(
        f"  Min: {latencies[0]:.1f}ms | Median: {latencies[n_repeats // 2]:.1f}ms | Mean: {mean:.1f}ms | Max: {latencies[-1]:.1f}ms"
    )
    print(
        f"  Best RTF: {audio_dur / (latencies[0] / 1000):.1f}x | Median RTF: {audio_dur / (latencies[n_repeats // 2] / 1000):.1f}x"
    )
    return latencies, audio


def _bench_compile_reduce_overhead(model, pipeline, test_text):
    """torch.compile (reduce-overhead) benchmark; restores the original fn."""
    try:
        original_fwt = (
            model.forward_with_tokens.__wrapped__
            if hasattr(model.forward_with_tokens, "__wrapped__")
            else model.forward_with_tokens
        )
        compiled_fwt = torch.compile(original_fwt, mode="reduce-overhead")
        model.forward_with_tokens = compiled_fwt

        print("Compiling + warmup (first pass triggers compilation)...")
        for _ in range(5):
            for result in pipeline("Warmup sentence for torch compile.", voice=VOICE, speed=1):
                _ = result.audio
            torch.cuda.synchronize(device=DEVICE)
        print("Compilation done.")

        benchmark_pipeline(pipeline, test_text, "torch.compile + TF32")

        model.forward_with_tokens = original_fwt
    except Exception as e:
        print(f"torch.compile failed: {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()
        model.forward_with_tokens = original_fwt


def _bench_compile_max_autotune(model, pipeline, test_text):
    """torch.compile (max-autotune) benchmark; restores the original fn."""
    try:
        original_fwt = (
            model.forward_with_tokens.__wrapped__
            if hasattr(model.forward_with_tokens, "__wrapped__")
            else model.forward_with_tokens
        )
        compiled_fwt = torch.compile(original_fwt, mode="max-autotune")
        model.forward_with_tokens = compiled_fwt

        print("Compiling + warmup (max-autotune, slower first pass)...")
        for _ in range(5):
            for result in pipeline("Warmup sentence for torch compile.", voice=VOICE, speed=1):
                _ = result.audio
            torch.cuda.synchronize(device=DEVICE)
        print("Compilation done.")

        benchmark_pipeline(pipeline, test_text, "torch.compile max-autotune + TF32")

        model.forward_with_tokens = original_fwt
    except Exception as e:
        print(f"torch.compile max-autotune failed: {type(e).__name__}: {e}")
        model.forward_with_tokens = original_fwt


def main():
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
    print(f"GPU 3: {torch.cuda.get_device_name(3)}, SM: {torch.cuda.get_device_capability(3)}")
    print(f"Device: {DEVICE}")
    print()

    # --- Load model on specific GPU ---
    from kokoro import KPipeline
    from kokoro.model import KModel

    print("Loading KModel...")
    t0 = time.perf_counter()
    model = KModel(repo_id="hexgrad/Kokoro-82M").to(DEVICE).eval()
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.2f}s")

    param_count = sum(p.numel() for p in model.parameters())
    mem_mb = sum(p.element_size() * p.numel() for p in model.parameters()) / 1024 / 1024
    print(f"Parameters: {param_count / 1e6:.1f}M, GPU memory: {mem_mb:.1f} MB")
    print()

    # --- Create pipeline with shared model ---
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)

    # --- Warmup ---
    print("Warmup (3 passes)...")
    for _ in range(3):
        for result in pipeline("Warmup sentence.", voice=VOICE, speed=1):
            _ = result.audio
        torch.cuda.synchronize(device=DEVICE)
    print("Done.")
    print()

    # --- Benchmark all sentences ---
    print("=" * 60)
    print("BENCHMARK: Multiple sentences (FP32, no compile)")
    print("=" * 60)

    total_audio_dur = 0
    total_infer_time = 0

    for i, text in enumerate(TEST_SENTENCES):
        torch.cuda.synchronize(device=DEVICE)
        t0 = time.perf_counter()
        audios = []
        for result in pipeline(text, voice=VOICE, speed=1):
            if result.audio is not None:
                audios.append(result.audio)
        torch.cuda.synchronize(device=DEVICE)
        infer_time = time.perf_counter() - t0

        if audios:
            audio = torch.cat(audios)
            audio_dur = len(audio) / SAMPLE_RATE
            rtf = audio_dur / infer_time
            total_audio_dur += audio_dur
            total_infer_time += infer_time
            print(f'[{i + 1}] "{text[:55]}{"..." if len(text) > 55 else ""}"')
            print(
                f"    Audio: {audio_dur:.2f}s | Inference: {infer_time * 1000:.1f}ms | RTF: {rtf:.1f}x"
            )
            if i == 0:
                sf.write("/tmp/kokoro_test_gpu.wav", audio.numpy(), SAMPLE_RATE)
                print("    Saved: /tmp/kokoro_test_gpu.wav")

    print(
        f"\nTOTAL: {total_audio_dur:.2f}s audio in {total_infer_time * 1000:.1f}ms = {total_audio_dur / total_infer_time:.1f}x RTF"
    )
    print()

    # --- Single sentence latency ---
    test_text = "Hello, how are you doing today?"
    print("=" * 60)
    print("LATENCY: Single sentence repeated")
    print("=" * 60)
    benchmark_pipeline(pipeline, test_text, "FP32 baseline")
    print()

    # --- Enable TF32 matmul ---
    print("=" * 60)
    print("TF32 MATMUL TEST")
    print("=" * 60)
    torch.set_float32_matmul_precision("high")
    print("Set torch.set_float32_matmul_precision('high')")
    # Warmup after TF32 enable
    for _ in range(3):
        for result in pipeline("Warmup.", voice=VOICE, speed=1):
            _ = result.audio
        torch.cuda.synchronize(device=DEVICE)
    benchmark_pipeline(pipeline, test_text, "FP32 + TF32 matmul")
    print()

    # --- torch.compile on forward_with_tokens ---
    print("=" * 60)
    print("torch.compile TEST (forward_with_tokens)")
    print("=" * 60)
    _bench_compile_reduce_overhead(model, pipeline, test_text)
    print()

    # --- torch.compile mode='max-autotune' ---
    print("=" * 60)
    print("torch.compile TEST (max-autotune)")
    print("=" * 60)
    _bench_compile_max_autotune(model, pipeline, test_text)
    print()

    # --- GPU memory usage ---
    allocated = torch.cuda.memory_allocated(3) / 1024 / 1024
    reserved = torch.cuda.memory_reserved(3) / 1024 / 1024
    print(f"GPU memory: {allocated:.1f}MB allocated, {reserved:.1f}MB reserved")


if __name__ == "__main__":
    main()
