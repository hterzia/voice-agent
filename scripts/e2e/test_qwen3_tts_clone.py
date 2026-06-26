#!/usr/bin/env python3
"""Quick test: Qwen3-TTS zero-shot voice cloning.

Usage:
    # With reference audio + transcript (best quality):
    python scripts/e2e/test_qwen3_tts_clone.py --ref voice.wav --ref-text "What I said in that clip" --text "Hello world"

    # With reference audio only (no transcript needed, lower quality):
    python scripts/e2e/test_qwen3_tts_clone.py --ref voice.wav --xvec --text "Hello world"

    # Use 0.6B model (faster, less VRAM):
    python scripts/e2e/test_qwen3_tts_clone.py --ref voice.wav --ref-text "..." --text "..." --small
"""

import argparse
import os
import sys
import time

# Suppress sox warning
os.environ.setdefault("SOX_SUPPRESS", "1")
import warnings

warnings.filterwarnings("ignore", message=".*sox.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*SoX.*")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS zero-shot voice cloning")
    parser.add_argument(
        "--ref", required=True, help="Reference audio file (WAV, 3+ seconds of your voice)"
    )
    parser.add_argument(
        "--ref-text", default=None, help="Transcript of the reference audio (best quality)"
    )
    parser.add_argument(
        "--text",
        default="This is a test of zero-shot voice cloning with Qwen 3 TTS.",
        help="Text to synthesize",
    )
    parser.add_argument(
        "--xvec", action="store_true", help="x-vector only mode (no transcript needed)"
    )
    parser.add_argument("--out", default="qwen3_cloned.wav", help="Output WAV file")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--small", action="store_true", help="Use 0.6B model instead of 1.7B")
    args = parser.parse_args()

    if not args.xvec and not args.ref_text:
        print("ERROR: Provide --ref-text (transcript of your reference audio) or use --xvec mode")
        sys.exit(1)

    import soundfile as sf
    import torch

    model_name = "Qwen/Qwen3-TTS-12Hz-0.6B-Base" if args.small else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    print(f"Loading {model_name} on cuda:{args.gpu}...")
    t0 = time.time()

    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        model_name,
        device_map=f"cuda:{args.gpu}",
        dtype=torch.bfloat16,
    )
    print(f"Model loaded in {time.time() - t0:.1f}s")

    print(f"Cloning voice from: {args.ref}")
    if args.ref_text:
        print(f"Reference transcript: {args.ref_text}")
    print(f"Generating: {args.text}")

    t0 = time.time()
    wavs, sr = model.generate_voice_clone(
        text=args.text,
        language="English",
        ref_audio=args.ref,
        ref_text=args.ref_text,
        x_vector_only_mode=args.xvec,
    )
    gen_time = time.time() - t0

    sf.write(args.out, wavs[0], sr)
    duration = len(wavs[0]) / sr
    print(
        f"Saved {args.out} ({duration:.1f}s audio, generated in {gen_time:.1f}s, RTF={gen_time / duration:.2f})"
    )


if __name__ == "__main__":
    main()
