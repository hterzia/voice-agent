#!/usr/bin/env python3
"""Evaluate a fine-tuned Qwen3-TTS model.

Generates audio for held-out test sentences, saves clips for listening,
and computes metrics (speaker similarity, CER) if dependencies are available.

Usage:
    python training/evaluate.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --val training/data_val.jsonl
    python training/evaluate.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --val training/data_val.jsonl --compute-secs --compute-cer
"""

import argparse
import json
import os
import time

import numpy as np
import soundfile as sf
import torch


def generate_samples(tts, entries, speaker, language, out_dir):
    """Generate audio for each entry and save to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    results = []

    for i, entry in enumerate(entries):
        text = entry["text"]
        ref_audio = entry.get("audio")  # ground truth path

        t0 = time.time()
        wavs, sr = tts.generate_custom_voice(
            text=text,
            speaker=speaker,
            language=language,
        )
        gen_time = time.time() - t0

        audio = wavs[0]
        duration = len(audio) / sr
        out_path = os.path.join(out_dir, f"gen_{i:04d}.wav")
        sf.write(out_path, audio, sr)

        results.append(
            {
                "idx": i,
                "text": text,
                "gen_path": out_path,
                "ref_path": ref_audio,
                "gen_duration": round(duration, 2),
                "gen_time": round(gen_time, 2),
                "rtf": round(gen_time / duration, 3) if duration > 0 else 0,
            }
        )

        print(f"  [{i + 1}/{len(entries)}] {duration:.1f}s audio, RTF={results[-1]['rtf']:.2f}")

    return results


def compute_secs(results):
    """Compute Speaker Embedding Cosine Similarity using SpeechBrain ECAPA-TDNN."""
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        print("  speechbrain not installed, skipping SECS. Install: pip install speechbrain")
        return None

    print("  Loading speaker encoder (ECAPA-TDNN)...")
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"},
    )

    similarities = []
    for r in results:
        if not r["ref_path"] or not os.path.isfile(r["ref_path"]):
            continue

        ref_emb = classifier.encode_batch(classifier.load_audio(r["ref_path"]).unsqueeze(0))
        gen_emb = classifier.encode_batch(classifier.load_audio(r["gen_path"]).unsqueeze(0))

        sim = torch.nn.functional.cosine_similarity(ref_emb, gen_emb).item()
        similarities.append(sim)

    if similarities:
        mean_secs = np.mean(similarities)
        print(f"  SECS: {mean_secs:.4f} (n={len(similarities)}, target > 0.85)")
        return mean_secs
    return None


def compute_cer(results, asr_url="http://localhost:8003"):
    """Compute CER by transcribing generated audio with our ASR server."""
    try:
        import httpx
    except ImportError:
        print("  httpx not installed, skipping CER")
        return None

    try:
        from jiwer import cer as jiwer_cer
    except ImportError:
        print("  jiwer not installed, skipping CER. Install: pip install jiwer")
        return None

    print(f"  Transcribing via ASR at {asr_url}...")
    errors = []

    for r in results:
        try:
            with open(r["gen_path"], "rb") as f:
                resp = httpx.post(
                    f"{asr_url}/v1/audio/transcriptions",
                    files={"file": ("audio.wav", f, "audio/wav")},
                    data={"model": "asr"},
                    timeout=30.0,
                )
            if resp.status_code == 200:
                transcript = resp.json().get("text", "")
                error = jiwer_cer(r["text"], transcript)
                errors.append(error)
        except Exception:
            pass

    if errors:
        mean_cer = np.mean(errors)
        print(f"  CER: {mean_cer:.4f} (n={len(errors)}, target < 0.05)")
        return mean_cer
    else:
        print("  CER: could not transcribe any samples (is ASR server running?)")
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Qwen3-TTS")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--speaker", default="hrag")
    parser.add_argument("--val", required=True, help="Validation JSONL")
    parser.add_argument("--out-dir", default="training/output/eval_samples")
    parser.add_argument("--full-sft", action="store_true")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--language", default="English")
    parser.add_argument("--compute-secs", action="store_true", help="Compute speaker similarity")
    parser.add_argument("--compute-cer", action="store_true", help="Compute CER via ASR")
    parser.add_argument("--asr-url", default="http://localhost:8003")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Load model (reuse infer.py logic)
    from training.tts.infer import load_lora_model, load_sft_model

    print(f"Loading model from {args.checkpoint}...")
    dtype = torch.bfloat16
    if args.full_sft:
        tts = load_sft_model(args.checkpoint, args.speaker, args.attn, dtype)
    else:
        tts = load_lora_model(args.base_model, args.checkpoint, args.speaker, args.attn, dtype)

    entries = [json.loads(line) for line in open(args.val)]
    print(f"Evaluating on {len(entries)} samples...")

    # Generate
    results = generate_samples(tts, entries, args.speaker, args.language, args.out_dir)

    # Report generation stats
    durations = [r["gen_duration"] for r in results]
    rtfs = [r["rtf"] for r in results]
    print("\nGeneration stats:")
    print(f"  Total audio:  {sum(durations):.1f}s")
    print(f"  Avg RTF:      {np.mean(rtfs):.3f}")
    print(f"  Avg duration: {np.mean(durations):.1f}s")

    # Optional metrics
    if args.compute_secs:
        print("\nSpeaker similarity (SECS):")
        compute_secs(results)

    if args.compute_cer:
        print("\nCharacter Error Rate (CER):")
        compute_cer(results, asr_url=args.asr_url)

    # Save results
    report_path = os.path.join(args.out_dir, "eval_results.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {report_path}")
    print(f"Audio samples in {args.out_dir}/ — listen to them!")


if __name__ == "__main__":
    main()
