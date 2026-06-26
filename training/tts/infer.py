#!/usr/bin/env python3
"""Generate audio from a fine-tuned Qwen3-TTS model.

Supports both LoRA adapter checkpoints and full SFT checkpoints.

Usage (LoRA):
    python training/infer.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --text "Hello world"

Usage (full SFT):
    python training/infer.py --checkpoint training/output/checkpoint-epoch-2 --full-sft --speaker hrag --text "Hello world"

Usage (batch from file):
    python training/infer.py --checkpoint training/output/checkpoint-epoch-9 --speaker hrag --text-file test_sentences.txt --out-dir samples/
"""

import argparse
import os
import time

import soundfile as sf
import torch


def load_lora_model(base_model_path, adapter_path, speaker_name, attn, dtype):
    from training.lora_utils import merge_lora

    return merge_lora(
        base_model_path,
        adapter_path,
        speaker_name,
        device="cuda:0",
        dtype=dtype,
        attn=attn,
    )


def load_sft_model(checkpoint_path, speaker_name, attn, dtype):
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        checkpoint_path,
        device_map="cuda:0",
        torch_dtype=dtype,
        attn_implementation=attn,
    )
    tts.model.eval()
    return tts


def main():
    parser = argparse.ArgumentParser(description="Generate audio from fine-tuned Qwen3-TTS")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    parser.add_argument("--base-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--speaker", default="hrag")
    parser.add_argument("--text", default=None, help="Text to synthesize")
    parser.add_argument("--text-file", default=None, help="File with one sentence per line")
    parser.add_argument(
        "--out", default="training/output/sample.wav", help="Output WAV (single text)"
    )
    parser.add_argument("--out-dir", default=None, help="Output directory (batch mode)")
    parser.add_argument("--full-sft", action="store_true")
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--language", default="English")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    if args.text is None and args.text_file is None:
        parser.error("Provide --text or --text-file")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    dtype = torch.bfloat16

    print(f"Loading model from {args.checkpoint}...")
    t0 = time.time()
    if args.full_sft:
        tts = load_sft_model(args.checkpoint, args.speaker, args.attn, dtype)
    else:
        tts = load_lora_model(args.base_model, args.checkpoint, args.speaker, args.attn, dtype)
    print(f"Loaded in {time.time() - t0:.1f}s")

    # Gather texts
    if args.text_file:
        with open(args.text_file) as f:
            texts = [line.strip() for line in f if line.strip()]
    else:
        texts = [args.text]

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    total_audio_dur = 0.0
    total_gen_time = 0.0

    for i, text in enumerate(texts):
        t1 = time.time()
        wavs, sr = tts.generate_custom_voice(
            text=text,
            speaker=args.speaker,
            language=args.language,
        )
        gen_time = time.time() - t1

        audio = wavs[0]
        duration = len(audio) / sr
        total_audio_dur += duration
        total_gen_time += gen_time
        rtf = gen_time / duration if duration > 0 else 0

        if args.out_dir:
            out_path = os.path.join(args.out_dir, f"sample_{i:04d}.wav")
        else:
            out_path = args.out

        sf.write(out_path, audio, sr)
        print(
            f"[{i + 1}/{len(texts)}] {out_path} "
            f"({duration:.1f}s audio, {gen_time:.1f}s gen, RTF={rtf:.2f})"
        )

    if len(texts) > 1:
        avg_rtf = total_gen_time / total_audio_dur if total_audio_dur > 0 else 0
        print(
            f"\nTotal: {total_audio_dur:.1f}s audio in {total_gen_time:.1f}s "
            f"(avg RTF={avg_rtf:.2f})"
        )


if __name__ == "__main__":
    main()
