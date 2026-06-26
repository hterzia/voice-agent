#!/usr/bin/env python3
"""Encode audio clips with Qwen3-TTS-Tokenizer-12Hz for training.

Takes a JSONL manifest (from preprocess.py) and adds audio_codes to each entry
using the Qwen3-TTS codec (16 codebooks at 12.5 Hz).

Usage:
    python training/prepare_data.py --input training/manifest_train.jsonl --output training/data_train.jsonl
    python training/prepare_data.py --input training/manifest_val.jsonl --output training/data_val.jsonl --gpu 1
"""

import argparse
import json
import time


def main():
    parser = argparse.ArgumentParser(description="Encode audio with Qwen3-TTS tokenizer")
    parser.add_argument("--input", required=True, help="Input JSONL manifest")
    parser.add_argument("--output", required=True, help="Output JSONL with audio_codes")
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3-TTS-Tokenizer-12Hz",
        help="Tokenizer model path or HF ID",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSTokenizer

    device = f"cuda:{args.gpu}"
    print(f"Loading tokenizer from {args.tokenizer} on {device}...")
    t0 = time.time()
    tokenizer = Qwen3TTSTokenizer.from_pretrained(args.tokenizer, device_map=device)
    print(f"Loaded in {time.time() - t0:.1f}s")

    lines = [json.loads(line.strip()) for line in open(args.input)]
    print(f"Encoding {len(lines)} clips...")

    results = []
    batch_lines = []
    batch_audios = []

    for i, line in enumerate(lines):
        batch_lines.append(line)
        batch_audios.append(line["audio"])

        if len(batch_lines) >= args.batch_size or i == len(lines) - 1:
            t1 = time.time()
            enc = tokenizer.encode(batch_audios)
            for codes, entry in zip(enc.audio_codes, batch_lines, strict=False):
                entry["audio_codes"] = codes.cpu().tolist()
                results.append(entry)

            elapsed = time.time() - t1
            print(f"  [{len(results)}/{len(lines)}] batch of {len(batch_lines)} in {elapsed:.1f}s")
            batch_lines.clear()
            batch_audios.clear()

    with open(args.output, "w") as f:
        for entry in results:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nWrote {len(results)} entries to {args.output}")
    print("\nNext step: python training/train.py \\")
    print(f"  --train {args.output} --speaker hrag")


if __name__ == "__main__":
    main()
