#!/usr/bin/env python3
"""Preprocess recorded clips for Qwen3-TTS fine-tuning.

Reads clips from training/clips/ and transcripts from recording_script.md,
validates audio quality, optionally verifies transcripts via ASR, and
generates JSONL manifests for training.

Usage:
    python training/preprocess.py --ref-clip 1
    python training/preprocess.py --ref-clip 1 --verify
    python training/preprocess.py --ref-clip 1 --verify --cer-threshold 0.2
"""

import argparse
import json
import random
import re
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
ASR_URL_DEFAULT = "https://localhost:8088/api/asr"
SCRIPT_FILE = Path(__file__).parent.parent / "recording_script.md"


def parse_script(path: Path) -> dict:
    """Parse recording_script.md into {number: (text, batch, style)}."""
    sentences = {}
    current_batch = ""
    current_style = ""

    for line in path.read_text().splitlines():
        if line.startswith("## Batch"):
            current_batch = line.lstrip("# ").strip()
            continue
        if line.startswith("*Style:"):
            current_style = line.strip("* ")
            continue
        m = re.match(r"^(\d+)\.\s+(.+)$", line)
        if m:
            num = int(m.group(1))
            txt = m.group(2).strip()
            sentences[num] = (txt, current_batch, current_style)

    return sentences


def validate_clip(path: Path) -> tuple:
    """Validate audio clip. Returns (ok, reason, duration_s)."""
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception as e:
        return False, f"read error: {e}", 0.0

    duration = n_frames / sr

    if sr != SAMPLE_RATE:
        return False, f"sample rate {sr} != {SAMPLE_RATE}", duration
    if channels != 1:
        return False, f"{channels} channels (need mono)", duration

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        audio = np.frombuffer(raw, dtype=np.float32)

    peak = np.max(np.abs(audio))
    clip_ratio = np.mean(np.abs(audio) > 0.99)

    if clip_ratio > 0.001:
        return False, f"clipping ({clip_ratio:.4f} of samples)", duration
    if peak < 0.01:
        return False, "too quiet (peak < 0.01)", duration
    if duration < 0.5:
        return False, f"too short ({duration:.1f}s)", duration
    if duration > 30.0:
        return False, f"too long ({duration:.1f}s)", duration

    return True, "ok", duration


def _int_to_words(n: int) -> str:
    """Convert integer to English words (0 to 999,999,999)."""
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + _int_to_words(-n)

    ones = [
        "",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    parts = []
    if n >= 1_000_000:
        parts.append(_int_to_words(n // 1_000_000) + " million")
        n %= 1_000_000
    if n >= 1000:
        parts.append(_int_to_words(n // 1000) + " thousand")
        n %= 1000
    if n >= 100:
        parts.append(ones[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        parts.append(tens[n // 10] + (" " + ones[n % 10] if n % 10 else ""))
    elif n > 0:
        parts.append(ones[n])

    return " ".join(parts)


def normalize_for_cer(text: str) -> str:
    """Normalize text so digit forms and word forms compare equal.

    Converts digit sequences to words, strips punctuation, collapses whitespace.
    Example: "24,000 Hz" → "twenty four thousand hz"
    """
    text = text.lower()

    # Remove commas inside numbers: "24,000" → "24000"
    text = re.sub(r"(\d),(\d)", r"\1\2", text)

    # Expand common symbols before stripping punctuation
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)
    text = re.sub(r"\$\s*(\d)", r"\1 dollars", text)

    # Handle decimals: "3.14" → "three point fourteen"
    def _decimal_to_words(m):
        whole, frac = m.group(1), m.group(2)
        whole_w = _int_to_words(int(whole))
        frac_w = _int_to_words(int(frac))
        return whole_w + " point " + frac_w

    text = re.sub(r"\b(\d+)\.(\d+)\b", _decimal_to_words, text)

    # Handle ordinals: "1st" → "first", "23rd" → "twenty third"
    ordinal_special = {
        1: "first",
        2: "second",
        3: "third",
        5: "fifth",
        8: "eighth",
        9: "ninth",
        12: "twelfth",
    }

    def _ordinal_to_words(m):
        n = int(m.group(1))
        if n in ordinal_special:
            return ordinal_special[n]
        # For compound ordinals like 23rd, make the last word ordinal
        # e.g. "twenty three" → "twenty third"
        w = _int_to_words(n)
        prefix, last = (w.rsplit(" ", 1) + [""])[:2] if " " in w else ("", w)
        # Convert last word to ordinal form
        irregular = {
            "one": "first",
            "two": "second",
            "three": "third",
            "five": "fifth",
            "eight": "eighth",
            "nine": "ninth",
            "twelve": "twelfth",
        }
        if last in irregular:
            last = irregular[last]
        elif last.endswith("y"):
            last = last[:-1] + "ieth"
        else:
            last = last + "th"
        return (prefix + " " + last).strip()

    text = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", _ordinal_to_words, text)

    # Replace remaining digit sequences with words
    def _digits_to_words(m):
        return _int_to_words(int(m.group()))

    text = re.sub(r"\b\d+\b", _digits_to_words, text)

    # Strip punctuation and collapse whitespace
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via edit distance (no external deps).

    Both texts are normalized so that digit and word forms of numbers
    compare equal (e.g. "24000" vs "twenty four thousand").
    """
    ref = normalize_for_cer(reference)
    hyp = normalize_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    # Levenshtein distance on characters
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            ins = dp[j] + 1
            delete = dp[j - 1] + 1
            sub = prev + (0 if ref[i - 1] == hyp[j - 1] else 1)
            prev = dp[j]
            dp[j] = min(ins, delete, sub)
    return dp[m] / n


def verify_transcripts(entries: list, asr_url: str, cer_threshold: float) -> tuple:
    """Run each clip through ASR and compare to expected text.

    Returns (verified, flagged) where flagged entries have CER > threshold.
    """
    import httpx

    print(f"\nVerifying transcripts via ASR at {asr_url}...")
    print(f"  CER threshold: {cer_threshold:.0%} (clips above this are flagged)")

    verified = []
    flagged = []

    for i, entry in enumerate(entries):
        clip_path = entry["audio"]
        expected = entry["text"]

        try:
            with open(clip_path, "rb") as f:
                resp = httpx.post(
                    asr_url,
                    files={"audio": ("clip.wav", f, "audio/wav")},
                    timeout=30.0,
                    verify=False,  # self-signed cert
                )
            if resp.status_code != 200:
                print(f"  WARN: ASR failed for clip {entry['clip_num']} (HTTP {resp.status_code})")
                verified.append(entry)  # keep it, can't verify
                continue

            transcript = resp.json().get("transcript", "")
            cer = compute_cer(expected, transcript)
            entry["asr_transcript"] = transcript
            entry["cer"] = round(cer, 4)

            if cer > cer_threshold:
                flagged.append(entry)
                print(f'  FLAGGED clip {entry["clip_num"]} (CER={cer:.0%}): "{transcript[:60]}..."')
            else:
                verified.append(entry)

        except Exception as e:
            print(f"  WARN: Could not verify clip {entry['clip_num']}: {e}")
            verified.append(entry)

        # Progress
        if (i + 1) % 10 == 0 or i == len(entries) - 1:
            print(f"  [{i + 1}/{len(entries)}] verified", end="\r")

    print()
    return verified, flagged


def _parse_args():
    parser = argparse.ArgumentParser(description="Preprocess clips for Qwen3-TTS fine-tuning")
    parser.add_argument(
        "--clips-dir",
        type=str,
        default=str(Path(__file__).parent.parent / "clips"),
    )
    parser.add_argument(
        "--ref-clip",
        type=int,
        default=None,
        help="Clip number to use as reference audio (auto-detected from web UI if not provided)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).parent.parent / "manifest"),
        help="Output path prefix (creates {prefix}_train.jsonl and {prefix}_val.jsonl)",
    )
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run ASR on each clip and flag mismatched transcripts",
    )
    parser.add_argument(
        "--asr-url",
        type=str,
        default=ASR_URL_DEFAULT,
        help="ASR endpoint URL",
    )
    parser.add_argument(
        "--cer-threshold",
        type=float,
        default=0.15,
        help="CER threshold for flagging clips (default: 0.15 = 15%%)",
    )
    return parser.parse_args()


def _resolve_reference_clip(args, clips_dir):
    sentences = parse_script(SCRIPT_FILE)
    print(f"Loaded {len(sentences)} sentences from {SCRIPT_FILE.name}")

    # Resolve reference clip: CLI arg > ref_clip.json (from web UI) > error
    ref_clip_num = args.ref_clip
    if ref_clip_num is None:
        ref_json = Path(__file__).parent.parent / "ref_clip.json"
        if ref_json.exists():
            ref_clip_num = json.loads(ref_json.read_text()).get("clip_num")
            print(f"Auto-detected reference clip from web UI: clip {ref_clip_num}")
        else:
            print("ERROR: No reference clip specified.")
            print("  Either select one in the web recorder, or pass --ref-clip N")
            sys.exit(1)

    ref_path = clips_dir / f"clip_{ref_clip_num:04d}.wav"
    if not ref_path.exists():
        print(f"ERROR: Reference clip not found: {ref_path}")
        sys.exit(1)

    ref_ok, ref_reason, ref_dur = validate_clip(ref_path)
    if not ref_ok:
        print(f"WARNING: Reference clip has issues: {ref_reason}")
    print(f"Reference audio: {ref_path.name} ({ref_dur:.1f}s)")

    return sentences, ref_clip_num, ref_path


def _collect_entries(clips_dir, sentences, ref_clip_num, ref_path):
    # Process clips
    clips = sorted(clips_dir.glob("clip_*.wav"))
    print(f"Found {len(clips)} clips in {clips_dir}/")

    entries = []
    skipped = []
    for clip in clips:
        m = re.match(r"clip_(\d+)\.wav", clip.name)
        if not m:
            continue
        num = int(m.group(1))

        if num == ref_clip_num:
            continue  # don't train on the reference clip

        if num not in sentences:
            skipped.append((clip.name, "no transcript"))
            continue

        text, batch, style = sentences[num]
        ok, reason, duration = validate_clip(clip)
        if not ok:
            skipped.append((clip.name, reason))
            continue

        entries.append(
            {
                "audio": str(clip.resolve()),
                "text": text,
                "ref_audio": str(ref_path.resolve()),
                "duration": round(duration, 2),
                "clip_num": num,
                "batch": batch,
            }
        )

    # Report
    total_dur = sum(e["duration"] for e in entries)
    print(f"\nValid: {len(entries)} clips ({total_dur / 60:.1f} min)")
    if skipped:
        print(f"Skipped: {len(skipped)} clips")
        for name, reason in skipped[:10]:
            print(f"  {name}: {reason}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")

    if not entries:
        print("ERROR: No valid clips found")
        sys.exit(1)

    return entries


def _run_verification(args, entries):
    # ASR verification (optional)
    if args.verify:
        entries, flagged = verify_transcripts(entries, args.asr_url, args.cer_threshold)
        if flagged:
            print(f"\n{len(flagged)} clips flagged — re-record these:")
            for e in flagged:
                print(f'  clip {e["clip_num"]}: CER={e["cer"]:.0%} — "{e["text"][:50]}..."')

            flagged_path = Path(f"{args.output}_flagged.jsonl")
            with open(flagged_path, "w") as f:
                for e in flagged:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            print(f"Wrote {flagged_path.name}")
        else:
            print(f"\nAll {len(entries)} clips passed ASR verification")

        if not entries:
            print("ERROR: No clips passed verification")
            sys.exit(1)

    return entries


def _split_write_report(args, entries):
    # Train/val split
    random.seed(args.seed)
    random.shuffle(entries)
    n_val = max(1, int(len(entries) * args.val_split))
    val_entries = entries[:n_val]
    train_entries = entries[n_val:]

    # Write
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    train_path = Path(f"{args.output}_train.jsonl")
    val_path = Path(f"{args.output}_val.jsonl")

    for path, data in [(train_path, train_entries), (val_path, val_entries)]:
        with open(path, "w") as f:
            for entry in data:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        dur = sum(e["duration"] for e in data)
        print(f"Wrote {path.name}: {len(data)} clips ({dur / 60:.1f} min)")

    # Summary by batch
    batch_counts = Counter(e["batch"] for e in entries)
    print("\nClips by batch:")
    for batch, count in sorted(batch_counts.items()):
        print(f"  {batch}: {count}")

    print("\nNext step: python training/prepare_data.py \\")
    print(f"  --input {train_path} --output training/data_train.jsonl")
    print("  python training/prepare_data.py \\")
    print(f"  --input {val_path} --output training/data_val.jsonl")


def main():
    args = _parse_args()

    clips_dir = Path(args.clips_dir)
    if not clips_dir.exists():
        print(f"ERROR: Clips directory not found: {clips_dir}")
        print("Record clips first: python training/record.py")
        sys.exit(1)

    sentences, ref_clip_num, ref_path = _resolve_reference_clip(args, clips_dir)

    entries = _collect_entries(clips_dir, sentences, ref_clip_num, ref_path)

    entries = _run_verification(args, entries)

    _split_write_report(args, entries)


if __name__ == "__main__":
    main()
