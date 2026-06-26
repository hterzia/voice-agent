#!/usr/bin/env python3
"""Recording helper for TTS training data.

Run on your Mac. Records one clip at a time, showing the sentence to read.
Press Enter to start recording, Enter again to stop. Saves as 24kHz mono WAV.

Usage:
    pip install sounddevice soundfile numpy
    python record.py                    # start from sentence 1
    python record.py --start 51         # resume from sentence 51
    python record.py --batch 3          # start from batch 3
    python record.py --redo 14 27 103   # re-record specific sentences
"""

import argparse
import re
import sys
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 24000
SCRIPT_FILE = Path(__file__).parent.parent / "recording_script.md"
OUTPUT_DIR = Path(__file__).parent.parent / "clips"


def parse_script(path: Path):
    """Parse recording_script.md into list of (number, text, batch_name)."""
    sentences = []
    current_batch = ""
    current_style = ""
    text = path.read_text()

    for line in text.splitlines():
        # Detect batch headers
        if line.startswith("## Batch"):
            current_batch = line.lstrip("# ").strip()
            continue
        if line.startswith("*Style:"):
            current_style = line.strip("* ")
            continue

        # Match numbered sentences: "1. Text here"
        m = re.match(r"^(\d+)\.\s+(.+)$", line)
        if m:
            num = int(m.group(1))
            txt = m.group(2).strip()
            sentences.append((num, txt, current_batch, current_style))

    return sentences


def record_clip(sentence_num: int, text: str, batch: str, style: str, output_dir: Path):
    """Record a single clip interactively."""
    outfile = output_dir / f"clip_{sentence_num:04d}.wav"

    print(f"\n{'=' * 60}")
    print(f"  [{batch}]")
    print(f"  {style}")
    print(f"{'=' * 60}")
    print(f"\n  #{sentence_num}:  {text}\n")

    if outfile.exists():
        print(f"  (already recorded: {outfile.name})")
        resp = input("  [Enter] to re-record, [s] to skip: ").strip().lower()
        if resp == "s":
            return True

    input("  Press [Enter] to START recording...")

    # Record in background thread
    audio_chunks = []
    stop_event = threading.Event()

    def callback(indata, frames, _time_info, _status):
        if not stop_event.is_set():
            audio_chunks.append(indata.copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=callback,
        blocksize=1024,
    )
    stream.start()
    print("  Recording... Press [Enter] to STOP.")

    input()
    stop_event.set()
    stream.stop()
    stream.close()

    if not audio_chunks:
        print("  No audio captured! Try again.")
        return False

    audio = np.concatenate(audio_chunks, axis=0).squeeze()
    duration = len(audio) / SAMPLE_RATE

    # Trim leading/trailing silence (simple threshold)
    threshold = 0.01
    above = np.abs(audio) > threshold
    if above.any():
        first = max(0, np.argmax(above) - int(0.15 * SAMPLE_RATE))  # 150ms pad
        last = min(len(audio), len(audio) - np.argmax(above[::-1]) + int(0.15 * SAMPLE_RATE))
        audio = audio[first:last]

    duration = len(audio) / SAMPLE_RATE
    sf.write(str(outfile), audio, SAMPLE_RATE)
    print(f"  Saved: {outfile.name} ({duration:.1f}s)")

    # Play back
    resp = input("  [Enter] to continue, [p] to play back, [r] to redo: ").strip().lower()
    if resp == "p":
        sd.play(audio, SAMPLE_RATE)
        sd.wait()
        resp = input("  [Enter] to continue, [r] to redo: ").strip().lower()
    if resp == "r":
        outfile.unlink()
        return record_clip(sentence_num, text, batch, style, output_dir)

    return True


def main():
    parser = argparse.ArgumentParser(description="TTS training data recorder")
    parser.add_argument("--start", type=int, default=1, help="Start from sentence N")
    parser.add_argument("--batch", type=int, help="Start from batch N")
    parser.add_argument("--redo", type=int, nargs="+", help="Re-record specific sentences")
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR), help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    sentences = parse_script(SCRIPT_FILE)
    if not sentences:
        print("ERROR: No sentences found in script file")
        sys.exit(1)

    print(f"\nLoaded {len(sentences)} sentences from {SCRIPT_FILE.name}")
    print(f"Output: {output_dir}/")

    # Filter sentences based on args
    if args.redo:
        redo_set = set(args.redo)
        sentences = [s for s in sentences if s[0] in redo_set]
        print(f"Re-recording {len(sentences)} sentences: {args.redo}")
    elif args.batch:
        batch_starts = {
            1: 1,
            2: 51,
            3: 101,
            4: 151,
            5: 201,
            6: 251,
            7: 291,
            8: 321,
            9: 351,
            10: 401,
            11: 441,
            12: 471,
            13: 511,
            14: 531,
        }
        start = batch_starts.get(args.batch, 1)
        sentences = [s for s in sentences if s[0] >= start]
        print(f"Starting from batch {args.batch} (sentence {start})")
    else:
        sentences = [s for s in sentences if s[0] >= args.start]
        print(f"Starting from sentence {args.start}")

    # Check existing
    existing = len(list(output_dir.glob("clip_*.wav")))
    if existing:
        print(f"Found {existing} existing clips")

    print(f"\nReady to record {len(sentences)} sentences.")
    print("Controls: [Enter]=start/stop, [s]=skip, [p]=playback, [r]=redo, [q]=quit\n")

    try:
        for num, text, batch, style in sentences:
            if not record_clip(num, text, batch, style, output_dir):
                continue
    except (KeyboardInterrupt, EOFError):
        print("\n\nRecording session ended.")

    recorded = len(list(output_dir.glob("clip_*.wav")))
    total_duration = 0
    for f in output_dir.glob("clip_*.wav"):
        info = sf.info(str(f))
        total_duration += info.duration

    print(f"\nSession summary: {recorded} clips, {total_duration / 60:.1f} minutes total")
    print(f"Files in: {output_dir}/")
    print("\nTo transfer to server:")
    print(f"  scp -r {output_dir}/ hrag@<gpu-server>:/mnt/nvme_fast/workspace/stt/training/clips/")


if __name__ == "__main__":
    main()
