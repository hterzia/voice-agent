"""Training-job helpers extracted from ``record_web.py`` (behavior-preserving).

These are the pure / side-effect-isolated pieces of the ``/api/train/start``
route:

- ``select_training_gpu`` — pick the CUDA device with the most free memory via
  ``nvidia-smi`` (falls back to GPU ``"1"``).
- ``build_training_manifests`` — turn the verified-clip list into the
  train/val manifest JSONL files (deterministic 90/10 split, ref clip excluded).

The thread body that actually shells out to ``prepare_data.py`` / ``train.py``
stays in ``record_web.py`` so the test suite's ``subprocess`` patching (which
targets ``training.record_web.subprocess``) keeps reaching it.
"""

import json
import random
import subprocess
from pathlib import Path


def select_training_gpu() -> str:
    """Return the CUDA_VISIBLE_DEVICES string for the GPU with the most free
    memory (avoiding GPU 0 which runs ASR/LLM is the practical effect), falling
    back to GPU ``"1"`` if ``nvidia-smi`` is unavailable or fails."""
    try:
        nvsmi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if nvsmi.returncode == 0:
            gpus = []
            for line in nvsmi.stdout.strip().splitlines():
                idx, free = line.split(",")
                gpus.append((int(idx.strip()), int(free.strip())))
            best_gpu = max(gpus, key=lambda x: x[1])[0]
            return str(best_gpu)
    except Exception:
        pass
    return "1"  # fallback to GPU 1


def build_training_manifests(
    verified: list[dict],
    ref_num: int,
    clips_dir: Path,
    training_dir: Path,
) -> tuple[Path, Path]:
    """Build train/val manifests from verified clips and write them to disk.

    Excludes the reference clip from training, attaches ``ref_audio`` to every
    entry, then does a deterministic (``random.seed(42)``) 90/10 train/val split
    and writes ``manifest_train.jsonl`` / ``manifest_val.jsonl`` under
    ``training_dir``. Returns ``(train_jsonl_path, val_jsonl_path)``.
    """
    ref_path = str((clips_dir / f"clip_{ref_num:04d}.wav").resolve())

    entries = []
    for e in verified:
        if e.get("clip_num") == ref_num:
            continue  # exclude ref from training
        entry = {
            "audio": e["audio"],
            "text": e["text"],
            "ref_audio": ref_path,
            "duration": e.get("duration", 0),
            "clip_num": e.get("clip_num"),
        }
        entries.append(entry)

    random.seed(42)
    random.shuffle(entries)
    n_val = max(1, int(len(entries) * 0.1))
    val_entries = entries[:n_val]
    train_entries = entries[n_val:]

    # Write manifest files
    train_jsonl = training_dir / "manifest_train.jsonl"
    val_jsonl = training_dir / "manifest_val.jsonl"
    for path, data in [(train_jsonl, train_entries), (val_jsonl, val_entries)]:
        with open(path, "w") as f:
            for e in data:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    return train_jsonl, val_jsonl
