"""Corpus loading and validation for benchmark test cases."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class TestCase:
    __test__ = False  # Prevent pytest collection warning
    id: str
    audio: np.ndarray
    ground_truth: str
    category: str


def load_corpus(
    corpus_dir: str | Path, suite: str | None = None, categories: list[str] | None = None
) -> list[TestCase]:
    corpus_dir = Path(corpus_dir)
    manifest = _load_manifest(corpus_dir)
    if suite and not categories:
        suites = manifest.get("suites", {})
        categories = suites.get(suite)
        if categories is None:
            raise ValueError(f"Unknown suite: {suite}")
    cases = []
    for case_def in manifest.get("cases", []):
        if categories and case_def["category"] not in categories:
            continue
        audio = _load_wav(corpus_dir / case_def["audio"])
        cases.append(
            TestCase(
                id=case_def["id"],
                audio=audio,
                ground_truth=case_def["ground_truth"],
                category=case_def["category"],
            )
        )
    return cases


def validate_corpus(corpus_dir: str | Path) -> list[str]:
    corpus_dir = Path(corpus_dir)
    errors = []
    try:
        manifest = _load_manifest(corpus_dir)
    except Exception as e:
        return [f"Cannot load manifest: {e}"]
    for case_def in manifest.get("cases", []):
        cid = case_def.get("id", "<unknown>")
        audio_path = corpus_dir / case_def.get("audio", "")
        if not audio_path.exists():
            errors.append(f"[{cid}] Audio file missing: {audio_path}")
            continue
        if not case_def.get("ground_truth", "").strip():
            errors.append(f"[{cid}] Empty ground_truth")
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getnchannels() != 1:
                    errors.append(f"[{cid}] Not mono ({wf.getnchannels()} ch)")
                if wf.getframerate() != 16000:
                    errors.append(f"[{cid}] Sample rate {wf.getframerate()}, expected 16000")
        except Exception as e:
            errors.append(f"[{cid}] Cannot read audio: {e}")
    return errors


def _load_manifest(corpus_dir: Path) -> dict:
    with open(corpus_dir / "manifest.yaml") as f:
        return yaml.safe_load(f) or {}


def _load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        int16 = np.frombuffer(raw, dtype=np.int16)
        return int16.astype(np.float32) / 32767.0
