"""Generate test corpus audio files via TTS.

Heavy module — only imported by 'benchmark corpus generate' CLI command.
Requires a running TTS server.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import yaml

from src.audio.codec import write_wav

log = logging.getLogger(__name__)


async def generate_corpus(corpus_dir: str | Path, config) -> None:
    """Generate WAV files for all corpus entries that don't have audio yet.

    Uses the project's TTS provider to synthesize ground_truth text,
    resamples from 24kHz to 16kHz, and saves as mono float32 WAV.
    """
    from src.tts.factory import create_tts_provider

    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "manifest.yaml"
    with open(manifest_path) as f:
        manifest = yaml.safe_load(f) or {}

    tts = create_tts_provider(
        config.tts.provider,
        config.tts.url,
        voice=config.tts.voice,
        speed=config.tts.speed,
        language=config.tts.language,
        stock_url=config.tts.stock_url,
    )

    cases = manifest.get("cases", [])
    generated = 0
    skipped = 0

    for case_def in cases:
        audio_rel = case_def["audio"]
        audio_path = corpus_dir / audio_rel
        ground_truth = case_def["ground_truth"]
        case_id = case_def["id"]

        if audio_path.exists():
            log.info("[%s] Already exists, skipping: %s", case_id, audio_rel)
            skipped += 1
            continue

        log.info("[%s] Generating: '%s' -> %s", case_id, ground_truth, audio_rel)

        try:
            # Synthesize at 24kHz
            chunks = []
            async for pcm_chunk in tts.synthesize_stream(ground_truth):
                chunks.append(pcm_chunk)

            if not chunks:
                log.warning("[%s] TTS produced no audio", case_id)
                continue

            audio_src = np.concatenate(chunks)

            # Resample the provider's output rate -> 16kHz
            audio_16k = _resample(audio_src, tts.output_sample_rate(), 16000)

            # Save as 16kHz mono WAV
            write_wav(audio_path, audio_16k, sample_rate=16000)

            duration = len(audio_16k) / 16000.0
            log.info("[%s] Saved: %.2fs audio (%d samples)", case_id, duration, len(audio_16k))
            generated += 1

        except Exception:
            log.exception("[%s] Failed to generate audio", case_id)

    await tts.close()
    log.info("Corpus generation complete: %d generated, %d skipped", generated, skipped)


def _resample(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Simple resample using linear interpolation.

    For benchmark corpus generation, quality is sufficient.
    Production code should use torchaudio.Resample with anti-aliasing.
    """
    if from_rate == to_rate:
        return audio
    ratio = to_rate / from_rate
    new_len = int(len(audio) * ratio)
    indices = np.linspace(0, len(audio) - 1, new_len)
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)
