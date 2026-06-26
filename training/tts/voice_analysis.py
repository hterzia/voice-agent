"""Voice/clip analysis helpers for the web recording tool.

Extracted verbatim from ``record_web.py`` (behavior-preserving):

- ``_analyze_clip_quality`` — reference-audio suitability scoring (feeds the
  ``/api/recommend-ref`` route).
- ``_compute_waveform`` / ``_accent_for_samples`` / ``_voice_sort_key`` — the
  voice-compare (LoRA scale sweep) helpers feeding ``/api/voice-samples``.

Pure numpy + ``wave`` stdlib — no FastAPI dependency. Re-imported back into
``record_web.py`` for the route handlers.
"""

import wave
from pathlib import Path

import numpy as np

# Voice-compare accent cycle (matches the design spec): LoRA cards by ASCENDING
# scale step through orange→pink→blue→lime; zero-shot is yellow; the real
# reference clip stays neutral/offwhite (it is ground truth, never accented).
VOICE_LORA_ACCENTS = ["orange", "pink", "blue", "lime"]
VOICE_ZEROSHOT_ACCENT = "yellow"
VOICE_REAL_ACCENT = "offwhite"
VOICE_WAVEFORM_BUCKETS = 24


def _analyze_clip_quality(path: Path) -> dict:
    """Analyze a clip for reference audio suitability."""
    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            sampwidth = wf.getsampwidth()
    except Exception:
        return {"score": 0}

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        audio = np.frombuffer(raw, dtype=np.float32)

    duration = len(audio) / sr
    if duration < 1 or len(audio) < sr:
        return {"score": 0, "duration": duration}

    # SNR estimate: compare RMS of loudest 50% vs quietest 10%
    frame_size = int(0.02 * sr)  # 20ms frames
    n_frames = len(audio) // frame_size
    if n_frames < 5:
        return {"score": 0, "duration": duration}

    frame_rms = []
    for i in range(n_frames):
        frame = audio[i * frame_size : (i + 1) * frame_size]
        rms = np.sqrt(np.mean(frame**2))
        frame_rms.append(rms)
    frame_rms = np.array(frame_rms)
    sorted_rms = np.sort(frame_rms)

    noise_floor = np.mean(sorted_rms[: max(1, n_frames // 10)]) + 1e-10
    signal_level = np.mean(sorted_rms[n_frames // 2 :])
    snr_db = 20 * np.log10(signal_level / noise_floor) if noise_floor > 0 else 0

    # Peak level
    peak = np.max(np.abs(audio))

    # Scores (0-1 each)
    # Duration: sweet spot 4-8s
    if 4 <= duration <= 8:
        dur_score = 1.0
    elif 3 <= duration < 4 or 8 < duration <= 12:
        dur_score = 0.7
    else:
        dur_score = 0.3

    # SNR: higher is better, cap at 30dB
    snr_score = min(1.0, max(0, snr_db / 30))

    # Peak: prefer 0.3-0.8 (well-recorded, headroom)
    if 0.3 <= peak <= 0.8:
        peak_score = 1.0
    elif 0.15 <= peak < 0.3 or 0.8 < peak <= 0.95:
        peak_score = 0.6
    else:
        peak_score = 0.2

    # Weighted composite
    score = dur_score * 0.25 + snr_score * 0.5 + peak_score * 0.25

    return {
        "score": round(score, 3),
        "duration": round(duration, 1),
        "snr_db": round(snr_db, 1),
        "peak": round(peak, 3),
        "dur_score": round(dur_score, 2),
        "snr_score": round(snr_score, 2),
        "peak_score": round(peak_score, 2),
    }


def score_reference_text(text: str) -> float:
    """Score text suitability as a voice-reference clip, clamped to [0, 1].

    Reference audio should be neutral, declarative, conversational. The speaker
    encoder extracts voice timbre from this clip, so we want the most natural,
    uncolored reading possible.
    """
    text_score = 1.0

    # Penalize exclamatory / emotional text (! triggers expressive reading)
    if "!" in text:
        text_score -= 0.5

    # Penalize questions (? triggers rising intonation)
    if "?" in text:
        text_score -= 0.3

    # Penalize very short text (< 30 chars) — not enough phoneme variety
    if len(text) < 30:
        text_score -= 0.3

    # Penalize very long text (> 150 chars) — likely rushed reading
    if len(text) > 150:
        text_score -= 0.1

    # Penalize imperative/command patterns (triggers assertive tone)
    first_word = text.strip().split()[0].lower() if text.strip() else ""
    command_starts = {
        "stop",
        "wait",
        "look",
        "tell",
        "give",
        "take",
        "go",
        "come",
        "help",
        "run",
        "don't",
        "never",
        "listen",
        "remember",
        "imagine",
        "let",
    }
    if first_word in command_starts:
        text_score -= 0.2

    # Boost calm, narrative sentences (past tense, third person, descriptive)
    calm_markers = {
        "the",
        "it",
        "there",
        "we",
        "that",
        "this",
        "when",
        "after",
        "before",
        "during",
        "while",
        "as",
    }
    if first_word in calm_markers:
        text_score += 0.1

    return max(0.0, min(1.0, text_score))


def rank_reference_candidates(
    candidates: list,
    clips_dir: Path,
    analyze_fn=_analyze_clip_quality,
) -> tuple[list[dict], str | None]:
    """Score/rank candidate clips for reference audio; return ``(top3, ref_prompt)``.

    Combines audio quality (40%), text suitability (40%) and CER (20%); sorts
    descending; keeps the top 3 and attaches human-readable reasons. If no good
    candidate exists (best score < 0.5) ``ref_prompt`` is a fallback sentence to
    record a dedicated reference, else ``None``.
    """
    results = []
    for c in candidates:
        num = c.get("clip_num") or c.get("num")
        path = clips_dir / f"clip_{num:04d}.wav"
        analysis = analyze_fn(path)
        if analysis["score"] > 0:
            cer = c.get("cer")
            text = c.get("text", "")

            text_score = score_reference_text(text)

            # Combine: 40% audio quality, 40% text suitability, 20% CER
            audio_score = analysis["score"]
            cer_score = 1.0
            if cer is not None:
                cer_score = max(0.0, 1.0 - cer * 5)  # 0% CER = 1.0, 20% CER = 0.0

            combined = audio_score * 0.4 + text_score * 0.4 + cer_score * 0.2

            results.append(
                {
                    "num": int(num),
                    "text": text,
                    "cer": float(cer) if cer is not None else None,
                    "score": round(float(combined), 3),
                    "text_score": round(float(text_score), 2),
                    "duration": float(analysis.get("duration", 0)),
                    "snr_db": float(analysis.get("snr_db", 0)),
                    "peak": float(analysis.get("peak", 0)),
                    "dur_score": float(analysis.get("dur_score", 0)),
                    "snr_score": float(analysis.get("snr_score", 0)),
                    "peak_score": float(analysis.get("peak_score", 0)),
                }
            )

    results.sort(key=lambda x: x["score"], reverse=True)
    top3 = results[:3]

    # Add human-readable reasons
    for r in top3:
        reasons = []
        if r.get("text_score", 0) >= 0.8:
            reasons.append("neutral tone")
        elif r.get("text_score", 0) >= 0.5:
            reasons.append("mostly neutral")
        if r.get("snr_score", 0) >= 0.8:
            reasons.append("clean audio")
        if r.get("dur_score", 0) >= 0.8:
            reasons.append("ideal duration")
        if r.get("peak_score", 0) >= 0.8:
            reasons.append("good level")
        if r.get("cer") is not None and r["cer"] < 0.05:
            reasons.append("accurate speech")
        r["reasons"] = reasons if reasons else ["acceptable quality"]

    # If no good candidates (all scored < 0.5), suggest recording a dedicated ref
    ref_prompt = None
    if not top3 or top3[0]["score"] < 0.5:
        ref_prompt = (
            "The morning light filtered through the window as I sat down "
            "with my coffee and opened my laptop to start the day."
        )

    return top3, ref_prompt


def _compute_waveform(path: Path, buckets: int = VOICE_WAVEFORM_BUCKETS) -> list:
    """Read a WAV and reduce it to ~`buckets` peak-amplitude values in 0..1.

    Uses the `wave` stdlib + numpy: decode → abs → split into `buckets` chunks →
    max per chunk → normalize to the loudest bucket. Returns [] on any failure so
    a card is never blocked on a missing/broken waveform.
    """
    try:
        with wave.open(str(path), "rb") as wf:
            sampwidth = wf.getsampwidth()
            channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return []

    if not raw:
        return []

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return []

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if audio.size == 0:
        return []

    mag = np.abs(audio)
    # Split into `buckets` contiguous chunks; max per chunk is the bar height.
    chunks = np.array_split(mag, buckets)
    peaks = np.array([float(c.max()) if c.size else 0.0 for c in chunks])
    top = float(peaks.max())
    if top > 0:
        peaks = peaks / top
    return [round(float(p), 4) for p in peaks]


def _accent_for_samples(samples: list) -> None:
    """Assign each sample an `accent` token in place per the color-cycle rule.

    LoRA samples cycle orange→pink→blue→lime by ascending scale; zero-shot →
    yellow; real reference → neutral offwhite. Pre-existing `accent` values are
    respected (the manifest could override).
    """
    loras = sorted(
        (s for s in samples if s.get("kind") == "lora"),
        key=lambda s: s.get("scale") if s.get("scale") is not None else 0.0,
    )
    for i, s in enumerate(loras):
        if not s.get("accent"):
            s["accent"] = VOICE_LORA_ACCENTS[i % len(VOICE_LORA_ACCENTS)]
    for s in samples:
        if s.get("accent"):
            continue
        kind = s.get("kind")
        if kind == "zeroshot":
            s["accent"] = VOICE_ZEROSHOT_ACCENT
        elif kind == "real":
            s["accent"] = VOICE_REAL_ACCENT


def _voice_sort_key(s: dict):
    """Sort order: real first, then LoRA by ascending scale, then zeroshot."""
    kind = s.get("kind")
    if kind == "real":
        return (0, 0.0)
    if kind == "lora":
        return (1, s.get("scale") if s.get("scale") is not None else 0.0)
    if kind == "zeroshot":
        return (2, 0.0)
    return (3, 0.0)
