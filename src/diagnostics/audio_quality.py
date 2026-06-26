"""Offline audio-quality analysis for debugging voice issues.

Factors out the ad-hoc analysis we have been running by hand (peak/RMS
levels, clipping, mid-speech gaps) into one reusable util.  Everything here
is pure numpy + stdlib — no servers, no GPU, no hot-path cost — so it is safe
to call from tests, scripts, or gated debug branches in the live products.

The headline signal is **mid-speech gaps**: short silences that are flanked by
speech on both sides.  These are the audible stutters/dropouts in a reply, as
opposed to the leading/trailing silence around an utterance (which is normal
and deliberately *not* counted).

CLI::

    python -m src.diagnostics.audio_quality recording.wav
    python -m src.diagnostics.audio_quality playback.f32 --rate 24000 --gap-min-ms 80
"""

from __future__ import annotations

import argparse
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.audio.codec import int16_to_float32

# Analysis window for the RMS scan.  20 ms is short enough to localise a
# stutter yet long enough that a single window holds many samples at any
# realistic rate (160 samples at 8 kHz, 480 at 24 kHz).
_WINDOW_MS = 20.0

# How far on each side of a candidate silent run we look for speech before
# calling the run a *mid-speech* gap (vs. leading/trailing silence).
_FLANK_MS = 500.0


@dataclass
class AudioQuality:
    """Summary of a single mono audio buffer.

    Attributes
    ----------
    duration_s:
        Total length of the signal in seconds.
    peak:
        Maximum absolute sample value (1.0 == full scale).
    rms:
        Root-mean-square level over the whole signal.
    clip_count:
        Number of samples whose absolute value exceeds 1.0.
    clip_pct:
        ``clip_count`` as a percentage of all samples.
    gap_count:
        Number of detected mid-speech gaps.
    gap_total_s:
        Combined duration of all mid-speech gaps, in seconds.
    gap_pct:
        ``gap_total_s`` as a percentage of ``duration_s``.
    gaps:
        List of ``(start_s, duration_s)`` pairs, one per detected gap.
    """

    duration_s: float
    peak: float
    rms: float
    clip_count: int
    clip_pct: float
    gap_count: int
    gap_total_s: float
    gap_pct: float
    gaps: list[tuple[float, float]] = field(default_factory=list)

    @property
    def gaps_per_second(self) -> float:
        """Mid-speech gaps per second of audio (0.0 for empty input)."""
        return self.gap_count / self.duration_s if self.duration_s > 0 else 0.0


def analyze(
    audio: np.ndarray,
    sample_rate: int,
    gap_min_ms: float = 60.0,
    sil_thr: float = 0.01,
    speech_thr: float = 0.04,
) -> AudioQuality:
    """Analyse a mono float32 buffer for level, clipping, and mid-speech gaps.

    Parameters
    ----------
    audio:
        1-D float32 array in [-1, 1] (other dtypes are cast to float32).
    sample_rate:
        Sample rate in Hz.
    gap_min_ms:
        Minimum duration of a silent run for it to count as a gap.  Shorter
        dips (natural inter-word micro-pauses) are ignored.
    sil_thr:
        Windows with RMS below this are considered silent.
    speech_thr:
        Windows with RMS above this are considered speech.  Must be >=
        ``sil_thr`` for the flanking test to be meaningful.

    Returns
    -------
    AudioQuality
        The computed summary.  Empty input yields an all-zero summary.

    Notes
    -----
    Gap detection scans non-overlapping ``_WINDOW_MS`` windows and computes
    each window's RMS.  A maximal run of silent windows (RMS < ``sil_thr``) is
    reported as a gap only when there is at least one speech window
    (RMS > ``speech_thr``) within ``_FLANK_MS`` *before* its start and within
    ``_FLANK_MS`` *after* its end.  That two-sided test is what distinguishes a
    mid-speech dropout from the silence around the utterance.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = audio.size
    duration_s = n / sample_rate if sample_rate > 0 else 0.0

    if n == 0:
        return AudioQuality(
            duration_s=0.0,
            peak=0.0,
            rms=0.0,
            clip_count=0,
            clip_pct=0.0,
            gap_count=0,
            gap_total_s=0.0,
            gap_pct=0.0,
            gaps=[],
        )

    abs_audio = np.abs(audio)
    peak = float(abs_audio.max())
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))

    clip_count = int(np.count_nonzero(abs_audio > 1.0))
    clip_pct = 100.0 * clip_count / n

    gaps = _find_mid_speech_gaps(
        audio,
        sample_rate,
        gap_min_ms=gap_min_ms,
        sil_thr=sil_thr,
        speech_thr=speech_thr,
    )
    gap_total_s = float(sum(d for _, d in gaps))
    gap_pct = 100.0 * gap_total_s / duration_s if duration_s > 0 else 0.0

    return AudioQuality(
        duration_s=duration_s,
        peak=peak,
        rms=rms,
        clip_count=clip_count,
        clip_pct=clip_pct,
        gap_count=len(gaps),
        gap_total_s=gap_total_s,
        gap_pct=gap_pct,
        gaps=gaps,
    )


def _find_mid_speech_gaps(
    audio: np.ndarray,
    sample_rate: int,
    gap_min_ms: float,
    sil_thr: float,
    speech_thr: float,
) -> list[tuple[float, float]]:
    """Return ``(start_s, duration_s)`` pairs for silences flanked by speech."""
    win = max(1, int(round(sample_rate * _WINDOW_MS / 1000.0)))
    n_full = audio.size // win
    if n_full == 0:
        return []

    # Per-window RMS over complete windows only (a trailing partial window is
    # too short to localise a gap and is ignored).
    frames = audio[: n_full * win].reshape(n_full, win)
    win_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))

    is_silent = win_rms < sil_thr
    is_speech = win_rms > speech_thr

    win_s = win / sample_rate
    flank_wins = max(1, int(round(_FLANK_MS / _WINDOW_MS)))
    min_wins = max(1, int(np.ceil(gap_min_ms / _WINDOW_MS)))

    gaps: list[tuple[float, float]] = []
    i = 0
    while i < n_full:
        if not is_silent[i]:
            i += 1
            continue
        # Extend the maximal silent run [i, j).
        j = i
        while j < n_full and is_silent[j]:
            j += 1
        run_len = j - i
        if run_len >= min_wins:
            before = is_speech[max(0, i - flank_wins) : i].any()
            after = is_speech[j : min(n_full, j + flank_wins)].any()
            if before and after:
                gaps.append((i * win_s, run_len * win_s))
        i = j

    return gaps


def load_audio(path: str | Path, rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load audio as a mono float32 array in [-1, 1] plus its sample rate.

    Parameters
    ----------
    path:
        Path to a ``.wav`` (16-bit int PCM or 32-bit float PCM) file, or a raw
        little-endian ``.f32`` file (headerless float32 mono).
    rate:
        Required for raw ``.f32`` input (there is no header to read it from).
        Ignored for ``.wav`` (the header wins).

    Returns
    -------
    (audio, sample_rate)
        ``audio`` is 1-D float32 in [-1, 1]; ``sample_rate`` is in Hz.

    Raises
    ------
    ValueError
        For an unsupported extension, a ``.f32`` file without ``rate``, or a
        WAV file with an unsupported sample width.
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix == ".wav":
        return _load_wav(p)
    if suffix == ".f32":
        if rate is None:
            raise ValueError("rate is required to load raw .f32 audio")
        audio = np.fromfile(p, dtype="<f4").astype(np.float32)
        return audio, int(rate)

    raise ValueError(f"unsupported audio extension: {suffix!r} (expected .wav or .f32)")


def _load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Decode a mono/multi-channel WAV (int16 or float32) to mono float32."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = int16_to_float32(np.frombuffer(raw, dtype="<i2"))
    elif sampwidth == 4:
        # 32-bit float PCM (WAVE_FORMAT_IEEE_FLOAT).  The stdlib `wave` module
        # does not expose the format tag, so we assume float here; 32-bit int
        # PCM is rare and not produced by this project's writers.
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    else:
        raise ValueError(f"unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1).astype(np.float32)

    return samples, sample_rate


def _format_report(path: str, q: AudioQuality) -> str:
    """Render a human-readable report for the CLI."""
    lines = [
        f"file:         {path}",
        f"duration:     {q.duration_s:.3f} s",
        f"peak:         {q.peak:.4f}",
        f"rms:          {q.rms:.4f}",
        f"clipping:     {q.clip_count} samples ({q.clip_pct:.3f}%)",
        f"gaps:         {q.gap_count} "
        f"({q.gap_total_s:.3f} s, {q.gap_pct:.2f}% of duration, "
        f"{q.gaps_per_second:.2f}/s)",
    ]
    for idx, (start, dur) in enumerate(q.gaps, start=1):
        lines.append(f"  gap {idx:>3}: start={start:.3f}s  duration={dur * 1000:.0f}ms")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.diagnostics.audio_quality",
        description="Analyse a recording for level, clipping, and mid-speech gaps.",
    )
    parser.add_argument("path", help="path to a .wav or raw .f32 file")
    parser.add_argument(
        "--rate",
        type=int,
        default=None,
        help="sample rate in Hz (required for raw .f32 input)",
    )
    parser.add_argument(
        "--gap-min-ms",
        type=float,
        default=60.0,
        help="minimum silent-run duration to count as a gap (default: 60)",
    )
    args = parser.parse_args(argv)

    audio, sample_rate = load_audio(args.path, rate=args.rate)
    quality = analyze(audio, sample_rate, gap_min_ms=args.gap_min_ms)
    print(_format_report(args.path, quality))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
