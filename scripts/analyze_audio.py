#!/usr/bin/env python3
"""Analyze TTS audio for clipping, distortion, and spectral quality.

Usage:
    python scripts/analyze_audio.py /tmp/tts_sample.wav
    python scripts/analyze_audio.py /tmp/tts_sample.wav --save /tmp/analysis.png
"""

from __future__ import annotations

import argparse
import wave

import numpy as np


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Load WAV as float32 array and sample rate."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth}")

    if n_channels > 1:
        audio = audio[::n_channels]  # take first channel

    return audio, sr


def analyze_clipping(audio: np.ndarray) -> dict:
    """Detect clipping indicators."""
    peak = np.abs(audio).max()
    # Samples near ±1.0 (within 0.1% of full scale)
    clip_threshold = 0.999
    clipped = np.sum(np.abs(audio) > clip_threshold)
    clip_pct = clipped / len(audio) * 100

    # Consecutive clipped samples (flat-top detection)
    is_clipped = np.abs(audio) > clip_threshold
    consecutive = 0
    max_consecutive = 0
    for c in is_clipped:
        if c:
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0

    return {
        "peak": peak,
        "clipped_samples": int(clipped),
        "clip_percent": clip_pct,
        "max_consecutive_clipped": max_consecutive,
    }


def analyze_dynamics(audio: np.ndarray) -> dict:
    """Analyze dynamic range and crest factor."""
    rms = np.sqrt(np.mean(audio**2))
    peak = np.abs(audio).max()
    crest_factor_db = 20 * np.log10(peak / rms) if rms > 0 else 0

    # Dynamic range via percentiles
    abs_audio = np.abs(audio[audio != 0]) if np.any(audio != 0) else np.array([0])
    p95 = np.percentile(abs_audio, 95)
    p5 = np.percentile(abs_audio, 5)
    dynamic_range_db = 20 * np.log10(p95 / p5) if p5 > 0 else 0

    return {
        "rms": rms,
        "peak": peak,
        "crest_factor_db": crest_factor_db,
        "dynamic_range_db": dynamic_range_db,
    }


def analyze_spectral(audio: np.ndarray, sr: int) -> dict:
    """Spectral analysis — harmonic distortion indicators."""
    # Use a window of audio (skip silence at edges)
    energy = np.convolve(audio**2, np.ones(sr // 10), mode="same")
    voiced_mask = energy > np.percentile(energy, 25)
    voiced = audio[voiced_mask]

    if len(voiced) < sr // 4:
        return {"warning": "too little voiced audio for spectral analysis"}

    # FFT
    n_fft = min(4096, len(voiced))
    window = np.hanning(n_fft)

    # Average spectrum over multiple windows
    hop = n_fft // 2
    n_windows = max(1, (len(voiced) - n_fft) // hop)
    spectrum = np.zeros(n_fft // 2 + 1)

    for i in range(n_windows):
        start = i * hop
        frame = voiced[start : start + n_fft] * window
        fft = np.fft.rfft(frame)
        spectrum += np.abs(fft) ** 2

    spectrum /= n_windows
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Energy distribution
    low = spectrum[freqs < 1000].sum()
    mid = spectrum[(freqs >= 1000) & (freqs < 4000)].sum()
    high = spectrum[freqs >= 4000].sum()
    total = low + mid + high

    # High-frequency ratio — elevated = distortion/roboticness
    hf_ratio = high / total if total > 0 else 0

    # Spectral centroid
    centroid = np.sum(freqs * spectrum) / np.sum(spectrum) if np.sum(spectrum) > 0 else 0

    # Spectral flatness (1.0 = white noise, 0.0 = tonal)
    geo_mean = np.exp(np.mean(np.log(spectrum + 1e-10)))
    arith_mean = np.mean(spectrum)
    flatness = geo_mean / arith_mean if arith_mean > 0 else 0

    return {
        "spectral_centroid_hz": centroid,
        "spectral_flatness": flatness,
        "energy_low_pct": low / total * 100 if total > 0 else 0,
        "energy_mid_pct": mid / total * 100 if total > 0 else 0,
        "energy_high_pct": high / total * 100 if total > 0 else 0,
        "hf_ratio": hf_ratio,
    }


def plot_analysis(audio: np.ndarray, sr: int, save_path: str | None = None):
    """Generate waveform + spectrogram + amplitude histogram."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot (pip install matplotlib)")
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # 1. Waveform
    t = np.arange(len(audio)) / sr
    axes[0].plot(t, audio, linewidth=0.3, color="steelblue")
    axes[0].axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="clip threshold")
    axes[0].axhline(y=-1.0, color="red", linestyle="--", alpha=0.5)
    axes[0].set_title("Waveform")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, t[-1])
    axes[0].set_ylim(-1.1, 1.1)
    axes[0].legend()

    # 2. Spectrogram
    n_fft = 1024
    hop = 256
    n_frames = (len(audio) - n_fft) // hop + 1
    if n_frames > 0:
        spec = np.zeros((n_fft // 2 + 1, n_frames))
        window = np.hanning(n_fft)
        for i in range(n_frames):
            start = i * hop
            frame = audio[start : start + n_fft] * window
            spec[:, i] = np.abs(np.fft.rfft(frame))

        spec_db = 20 * np.log10(spec + 1e-10)
        t_spec = np.arange(n_frames) * hop / sr
        f_spec = np.fft.rfftfreq(n_fft, 1.0 / sr)

        axes[1].pcolormesh(
            t_spec,
            f_spec,
            spec_db,
            shading="auto",
            cmap="magma",
            vmin=spec_db.max() - 80,
            vmax=spec_db.max(),
        )
        axes[1].set_title("Spectrogram")
        axes[1].set_ylabel("Frequency (Hz)")
        axes[1].set_ylim(0, min(sr / 2, 12000))

    # 3. Amplitude histogram
    axes[2].hist(audio, bins=500, color="steelblue", alpha=0.7, density=True)
    axes[2].axvline(x=0.999, color="red", linestyle="--", alpha=0.5, label="clip zone")
    axes[2].axvline(x=-0.999, color="red", linestyle="--", alpha=0.5)
    axes[2].set_title("Amplitude Distribution")
    axes[2].set_xlabel("Amplitude")
    axes[2].set_ylabel("Density")
    axes[2].legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")
    else:
        plt.savefig("/tmp/tts_analysis.png", dpi=150)
        print("Plot saved to /tmp/tts_analysis.png")

    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analyze TTS audio quality")
    parser.add_argument("wav", help="Path to WAV file")
    parser.add_argument("--save", default=None, help="Save plot to path")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    audio, sr = load_wav(args.wav)
    duration = len(audio) / sr

    print(f"\n{'=' * 60}")
    print(f"AUDIO ANALYSIS: {args.wav}")
    print(f"{'=' * 60}")
    print(f"Duration: {duration:.2f}s | Sample rate: {sr}Hz | Samples: {len(audio)}")

    # Clipping
    clip = analyze_clipping(audio)
    print("\n--- Clipping ---")
    print(f"Peak amplitude:          {clip['peak']:.4f}")
    print(f"Clipped samples:         {clip['clipped_samples']} ({clip['clip_percent']:.3f}%)")
    print(f"Max consecutive clipped: {clip['max_consecutive_clipped']}")
    if clip["clip_percent"] > 0.1:
        print(f"  !! CLIPPING DETECTED — {clip['clip_percent']:.1f}% of samples are clipped")
    elif clip["clip_percent"] > 0:
        print(f"  ! Minor clipping ({clip['clipped_samples']} samples)")
    else:
        print("  OK — no clipping")

    # Dynamics
    dyn = analyze_dynamics(audio)
    print("\n--- Dynamics ---")
    print(f"RMS level:       {dyn['rms']:.4f} ({20 * np.log10(dyn['rms'] + 1e-10):.1f} dBFS)")
    print(f"Peak level:      {dyn['peak']:.4f} ({20 * np.log10(dyn['peak'] + 1e-10):.1f} dBFS)")
    print(f"Crest factor:    {dyn['crest_factor_db']:.1f} dB")
    print(f"Dynamic range:   {dyn['dynamic_range_db']:.1f} dB")
    if dyn["crest_factor_db"] < 6:
        print("  !! LOW CREST FACTOR — audio is heavily compressed/distorted")
    elif dyn["crest_factor_db"] < 10:
        print("  ! Moderate crest factor — some compression")
    else:
        print("  OK — healthy dynamic range")

    # Spectral
    spec = analyze_spectral(audio, sr)
    print("\n--- Spectral ---")
    if "warning" in spec:
        print(f"  {spec['warning']}")
    else:
        print(f"Spectral centroid: {spec['spectral_centroid_hz']:.0f} Hz")
        print(f"Spectral flatness: {spec['spectral_flatness']:.4f}")
        print(
            f"Energy:  low(<1kHz)={spec['energy_low_pct']:.1f}%  mid(1-4kHz)={spec['energy_mid_pct']:.1f}%  high(>4kHz)={spec['energy_high_pct']:.1f}%"
        )
        if spec["hf_ratio"] > 0.3:
            print("  !! HIGH-FREQUENCY EXCESS — likely distortion or aliasing")
        elif spec["hf_ratio"] > 0.15:
            print("  ! Elevated high frequencies")
        else:
            print("  OK — balanced spectrum")

    print(f"\n{'=' * 60}\n")

    if not args.no_plot:
        plot_analysis(audio, sr, args.save)


if __name__ == "__main__":
    main()
