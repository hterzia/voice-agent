#!/usr/bin/env python3
"""LoRA merge-scale sweep for the custom voice + a zero-shot clone.

Synthesizes the SAME target sentence several ways so you can A/B which sounds
most like your real voice:
  - the fine-tuned LoRA (`hrag`) merged at several scales (0.3/0.5/0.7/1.0),
  - a zero-shot voice clone from one reference clip (no training),
  - your real recorded reference clip (timbre ground-truth).

The merge is `W + scale * (B*A)`. A low scale = cleaner but more of the generic
base voice (base accent bleeds through); high scale = more you but noisier. This
sweep is the cheap way to find where the accent actually comes from.

Runs on an idle GPU (default cuda:2) so it doesn't disturb the live TTS servers.
Outputs WAVs + a manifest.json the voice lab listening page reads.

Usage:
    .venv/bin/python scripts/voice_scale_sweep.py
    .venv/bin/python scripts/voice_scale_sweep.py --target "Custom sentence." --device cuda:3
"""

from __future__ import annotations

import argparse
import json
import shutil
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_ADAPTER = REPO / "training" / "output" / "checkpoint-epoch-9"
DEFAULT_OUT = REPO / "training" / "voice_samples"
DEFAULT_TARGET = "Hey, how's it going? I haven't seen you in a while."


def _merge_scaled(base_model_path, adapter_path, speaker_name, scale, device, dtype):
    """Like training.tts.lora_utils.merge_lora but multiplies the LoRA delta by
    `scale` before merging (peft has no scale knob — it always merges at 1.0)."""
    from peft import PeftModel
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import load_file

    tts = Qwen3TTSModel.from_pretrained(
        base_model_path,
        device_map=device,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    peft_model = PeftModel.from_pretrained(tts.model, str(adapter_path))
    if scale != 1.0:
        for module in peft_model.modules():
            scaling = getattr(module, "scaling", None)
            if isinstance(scaling, dict):
                for k in list(scaling.keys()):
                    scaling[k] = scaling[k] * scale
    tts.model = peft_model.merge_and_unload()
    core = tts.model

    # Speaker config + embedding injection (identical to lora_utils.merge_lora —
    # without it the registered speaker is wrong and the voice is generic).
    cfg_path = adapter_path / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        tc = cfg.get("talker_config", {})
        for attr in ("spk_id", "spk_is_dialect"):
            mapping = tc.get(attr, {})
            if isinstance(mapping, dict):
                getattr(core.config.talker_config, attr).update(mapping)
    if speaker_name not in core.config.talker_config.spk_id:
        core.config.talker_config.spk_id[speaker_name] = 3000
        core.config.talker_config.spk_is_dialect[speaker_name] = False
    core.config.tts_model_type = "custom_voice"
    core.tts_model_type = "custom_voice"
    core.supported_speakers = core.config.talker_config.spk_id.keys()

    emb_path = adapter_path / "speaker_embedding.safetensors"
    if emb_path.is_file():
        payload = load_file(str(emb_path))
        spk_id = core.config.talker_config.spk_id[speaker_name]
        weight = core.talker.model.codec_embedding.weight
        weight.data[spk_id] = payload["target_speaker_embedding"].to(
            device=weight.device,
            dtype=weight.dtype,
        )
    core.eval()
    return tts


def _save_wav(audio: np.ndarray, sr: int, path: Path) -> None:
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


def _to_audio(wavs):
    wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    return (
        wav.cpu().numpy().astype(np.float32)
        if hasattr(wav, "cpu")
        else np.asarray(wav, dtype=np.float32)
    )


def _asr_transcript(clip: Path) -> str:
    """Transcribe a clip via Orb's /api/asr so the zero-shot ref_text is correct
    without depending on the (uncertain) clip->sentence index mapping."""
    import httpx

    with open(clip, "rb") as fh:
        r = httpx.post(
            "https://localhost:8088/api/asr",
            files={"audio": (clip.name, fh, "audio/wav")},
            verify=False,
            timeout=60,
        )
    r.raise_for_status()
    data = r.json()
    return (data.get("transcript") or data.get("text") or "").strip()


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target", default=DEFAULT_TARGET, help="Sentence every synthesized sample speaks"
    )
    ap.add_argument("--scales", default="0.3,0.5,0.7,1.0")
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    ap.add_argument("--speaker", default="hrag")
    ap.add_argument(
        "--ref-clip",
        default=None,
        help="Reference clip for zero-shot + real timbre (default: first training clip)",
    )
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--device", default="cuda:2")
    args = ap.parse_args()

    adapter = Path(args.adapter)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scales = [float(s) for s in args.scales.split(",") if s.strip()]
    dtype = torch.bfloat16

    ref_clip = (
        Path(args.ref_clip)
        if args.ref_clip
        else sorted((REPO / "training" / "clips").glob("clip_*.wav"))[0]
    )
    print(
        f"[sweep] target={args.target!r}  scales={scales}  ref_clip={ref_clip.name}  device={args.device}"
    )

    manifest = []

    # --- LoRA at each scale ---
    for scale in scales:
        print(f"[sweep] LoRA scale {scale} ...")
        tts = _merge_scaled(args.base, adapter, args.speaker, scale, args.device, dtype)
        wavs, sr = tts.generate_custom_voice(
            text=args.target, speaker=args.speaker, language="English"
        )
        fname = f"lora_scale_{scale:.2f}.wav"
        _save_wav(_to_audio(wavs), sr, out / fname)
        manifest.append(
            {
                "label": f"LoRA · scale {scale:.1f}",
                "file": fname,
                "kind": "lora",
                "scale": scale,
                "text": args.target,
            }
        )
        del tts
        torch.cuda.empty_cache()

    # --- Zero-shot clone from the reference clip ---
    print("[sweep] zero-shot clone ...")
    ref_text = _asr_transcript(ref_clip)
    print(f"[sweep] ref_text={ref_text!r}")
    from qwen_tts import Qwen3TTSModel

    base = Qwen3TTSModel.from_pretrained(
        args.base, device_map=args.device, torch_dtype=dtype, attn_implementation="sdpa"
    )
    wavs, sr = base.generate_voice_clone(
        text=args.target, language="English", ref_audio=str(ref_clip), ref_text=ref_text
    )
    _save_wav(_to_audio(wavs), sr, out / "zeroshot.wav")
    manifest.append(
        {
            "label": "Zero-shot clone",
            "file": "zeroshot.wav",
            "kind": "zeroshot",
            "scale": None,
            "text": args.target,
        }
    )
    del base
    torch.cuda.empty_cache()

    # --- Real recorded reference (timbre ground-truth; different sentence) ---
    shutil.copyfile(ref_clip, out / "real_reference.wav")
    manifest.append(
        {
            "label": "Your real recorded voice",
            "file": "real_reference.wav",
            "kind": "real",
            "scale": None,
            "text": f"(reference clip — says: {ref_text!r})",
        }
    )

    (out / "manifest.json").write_text(
        json.dumps({"target": args.target, "samples": manifest}, indent=2)
    )
    print(f"[sweep] done — {len(manifest)} samples in {out}")


if __name__ == "__main__":
    main()
