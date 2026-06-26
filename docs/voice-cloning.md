# Custom Voice (Qwen3-TTS LoRA)

The custom voice **`hrag`** is a LoRA adapter fine-tuned on the user's recordings,
merged into the Qwen3-TTS base and served on `:8013` (the `tts` container). Stock
voices (`aiden`, etc.) come from the CustomVoice model on `:8014`. Voice routing:
names in `LORA_VOICES` (`hrag`) → `tts.url` (:8013); everything else → `tts.stock_url`
(:8014). The live voice is set by `tts.voice` in `config/settings.yaml`.

## Currently deployed: `hrag` at merge-scale **0.5**

`config/settings.yaml` → `tts.voice: "hrag"`; the `:8013` server runs with
`--lora-scale 0.5` (`docker-compose.yml`, `tts` service).

## Tuning the merge scale

The LoRA merge is `W + scale·(B·A)`. Lower scale = closer to the generic base
voice; higher = stronger adaptation. Compare scales by ear:

```bash
# Synthesize one sentence at scales 0.3/0.5/0.7/1.0 + a zero-shot clone + the
# real reference clip, into training/voice_samples/ + manifest.json:
.venv/bin/python scripts/voice_scale_sweep.py --device cuda:2 --target "..."
# Listen/A-B on the Voice Lab "Compare" page:
.venv/bin/python training/tts/record_web.py --port 8089   # https://<ip>:8089 → Compare
```

To change the served scale: edit `--lora-scale` in the `tts` service command, then
`docker compose build tts && docker compose up -d tts`.

## Finding (2026-06-15 sweep)

`hrag` sounds **most like the speaker at scale 0.5**. At **0.7 / 1.0 it drifts to a
noticeably different accent** (less like the speaker). The non-monotonic shape
(peak at 0.5, then diverging) is diagnostic, not a bug:

- The adapter trained with **`lora_alpha = 32`, `r = 16` → α/r = 2.0** (see
  `training/output/checkpoint-epoch-9/adapter_config.json`). So merge-scale 1.0
  already applies the delta at **2× B·A** — a strong push baked into the adapter.
  `--lora-scale 0.5` brings the *effective* strength back to ≈ 1.0× B·A.
- The training clips were recorded in a **reading-aloud register** (scripted,
  enunciated), so at full strength the adapter imposes that slightly-neutral
  reading voice (the off-accent) rather than the natural conversational voice.

### Actionable

If you retrain on natural-voice recordings, also lower `lora_alpha` (e.g. 32→16,
giving α/r = 1.0). Then the adapter is gentler by default and scale 1.0 wouldn't
overshoot — you'd get a faithful clone at full strength.

(Re-record natural conversational speech via the Voice Lab recorder —
`training/tts/record_web.py`, port 8089. See `docs/SERVICES.md §4`.)
