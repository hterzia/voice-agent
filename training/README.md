# Qwen3-TTS Voice Fine-tuning

Fine-tune Qwen3-TTS 1.7B with LoRA to clone your voice.

## Prerequisites

```bash
cd /mnt/nvme_fast/workspace/stt
.venv/bin/pip install -e ".[finetune]"
```

## Step 1: Record Clips

**From your phone** (recommended):
```bash
# On GPU server
python training/record_web.py --batches 1,12,5,3
# Open https://<gpu-server-ip>:8089 on your phone
```

**From your Mac:**
```bash
pip install sounddevice soundfile numpy
python training/record.py --batch 1    # then --batch 12, etc.
# Transfer to server
scp -r training/clips/ hrag@<gpu-server>:/mnt/nvme_fast/workspace/stt/training/clips/
```

**What to record:**
| Batch | Style | Count | Why |
|-------|-------|-------|-----|
| 1 | Conversational | 50 | Core voice agent persona |
| 12 | Short responses | 40 | High-frequency agent output |
| 5 | Questions (first 10) | 10 | Intonation variety |
| 3 | Technical (first 10) | 10 | Agent explaining things |

Minimum viable: 30 clips. Recommended: 100+.

Pick one clean 3-10s clip as your **reference audio** (remember the clip number).

## Step 2: Preprocess

Validates clips, matches transcripts, splits train/val:

```bash
python training/preprocess.py --ref-clip 1
```

Outputs: `training/manifest_train.jsonl`, `training/manifest_val.jsonl`

## Step 3: Encode Audio

Encodes audio with Qwen3-TTS-Tokenizer-12Hz (16 codebooks):

```bash
python training/prepare_data.py --input training/manifest_train.jsonl --output training/data_train.jsonl
python training/prepare_data.py --input training/manifest_val.jsonl --output training/data_val.jsonl
```

Takes ~5 min on GPU. One-time cost.

## Step 4: Train

```bash
# LoRA (recommended, ~30-60 min, ~10 GB VRAM)
python training/train.py \
  --train training/data_train.jsonl \
  --val training/data_val.jsonl \
  --speaker hrag

# Full SFT (higher quality ceiling, ~2-4 hours, ~20 GB VRAM)
python training/train.py \
  --train training/data_train.jsonl \
  --val training/data_val.jsonl \
  --speaker hrag \
  --full-sft --lr 1e-7
```

Checkpoints saved to `training/output/checkpoint-epoch-N/`.

**Key defaults** (override via CLI):
- Learning rate: `2e-6` (LoRA) / `1e-7` (SFT)
- LoRA rank: 16, alpha: 32
- Batch size: 4, grad accumulation: 8 (effective batch 32)
- Epochs: 10, save every 2
- Attention: `sdpa` (flash-attn not supported on RTX 5090)

## Step 5: Test

```bash
python training/infer.py \
  --checkpoint training/output/checkpoint-epoch-9 \
  --speaker hrag \
  --text "Hey, how's it going? I haven't seen you in a while."

# Batch generate from file
python training/infer.py \
  --checkpoint training/output/checkpoint-epoch-9 \
  --speaker hrag \
  --text-file test_sentences.txt \
  --out-dir training/output/samples/
```

SCP the WAV to your Mac to listen.

## Step 6: Evaluate

```bash
python training/evaluate.py \
  --checkpoint training/output/checkpoint-epoch-9 \
  --speaker hrag \
  --val training/data_val.jsonl
```

Add `--compute-secs` for speaker similarity (needs `pip install speechbrain`).
Add `--compute-cer` for character error rate (needs ASR server running).

## Troubleshooting

**Output sounds noisy/distorted:**
The LoRA adapter may be over-steering at scale 1.0. Edit `infer.py` to keep the adapter separate and apply `lora_scale=0.3` instead of merging. See `training/config/train_config.yaml` for details.

**Output speech is too fast:**
The training bug fixes in `train.py` prevent this. If using the official Qwen3-TTS scripts directly, apply the fixes from GitHub #179 and #188.

**Loss starts at ~22 instead of ~8:**
The double label-shift bug is active. Make sure you're using `training/train.py` (which includes the fix), not the official `sft_12hz.py`.

**Out of memory:**
Reduce `--batch-size` to 2 and increase `--grad-accum` to 16.

## File Reference

| File | Purpose |
|------|---------|
| `record.py` | CLI recorder (Mac) |
| `record_web.py` | Web recorder (phone, port 8089) |
| `recording_script.md` | 550 sentences across 14 styles |
| `preprocess.py` | Validate clips, generate manifest |
| `prepare_data.py` | Encode audio with Qwen3-TTS tokenizer |
| `dataset.py` | PyTorch dataset (from official repo) |
| `train.py` | LoRA/SFT training with bug fixes |
| `infer.py` | Generate audio from checkpoint |
| `evaluate.py` | Metrics (SECS, CER) |
| `config/train_config.yaml` | Reference config with all params |
