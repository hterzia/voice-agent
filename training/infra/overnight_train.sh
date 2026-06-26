#!/bin/bash
# Overnight training pipeline — run all training jobs sequentially
# Usage: nohup bash training/overnight_train.sh > /tmp/overnight-training.log 2>&1 &

set -e
cd /mnt/nvme_fast/workspace/stt
VENV=".venv/bin/python"
DATA="training/data/converted_v3/train.jsonl"
VAL="training/data/converted_v3/val.jsonl"

echo "=== $(date) === Starting overnight training pipeline ==="

# ── Step 0: Wait for dataset conversion if not done ──
if [ ! -f "$DATA" ]; then
    echo "Waiting for dataset conversion..."
    while [ ! -f "$DATA" ]; do
        sleep 30
    done
    echo "Dataset ready: $(wc -l < $DATA) training examples"
fi

echo "=== $(date) === Dataset: $(wc -l < $DATA) train, $(wc -l < $VAL) val ==="

# ── Step 1: Train 4B full fine-tune on GPU 3 ──
echo ""
echo "=== $(date) === Step 1: Qwen3-4B full fine-tune (Unsloth, GPU 3) ==="
$VENV -m training.train_unsloth \
    --base-model Qwen/Qwen3-4B-Instruct-2507 \
    --data "$DATA" --val-data "$VAL" \
    --output training/checkpoints/unsloth-4b-sft \
    --gpu 3 --epochs 1 --batch-size 2 --grad-accum 8 --lr 2e-5

echo "=== $(date) === 4B training complete ==="

# ── Step 2: Train 30B-A3B QLoRA on GPU 3 ──
echo ""
echo "=== $(date) === Step 2: Qwen3-30B-A3B QLoRA (Unsloth, GPU 3) ==="
$VENV -m training.train_unsloth \
    --base-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --data "$DATA" --val-data "$VAL" \
    --output training/checkpoints/unsloth-30b-a3b-sft \
    --gpu 3 --lora-rank 64 --load-in-4bit \
    --epochs 2 --batch-size 2 --grad-accum 8 --lr 2e-5

echo "=== $(date) === 30B-A3B training complete ==="

# ── Step 3: Merge 30B LoRA ──
echo ""
echo "=== $(date) === Step 3: Merging 30B-A3B LoRA ==="
# Unsloth saves merged automatically if using save_pretrained_merged

echo ""
echo "=== $(date) === ALL TRAINING COMPLETE ==="
echo "Checkpoints:"
echo "  4B full:  training/checkpoints/unsloth-4b-sft/"
echo "  30B QLoRA: training/checkpoints/unsloth-30b-a3b-sft/"
echo ""
echo "Next: run benchmarks with training/evaluations/scripted/ scenarios"
