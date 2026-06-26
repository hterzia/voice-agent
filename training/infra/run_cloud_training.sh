#!/usr/bin/env bash
# Cloud training orchestration for Vast.ai B200 instances.
#
# Upload files from local machine first, then run this on the instance.
#
# === STEP 1: Upload from local machine ===
#
#   # Set your Vast.ai SSH target (from vast.ai dashboard)
#   VAST="root@<ip> -p <port>"
#
#   # Upload training code + data (no git clone needed)
#   ssh $VAST "mkdir -p /workspace/stt/training/data/converted_v5"
#   scp training/train_4b_8b.py training/create_subset.py \
#       training/run_cloud_training.sh \
#       $VAST:/workspace/stt/training/
#   scp training/data/converted_v5/{train_30k.jsonl,train_60k.jsonl,val.jsonl} \
#       $VAST:/workspace/stt/training/data/converted_v5/
#   # For 150k round, also upload train.jsonl (330MB):
#   # scp training/data/converted_v5/train.jsonl $VAST:/workspace/stt/training/data/converted_v5/
#
# === STEP 2: Run training on the instance ===
#
#   ssh $VAST
#   cd /workspace/stt
#   bash training/run_cloud_training.sh gpu1 30k
#
# === STEP 3: Download checkpoints back ===
#
#   scp -r $VAST:/workspace/stt/training/checkpoints/ training/checkpoints/
#
# Supported data sizes: 30k, 60k, 150k

set -euo pipefail

SEQUENCE="${1:?Usage: $0 <gpu1|gpu2> <30k|60k|150k>}"
DATA_SIZE="${2:?Usage: $0 <gpu1|gpu2> <30k|60k|150k>}"

# Data paths
case "$DATA_SIZE" in
    30k)  DATA="training/data/converted_v5/train_30k.jsonl" ;;
    60k)  DATA="training/data/converted_v5/train_60k.jsonl" ;;
    150k) DATA="training/data/converted_v5/train.jsonl" ;;
    *)    echo "Unknown data size: $DATA_SIZE (use 30k, 60k, 150k)"; exit 1 ;;
esac
VAL="training/data/converted_v5/val.jsonl"

# Verify data exists
if [ ! -f "$DATA" ]; then
    echo "ERROR: Data file not found: $DATA"
    echo "Did you upload it? See comments at top of this script."
    exit 1
fi

echo "=== Cloud Training: $SEQUENCE / $DATA_SIZE ==="
echo "Data: $DATA"
echo ""

# Environment setup (idempotent)
if [ ! -d ".venv" ]; then
    echo "Creating venv..."
    python3 -m venv .venv
fi
source .venv/bin/activate

echo "Installing dependencies..."
pip install -q unsloth trl datasets peft accelerate bitsandbytes

case "$SEQUENCE" in
    gpu1)
        echo ""
        echo "=== Step 1/2: 4B LoRA ($DATA_SIZE) ==="
        python -m training.train_4b_8b \
            --base-model Qwen/Qwen3-4B-Instruct-2507 \
            --data "$DATA" --val-data "$VAL" \
            --output "training/checkpoints/4b-lora-${DATA_SIZE}" \
            --method lora --lora-rank 64 --lora-alpha 64 \
            --batch-size 4 --grad-accum 4 \
            --gpu 0

        echo ""
        echo "=== Step 2/2: 8B Full FT ($DATA_SIZE) ==="
        python -m training.train_4b_8b \
            --base-model Qwen/Qwen3-8B \
            --data "$DATA" --val-data "$VAL" \
            --output "training/checkpoints/8b-ft-${DATA_SIZE}" \
            --method full \
            --batch-size 2 --grad-accum 8 \
            --gpu 0
        ;;

    gpu2)
        echo ""
        echo "=== Step 1/2: 8B LoRA ($DATA_SIZE) ==="
        python -m training.train_4b_8b \
            --base-model Qwen/Qwen3-8B \
            --data "$DATA" --val-data "$VAL" \
            --output "training/checkpoints/8b-lora-${DATA_SIZE}" \
            --method lora --lora-rank 32 --lora-alpha 32 \
            --batch-size 2 --grad-accum 8 \
            --gpu 0

        echo ""
        echo "=== Step 2/2: 4B Full FT ($DATA_SIZE) ==="
        python -m training.train_4b_8b \
            --base-model Qwen/Qwen3-4B-Instruct-2507 \
            --data "$DATA" --val-data "$VAL" \
            --output "training/checkpoints/4b-ft-${DATA_SIZE}" \
            --method full \
            --batch-size 4 --grad-accum 4 \
            --gpu 0
        ;;

    *)
        echo "Unknown sequence: $SEQUENCE (use gpu1 or gpu2)"
        exit 1
        ;;
esac

echo ""
echo "=== All training complete for $SEQUENCE / $DATA_SIZE ==="
echo "Checkpoints:"
ls -la training/checkpoints/*-${DATA_SIZE}*/training_summary.json 2>/dev/null || echo "(none found)"
echo ""
echo "Next: SCP checkpoints to benchmark instance"
