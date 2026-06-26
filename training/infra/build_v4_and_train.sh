#!/bin/bash
# Build v4 dataset from generated data (dataset build only — the SFT training
# step was removed when the 30B trainers were retired).
# Run this after outbound data generation is complete.
#
# Usage: bash training/build_v4_and_train.sh

set -e
cd /mnt/nvme_fast/workspace/stt

echo "=== Step 1: Post-process outbound data ==="
.venv/bin/python -m training.generate_outbound_data post-process \
    --outputs training/data/outbound-gen/outputs \
    --result training/data/outbound-gen/conversations.jsonl

OUTBOUND_COUNT=$(wc -l < training/data/outbound-gen/conversations.jsonl)
echo "Outbound conversations: $OUTBOUND_COUNT"

echo ""
echo "=== Step 2: Combine into v4 dataset ==="
# Merge inbound (re-labeled v3) + outbound (generated) into v4
cat training/data/converted_v4/train_inbound.jsonl \
    training/data/outbound-gen/conversations.jsonl \
    > training/data/converted_v4/train.jsonl

# Val: use inbound val only (outbound val would need separate generation)
cp training/data/converted_v4/val_inbound.jsonl training/data/converted_v4/val.jsonl

TOTAL=$(wc -l < training/data/converted_v4/train.jsonl)
echo "v4 dataset: $TOTAL training examples"
echo "  Inbound: 164536"
echo "  Outbound: $OUTBOUND_COUNT"

# Stats
python3 -c "
import json
inbound = outbound = other = 0
with open('training/data/converted_v4/train.jsonl') as f:
    for line in f:
        row = json.loads(line)
        source = row.get('source', '')
        if source == 'synthetic_outbound':
            outbound += 1
        else:
            inbound += 1
print(f'Stats: inbound={inbound}, outbound={outbound}, total={inbound+outbound}')
json.dump({'inbound': inbound, 'outbound': outbound, 'total': inbound+outbound},
          open('training/data/converted_v4/stats.json', 'w'), indent=2)
"

echo ""
# Training step removed — the 30B trainers were retired (stock Gemma 4 E4B won). Use python -m training.train_unsloth for new experiments.
echo "=== Dataset build complete ==="
