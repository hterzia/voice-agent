#!/bin/bash
# Launch a Vast.ai benchmark job.
# Packages adapters + scenarios + script, uploads, runs.
#
# Usage: bash training/vastai_launch.sh

set -e

WORK_DIR="/mnt/nvme_fast/workspace/stt"
PACKAGE_DIR="/tmp/vastai_benchmark_package"
ANTHROPIC_KEY=$(grep ANTHROPIC_API_KEY "$WORK_DIR/.env" | tail -1 | cut -d= -f2)

if [ -z "$ANTHROPIC_KEY" ]; then
    echo "ERROR: ANTHROPIC_API_KEY not found in .env"
    exit 1
fi

echo "=== Packaging benchmark files ==="
rm -rf "$PACKAGE_DIR"
mkdir -p "$PACKAGE_DIR/adapters" "$PACKAGE_DIR/scenarios"

# Copy adapters (~2.5GB each)
for ckpt in 30b-sft-1k-cloud 30b-sft-30k-cloud 30b-sft-150k-cloud; do
    echo "  Copying $ckpt..."
    cp -r "$WORK_DIR/training/checkpoints/$ckpt" "$PACKAGE_DIR/adapters/"
done

# Copy scenarios
cp -r "$WORK_DIR/training/scenarios/"* "$PACKAGE_DIR/scenarios/"

# Copy benchmark script
cp "$WORK_DIR/training/eval/vastai_benchmark.py" "$PACKAGE_DIR/"

# Create requirements file
cat > "$PACKAGE_DIR/requirements.txt" << 'EOF'
unsloth
vllm
httpx
pyyaml
anthropic
auto-gptq
EOF

# Create the remote setup + run script
cat > "$PACKAGE_DIR/run.sh" << RUNEOF
#!/bin/bash
set -e

echo "=== Installing dependencies ==="
pip install unsloth vllm httpx pyyaml anthropic auto-gptq 2>&1 | tail -5

echo "=== Running benchmark ==="
cd /workspace
python vastai_benchmark.py \\
    --anthropic-key "$ANTHROPIC_KEY" \\
    --scenarios scenarios \\
    --output results

echo "=== Done! Results in /workspace/results/ ==="
echo "=== Tarring results for download ==="
tar czf /workspace/results.tar.gz results/
ls -lh /workspace/results.tar.gz

# Also tar merged models for download
echo "=== Tarring merged models ==="
for d in merged/30b-merged-*; do
    if [ -d "\$d" ]; then
        name=\$(basename "\$d")
        echo "  Tarring \$name..."
        tar cf "/workspace/\${name}.tar" -C merged "\$name"
        ls -lh "/workspace/\${name}.tar"
    fi
done

echo ""
echo "========================================="
echo "  BENCHMARK COMPLETE"
echo "  Download from /workspace/:"
echo "    results.tar.gz          — scores + conversations"
echo "    30b-merged-*.tar        — merged bf16 models"
echo "    results/*-gptq-int4/    — GPTQ winner (if applicable)"
echo "========================================="
RUNEOF
chmod +x "$PACKAGE_DIR/run.sh"

echo "=== Package ready at $PACKAGE_DIR ==="
du -sh "$PACKAGE_DIR"
echo ""
echo "=== Finding a B200 or H100 on Vast.ai ==="

# Search for a suitable GPU
.venv/bin/vastai search offers \
    --type on-demand \
    --gpu-ram ">=80" \
    --disk ">=500" \
    --order "dph" \
    --limit 5 \
    2>/dev/null || echo "(vastai search failed — find a B200/H100 manually on vast.ai)"

echo ""
echo "=== Next steps ==="
echo "1. Pick an instance from above (or vast.ai web UI)"
echo "2. Create it:  vastai create instance <ID> --image vastai/pytorch --disk 500"
echo "3. SSH in:      vastai ssh <INSTANCE_ID>"
echo "4. Upload:      rsync -avz $PACKAGE_DIR/ root@<IP>:/workspace/"
echo "5. Run:         cd /workspace && bash run.sh"
echo "6. Download:    rsync -avz root@<IP>:/workspace/results.tar.gz ."
echo "                rsync -avz root@<IP>:/workspace/results/*-gptq-int4/ training/checkpoints/"
