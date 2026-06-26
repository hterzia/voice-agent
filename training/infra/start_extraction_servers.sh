#!/bin/bash
# Start 4 vLLM instances for batch goal extraction
set -e
cd /mnt/nvme_fast/workspace/stt
export HF_HOME=/mnt/nvme_fast/resources/models/hf-cache

pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
sleep 2

for GPU in 0 1 2 3; do
    PORT=$((8040 + GPU))
    echo "Starting GPU $GPU on port $PORT..."
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -m vllm.entrypoints.openai.api_server \
        --model Qwen/Qwen3-30B-A3B-GPTQ-Int4 \
        --dtype float16 \
        --gpu-memory-utilization 0.95 \
        --max-model-len 2048 \
        --enable-prefix-caching \
        --max-num-seqs 64 \
        --port $PORT \
        --trust-remote-code \
        > /tmp/vllm_gpu${GPU}.log 2>&1 &
    echo "  PID: $!"
done

echo "Waiting for all 4 to become healthy..."
for PORT in 8040 8041 8042 8043; do
    while ! curl -s http://localhost:$PORT/health > /dev/null 2>&1; do
        sleep 5
    done
    echo "  Port $PORT: ready"
done
echo "All 4 instances ready!"
