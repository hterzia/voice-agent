"""Lightweight OpenAI-compatible inference server for Unsloth-trained LoRA adapters.

Loads a base model with Unsloth + BnB NF4, applies a LoRA adapter, and serves
/v1/chat/completions for benchmarking. Single-request (no batching) — fine for
running 27 scripted scenarios.

Usage:
    # Base model (no adapter)
    python -m training.serve_benchmark --gpu 2 --port 8042

    # With LoRA adapter
    python -m training.serve_benchmark --gpu 2 --port 8042 \
        --adapter training/checkpoints/30b-sft-30k-cloud
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import uuid

# CUDA_VISIBLE_DEVICES must be set before torch import
if __name__ == "__main__":
    _parser = argparse.ArgumentParser(add_help=False)
    _parser.add_argument("--gpu", type=int, default=1)
    _args, _ = _parser.parse_known_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_args.gpu)

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

log = logging.getLogger(__name__)

# ── Request/Response models ──────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "benchmark"
    messages: list[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.85
    repetition_penalty: float = 1.15
    frequency_penalty: float = 0.0
    stop: list[str] | None = None
    stream: bool = False
    chat_template_kwargs: dict | None = None


# ── Globals (set during startup) ─────────────────────────────────────────────

app = FastAPI(title="Benchmark Inference Server")
MODEL = None
TOKENIZER = None
MODEL_NAME = "benchmark"


def load_model(adapter_path: str | None, gpu: int, base_model: str):
    """Load base model with Unsloth + optional LoRA adapter."""
    global MODEL, TOKENIZER, MODEL_NAME

    from unsloth import FastLanguageModel

    if adapter_path:
        log.info("Loading adapter from %s", adapter_path)
        MODEL, TOKENIZER = FastLanguageModel.from_pretrained(
            model_name=adapter_path,
            max_seq_length=2048,
            load_in_4bit=True,
            dtype=torch.bfloat16,
        )
        MODEL_NAME = os.path.basename(adapter_path)
    else:
        log.info("Loading base model %s (no adapter)", base_model)
        MODEL, TOKENIZER = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=2048,
            load_in_4bit=True,
            dtype=torch.bfloat16,
        )
        MODEL_NAME = "base"

    FastLanguageModel.for_inference(MODEL)
    log.info("Model loaded: %s", MODEL_NAME)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/v1/models")
def list_models():
    return {"data": [{"id": MODEL_NAME, "object": "model"}]}


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    t0 = time.monotonic()

    enable_thinking = False
    if req.chat_template_kwargs:
        enable_thinking = req.chat_template_kwargs.get("enable_thinking", False)

    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    input_ids = TOKENIZER.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    ).to(MODEL.device)

    # Build stop token IDs
    stop_token_ids = [TOKENIZER.eos_token_id]
    if TOKENIZER.pad_token_id is not None:
        stop_token_ids.append(TOKENIZER.pad_token_id)

    with torch.no_grad():
        output_ids = MODEL.generate(
            input_ids=input_ids,
            max_new_tokens=req.max_tokens,
            temperature=max(req.temperature, 0.01),
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            do_sample=req.temperature > 0,
            eos_token_id=stop_token_ids,
            pad_token_id=TOKENIZER.pad_token_id or TOKENIZER.eos_token_id,
        )

    new_tokens = output_ids[0][input_ids.shape[1] :]
    text = TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()

    # Apply stop sequences
    if req.stop:
        for stop_seq in req.stop:
            idx = text.find(stop_seq)
            if idx != -1:
                text = text[:idx].strip()

    dt = time.monotonic() - t0
    log.info("[%.1fs] %d tok → %r", dt, len(new_tokens), text[:80])

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": input_ids.shape[1],
            "completion_tokens": len(new_tokens),
            "total_tokens": input_ids.shape[1] + len(new_tokens),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark inference server")
    parser.add_argument("--adapter", help="Path to LoRA adapter checkpoint")
    parser.add_argument(
        "--base-model",
        default="unsloth/Qwen3-30B-A3B-Instruct-2507",
        help="Base model name (HF hub or local). "
        "For full FT checkpoints, pass the merged model path here with no --adapter.",
    )
    parser.add_argument("--gpu", type=int, default=2, help="GPU index")
    parser.add_argument("--port", type=int, default=8042, help="Server port")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    load_model(args.adapter, args.gpu, args.base_model)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
