"""Unified SFT training for dense Qwen3 models (4B, 8B).

Supports both LoRA and full fine-tune via Unsloth on a single GPU.
Designed for Vast.ai B200 cloud training.

Usage:
    # 4B LoRA
    python -m training.train_4b_8b \
        --base-model Qwen/Qwen3-4B-Instruct-2507 \
        --data training/data/converted_v5/train_30k.jsonl \
        --output training/checkpoints/4b-lora-30k \
        --method lora --lora-rank 64

    # 8B Full Fine-Tune
    python -m training.train_4b_8b \
        --base-model Qwen/Qwen3-8B \
        --data training/data/converted_v5/train_30k.jsonl \
        --output training/checkpoints/8b-ft-30k \
        --method full
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="SFT training for dense Qwen3 models")
    parser.add_argument(
        "--base-model",
        required=True,
        help="HuggingFace model ID (e.g. Qwen/Qwen3-4B-Instruct-2507)",
    )
    parser.add_argument("--data", required=True, help="Training JSONL path")
    parser.add_argument("--val-data", default=None, help="Validation JSONL path")
    parser.add_argument("--output", required=True, help="Output checkpoint directory")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index")
    parser.add_argument(
        "--method",
        choices=["lora", "full"],
        required=True,
        help="Training method: lora or full fine-tune",
    )

    # LoRA params
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument(
        "--lora-alpha", type=int, default=None, help="LoRA alpha (defaults to lora-rank)"
    )

    # Training params
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: 2e-4 for LoRA, 2e-5 for full FT)",
    )
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-grad-norm", type=float, default=0.3)
    args = parser.parse_args()

    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank

    # Default LR depends on method
    if args.lr is None:
        args.lr = 2e-4 if args.method == "lora" else 2e-5

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    log.info("=== Training Config ===")
    log.info("Model: %s", args.base_model)
    log.info("Method: %s", args.method)
    log.info("Data: %s", args.data)
    log.info("Output: %s", args.output)
    if args.method == "lora":
        log.info("LoRA rank=%d, alpha=%d", args.lora_rank, args.lora_alpha)
    log.info(
        "Epochs: %d, LR: %s, Effective batch: %d",
        args.epochs,
        args.lr,
        args.batch_size * args.grad_accum,
    )

    t0 = time.time()

    from unsloth import FastLanguageModel

    use_4bit = args.method == "lora"  # LoRA uses NF4, full FT uses bf16
    log.info("Loading model (4bit=%s)...", use_4bit)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        dtype=None,
        load_in_4bit=use_4bit,
    )
    log.info("Model loaded in %.1fs", time.time() - t0)

    if args.method == "lora":
        log.info("Applying LoRA (rank=%d, alpha=%d)...", args.lora_rank, args.lora_alpha)
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_rank,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=args.lora_alpha,
            lora_dropout=0,
            use_gradient_checkpointing="unsloth",
        )
    else:
        log.info("Full fine-tune mode (all parameters)")
        FastLanguageModel.for_training(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = trainable_params / total_params * 100
    log.info("Trainable: %s / %s (%.2f%%)", f"{trainable_params:,}", f"{total_params:,}", pct)

    if args.method == "lora" and pct < 0.01:
        log.error("Trainable params < 0.01%% — LoRA likely attached to 0 modules. Aborting.")
        raise SystemExit(1)

    # Load data
    log.info("Loading training data from %s", args.data)
    from datasets import Dataset

    def load_jsonl(path):
        rows = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                text = tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                rows.append({"text": text})
        return Dataset.from_list(rows)

    train_ds = load_jsonl(args.data)
    val_ds = load_jsonl(args.val_data) if args.val_data and os.path.exists(args.val_data) else None

    log.info("Train: %d examples, Val: %d examples", len(train_ds), len(val_ds) if val_ds else 0)

    # Training — MUST use SFTConfig, not TrainingArguments (packing breaks silently)
    from trl import SFTConfig, SFTTrainer

    training_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=25,
        save_strategy="epoch",
        eval_strategy="no",
        save_total_limit=2,
        optim="adamw_8bit",
        seed=42,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=args.max_grad_norm,
        dataloader_num_workers=0,
        max_seq_length=args.max_seq_len,
        packing=True,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
    )

    log.info("Starting training...")
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    import torch

    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    log.info("Training complete in %.1f min, peak VRAM: %.1f GB", train_time / 60, peak_vram)

    # Save
    if args.method == "lora":
        log.info("Saving LoRA adapter to %s", args.output)
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        merged_path = args.output + "-merged"
        log.info("Merging LoRA and saving to %s", merged_path)
        model.save_pretrained_merged(merged_path, tokenizer)
        log.info("Done! Adapter: %s, Merged: %s", args.output, merged_path)
    else:
        log.info("Saving full model to %s", args.output)
        model.save_pretrained_merged(args.output, tokenizer)
        log.info("Done! Model: %s", args.output)

    # Write training summary
    summary = {
        "base_model": args.base_model,
        "method": args.method,
        "data": args.data,
        "data_size": len(train_ds),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "lora_rank": args.lora_rank if args.method == "lora" else None,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(pct, 2),
        "training_time_min": round(train_time / 60, 1),
        "peak_vram_gb": round(peak_vram, 1),
    }
    summary_path = os.path.join(args.output, "training_summary.json")
    os.makedirs(args.output, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Training summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
