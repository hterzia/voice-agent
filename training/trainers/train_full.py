"""Full fine-tune on multiple GPUs using FSDP via accelerate.

Usage:
    accelerate launch --config_file training/configs/fsdp_4gpu.yaml \
        training/train_full.py \
        --base-model Qwen/Qwen3-4B-Instruct-2507 \
        --data training/data/converted/train.jsonl \
        --val-data training/data/converted/val.jsonl \
        --output training/checkpoints/full-v2 \
        --epochs 3 \
        --batch-size 4 \
        --learning-rate 2e-5
"""

from __future__ import annotations

import argparse
import logging

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from training.trainers.common import load_jsonl

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Full SFT training on multiple GPUs")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument(
        "--gradient-checkpointing", action="store_true", help="Save VRAM with recomputation"
    )
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load tokenizer
    log.info("Loading tokenizer: %s", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    log.info("Loading model: %s", args.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    # LoRA — efficient fine-tuning (3.18% of params)
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        log.info("Gradient checkpointing enabled")

    # Load and format data
    log.info("Loading training data: %s", args.data)
    raw_data = load_jsonl(args.data)
    log.info("Training examples: %d", len(raw_data))

    formatted = []
    for ex in raw_data:
        text = tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False
        )
        formatted.append({"text": text})
    train_dataset = Dataset.from_list(formatted)

    val_dataset = None
    if args.val_data:
        log.info("Loading validation data: %s", args.val_data)
        raw_val = load_jsonl(args.val_data)
        val_formatted = []
        for ex in raw_val:
            text = tokenizer.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False
            )
            val_formatted.append({"text": text})
        val_dataset = Dataset.from_list(val_formatted)
        log.info("Validation examples: %d", len(val_formatted))

    # Training config
    sft_config = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch" if val_dataset else "no",
        bf16=True,
        max_grad_norm=1.0,
        report_to="none",
        max_length=args.max_seq_length,
        dataloader_num_workers=4,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    log.info("Starting training on %d GPUs...", torch.cuda.device_count())
    trainer.train()

    # Save final model
    log.info("Saving model to %s", args.output)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    log.info("Training complete!")


if __name__ == "__main__":
    main()
