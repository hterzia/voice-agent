"""Full fine-tune Qwen3-4B with Unsloth on a single GPU.

Usage:
    python -m training.train_unsloth \
        --base-model Qwen/Qwen3-4B-Instruct-2507 \
        --data training/data/converted/train.jsonl \
        --output training/checkpoints/unsloth-sft \
        --gpu 3

    # Full fine-tune (default, all params):
    python -m training.train_unsloth --full-finetune

    # LoRA (faster, less VRAM):
    python -m training.train_unsloth --lora-rank 64
"""

from __future__ import annotations

import argparse
import json
import logging
import os

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune with Unsloth")
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--data", default="training/data/converted/train.jsonl")
    parser.add_argument("--val-data", default="training/data/converted/val.jsonl")
    parser.add_argument("--output", default="training/checkpoints/unsloth-sft")
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--full-finetune", action="store_true", default=True)
    parser.add_argument(
        "--lora-rank", type=int, default=0, help="Set >0 to use LoRA instead of full fine-tune"
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit (QLoRA)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    log.info("Loading model %s on GPU %d...", args.base_model, args.gpu)

    from unsloth import FastLanguageModel

    use_lora = args.lora_rank > 0

    use_4bit = args.load_in_4bit or args.lora_rank > 0
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        dtype=None,  # auto-detect
        load_in_4bit=use_4bit,
    )

    if use_lora:
        log.info("Using LoRA with rank %d", args.lora_rank)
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
            lora_alpha=args.lora_rank * 2,
            lora_dropout=0,
            use_gradient_checkpointing="unsloth",
        )
    else:
        log.info("Full fine-tune (all parameters)")
        FastLanguageModel.for_training(model)

    # Load data
    log.info("Loading training data from %s", args.data)
    from datasets import Dataset

    def load_jsonl(path):
        rows = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                # Apply chat template
                text = tokenizer.apply_chat_template(
                    row["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                rows.append({"text": text})
        return Dataset.from_list(rows)

    train_ds = load_jsonl(args.data)
    val_ds = load_jsonl(args.val_data) if os.path.exists(args.val_data) else None

    log.info("Train: %d examples, Val: %d examples", len(train_ds), len(val_ds) if val_ds else 0)

    # Training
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
        eval_strategy="epoch" if val_ds else "no",
        save_total_limit=2,
        optim="adamw_8bit",
        seed=42,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        dataloader_num_workers=4,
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
    trainer.train()

    # Save
    log.info("Saving to %s", args.output)
    if use_lora:
        # Save LoRA adapter
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        # Also save merged version
        merged_path = args.output + "-merged"
        log.info("Merging LoRA and saving to %s", merged_path)
        model.save_pretrained_merged(merged_path, tokenizer)
    else:
        # Save full model
        model.save_pretrained_merged(args.output, tokenizer)

    log.info("Done! Model saved to %s", args.output)


if __name__ == "__main__":
    main()
