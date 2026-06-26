"""Fine-tune the 4B employee model using LoRA (SFT + DPO).

Three-phase training pipeline:
1. SFT — supervised fine-tuning on high-scoring conversations
2. LoRA merge — merge SFT adapter into base model
3. DPO — direct preference optimization on chosen/rejected pairs

Usage:
    # Phase 1: SFT
    python -m training.finetune --method sft \
        --base-model Qwen/Qwen3-4B \
        --data training/data/prepared/sft_train.jsonl \
        --output training/checkpoints/sft \
        --gpu 3

    # Phase 2: Merge SFT LoRA
    python -m training.finetune --method merge \
        --base-model Qwen/Qwen3-4B \
        --lora-path training/checkpoints/sft \
        --output training/checkpoints/sft-merged

    # Phase 3: DPO
    python -m training.finetune --method dpo \
        --base-model training/checkpoints/sft-merged \
        --data training/data/prepared/dpo_train.jsonl \
        --output training/checkpoints/dpo \
        --gpu 3
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from training.trainers.common import load_jsonl

log = logging.getLogger(__name__)

__all__ = ["load_jsonl"]


def run_sft(
    base_model: str,
    data_path: str,
    output_dir: str,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    epochs: int = 3,
    learning_rate: float = 2e-5,
    batch_size: int = 4,
    max_seq_length: int = 2048,
    gpu: int = 3,
) -> str:
    """Run SFT with LoRA on the base model."""
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    log.info("Loading base model: %s", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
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

    # Load data as HuggingFace Dataset
    from datasets import Dataset

    raw_data = load_jsonl(data_path)
    log.info("SFT training data: %d examples", len(raw_data))

    # Format: apply chat template to each example's messages
    formatted = []
    for ex in raw_data:
        text = tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False
        )
        formatted.append({"text": text})

    train_data = Dataset.from_list(formatted)

    from trl import SFTConfig

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        max_grad_norm=1.0,
        report_to="none",
        max_length=max_seq_length,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_data,
        processing_class=tokenizer,
    )

    log.info("Starting SFT training...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info("SFT complete. Saved to %s", output_dir)
    return output_dir


def run_merge(
    base_model: str,
    lora_path: str,
    output_dir: str,
    lora_scale: float = 1.0,
) -> str:
    """Merge LoRA adapter into base model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info("Merging LoRA from %s into %s (scale=%.1f)", lora_path, base_model, lora_scale)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map="cpu",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(model, lora_path)

    if lora_scale != 1.0:
        # Scale LoRA weights before merging
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.data *= lora_scale

    model = model.merge_and_unload()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info("Merged model saved to %s", output_dir)
    return output_dir


def run_dpo(
    base_model: str,
    data_path: str,
    output_dir: str,
    lora_rank: int = 64,
    lora_alpha: int = 128,
    epochs: int = 1,
    learning_rate: float = 5e-6,
    batch_size: int = 2,
    max_seq_length: int = 2048,
    gpu: int = 3,
) -> str:
    """Run DPO training with LoRA on the merged SFT model."""
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    log.info("Loading model for DPO: %s", base_model)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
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

    # Load DPO data
    raw_data = load_jsonl(data_path)
    log.info("DPO training data: %d pairs", len(raw_data))

    # Format for DPO: each example has prompt, chosen, rejected
    def format_dpo(examples):
        formatted = []
        for ex in examples:
            prompt_text = tokenizer.apply_chat_template(
                ex["prompt"], tokenize=False, add_generation_prompt=True
            )
            formatted.append(
                {
                    "prompt": prompt_text,
                    "chosen": ex["chosen"],
                    "rejected": ex["rejected"],
                }
            )
        return formatted

    from datasets import Dataset

    train_data = Dataset.from_list(format_dpo(raw_data))

    dpo_config = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        max_length=max_seq_length,
        beta=0.1,
    )

    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_data,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    log.info("Starting DPO training...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info("DPO complete. Saved to %s", output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the 4B employee model")
    parser.add_argument("--method", required=True, choices=["sft", "merge", "dpo"])
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data", default=None, help="JSONL training data")
    parser.add_argument("--lora-path", default=None, help="LoRA adapter path (for merge)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-scale", type=float, default=1.0, help="LoRA scale for merge")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.method == "sft":
        if not args.data:
            parser.error("--data required for SFT")
        run_sft(
            base_model=args.base_model,
            data_path=args.data,
            output_dir=args.output,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            gpu=args.gpu,
        )
    elif args.method == "merge":
        if not args.lora_path:
            parser.error("--lora-path required for merge")
        run_merge(
            base_model=args.base_model,
            lora_path=args.lora_path,
            output_dir=args.output,
            lora_scale=args.lora_scale,
        )
    elif args.method == "dpo":
        if not args.data:
            parser.error("--data required for DPO")
        run_dpo(
            base_model=args.base_model,
            data_path=args.data,
            output_dir=args.output,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            gpu=args.gpu,
        )


if __name__ == "__main__":
    main()
