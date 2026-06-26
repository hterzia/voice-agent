#!/usr/bin/env python3
"""Fine-tune Qwen3-TTS on your voice (LoRA or full SFT).

Includes fixes for three critical bugs in the official Qwen3-TTS training code:
  1. Missing text_projection call (GitHub #188)
  2. Double label-shift causing progressively faster speech (GitHub #179)
  3. Incorrect sub-talker loss using ForCausalLMLoss on non-autoregressive output

Usage (LoRA — recommended):
    python training/train.py --train data_train.jsonl --speaker hrag
    python training/train.py --train data_train.jsonl --val data_val.jsonl --speaker hrag --epochs 10

Usage (full SFT):
    python training/train.py --train data_train.jsonl --speaker hrag --full-sft --lr 1e-7

Resume:
    python training/train.py --train data_train.jsonl --speaker hrag --resume training/output/checkpoint-epoch-4
"""

import argparse
import json
import os
import shutil

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig

from training.tts.dataset import TTSDataset

target_speaker_embedding = None


def compute_loss(model, batch):
    """Compute training loss with all official bug fixes applied.

    Fix 1 (GitHub #188): Apply text_projection to text embeddings.
        Official code skips this, causing wrong embeddings. Silent failure on
        1.7B (dims happen to match), dimension crash on 0.6B.

    Fix 2 (GitHub #179): Don't manually shift inputs/labels.
        Pass full sequences and let HF ForCausalLMLoss shift once. The official
        code shifts manually AND ForCausalLMLoss shifts again internally,
        causing the model to predict 2 positions ahead → speech accelerates
        each epoch.

    Fix 3 (GitHub #179): Direct cross_entropy for sub-talker loss.
        The code predictor predicts codebooks 1-15 at specific positions (not
        next-token). ForCausalLMLoss's internal shift is wrong here.
    """
    global target_speaker_embedding

    input_ids = batch["input_ids"]
    codec_ids = batch["codec_ids"]
    ref_mels = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"]
    codec_embedding_mask = batch["codec_embedding_mask"]
    attention_mask = batch["attention_mask"]
    codec_0_labels = batch["codec_0_labels"]
    codec_mask = batch["codec_mask"]

    # Speaker embedding — frozen, detached from gradient graph
    with torch.no_grad():
        speaker_embedding = model.speaker_encoder(
            ref_mels.to(
                dtype=next(model.parameters()).dtype,
                device=next(model.parameters()).device,
            )
        ).detach()

    if model.training and target_speaker_embedding is None:
        target_speaker_embedding = speaker_embedding.detach().cpu()

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    # FIX 1: Apply text_projection (missing in official sft_12hz.py)
    # During inference, text_projection is always called. Without it, the text
    # embeddings are in the wrong space, degrading voice quality.
    input_text_embedding = (
        model.talker.text_projection(model.talker.model.text_embedding(input_text_ids))
        * text_embedding_mask
    )

    input_codec_embedding = (
        model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    )
    input_codec_embedding[:, 6, :] = speaker_embedding

    input_embeddings = input_text_embedding + input_codec_embedding

    # Sum codebook 1-15 embeddings into input (matches inference behavior)
    for i in range(1, 16):
        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](
            codec_ids[:, :, i]
        )
        codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
        input_embeddings = input_embeddings + codec_i_embedding

    # FIX 2: Pass full sequences — let ForCausalLMLoss shift once
    # Official code does [:,:-1] on inputs and [:,1:] on labels, then
    # ForCausalLMLoss shifts again → double shift → faster speech each epoch.
    # Verified fix: loss starts ~8.3 (vs buggy 22), converges to ~7.8 (vs 13).
    outputs = model.talker(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        labels=codec_0_labels,
        output_hidden_states=True,
    )

    # Extract hidden states with corrected alignment for sub-talker
    hidden_states = outputs.hidden_states[0][-1]
    target_codec_mask = codec_mask[:, 1:]
    talker_hidden_states = hidden_states[:, :-1][target_codec_mask]
    talker_codec_ids = codec_ids[:, 1:][target_codec_mask]

    # Get sub-talker logits (the input construction in this method is correct)
    sub_logits, _ = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)

    # FIX 3: Direct cross_entropy for sub-talker
    # The code predictor's forward_finetune uses ForCausalLMLoss which
    # incorrectly shifts the per-codebook predictions. Each lm_head[i]
    # predicts a specific codebook at position i — no shifting needed.
    sub_labels = talker_codec_ids[:, 1:]  # codebooks 1-15
    sub_talker_loss = F.cross_entropy(
        sub_logits.reshape(-1, model.talker.code_predictor.config.vocab_size),
        sub_labels.reshape(-1),
        ignore_index=-100,
    )

    loss = outputs.loss + 0.3 * sub_talker_loss
    return loss


def evaluate(model, dataloader, accelerator):
    """Run validation and return average loss."""
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in dataloader:
            loss = compute_loss(model, batch)
            gathered = accelerator.gather_for_metrics(loss.detach())
            if gathered.ndim == 0:
                gathered = gathered.unsqueeze(0)
            losses.append(gathered)
    if not losses:
        return None
    return torch.cat(losses).mean().item()


def save_checkpoint(accelerator, model, config, output_dir, speaker_name, base_model_path, is_lora):
    """Save checkpoint with speaker config and embedding."""
    os.makedirs(output_dir, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)

    if is_lora:
        # Save LoRA adapter only
        unwrapped.save_pretrained(output_dir, safe_serialization=True)
    else:
        # Full SFT: copy base model dir and overwrite weights
        if os.path.isdir(base_model_path):
            shutil.copytree(base_model_path, output_dir, dirs_exist_ok=True)

        state_dict = unwrapped.state_dict()
        # Bake speaker embedding into codec_embedding weights
        if target_speaker_embedding is not None:
            codec_key = "talker.model.codec_embedding.weight"
            if codec_key in state_dict:
                state_dict[codec_key][3000] = target_speaker_embedding[0].to(
                    state_dict[codec_key].dtype
                )

        # Remove speaker_encoder from checkpoint (not needed at inference)
        keys_to_remove = [k for k in state_dict if k.startswith("speaker_encoder.")]
        for k in keys_to_remove:
            del state_dict[k]

        from safetensors.torch import save_file as st_save

        st_save(state_dict, os.path.join(output_dir, "model.safetensors"))

    # Write config with custom voice settings
    cfg = config.to_dict()
    cfg["tts_model_type"] = "custom_voice"
    tc = cfg.get("talker_config", {})
    if not isinstance(tc, dict):
        tc = tc if hasattr(tc, "__dict__") else {}
        tc = getattr(tc, "__dict__", tc)
    tc_dict = dict(tc)
    tc_dict.setdefault("spk_id", {})
    tc_dict.setdefault("spk_is_dialect", {})
    tc_dict["spk_id"][speaker_name] = 3000
    tc_dict["spk_is_dialect"][speaker_name] = False
    cfg["talker_config"] = tc_dict

    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    # Save speaker embedding separately (needed for LoRA inference)
    if target_speaker_embedding is not None:
        save_file(
            {"target_speaker_embedding": target_speaker_embedding[0]},
            os.path.join(output_dir, "speaker_embedding.safetensors"),
        )


def _setup_model(args, accelerator, is_lora):
    """Load the base model, build the (optionally LoRA-wrapped) trainable model + config."""
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn,
    )
    config = AutoConfig.from_pretrained(args.model)

    if is_lora:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model

        if args.resume:
            accelerator.print(f"Resuming LoRA from {args.resume}")
            model = PeftModel.from_pretrained(qwen3tts.model, args.resume, is_trainable=True)
        else:
            targets = [m.strip() for m in args.lora_targets.split(",")]
            lora_config = LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                target_modules=targets,
                task_type=TaskType.CAUSAL_LM,
            )
            model = get_peft_model(qwen3tts.model, lora_config)

        if accelerator.is_main_process:
            model.print_trainable_parameters()
    else:
        model = qwen3tts.model

    return qwen3tts, config, model


def _load_data(args, qwen3tts, config):
    """Build train/val datasets and DataLoaders. Returns (train_data, train_dl, val_dl)."""
    with open(args.train) as f:
        train_data = [json.loads(line) for line in f]
    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dl = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=dataset.collate_fn,
    )

    val_dl = None
    if args.val:
        with open(args.val) as f:
            val_data = [json.loads(line) for line in f]
        val_ds = TTSDataset(val_data, qwen3tts.processor, config)
        val_dl = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=val_ds.collate_fn,
        )

    return train_data, train_dl, val_dl


def _run_training(
    args, accelerator, model, optimizer, train_dl, val_dl, config, write_status, train_data
):
    """Run the epoch loop, write status, save checkpoints. Returns (avg, _val_loss_val)."""
    total_steps_per_epoch = len(train_dl)
    write_status(
        "training",
        epoch=0,
        step=0,
        loss=None,
        val_loss=None,
        total_samples=len(train_data),
        total_steps_per_epoch=total_steps_per_epoch,
        message="Starting training...",
    )

    accelerator.print(
        f"Training: {len(train_data)} samples, lr={args.lr}, "
        f"effective_batch={args.batch_size * args.grad_accum}, "
        f"epochs={args.epochs}"
    )

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        n_steps = 0

        for step, batch in enumerate(train_dl):
            with accelerator.accumulate(model):
                loss = compute_loss(model, batch)
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item()
            n_steps += 1

            if step % 10 == 0:
                accelerator.print(f"  Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}")

            # Write status every step
            pct = (
                (epoch * total_steps_per_epoch + step + 1)
                / (args.epochs * total_steps_per_epoch)
                * 100
            )
            write_status(
                "training",
                epoch=epoch,
                step=step,
                loss=round(loss.item(), 4),
                val_loss=None,
                total_samples=len(train_data),
                total_steps_per_epoch=total_steps_per_epoch,
                progress_pct=round(pct, 1),
                message=f"Epoch {epoch}/{args.epochs} | Step {step} | Loss: {loss.item():.4f}",
            )

        avg = epoch_loss / max(n_steps, 1)
        accelerator.print(f"Epoch {epoch} | Avg Loss: {avg:.4f}")

        _val_loss_val = None
        if val_dl:
            _val_loss_val = evaluate(model, val_dl, accelerator)
            if _val_loss_val is not None:
                accelerator.print(f"Epoch {epoch} | Val Loss: {_val_loss_val:.4f}")

        write_status(
            "training",
            epoch=epoch,
            step=n_steps - 1,
            loss=round(avg, 4),
            val_loss=round(_val_loss_val, 4) if _val_loss_val else None,
            total_samples=len(train_data),
            total_steps_per_epoch=total_steps_per_epoch,
            progress_pct=round((epoch + 1) / args.epochs * 100, 1),
            message=f"Epoch {epoch} complete | Loss: {avg:.4f}"
            + (f" | Val: {_val_loss_val:.4f}" if _val_loss_val else ""),
        )

        if accelerator.is_main_process and (epoch + 1) % args.save_every == 0:
            ckpt_dir = os.path.join(args.output, f"checkpoint-epoch-{epoch}")
            save_checkpoint(
                accelerator,
                model,
                config,
                ckpt_dir,
                args.speaker,
                args.model,
                is_lora=not args.full_sft,
            )
            accelerator.print(f"Saved: {ckpt_dir}")

    return avg, _val_loss_val


def train():
    global target_speaker_embedding

    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-TTS")
    parser.add_argument("--train", required=True, help="Training JSONL (with audio_codes)")
    parser.add_argument("--val", default=None, help="Validation JSONL")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output", default="training/output")
    parser.add_argument("--speaker", default="hrag")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")

    # Method
    parser.add_argument(
        "--full-sft",
        action="store_true",
        help="Full SFT instead of LoRA (more VRAM, slower, potentially higher quality)",
    )

    # LoRA params
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-targets",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )

    # Training
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: 2e-6 for LoRA, 1e-7 for SFT)",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument(
        "--attn",
        default="sdpa",
        help="Attention implementation (sdpa for RTX 5090, flash_attention_2 otherwise)",
    )
    parser.add_argument("--save-every", type=int, default=2)
    parser.add_argument(
        "--status-file",
        default=None,
        help="Write training status JSON to this file (for web UI monitoring)",
    )
    args = parser.parse_args()

    # Default LR depends on method
    if args.lr is None:
        args.lr = 1e-7 if args.full_sft else 2e-6

    is_lora = not args.full_sft
    method = "Full SFT" if args.full_sft else "LoRA"

    import time as _time

    _train_start = _time.time()

    def write_status(status, **kwargs):
        if not args.status_file:
            return
        data = {
            "status": status,
            "method": method,
            "total_epochs": args.epochs,
            "total_samples": 0,
            "elapsed_s": round(_time.time() - _train_start, 1),
            **kwargs,
        }
        try:
            with open(args.status_file, "w") as f:
                json.dump(data, f)
        except Exception:
            pass

    accelerator = Accelerator(
        gradient_accumulation_steps=args.grad_accum,
        mixed_precision="bf16",
    )

    accelerator.print(f"Method: {method}")
    accelerator.print(f"Loading {args.model}...")

    qwen3tts, config, model = _setup_model(args, accelerator, is_lora)

    # Data
    train_data, train_dl, val_dl = _load_data(args, qwen3tts, config)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    prepared = [model, optimizer, train_dl]
    if val_dl:
        prepared.append(val_dl)
    prepared = accelerator.prepare(*prepared)
    if val_dl:
        model, optimizer, train_dl, val_dl = prepared
    else:
        model, optimizer, train_dl = prepared

    total_steps_per_epoch = len(train_dl)

    avg, _val_loss_val = _run_training(
        args, accelerator, model, optimizer, train_dl, val_dl, config, write_status, train_data
    )

    write_status(
        "complete",
        epoch=args.epochs - 1,
        step=0,
        loss=round(avg, 4),
        val_loss=round(_val_loss_val, 4) if _val_loss_val else None,
        total_samples=len(train_data),
        total_steps_per_epoch=total_steps_per_epoch,
        progress_pct=100.0,
        message="Training complete",
        checkpoint=os.path.join(args.output, f"checkpoint-epoch-{args.epochs - 1}"),
    )
    accelerator.print("Training complete.")
    accelerator.print("\nNext step: python training/infer.py \\")
    accelerator.print(
        f"  --checkpoint {args.output}/checkpoint-epoch-{args.epochs - 1} "
        f"--speaker {args.speaker} --text 'Hello world'"
    )


if __name__ == "__main__":
    train()
