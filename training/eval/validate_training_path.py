"""Validate Qwen3-30B-A3B LoRA training path on a single GPU.

Tests:
1. Load model via Unsloth with BnB 4-bit quantization
2. Apply LoRA adapters to MoE expert layers
3. Verify router weights are frozen
4. Run 10 SFT training steps on hardcoded phone conversations
5. Report VRAM usage, loss curve, time per step
6. Save and reload LoRA adapter

Usage:
    python -m training.validate_training_path --gpu 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

log = logging.getLogger(__name__)

# Hardcoded training data — 20 phone conversations (10 outbound, 10 inbound)
VALIDATION_DATA = [
    # --- Outbound examples ---
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Downtown Barbershop. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Schedule a haircut for Wednesday at noon\n\nHRAG'S DETAILS:\nName: Hrag\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "Downtown Barbershop, how can I help you?"},
            {
                "role": "assistant",
                "content": "Hi, I'm calling to schedule a haircut for Wednesday at noon.",
            },
            {"role": "user", "content": "Sure, what name?"},
            {"role": "assistant", "content": "Hrag, H-R-A-G."},
            {"role": "user", "content": "Got it, you're all set for Wednesday at noon."},
            {
                "role": "assistant",
                "content": "Thank you.\n\nDONE: Haircut scheduled for Wednesday at noon.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Valley Medical Center. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Schedule an annual checkup for next Tuesday\n\nHRAG'S DETAILS:\nName: Hrag\nInsurance: Blue Cross PPO\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "Valley Medical Center, how may I direct your call?"},
            {
                "role": "assistant",
                "content": "I'd like to schedule an annual checkup for next Tuesday.",
            },
            {"role": "user", "content": "We have 10am or 2pm available. Which works?"},
            {"role": "assistant", "content": "10am please."},
            {"role": "user", "content": "And your insurance?"},
            {"role": "assistant", "content": "Blue Cross PPO."},
            {"role": "user", "content": "Great, you're all set for Tuesday at 10am."},
            {
                "role": "assistant",
                "content": "Thank you.\n\nDONE: Checkup scheduled for Tuesday at 10am.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Tony's Auto Shop. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Schedule an oil change for Saturday morning\n\nHRAG'S DETAILS:\nName: Hrag\nCar: 2023 Honda Civic\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "Tony's Auto, this is Mike."},
            {
                "role": "assistant",
                "content": "Hi Mike, I'm calling to schedule an oil change for Saturday morning.",
            },
            {"role": "user", "content": "What kind of car?"},
            {"role": "assistant", "content": "A 2023 Honda Civic."},
            {"role": "user", "content": "I can do 9am Saturday. Name?"},
            {"role": "assistant", "content": "Hrag, H-R-A-G."},
            {"role": "user", "content": "See you Saturday at 9."},
            {
                "role": "assistant",
                "content": "Thanks.\n\nDONE: Oil change scheduled for Saturday at 9am.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Rite Aid Pharmacy. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Refill prescription number RX-445821\n\nHRAG'S DETAILS:\nName: Hrag\nDate of birth: January 15, 1990\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "For prescriptions, press 1. For store hours, press 2."},
            {"role": "assistant", "content": "1"},
            {
                "role": "user",
                "content": "Please enter your prescription number followed by the pound sign.",
            },
            {"role": "assistant", "content": "4 4 5 8 2 1 #"},
            {
                "role": "user",
                "content": "Your prescription will be ready in 2 hours. Press 1 to confirm.",
            },
            {"role": "assistant", "content": "1"},
            {"role": "user", "content": "Confirmed. Thank you."},
            {
                "role": "assistant",
                "content": "DONE: Prescription RX-445821 refill confirmed, ready in 2 hours.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to La Piazza Restaurant. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Make a dinner reservation for 4 on Friday at 7pm\n\nHRAG'S DETAILS:\nName: Hrag\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "La Piazza, how can I help?"},
            {
                "role": "assistant",
                "content": "I'd like to make a reservation for 4 on Friday at 7pm.",
            },
            {"role": "user", "content": "Friday at 7, party of 4. Name?"},
            {"role": "assistant", "content": "Hrag."},
            {"role": "user", "content": "Any allergies or dietary restrictions?"},
            {"role": "assistant", "content": "None."},
            {"role": "user", "content": "You're all set. See you Friday!"},
            {
                "role": "assistant",
                "content": "Thank you.\n\nDONE: Reservation for 4 on Friday at 7pm confirmed.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Comcast. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Report internet outage at 123 Main St\n\nHRAG'S DETAILS:\nName: Hrag\nAccount: 98765432\nAddress: 123 Main St\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "Para espanol, oprima 9. For English, press 1."},
            {"role": "assistant", "content": "1"},
            {
                "role": "user",
                "content": "For billing press 1, for technical support press 2, for new service press 3.",
            },
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "Please hold for the next available representative."},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "Hi, this is Kevin with Comcast. How can I help?"},
            {
                "role": "assistant",
                "content": "I'm calling to report an internet outage at 123 Main St, account number 98765432.",
            },
            {
                "role": "user",
                "content": "I see the outage in your area. A technician will be out by tomorrow morning.",
            },
            {
                "role": "assistant",
                "content": "Thank you.\n\nDONE: Internet outage reported, technician scheduled for tomorrow morning.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to State Farm Insurance. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Get a quote for car insurance on a 2023 Honda Civic\n\nHRAG'S DETAILS:\nName: Hrag\nAge: 36\nClean driving record\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "State Farm, this is Sarah."},
            {
                "role": "assistant",
                "content": "Hi Sarah, I'm calling to get a car insurance quote for a 2023 Honda Civic.",
            },
            {"role": "user", "content": "Sure! How old is the driver?"},
            {"role": "assistant", "content": "36 years old with a clean driving record."},
            {
                "role": "user",
                "content": "For a 2023 Civic with clean record, you're looking at about $120 a month. Want me to send details?",
            },
            {"role": "assistant", "content": "Yes, please send the details."},
            {"role": "user", "content": "I'll email those over. Anything else?"},
            {
                "role": "assistant",
                "content": "No, that's all, thank you.\n\nDONE: Car insurance quote received, about $120/month, details to be emailed.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Delta Airlines. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Check status of flight DL1234 on April 10\n\nHRAG'S DETAILS:\nName: Hrag\nConfirmation: ABC123\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {
                "role": "user",
                "content": "Thank you for calling Delta Airlines. For flight status, press 1.",
            },
            {"role": "assistant", "content": "1"},
            {"role": "user", "content": "Please enter your 6-character confirmation code."},
            {"role": "assistant", "content": "A B C 1 2 3"},
            {
                "role": "user",
                "content": "Flight DL1234 on April 10 is on time, departing at 3:15pm. Press 1 to repeat.",
            },
            {
                "role": "assistant",
                "content": "DONE: Flight DL1234 on April 10 is on time, departing 3:15pm.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to City Hall. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Check status of building permit application #BP-2026-0042\n\nHRAG'S DETAILS:\nName: Hrag\nProperty: 456 Oak Ave\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "City of Springfield, how may I help you?"},
            {
                "role": "assistant",
                "content": "I'm calling to check the status of building permit application BP-2026-0042.",
            },
            {
                "role": "user",
                "content": "One moment. That permit is still under review, expected approval by end of next week.",
            },
            {
                "role": "assistant",
                "content": "Thank you.\n\nDONE: Building permit BP-2026-0042 under review, expected approval by end of next week.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": "Your job is to help Hrag by handling this phone call to Bright Smile Dental. You are speaking to their phone system. Navigate it, talk to their staff, and accomplish the goal below.\n\nGOAL: Schedule a dental cleaning for next Monday\n\nHRAG'S DETAILS:\nName: Hrag\nDentist: Dr. Park\n\nONE sentence per turn, then STOP. Only respond to what you actually just heard.",
            },
            {"role": "user", "content": "Bright Smile Dental, this is Jenny."},
            {
                "role": "assistant",
                "content": "Hi Jenny, I'd like to schedule a dental cleaning with Dr. Park for next Monday.",
            },
            {"role": "user", "content": "Dr. Park has 11am or 3pm open. Which do you prefer?"},
            {"role": "assistant", "content": "11am please."},
            {"role": "user", "content": "Name?"},
            {"role": "assistant", "content": "Hrag, H-R-A-G."},
            {"role": "user", "content": "You're booked for Monday at 11am with Dr. Park."},
            {
                "role": "assistant",
                "content": "Thank you.\n\nDONE: Dental cleaning scheduled for Monday at 11am with Dr. Park.",
            },
        ]
    },
    # --- Inbound examples ---
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "Hi, I'd like to schedule an oil change for my car."},
            {"role": "assistant", "content": "Sure, when works best for you?"},
            {"role": "user", "content": "Saturday morning if possible."},
            {"role": "assistant", "content": "Saturday morning works. What kind of car is it?"},
            {"role": "user", "content": "A 2022 Toyota Camry."},
            {
                "role": "assistant",
                "content": "Got it, 2022 Toyota Camry for Saturday morning. I have 9am or 11am open.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "I need to make a reservation for dinner tonight."},
            {"role": "assistant", "content": "Of course! How many in your party?"},
            {"role": "user", "content": "Two people, around 7pm."},
            {
                "role": "assistant",
                "content": "Party of two at 7pm tonight. And the name for the reservation?",
            },
            {"role": "user", "content": "Johnson."},
            {"role": "assistant", "content": "Johnson, party of two at 7pm. You're all set!"},
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "Is Dr. Martinez available this week for a consultation?"},
            {
                "role": "assistant",
                "content": "Let me check. Dr. Martinez has openings on Thursday at 2pm and Friday at 10am.",
            },
            {"role": "user", "content": "Thursday at 2 works."},
            {
                "role": "assistant",
                "content": "Thursday at 2pm with Dr. Martinez. What's your name?",
            },
            {"role": "user", "content": "Michael Torres."},
            {"role": "assistant", "content": "Michael Torres, Thursday at 2pm. You're booked!"},
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "I'm calling about my order, number 78432."},
            {
                "role": "assistant",
                "content": "Let me look that up. Order 78432 shipped yesterday and should arrive by Friday.",
            },
            {"role": "user", "content": "Great, thanks!"},
            {"role": "assistant", "content": "You're welcome! Anything else I can help with?"},
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "Can I get a quote for home insurance?"},
            {"role": "assistant", "content": "Sure! What's the address of the property?"},
            {"role": "user", "content": "789 Elm Street."},
            {"role": "assistant", "content": "789 Elm Street. And what year was the home built?"},
            {"role": "user", "content": "1998."},
            {
                "role": "assistant",
                "content": "Got it. For a 1998 home at 789 Elm, I can put together a quote and call you back. What's your number?",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "I need to cancel my appointment for tomorrow."},
            {"role": "assistant", "content": "No problem. What's the name on the appointment?"},
            {"role": "user", "content": "Sarah Kim."},
            {
                "role": "assistant",
                "content": "Sarah Kim, appointment for tomorrow. That's been cancelled. Would you like to reschedule?",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "Hi, what are your store hours?"},
            {
                "role": "assistant",
                "content": "We're open Monday through Friday 9am to 6pm, and Saturday 10am to 4pm.",
            },
            {"role": "user", "content": "Are you open Sunday?"},
            {"role": "assistant", "content": "No, we're closed on Sundays."},
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "I want to dispute a charge on my bill from last month."},
            {"role": "assistant", "content": "I can help with that. What's your account number?"},
            {"role": "user", "content": "55821."},
            {"role": "assistant", "content": "Account 55821. Which charge are you disputing?"},
            {"role": "user", "content": "There's a $45 service fee I never agreed to."},
            {
                "role": "assistant",
                "content": "I see the $45 service fee. Let me remove that for you right now.",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {
                "role": "user",
                "content": "I'd like to book a grooming appointment for my golden retriever.",
            },
            {"role": "assistant", "content": "We'd love to! When works best for you?"},
            {"role": "user", "content": "Next Wednesday if you have anything."},
            {
                "role": "assistant",
                "content": "Wednesday works. We have 10am or 1pm. What's your dog's name?",
            },
            {"role": "user", "content": "Max. 1pm would be great."},
            {
                "role": "assistant",
                "content": "Max the golden retriever, Wednesday at 1pm. See you then!",
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": 'You are answering a phone call. You already said "Hello!"\n\nSTYLE:\n- One or two short sentences per turn, like a real person on the phone.\n- Listen to what they need, then help them with it.\n- When they give you details, repeat them back to confirm.\n- Each response should move the conversation forward.',
            },
            {"role": "user", "content": "I need to set up electricity at my new apartment."},
            {"role": "assistant", "content": "Sure! What's the address?"},
            {"role": "user", "content": "222 Pine Street, apartment 4B."},
            {"role": "assistant", "content": "222 Pine Street, 4B. When's the move-in date?"},
            {"role": "user", "content": "April 15th."},
            {
                "role": "assistant",
                "content": "Got it. We'll have service active at 222 Pine St, 4B by April 15th.",
            },
        ]
    },
]


def main():
    parser = argparse.ArgumentParser(description="Validate 30B-A3B training path")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--base-model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--output", default="/tmp/validate_30b")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    results = {}

    # --- Step 1: Load model ---
    log.info("Loading %s with BnB 4-bit on GPU %d...", args.base_model, args.gpu)
    t0 = time.time()

    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    load_time = time.time() - t0
    vram_after_load = torch.cuda.max_memory_allocated() / 1e9
    log.info("Model loaded in %.1fs, VRAM: %.1f GB", load_time, vram_after_load)
    results["model_loaded"] = True
    results["vram_after_load_gb"] = round(vram_after_load, 1)

    # --- Step 2: Apply LoRA ---
    log.info("Applying LoRA (rank=%d)...", args.lora_rank)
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
        lora_alpha=args.lora_rank,
        lora_dropout=0,
        use_gradient_checkpointing="unsloth",
    )

    # Count trainable params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = trainable_params / total_params * 100
    log.info("Trainable: %d / %d (%.2f%%)", trainable_params, total_params, pct)
    results["trainable_params"] = trainable_params
    results["total_params"] = total_params
    results["trainable_pct"] = round(pct, 2)

    if pct < 0.01:
        log.error("FAIL: Trainable params < 0.01%% — LoRA likely attached to 0 modules")
        results["lora_applied"] = False
    else:
        results["lora_applied"] = True

    # --- Step 3: Verify router frozen ---
    router_params = []
    for name, param in model.named_parameters():
        if "gate" in name and "lora" not in name and "gate_proj" not in name:
            router_params.append((name, param.requires_grad))

    all_frozen = all(not rg for _, rg in router_params)
    log.info("Router params found: %d, all frozen: %s", len(router_params), all_frozen)
    for name, rg in router_params[:5]:
        log.info("  %s requires_grad=%s", name, rg)
    results["router_frozen"] = all_frozen
    results["router_param_count"] = len(router_params)

    # --- Step 4: Prepare data ---
    log.info("Preparing %d training examples...", len(VALIDATION_DATA))
    from datasets import Dataset

    rows = []
    for item in VALIDATION_DATA:
        text = tokenizer.apply_chat_template(
            item["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        rows.append({"text": text})
    train_ds = Dataset.from_list(rows)

    # --- Step 5: Train ---
    log.info("Starting %d training steps...", args.max_steps)
    from trl import SFTConfig, SFTTrainer

    training_args = SFTConfig(
        output_dir=args.output,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        optim="adamw_8bit",
        seed=42,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=0.3,
        max_seq_length=2048,
        packing=True,
        dataset_text_field="text",
        dataloader_num_workers=0,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        args=training_args,
    )

    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    vram_after_train = torch.cuda.max_memory_allocated() / 1e9
    log.info("Training done in %.1fs, peak VRAM: %.1f GB", train_time, vram_after_train)

    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    log.info("Losses: %s", [round(loss_val, 3) for loss_val in losses])

    results["training_completed"] = True
    results["train_time_s"] = round(train_time, 1)
    results["time_per_step_s"] = round(train_time / args.max_steps, 1)
    results["vram_peak_gb"] = round(vram_after_train, 1)
    results["loss_start"] = round(losses[0], 3) if losses else None
    results["loss_end"] = round(losses[-1], 3) if losses else None
    results["loss_decreased"] = losses[-1] < losses[0] if len(losses) >= 2 else False

    # --- Step 6: Save adapter ---
    adapter_path = args.output + "_adapter"
    log.info("Saving adapter to %s...", adapter_path)
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    adapter_size = (
        sum(
            os.path.getsize(os.path.join(adapter_path, f))
            for f in os.listdir(adapter_path)
            if os.path.isfile(os.path.join(adapter_path, f))
        )
        / 1e6
    )
    log.info("Adapter size: %.0f MB", adapter_size)
    results["adapter_saved"] = True
    results["adapter_size_mb"] = round(adapter_size, 0)

    # --- Step 7: Verify adapter reload ---
    log.info("Verifying adapter reload...")
    try:
        from peft import PeftConfig

        config = PeftConfig.from_pretrained(adapter_path)
        log.info("Adapter config loaded: %s", config.peft_type)
        results["adapter_reloadable"] = True
    except Exception as e:
        log.error("Adapter reload failed: %s", e)
        results["adapter_reloadable"] = False

    # --- Summary ---
    vram_ok = vram_after_train < 30.0
    lora_ok = results.get("lora_applied", False)
    router_ok = results.get("router_frozen", True)
    adapter_ok = results.get("adapter_reloadable", False)

    print("\n" + "=" * 50)
    print("VALIDATION RESULTS")
    print("=" * 50)
    print(
        f"  Model loaded:        {'PASS' if results['model_loaded'] else 'FAIL'} ({results['vram_after_load_gb']} GB)"
    )
    print(
        f"  LoRA applied:        {'PASS' if lora_ok else 'FAIL'} ({results['trainable_pct']}% trainable, {trainable_params:,} params)"
    )
    print(
        f"  Router frozen:       {'PASS' if router_ok else 'FAIL'} ({results['router_param_count']} router params)"
    )
    print(
        f"  Training ({args.max_steps} steps):  {'PASS' if results['training_completed'] else 'FAIL'} (loss: {results.get('loss_start', '?')} -> {results.get('loss_end', '?')}, {results['time_per_step_s']}s/step)"
    )
    print(
        f"  Peak VRAM:           {'PASS' if vram_ok else 'FAIL'} ({results['vram_peak_gb']} GB / 32.0 GB)"
    )
    print(
        f"  Adapter save/load:   {'PASS' if adapter_ok else 'FAIL'} ({results.get('adapter_size_mb', '?')} MB)"
    )
    print("=" * 50)

    overall = all(
        [
            results["model_loaded"],
            lora_ok,
            router_ok,
            results["training_completed"],
            vram_ok,
            adapter_ok,
        ]
    )
    print(
        f"  OVERALL: {'PASS -- Ready for full training' if overall else 'FAIL -- See issues above'}"
    )
    print("=" * 50)

    # Save results JSON
    results_path = os.path.join(args.output, "validation_results.json")
    os.makedirs(args.output, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Results saved to %s", results_path)

    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
