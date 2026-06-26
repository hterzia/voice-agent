"""Build dual-role training dataset by splitting and inverting conversations.

Takes the v3 dataset, splits it in half:
- Half A: stays inbound (model = business answering calls)
- Half B: inverted to outbound (model = AI caller making calls)

Each conversation is used exactly ONCE — no contamination.

Pipeline:
1. split         — Split v3 into inbound half + outbound half
2. extract-goals — Run 30B goal extraction on outbound half only (needs GPU)
3. invert        — Apply extracted goals to build outbound training examples
4. merge         — Combine inbound + outbound into final dataset

Usage:
    python -m training.build_dual_role_dataset split
    python -m training.build_dual_role_dataset extract-goals  # needs vLLM running
    python -m training.build_dual_role_dataset invert
    python -m training.build_dual_role_dataset merge
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

log = logging.getLogger(__name__)

V3_TRAIN = "training/data/converted_v3/train.jsonl"
V3_VAL = "training/data/converted_v3/val.jsonl"
WORK_DIR = Path("training/data/dual_role")

# Production-matching inbound prompt
INBOUND_STYLE = (
    "\n\nSTYLE:\n"
    "- One or two short sentences per turn, like a real person on the phone.\n"
    "- Listen to what they need, then help them with it.\n"
    "- When they give you details, repeat them back to confirm.\n"
    "- Each response should move the conversation forward."
)

# Production outbound template (from src/telephony/prompts.py)
OUTBOUND_TEMPLATE = """\
Your job is to help {caller_name} by handling this phone call to {company}. \
You are speaking to {company}'s phone system. Navigate it, talk to their staff, \
and accomplish the goal below.

GOAL: {goal}

{caller_name}'S DETAILS (use ONLY these — never make anything up):
Name: {caller_name}
{details}

ONE sentence per turn, then STOP. Only respond to what you actually just heard — \
never generate dialogue for the other side or imagine what they might say next.

MENUS: Listen to all the options before choosing. Reply with just the digit number.

LANGUAGE: You must only speak English. If you hear another language, say \
"English please" and wait.

ANNOUNCEMENTS: Stay completely silent during recorded messages.

TALKING TO STAFF: State what {caller_name} needs. Answer their questions using \
only the details above. When asked to spell something, say each letter separately.

DONE: After goodbye, write DONE: [result] or FAILED: [reason] on a new line."""

CALLER_NAMES = [
    "Hrag",
    "Sarah",
    "Mike",
    "Priya",
    "Carlos",
    "Wei",
    "Fatima",
    "James",
    "Aisha",
    "Tom",
    "Maria",
    "David",
    "Yuki",
    "Elena",
]

DOMAIN_TO_COMPANY = {
    "airline": "the airline",
    "restaurant": "the restaurant",
    "hotel": "the hotel",
    "flight": "the airline",
    "taxi": "the taxi company",
    "train": "the train station",
    "attraction": "the venue",
    "customer_service": "the company",
    "negotiation": "the seller",
    "movie_tickets": "the movie theater",
    "food_ordering": "the restaurant",
    "coffee_ordering": "the coffee shop",
    "auto_repair": "the auto shop",
    "rideshare": "the ride service",
    "music": "the music service",
    "sports": "the ticket office",
    "banking": "the bank",
    "telecom": "the telecom provider",
    "travel": "the travel agency",
    "scheduling": "the office",
    "navigation": "the service",
    "weather": "the weather service",
    "general": "the company",
}


def is_swappable(msgs: list[dict]) -> bool:
    """Check if a conversation can be cleanly inverted to outbound."""
    user_msgs = [m for m in msgs if m["role"] == "user"]
    asst_msgs = [m for m in msgs if m["role"] == "assistant"]
    if len(user_msgs) < 3 or len(asst_msgs) < 2:
        return False
    # Check caller turns aren't too long (outbound AI should be terse)
    avg_words = sum(len(m["content"].split()) for m in user_msgs) / len(user_msgs)
    if avg_words > 25:
        return False
    # Check there's enough substance
    total_words = sum(len(m["content"].split()) for m in user_msgs)
    if total_words < 15:
        return False
    return True


def fix_inbound_prompt(domain: str, goal: str = "") -> str:
    """Replace old phone agent prompt with production-matching inbound prompt."""
    domain_label = domain.replace("_", " ") if domain else "general"
    prompt = f"You are answering a phone call about {domain_label}."
    if goal:
        prompt += f"\nThe caller needs: {goal}"
    return prompt + INBOUND_STYLE


def cmd_split(args):
    """Split v3 into inbound half and outbound-candidate half."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    with open(V3_TRAIN) as f:
        for line in f:
            all_rows.append(json.loads(line))

    # Separate into swappable and non-swappable
    swappable = []
    not_swappable = []
    for row in all_rows:
        msgs = row.get("messages", [])
        if is_swappable(msgs):
            swappable.append(row)
        else:
            not_swappable.append(row)

    log.info(
        "Total: %d, Swappable: %d, Not swappable: %d",
        len(all_rows),
        len(swappable),
        len(not_swappable),
    )

    # Shuffle and split swappable in half
    random.seed(42)
    random.shuffle(swappable)
    mid = len(swappable) // 2

    inbound_half = swappable[:mid] + not_swappable  # non-swappable always inbound
    outbound_half = swappable[mid:]

    # Write inbound half with fixed prompts
    with open(WORK_DIR / "inbound_raw.jsonl", "w") as f:
        for row in inbound_half:
            msgs = row["messages"]
            domain = row.get("domain", "general")
            if msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] = fix_inbound_prompt(domain)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Write outbound candidates (original format, before inversion)
    with open(WORK_DIR / "outbound_candidates.jsonl", "w") as f:
        for row in outbound_half:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    log.info(
        "Inbound half: %d conversations -> %s", len(inbound_half), WORK_DIR / "inbound_raw.jsonl"
    )
    log.info(
        "Outbound candidates: %d conversations -> %s",
        len(outbound_half),
        WORK_DIR / "outbound_candidates.jsonl",
    )

    # Also split val
    val_rows = []
    with open(V3_VAL) as f:
        for line in f:
            val_rows.append(json.loads(line))
    random.shuffle(val_rows)
    val_mid = len(val_rows) // 2
    with open(WORK_DIR / "val_inbound.jsonl", "w") as f:
        for row in val_rows[:val_mid]:
            msgs = row["messages"]
            domain = row.get("domain", "general")
            if msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] = fix_inbound_prompt(domain)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(WORK_DIR / "val_outbound_candidates.jsonl", "w") as f:
        for row in val_rows[val_mid:]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total": len(all_rows),
        "swappable": len(swappable),
        "not_swappable": len(not_swappable),
        "inbound_half": len(inbound_half),
        "outbound_candidates": len(outbound_half),
    }
    with open(WORK_DIR / "split_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Stats: %s", stats)


def cmd_invert(args):
    """Invert outbound candidates — structural role swap, placeholder goal.

    Goals get filled in by a separate extract-goals + update-goals step.
    """
    candidates = []
    with open(WORK_DIR / "outbound_candidates.jsonl") as f:
        for line in f:
            candidates.append(json.loads(line))

    inverted = []
    skipped = 0

    for idx, row in enumerate(candidates):
        msgs = row["messages"]
        domain = row.get("domain", "general")
        non_system = [m for m in msgs if m["role"] != "system"]

        if len(non_system) < 4:
            skipped += 1
            continue

        # Basic quality: skip if encoding artifacts
        full_text = " ".join(m.get("content", "") for m in non_system)
        if any(bad in full_text for bad in ["One've", "I'ize", "\x00", "\\u0000"]):
            skipped += 1
            continue

        caller_name = CALLER_NAMES[idx % len(CALLER_NAMES)]
        company = DOMAIN_TO_COMPANY.get(domain, "the company")

        # Placeholder system prompt — goal gets filled in later
        system_prompt = OUTBOUND_TEMPLATE.format(
            caller_name=caller_name,
            company=company,
            goal="[PENDING_GOAL_EXTRACTION]",
            details="None provided.",
        )

        # Swap roles
        new_msgs = [{"role": "system", "content": system_prompt}]
        for m in non_system:
            if m["role"] == "user":
                new_msgs.append({"role": "assistant", "content": m["content"]})
            elif m["role"] == "assistant":
                new_msgs.append({"role": "user", "content": m["content"]})

        # Append DONE to the last assistant message (not as a separate message)
        for m in reversed(new_msgs):
            if m["role"] == "assistant":
                m["content"] = m["content"].rstrip() + "\n\nDONE: [PENDING]"
                break

        inverted.append(
            {
                "messages": new_msgs,
                "source": row.get("source", "unknown") + "_inverted",
                "domain": domain,
                "_original_index": idx,
                "_caller_name": caller_name,
                "_company": company,
            }
        )

    with open(WORK_DIR / "outbound_inverted.jsonl", "w") as f:
        for row in inverted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    log.info("Inverted: %d, Skipped: %d", len(inverted), skipped)


def cmd_update_goals(args):
    """Update system prompts with extracted goals for both halves."""
    goals_file = WORK_DIR / "extracted_goals.jsonl"
    if not goals_file.exists():
        log.error("Run extract-goals first: %s not found", goals_file)
        return

    # Load goals keyed by per-file index
    # The extraction runs on both files concatenated, so outbound indices
    # are offset by the inbound file size. We need to convert to per-file indices.
    inbound_goals = {}
    outbound_goals = {}
    inbound_count = sum(1 for _ in open(WORK_DIR / "inbound_raw.jsonl"))

    with open(goals_file) as f:
        for line in f:
            r = json.loads(line)
            src = r.get("source_file", "")
            global_idx = r.get("index", -1)
            if "inbound" in src:
                inbound_goals[global_idx] = r
            elif "outbound" in src:
                # Convert global index to per-file index
                local_idx = global_idx - inbound_count
                outbound_goals[local_idx] = r

    log.info(
        "Loaded goals: %d inbound, %d outbound (offset: %d)",
        len(inbound_goals),
        len(outbound_goals),
        inbound_count,
    )

    # Update inbound: add goal hint to system prompt
    updated_in = 0
    in_file = WORK_DIR / "inbound_raw.jsonl"
    in_out = WORK_DIR / "inbound_with_goals.jsonl"
    with open(in_file) as fin, open(in_out, "w") as fout:
        for idx, line in enumerate(fin):
            row = json.loads(line)
            goal_data = inbound_goals.get(idx)
            if goal_data and goal_data.get("goal"):
                msgs = row["messages"]
                if msgs and msgs[0]["role"] == "system":
                    domain = row.get("domain", "general")
                    msgs[0]["content"] = fix_inbound_prompt(domain, goal=goal_data["goal"])
                    updated_in += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("Inbound: updated %d system prompts with goals", updated_in)

    # Update outbound: fill in GOAL and DONE
    updated_out = 0
    out_file = WORK_DIR / "outbound_inverted.jsonl"
    out_out = WORK_DIR / "outbound_with_goals.jsonl"
    with open(out_file) as fin, open(out_out, "w") as fout:
        for idx, line in enumerate(fin):
            row = json.loads(line)
            goal_data = outbound_goals.get(row.get("_original_index", idx))
            if goal_data and goal_data.get("goal"):
                msgs = row["messages"]
                caller_name = row.get("_caller_name", "Hrag")
                company = row.get("_company", "the company")

                # Build details
                details_raw = goal_data.get("caller_details", "")
                if isinstance(details_raw, dict):
                    details = "\n".join(f"{k}: {v}" for k, v in details_raw.items())
                else:
                    details = str(details_raw) if details_raw else "None provided."

                # Replace system prompt
                msgs[0]["content"] = OUTBOUND_TEMPLATE.format(
                    caller_name=caller_name,
                    company=company,
                    goal=goal_data["goal"],
                    details=details,
                )

                # Replace DONE placeholder (may be appended to last assistant msg)
                for m in reversed(msgs):
                    if m["role"] == "assistant" and "DONE: [PENDING]" in m["content"]:
                        m["content"] = m["content"].replace(
                            "DONE: [PENDING]", f"DONE: {goal_data['goal'][:80]}"
                        )
                        break

                updated_out += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    log.info("Outbound: updated %d system prompts with goals", updated_out)


def _passes_quality(row: dict) -> bool:
    """Basic quality filter for training data."""
    msgs = row.get("messages", [])
    non_system = [m for m in msgs if m["role"] != "system"]

    # Too short or too long
    if len(non_system) < 3 or len(non_system) > 50:
        return False

    # Consecutive same-role messages
    for i in range(1, len(non_system)):
        if non_system[i]["role"] == non_system[i - 1]["role"]:
            return False

    # Empty turns
    for m in non_system:
        if not m.get("content", "").strip():
            return False

    # Still has unfilled placeholder
    full = " ".join(m.get("content", "") for m in msgs)
    if "[PENDING_GOAL_EXTRACTION]" in full or "[PENDING]" in full:
        return False

    return True


def cmd_merge(args):
    """Merge inbound + outbound into final dataset with quality filter."""
    inbound_file = WORK_DIR / "inbound_with_goals.jsonl"
    outbound_file = WORK_DIR / "outbound_with_goals.jsonl"

    # Fall back to pre-goal versions
    if not inbound_file.exists():
        inbound_file = WORK_DIR / "inbound_raw.jsonl"
        log.info("Using pre-goal inbound: %s", inbound_file)
    if not outbound_file.exists():
        outbound_file = WORK_DIR / "outbound_inverted.jsonl"
        log.info("Using pre-goal outbound: %s", outbound_file)

    out_dir = Path("training/data/converted_v5")
    out_dir.mkdir(parents=True, exist_ok=True)

    inbound_count = 0
    outbound_count = 0

    filtered = 0
    with open(out_dir / "train.jsonl", "w") as out:
        for src_file, role in [(inbound_file, "inbound"), (outbound_file, "outbound")]:
            if not src_file.exists():
                log.warning("Missing: %s", src_file)
                continue
            with open(src_file) as f:
                for line in f:
                    row = json.loads(line)
                    if not _passes_quality(row):
                        filtered += 1
                        continue
                    out.write(line)
                    if role == "inbound":
                        inbound_count += 1
                    else:
                        outbound_count += 1

    log.info("Filtered out: %d conversations", filtered)

    # Merge val
    val_in = WORK_DIR / "val_inbound.jsonl"
    val_out = WORK_DIR / "val_outbound_inverted.jsonl"
    val_count = 0
    with open(out_dir / "val.jsonl", "w") as out:
        for vf in [val_in, val_out]:
            if vf.exists():
                with open(vf) as f:
                    for line in f:
                        out.write(line)
                        val_count += 1

    total = inbound_count + outbound_count
    stats = {
        "inbound": inbound_count,
        "outbound": outbound_count,
        "total": total,
        "val": val_count,
        "inbound_pct": round(inbound_count / total * 100, 1) if total else 0,
        "outbound_pct": round(outbound_count / total * 100, 1) if total else 0,
    }
    with open(out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info(
        "Final dataset: %d inbound (%.0f%%) + %d outbound (%.0f%%) = %d total",
        inbound_count,
        stats["inbound_pct"],
        outbound_count,
        stats["outbound_pct"],
        total,
    )
    log.info("Val: %d", val_count)
    log.info("Output: %s", out_dir)


def main():
    parser = argparse.ArgumentParser(description="Build dual-role training dataset")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("split", help="Split v3 into inbound + outbound candidates")
    sub.add_parser("invert", help="Invert outbound candidates (structural swap, placeholder goals)")
    sub.add_parser("update-goals", help="Fill in extracted goals for both halves")
    sub.add_parser("merge", help="Merge inbound + outbound into final dataset")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "split":
        cmd_split(args)
    elif args.command == "invert":
        cmd_invert(args)
    elif args.command == "update-goals":
        cmd_update_goals(args)
    elif args.command == "merge":
        cmd_merge(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
