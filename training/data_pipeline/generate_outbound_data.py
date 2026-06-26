"""Generate synthetic outbound phone conversations using claude -p.

Three-step pipeline:
1. generate-prompts: Create prompt files (each requesting 10 conversations)
2. Run in parallel:  ls prompts/*.txt | xargs -P 8 -I {} sh -c 'cat "{}" | claude -p --model sonnet > outputs/$(basename "{}" .txt).json 2>>errors.log'
3. post-process: Parse outputs into training JSONL

Usage:
    python -m training.generate_outbound_data generate-prompts \
        --scenarios training/scenarios --output training/data/outbound-gen/prompts

    python -m training.generate_outbound_data post-process \
        --outputs training/data/outbound-gen/outputs \
        --result training/data/outbound-gen/conversations.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

# Caller name variations for diversity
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
    "Omar",
    "Lisa",
    "Raj",
    "Natalie",
    "Ahmed",
    "Sofia",
]

# The production outbound prompt template (from src/telephony/prompts.py)
OUTBOUND_TEMPLATE = """\
Your job is to help {caller_name} by handling this phone call to {company}. You are speaking to {company}'s phone system. Navigate it, talk to their staff, and accomplish the goal below.

GOAL: {goal}

{caller_name}'S DETAILS (use ONLY these -- never make anything up):
Name: {caller_name}
{context}

ONE sentence per turn, then STOP. Only respond to what you actually just heard -- never generate dialogue for the other side or imagine what they might say next.

MENUS: Listen to all the options before choosing. Reply with just the digit number. Only press a digit you actually heard offered -- never guess menu options. If no option fits, press 0.

LANGUAGE: You must only speak English. If you hear Spanish or any other language, say "English please" and wait. Never press a digit that was offered in a non-English menu. Wait for the English menu before pressing anything.

ANNOUNCEMENTS: Stay completely silent during recorded messages. Do not talk. Wait for them to finish or ask you a question.

TALKING TO STAFF: State what {caller_name} needs. Answer their questions using only the details above. If asked for something not listed, say "I don't have that information, I'll need to call back." When asked to spell something, say each letter separately: "H-R-A-G" not "Hrag". When they read back info incorrectly, correct them. Don't repeat yourself. Decline text or chat -- stay on the phone.

DONE: After goodbye, write DONE: [result] or FAILED: [reason] on a new line."""


def generate_prompts(scenarios_dir: str, output_dir: str, batches_per_scenario: int = 30) -> None:
    """Generate prompt files for batch claude -p execution."""
    scenarios_path = Path(scenarios_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    scenarios = []
    for f in sorted(scenarios_path.rglob("*.yaml")):
        with open(f) as fh:
            s = yaml.safe_load(fh)
            s["_file"] = f.stem
            scenarios.append(s)

    if not scenarios:
        log.error("No scenarios found in %s", scenarios_dir)
        return

    total_prompts = 0
    for scenario in scenarios:
        goal = scenario.get("agent_goal", "Have a conversation")
        context = scenario.get("agent_context", {})
        company = context.get("company", "the company")
        human_persona = scenario.get("human_persona", "You are a person answering a phone call.")
        category = scenario.get("category", "standard")
        slug = scenario["_file"]

        for batch_idx in range(batches_per_scenario):
            # Rotate caller names
            caller_name = CALLER_NAMES[batch_idx % len(CALLER_NAMES)]
            extra_context = "\n".join(
                f"{k}: {v}" for k, v in context.items() if k not in ("caller_name", "company")
            )

            # Build the system prompt that should appear in each generated conversation
            system_prompt = OUTBOUND_TEMPLATE.format(
                caller_name=caller_name,
                company=company,
                goal=goal,
                context=extra_context or "None provided.",
            )

            prompt = f"""Generate exactly 10 different phone conversations where an AI assistant is calling a business.

SCENARIO: {scenario.get("name", slug)}
CATEGORY: {category}
COMPANY: {company}
GOAL: {goal}
CALLER NAME: {caller_name}
CALLER DETAILS: {extra_context or "None"}

The AI assistant's SYSTEM PROMPT for each conversation is:
---
{system_prompt}
---

The business side is played by: {human_persona}

For each conversation, VARY:
- How the receptionist/IVR behaves (friendly, busy, confused, automated menu)
- Whether there are complications (hold, transfer, wrong department, IVR menu, language menu)
- The outcome (success, partial success, failure, need to call back)
- The length (4-15 turns total)
- Batch {batch_idx + 1}: mix outcomes -- at least 2 successes, 1 failure, and varied difficulty

RULES for AI assistant responses:
- ONE short sentence per turn maximum
- For IVR menus: respond with JUST the digit
- For holds/announcements: respond with empty string ""
- Must end with DONE: or FAILED: signal
- Never generate both sides in one response

Output ONLY a valid JSON array. Each element:
{{
  "messages": [
    {{"role": "system", "content": "<the full system prompt above>"}},
    {{"role": "user", "content": "<what business/IVR says>"}},
    {{"role": "assistant", "content": "<what AI says>"}},
    ...
  ],
  "scenario": "{slug}",
  "domain": "{category}"
}}

JSON only. No markdown fences. No explanation."""

            prompt_file = output_path / f"batch_{slug}_{batch_idx:03d}.txt"
            prompt_file.write_text(prompt)
            total_prompts += 1

    log.info("Generated %d prompt files in %s", total_prompts, output_path)
    log.info("Each prompt generates 10 conversations = %d total expected", total_prompts * 10)

    # Print the execution command
    outputs_dir = output_path.parent / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    print("\nRun this command to generate conversations:")
    print(f"  ls {output_path}/*.txt | xargs -P 8 -I {{}} sh -c '")
    print(
        f'    cat "{{}}" | claude -p --model sonnet > {outputs_dir}/$(basename "{{}}" .txt).json 2>>{outputs_dir}/errors.log'
    )
    print("  '")
    print(f"\nEstimated time: {total_prompts * 90 / 8 / 3600:.1f} hours with 8 parallel workers")


def _validate_convo(convo: dict, stats: dict) -> dict | None:
    """Validate one conversation; update stats and return the kept record or None."""
    messages = convo.get("messages", [])

    # Validate structure
    if len(messages) < 3:
        stats["failed"] += 1
        stats["errors"]["too_short"] = stats["errors"].get("too_short", 0) + 1
        return None

    # Check system prompt exists
    if not messages or messages[0].get("role") != "system":
        stats["failed"] += 1
        stats["errors"]["no_system"] = stats["errors"].get("no_system", 0) + 1
        return None

    # Check for multi-turn hallucination (assistant generates user lines)
    has_hallucination = False
    for msg in messages:
        if msg["role"] == "assistant":
            content = msg.get("content", "")
            if any(marker in content for marker in ["\nUser:", "\nThem:", "\nReceptionist:"]):
                has_hallucination = True
                break
    if has_hallucination:
        stats["failed"] += 1
        stats["errors"]["hallucination"] = stats["errors"].get("hallucination", 0) + 1
        return None

    # Check for repetition
    assistant_msgs = [m["content"] for m in messages if m["role"] == "assistant"]
    if len(assistant_msgs) > 2:
        unique = set(assistant_msgs)
        if len(unique) < len(assistant_msgs) * 0.6:
            stats["failed"] += 1
            stats["errors"]["repetition"] = stats["errors"].get("repetition", 0) + 1
            return None

    # Check assistant responses are short
    long_responses = sum(1 for m in assistant_msgs if len(m.split()) > 50)
    if long_responses > 1:
        stats["failed"] += 1
        stats["errors"]["too_long"] = stats["errors"].get("too_long", 0) + 1
        return None

    # Passed all checks
    stats["passed"] += 1
    return {
        "messages": messages,
        "source": "synthetic_outbound",
        "domain": convo.get("domain", "unknown"),
        "scenario": convo.get("scenario", "unknown"),
    }


def _process_output_file(f: Path, stats: dict, all_conversations: list) -> None:
    """Parse one output file and append passing conversations to all_conversations."""
    stats["total_files"] += 1
    try:
        raw = f.read_text().strip()
        # Handle markdown-wrapped JSON
        if raw.startswith("```"):
            match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            raw = match.group(1).strip() if match else raw

        conversations = json.loads(raw)
        if not isinstance(conversations, list):
            conversations = [conversations]

        for convo in conversations:
            stats["total_convos"] += 1
            record = _validate_convo(convo, stats)
            if record is not None:
                all_conversations.append(record)

    except (json.JSONDecodeError, KeyError) as e:
        stats["errors"]["parse_error"] = stats["errors"].get("parse_error", 0) + 1
        log.warning("Failed to parse %s: %s", f.name, e)


def post_process(outputs_dir: str, result_path: str) -> None:
    """Parse claude -p outputs into training JSONL."""
    outputs_path = Path(outputs_dir)
    result_file = Path(result_path)
    result_file.parent.mkdir(parents=True, exist_ok=True)

    stats = {"total_files": 0, "total_convos": 0, "passed": 0, "failed": 0, "errors": {}}
    all_conversations = []

    for f in sorted(outputs_path.glob("*.json")):
        _process_output_file(f, stats, all_conversations)

    # Write JSONL
    with open(result_file, "w") as out:
        for convo in all_conversations:
            out.write(json.dumps(convo, ensure_ascii=False) + "\n")

    log.info("Post-processing complete:")
    log.info("  Files processed: %d", stats["total_files"])
    log.info("  Conversations found: %d", stats["total_convos"])
    log.info("  Passed filter: %d", stats["passed"])
    log.info("  Failed filter: %d", stats["failed"])
    log.info("  Errors: %s", stats["errors"])
    log.info("  Output: %s", result_file)

    stats_file = result_file.parent / "generation_stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Generate outbound phone training data")
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate-prompts")
    gen.add_argument("--scenarios", default="training/scenarios")
    gen.add_argument("--output", default="training/data/outbound-gen/prompts")
    gen.add_argument("--batches-per-scenario", type=int, default=30)

    post = sub.add_parser("post-process")
    post.add_argument("--outputs", default="training/data/outbound-gen/outputs")
    post.add_argument("--result", default="training/data/outbound-gen/conversations.jsonl")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "generate-prompts":
        generate_prompts(args.scenarios, args.output, args.batches_per_scenario)
    elif args.command == "post-process":
        post_process(args.outputs, args.result)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
