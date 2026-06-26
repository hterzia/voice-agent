"""Curate training data using claude -p for quality scoring.

Token-efficient: sends only the goal + first 3 turns + turn count,
NOT the full conversation. Claude scores 50 conversations per call.

Usage:
    python -m training.curate_dataset generate-prompts \
        --inbound training/data/dual_role/inbound_raw.jsonl \
        --outbound training/data/dual_role/outbound_inverted.jsonl \
        --output training/data/dual_role/curation_prompts

    # Run: ls curation_prompts/*.txt | xargs -P 8 -I {} sh -c 'cat "{}" | claude -p --model haiku > curation_outputs/$(basename "{}" .txt).json'

    python -m training.curate_dataset apply \
        --inbound training/data/dual_role/inbound_raw.jsonl \
        --outbound training/data/dual_role/outbound_inverted.jsonl \
        --scores training/data/dual_role/curation_outputs \
        --top-k 30000
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

BATCH_SIZE = 50  # conversations per claude -p call


def summarize_conversation(row: dict, idx: int) -> dict:
    """Extract minimal info for scoring — token efficient."""
    msgs = row.get("messages", [])
    system = msgs[0]["content"][:150] if msgs and msgs[0]["role"] == "system" else ""
    # First 3 non-system turns only
    turns = []
    for m in msgs[1:4]:
        turns.append(f"{m['role']}: {m['content'][:60]}")
    turn_count = len([m for m in msgs if m["role"] != "system"])
    source = row.get("source", "?")
    return {
        "id": idx,
        "source": source,
        "system_preview": system,
        "first_turns": turns,
        "turn_count": turn_count,
    }


def generate_prompts(inbound_file: str, outbound_file: str, output_dir: str) -> None:
    """Generate batched scoring prompts."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path.parent / "curation_outputs").mkdir(parents=True, exist_ok=True)

    all_summaries = []

    # Summarize inbound
    if Path(inbound_file).exists():
        with open(inbound_file) as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                s = summarize_conversation(row, i)
                s["role"] = "inbound"
                all_summaries.append(s)

    # Summarize outbound
    if Path(outbound_file).exists():
        with open(outbound_file) as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                s = summarize_conversation(row, i)
                s["role"] = "outbound"
                all_summaries.append(s)

    log.info("Total conversations to score: %d", len(all_summaries))

    # Batch into groups of BATCH_SIZE
    prompt_count = 0
    for batch_start in range(0, len(all_summaries), BATCH_SIZE):
        batch = all_summaries[batch_start : batch_start + BATCH_SIZE]
        batch_json = json.dumps(batch, ensure_ascii=False)

        prompt = f"""Score each conversation for phone call training quality (1-10).

CRITERIA:
- Natural phone language (not robotic or overly formal)
- Clear goal or purpose
- Realistic turn-taking
- No text corruption or encoding artifacts
- Appropriate length (not too short, not rambling)

CONVERSATIONS:
{batch_json}

Return ONLY a JSON array of {{"id": N, "role": "inbound|outbound", "score": 1-10}}
No explanation. JSON only."""

        prompt_file = out_path / f"batch_{prompt_count:05d}.txt"
        prompt_file.write_text(prompt)
        prompt_count += 1

    log.info("Generated %d prompt files (%d convos each) in %s", prompt_count, BATCH_SIZE, out_path)

    outputs_dir = out_path.parent / "curation_outputs"
    print("\nRun this command to score (uses haiku for speed + cost):")
    print(f"  ls {out_path}/*.txt | xargs -P 8 -I {{}} sh -c '")
    print(f'    cat "{{}}" | claude -p --model haiku > {outputs_dir}/$(basename "{{}}" .txt).json')
    print("  '")
    print(
        f"\nEstimated: {prompt_count} calls, ~{prompt_count * 3 / 8 / 60:.0f} min with 8 parallel"
    )


def apply_scores(
    inbound_file: str,
    outbound_file: str,
    scores_dir: str,
    top_k: int = 30000,
) -> None:
    """Apply scores and keep top-K of each role."""
    scores_path = Path(scores_dir)

    # Parse all score files
    all_scores = {}  # (role, id) -> score
    for f in sorted(scores_path.glob("*.json")):
        try:
            raw = f.read_text().strip()
            if raw.startswith("```"):
                match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
                raw = match.group(1).strip() if match else raw
            items = json.loads(raw)
            if not isinstance(items, list):
                continue
            for item in items:
                key = (item.get("role", "?"), item.get("id", -1))
                all_scores[key] = item.get("score", 5)
        except (json.JSONDecodeError, KeyError):
            log.warning("Failed to parse %s", f.name)

    log.info("Parsed scores for %d conversations", len(all_scores))

    # Score and rank inbound
    inbound_scored = []
    with open(inbound_file) as f:
        for i, line in enumerate(f):
            score = all_scores.get(("inbound", i), 5)  # default 5 if not scored
            inbound_scored.append((score, i, line))

    inbound_scored.sort(key=lambda x: x[0], reverse=True)
    top_inbound = inbound_scored[:top_k]

    # Score and rank outbound
    outbound_scored = []
    with open(outbound_file) as f:
        for i, line in enumerate(f):
            score = all_scores.get(("outbound", i), 5)
            outbound_scored.append((score, i, line))

    outbound_scored.sort(key=lambda x: x[0], reverse=True)
    top_outbound = outbound_scored[:top_k]

    # Write curated files
    work_dir = Path(inbound_file).parent
    with open(work_dir / "inbound_curated.jsonl", "w") as f:
        for _score, _idx, line in top_inbound:
            f.write(line)

    with open(work_dir / "outbound_curated.jsonl", "w") as f:
        for _score, _idx, line in top_outbound:
            f.write(line)

    in_avg = sum(s for s, _, _ in top_inbound) / len(top_inbound) if top_inbound else 0
    out_avg = sum(s for s, _, _ in top_outbound) / len(top_outbound) if top_outbound else 0

    log.info(
        "Inbound: kept %d/%d (avg score: %.1f, min: %d)",
        len(top_inbound),
        len(inbound_scored),
        in_avg,
        top_inbound[-1][0] if top_inbound else 0,
    )
    log.info(
        "Outbound: kept %d/%d (avg score: %.1f, min: %d)",
        len(top_outbound),
        len(outbound_scored),
        out_avg,
        top_outbound[-1][0] if top_outbound else 0,
    )


def main():
    parser = argparse.ArgumentParser(description="Curate training data with claude -p")
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate-prompts")
    gen.add_argument("--inbound", default="training/data/dual_role/inbound_raw.jsonl")
    gen.add_argument("--outbound", default="training/data/dual_role/outbound_inverted.jsonl")
    gen.add_argument("--output", default="training/data/dual_role/curation_prompts")

    app = sub.add_parser("apply")
    app.add_argument("--inbound", default="training/data/dual_role/inbound_raw.jsonl")
    app.add_argument("--outbound", default="training/data/dual_role/outbound_inverted.jsonl")
    app.add_argument("--scores", default="training/data/dual_role/curation_outputs")
    app.add_argument("--top-k", type=int, default=30000)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "generate-prompts":
        generate_prompts(args.inbound, args.outbound, args.output)
    elif args.command == "apply":
        apply_scores(args.inbound, args.outbound, args.scores, args.top_k)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
