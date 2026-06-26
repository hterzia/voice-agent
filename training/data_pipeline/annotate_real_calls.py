"""Annotate real call recordings for training data preparation.

Reads transcript.json files from recordings/ directories,
uses claude -p to extract goal, company, caller details, and quality.

Usage:
    python -m training.annotate_real_calls generate-prompts \
        --recordings recordings/ --output training/data/annotations/prompts

    # Run: ls prompts/*.txt | xargs -P 5 -I {} sh -c 'cat "{}" | claude -p > outputs/$(basename "{}" .txt).json'

    python -m training.annotate_real_calls merge \
        --outputs training/data/annotations/outputs \
        --result training/data/real_call_metadata.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def generate_prompts(recordings_dir: str, output_dir: str) -> None:
    """Create annotation prompt files for each recording with a transcript."""
    rec_path = Path(recordings_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    count = 0
    for rec_dir in sorted(rec_path.iterdir()):
        if not rec_dir.is_dir():
            continue
        transcript_file = rec_dir / "transcript.json"
        if not transcript_file.exists():
            continue

        with open(transcript_file) as f:
            transcript = json.load(f)

        if not transcript:
            continue

        # Detect direction from directory name
        dir_name = rec_dir.name
        direction = "outbound" if "outbound" in dir_name else "inbound"

        prompt = f"""Analyze this phone call transcript and extract metadata.

RECORDING ID: {dir_name}
CALL DIRECTION: {direction}

TRANSCRIPT:
{json.dumps(transcript, indent=2, ensure_ascii=False)}

Extract the following as a JSON object:
{{
  "recording_id": "{dir_name}",
  "direction": "{direction}",
  "goal": "What was the caller trying to accomplish? One sentence.",
  "company": "What business/organization was called or is answering?",
  "caller_name": "Name of the person the call was made for, or 'unknown'",
  "caller_details": "Any personal details mentioned (insurance, account, preferences)",
  "outcome": "success or partial or failure or unknown",
  "outcome_detail": "Brief description of what happened",
  "quality": "good or fair or poor",
  "issues": ["list any problems: repetition, hallucination, role_confusion, ivr_failure, stuck_in_loop, too_short"],
  "turn_count": {len(transcript)},
  "usable_for_training": true or false
}}

Output valid JSON only. No markdown fences. No explanation."""

        prompt_file = out_path / f"{dir_name}.txt"
        prompt_file.write_text(prompt)
        count += 1

    log.info("Generated %d annotation prompts in %s", count, out_path)

    outputs_dir = out_path.parent / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    print("\nRun this command to annotate:")
    print(f"  ls {out_path}/*.txt | xargs -P 5 -I {{}} sh -c '")
    print(f'    cat "{{}}" | claude -p > {outputs_dir}/$(basename "{{}}" .txt).json')
    print("  '")


def merge(outputs_dir: str, result_path: str) -> None:
    """Merge annotation outputs into a single metadata file."""
    out_path = Path(outputs_dir)
    result_file = Path(result_path)
    result_file.parent.mkdir(parents=True, exist_ok=True)

    calls = {}
    errors = 0

    for f in sorted(out_path.glob("*.json")):
        try:
            raw = f.read_text().strip()
            # Handle markdown-wrapped JSON
            if raw.startswith("```"):
                match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
                raw = match.group(1).strip() if match else raw

            data = json.loads(raw)
            rec_id = data.get("recording_id", f.stem)
            calls[rec_id] = data
        except (json.JSONDecodeError, KeyError) as e:
            log.warning("Failed to parse %s: %s", f.name, e)
            errors += 1

    # Build summary
    outbound = sum(1 for c in calls.values() if c.get("direction") == "outbound")
    inbound = sum(1 for c in calls.values() if c.get("direction") == "inbound")
    usable = sum(1 for c in calls.values() if c.get("usable_for_training"))
    quality_counts = {}
    for c in calls.values():
        q = c.get("quality", "unknown")
        quality_counts[q] = quality_counts.get(q, 0) + 1

    metadata = {
        "annotated_at": datetime.now().isoformat(),
        "total_recordings": len(calls),
        "usable_for_training": usable,
        "parse_errors": errors,
        "summary": {
            "outbound": outbound,
            "inbound": inbound,
            **{f"quality_{k}": v for k, v in quality_counts.items()},
        },
        "calls": calls,
    }

    with open(result_file, "w") as out:
        json.dump(metadata, out, indent=2, ensure_ascii=False)

    log.info("Merged %d annotations (%d errors) to %s", len(calls), errors, result_file)
    log.info("  Outbound: %d, Inbound: %d, Usable: %d", outbound, inbound, usable)


def main():
    parser = argparse.ArgumentParser(description="Annotate real call recordings")
    sub = parser.add_subparsers(dest="command")

    gen = sub.add_parser("generate-prompts")
    gen.add_argument("--recordings", default="recordings/")
    gen.add_argument("--output", default="training/data/annotations/prompts")

    mrg = sub.add_parser("merge")
    mrg.add_argument("--outputs", default="training/data/annotations/outputs")
    mrg.add_argument("--result", default="training/data/real_call_metadata.json")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "generate-prompts":
        generate_prompts(args.recordings, args.output)
    elif args.command == "merge":
        merge(args.outputs, args.result)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
