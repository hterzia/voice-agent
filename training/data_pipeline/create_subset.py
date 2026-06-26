"""Create stratified subsets of training data.

Maintains source distribution proportions (no single source >14%)
and inbound/outbound ratio (~55/45).

Usage:
    python -m training.create_subset \
        --input training/data/converted_v5/train.jsonl \
        --output training/data/converted_v5/train_60k.jsonl \
        --size 60000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Create stratified training subset")
    parser.add_argument("--input", required=True, help="Full training JSONL")
    parser.add_argument("--output", required=True, help="Output subset JSONL")
    parser.add_argument("--size", type=int, required=True, help="Target subset size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-source-pct",
        type=float,
        default=0.14,
        help="Max fraction from any single source (default 14%%)",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    # Load and group by source
    by_source: dict[str, list[str]] = defaultdict(list)
    with open(args.input) as f:
        for line in f:
            row = json.loads(line)
            by_source[row.get("source", "unknown")].append(line)

    total = sum(len(v) for v in by_source.values())
    print(f"Full dataset: {total} conversations, {len(by_source)} sources")

    # Shuffle within each source
    for rows in by_source.values():
        random.shuffle(rows)

    # Proportional sampling with cap
    max_per_source = int(args.size * args.max_source_pct)
    selected: list[str] = []

    # First pass: proportional allocation (capped)
    allocations: dict[str, int] = {}
    for source, rows in by_source.items():
        proportion = len(rows) / total
        alloc = min(int(args.size * proportion), max_per_source, len(rows))
        allocations[source] = alloc

    # Second pass: distribute remainder to uncapped sources
    allocated = sum(allocations.values())
    remainder = args.size - allocated
    uncapped = [
        s for s, rows in by_source.items() if allocations[s] < min(max_per_source, len(rows))
    ]
    random.shuffle(uncapped)
    for source in uncapped:
        if remainder <= 0:
            break
        can_add = min(remainder, min(max_per_source, len(by_source[source])) - allocations[source])
        allocations[source] += can_add
        remainder -= can_add

    # Select rows
    for source, alloc in allocations.items():
        selected.extend(by_source[source][:alloc])

    random.shuffle(selected)

    # Write output
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for line in selected:
            f.write(line)

    # Stats
    out_sources: dict[str, int] = defaultdict(int)
    inbound = outbound = 0
    for line in selected:
        row = json.loads(line)
        out_sources[row.get("source", "unknown")] += 1
        # Detect direction from system prompt content
        msgs = row.get("messages", [])
        sys_msg = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        if "answering" in sys_msg.lower() or "incoming" in sys_msg.lower():
            inbound += 1
        else:
            outbound += 1

    print(f"\nSubset: {len(selected)} conversations")
    print(f"Inbound: {inbound} ({inbound / len(selected) * 100:.1f}%)")
    print(f"Outbound: {outbound} ({outbound / len(selected) * 100:.1f}%)")
    print("\nSource distribution:")
    for source in sorted(out_sources, key=out_sources.get, reverse=True):
        count = out_sources[source]
        pct = count / len(selected) * 100
        flag = " ⚠️" if pct > args.max_source_pct * 100 else ""
        print(f"  {source}: {count} ({pct:.1f}%){flag}")


if __name__ == "__main__":
    main()
