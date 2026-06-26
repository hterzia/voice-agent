"""Shared helpers for the trainer entrypoints.

`load_jsonl` is the plain JSONL reader used by `finetune.py` and `train_full.py`
(byte-identical copies, now consolidated here).

Note: `train_unsloth.py` / `train_4b_8b.py` define their own *different* nested
`load_jsonl` that applies a chat template and returns a `datasets.Dataset`; those
are intentionally left alone.
"""

from __future__ import annotations

import json


def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data
