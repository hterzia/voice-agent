"""Shared scenario loading for the eval/benchmark scripts."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_scenarios(scenarios_dir: str, *, include_category: bool = True) -> list[dict]:
    """Load every scenario YAML under ``scenarios_dir`` (recursively).

    Each scenario dict gets ``_file`` set to its path; ``_category`` (the parent
    directory name) is added when ``include_category`` is True. Consolidates the
    previously copy-pasted loaders in vastai_benchmark / run_vllm_benchmark
    (category=True) and run_benchmarks (category=False).
    """
    scenarios: list[dict] = []
    for f in sorted(Path(scenarios_dir).rglob("*.yaml")):
        with open(f) as fh:
            s = yaml.safe_load(fh)
        s["_file"] = str(f)
        if include_category:
            s["_category"] = f.parent.name
        scenarios.append(s)
    return scenarios
