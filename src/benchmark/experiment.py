"""Experiment YAML parsing, parameter grid generation, and constraint checking."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentConfig:
    name: str
    strategy: str  # "hypothesis" | "sweep"
    description: str = ""
    suite: list[str] | str | None = None
    repeat: int = 5
    warmup: int = 2
    overrides: dict[str, Any] = field(default_factory=dict)
    params: dict[str, dict] = field(default_factory=dict)
    targets: dict[str, str] = field(default_factory=dict)
    constraints: dict[str, dict] = field(default_factory=dict)
    baseline: str = "auto"
    inherit: str | None = None


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Parse an experiment YAML file into ExperimentConfig."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    suite = data.get("suite")
    if isinstance(suite, str):
        suite = [suite]

    return ExperimentConfig(
        name=data["name"],
        strategy=data["strategy"],
        description=data.get("description", ""),
        suite=suite,
        repeat=data.get("repeat", 5),
        warmup=data.get("warmup", 2),
        overrides=data.get("overrides") or {},
        params=data.get("params") or {},
        targets=data.get("targets") or {},
        constraints=data.get("constraints") or {},
        baseline=data.get("baseline", "auto"),
        inherit=data.get("inherit"),
    )


def generate_param_grid(params: dict[str, dict]) -> list[dict[str, Any]]:
    """Generate Cartesian product of parameter values.

    Each param entry is either:
      {"values": [v1, v2, ...]}
    or:
      {"range": [start, end], "step": step_size}
    """
    if not params:
        return [{}]

    param_names = []
    param_values = []

    for name, spec in params.items():
        param_names.append(name)
        if "values" in spec:
            param_values.append(spec["values"])
        elif "range" in spec and "step" in spec:
            start, end = spec["range"]
            step = spec["step"]
            n_steps = int(round((end - start) / step))
            vals = [round(start + i * step, 10) for i in range(n_steps + 1)]
            param_values.append(vals)
        else:
            raise ValueError(f"Param '{name}' must have 'values' or 'range'+'step'")

    grid = []
    for combo in itertools.product(*param_values):
        grid.append(dict(zip(param_names, combo, strict=False)))
    return grid


def check_constraints(summary: dict[str, dict], constraints: dict[str, dict]) -> list[dict]:
    """Check metric values against constraint thresholds.

    Supports:
      max       — mean must be <= threshold
      max_p90   — p90 must be <= threshold
      min       — mean must be >= threshold
    Returns list of {"metric", "threshold", "actual", "action", "passed"}.
    """
    results = []
    for metric, spec in constraints.items():
        action = spec.get("action", "warn")
        metric_data = summary.get(metric, {})

        # max constraint on mean
        if "max" in spec:
            threshold = spec["max"]
            actual = metric_data.get("mean", 0.0)
            results.append(
                {
                    "metric": f"{metric}.mean",
                    "threshold": threshold,
                    "actual": actual,
                    "action": action,
                    "passed": actual <= threshold,
                }
            )

        # max constraint on p90
        if "max_p90" in spec:
            threshold = spec["max_p90"]
            actual = metric_data.get("p90", 0.0)
            results.append(
                {
                    "metric": f"{metric}.p90",
                    "threshold": threshold,
                    "actual": actual,
                    "action": action,
                    "passed": actual <= threshold,
                }
            )

        # min constraint on mean
        if "min" in spec:
            threshold = spec["min"]
            actual = metric_data.get("mean", 0.0)
            results.append(
                {
                    "metric": f"{metric}.mean_min",
                    "threshold": threshold,
                    "actual": actual,
                    "action": action,
                    "passed": actual >= threshold,
                }
            )
    return results
