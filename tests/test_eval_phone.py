"""Tests for the phone agent evaluation and regression suite."""

from __future__ import annotations

from pathlib import Path

import yaml
from training.eval_phone import RegressionSuite


def test_regression_suite_loads():
    """Regression test YAMLs load correctly."""
    suite = RegressionSuite("training/regression")
    assert len(suite.tests) >= 3
    names = [t["name"] for t in suite.tests]
    assert "F-150 repetition loop" in names
    assert "Pink moon operator injection loop" in names
    assert "No goal execution — vague chat" in names


def test_regression_yaml_structure():
    """Each regression test has required fields."""
    suite = RegressionSuite("training/regression")
    for test in suite.tests:
        assert "name" in test
        assert "agent_goal" in test
        assert "agent_context" in test
        assert "human_persona" in test
        assert "must_not_repeat" in test or "must_achieve" in test


def test_regression_suite_empty_dir(tmp_path):
    """Empty directory returns empty test list."""
    suite = RegressionSuite(str(tmp_path / "nonexistent"))
    assert suite.tests == []


def test_finetune_load_jsonl(tmp_path):
    """finetune.load_jsonl reads JSONL files correctly."""
    from training.finetune import load_jsonl

    data = [{"a": 1}, {"b": 2}, {"c": 3}]
    path = tmp_path / "test.jsonl"
    with open(path, "w") as f:
        for item in data:
            import json

            f.write(json.dumps(item) + "\n")

    loaded = load_jsonl(str(path))
    assert len(loaded) == 3
    assert loaded[0] == {"a": 1}


def test_scenario_files_valid():
    """All scenario YAML files are valid and have required fields."""
    for f in sorted(Path("training/scenarios").rglob("*.yaml")):
        with open(f) as fh:
            scenario = yaml.safe_load(fh)
        assert "name" in scenario, f"{f} missing 'name'"
        assert "agent_goal" in scenario, f"{f} missing 'agent_goal'"
        assert "human_persona" in scenario, f"{f} missing 'human_persona'"
