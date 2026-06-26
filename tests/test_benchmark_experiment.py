import pytest

from src.benchmark.experiment import (
    ExperimentConfig,
    check_constraints,
    generate_param_grid,
    load_experiment,
)


@pytest.fixture
def sweep_yaml(tmp_path):
    p = tmp_path / "sweep.yaml"
    p.write_text("""
name: sweep-vad
strategy: sweep
suite: [short, medium]
repeat: 5
targets:
  primary: time_to_first_audio
constraints:
  wer:
    max: 0.15
    action: fail
params:
  vad.min_silence_duration_ms:
    values: [400, 500, 640]
  vad.threshold:
    values: [0.4, 0.5]
""")
    return p


@pytest.fixture
def hypothesis_yaml(tmp_path):
    p = tmp_path / "hyp.yaml"
    p.write_text("""
name: test-flush
strategy: hypothesis
suite: basic
repeat: 5
overrides:
  streaming.first_flush_words: 1
baseline: auto
""")
    return p


def test_load_sweep(sweep_yaml):
    exp = load_experiment(sweep_yaml)
    assert exp.name == "sweep-vad"
    assert exp.strategy == "sweep"
    assert exp.repeat == 5
    assert exp.suite == ["short", "medium"]


def test_load_hypothesis(hypothesis_yaml):
    exp = load_experiment(hypothesis_yaml)
    assert exp.strategy == "hypothesis"
    assert exp.overrides == {"streaming.first_flush_words": 1}
    assert exp.baseline == "auto"


def test_param_grid_cartesian(sweep_yaml):
    exp = load_experiment(sweep_yaml)
    grid = generate_param_grid(exp.params)
    assert len(grid) == 6  # 3 x 2
    assert {"vad.min_silence_duration_ms": 400, "vad.threshold": 0.4} in grid


def test_param_grid_range():
    params = {"vad.min_silence_duration_ms": {"range": [320, 640], "step": 160}}
    grid = generate_param_grid(params)
    assert len(grid) == 3  # 320, 480, 640
    assert grid[0] == {"vad.min_silence_duration_ms": 320}
    assert grid[2] == {"vad.min_silence_duration_ms": 640}


def test_param_grid_single():
    params = {"vad.threshold": {"values": [0.5]}}
    grid = generate_param_grid(params)
    assert len(grid) == 1


def test_default_repeat():
    exp = ExperimentConfig(name="t", strategy="sweep")
    assert exp.repeat == 5


def test_default_warmup():
    exp = ExperimentConfig(name="t", strategy="sweep")
    assert exp.warmup == 2


def test_constraints_parsed(sweep_yaml):
    exp = load_experiment(sweep_yaml)
    assert "wer" in exp.constraints
    assert exp.constraints["wer"]["max"] == 0.15
    assert exp.constraints["wer"]["action"] == "fail"


def test_check_constraints_pass():
    constraints = {"wer": {"max": 0.15, "action": "fail"}}
    summary = {"wer": {"mean": 0.05}}
    results = check_constraints(summary, constraints)
    assert len(results) == 1
    assert results[0]["passed"] is True


def test_check_constraints_fail():
    constraints = {"wer": {"max": 0.15, "action": "fail"}}
    summary = {"wer": {"mean": 0.25}}
    results = check_constraints(summary, constraints)
    assert results[0]["passed"] is False
    assert results[0]["action"] == "fail"


def test_check_constraints_warn():
    constraints = {"time_to_first_audio": {"max": 3.0, "action": "warn"}}
    summary = {"time_to_first_audio": {"mean": 4.0}}
    results = check_constraints(summary, constraints)
    assert results[0]["passed"] is False
    assert results[0]["action"] == "warn"
