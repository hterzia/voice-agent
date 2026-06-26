"""Tests for the self-play training pipeline — SFT/DPO data preparation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from training.prepare_sft_dpo import build_datasets, prepare_dpo_pairs, prepare_sft_examples
from training.self_play import SelfPlayRunner

# ---------------------------------------------------------------------------
# SelfPlayRunner
# ---------------------------------------------------------------------------


def test_selfplay_runner_init():
    runner = SelfPlayRunner()
    assert runner.agent_url == "http://localhost:8012/v1"
    assert runner.agent_model == "gemma-4-e4b"
    assert runner.noise_rate == 0.0


def test_selfplay_noise_injection():
    runner = SelfPlayRunner(noise_rate=1.0)
    result = runner._apply_noise("hello world testing")
    assert result != "hello world testing" or len(result.split()) < 3


def test_selfplay_noise_zero_rate():
    runner = SelfPlayRunner(noise_rate=0.0)
    result = runner._apply_noise("hello world")
    assert result == "hello world"


# ---------------------------------------------------------------------------
# SFT data preparation
# ---------------------------------------------------------------------------


def test_sft_from_high_scoring_conversation():
    convo = {
        "transcript": [
            {"role": "user", "text": "Hello"},
            {"role": "agent", "text": "Hi, I'm calling about the haircut."},
            {"role": "user", "text": "What time?"},
            {"role": "agent", "text": "Wednesday at noon."},
        ],
        "score": {"overall_score": 0.9},
        "manager_guidance": [
            {"before_turn": 1, "guidance": {"gp": 0.1, "approach": "state goal"}},
        ],
    }
    examples = prepare_sft_examples(convo, threshold=0.8)
    assert len(examples) == 2
    first = examples[0]
    assert any("[Manager reasoning]" in m.get("content", "") for m in first["messages"])
    assert first["messages"][-1]["role"] == "assistant"
    assert first["messages"][-1]["content"] == "Hi, I'm calling about the haircut."


def test_sft_skips_low_scoring():
    convo = {
        "transcript": [
            {"role": "user", "text": "Hello"},
            {"role": "agent", "text": "I'm just calling about the haircut."},
        ],
        "score": {"overall_score": 0.3},
        "manager_guidance": [],
    }
    assert len(prepare_sft_examples(convo, threshold=0.8)) == 0


def test_sft_without_guidance():
    convo = {
        "transcript": [
            {"role": "user", "text": "Hello"},
            {"role": "agent", "text": "Hi there!"},
        ],
        "score": {"overall_score": 0.95},
        "manager_guidance": [],
    }
    examples = prepare_sft_examples(convo, threshold=0.8)
    assert len(examples) == 1
    assert not any("[Manager reasoning]" in m.get("content", "") for m in examples[0]["messages"])


# ---------------------------------------------------------------------------
# DPO data preparation
# ---------------------------------------------------------------------------


def test_dpo_from_rewrites():
    convo = {
        "transcript": [
            {"role": "user", "text": "Hello"},
            {"role": "agent", "text": "I'm just calling about the truck."},
            {"role": "user", "text": "What truck?"},
            {"role": "agent", "text": "I'm just calling about the truck."},
        ],
        "score": {
            "overall_score": 0.3,
            "suggested_rewrites": [
                {
                    "turn": 2,
                    "original": "I'm just calling about the truck.",
                    "rewrite": "I'd like to ask about the Ford F-150 you have listed.",
                    "reason": "Agent repeated itself",
                },
            ],
        },
        "manager_guidance": [],
    }
    pairs = prepare_dpo_pairs(convo)
    assert len(pairs) == 1
    assert pairs[0]["chosen"] == "I'd like to ask about the Ford F-150 you have listed."
    assert pairs[0]["rejected"] == "I'm just calling about the truck."


def test_dpo_no_rewrites():
    convo = {
        "transcript": [{"role": "user", "text": "Hello"}],
        "score": {"overall_score": 0.5, "suggested_rewrites": []},
        "manager_guidance": [],
    }
    assert len(prepare_dpo_pairs(convo)) == 0


# ---------------------------------------------------------------------------
# Dataset building
# ---------------------------------------------------------------------------


def test_build_datasets(tmp_path):
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()

    convo = {
        "transcript": [
            {"role": "user", "text": "Hello"},
            {"role": "agent", "text": "Hi, booking a haircut."},
        ],
        "score": {"overall_score": 0.9},
        "manager_guidance": [],
    }
    with open(scored_dir / "convo1.json", "w") as f:
        json.dump(convo, f)

    output_dir = tmp_path / "prepared"
    stats = build_datasets(
        scored_dir=str(scored_dir),
        real_calls_dir=None,
        output_dir=str(output_dir),
    )
    assert stats["sft_train"] + stats["sft_val"] == 1
    assert (output_dir / "sft_train.jsonl").exists()
    assert (output_dir / "stats.json").exists()


def test_build_datasets_with_real_calls(tmp_path):
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()

    recordings_dir = tmp_path / "recordings"
    call_dir = recordings_dir / "2026-04-01_test"
    call_dir.mkdir(parents=True)

    transcript = [
        {"role": "user", "text": "Hello"},
        {"role": "agent", "text": "Hi, calling about the haircut."},
        {"role": "user", "text": "Sure, when?"},
        {"role": "agent", "text": "Wednesday at noon."},
    ]
    with open(call_dir / "transcript.json", "w") as f:
        json.dump(transcript, f)

    output_dir = tmp_path / "prepared"
    stats = build_datasets(
        scored_dir=str(scored_dir),
        real_calls_dir=str(recordings_dir),
        output_dir=str(output_dir),
        real_calls_assume_gold=True,
    )
    assert stats["sft_train"] + stats["sft_val"] == 2


def test_build_datasets_unscored_real_calls_excluded_by_default(tmp_path):
    """Unscored real calls must be EXCLUDED when real_calls_assume_gold is False (the default).

    Regression guard for commit 0d958d977 which silently injected a perfect
    score for any real call missing a score.json.  The safe default is to skip
    them so that unvetted / failed calls cannot poison the SFT dataset.
    """
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()

    recordings_dir = tmp_path / "recordings"
    call_dir = recordings_dir / "2026-04-01_unscored"
    call_dir.mkdir(parents=True)

    # Write a transcript but deliberately NO score.json sibling.
    transcript = [
        {"role": "user", "text": "Hello"},
        {"role": "agent", "text": "Hi, calling about the haircut."},
        {"role": "user", "text": "Sure, when?"},
        {"role": "agent", "text": "Wednesday at noon."},
    ]
    with open(call_dir / "transcript.json", "w") as f:
        json.dump(transcript, f)

    output_dir = tmp_path / "prepared"
    # Default: real_calls_assume_gold=False — unscored call must be skipped.
    stats = build_datasets(
        scored_dir=str(scored_dir),
        real_calls_dir=str(recordings_dir),
        output_dir=str(output_dir),
    )
    assert stats["sft_train"] + stats["sft_val"] == 0, (
        "Unscored real call was silently included in SFT data — "
        "real_calls_assume_gold should default to False and skip it"
    )


def test_build_datasets_scored_real_call_included(tmp_path):
    """A real call with a score.json >= threshold IS included without assume_gold."""
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()

    recordings_dir = tmp_path / "recordings"
    call_dir = recordings_dir / "2026-04-02_scored"
    call_dir.mkdir(parents=True)

    transcript = [
        {"role": "user", "text": "Hello"},
        {"role": "agent", "text": "Hi, calling about the truck."},
        {"role": "user", "text": "Which truck?"},
        {"role": "agent", "text": "The F-150 listed on your ad."},
    ]
    with open(call_dir / "transcript.json", "w") as f:
        json.dump(transcript, f)
    with open(call_dir / "score.json", "w") as f:
        json.dump({"overall_score": 0.9}, f)

    output_dir = tmp_path / "prepared"
    stats = build_datasets(
        scored_dir=str(scored_dir),
        real_calls_dir=str(recordings_dir),
        output_dir=str(output_dir),
    )
    assert stats["sft_train"] + stats["sft_val"] == 2, (
        "Scored real call (overall_score >= threshold) should be included "
        "without real_calls_assume_gold=True"
    )


def test_build_datasets_null_overall_score_does_not_crash(tmp_path):
    """score.json with overall_score: null must not crash — call is excluded (score == 0.0 < 0.8)."""
    scored_dir = tmp_path / "scored"
    scored_dir.mkdir()

    recordings_dir = tmp_path / "recordings"
    call_dir = recordings_dir / "2026-04-03_null_score"
    call_dir.mkdir(parents=True)

    transcript = [
        {"role": "user", "text": "Hi"},
        {"role": "agent", "text": "Hello, this is a test."},
    ]
    with open(call_dir / "transcript.json", "w") as f:
        json.dump(transcript, f)
    with open(call_dir / "score.json", "w") as f:
        json.dump({"overall_score": None}, f)

    output_dir = tmp_path / "prepared"
    # Must not raise; null score is treated as 0.0 so the call is excluded.
    stats = build_datasets(
        scored_dir=str(scored_dir),
        real_calls_dir=str(recordings_dir),
        output_dir=str(output_dir),
    )
    assert stats["sft_train"] + stats["sft_val"] == 0


# ---------------------------------------------------------------------------
# Scenario loading
# ---------------------------------------------------------------------------


def test_scenario_yaml_loads():
    import yaml

    scenario_path = Path("training/scenarios/standard/haircut_booking.yaml")
    if not scenario_path.exists():
        pytest.skip("scenario file not found")
    with open(scenario_path) as f:
        scenario = yaml.safe_load(f)
    assert scenario["name"] == "Haircut booking"
    assert scenario["agent_goal"] == "Schedule a haircut for Wednesday at noon"
    assert "caller_name" in scenario["agent_context"]
