"""Tests for the dataset conversion pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest
from training.convert_all_datasets import (
    CONVERTER_REGISTRY,
    RealCallConverter,
    SGDConverter,
    quality_filter,
)

# ---------------------------------------------------------------------------
# Quality filter
# ---------------------------------------------------------------------------


def test_quality_filter_removes_repetition():
    convos = [
        {
            "messages": [
                {"role": "system", "content": "Agent"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "I'm calling about X."},
                {"role": "user", "content": "What?"},
                {"role": "assistant", "content": "I'm calling about X."},
                {"role": "user", "content": "You said that."},
                {"role": "assistant", "content": "I'm calling about X."},
            ],
            "source": "test",
            "domain": "test",
        }
    ]
    result, stats = quality_filter(convos)
    assert len(result) == 0


def test_quality_filter_keeps_clean():
    convos = [
        {
            "messages": [
                {"role": "system", "content": "Agent"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi, I'm calling for Hrag."},
                {"role": "user", "content": "How can I help?"},
                {"role": "assistant", "content": "I'd like to book a haircut."},
                {"role": "user", "content": "What time?"},
                {"role": "assistant", "content": "Tomorrow at 2 PM."},
            ],
            "source": "test",
            "domain": "test",
        }
    ]
    result, stats = quality_filter(convos)
    assert len(result) == 1


def test_quality_filter_removes_too_short():
    convos = [
        {
            "messages": [
                {"role": "system", "content": "Agent"},
                {"role": "user", "content": "Hello"},
            ],
            "source": "test",
            "domain": "test",
        }
    ]
    result, stats = quality_filter(convos)
    assert len(result) == 0


def test_quality_filter_removes_empty_assistant():
    convos = [
        {
            "messages": [
                {"role": "system", "content": "Agent"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "Anyone there?"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Ok"},
                {"role": "assistant", "content": "Bye"},
            ],
            "source": "test",
            "domain": "test",
        }
    ]
    result, stats = quality_filter(convos)
    assert len(result) == 0


def test_quality_filter_removes_all_identical():
    convos = [
        {
            "messages": [
                {"role": "system", "content": "Agent"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "You said that."},
                {"role": "assistant", "content": "Hi"},
            ],
            "source": "test",
            "domain": "test",
        }
    ]
    result, stats = quality_filter(convos)
    assert len(result) == 0


# ---------------------------------------------------------------------------
# SGD converter
# ---------------------------------------------------------------------------


def test_sgd_converter_on_real_data():
    sgd_path = Path("training/data/raw/sgd-github")
    if not sgd_path.exists():
        pytest.skip("SGD not downloaded")
    converter = SGDConverter()
    results = converter.convert(sgd_path)
    assert len(results) > 0
    for r in results[:10]:
        assert "messages" in r
        assert r["messages"][0]["role"] == "system"
        assert r["source"] == "sgd"
        assert len(r["messages"]) >= 4


# ---------------------------------------------------------------------------
# Real calls converter
# ---------------------------------------------------------------------------


def test_real_calls_converter():
    rec_path = Path("recordings")
    if not rec_path.exists() or not any(rec_path.iterdir()):
        pytest.skip("No recordings available")
    converter = RealCallConverter()
    results = converter.convert(rec_path)
    assert len(results) > 0
    for r in results[:5]:
        assert r["source"] == "real_calls"
        assert r["messages"][0]["role"] == "system"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_converter_registry_has_core_datasets():
    core = {"sgd", "spokenwoz", "customer_service_200k", "real_calls"}
    assert core.issubset(set(CONVERTER_REGISTRY.keys()))


# ---------------------------------------------------------------------------
# Output format validation
# ---------------------------------------------------------------------------


def test_output_format_is_valid_chat():
    """All converters produce valid chat format."""
    sgd_path = Path("training/data/raw/sgd-github")
    if not sgd_path.exists():
        pytest.skip("SGD not downloaded")

    converter = SGDConverter()
    results = converter.convert(sgd_path)[:5]

    for r in results:
        messages = r["messages"]
        # First message is system
        assert messages[0]["role"] == "system"
        # All messages have role and content
        for m in messages:
            assert "role" in m
            assert "content" in m
            assert m["role"] in ("system", "user", "assistant")
            assert len(m["content"]) > 0
