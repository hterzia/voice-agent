"""Tests for the shared trainer helpers (training/trainers/common.py).

Locks the behavior of the consolidated ``load_jsonl`` reader that ``finetune.py``
and ``train_full.py`` now share. The module only depends on the stdlib, so this
test runs without the heavy training extras.
"""

from __future__ import annotations

from training.trainers.common import load_jsonl


def test_load_jsonl_reads_objects(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"a": 1}\n{"b": 2}\n')
    assert load_jsonl(str(path)) == [{"a": 1}, {"b": 2}]


def test_load_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"a": 1}\n\n   \n{"b": 2}\n')
    assert load_jsonl(str(path)) == [{"a": 1}, {"b": 2}]


def test_load_jsonl_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    assert load_jsonl(str(path)) == []
