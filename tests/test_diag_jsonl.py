"""Tests for src.diagnostics._jsonl — the shared rotating JSONL append.

Pure stdlib, no servers/GPU.  Locks the contract both sinks rely on: strict
JSON (no bare NaN), size-based rotation to ``<path>.1``, and never-raise.
"""

from __future__ import annotations

import json

from src.diagnostics._jsonl import append_jsonl


def test_append_writes_one_compact_json_line(tmp_path):
    path = tmp_path / "log.jsonl"
    append_jsonl(path, {"a": 1, "b": "x"})
    append_jsonl(path, {"a": 2})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"a": 1, "b": "x"}
    assert json.loads(lines[1]) == {"a": 2}
    # Compact separators (no spaces).
    assert lines[0] == '{"a":1,"b":"x"}'


def test_append_drops_non_finite_float_without_raising(tmp_path):
    path = tmp_path / "log.jsonl"
    append_jsonl(path, {"x": float("nan")})  # rejected by allow_nan=False
    append_jsonl(path, {"x": float("inf")})  # rejected
    append_jsonl(path, {"x": 1.5})  # kept
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"x": 1.5}


def test_append_drops_non_serialisable_row_without_raising(tmp_path):
    path = tmp_path / "log.jsonl"
    append_jsonl(path, {"obj": object()})  # not JSON-serialisable
    # No file created (or empty) and no exception escaped.
    assert not path.exists() or path.read_text() == ""


def test_append_unwritable_path_does_not_raise():
    # Parent is a non-directory → open(...) fails; must be swallowed.
    from pathlib import Path

    append_jsonl(Path("/nonexistent_dir_xyz/sub/log.jsonl"), {"a": 1})


def test_append_rotates_when_over_max_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("VA_DIAG_LOG_MAX_BYTES", "50")
    path = tmp_path / "log.jsonl"
    rotated = path.with_name(path.name + ".1")

    # First write: file does not exist yet → no rotation, just append.
    append_jsonl(path, {"k": "v" * 60})
    assert not rotated.exists()
    first_size = path.stat().st_size
    assert first_size > 50

    # Second write: file already exceeds 50 bytes → rotate, then append fresh.
    append_jsonl(path, {"k": "second"})
    assert rotated.exists()
    assert rotated.stat().st_size == first_size  # the old content moved aside
    # Active file now holds only the second line.
    active_lines = path.read_text().splitlines()
    assert len(active_lines) == 1
    assert json.loads(active_lines[0]) == {"k": "second"}


def test_append_rotation_keeps_one_generation(tmp_path, monkeypatch):
    monkeypatch.setenv("VA_DIAG_LOG_MAX_BYTES", "10")
    path = tmp_path / "log.jsonl"
    rotated = path.with_name(path.name + ".1")
    for i in range(5):
        append_jsonl(path, {"i": i})
    # Only one rotated generation is kept (no .2, .3, ...).
    assert rotated.exists()
    assert not path.with_name(path.name + ".2").exists()


def test_append_bad_max_bytes_env_falls_back_to_default(tmp_path, monkeypatch):
    # A garbage cap must not raise and must not rotate small files.
    monkeypatch.setenv("VA_DIAG_LOG_MAX_BYTES", "not-a-number")
    path = tmp_path / "log.jsonl"
    append_jsonl(path, {"a": 1})
    append_jsonl(path, {"a": 2})
    assert not path.with_name(path.name + ".1").exists()
    assert len(path.read_text().splitlines()) == 2
