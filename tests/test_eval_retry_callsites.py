"""Integration characterization tests for the three retry call sites.

Exercises the *real* refactored functions (opus_score.score_with_opus,
benchmark_local.score_conversation, sonnet_play.generate_human_turn) with the
subprocess + sleep layers mocked, pinning observable behavior:

- success on first attempt
- success after N transient failures (and that backoff slept the right amounts)
- exhaustion: opus/benchmark return their default dict; sonnet RAISES
- JSON parse of fenced / malformed replies returns the per-site default shape

These are the behavior-preservation net: outputs must match the pre-refactor logic.
"""

from __future__ import annotations

import subprocess

import pytest

opus_score = pytest.importorskip("training.opus_score")
benchmark_local = pytest.importorskip("training.eval.benchmark_local")
sonnet_play = pytest.importorskip("training.sonnet_play")


# ── opus_score.score_with_opus (async subprocess, returns default on exhaust) ─


class _FakeProc:
    def __init__(self, stdout=b"", stderr=b"", returncode=0, raise_timeout=False):
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self._raise_timeout = raise_timeout
        self.killed = False

    async def communicate(self, input=None):
        if self._raise_timeout:
            raise TimeoutError()
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True


def _patch_async_subprocess(monkeypatch, module, procs):
    it = iter(procs)

    async def fake_exec(*args, **kwargs):
        return next(it)

    monkeypatch.setattr(module.asyncio, "create_subprocess_exec", fake_exec)

    # wait_for must propagate the proc's communicate (incl. TimeoutError)
    async def fake_wait_for(coro, timeout):
        return await coro

    monkeypatch.setattr(module.asyncio, "wait_for", fake_wait_for)

    slept: list[float] = []

    async def fake_sleep(w):
        slept.append(w)

    # retry helper imports asyncio.sleep lazily inside retry_with_backoff
    monkeypatch.setattr("asyncio.sleep", fake_sleep)
    return slept


async def test_opus_success_first_try(monkeypatch):
    slept = _patch_async_subprocess(
        monkeypatch,
        opus_score,
        [_FakeProc(stdout=b'{"overall_score": 0.9}')],
    )
    out = await opus_score.score_with_opus({"transcript": []})
    assert out == {"overall_score": 0.9}
    assert slept == []


async def test_opus_success_after_two_failures(monkeypatch):
    slept = _patch_async_subprocess(
        monkeypatch,
        opus_score,
        [
            _FakeProc(returncode=1, stderr=b"rate limit"),
            _FakeProc(stdout=b"", returncode=0),  # empty -> retry
            _FakeProc(stdout=b'{"overall_score": 0.7}'),
        ],
    )
    out = await opus_score.score_with_opus({"transcript": []}, max_retries=5)
    assert out == {"overall_score": 0.7}
    assert slept == [2, 4]  # backoff after attempts 0 and 1


async def test_opus_exhausts_returns_default(monkeypatch):
    slept = _patch_async_subprocess(
        monkeypatch,
        opus_score,
        [_FakeProc(returncode=1, stderr=b"boom") for _ in range(3)],
    )
    out = await opus_score.score_with_opus({"transcript": []}, max_retries=3)
    assert out["overall_score"] == 0.0
    assert out["error"] == "failed after 3 retries: boom"
    assert slept == [2, 4, 8]


async def test_opus_parse_fenced_and_malformed(monkeypatch):
    _patch_async_subprocess(
        monkeypatch,
        opus_score,
        [_FakeProc(stdout=b'```json\n{"overall_score": 0.42}\n```')],
    )
    out = await opus_score.score_with_opus({"transcript": []})
    assert out == {"overall_score": 0.42}

    _patch_async_subprocess(monkeypatch, opus_score, [_FakeProc(stdout=b"not json")])
    out = await opus_score.score_with_opus({"transcript": []})
    assert out == {"error": "parse_failed", "overall_score": 0.0, "raw_response": "not json"}


# ── benchmark_local.score_conversation (sync subprocess, returns default) ─────


class _FakeResult:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def _patch_sync_subprocess(monkeypatch, results, raise_timeout_on=()):
    calls = {"n": 0}
    it = iter(results)

    def fake_run(*args, **kwargs):
        i = calls["n"]
        calls["n"] += 1
        if i in raise_timeout_on:
            raise subprocess.TimeoutExpired(cmd="claude", timeout=1)
        return next(it)

    monkeypatch.setattr(subprocess, "run", fake_run)

    slept: list[float] = []
    monkeypatch.setattr("time.sleep", lambda w: slept.append(w))
    return slept


def test_benchmark_success_first_try(monkeypatch):
    slept = _patch_sync_subprocess(monkeypatch, [_FakeResult(stdout='{"overall_score": 0.8}')])
    out = benchmark_local.score_conversation({"transcript": []})
    assert out == {"overall_score": 0.8}
    assert slept == []


def test_benchmark_success_after_failure(monkeypatch):
    slept = _patch_sync_subprocess(
        monkeypatch,
        [_FakeResult(returncode=1, stderr="429"), _FakeResult(stdout='{"overall_score": 0.6}')],
    )
    out = benchmark_local.score_conversation({"transcript": []}, max_retries=3)
    assert out == {"overall_score": 0.6}
    assert slept == [2]


def test_benchmark_exhausts_returns_default(monkeypatch):
    slept = _patch_sync_subprocess(
        monkeypatch,
        [_FakeResult(stdout="") for _ in range(2)],  # empty -> retry each time
    )
    out = benchmark_local.score_conversation({"transcript": []}, max_retries=2)
    assert out["overall_score"] == 0.0
    assert out["error"] == "failed after 2 retries: empty response"
    assert slept == [2, 4]


def test_benchmark_parse_malformed_default_is_half(monkeypatch):
    """benchmark_local's parse-fail default is 0.5 (distinct from opus's 0.0)."""
    _patch_sync_subprocess(monkeypatch, [_FakeResult(stdout="garbage")])
    out = benchmark_local.score_conversation({"transcript": []})
    assert out == {"overall_score": 0.5, "error": "parse_failed", "raw_response": "garbage"}


# ── sonnet_play.generate_human_turn (async subprocess, RAISES on exhaust) ─────


async def test_sonnet_success_strips_prefix(monkeypatch):
    slept = _patch_async_subprocess(
        monkeypatch, sonnet_play, [_FakeProc(stdout=b"Human: Hello there")]
    )
    out = await sonnet_play.generate_human_turn("sys", "history")
    assert out == "Hello there"
    assert slept == []


async def test_sonnet_success_after_failures_mixed_backoff(monkeypatch):
    """timeout/empty use min(2**attempt,30); returncode!=0 uses min(2**(attempt+1),60)."""
    slept = _patch_async_subprocess(
        monkeypatch,
        sonnet_play,
        [
            _FakeProc(raise_timeout=True),  # attempt 0: timeout -> wait min(2**0,30)=1
            _FakeProc(returncode=1, stderr=b"err"),  # attempt 1: rc!=0 -> wait min(2**2,60)=4
            _FakeProc(stdout=b"Final answer"),
        ],
    )
    out = await sonnet_play.generate_human_turn("sys", "history", max_retries=5)
    assert out == "Final answer"
    assert slept == [1, 4]


async def test_sonnet_exhausts_raises(monkeypatch):
    _patch_async_subprocess(
        monkeypatch,
        sonnet_play,
        [_FakeProc(returncode=1, stderr=b"rate") for _ in range(3)],
    )
    with pytest.raises(RuntimeError, match="claude -p failed after 3 retries: rate"):
        await sonnet_play.generate_human_turn("sys", "history", max_retries=3)
