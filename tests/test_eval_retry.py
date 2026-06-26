"""Characterization + unit tests for training/eval/retry.py.

Two concerns:

1. ``retry_with_backoff`` / ``retry_with_backoff_sync`` — the shared exponential-backoff
   loop policy extracted from opus_score, benchmark_local, and sonnet_play. Pins:
   succeeds first try, succeeds after N, exhausts -> returns vs raises, and the exact
   backoff sequence (2, 4, 8, 16, 32, capped at 60).

2. ``parse_json_reply`` — the JSON-from-markdown parser shared verbatim by opus_score and
   benchmark_local. Characterization tests over representative replies prove the shared
   helper reproduces each site's *current* output exactly, including the per-site default.
   The score.py / vastai_benchmark parsers are intentionally NOT unified — those are pinned
   here too (inline copies of their current logic) to document that they diverge.
"""

from __future__ import annotations

import json
import re

import pytest

from training.eval.retry import (
    DEFAULT_BACKOFF,
    Retry,
    Success,
    parse_json_reply,
    retry_with_backoff,
    retry_with_backoff_sync,
)

# ── retry_with_backoff (async) ───────────────────────────────────────────────


async def test_async_succeeds_first_try():
    waits: list[float] = []

    async def op(attempt):
        return Success("ok")

    out = await retry_with_backoff(
        op,
        max_attempts=5,
        exhausted=lambda e: {"failed": e},
        sleep=_collect_async(waits),
    )
    assert out == "ok"
    assert waits == []  # never slept


async def test_async_succeeds_after_n():
    waits: list[float] = []
    calls: list[int] = []

    async def op(attempt):
        calls.append(attempt)
        if attempt < 2:
            return Retry(error=f"err{attempt}")
        return Success("recovered")

    out = await retry_with_backoff(
        op,
        max_attempts=5,
        exhausted=lambda e: {"failed": e},
        sleep=_collect_async(waits),
    )
    assert out == "recovered"
    assert calls == [0, 1, 2]
    assert waits == [2, 4]  # slept before attempts 1 and 2


async def test_async_exhausts_returns_default_with_last_error():
    waits: list[float] = []

    async def op(attempt):
        return Retry(error=f"boom{attempt}")

    out = await retry_with_backoff(
        op,
        max_attempts=3,
        on_exhausted="return",
        exhausted=lambda e: {"overall_score": 0.0, "error": f"failed after 3 retries: {e}"},
        sleep=_collect_async(waits),
    )
    assert out == {"overall_score": 0.0, "error": "failed after 3 retries: boom2"}
    assert waits == [2, 4, 8]  # slept after every attempt, including the last


async def test_async_exhausts_raises():
    async def op(attempt):
        return Retry(error="rate limited")

    with pytest.raises(RuntimeError, match="failed after 3 retries: rate limited"):
        await retry_with_backoff(
            op,
            max_attempts=3,
            on_exhausted="raise",
            exhausted=lambda e: RuntimeError(f"failed after 3 retries: {e}"),
            sleep=_collect_async([]),
        )


async def test_async_backoff_sequence_and_cap():
    waits: list[float] = []

    async def op(attempt):
        return Retry()

    await retry_with_backoff(
        op,
        max_attempts=8,
        exhausted=lambda e: None,
        sleep=_collect_async(waits),
    )
    # 2**(attempt+1) capped at 60
    assert waits == [2, 4, 8, 16, 32, 60, 60, 60]


async def test_async_operation_controlled_wait_overrides_policy():
    """sonnet_play uses a *different* backoff on its timeout/empty path
    (min(2**attempt, 30)); the operation supplies its own wait, overriding the policy."""
    waits: list[float] = []

    async def op(attempt):
        return Retry(error="timeout", wait=min(2**attempt, 30))

    await retry_with_backoff(
        op,
        max_attempts=8,
        exhausted=lambda e: None,
        sleep=_collect_async(waits),
    )
    assert waits == [1, 2, 4, 8, 16, 30, 30, 30]


# ── retry_with_backoff_sync ──────────────────────────────────────────────────


def test_sync_succeeds_first_try():
    out = retry_with_backoff_sync(
        lambda attempt: Success(42),
        max_attempts=5,
        exhausted=lambda e: -1,
        sleep=lambda w: None,
    )
    assert out == 42


def test_sync_succeeds_after_n():
    waits: list[float] = []

    def op(attempt):
        return Success("done") if attempt == 1 else Retry(error="x")

    out = retry_with_backoff_sync(
        op,
        max_attempts=4,
        exhausted=lambda e: None,
        sleep=waits.append,
    )
    assert out == "done"
    assert waits == [2]


def test_sync_exhausts_returns():
    waits: list[float] = []
    out = retry_with_backoff_sync(
        lambda attempt: Retry(error="t"),
        max_attempts=2,
        on_exhausted="return",
        exhausted=lambda e: {"overall_score": 0.0, "error": f"failed after 2 retries: {e}"},
        sleep=waits.append,
    )
    assert out == {"overall_score": 0.0, "error": "failed after 2 retries: t"}
    assert waits == [2, 4]


def test_default_backoff_matches_shared_policy():
    assert [DEFAULT_BACKOFF(a) for a in range(8)] == [2, 4, 8, 16, 32, 60, 60, 60]


def test_invalid_on_exhausted_raises():
    with pytest.raises(ValueError, match="on_exhausted"):
        retry_with_backoff_sync(
            lambda attempt: Retry(),
            max_attempts=1,
            on_exhausted="explode",
            exhausted=lambda e: None,
            sleep=lambda w: None,
        )


# ── parse_json_reply: characterization vs the four real parsers ──────────────

# Inline copies of the FOUR current parsers, captured from the source as-of this
# refactor. parse_json_reply must reproduce opus + bench exactly (default param);
# score.py / vastai are kept here only to document that they diverge and stay separate.

OPUS_DEFAULT = {"error": "parse_failed", "overall_score": 0.0}  # + raw_response added per-call
BENCH_DEFAULT = {"overall_score": 0.5, "error": "parse_failed"}  # + raw_response added per-call


def _opus_parse(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"error": "parse_failed", "overall_score": 0.0, "raw_response": text[:500]}


def _bench_parse(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {"overall_score": 0.5, "error": "parse_failed", "raw_response": text[:500]}


def _score_py_parse(content):
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"```json?\s*(.*?)```", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                score_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', match.group(1))
                return {
                    "overall_score": float(score_match.group(1)) if score_match else 0.5,
                    "truncated": True,
                }
        else:
            score_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', content)
            return {
                "overall_score": float(score_match.group(1)) if score_match else 0.5,
                "raw_response": content[:500],
            }


def _vastai_parse(content):
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"```json?\s*(.*?)```", content, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        score_match = re.search(r'"overall_score"\s*:\s*([\d.]+)', content)
        return {"overall_score": float(score_match.group(1)) if score_match else 0.5}


REPRESENTATIVE = [
    '{"overall_score": 0.8, "x": 1}',  # bare json
    '```json\n{"overall_score": 0.7}\n```',  # json-fenced
    '```\n{"overall_score": 0.6}\n```',  # plain fenced
    'Here is the score:\n{"overall_score": 0.9}\nThat is my answer.',  # trailing prose
    'Sure!\n```json\n{"overall_score": 0.5, "a": [1,2]}\n```\nDone.',  # fenced + prose
    "totally not json at all",  # malformed
    '```json\n{"overall_score": 0.4, "turn_scores": [{"sc',  # truncated fenced
    '{"overall_score": 0.3, "d": {"k": "v"}}',  # nested
]


def _opus_default(text):
    return {"error": "parse_failed", "overall_score": 0.0, "raw_response": text[:500]}


def _bench_default(text):
    return {"overall_score": 0.5, "error": "parse_failed", "raw_response": text[:500]}


@pytest.mark.parametrize("text", REPRESENTATIVE)
def test_parse_json_reply_matches_opus_site(text):
    assert parse_json_reply(text, default=_opus_default(text)) == _opus_parse(text)


@pytest.mark.parametrize("text", REPRESENTATIVE)
def test_parse_json_reply_matches_benchmark_local_site(text):
    assert parse_json_reply(text, default=_bench_default(text)) == _bench_parse(text)


def test_parsers_genuinely_diverge():
    """Documents WHY score.py / vastai are left distinct: the four parsers produce
    different output on the same input, so one shared parser cannot serve all four."""
    txt = "totally not json at all"
    outs = {
        "opus": _opus_parse(txt),
        "bench": _bench_parse(txt),
        "score": _score_py_parse(txt),
        "vastai": _vastai_parse(txt),
    }
    # all four distinct on the malformed default
    serialized = {json.dumps(v, sort_keys=True) for v in outs.values()}
    assert len(serialized) == 4

    trunc = '```json\n{"overall_score": 0.4, "turn_scores": [{"sc'
    # opus/bench fall to parse_failed; score/vastai recover 0.4 -> proves regex divergence
    assert _opus_parse(trunc).get("error") == "parse_failed"
    assert _bench_parse(trunc).get("error") == "parse_failed"
    assert _score_py_parse(trunc)["overall_score"] == 0.4
    assert _vastai_parse(trunc)["overall_score"] == 0.4


def test_parse_json_reply_truncates_default_payload():
    """raw_response is text[:500] in both opus and bench defaults."""
    long_bad = "x" * 700
    out = parse_json_reply(long_bad, default=_opus_default(long_bad))
    assert len(out["raw_response"]) == 500


# ── helpers ──────────────────────────────────────────────────────────────────


def _collect_async(bucket):
    async def _sleep(w):
        bucket.append(w)

    return _sleep
