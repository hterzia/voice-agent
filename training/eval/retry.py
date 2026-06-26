"""Shared retry policy + JSON-from-markdown parsing for the eval/scoring scripts.

Two helpers, both extracted to remove copy-paste from the scoring entrypoints
(`training/opus_score.py`, `training/sonnet_play.py`, `training/eval/benchmark_local.py`)
without changing any call site's observable behavior:

- ``retry_with_backoff`` — the exponential-backoff *loop policy* (attempt counting,
  sleeping, and the exhausted-behavior fork: return-a-default vs raise). The wrapped
  operation, the per-attempt wait, and the exhausted value are all caller-supplied, so
  each site keeps its exact retry/backoff/raise semantics.
- ``parse_json_reply`` — pulls a JSON object out of a possibly markdown-fenced LLM
  reply, with the failure-default dict as a parameter. This matches the *identical*
  parser shared by ``opus_score`` and ``benchmark_local`` (proven byte-identical except
  the default). The ``score.py`` / ``vastai_benchmark`` parsers use a different regex and
  produce different output shapes and are intentionally NOT routed through this helper.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

# ── Retry policy ─────────────────────────────────────────────────────────────


def DEFAULT_BACKOFF(attempt: int) -> float:
    """Shared backoff used by opus_score.score_with_opus and
    benchmark_local.score_conversation: 2s, 4s, 8s, 16s, 32s, capped at 60s."""
    return min(2 ** (attempt + 1), 60)


@dataclass(frozen=True)
class Success:
    """Operation finished — ``retry_with_backoff`` returns ``value`` immediately.

    A parse failure that still yields a result dict is a *success* (the original
    sites ``return`` the default-on-parse-fail dict without retrying), so callers
    wrap that in ``Success`` too.
    """

    value: Any


@dataclass(frozen=True)
class Retry:
    """Operation failed this attempt — sleep then try again.

    ``wait`` is the number of seconds to sleep before the next attempt. If ``None``,
    the policy's ``backoff(attempt)`` is used. ``error`` is carried forward so the
    exhausted handler can report the last failure.
    """

    error: Any = None
    wait: float | None = None


def _resolve_wait(outcome: Retry, attempt: int, backoff: Callable[[int], float]) -> float:
    return outcome.wait if outcome.wait is not None else backoff(attempt)


async def retry_with_backoff(
    operation: Callable[[int], Awaitable[Success | Retry]],
    *,
    max_attempts: int,
    on_exhausted: str = "return",
    exhausted: Callable[[Any], Any],
    backoff: Callable[[int], float] = DEFAULT_BACKOFF,
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> Any:
    """Run ``operation`` up to ``max_attempts`` times with exponential backoff (async).

    ``operation(attempt)`` (0-based) returns ``Success(value)`` to stop and return
    ``value``, or ``Retry(error=..., wait=...)`` to sleep and try again. After the last
    attempt is exhausted, ``exhausted(last_error)`` produces the final value, which is
    either returned (``on_exhausted="return"``) or raised (``on_exhausted="raise"``).
    """
    import asyncio

    _sleep = sleep or asyncio.sleep
    last_error: Any = None
    for attempt in range(max_attempts):
        outcome = await operation(attempt)
        if isinstance(outcome, Success):
            return outcome.value
        last_error = outcome.error
        await _sleep(_resolve_wait(outcome, attempt, backoff))
    return _finish(exhausted(last_error), on_exhausted)


def retry_with_backoff_sync(
    operation: Callable[[int], Success | Retry],
    *,
    max_attempts: int,
    on_exhausted: str = "return",
    exhausted: Callable[[Any], Any],
    backoff: Callable[[int], float] = DEFAULT_BACKOFF,
    sleep: Callable[[float], None] | None = None,
) -> Any:
    """Synchronous twin of :func:`retry_with_backoff` (for subprocess.run sites)."""
    import time

    _sleep = sleep or time.sleep
    last_error: Any = None
    for attempt in range(max_attempts):
        outcome = operation(attempt)
        if isinstance(outcome, Success):
            return outcome.value
        last_error = outcome.error
        _sleep(_resolve_wait(outcome, attempt, backoff))
    return _finish(exhausted(last_error), on_exhausted)


def _finish(value: Any, on_exhausted: str) -> Any:
    if on_exhausted == "raise":
        raise value
    if on_exhausted == "return":
        return value
    raise ValueError(f"on_exhausted must be 'return' or 'raise', got {on_exhausted!r}")


# ── JSON-from-markdown parsing (opus_score / benchmark_local shared parser) ───


def parse_json_reply(text: str, default: dict) -> dict:
    """Extract a JSON object from a possibly markdown-fenced LLM reply.

    Tries, in order: the whole string as JSON; the first ```/```json fenced ``{...}``
    block; the first bare ``{...}`` span. Returns ``default`` (caller-supplied, so each
    site keeps its own failure shape) if none parse.

    This reproduces the parser shared verbatim by ``opus_score.score_with_opus`` and
    ``benchmark_local.score_conversation``; ``default`` is the only thing that differed
    between them.
    """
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
        return default
