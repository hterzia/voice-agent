"""Shared best-effort JSONL append with size-based rotation.

Both diagnostics sinks (:mod:`src.diagnostics.turn_metrics` and
:mod:`src.diagnostics.infra_metrics`) append one JSON object per line to a log
on a host bind-mount.  Docker's ``max-size`` log cap only covers *container
stdout/stderr* — it does NOT bound app-written files, so an unbounded append
(the infra collector polls every few seconds, 24/7) grows without limit.

:func:`append_jsonl` is the single place that owns the open/serialise/append
logic, with cheap size-based rotation: once the active file exceeds a cap it is
renamed to ``<path>.1`` (keeping one generation) before the new line is written.

This module is stdlib-only by design — the diagnostics package is a leaf
(stdlib + numpy + httpx) and this helper sits below even that, touching only
the stdlib.  Like the rest of the package it is best-effort and never raises
into the caller: any I/O or serialisation failure degrades to a logged warning.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

# Default rotation threshold (~100 MB), overridable via env so the cap can be
# tuned per host (or lowered in tests).  Parsed best-effort: a non-integer value
# falls back to the default rather than raising at import time.
_DEFAULT_MAX_BYTES = 100 * 1024 * 1024
_MAX_BYTES_ENV = "VA_DIAG_LOG_MAX_BYTES"


def _max_bytes() -> int:
    """Resolve the rotation threshold from the environment (or the default)."""
    raw = os.environ.get(_MAX_BYTES_ENV)
    if raw is None:
        return _DEFAULT_MAX_BYTES
    try:
        value = int(raw)
    except (TypeError, ValueError):
        log.debug("%s=%r is not an int; using default", _MAX_BYTES_ENV, raw)
        return _DEFAULT_MAX_BYTES
    return value if value > 0 else _DEFAULT_MAX_BYTES


def _rotate(path: Path) -> None:
    """Rename ``path`` to ``path.1`` (replacing any prior ``.1``).

    One generation is plenty for debug logs — the ring buffer holds the recent
    window in-process; the file is a coarse historical tail.  Best-effort: a
    failed rotation just means the next append keeps growing the active file.

    Note: web and phone-gateway write the same bind-mounted file, each via its
    own process. The check-then-rotate is not cross-process locked, so at a
    rotation boundary two writers may both rotate and one generation of history
    can be dropped early. That is an accepted trade-off (the ring is the live
    window; cross-container file locking is more fragile than the loss).
    """
    rotated = path.with_name(path.name + ".1")
    try:
        os.replace(path, rotated)  # atomic; overwrites an existing .1
    except OSError as exc:
        log.debug("append_jsonl: rotation of %s failed: %s", path, exc)


def append_jsonl(path: Path, row: dict) -> None:
    """Append ``row`` as one compact JSON line to ``path``, rotating on size.

    Best-effort and never raises:
      - non-finite floats (NaN/Inf) are rejected by ``allow_nan=False`` and the
        row is dropped with a warning (a bare ``NaN`` token would corrupt the
        JSONL for any strict reader);
      - if the file already exceeds the rotation threshold it is rotated to
        ``<path>.1`` before writing, bounding the active file;
      - any OS / serialisation error degrades to a logged warning.
    """
    try:
        line = json.dumps(row, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        log.warning("append_jsonl: could not serialise row for %s: %s", path, exc)
        return

    try:
        if path.exists() and path.stat().st_size >= _max_bytes():
            _rotate(path)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        log.warning("append_jsonl: failed to write %s: %s", path, exc)
