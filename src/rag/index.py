"""Corpus chunking + index building.

Turns a markdown guide into a retrieval index: a float32 embedding matrix
(``index.npz``), the parallel chunk texts and sources (``chunks.json``), and a
``manifest.json`` recording the embedding model, corpus hash, dim, and count so
the retriever can fail loud on a stale index.

Chunking splits on markdown headings and derives a heading-path ``source``
(``"Not Cooling › Dirty condenser coils"``) so every retrieved passage is
self-citing. The top-level ``#`` document title is dropped from the path by
default (it's the same for every chunk and adds nothing for voice citations).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: Joiner between heading levels in a chunk ``source`` (U+203A single guillemet).
PATH_SEP = " › "

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")

# Chunk-size policy (word counts). Sections within this band become one chunk;
# larger sections split on paragraph boundaries; tiny sections merge upward.
DEFAULT_MIN_WORDS = 50
DEFAULT_MAX_WORDS = 250


@dataclass
class Chunk:
    """One retrievable unit: a passage and its heading-path citation."""

    text: str
    source: str


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def _word_count(text: str) -> int:
    return len(text.split())


def _heading_path(stack: list[tuple[int, str]], *, drop_h1: bool) -> str:
    """Render the current heading stack into a ``a › b › c`` source string."""
    titles = [t for (lvl, t) in stack if not (drop_h1 and lvl == 1)]
    if not titles and stack:
        # All headings filtered (e.g. content directly under the H1 title):
        # fall back to the deepest heading so the source is never empty.
        titles = [stack[-1][1]]
    return PATH_SEP.join(titles)


def _split_paragraphs(text: str, max_words: int) -> list[str]:
    """Greedily pack paragraphs of *text* into pieces of at most *max_words*."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for para in paras:
        pw = _word_count(para)
        if buf and buf_words + pw > max_words:
            pieces.append("\n\n".join(buf))
            buf, buf_words = [], 0
        buf.append(para)
        buf_words += pw
    if buf:
        pieces.append("\n\n".join(buf))
    return pieces or ([text.strip()] if text.strip() else [])


def chunk_markdown(
    text: str,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    drop_h1: bool = True,
) -> list[Chunk]:
    """Split markdown *text* into heading-scoped :class:`Chunk` objects.

    Algorithm:

    1. Walk the document, maintaining a heading stack. The body under each
       heading (until the next heading of any level) becomes a raw section
       tagged with its heading-path ``source``.
    2. Sections longer than *max_words* are split on blank-line paragraph
       boundaries; the ``source`` is preserved across the pieces.
    3. A section shorter than *min_words* is merged into the previous chunk
       (keeping that chunk's source), so stub sub-sections don't become noise.
    """
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    raw: list[Chunk] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            raw.append(Chunk(text=content, source=_heading_path(stack, drop_h1=drop_h1)))

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            flush()
            body.clear()
            level = len(m.group(1))
            title = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            body.append(line)
    flush()

    # Split oversized sections on paragraph boundaries.
    sized: list[Chunk] = []
    for ch in raw:
        if _word_count(ch.text) > max_words:
            for piece in _split_paragraphs(ch.text, max_words):
                sized.append(Chunk(text=piece, source=ch.source))
        else:
            sized.append(ch)

    # Merge tiny sections up into the previous chunk.
    merged: list[Chunk] = []
    for ch in sized:
        if merged and _word_count(ch.text) < min_words:
            prev = merged[-1]
            merged[-1] = Chunk(text=f"{prev.text}\n\n{ch.text}".strip(), source=prev.source)
        else:
            merged.append(ch)
    return merged


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

INDEX_FILE = "index.npz"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"


def corpus_sha256(text: str) -> str:
    """Stable hash of the corpus text — used to detect a stale index."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def contextualize(chunk: Chunk) -> str:
    """Text to embed for *chunk*: its heading path prepended to the body.

    Embedding ``"Not Cooling — Dirty condenser coils. <body>"`` instead of the
    bare body anchors each chunk to its symptom, which matches colloquial queries
    at the symptom level far better (measured on the eval set: top-1 60%→80%,
    recall@4 92%→100%, score separation 2–3×). The STORED chunk text is left
    unchanged — only what gets embedded is contextualized — so the agent still
    reads clean passages and the citation is still the ``source`` heading.
    """
    heading = chunk.source.replace(PATH_SEP.strip(), "—").strip()
    return f"{heading}. {chunk.text}" if heading else chunk.text


def build_index(corpus_path: str | Path, out_dir: str | Path, embedder) -> dict:
    """Chunk + embed *corpus_path* and write the index into *out_dir*.

    Writes three files (``index.npz``, ``chunks.json``, ``manifest.json``) and
    returns the manifest dict. Deterministic and safe to re-run. *embedder* is
    any object exposing ``embed(texts, *, is_query)`` and ``model_name``/``dim``
    (an :class:`~src.rag.embedder.Embedder` in production, a fake in tests).
    """
    corpus_path = Path(corpus_path)
    out_dir = Path(out_dir)
    text = corpus_path.read_text(encoding="utf-8")
    chunks = chunk_markdown(text)
    if not chunks:
        raise ValueError(f"corpus produced no chunks: {corpus_path}")

    matrix = embedder.embed([contextualize(c) for c in chunks], is_query=False).astype(np.float32)
    if matrix.shape[0] != len(chunks):
        raise ValueError(
            f"embedder returned {matrix.shape[0]} vectors for {len(chunks)} chunks"
        )

    manifest = {
        "model": getattr(embedder, "model_name", "unknown"),
        "corpus_sha": corpus_sha256(text),
        "dim": int(matrix.shape[1]),
        "count": int(matrix.shape[0]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / INDEX_FILE, matrix=matrix)
    (out_dir / CHUNKS_FILE).write_text(
        json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info(
        "Built index: %d chunks, dim=%d, model=%s -> %s",
        manifest["count"],
        manifest["dim"],
        manifest["model"],
        out_dir,
    )
    return manifest
