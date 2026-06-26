"""Dense top-k retriever over a prebuilt index.

Loads the index once into memory (``index.npz`` + ``chunks.json`` +
``manifest.json``) and answers ``search(query, k, min_score)`` with cosine
similarity (a dot product, since both the matrix rows and the query vector are
L2-normalized). The math is microseconds over ~150 chunks; the only real cost
is the query embedding forward-pass.

**Fail loud.** A missing index or a manifest/model mismatch raises at load time
with a "run ``python -m src.rag build``" message — a support line must never
silently serve stale or wrong data. The *tool* wraps :meth:`search` in
``asyncio.to_thread`` so the embed never blocks the orchestrator's event loop;
:meth:`search` itself is pure and synchronous.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.rag.index import CHUNKS_FILE, INDEX_FILE, MANIFEST_FILE

log = logging.getLogger(__name__)

_REBUILD_HINT = "run `python -m src.rag build` to (re)build it"


@dataclass
class Hit:
    """One retrieval result: passage text, its heading-path source, and score."""

    text: str
    source: str
    score: float


class Retriever:
    """In-memory dense retriever. Construct once; :meth:`search` is reentrant."""

    def __init__(self, index_dir: str | Path, embedder) -> None:
        self._dir = Path(index_dir)
        self._embedder = embedder
        self._matrix, self._chunks, self.manifest = self._load()

    # -- loading / validation ----------------------------------------------

    def _load(self) -> tuple[np.ndarray, list[dict], dict]:
        idx_path = self._dir / INDEX_FILE
        chunks_path = self._dir / CHUNKS_FILE
        manifest_path = self._dir / MANIFEST_FILE

        missing = [p.name for p in (idx_path, chunks_path, manifest_path) if not p.is_file()]
        if missing:
            raise IndexError(
                f"RAG index incomplete in {self._dir} (missing {', '.join(missing)}); "
                f"{_REBUILD_HINT}"
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        with np.load(idx_path) as data:
            matrix = np.asarray(data["matrix"], dtype=np.float32)

        # Structural integrity: matrix rows must line up with chunk records.
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError(
                f"RAG index corrupt: matrix {matrix.shape} vs {len(chunks)} chunks; "
                f"{_REBUILD_HINT}"
            )
        if int(manifest.get("dim", -1)) != matrix.shape[1]:
            raise ValueError(
                f"RAG index manifest dim {manifest.get('dim')} != matrix dim "
                f"{matrix.shape[1]}; {_REBUILD_HINT}"
            )

        # Model staleness: the query must be embedded by the same model the
        # corpus was, or scores are meaningless.
        model_name = getattr(self._embedder, "model_name", None)
        if model_name is not None and manifest.get("model") != model_name:
            raise ValueError(
                f"RAG index was built with model {manifest.get('model')!r} but the "
                f"retriever uses {model_name!r}; {_REBUILD_HINT}"
            )

        log.info(
            "Loaded RAG index: %d chunks, dim=%d, model=%s",
            matrix.shape[0],
            matrix.shape[1],
            manifest.get("model"),
        )
        return matrix, chunks, manifest

    # -- search -------------------------------------------------------------

    @property
    def count(self) -> int:
        return self._matrix.shape[0]

    def search(
        self, query: str, k: int = 4, min_score: float = 0.0
    ) -> tuple[list[Hit], float, float]:
        """Return ``(hits, embed_ms, search_ms)`` for *query*.

        ``hits`` are the up-to-*k* chunks scoring at least *min_score*, ordered
        by descending cosine similarity. Pure and synchronous — the caller is
        responsible for off-loading it (the tool uses ``asyncio.to_thread``).
        """
        if not query or not str(query).strip():
            return [], 0.0, 0.0

        t0 = time.perf_counter()
        qvec = self._embedder.embed([str(query)], is_query=True)[0]
        embed_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        scores = self._matrix @ qvec  # cosine (both sides L2-normalized)
        k = max(1, min(int(k), scores.shape[0]))
        # Partial top-k, then sort just those k by score descending.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        hits = [
            Hit(
                text=self._chunks[i]["text"],
                source=self._chunks[i]["source"],
                score=float(scores[i]),
            )
            for i in top_idx
            if float(scores[i]) >= min_score
        ]
        search_ms = (time.perf_counter() - t1) * 1000.0
        return hits, embed_ms, search_ms
