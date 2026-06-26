"""Sentence-embedding wrapper around ``sentence-transformers``.

Thin, dependency-light shim over a ``SentenceTransformer`` model (default
``BAAI/bge-small-en-v1.5``, ~130 MB, auto-downloaded to the HF cache on first
use). Two design points that matter for a long-running serving process:

* **Process-level singleton.** :func:`get_embedder` returns one shared
  :class:`Embedder` per ``(model_name, device)``. Each phone call builds its own
  provider stack (and therefore its own tool instance); without sharing we'd
  load N copies of the model into RAM and pay N cold starts on a box already
  running ASR + TTS + LLM. The underlying ``SentenceTransformer`` is stateless
  per ``encode()`` call, so the shared model is safe to call concurrently from
  worker threads (the tool offloads ``search`` via ``asyncio.to_thread``).
* **Lazy + explicit warmup.** The model is constructed on the first
  :meth:`embed`/:meth:`warmup`/``dim`` access — never at import — so importing
  this module is cheap and never downloads anything. The serving seam calls
  :meth:`warmup` at startup so the first real query doesn't pay the load.

The query prefix (an s2p instruction such as bge's *"Represent this sentence
for searching relevant passages: "*) is **configurable** and applied to queries
only when non-empty; it is never applied to corpus chunks. Whether it helps is
corpus-dependent, so it is calibrated empirically (see ``python -m src.rag
query --no-prefix``), not assumed.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

#: Default embedding model — small, fast, strong on short-passage retrieval.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _load_sentence_transformer(model_name: str, device: str):
    """Construct the underlying ``SentenceTransformer`` (import kept local).

    Isolated in a module function so (a) importing this module never requires
    ``sentence-transformers`` and (b) unit tests can monkeypatch it to a fake,
    keeping the model out of CI entirely.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """Return *vecs* with each row scaled to unit L2 norm (zero rows untouched)."""
    vecs = np.asarray(vecs, dtype=np.float32)
    if vecs.ndim != 2:
        vecs = vecs.reshape(1, -1) if vecs.ndim == 1 else vecs
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vecs / norms).astype(np.float32)


class Embedder:
    """Lazy wrapper producing L2-normalized embeddings (cosine == dot product).

    Construct via :func:`get_embedder` to share one instance per
    ``(model_name, device)`` across the process. The model loads on first use.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        query_prefix: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = device
        #: Prepended to queries only when non-empty; never to corpus chunks.
        self.query_prefix = query_prefix or ""
        self._model = None

    # -- model lifecycle ----------------------------------------------------

    def _ensure(self):
        if self._model is None:
            log.info("Loading embedding model %s on %s", self.model_name, self.device)
            self._model = _load_sentence_transformer(self.model_name, self.device)
        return self._model

    @property
    def loaded(self) -> bool:
        """True once the underlying model has been constructed."""
        return self._model is not None

    def warmup(self) -> None:
        """Construct the model (and run a tiny encode) so the first real call is hot."""
        self._ensure()
        # A throwaway encode forces tokenizer/weight init beyond bare construction.
        self.embed(["warmup"], is_query=False)

    @property
    def dim(self) -> int:
        """Embedding dimensionality (loads the model if needed)."""
        model = self._ensure()
        return int(model.get_sentence_embedding_dimension())

    # -- encoding -----------------------------------------------------------

    def embed(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        """Embed *texts* into an L2-normalized ``float32`` matrix ``[len(texts), dim]``.

        ``is_query`` selects whether :attr:`query_prefix` is prepended — applied
        to queries only, and only when the prefix is non-empty. Corpus chunks
        (``is_query=False``) are always embedded verbatim.
        """
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        if is_query and self.query_prefix:
            items = [f"{self.query_prefix}{t}" for t in items]
        model = self._ensure()
        raw = model.encode(items, convert_to_numpy=True, normalize_embeddings=False)
        return _l2_normalize(np.asarray(raw, dtype=np.float32))


# ---------------------------------------------------------------------------
# Process-level singleton
# ---------------------------------------------------------------------------

_EMBEDDER_CACHE: dict[tuple[str, str], Embedder] = {}


def get_embedder(
    model_name: str = DEFAULT_MODEL,
    device: str = "cpu",
    query_prefix: str = "",
) -> Embedder:
    """Return the shared :class:`Embedder` for ``(model_name, device)``.

    One instance per ``(model_name, device)`` is cached for the process lifetime.
    The (cheap, model-independent) :attr:`~Embedder.query_prefix` is refreshed on
    each call so the latest configured/CLI value wins without reloading the model.
    """
    key = (model_name, device)
    emb = _EMBEDDER_CACHE.get(key)
    if emb is None:
        emb = Embedder(model_name, device, query_prefix)
        _EMBEDDER_CACHE[key] = emb
    else:
        emb.query_prefix = query_prefix or ""
    return emb


def _reset_embedder_cache() -> None:
    """Clear the singleton cache. Test-only helper."""
    _EMBEDDER_CACHE.clear()
