"""Retrieval engine — a reusable, leaf-level RAG package.

``src/rag/`` is a **leaf**: it depends only on the standard library, ``numpy``,
and ``sentence-transformers``. It must not import the pipeline, the products
(web/telephony), any inference stage (vad/asr/llm/tts), the tools layer, the
benchmark harness, or the operator console — those higher layers import *from*
here. ``src.config`` is permitted only in :mod:`src.rag.__main__` (the CLI),
which resolves corpus/index paths from settings; the engine modules
(:mod:`~src.rag.embedder`, :mod:`~src.rag.index`, :mod:`~src.rag.retriever`)
take plain values and never touch config. The boundary is enforced by
``tests/test_modularity.py::test_rag_is_a_leaf``.

The capability is wired into the agent through :mod:`src.tools.knowledge_base`
(the tool adapter) and the existing :func:`src.providers.create_providers` seam,
so both Orb and the phone gateway inherit it without any pipeline changes.
"""

from __future__ import annotations

from src.rag.embedder import Embedder, get_embedder
from src.rag.index import Chunk, build_index, chunk_markdown
from src.rag.retriever import Hit, Retriever

__all__ = [
    "Embedder",
    "get_embedder",
    "Chunk",
    "chunk_markdown",
    "build_index",
    "Hit",
    "Retriever",
]
