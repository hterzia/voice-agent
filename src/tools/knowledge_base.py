"""Knowledge-base tool — grounds answers in a document corpus via RAG.

A thin :class:`~src.tools.base.Tool` adapter over the :mod:`src.rag` engine. It
owns no retrieval logic; it validates the query, runs the (synchronous) search
**off the event loop** via ``asyncio.to_thread``, and formats the hits — each
prefixed with its heading-path source — into the plain text the LLM reads and
grounds on. The v1 corpus is the refrigerator troubleshooting guide, so the tool
is named ``lookup_fridge_guide``; pointing it at a second corpus is a second
tool with a second index, no engine change.

Retriever construction is a **process-level singleton** (one embedding model +
index shared across all per-call tool instances) built and **warmed at
provider-build time** by :func:`get_retriever`, so a missing/stale index fails
loud at startup rather than being swallowed by the registry's per-tool
``try/except`` (see :mod:`src.providers`). A support line with no guide should
fail to start, not answer ungrounded.
"""

from __future__ import annotations

import asyncio
import logging

from src.tools.base import ToolError
from src.tools.registry import register_tool

log = logging.getLogger(__name__)

_NO_HITS = (
    "I couldn't find anything specific about that in the troubleshooting guide. "
    "Could you describe the symptom a different way — for example what the fridge "
    "or freezer is doing?"
)


class KnowledgeBaseTool:
    """Look up troubleshooting steps from the support guide (RAG-backed)."""

    name = "lookup_fridge_guide"
    description = (
        "Look up refrigerator troubleshooting steps from the support guide. Use "
        "this whenever the caller describes a fridge or freezer symptom or asks "
        "how to fix something."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "the symptom or question to look up, in the caller's words",
            }
        },
        "required": ["query"],
    }

    def __init__(self, retriever, top_k: int = 4, min_score: float = 0.62) -> None:
        self._retriever = retriever
        self._top_k = int(top_k)
        self._min_score = float(min_score)
        #: Per-run metadata surfaced onto ``ToolCallingLLM.last_trace`` (the
        #: registry exposes it via ``tool_meta``): retrieval latency + the cited
        #: sources/scores. Reset at the start of every ``run``.
        self.last_meta: dict | None = None

    async def run(self, args: dict) -> str:
        self.last_meta = None
        query = (args or {}).get("query") or (args or {}).get("symptom")
        if not query or not str(query).strip():
            raise ToolError("no query was provided")
        query = str(query).strip()

        # The embed forward-pass is synchronous CPU work — never run it on the
        # orchestrator's event loop. Offload to a worker thread (the shared
        # SentenceTransformer is safe to call concurrently).
        hits, embed_ms, search_ms = await asyncio.to_thread(
            self._retriever.search, query, self._top_k, self._min_score
        )
        latency_ms = round(embed_ms + search_ms, 2)
        self.last_meta = {
            "latency_ms": latency_ms,
            "sources": [{"source": h.source, "score": round(h.score, 4)} for h in hits],
        }

        if not hits:
            log.info("lookup_fridge_guide(%r) -> no hits (%.1fms)", query, latency_ms)
            return _NO_HITS

        lines = ["From the troubleshooting guide:"]
        for h in hits:
            lines.append(f"[{h.source}] {h.text}")
        log.info(
            "lookup_fridge_guide(%r) -> %d hits %s (%.1fms)",
            query,
            len(hits),
            [s["source"] for s in self.last_meta["sources"]],
            latency_ms,
        )
        return "\n".join(lines)

    async def aclose(self) -> None:
        """No-op — the retriever/embedder are shared process-level singletons."""
        return None


# ---------------------------------------------------------------------------
# Process-level retriever singleton + tool factory
# ---------------------------------------------------------------------------

_RETRIEVER_CACHE: dict[tuple, object] = {}


def get_retriever(rag_cfg):
    """Return the shared :class:`~src.rag.retriever.Retriever` for *rag_cfg*.

    Builds the embedder + retriever once per ``(model, device, index_dir)`` and
    calls ``warmup()`` so the embedding model loads and the index is validated
    **here** — eagerly and loudly. Raises on a missing/stale index or a model
    load failure; the caller (provider seam) lets that propagate so startup
    fails visibly rather than silently dropping the tool.
    """
    if rag_cfg is None:
        raise ToolError("the fridge guide is not configured (tools.rag missing)")
    # Imported lazily so importing this module never pulls in sentence-transformers.
    from src.rag.embedder import get_embedder
    from src.rag.retriever import Retriever

    key = (rag_cfg.embedding_model, rag_cfg.device, str(rag_cfg.index_dir))
    retriever = _RETRIEVER_CACHE.get(key)
    if retriever is None:
        embedder = get_embedder(rag_cfg.embedding_model, rag_cfg.device, rag_cfg.query_prefix)
        embedder.warmup()  # load model + run a tiny encode (fail loud here)
        retriever = Retriever(rag_cfg.index_dir, embedder)  # validate index (fail loud here)
        _RETRIEVER_CACHE[key] = retriever
        log.info("RAG retriever ready: %s", retriever.manifest)
    return retriever


def _reset_retriever_cache() -> None:
    """Clear the retriever singleton cache. Test-only helper."""
    _RETRIEVER_CACHE.clear()


def _build_knowledge_base_tool(config=None) -> KnowledgeBaseTool:
    """Tool factory: read ``config.rag`` and build the tool over the singleton."""
    rag_cfg = getattr(config, "rag", None)
    retriever = get_retriever(rag_cfg)
    top_k = getattr(rag_cfg, "top_k", 4)
    min_score = getattr(rag_cfg, "min_score", 0.62)
    return KnowledgeBaseTool(retriever, top_k=top_k, min_score=min_score)


# Self-register with the tool registry.
register_tool("lookup_fridge_guide", _build_knowledge_base_tool)
