"""``python -m src.rag`` — build and query the retrieval index.

This is the only module in :mod:`src.rag` permitted to import :mod:`src.config`:
it resolves the corpus/index paths and embedding settings from the app config
(``tools.rag``) and hands plain values to the engine. The engine modules stay
config-free and reusable.

Usage::

    python -m src.rag build                       # (re)build the index
    python -m src.rag query "fridge is warm"      # top-k hits + sources + scores
    python -m src.rag query "fridge is warm" --no-prefix   # disable query prefix
    python -m src.rag query "..." -k 6 --min-score 0.2     # override retrieval

The ``query`` subcommand is the calibration/smoke tool: run it with and without
``--no-prefix`` over representative questions to choose ``min_score`` and
``query_prefix`` from the observed on- vs off-corpus score separation.
"""

from __future__ import annotations

import argparse
import sys
import time

from src.config import load_settings
from src.rag.embedder import get_embedder
from src.rag.index import build_index
from src.rag.retriever import Retriever


def _rag_config():
    """Resolve the ``tools.rag`` config sub-model (with helpful errors)."""
    cfg = load_settings()
    rag = getattr(getattr(cfg, "tools", None), "rag", None)
    if rag is None:
        print("No tools.rag config found in settings.yaml", file=sys.stderr)
        raise SystemExit(2)
    return rag


def _cmd_build(_args) -> int:
    rag = _rag_config()
    embedder = get_embedder(rag.embedding_model, rag.device, rag.query_prefix)
    print(f"Embedding model: {rag.embedding_model} (device={rag.device})")
    print(f"Corpus:          {rag.corpus_path}")
    print(f"Index out:       {rag.index_dir}")
    t0 = time.perf_counter()
    manifest = build_index(rag.corpus_path, rag.index_dir, embedder)
    dt = time.perf_counter() - t0
    print(
        f"Built {manifest['count']} chunks (dim={manifest['dim']}) in {dt:.1f}s\n"
        f"corpus_sha={manifest['corpus_sha'][:12]}…"
    )
    return 0


def _cmd_query(args) -> int:
    rag = _rag_config()
    prefix = "" if args.no_prefix else rag.query_prefix
    embedder = get_embedder(rag.embedding_model, rag.device, prefix)
    retriever = Retriever(rag.index_dir, embedder)

    k = args.k if args.k is not None else rag.top_k
    min_score = args.min_score if args.min_score is not None else rag.min_score
    hits, embed_ms, search_ms = retriever.search(args.text, k=k, min_score=min_score)

    prefix_note = "off" if not prefix else f"on ({prefix!r})"
    print(f'query: "{args.text}"   [prefix={prefix_note}, k={k}, min_score={min_score}]')
    print(f"retrieval: embed {embed_ms:.1f}ms + search {search_ms:.2f}ms = {embed_ms + search_ms:.1f}ms")
    if not hits:
        print("  (no hits above min_score)")
        return 0
    for i, h in enumerate(hits, 1):
        snippet = " ".join(h.text.split())
        if len(snippet) > 140:
            snippet = snippet[:137] + "…"
        print(f"  {i}. [{h.score:.3f}] {h.source}")
        print(f"        {snippet}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.rag", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build", help="(re)build the index from the configured corpus")

    q = sub.add_parser("query", help="search the index and print hits + scores")
    q.add_argument("text", help="the query string (the caller's words)")
    q.add_argument("--no-prefix", action="store_true", help="disable the query prefix")
    q.add_argument("-k", type=int, default=None, help="top-k override (default: config top_k)")
    q.add_argument(
        "--min-score", type=float, default=None, help="min cosine score (default: config min_score)"
    )

    args = parser.parse_args(argv)
    if args.cmd == "build":
        return _cmd_build(args)
    if args.cmd == "query":
        return _cmd_query(args)
    parser.error(f"unknown command {args.cmd!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
