#!/usr/bin/env python3
"""Retrieval-quality eval / regression harness for the fridge knowledge base.

Measures how well the knowledge-base retriever ranks the right *symptom* section
for colloquial caller phrasings. Run it after any change to the corpus, chunking,
embedding model, or threshold to confirm retrieval didn't regress.

    # measure the DEPLOYED index (production Retriever + the configured model):
    python scripts/rag_eval.py

    # experiment with a different embedding model (re-embeds the corpus in-memory):
    python scripts/rag_eval.py --model BAAI/bge-large-en-v1.5 --context-chunks
    python scripts/rag_eval.py --model BAAI/bge-base-en-v1.5 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2

Relevance is judged at the SYMPTOM level (the part of the source heading before
'›'): the agent walks the caller through the right symptom section, so a hit from
the right symptom anywhere in the top-k is what matters. Metrics: top-1 accuracy,
recall@k, MRR; plus on/off-corpus score separation for the threshold.

History (this corpus): bge-small plain = 60% top-1 / 92% recall@4; bge-base +
contextualized chunks (DEPLOYED) = 80% / 100%. Rerankers and the bge query prefix
both regressed top-1 and were rejected.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", "/mnt/nvme_fast/resources/models/hf-cache")
INDEX_DIR = ROOT / "data" / "knowledge" / "index"

# (query, [acceptable top-level symptoms]) — colloquial, the hard cases.
EVAL = [
    ("my fridge isn't getting cold", ["Not Cooling", "Fridge Warm but Freezer Cold"]),
    ("the refrigerator is warm inside", ["Not Cooling", "Fridge Warm but Freezer Cold"]),
    ("food keeps spoiling in my fridge", ["Not Cooling", "Fridge Warm but Freezer Cold", "Odors"]),
    ("my freezer isn't freezing", ["Freezer Not Freezing"]),
    ("ice cream is soft in the freezer", ["Freezer Not Freezing", "Not Cooling"]),
    ("the freezer is cold but the fridge is warm", ["Fridge Warm but Freezer Cold"]),
    ("there's water pooling under the crisper drawer", ["Leaking Water"]),
    ("water is leaking onto my floor from the fridge", ["Leaking Water"]),
    ("my fridge is making a loud buzzing noise", ["Loud or Noisy"]),
    ("the refrigerator is really noisy lately", ["Loud or Noisy"]),
    ("the ice maker stopped working", ["Ice Maker Not Working"]),
    ("no ice is coming out", ["Ice Maker Not Working", "Water Dispenser Issues"]),
    ("there's frost building up in my freezer", ["Frost or Ice Buildup", "Freezer Not Freezing"]),
    ("ice is building up on the back wall of the freezer", ["Frost or Ice Buildup", "Freezer Not Freezing"]),
    ("my fridge runs all the time and never shuts off", ["Running Constantly"]),
    ("the compressor seems to run constantly", ["Running Constantly"]),
    ("the fridge door won't close properly", ["Door Won't Seal"]),
    ("the door seal looks loose", ["Door Won't Seal"]),
    ("the water dispenser isn't giving any water", ["Water Dispenser Issues", "Ice Maker Not Working"]),
    ("my fridge smells really bad inside", ["Odors"]),
    ("there's a foul odor in my refrigerator", ["Odors"]),
    ("the light inside my fridge won't turn on", ["Interior Light Out"]),
    ("my refrigerator is completely dead, no power", ["No Power or Completely Dead"]),
    ("the fridge won't turn on at all", ["No Power or Completely Dead"]),
    ("it's warm and making a loud noise", ["Not Cooling", "Loud or Noisy", "Fridge Warm but Freezer Cold"]),
]
OFF_CORPUS = ["what's the capital of France", "how do I change a flat tire", "what time is it right now"]


def symptom(src: str) -> str:
    return src.split("›")[0].strip()


def _report(label, ranked_syms, top_scores, off_scores, k):
    n = len(EVAL)
    top1 = sum(1 for syms, (_, exp) in zip(ranked_syms, EVAL, strict=True) if syms and syms[0] in exp)
    hits = [next((r for r, s in enumerate(syms, 1) if s in exp), None)
            for syms, (_, exp) in zip(ranked_syms, EVAL, strict=True)]
    recall = sum(1 for h in hits if h)
    mrr = sum(1.0 / h for h in hits if h) / n
    print(f"{label}")
    print(f"  top-1: {top1}/{n} ({100*top1//n}%)   recall@{k}: {recall}/{n} ({100*recall//n}%)   MRR: {mrr:.3f}")
    for (q, exp), syms, h in zip(EVAL, ranked_syms, hits, strict=True):
        if not h:
            print(f"    MISS {q!r}  expected {exp} | got {syms[:3]}")
    if off_scores:
        print(f"  score separation: lowest on-corpus {min(top_scores):.3f} | "
              f"highest off-corpus {max(off_scores):.3f}  -> gap {min(top_scores)-max(off_scores):+.3f}")


def run_deployed(k):
    """Measure the actual deployed index via the production Retriever."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.config import load_settings
    from src.rag.embedder import get_embedder
    from src.rag.retriever import Retriever

    rag = load_settings().tools.rag
    emb = get_embedder(rag.embedding_model, rag.device)
    r = Retriever(str(INDEX_DIR), emb)
    ranked, top_scores = [], []
    for q, _ in EVAL:
        hits, _, _ = r.search(q, k, -1.0)
        ranked.append([symptom(h.source) for h in hits])
        top_scores.append(hits[0].score if hits else 0.0)
    off = [r.search(q, 1, -1.0)[0][0].score for q in OFF_CORPUS]
    _report(f"DEPLOYED index  model={rag.embedding_model}  min_score={rag.min_score}  k={k}",
            ranked, top_scores, off, k)


def run_experiment(model, prefix, k, reranker, pool, context):
    """Re-embed the corpus in-memory with a candidate model/config (tuning)."""
    from sentence_transformers import SentenceTransformer

    chunks = json.load(open(INDEX_DIR / "chunks.json"))
    txt = [c["text"] for c in chunks]
    src = [c["source"] for c in chunks]
    emb_txt = [f"{c['source'].replace('›', '—')}. {c['text']}" for c in chunks] if context else txt
    m = SentenceTransformer(model, device="cpu")

    def enc(items, q):
        items = [prefix + t for t in items] if (q and prefix) else items
        v = np.asarray(m.encode(items, convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)

    cmat = enc(emb_txt, False)
    rr = None
    if reranker:
        from sentence_transformers import CrossEncoder
        rr = CrossEncoder(reranker, device="cpu")

    def rank(q):
        order = np.argsort(-(cmat @ enc([q], True)[0]))
        if rr is not None:
            cand = order[:pool]
            order = cand[np.argsort(-np.asarray(rr.predict([(q, txt[i]) for i in cand])))]
        return order

    ranked = [[symptom(src[i]) for i in rank(q)[:k]] for q, _ in EVAL]
    on = [float((cmat @ enc([q], True)[0]).max()) for q, _ in EVAL]
    off = [float((cmat @ enc([q], True)[0]).max()) for q in OFF_CORPUS]
    label = f"EXPERIMENT  model={model}  prefix={'on' if prefix else 'off'}  k={k}"
    label += f"  context={'on' if context else 'off'}" + (f"  reranker={reranker}" if rr else "")
    _report(label, ranked, on, off if not rr else [], k)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--model", default="", help="re-embed with this model (experiment mode)")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--context-chunks", action="store_true")
    ap.add_argument("--reranker", default="")
    ap.add_argument("--rerank-pool", type=int, default=10)
    args = ap.parse_args()
    if args.model:
        run_experiment(args.model, args.prefix, args.k, args.reranker, args.rerank_pool, args.context_chunks)
    else:
        run_deployed(args.k)


if __name__ == "__main__":
    main()
