"""Unit tests for the RAG capability — engine, tool adapter, config, persona.

All external models are mocked: the embedding model never loads and nothing is
downloaded in CI. The engine is exercised with a hand-built tiny index + a fake
embedder; the tool with a fake retriever.
"""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from src.rag import embedder as embedder_mod
from src.rag.embedder import Embedder, get_embedder
from src.rag.index import (
    CHUNKS_FILE,
    INDEX_FILE,
    MANIFEST_FILE,
    build_index,
    chunk_markdown,
    corpus_sha256,
)
from src.rag.retriever import Hit, Retriever
from src.tools.base import ToolError

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeST:
    """Stand-in for SentenceTransformer: deterministic, no model, dim=4."""

    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=False):
        self.encode_calls.append(list(texts))
        # A simple deterministic embedding: [len, #vowels, #spaces, 1.0].
        rows = []
        for t in texts:
            vowels = sum(c in "aeiou" for c in t.lower())
            rows.append([float(len(t)), float(vowels), float(t.count(" ")), 1.0])
        return np.array(rows, dtype=np.float32)

    def get_sentence_embedding_dimension(self) -> int:
        return 4


class FakeEmbedder:
    """Embedder-level fake (skips SentenceTransformer entirely)."""

    model_name = "fake-model"

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.query_calls: list[str] = []

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts, *, is_query: bool) -> np.ndarray:
        if is_query:
            self.query_calls.extend(texts)
        rows = []
        for i, t in enumerate(texts):
            v = np.zeros(self._dim, dtype=np.float32)
            v[i % self._dim] = 1.0
            v[(len(t)) % self._dim] += 0.5
            rows.append(v)
        m = np.array(rows, dtype=np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return (m / n).astype(np.float32)


@pytest.fixture(autouse=True)
def _reset_caches():
    """Each test starts with empty embedder/retriever singletons."""
    embedder_mod._reset_embedder_cache()
    from src.tools import knowledge_base

    knowledge_base._reset_retriever_cache()
    yield
    embedder_mod._reset_embedder_cache()
    knowledge_base._reset_retriever_cache()


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


def test_embedder_is_lazy(monkeypatch):
    """The model is not constructed until first embed()/warmup()/dim."""
    built = {"n": 0}

    def fake_load(name, device):
        built["n"] += 1
        return FakeST()

    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", fake_load)
    emb = Embedder("m", "cpu")
    assert emb.loaded is False
    assert built["n"] == 0  # construction did not load the model
    emb.warmup()
    assert emb.loaded is True
    assert built["n"] == 1


def test_get_embedder_singleton(monkeypatch):
    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", lambda n, d: FakeST())
    a = get_embedder("BAAI/bge-small-en-v1.5", "cpu")
    b = get_embedder("BAAI/bge-small-en-v1.5", "cpu")
    assert a is b  # same (model, device) → same instance
    c = get_embedder("other-model", "cpu")
    assert c is not a  # different key → different instance


def test_get_embedder_refreshes_prefix(monkeypatch):
    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", lambda n, d: FakeST())
    a = get_embedder("m", "cpu", "PFX: ")
    assert a.query_prefix == "PFX: "
    b = get_embedder("m", "cpu", "")  # same instance, prefix refreshed
    assert b is a and b.query_prefix == ""


def test_embedder_query_prefix_applied_to_queries_only(monkeypatch):
    st = FakeST()
    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", lambda n, d: st)
    emb = Embedder("m", "cpu", query_prefix="Q: ")
    emb.embed(["hello"], is_query=True)
    emb.embed(["world"], is_query=False)
    assert st.encode_calls[0] == ["Q: hello"]  # prefix on query
    assert st.encode_calls[1] == ["world"]  # never on corpus chunk


def test_embedder_empty_prefix_never_prepends(monkeypatch):
    st = FakeST()
    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", lambda n, d: st)
    emb = Embedder("m", "cpu", query_prefix="")
    emb.embed(["hi"], is_query=True)
    assert st.encode_calls[0] == ["hi"]  # empty prefix → unchanged


def test_embedder_normalizes_rows(monkeypatch):
    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", lambda n, d: FakeST())
    emb = Embedder("m", "cpu")
    vecs = emb.embed(["abc", "defgh"], is_query=False)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert vecs.dtype == np.float32


def test_embedder_empty_input(monkeypatch):
    monkeypatch.setattr(embedder_mod, "_load_sentence_transformer", lambda n, d: FakeST())
    emb = Embedder("m", "cpu")
    out = emb.embed([], is_query=False)
    assert out.shape == (0, 4)


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

TINY_MD = """\
# Guide Title

Intro paragraph under the title.

## Not Cooling

A short symptom intro.

### Dirty condenser coils

The condenser coils shed heat. Vacuum them every six months to keep the fridge
cooling well and prevent the compressor from overheating during normal use.

### Tiny note

Too small.

## Leaking Water

### Clogged defrost drain

Melt-water backs up when the drain clogs. Flush it with warm water and clear the
hole with a pipe cleaner until the water drains freely again.
"""


def test_chunk_heading_paths_drop_h1():
    chunks = chunk_markdown(TINY_MD, min_words=3, max_words=250)
    sources = [c.source for c in chunks]
    assert "Not Cooling › Dirty condenser coils" in sources
    assert "Leaking Water › Clogged defrost drain" in sources
    # H1 title is dropped from the path; intro under it falls back to the title.
    assert not any(s.startswith("Guide Title › ") for s in sources)


def test_chunk_tiny_section_merges_up():
    chunks = chunk_markdown(TINY_MD, min_words=5, max_words=250)
    # "Tiny note" (2 words) is below min_words → merged into the previous chunk,
    # so it never appears as its own source.
    assert all(c.source != "Not Cooling › Tiny note" for c in chunks)
    merged = next(c for c in chunks if c.source == "Not Cooling › Dirty condenser coils")
    assert "Too small." in merged.text


def test_chunk_oversized_splits_on_paragraphs():
    big = "# T\n\n## Big\n\n" + "\n\n".join(f"Paragraph {i} has several words here." for i in range(20))
    chunks = chunk_markdown(big, min_words=1, max_words=20)
    big_chunks = [c for c in chunks if c.source == "Big"]
    assert len(big_chunks) > 1  # split into multiple pieces
    for c in big_chunks:
        assert len(c.text.split()) <= 20 or "\n\n" not in c.text


def test_chunk_source_never_empty():
    chunks = chunk_markdown(TINY_MD)
    assert all(c.source for c in chunks)


# ---------------------------------------------------------------------------
# build_index
# ---------------------------------------------------------------------------


def test_build_index_writes_files_and_manifest(tmp_path):
    corpus = tmp_path / "corpus.md"
    corpus.write_text(TINY_MD, encoding="utf-8")
    out = tmp_path / "index"
    emb = FakeEmbedder(dim=4)
    manifest = build_index(corpus, out, emb)

    assert (out / INDEX_FILE).is_file()
    assert (out / CHUNKS_FILE).is_file()
    assert (out / MANIFEST_FILE).is_file()

    assert manifest["model"] == "fake-model"
    assert manifest["dim"] == 4
    assert manifest["corpus_sha"] == corpus_sha256(TINY_MD)
    chunks = json.loads((out / CHUNKS_FILE).read_text())
    assert manifest["count"] == len(chunks)
    with np.load(out / INDEX_FILE) as data:
        assert data["matrix"].shape == (len(chunks), 4)


def test_build_index_empty_corpus_raises(tmp_path):
    corpus = tmp_path / "empty.md"
    corpus.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        build_index(corpus, tmp_path / "idx", FakeEmbedder())


def test_build_index_contextualizes_embedding_keeps_stored_text_plain(tmp_path):
    """Embeds heading-prefixed text (better symptom-level retrieval) but stores the
    plain passage so the agent reads clean text and the citation stays the source."""
    from src.rag.index import Chunk, contextualize

    # contextualize(): heading prepended, '›' -> '—', chunk.text itself untouched.
    c = Chunk(text="Dust blocks airflow.", source="Not Cooling › Dirty coils")
    assert contextualize(c) == "Not Cooling — Dirty coils. Dust blocks airflow."
    assert c.text == "Dust blocks airflow."

    captured: list[str] = []

    class CapturingEmbedder:
        model_name = "fake"
        dim = 4

        def embed(self, texts, *, is_query):
            if not is_query:
                captured.extend(texts)
            return np.zeros((len(texts), 4), dtype=np.float32)

    corpus = tmp_path / "c.md"
    corpus.write_text(
        "# Guide\n\n## Not Cooling\n\n"
        + ("The fridge stays warm because airflow is blocked. " * 8),
        encoding="utf-8",
    )
    out = tmp_path / "idx"
    build_index(corpus, out, CapturingEmbedder())
    stored = json.loads((out / CHUNKS_FILE).read_text())
    assert stored and all(not s["text"].startswith("Not Cooling") for s in stored)  # plain
    assert captured and all(t.startswith("Not Cooling") for t in captured)  # contextualized


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


def _build_tiny_index(tmp_path, *, model="fake-model", dim=3):
    """Hand-build a 3-chunk index with known vectors for deterministic search."""
    out = tmp_path / "index"
    out.mkdir(parents=True, exist_ok=True)
    matrix = np.array(
        [
            [1.0, 0.0, 0.0],  # chunk 0
            [0.0, 1.0, 0.0],  # chunk 1
            [0.70710677, 0.70710677, 0.0],  # chunk 2 (between 0 and 1)
        ],
        dtype=np.float32,
    )
    chunks = [
        {"text": "cooling text", "source": "Not Cooling › Coils"},
        {"text": "leak text", "source": "Leaking Water › Drain"},
        {"text": "mixed text", "source": "Both › Mixed"},
    ]
    np.savez(out / INDEX_FILE, matrix=matrix)
    (out / CHUNKS_FILE).write_text(json.dumps(chunks), encoding="utf-8")
    (out / MANIFEST_FILE).write_text(
        json.dumps({"model": model, "corpus_sha": "x", "dim": dim, "count": 3}),
        encoding="utf-8",
    )
    return out


class _QueryEmbedder:
    """Returns a fixed query vector so search results are deterministic."""

    model_name = "fake-model"

    def __init__(self, qvec, dim=3):
        self._q = np.array(qvec, dtype=np.float32)
        self._dim = dim

    @property
    def dim(self):
        return self._dim

    def embed(self, texts, *, is_query):
        v = self._q / (np.linalg.norm(self._q) or 1.0)
        return np.array([v], dtype=np.float32)


def test_retriever_topk_ordering(tmp_path):
    out = _build_tiny_index(tmp_path)
    # Query aligned with chunk 0; chunk 2 partially aligned; chunk 1 orthogonal.
    r = Retriever(out, _QueryEmbedder([1.0, 0.0, 0.0]))
    hits, embed_ms, search_ms = r.search("q", k=3, min_score=-1.0)
    assert [h.source for h in hits] == [
        "Not Cooling › Coils",
        "Both › Mixed",
        "Leaking Water › Drain",
    ]
    assert hits[0].score > hits[1].score > hits[2].score
    assert isinstance(embed_ms, float) and isinstance(search_ms, float)


def test_retriever_min_score_filters(tmp_path):
    out = _build_tiny_index(tmp_path)
    r = Retriever(out, _QueryEmbedder([1.0, 0.0, 0.0]))
    hits, _, _ = r.search("q", k=3, min_score=0.8)
    # Only chunk 0 (score 1.0) clears 0.8; chunk 2 (~0.707) is filtered.
    assert [h.source for h in hits] == ["Not Cooling › Coils"]


def test_retriever_k_caps_results(tmp_path):
    out = _build_tiny_index(tmp_path)
    r = Retriever(out, _QueryEmbedder([1.0, 0.0, 0.0]))
    hits, _, _ = r.search("q", k=1, min_score=-1.0)
    assert len(hits) == 1


def test_retriever_empty_query_returns_nothing(tmp_path):
    out = _build_tiny_index(tmp_path)
    r = Retriever(out, _QueryEmbedder([1.0, 0.0, 0.0]))
    hits, embed_ms, search_ms = r.search("   ", k=3, min_score=0.0)
    assert hits == [] and embed_ms == 0.0 and search_ms == 0.0


def test_retriever_missing_index_fails_loud(tmp_path):
    with pytest.raises(IndexError, match="src.rag build"):
        Retriever(tmp_path / "does_not_exist", _QueryEmbedder([1, 0, 0]))


def test_retriever_model_mismatch_fails_loud(tmp_path):
    out = _build_tiny_index(tmp_path, model="some-other-model")
    with pytest.raises(ValueError, match="model"):
        Retriever(out, _QueryEmbedder([1, 0, 0]))  # embedder model_name = fake-model


def test_retriever_dim_mismatch_fails_loud(tmp_path):
    out = _build_tiny_index(tmp_path, dim=99)  # manifest dim != matrix dim (3)
    with pytest.raises(ValueError, match="dim"):
        Retriever(out, _QueryEmbedder([1, 0, 0]))


# ---------------------------------------------------------------------------
# Tool adapter (mock retriever)
# ---------------------------------------------------------------------------


class FakeRetriever:
    """Records the thread search ran on; returns scripted hits + latency."""

    def __init__(self, hits, embed_ms=12.0, search_ms=0.4):
        self._hits = hits
        self._embed_ms = embed_ms
        self._search_ms = search_ms
        self.ran_on: threading.Thread | None = None
        self.calls: list[tuple] = []

    def search(self, query, k, min_score):
        self.ran_on = threading.current_thread()
        self.calls.append((query, k, min_score))
        return list(self._hits), self._embed_ms, self._search_ms


def _kb_tool(hits, *, embed_ms=12.0, search_ms=0.4, **tool_kw):
    """Build a KnowledgeBaseTool over a FakeRetriever.

    ``embed_ms``/``search_ms`` go to the fake retriever; ``top_k``/``min_score``
    (in ``tool_kw``) go to the tool.
    """
    from src.tools.knowledge_base import KnowledgeBaseTool

    return KnowledgeBaseTool(FakeRetriever(hits, embed_ms=embed_ms, search_ms=search_ms), **tool_kw)


async def test_tool_formats_hits_with_source_tags():
    tool = _kb_tool(
        [
            Hit(text="Vacuum the coils.", source="Not Cooling › Coils", score=0.81),
            Hit(text="Flush the drain.", source="Leaking Water › Drain", score=0.74),
        ]
    )
    out = await tool.run({"query": "fridge warm"})
    assert out.startswith("From the troubleshooting guide:")
    assert "[Not Cooling › Coils] Vacuum the coils." in out
    assert "[Leaking Water › Drain] Flush the drain." in out


async def test_tool_empty_hits_message():
    tool = _kb_tool([])
    out = await tool.run({"query": "something off-topic"})
    assert "couldn't find anything specific" in out
    assert tool.last_meta["sources"] == []
    assert "latency_ms" in tool.last_meta


async def test_tool_missing_query_raises_toolerror():
    tool = _kb_tool([Hit("t", "s", 0.9)])
    with pytest.raises(ToolError):
        await tool.run({})
    with pytest.raises(ToolError):
        await tool.run({"query": "   "})


async def test_tool_runs_search_off_event_loop():
    """Blocker B2: the sync embed/search must run via asyncio.to_thread."""
    main = threading.current_thread()
    tool = _kb_tool([Hit("t", "Src › A", 0.9)])
    await tool.run({"query": "x"})
    assert tool._retriever.ran_on is not None
    assert tool._retriever.ran_on is not main  # ran in a worker thread


async def test_tool_records_latency_and_sources_in_last_meta():
    tool = _kb_tool(
        [Hit("t1", "Src › A", 0.91), Hit("t2", "Src › B", 0.77)],
        embed_ms=10.0,
        search_ms=0.5,
    )
    await tool.run({"query": "x"})
    assert tool.last_meta["latency_ms"] == pytest.approx(10.5)
    assert tool.last_meta["sources"] == [
        {"source": "Src › A", "score": 0.91},
        {"source": "Src › B", "score": 0.77},
    ]


async def test_tool_passes_topk_and_min_score():
    tool = _kb_tool([Hit("t", "s", 0.9)], top_k=7, min_score=0.5)
    await tool.run({"query": "abc"})
    assert tool._retriever.calls[0] == ("abc", 7, 0.5)


# ---------------------------------------------------------------------------
# last_trace integration: latency_ms + sources flow onto ToolCallingLLM
# ---------------------------------------------------------------------------


class _ScriptedLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def chat_stream(self, messages, temperature=0.7, max_tokens=256, **kwargs):
        self.calls.append([dict(m) for m in messages])
        text = self._responses.pop(0) if self._responses else ""
        for i in range(0, len(text), 5):
            yield text[i : i + 5]

    async def cancel(self):
        pass

    def get_timings(self):
        return {}

    async def close(self):
        pass


async def test_last_trace_carries_latency_and_sources():
    from src.tools.registry import ToolRegistry
    from src.tools.tool_calling import ToolCallingLLM

    tool = _kb_tool([Hit("Vacuum coils.", "Not Cooling › Coils", 0.88)], embed_ms=9.0, search_ms=0.25)
    registry = ToolRegistry({"lookup_fridge_guide": tool})
    inner = _ScriptedLLM(
        [
            'TOOL_CALL: {"tool": "lookup_fridge_guide", "args": {"query": "fridge warm"}}',
            "Let's start by checking the coils.",
        ]
    )
    llm = ToolCallingLLM(inner, registry, max_tool_calls=3)
    _ = [t async for t in llm.chat_stream([{"role": "user", "content": "my fridge is warm"}])]

    entry = llm.last_trace[0]
    assert entry["tool"] == "lookup_fridge_guide"
    assert entry["latency_ms"] == pytest.approx(9.25)
    assert entry["sources"] == [{"source": "Not Cooling › Coils", "score": 0.88}]


# ---------------------------------------------------------------------------
# Config: RagConfig nesting, tool_call_filler, inbound_persona
# ---------------------------------------------------------------------------


def test_rag_config_nested_under_tools():
    from src.config import AppConfig, RagConfig

    cfg = AppConfig()
    assert isinstance(cfg.tools.rag, RagConfig)
    # Blocker B1: there is NO top-level rag — only tools.rag reaches the factory.
    assert not hasattr(cfg, "rag")
    assert cfg.tools.rag.embedding_model == "BAAI/bge-base-en-v1.5"
    assert cfg.tools.rag.top_k == 4


def test_tool_call_filler_default_empty():
    from src.config import ToolsConfig

    assert ToolsConfig().tool_call_filler == ""


def test_inbound_persona_default():
    from src.config import PhoneConfig

    assert PhoneConfig().inbound_persona == "default"


def test_settings_yaml_overrides_rag_and_persona():
    from src.config import load_settings

    cfg = load_settings(include_phone=True)
    assert "lookup_fridge_guide" in cfg.tools.names
    assert cfg.tools.tool_call_filler  # configured (non-empty) in settings.yaml
    assert cfg.tools.rag.min_score == 0.57  # recalibrated for bge-base + context
    assert cfg.tools.rag.query_prefix == ""  # calibrated value
    assert cfg.phone.inbound_persona == "default"  # not flipped live


# ---------------------------------------------------------------------------
# Persona selection
# ---------------------------------------------------------------------------


def test_persona_default_is_inbound_prompt():
    from src.telephony.prompts import INBOUND_PROMPT, select_inbound_prompt

    assert select_inbound_prompt("default") is INBOUND_PROMPT
    assert select_inbound_prompt(None) is INBOUND_PROMPT
    assert select_inbound_prompt("typo_unknown") is INBOUND_PROMPT  # safe fallback


def test_persona_fridge_support_selects_rag_prompt():
    from src.telephony.prompts import FRIDGE_SUPPORT_PROMPT, select_inbound_prompt

    prompt = select_inbound_prompt("fridge_support")
    assert prompt is FRIDGE_SUPPORT_PROMPT
    assert "lookup_fridge_guide" in prompt
    assert "refrigerant" in prompt and "technician" in prompt  # safety-first
