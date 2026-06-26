"""Integration tests for the top-level provider factory (`src.providers`)."""

from __future__ import annotations

import pytest


def test_create_providers_uses_factories():
    pytest.importorskip("torch", reason="requires the 'phone' extra")
    from src.asr.qwen3 import Qwen3ASR
    from src.config import load_settings
    from src.llm.vllm_client import VLLMClient
    from src.providers import create_providers
    from src.tools.tool_calling import ToolCallingLLM
    from src.vad.silero import SileroVAD

    cfg = load_settings()
    vad, asr, llm, tts = create_providers(cfg)
    assert isinstance(vad, SileroVAD)
    assert isinstance(asr, Qwen3ASR)
    # When tools are enabled (settings.yaml `tools.enabled`), the LLM is wrapped
    # in the tool-calling capability layer; unwrap to check the underlying
    # provider still comes from the registered factory.
    inner_llm = llm._inner if isinstance(llm, ToolCallingLLM) else llm
    assert isinstance(inner_llm, VLLMClient)
    if cfg.tools.enabled:
        assert isinstance(llm, ToolCallingLLM)
    # tts can be None depending on config.tts.url


def test_knowledge_base_missing_rag_extra_degrades_gracefully(monkeypatch):
    """If the `rag` extra (sentence-transformers) isn't installed in this process,
    the knowledge-base warmup raises ImportError; that must drop ONLY the
    lookup_fridge_guide tool and keep weather/web_search + the wrap alive — so a
    container without the extra doesn't crash on restart."""
    import src.tools.knowledge_base as kb
    from src.config import load_settings
    from src.providers import _maybe_wrap_with_tools
    from src.tools.tool_calling import ToolCallingLLM

    def _no_extra(_cfg):
        raise ImportError("No module named 'sentence_transformers'")

    monkeypatch.setattr(kb, "get_retriever", _no_extra)

    cfg = load_settings()
    cfg.tools.enabled = True
    cfg.tools.names = ["weather", "web_search", "lookup_fridge_guide"]

    wrapped = _maybe_wrap_with_tools(object(), cfg)
    assert isinstance(wrapped, ToolCallingLLM)
    names = wrapped._registry.names()
    assert "lookup_fridge_guide" not in names  # dropped
    assert {"weather", "web_search"} <= set(names)  # survivors


def test_knowledge_base_bad_index_fails_loud(monkeypatch):
    """A provisioned-but-broken index (non-ImportError, e.g. stale manifest) must
    propagate — a support line with a bad guide should not start."""
    import src.tools.knowledge_base as kb
    from src.config import load_settings
    from src.providers import _maybe_wrap_with_tools

    def _bad_index(_cfg):
        raise ValueError("index manifest mismatch; run `python -m src.rag build`")

    monkeypatch.setattr(kb, "get_retriever", _bad_index)

    cfg = load_settings()
    cfg.tools.enabled = True
    cfg.tools.names = ["weather", "lookup_fridge_guide"]

    with pytest.raises(ValueError):
        _maybe_wrap_with_tools(object(), cfg)
