"""Tests for the LLM provider registry."""

from __future__ import annotations

import pytest


def test_create_llm_returns_vllm_for_vllm_provider():
    from src.config import LLMConfig
    from src.llm.factory import create_llm
    from src.llm.vllm_client import VLLMClient
    # Importing vllm_client is enough to trigger self-registration.

    cfg = LLMConfig()  # default provider is "vllm"
    provider = create_llm(cfg)
    assert isinstance(provider, VLLMClient)


def test_create_llm_returns_anthropic_when_configured():
    pytest.importorskip("anthropic", reason="requires the 'phone' extra")
    from src.config import LLMConfig
    from src.llm.anthropic_client import AnthropicClient
    from src.llm.factory import create_llm
    # Importing anthropic_client is enough to trigger self-registration.

    cfg = LLMConfig()
    cfg.provider = "anthropic"
    cfg.model = "claude-sonnet-4-6"
    provider = create_llm(cfg)
    assert isinstance(provider, AnthropicClient)


def test_create_llm_unknown_provider_raises():
    from src.config import LLMConfig
    from src.llm.factory import create_llm

    cfg = LLMConfig()
    cfg.provider = "nonexistent"
    with pytest.raises(KeyError, match="nonexistent"):
        create_llm(cfg)
