"""Tests for the ASR provider registry."""

from __future__ import annotations

import pytest


def test_create_asr_returns_qwen3_for_qwen3_provider():
    from src.asr.factory import create_asr
    from src.asr.qwen3 import Qwen3ASR
    from src.config import ASRConfig
    # Importing qwen3 is enough to trigger self-registration.

    cfg = ASRConfig()  # default provider is "qwen3"
    provider = create_asr(cfg)
    assert isinstance(provider, Qwen3ASR)


def test_create_asr_unknown_provider_raises():
    from src.asr.factory import create_asr
    from src.config import ASRConfig

    cfg = ASRConfig()
    cfg.provider = "nonexistent"
    with pytest.raises(KeyError, match="nonexistent"):
        create_asr(cfg)


def test_register_asr_adds_to_registry():
    from src.asr.factory import create_asr, register_asr
    from src.config import ASRConfig

    class FakeASR:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    register_asr("fake-asr", FakeASR)
    cfg = ASRConfig()
    cfg.provider = "fake-asr"
    provider = create_asr(cfg)
    assert isinstance(provider, FakeASR)
