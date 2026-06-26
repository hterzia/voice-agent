"""Tests for the VAD provider registry."""

from __future__ import annotations

import pytest


def test_create_vad_returns_silero_for_silero_provider():
    pytest.importorskip("torch", reason="requires the 'phone' extra")
    from src.config import VADConfig
    from src.vad.factory import create_vad
    from src.vad.silero import SileroVAD
    # Importing silero is enough to trigger self-registration.

    cfg = VADConfig()  # default provider is "silero"
    provider = create_vad(cfg)
    assert isinstance(provider, SileroVAD)


def test_create_vad_unknown_provider_raises():
    from src.config import VADConfig
    from src.vad.factory import create_vad

    cfg = VADConfig()
    cfg.provider = "nonexistent"
    with pytest.raises(KeyError, match="nonexistent"):
        create_vad(cfg)


def test_register_vad_adds_to_registry():
    from src.config import VADConfig
    from src.vad.factory import create_vad, register_vad

    class FakeVAD:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    register_vad("fake-vad", FakeVAD)
    cfg = VADConfig()
    cfg.provider = "fake-vad"
    provider = create_vad(cfg)
    assert isinstance(provider, FakeVAD)
