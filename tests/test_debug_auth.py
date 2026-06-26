"""Unit tests for the /debug/* access guard (src.common.debug_auth)."""

import pytest

pytest.importorskip("fastapi", reason="requires the 'phone'/'web' extra")

from types import SimpleNamespace

from fastapi import HTTPException

from src.common.debug_auth import debug_guard


class _Req:
    """Minimal stand-in for a Starlette Request (client + headers only)."""

    def __init__(self, host, headers=None):
        self.client = SimpleNamespace(host=host) if host is not None else None
        self.headers = headers or {}


def test_loopback_allowed_without_token(monkeypatch):
    monkeypatch.delenv("VA_DEBUG_TOKEN", raising=False)
    debug_guard(_Req("127.0.0.1"))  # must not raise


def test_proxied_loopback_denied(monkeypatch):
    # ngrok forwards to localhost but adds X-Forwarded-For — the socket peer is
    # 127.0.0.1 yet the request came from the public internet, so it must deny.
    monkeypatch.delenv("VA_DEBUG_TOKEN", raising=False)
    with pytest.raises(HTTPException) as exc:
        debug_guard(_Req("127.0.0.1", {"x-forwarded-for": "1.2.3.4"}))
    assert exc.value.status_code == 403


def test_non_loopback_denied_without_token(monkeypatch):
    monkeypatch.delenv("VA_DEBUG_TOKEN", raising=False)
    with pytest.raises(HTTPException):
        debug_guard(_Req("10.0.0.5"))


def test_token_allows_any_host(monkeypatch):
    monkeypatch.setenv("VA_DEBUG_TOKEN", "s3cret")
    debug_guard(_Req("10.0.0.5", {"x-debug-token": "s3cret"}))  # must not raise


def test_token_mismatch_denied(monkeypatch):
    monkeypatch.setenv("VA_DEBUG_TOKEN", "s3cret")
    with pytest.raises(HTTPException):
        debug_guard(_Req("127.0.0.1", {"x-debug-token": "nope"}))
