"""Shared test fixtures and helpers.

Plain helper functions live here and are imported by test modules via
``from tests.conftest import ...`` (``tests`` is a package — see
``tests/__init__.py``). These consolidate scaffolding that was previously
copy-pasted across multiple test files; each helper reproduces the exact prior
behavior of every call site it replaces.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np

# ---------------------------------------------------------------------------
# WAV byte builders (in-memory, via src.audio.codec.encode_wav)
# ---------------------------------------------------------------------------


def _make_wav_bytes(
    samples: np.ndarray,
    sample_rate: int = 24000,
    sampwidth: int = 2,
) -> bytes:
    """Encode audio to WAV bytes with configurable sample width.

    The default ``sampwidth=2`` path delegates to ``src.audio.codec.encode_wav``
    (standard 16-bit mono PCM). Non-standard widths build the header manually
    for edge-case testing.
    """
    if sampwidth == 2:
        from src.audio.codec import encode_wav

        return encode_wav(samples, sample_rate)
    # Non-standard sample widths (for testing edge cases)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 4:
            pcm = (samples * 2147483647).clip(-2147483648, 2147483647).astype(np.int32)
        else:
            raise ValueError(f"Unsupported sampwidth {sampwidth}")
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Provider scaffolding (bare-instance constructors that skip __init__/network)
# ---------------------------------------------------------------------------


def _make_vllm():
    """Build a bare ``VLLMClient`` instance with the attributes ``chat_stream``
    reads/writes, bypassing ``__init__`` (no httpx client, no network).

    Byte-identical replacement for the per-file copies previously in
    ``test_observability_timings.py`` and ``test_providers_stream_timings_char.py``.
    Callers wire ``client._client`` themselves (see each file's local
    ``_wire_response``).
    """
    from src.llm.vllm_client import VLLMClient

    client = VLLMClient.__new__(VLLMClient)
    client._base_url = "http://localhost:8012"
    client._model = "test-model"
    client._timings = {}
    client._active_response = None
    return client


# ---------------------------------------------------------------------------
# WAV file writers (on-disk)
# ---------------------------------------------------------------------------


def write_random_wav(path, num_samples=16000, sample_rate=16000, channels=1):
    """Write a WAV file of low-amplitude random noise to *path*.

    Mirrors the dummy/proper-WAV writers used by the benchmark corpus tests:
    16-bit PCM, ``randn * 0.1`` scaled to int16, parent dirs created.
    """
    audio = (np.random.randn(num_samples) * 0.1).astype(np.float32)
    int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())


# ---------------------------------------------------------------------------
# Telephony mocks (CallManager config + transport)
# ---------------------------------------------------------------------------


def _make_config(max_concurrent=2, default_transport="mock"):
    """Build a MagicMock PhoneConfig stand-in for CallManager tests."""
    cfg = MagicMock()
    cfg.max_concurrent_calls = max_concurrent
    cfg.default_outbound_transport = default_transport
    cfg.recording_enabled = False
    cfg.recording_dir = "/tmp/test-recordings"
    cfg.max_call_duration_s = 900
    cfg.idle_timeout_s = 60
    cfg.loop_detection_window = 6
    return cfg


def _make_mock_transport(name="mock"):
    """Build a MagicMock transport with an AsyncMock bridge.

    Sets both ``bridge.is_healthy`` and ``supports_async_dial=False`` so the
    blocking-dial path is exercised; this is a superset of the two prior local
    copies and is behavior-identical for both (CallManager only reads
    ``supports_async_dial`` via ``getattr(..., False) is True``, and never reads
    ``is_healthy``).
    """
    t = MagicMock()
    t.name = name
    t.is_available = True
    t.on_incoming_call = None
    t.on_call_ended = None
    t.supports_async_dial = False  # test transport uses blocking path
    bridge = MagicMock()
    bridge.stop = AsyncMock()
    bridge.start = AsyncMock()
    bridge.is_healthy = True
    bridge.on_disconnect = None
    t.accept_call = AsyncMock(return_value=bridge)
    t.place_call = AsyncMock(return_value=bridge)
    t.hang_up = AsyncMock()
    return t
