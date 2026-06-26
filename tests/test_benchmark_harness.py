import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.benchmark.corpus import TestCase
from src.benchmark.harness import BenchmarkHarness, CaseResult
from src.config import load_settings


@pytest.fixture
def config():
    return load_settings()


@pytest.fixture
def mock_providers():
    vad = MagicMock()
    # 3 silence chunks, 8 speech chunks (>= min_onset_chunks=6), then enough silence to trigger end
    probs = [0.1] * 3 + [0.8] * 8 + [0.1] * 25
    vad.process_chunk = MagicMock(side_effect=probs)
    vad.reset = MagicMock()

    asr = AsyncMock()
    asr.start_stream = AsyncMock()
    asr.feed_audio = AsyncMock()
    asr.finalize = AsyncMock(return_value="hello world")

    llm = AsyncMock()

    async def mock_stream(**kwargs):
        for token in ["Hello", " there", "!"]:
            await asyncio.sleep(0.01)
            yield token

    llm.chat_stream = MagicMock(side_effect=lambda **kwargs: mock_stream(**kwargs))

    tts = AsyncMock()

    async def mock_tts(text):
        await asyncio.sleep(0.01)
        yield np.zeros(2400, dtype=np.float32)

    tts.synthesize_stream = MagicMock(side_effect=lambda text: mock_tts(text))

    return vad, asr, llm, tts


async def test_harness_run_case(config, mock_providers):
    pytest.importorskip("jiwer", reason="requires the 'benchmark' extra")
    vad, asr, llm, tts = mock_providers
    harness = BenchmarkHarness(config, vad, asr, llm, tts)

    audio = np.random.randn(16000).astype(np.float32) * 0.1
    case = TestCase(id="test-001", audio=audio, ground_truth="hello world", category="short")

    result = await harness.run_case(case)

    assert isinstance(result, CaseResult)
    assert result.case_id == "test-001"
    assert result.status == "completed"
    assert result.wer is not None
    assert "time_to_first_audio" in result.timings
    assert "total_latency" in result.timings
    assert "asr_latency" in result.timings
    assert "llm_first_token" in result.timings
    assert "tts_first_audio" in result.timings
    assert "flusher_wait" in result.timings
    assert result.timings["time_to_first_audio"] > 0
    assert result.timings["total_latency"] > 0


async def test_harness_no_speech(config, mock_providers):
    vad, asr, llm, tts = mock_providers
    vad.process_chunk = MagicMock(return_value=0.1)
    harness = BenchmarkHarness(config, vad, asr, llm, tts)

    audio = np.zeros(8000, dtype=np.float32)
    case = TestCase(id="test-002", audio=audio, ground_truth="hello", category="short")

    result = await harness.run_case(case)
    assert result.status == "no_speech"
    assert result.wer == 1.0


async def test_harness_provider_error(config, mock_providers):
    vad, asr, llm, tts = mock_providers
    asr.finalize = AsyncMock(side_effect=RuntimeError("ASR server down"))
    harness = BenchmarkHarness(config, vad, asr, llm, tts)

    audio = np.random.randn(16000).astype(np.float32) * 0.1
    case = TestCase(id="test-003", audio=audio, ground_truth="hello", category="short")

    result = await harness.run_case(case)
    assert result.status == "error"
