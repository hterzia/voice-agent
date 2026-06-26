from unittest.mock import AsyncMock

import pytest

from src.pipeline.hooks import CompositeHooks, PipelineHooks


@pytest.mark.asyncio
async def test_composite_fans_out_transcript():
    h1 = AsyncMock(spec=PipelineHooks)
    h2 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1, h2])
    await composite.on_transcript("user", "hello")
    h1.on_transcript.assert_called_once_with("user", "hello")
    h2.on_transcript.assert_called_once_with("user", "hello")


@pytest.mark.asyncio
async def test_composite_fans_out_state_change():
    h1 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1])
    await composite.on_state_change("listening")
    h1.on_state_change.assert_called_once_with("listening")


@pytest.mark.asyncio
async def test_composite_fans_out_all_hooks():
    h1 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1])
    await composite.on_vad_level(0.8)
    h1.on_vad_level.assert_called_once_with(0.8)
    await composite.on_latency({"asr": 100})
    h1.on_latency.assert_called_once_with({"asr": 100})
    await composite.on_health({"status": "ok"})
    h1.on_health.assert_called_once_with({"status": "ok"})


@pytest.mark.asyncio
async def test_composite_empty_listeners():
    composite = CompositeHooks([])
    await composite.on_transcript("user", "hello")  # should not raise


@pytest.mark.asyncio
async def test_composite_three_listeners():
    h1 = AsyncMock(spec=PipelineHooks)
    h2 = AsyncMock(spec=PipelineHooks)
    h3 = AsyncMock(spec=PipelineHooks)
    composite = CompositeHooks([h1, h2, h3])
    await composite.on_transcript("user", "hi")
    assert h1.on_transcript.call_count == 1
    assert h2.on_transcript.call_count == 1
    assert h3.on_transcript.call_count == 1
