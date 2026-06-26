"""Tests for the extended PipelineHooks surface introduced in the 2026-04-19 refactor."""

from __future__ import annotations


async def test_default_gate_audio_is_true():
    from src.pipeline.hooks import PipelineHooks

    h = PipelineHooks()
    assert await h.gate_audio(0.5) is True


async def test_default_sampling_overrides_is_empty():
    from src.pipeline.hooks import PipelineHooks

    h = PipelineHooks()
    assert await h.sampling_overrides() == {}


async def test_composite_gate_is_and():
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    class Yes(PipelineHooks):
        async def gate_audio(self, p):
            return True

    class No(PipelineHooks):
        async def gate_audio(self, p):
            return False

    assert await CompositeHooks([Yes(), No()]).gate_audio(0.5) is False
    assert await CompositeHooks([Yes(), Yes()]).gate_audio(0.5) is True


async def test_composite_sampling_merges():
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    class A(PipelineHooks):
        async def sampling_overrides(self):
            return {"temperature": 0.1}

    class B(PipelineHooks):
        async def sampling_overrides(self):
            return {"max_tokens": 80}

    merged = await CompositeHooks([A(), B()]).sampling_overrides()
    assert merged == {"temperature": 0.1, "max_tokens": 80}


async def test_default_filter_token_returns_token():
    from src.pipeline.hooks import PipelineHooks

    h = PipelineHooks()
    assert await h.filter_token("hi") == "hi"


async def test_default_on_tick_is_none():
    from src.pipeline.hooks import PipelineHooks

    h = PipelineHooks()
    assert await h.on_tick() is None


async def test_default_transform_response_returns_input():
    from src.pipeline.hooks import PipelineHooks

    h = PipelineHooks()
    assert await h.transform_response("hello world") == "hello world"


async def test_composite_filter_token_chains():
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    class Upper(PipelineHooks):
        async def filter_token(self, t):
            return t.upper()

    class AddBang(PipelineHooks):
        async def filter_token(self, t):
            return t + "!"

    assert await CompositeHooks([Upper(), AddBang()]).filter_token("hi") == "HI!"


async def test_composite_filter_token_short_circuits_on_none():
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    class Drop(PipelineHooks):
        async def filter_token(self, t):
            return None

    class Bang(PipelineHooks):
        async def filter_token(self, t):
            return t + "!"

    assert await CompositeHooks([Drop(), Bang()]).filter_token("hi") is None


async def test_composite_on_tick_first_non_none_wins():
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    class Silent(PipelineHooks):
        async def on_tick(self):
            return None

    class Timeout(PipelineHooks):
        async def on_tick(self):
            return "idle_for_too_long"

    class NeverReached(PipelineHooks):
        async def on_tick(self):
            raise AssertionError("should not be called")

    assert (
        await CompositeHooks([Silent(), Timeout(), NeverReached()]).on_tick() == "idle_for_too_long"
    )


async def test_composite_transform_response_chains():
    from src.pipeline.hooks import CompositeHooks, PipelineHooks

    class Upper(PipelineHooks):
        async def transform_response(self, t):
            return t.upper()

    class Exclaim(PipelineHooks):
        async def transform_response(self, t):
            return t + "!"

    assert await CompositeHooks([Upper(), Exclaim()]).transform_response("hi") == "HI!"
