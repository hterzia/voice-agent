"""Unit tests for the tool-calling capability seam.

All external I/O is mocked: open-meteo + Firecrawl via httpx.MockTransport, and
the LLM via a fake async-generator provider. No GPU, no servers, no network.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest

from src.tools.base import Tool, ToolError
from src.tools.registry import ToolRegistry, build_registry, register_tool
from src.tools.tool_calling import (
    MARKER,
    ToolCallDetector,
    ToolCallingLLM,
    augment_messages,
    build_tools_instruction,
    extract_json_object,
    parse_tool_call,
)
from src.tools.weather import WeatherTool, describe_weather_code
from src.tools.web_search import WebSearchTool, resolve_firecrawl_key, summarize_results

SRC = Path(__file__).resolve().parent.parent / "src"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLLM:
    """Inner LLMProvider stand-in: returns scripted responses per call.

    ``responses`` is a list of full strings; each chat_stream call pops the next
    and yields it in small chunks (to exercise token-boundary handling).
    """

    def __init__(self, responses: list[str], chunk: int = 3) -> None:
        self._responses = list(responses)
        self._chunk = chunk
        self.calls: list[list[dict]] = []
        self.cancelled = 0
        self.closed = False

    async def chat_stream(self, messages, temperature=0.7, max_tokens=256, **kwargs):
        self.calls.append([dict(m) for m in messages])
        text = self._responses.pop(0) if self._responses else ""
        for i in range(0, len(text), self._chunk):
            yield text[i : i + self._chunk]

    async def cancel(self):
        self.cancelled += 1

    def get_timings(self):
        return {"tokens": 1}

    async def close(self):
        self.closed = True


def make_registry(tools: dict[str, Tool]) -> ToolRegistry:
    return ToolRegistry(tools)


class StubTool:
    def __init__(self, name="weather", result="It is sunny.", parameters=None):
        self.name = name
        self.description = "stub"
        self.parameters = parameters or {"type": "object", "properties": {"location": {}}}
        self.result = result
        self.calls: list[dict] = []

    async def run(self, args: dict) -> str:
        self.calls.append(args)
        return self.result


def mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# JSON / parser helpers
# ---------------------------------------------------------------------------


def test_extract_json_object_balanced():
    assert extract_json_object('x {"a": 1} y') == '{"a": 1}'
    # brace inside a string must not end the object early
    assert extract_json_object('{"a": "b}c"}') == '{"a": "b}c"}'
    assert extract_json_object("no json here") is None
    assert extract_json_object('{"incomplete": ') is None


def test_parse_tool_call_variants():
    name, args, err = parse_tool_call('{"tool": "weather", "args": {"location": "Tokyo"}}')
    assert (name, args, err) == ("weather", {"location": "Tokyo"}, None)
    # alternate keys
    name, args, err = parse_tool_call('{"name": "web_search", "arguments": {"query": "x"}}')
    assert name == "web_search" and args == {"query": "x"} and err is None
    # missing tool
    name, args, err = parse_tool_call('{"args": {"a": 1}}')
    assert name is None and err is not None
    # bad json
    name, args, err = parse_tool_call("{not json")
    assert name is None and "invalid JSON" in err


# ---------------------------------------------------------------------------
# ToolCallDetector
# ---------------------------------------------------------------------------


def test_detector_prose_passes_through():
    d = ToolCallDetector()
    # "Hi" diverges from MARKER immediately → flushed
    out = d.feed("Hi")
    assert out == "Hi"
    assert d.decided and not d.is_tool
    assert d.feed(" there") == " there"


def test_detector_suppresses_tool_call_across_chunks():
    d = ToolCallDetector()
    emitted = []
    for chunk in ["TOOL", "_CALL:", ' {"tool"', ': "weather",', ' "args": {"location": "Tokyo"}}']:
        out = d.feed(chunk)
        if out:
            emitted.append(out)
    assert emitted == []  # nothing leaked to TTS
    assert d.is_tool and d.complete
    name, args, err = parse_tool_call(d.tool_text())
    assert name == "weather" and args == {"location": "Tokyo"}


def test_detector_leading_whitespace_then_prose():
    d = ToolCallDetector()
    assert d.feed("  ") is None  # whitespace buffered
    out = d.feed("Hello")
    assert out is not None and "Hello" in out


def test_detector_flush_returns_degenerate_prefix():
    d = ToolCallDetector()
    assert d.feed("TOOL") is None  # prefix of marker, undecided
    assert d.flush() == "TOOL"  # stream ended undecided → treat as prose


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def test_build_instruction_lists_tools():
    instr = build_tools_instruction(
        [
            {
                "name": "weather",
                "description": "get weather",
                "parameters": {"properties": {"location": {}}},
            }
        ]
    )
    assert "weather" in instr and MARKER in instr and "location" in instr


def test_augment_messages_folds_into_system():
    msgs = [{"role": "system", "content": "Base."}, {"role": "user", "content": "hi"}]
    out = augment_messages(msgs, "TOOLS_BLOCK")
    assert out[0]["content"].startswith("Base.") and "TOOLS_BLOCK" in out[0]["content"]
    assert msgs[0]["content"] == "Base."  # original not mutated


def test_augment_messages_prepends_when_no_system():
    out = augment_messages([{"role": "user", "content": "hi"}], "TOOLS_BLOCK")
    assert out[0]["role"] == "system" and "TOOLS_BLOCK" in out[0]["content"]


# ---------------------------------------------------------------------------
# ToolCallingLLM turn loop
# ---------------------------------------------------------------------------


async def test_passthrough_when_no_tools():
    inner = FakeLLM(["Just a normal answer."])
    llm = ToolCallingLLM(inner, make_registry({}), max_tool_calls=3)
    out = "".join([t async for t in llm.chat_stream([{"role": "user", "content": "hi"}])])
    assert out == "Just a normal answer."
    assert llm.last_trace == []
    # No prompt augmentation when there are no tools.
    assert all("AVAILABLE TOOLS" not in m["content"] for m in inner.calls[0])


async def test_direct_answer_no_tool_call():
    inner = FakeLLM(["The capital of France is Paris."])
    stub = StubTool()
    llm = ToolCallingLLM(inner, make_registry({"weather": stub}), max_tool_calls=3)
    out = "".join(
        [t async for t in llm.chat_stream([{"role": "user", "content": "capital of France?"}])]
    )
    assert out == "The capital of France is Paris."
    assert stub.calls == []  # tool never ran
    assert llm.last_trace == []


async def test_tool_call_executes_and_continues():
    # First call: a tool call (entire response). Second call: the natural answer.
    inner = FakeLLM(
        [
            'TOOL_CALL: {"tool": "weather", "args": {"location": "Tokyo"}}',
            "It's sunny and 20 degrees in Tokyo right now.",
        ]
    )
    stub = StubTool(result="Current weather in Tokyo: clear sky, 20°C.")
    llm = ToolCallingLLM(inner, make_registry({"weather": stub}), max_tool_calls=3)

    out = "".join(
        [t async for t in llm.chat_stream([{"role": "user", "content": "weather in tokyo?"}])]
    )

    # The marker never leaked into spoken output.
    assert MARKER not in out
    assert out == "It's sunny and 20 degrees in Tokyo right now."
    # The tool actually ran with parsed args.
    assert stub.calls == [{"location": "Tokyo"}]
    assert llm.last_trace[0]["tool"] == "weather"
    # Second LLM call saw the tool result fed back.
    second_call = inner.calls[1]
    assert any("TOOL_RESULT (weather)" in m["content"] for m in second_call)


async def test_malformed_tool_call_is_graceful():
    inner = FakeLLM(['TOOL_CALL: {"tool": "weather", "args": {bad json', "Sorry, I had trouble."])
    stub = StubTool()
    llm = ToolCallingLLM(inner, make_registry({"weather": stub}), max_tool_calls=3)
    out = "".join([t async for t in llm.chat_stream([{"role": "user", "content": "x"}])])
    assert out == "Sorry, I had trouble."
    # Parser failed → tool not run, but error fed back to the model.
    assert stub.calls == []
    assert any("Could not parse" in m["content"] for m in inner.calls[1])


async def test_max_tool_calls_forces_final_answer():
    # Model keeps emitting tool calls; cap at 2 then a forced final answer.
    inner = FakeLLM(
        [
            'TOOL_CALL: {"tool": "weather", "args": {"location": "A"}}',
            'TOOL_CALL: {"tool": "weather", "args": {"location": "B"}}',
            "Final forced answer.",
        ]
    )
    stub = StubTool()
    llm = ToolCallingLLM(inner, make_registry({"weather": stub}), max_tool_calls=2)
    out = "".join([t async for t in llm.chat_stream([{"role": "user", "content": "x"}])])
    assert out == "Final forced answer."
    assert len(llm.last_trace) == 2
    assert any("Do not call any more tools" in m["content"] for m in inner.calls[-1])


async def test_unknown_tool_surfaces_text_not_crash():
    inner = FakeLLM(['TOOL_CALL: {"tool": "nope", "args": {}}', "I cannot do that."])
    llm = ToolCallingLLM(inner, make_registry({"weather": StubTool()}), max_tool_calls=3)
    out = "".join([t async for t in llm.chat_stream([{"role": "user", "content": "x"}])])
    assert out == "I cannot do that."
    assert any("not available" in m["content"] for m in inner.calls[1])


async def test_close_delegates_to_inner_and_registry():
    inner = FakeLLM(["x"])
    closed = {"n": 0}

    class ClosableTool(StubTool):
        async def aclose(self):
            closed["n"] += 1

    llm = ToolCallingLLM(inner, make_registry({"weather": ClosableTool()}), max_tool_calls=3)
    await llm.close()
    assert inner.closed and closed["n"] == 1


# ---------------------------------------------------------------------------
# Tool-call filler (single-emission invariant — must not regress weather/web)
# ---------------------------------------------------------------------------

_FILLER = "[[CHECKING]]"


async def _stream(llm, content="x"):
    return "".join([t async for t in llm.chat_stream([{"role": "user", "content": content}])])


async def test_filler_fires_once_on_tool_turn():
    inner = FakeLLM(
        ['TOOL_CALL: {"tool": "weather", "args": {"location": "Tokyo"}}', "It's sunny in Tokyo."]
    )
    llm = ToolCallingLLM(
        inner, make_registry({"weather": StubTool()}), max_tool_calls=3, tool_call_filler=_FILLER
    )
    out = await _stream(llm)
    assert out.count(_FILLER) == 1  # spoken exactly once
    # Filler precedes the answer, and the answer still streams.
    assert out == f"{_FILLER}It's sunny in Tokyo."


async def test_filler_fires_once_on_multi_step_turn():
    # Two tool calls then a final answer — filler still fires exactly once.
    inner = FakeLLM(
        [
            'TOOL_CALL: {"tool": "weather", "args": {"location": "A"}}',
            'TOOL_CALL: {"tool": "weather", "args": {"location": "B"}}',
            "Done with both.",
        ]
    )
    llm = ToolCallingLLM(
        inner, make_registry({"weather": StubTool()}), max_tool_calls=3, tool_call_filler=_FILLER
    )
    out = await _stream(llm)
    assert out.count(_FILLER) == 1
    assert len(llm.last_trace) == 2  # two tool calls really happened


async def test_filler_never_on_non_tool_turn():
    inner = FakeLLM(["Just a normal spoken answer."])
    llm = ToolCallingLLM(
        inner, make_registry({"weather": StubTool()}), max_tool_calls=3, tool_call_filler=_FILLER
    )
    out = await _stream(llm)
    assert _FILLER not in out
    assert out == "Just a normal spoken answer."


async def test_filler_never_when_unset():
    inner = FakeLLM(
        ['TOOL_CALL: {"tool": "weather", "args": {"location": "Tokyo"}}', "Sunny in Tokyo."]
    )
    # Default tool_call_filler is "" → no filler ever, even on a tool turn.
    llm = ToolCallingLLM(inner, make_registry({"weather": StubTool()}), max_tool_calls=3)
    out = await _stream(llm)
    assert out == "Sunny in Tokyo."


async def test_filler_not_on_budget_exhausted_final_answer():
    # Model keeps calling tools past the cap; the forced final answer is not a
    # fresh tool iteration, so the filler still only fired once (on iteration 1).
    inner = FakeLLM(
        [
            'TOOL_CALL: {"tool": "weather", "args": {"location": "A"}}',
            'TOOL_CALL: {"tool": "weather", "args": {"location": "B"}}',
            "Forced final answer.",
        ]
    )
    llm = ToolCallingLLM(
        inner, make_registry({"weather": StubTool()}), max_tool_calls=2, tool_call_filler=_FILLER
    )
    out = await _stream(llm)
    assert out.count(_FILLER) == 1
    assert out.endswith("Forced final answer.")


# ---------------------------------------------------------------------------
# WeatherTool (open-meteo mocked)
# ---------------------------------------------------------------------------


def test_describe_weather_code():
    assert describe_weather_code(0) == "clear sky"
    assert describe_weather_code(95) == "thunderstorm"
    assert "unknown" in describe_weather_code(12345)


async def test_weather_tool_happy_path():
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"latitude": 35.6, "longitude": 139.7, "name": "Tokyo", "country": "Japan"}
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "current": {"temperature_2m": 18.3, "weather_code": 3, "wind_speed_10m": 12.5},
                "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h"},
            },
        )

    tool = WeatherTool(client=mock_client(handler))
    out = await tool.run({"location": "Tokyo"})
    assert "Tokyo, Japan" in out and "overcast" in out and "18.3°C" in out and "12.5 km/h" in out
    await tool.aclose()


async def test_weather_tool_unknown_place():
    def handler(request):
        return httpx.Response(200, json={"results": []})

    tool = WeatherTool(client=mock_client(handler))
    with pytest.raises(ToolError):
        await tool.run({"location": "Zxqwplace"})
    await tool.aclose()


async def test_weather_tool_missing_location():
    tool = WeatherTool(client=mock_client(lambda r: httpx.Response(200, json={})))
    with pytest.raises(ToolError):
        await tool.run({})
    await tool.aclose()


async def test_weather_tool_via_registry_run_catches_toolerror():
    """Registry.run converts a ToolError into text (never raises)."""

    def handler(request):
        return httpx.Response(200, json={"results": []})

    reg = ToolRegistry({"weather": WeatherTool(client=mock_client(handler))})
    out = await reg.run("weather", {"location": "Nowhere"})
    assert "could not" in out.lower()
    await reg.aclose()


# ---------------------------------------------------------------------------
# WebSearchTool (Firecrawl mocked)
# ---------------------------------------------------------------------------


def test_summarize_results_truncates_and_numbers():
    data = [
        {"title": "A", "description": "x" * 300},
        {"title": "B", "description": "short"},
        {"title": "C", "description": ""},
        {"title": "D", "description": "ignored"},  # beyond max_results
    ]
    out = summarize_results(data, max_results=3)
    assert out.startswith("Top results:")
    assert "1. A" in out and "2. B" in out and "3. C" in out and "D" not in out
    assert "..." in out  # long snippet trimmed


async def test_web_search_happy_path():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer fc-test"
        body = json.loads(request.content)
        assert body["query"] == "spacex launch"
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": [
                    {"title": "Starship flies", "description": "It launched.", "url": "u1"},
                    {"title": "Booster lands", "description": "Caught.", "url": "u2"},
                ],
            },
        )

    tool = WebSearchTool(api_key="fc-test", client=mock_client(handler))
    out = await tool.run({"query": "spacex launch"})
    assert "Starship flies" in out and "Booster lands" in out
    assert tool.configured is True
    await tool.aclose()


async def test_web_search_not_configured():
    tool = WebSearchTool(api_key="", client=mock_client(lambda r: httpx.Response(500)))
    out = await tool.run({"query": "anything"})
    assert "isn't configured" in out
    assert tool.configured is False
    await tool.aclose()


async def test_web_search_http_error_is_toolerror():
    def handler(request):
        return httpx.Response(429, json={"error": "rate limited"})

    tool = WebSearchTool(api_key="fc-test", client=mock_client(handler))
    with pytest.raises(ToolError):
        await tool.run({"query": "x"})
    await tool.aclose()


def test_resolve_firecrawl_key_precedence(monkeypatch, tmp_path):
    # Config value wins.
    class Cfg:
        firecrawl_api_key = "fc-from-config"

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-from-env")
    assert resolve_firecrawl_key(Cfg()) == "fc-from-config"
    # Env next.
    assert resolve_firecrawl_key(None) == "fc-from-env"
    # Nothing set (and no CLI creds) → None. Point HOME at an empty dir.
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    # resolve uses Path.home(); patch it to the tmp dir
    import src.tools.web_search as ws

    monkeypatch.setattr(ws, "_CLI_CREDENTIALS", tmp_path / "nope.json")
    assert resolve_firecrawl_key(None) is None


# ---------------------------------------------------------------------------
# Registry + self-registration
# ---------------------------------------------------------------------------


def test_builtin_tools_self_register():
    import src.tools.weather  # noqa: F401
    import src.tools.web_search  # noqa: F401

    class Cfg:
        request_timeout_s = 8.0
        max_search_results = 3
        firecrawl_api_key = ""

    reg = build_registry(["weather", "web_search"], Cfg())
    assert set(reg.names()) == {"weather", "web_search"}
    assert reg.has("weather")
    specs = {s["name"] for s in reg.specs()}
    assert specs == {"weather", "web_search"}


def test_build_registry_skips_unknown():
    reg = build_registry(["weather", "does_not_exist"], None)
    assert reg.has("weather") and not reg.has("does_not_exist")


def test_register_tool_roundtrip():
    register_tool("xyz_test_tool", lambda config=None: StubTool(name="xyz_test_tool"))
    reg = build_registry(["xyz_test_tool"], None)
    assert reg.has("xyz_test_tool")


# ---------------------------------------------------------------------------
# Provider seam wiring (torch-free: exercises _maybe_wrap_with_tools directly)
# ---------------------------------------------------------------------------


def test_maybe_wrap_disabled_returns_llm_unchanged():
    from src.config import ToolsConfig
    from src.providers import _maybe_wrap_with_tools

    inner = FakeLLM(["x"])

    class Cfg:
        tools = ToolsConfig(enabled=False)

    assert _maybe_wrap_with_tools(inner, Cfg()) is inner


def test_maybe_wrap_enabled_wraps_llm():
    from src.config import ToolsConfig
    from src.providers import _maybe_wrap_with_tools

    inner = FakeLLM(["x"])

    class Cfg:
        tools = ToolsConfig(enabled=True, names=["weather", "web_search"])

    wrapped = _maybe_wrap_with_tools(inner, Cfg())
    assert isinstance(wrapped, ToolCallingLLM)
    assert wrapped._inner is inner
    assert set(wrapped._registry.names()) == {"weather", "web_search"}


def test_maybe_wrap_enabled_but_no_valid_tools_returns_llm():
    from src.config import ToolsConfig
    from src.providers import _maybe_wrap_with_tools

    inner = FakeLLM(["x"])

    class Cfg:
        tools = ToolsConfig(enabled=True, names=["does_not_exist"])

    assert _maybe_wrap_with_tools(inner, Cfg()) is inner


# ---------------------------------------------------------------------------
# Capability-isolation invariant (reinforces the seam, like test_modularity)
# ---------------------------------------------------------------------------


def _imports_of(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text())
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


def test_tools_do_not_import_pipeline_or_products():
    """src/tools is a capability leaf: it must not reach into the pipeline core
    or either product (web/telephony). Higher layers import *from* tools."""
    forbidden = ("src.pipeline", "src.web", "src.telephony")
    for py in (SRC / "tools").rglob("*.py"):
        imports = _imports_of(py)
        leaks = {i for i in imports if any(i == p or i.startswith(p + ".") for p in forbidden)}
        assert not leaks, f"{py.relative_to(SRC)} leaks into {leaks}"
