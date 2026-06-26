"""Prompt-based tool-calling wrapper around any :class:`LLMProvider`.

This is the capability seam for tool use. It implements the exact
:class:`~src.llm.base.LLMProvider` interface (``chat_stream`` / ``cancel`` /
``get_timings`` / ``close``), so the product-agnostic Orchestrator drives it with
no changes — both Orb and the phone gateway inherit tool-calling for free the
moment :func:`src.providers.create_providers` wraps the LLM with it.

How it works (prompt-based — no vLLM/server changes):
  1. The available tools (name, description, arg shape) are injected into the
     system prompt, instructing the model to emit a single control line when it
     needs live data::

         TOOL_CALL: {"tool": "weather", "args": {"location": "Tokyo"}}

  2. ``chat_stream`` streams the model. A :class:`ToolCallDetector` watches the
     first tokens: ordinary prose streams straight through to TTS, but a
     ``TOOL_CALL:`` line is **buffered and fully suppressed** (mirroring the
     phone ``CompletionSignalFilter`` precedent) so the control text is never
     spoken or displayed.

  3. On a tool call, the tool runs, its result is appended to the message list,
     and the model is called **again** to produce the natural-language answer —
     which is what streams to the user. Bounded by ``max_tool_calls``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from src.tools.registry import ToolRegistry

log = logging.getLogger(__name__)

#: Control marker the model emits to request a tool. Chosen to be unambiguous
#: in spoken English (all-caps, underscore, trailing colon) so it never collides
#: with normal conversational output.
MARKER = "TOOL_CALL:"


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def extract_json_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` substring in *text*, or ``None``.

    Brace-depth scan that respects string literals/escapes, so a brace inside a
    quoted value doesn't end the object early. Used both to know when a streamed
    tool call is *complete* and to isolate the JSON for parsing.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def parse_tool_call(text: str) -> tuple[str | None, dict, str | None]:
    """Parse a tool-call body into ``(name, args, error)``.

    Accepts ``tool``/``name`` for the tool key and ``args``/``arguments``/
    ``parameters`` for the argument object. ``error`` is non-None when the body
    can't be parsed; the caller surfaces it to the model so it can recover.
    """
    obj_str = extract_json_object(text) or text.strip()
    try:
        obj = json.loads(obj_str)
    except Exception as exc:  # noqa: BLE001
        return None, {}, f"invalid JSON ({exc})"
    if not isinstance(obj, dict):
        return None, {}, "tool call was not a JSON object"
    name = obj.get("tool") or obj.get("name")
    args = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
    if not isinstance(args, dict):
        args = {}
    if not name:
        return None, args, "missing 'tool' field"
    return str(name), args, None


# ---------------------------------------------------------------------------
# Streaming detector
# ---------------------------------------------------------------------------


class ToolCallDetector:
    """Splits a token stream into 'prose to speak' vs 'a suppressed tool call'.

    Buffers only the first tokens until it can decide:
      * the buffer (ignoring leading whitespace) starts with :data:`MARKER`
        → it's a tool call; everything is suppressed and accumulated as the
        tool body until the JSON object is complete.
      * the buffer diverges from :data:`MARKER` → it's prose; the buffer is
        flushed and every later token passes straight through.

    Same shape as the phone ``CompletionSignalFilter``: a few tokens of latency
    at most before normal speech streams, zero leakage of the control line.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self.decided = False
        self.is_tool = False
        self.complete = False
        self._tool_buf = ""

    def feed(self, token: str) -> str | None:
        """Feed one token. Returns text to emit downstream, or ``None`` to suppress."""
        if self.decided:
            if self.is_tool:
                self._tool_buf += token
                if not self.complete and extract_json_object(self._tool_buf) is not None:
                    self.complete = True
                return None
            return token  # prose pass-through

        self._buffer += token
        stripped = self._buffer.lstrip()
        if stripped == "":
            return None  # only whitespace so far — keep buffering
        if stripped.startswith(MARKER):
            self.decided = True
            self.is_tool = True
            self._tool_buf = stripped[len(MARKER) :]
            if extract_json_object(self._tool_buf) is not None:
                self.complete = True
            return None
        if MARKER.startswith(stripped):
            return None  # still could become the marker
        # Diverged from the marker → it's ordinary prose. Flush what we buffered.
        self.decided = True
        self.is_tool = False
        out = self._buffer
        self._buffer = ""
        return out

    def tool_text(self) -> str:
        """Return the accumulated tool-call body (text after the marker)."""
        return self._tool_buf

    def flush(self) -> str | None:
        """At stream end, return any still-buffered prose (else ``None``).

        Only relevant when the stream ended while the detector was still
        undecided (a degenerate near-marker prefix); that text is treated as
        prose rather than dropped.
        """
        if self.decided:
            return None
        out = self._buffer
        self._buffer = ""
        return out or None


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _example_args(spec: dict) -> dict:
    """Build a concrete example ``args`` dict for a tool from its parameters."""
    props = (spec.get("parameters") or {}).get("properties", {})
    placeholders = {"location": "Tokyo", "query": "latest SpaceX launch", "city": "Tokyo"}
    return {k: placeholders.get(k, "...") for k in props} or {}


def build_tools_instruction(specs: list[dict]) -> str:
    """Build the system-prompt block that teaches the model the tool protocol.

    Each tool gets its own concrete ``TOOL_CALL:`` example so the model anchors
    on the exact JSON format for *every* tool (not just the first) — at higher
    temperatures the model otherwise tends to invent its own call syntax.
    """
    lines = ["", "AVAILABLE TOOLS — use these to get real, live information:"]
    for spec in specs:
        example = json.dumps({"tool": spec["name"], "args": _example_args(spec)})
        lines.append(f"- {spec['name']}: {spec['description']}")
        lines.append(f"    To use it, output exactly:  {MARKER} {example}")
    lines += [
        "",
        "RULES FOR TOOLS:",
        "- Whenever the user asks about something a tool above covers — the current "
        "weather, a web search, or looking something up in a reference or "
        "troubleshooting guide — respond with ONE line: the "
        f"{MARKER} line shown above for that tool, and NOTHING else. Do not answer "
        "from memory when a tool covers the question.",
        "- The format is EXACT and identical for EVERY tool (the guide lookup works "
        "exactly like weather):",
        f"      {MARKER} " + '{"tool": "<name>", "args": {<json>}}',
        "- Do NOT use any other syntax. NEVER write a call like `call:<name>{...}`, a "
        "function-call style, or a markdown/code block — those are WRONG and silently "
        f"fail. Only the literal `{MARKER}` prefix followed by JSON works.",
        "- After you emit a tool call you'll be given the result; then answer in one "
        "or two short, spoken sentences using it.",
        "- For ordinary conversation that needs no tool, just reply normally.",
    ]
    return "\n".join(lines)


def augment_messages(messages: list[dict], instruction: str) -> list[dict]:
    """Return a copy of *messages* with the tool *instruction* folded into the
    first system message (or a new leading system message if none exists)."""
    out = [dict(m) for m in messages]
    for msg in out:
        if msg.get("role") == "system":
            msg["content"] = f"{msg.get('content', '')}\n{instruction}"
            return out
    return [{"role": "system", "content": instruction.lstrip()}, *out]


# ---------------------------------------------------------------------------
# The wrapper
# ---------------------------------------------------------------------------


class ToolCallingLLM:
    """Wrap an :class:`LLMProvider`, adding prompt-based tool calling.

    Implements the same interface as the wrapped provider, so it is a drop-in
    replacement anywhere an ``LLMProvider`` is expected. When the registry is
    empty it is a transparent pass-through (no prompt changes, no overhead).
    """

    def __init__(
        self,
        inner,
        registry: ToolRegistry,
        max_tool_calls: int = 3,
        temperature_cap: float | None = 0.3,
        tool_call_filler: str = "",
    ) -> None:
        self._inner = inner
        self._registry = registry
        self._max_tool_calls = max(1, int(max_tool_calls))
        # Structured tool-call output is far more reliable at low temperature;
        # cap (never raise) the caller's temperature for the tool-augmented
        # exchange. ``None`` disables the cap. Only applied when tools are wired.
        self._temperature_cap = temperature_cap
        # Optional short phrase spoken once per tool turn to cover the second
        # LLM round-trip's latency (e.g. "Let me check the guide…"). Empty = off.
        self._tool_call_filler = (tool_call_filler or "").strip()
        #: Per-turn record of executed tool calls (for logging/demo/tests):
        #: ``[{"tool", "args", "result", ...}, ...]`` for the most recent
        #: chat_stream. A tool may add structured extras (e.g. ``latency_ms`` +
        #: ``sources``) via its ``last_meta``; see ``ToolRegistry.tool_meta``.
        self.last_trace: list[dict] = []

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Stream a tool-augmented response.

        Extra sampling kwargs (``stop``, ``repetition_penalty``, ``top_p``,
        ``frequency_penalty`` …) are forwarded verbatim to the inner provider,
        so phone-specific sampling still applies on every internal call.
        """
        self.last_trace = []

        # No tools wired → pure pass-through (unchanged default behavior).
        if not self._registry:
            async for token in self._inner.chat_stream(
                messages, temperature=temperature, max_tokens=max_tokens, **kwargs
            ):
                yield token
            return

        if self._temperature_cap is not None:
            temperature = min(temperature, self._temperature_cap)
        sampling = {"temperature": temperature, "max_tokens": max_tokens, **kwargs}
        instruction = build_tools_instruction(self._registry.specs())
        work = augment_messages(messages, instruction)

        # The filler (if configured) is spoken exactly once per turn — see the
        # emission point below. Guarded by this flag so a multi-step tool turn
        # still fires it only once, and never on the prose / budget-final paths.
        filler_emitted = False

        for _step in range(self._max_tool_calls):
            detector = ToolCallDetector()
            gen = self._inner.chat_stream(work, **sampling)
            try:
                async for token in gen:
                    out = detector.feed(token)
                    if detector.decided and not detector.is_tool:
                        if out:
                            yield out
                    elif detector.is_tool and detector.complete:
                        break  # have the whole tool-call line; stop early
            finally:
                await gen.aclose()  # closes the inner response + records timings

            if not detector.is_tool:
                tail = detector.flush()
                if tail:
                    yield tail
                return  # natural-language answer fully streamed — done

            # Filler: a tool call is committed (is_tool is true) and we're about
            # to pay a second round-trip. Speak the filler ONCE, here — after the
            # non-tool early-return above and before running the tool — so the
            # caller isn't met with dead air. Never fires on a prose turn (that
            # returned already) nor on the budget-exhausted final answer (below
            # the loop), and not at all when the filler is empty.
            if self._tool_call_filler and not filler_emitted:
                filler_emitted = True
                yield self._tool_call_filler

            # --- Tool call: parse, execute, append result, loop for the answer ---
            tool_body = detector.tool_text()
            name, args, err = parse_tool_call(tool_body)
            if err:
                log.warning("Unparseable tool call %r: %s", tool_body[:120], err)
                result = f"Could not parse the tool call: {err}"
                name = name or "unknown"
            else:
                log.info("Executing tool %s args=%s", name, args)
                result = await self._registry.run(name, args)
            entry = {"tool": name, "args": args, "result": result}
            meta = self._registry.tool_meta(name) if not err else None
            if meta:
                entry.update(meta)
            self.last_trace.append(entry)
            work = [
                *work,
                {"role": "assistant", "content": f"{MARKER} {tool_body.strip()}"},
                {"role": "user", "content": f"TOOL_RESULT ({name}): {result}"},
            ]

        # Exhausted the tool-call budget — force a final, tool-free answer.
        log.info("Max tool calls (%d) reached; forcing final answer", self._max_tool_calls)
        final = [
            *work,
            {
                "role": "user",
                "content": (
                    "Answer me now in one or two short spoken sentences using the "
                    "information above. Do not call any more tools."
                ),
            },
        ]
        gen = self._inner.chat_stream(final, **sampling)
        try:
            async for token in gen:
                yield token
        finally:
            await gen.aclose()

    async def cancel(self) -> None:
        await self._inner.cancel()

    def get_timings(self) -> dict:
        """Return the inner provider's timings (from the last internal call)."""
        return self._inner.get_timings()

    async def close(self) -> None:
        await self._inner.close()
        await self._registry.aclose()
