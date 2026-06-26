"""Tool capability contract.

A :class:`Tool` is one isolated, independently-shippable capability behind a
fixed contract — mirroring the stage-provider Protocols (``src/<stage>/base.py``).
The pipeline core never imports a concrete tool; capabilities are wired in only
through :mod:`src.providers` (the single provider-construction seam), so adding a
tool never touches the orchestrator. See ``docs/project-organization.md`` §4-5.

Contract:
  * ``name``         — short identifier the LLM emits in a tool call.
  * ``description``  — one line the LLM reads to decide when to use it.
  * ``parameters``   — JSON-schema-ish dict describing ``args`` (injected into
                       the system prompt so the model knows the shape).
  * ``run(args)``    — async, returns a plain-text result the model turns into a
                       spoken answer. Raise :class:`ToolError` (or any exception)
                       on failure; the registry converts it into a short text the
                       model can apologise with — a tool can never crash a turn.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class ToolError(Exception):
    """Raised by a tool when it cannot produce a result.

    The message is surfaced (as text) back to the LLM so it can recover or
    apologise naturally; it is never spoken verbatim as a control token.
    """


@runtime_checkable
class Tool(Protocol):
    """One voice-agent capability behind a fixed, product-agnostic contract."""

    #: Short identifier the model emits, e.g. ``"weather"``.
    name: str
    #: One-line description the model reads to decide when to call this tool.
    description: str
    #: JSON-schema-style description of the ``args`` dict ``run`` expects.
    parameters: dict

    async def run(self, args: dict) -> str:
        """Execute the tool and return a plain-text result for the LLM.

        ``args`` is the parsed object from the model's tool call. Implementations
        should be defensive about missing/oddly-typed keys and raise
        :class:`ToolError` with a human-readable message on failure.
        """
        ...

    async def aclose(self) -> None:
        """Release any resources (e.g. an httpx client). Optional / best-effort."""
        ...
