"""Tool registry + factory.

Mirrors the stage registries (``src/<stage>/factory.py``): implementation modules
call :func:`register_tool` at import time to self-register; :func:`build_registry`
instantiates the requested tools into a :class:`ToolRegistry`.

Importing the concrete tool modules (which triggers registration) is the caller's
job — :func:`src.providers.create_providers` does it, the same way it imports the
stage implementations. This keeps the registry free of hard tool dependencies.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from src.tools.base import Tool, ToolError

log = logging.getLogger(__name__)

#: factory(config) -> Tool. ``config`` is the app's ``tools`` config sub-model
#: (or anything duck-typed); tools that need no config simply ignore it.
ToolFactory = Callable[..., Tool]

_REGISTRY: dict[str, ToolFactory] = {}


def register_tool(name: str, factory: ToolFactory) -> None:
    """Register *factory* under *name*. Later registrations override earlier ones.

    Convention: implementation modules call this at import time.
    """
    _REGISTRY[name] = factory


def registered_tool_names() -> list[str]:
    """Return the sorted names of all self-registered tool factories."""
    return sorted(_REGISTRY)


def build_registry(names: list[str], config=None) -> ToolRegistry:
    """Instantiate the tools named in *names* into a :class:`ToolRegistry`.

    Unknown names are skipped with a warning (a typo in config must not crash
    startup). The implementation modules must already be imported so their
    factories are present in ``_REGISTRY``.
    """
    tools: dict[str, Tool] = {}
    for name in names:
        factory = _REGISTRY.get(name)
        if factory is None:
            log.warning(
                "Unknown tool %r requested — skipping. Known tools: %s",
                name,
                registered_tool_names(),
            )
            continue
        try:
            tools[name] = factory(config)
        except Exception:
            log.exception("Failed to construct tool %r — skipping", name)
    return ToolRegistry(tools)


class ToolRegistry:
    """A bundle of constructed tools shared across a turn loop.

    Holds live tool instances, exposes their specs for prompt injection, and
    runs a tool by name with uniform error handling so a failing tool surfaces
    as text to the LLM rather than an exception in the pipeline.
    """

    def __init__(self, tools: dict[str, Tool]) -> None:
        self._tools = dict(tools)

    def __bool__(self) -> bool:
        return bool(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def has(self, name: str) -> bool:
        return name in self._tools

    def tool_meta(self, name: str) -> dict | None:
        """Return tool *name*'s ``last_meta`` (per-run metadata), if it exposes one.

        Lets a tool surface structured extras (e.g. retrieval ``latency_ms`` +
        ``sources``) onto ``ToolCallingLLM.last_trace`` without the wrapper
        knowing about any specific tool. Tools that don't set ``last_meta``
        return ``None`` and the trace entry is unchanged.
        """
        tool = self._tools.get(name)
        meta = getattr(tool, "last_meta", None) if tool is not None else None
        return meta if isinstance(meta, dict) else None

    def specs(self) -> list[dict]:
        """Return ``[{name, description, parameters}, ...]`` for prompt building."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": getattr(t, "parameters", {}),
            }
            for t in self._tools.values()
        ]

    async def run(self, name: str, args: dict) -> str:
        """Run tool *name* with *args*, returning its text result.

        Never raises: unknown tools and tool failures (including
        :class:`ToolError`) are converted into a short message the LLM can use
        to recover or apologise.
        """
        tool = self._tools.get(name)
        if tool is None:
            log.warning("LLM requested unknown tool %r", name)
            return f"Tool '{name}' is not available."
        if not isinstance(args, dict):
            args = {}
        try:
            result = await tool.run(args)
            log.info("Tool %r ran ok (%d chars result)", name, len(result or ""))
            return result or f"Tool '{name}' returned no result."
        except ToolError as exc:
            log.info("Tool %r reported: %s", name, exc)
            return f"The {name} tool could not complete: {exc}"
        except Exception as exc:  # noqa: BLE001 — a tool must never break a turn
            log.exception("Tool %r crashed", name)
            return f"The {name} tool failed: {exc}"

    async def aclose(self) -> None:
        """Best-effort close of every tool's resources."""
        for tool in self._tools.values():
            closer = getattr(tool, "aclose", None)
            if closer is None:
                continue
            try:
                await closer()
            except Exception:
                log.debug("Tool close failed", exc_info=True)
