"""Tool-calling capability package.

An isolated, product-agnostic capability layer (see ``docs/project-organization.md``
§4-5): the pipeline core never imports a concrete tool. Tools self-register with
the registry at import time; :func:`src.providers.create_providers` is the single
seam that imports the implementations and wraps the LLM with
:class:`~src.tools.tool_calling.ToolCallingLLM` when ``config.tools.enabled``.
"""

from __future__ import annotations

from src.tools.base import Tool, ToolError
from src.tools.registry import (
    ToolRegistry,
    build_registry,
    register_tool,
    registered_tool_names,
)
from src.tools.tool_calling import ToolCallingLLM

__all__ = [
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolCallingLLM",
    "build_registry",
    "register_tool",
    "registered_tool_names",
]
