"""Web search tool — top results via Firecrawl's /v1/search (needs an API key).

Key resolution order (first hit wins):
  1. ``config.firecrawl_api_key`` (settings.yaml ``tools.firecrawl_api_key``)
  2. ``FIRECRAWL_API_KEY`` environment variable
  3. the Firecrawl CLI's stored credentials (``~/.config/firecrawl-cli/credentials.json``)

If no key is found the tool still loads, but ``run`` returns a clear
"not configured" message (and never calls the network) — so the rest of the
demo is never blocked by a missing key.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import httpx

from src.tools.base import ToolError
from src.tools.registry import register_tool

log = logging.getLogger(__name__)

_SEARCH_URL = "https://api.firecrawl.dev/v1/search"
_NOT_CONFIGURED = (
    "Web search isn't configured — no Firecrawl API key is available. "
    "Set FIRECRAWL_API_KEY to enable it."
)
_CLI_CREDENTIALS = Path.home() / ".config" / "firecrawl-cli" / "credentials.json"


def resolve_firecrawl_key(config=None) -> str | None:
    """Resolve a Firecrawl API key from config, env, or the CLI credentials.

    Returns the key string, or ``None`` when none is configured.
    """
    # 1. Explicit config value (settings.yaml).
    cfg_key = getattr(config, "firecrawl_api_key", "") if config else ""
    if cfg_key:
        return cfg_key.strip()
    # 2. Environment variable.
    env_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if env_key:
        return env_key
    # 3. Firecrawl CLI stored credentials (best-effort).
    try:
        if _CLI_CREDENTIALS.is_file():
            data = json.loads(_CLI_CREDENTIALS.read_text())
            key = (data.get("apiKey") or "").strip()
            if key:
                return key
    except Exception:
        log.debug("Could not read Firecrawl CLI credentials", exc_info=True)
    return None


def summarize_results(data: list[dict], max_results: int = 3) -> str:
    """Condense Firecrawl search hits into a short, voice-friendly summary."""
    hits = []
    for item in (data or [])[:max_results]:
        title = (item.get("title") or "").strip()
        snippet = (item.get("description") or item.get("snippet") or "").strip()
        if not title and not snippet:
            continue
        # Trim long snippets so the spoken answer stays concise.
        if len(snippet) > 220:
            snippet = snippet[:217].rstrip() + "..."
        hits.append(f"{title} — {snippet}" if snippet else title)
    if not hits:
        return "No results found."
    return "Top results:\n" + "\n".join(f"{i}. {h}" for i, h in enumerate(hits, 1))


class WebSearchTool:
    """Web search via Firecrawl; returns the top few titles + snippets."""

    name = "web_search"
    description = (
        "Search the web for current information, news, or facts you don't know. "
        "Returns the top few result titles and snippets."
    )
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "The search query."}},
        "required": ["query"],
    }

    def __init__(
        self,
        config=None,
        client: httpx.AsyncClient | None = None,
        api_key: str | None = None,
    ) -> None:
        timeout = float(getattr(config, "request_timeout_s", 8.0)) if config else 8.0
        self._max_results = int(getattr(config, "max_search_results", 3)) if config else 3
        # Explicit api_key arg (tests) wins; otherwise resolve from config/env/CLI.
        self._api_key = api_key if api_key is not None else resolve_firecrawl_key(config)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    async def run(self, args: dict) -> str:
        if not self._api_key:
            log.info("web_search called but no Firecrawl key configured")
            return _NOT_CONFIGURED

        query = (args or {}).get("query") or args.get("q") or args.get("search")
        if not query or not str(query).strip():
            raise ToolError("no search query was provided")
        query = str(query).strip()

        try:
            resp = await self._client.post(
                _SEARCH_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"query": query, "limit": self._max_results},
            )
            resp.raise_for_status()
            payload = resp.json()
        except httpx.HTTPStatusError as exc:
            raise ToolError(
                f"the search service returned an error (HTTP {exc.response.status_code})"
            ) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"could not reach the search service ({exc})") from exc

        # Firecrawl returns {"success": true, "data": [ {title, description, url}, ... ]}.
        data = payload.get("data")
        if data is None and isinstance(payload.get("results"), list):
            data = payload["results"]
        summary = summarize_results(data or [], self._max_results)
        log.info("web_search(%s) -> %d chars", query, len(summary))
        return summary

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


# Self-register with the tool registry.
register_tool("web_search", lambda config=None: WebSearchTool(config))
