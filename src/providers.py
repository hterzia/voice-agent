"""Provider factory — creates VAD, ASR, LLM, and TTS instances from config.

Single source of truth for wiring up the inference provider stack. Each app
entry point (web, telephony, native) and the benchmark tooling call this to
get a ready-to-use provider tuple.
"""

from __future__ import annotations


def create_providers(config):
    """Instantiate VAD, ASR, LLM, and TTS providers from *config*."""
    import src.asr.qwen3  # noqa: F401
    import src.llm.anthropic_client  # noqa: F401
    import src.llm.vllm_client  # noqa: F401

    # Ensure implementations are imported so they self-register with their factories.
    import src.vad.silero  # noqa: F401
    from src.asr.factory import create_asr
    from src.llm.factory import create_llm
    from src.tts.factory import create_tts_provider
    from src.vad.factory import create_vad

    vad = create_vad(config.vad)
    asr = create_asr(config.asr)
    llm = create_llm(config.llm)
    llm = _maybe_wrap_with_tools(llm, config)

    tts = None
    if config.tts.url:
        tts = create_tts_provider(
            config.tts.provider,
            config.tts.url,
            voice=config.tts.voice,
            speed=config.tts.speed,
            language=config.tts.language,
            stock_url=config.tts.stock_url,
        )

    return vad, asr, llm, tts


def build_tool_registry(config):
    """Build (and eagerly warm) the tool registry from *config*, or return ``None``.

    This is the single place tools are assembled, so every surface that wants
    them — ``create_providers`` (Orb WebRTC + phone + native + benchmark) and the
    stateless HTTP ``/api/chat`` path — gets an identical tool set. Returns
    ``None`` when tools are disabled or none resolve, so callers can leave their
    LLM unwrapped.
    """
    import logging

    tools_cfg = getattr(config, "tools", None)
    if tools_cfg is None or not getattr(tools_cfg, "enabled", False):
        return None

    # Import implementations so they self-register with the tool registry
    # (mirrors how the stage implementations are imported above).
    import src.tools.knowledge_base  # noqa: F401
    import src.tools.weather  # noqa: F401
    import src.tools.web_search  # noqa: F401
    from src.tools.registry import build_registry

    # If the knowledge-base tool is enabled, build + warm its retriever singleton
    # HERE — eagerly and loudly. The embedding model loads and the index is
    # validated at provider-build (startup), off the hot path. We do it outside
    # build_registry because the registry swallows per-tool construction errors
    # (to tolerate a config typo), which would silently drop a support line's
    # only knowledge source; a missing/stale index must fail the build instead.
    rag_cfg = getattr(tools_cfg, "rag", None)
    tool_names = list(tools_cfg.names)
    if rag_cfg is not None and "lookup_fridge_guide" in tool_names:
        from src.tools.knowledge_base import get_retriever

        try:
            get_retriever(rag_cfg)  # load model + validate index at startup
        except ImportError as exc:
            # The `rag` extra (sentence-transformers) is not installed in THIS
            # process — the knowledge-base capability simply isn't provisioned
            # here (e.g. the web/phone container images that don't ship the
            # extra). Degrade gracefully: drop only this tool and keep
            # weather / web_search / live calls working. A provisioned-but-broken
            # index (IndexError/ValueError/FileNotFoundError below) still fails
            # loud — a support line with a stale guide must not start.
            logging.getLogger(__name__).warning(
                "lookup_fridge_guide disabled: the 'rag' extra is not installed "
                "in this environment (%s). Other tools and calls are unaffected.",
                exc,
            )
            tool_names = [n for n in tool_names if n != "lookup_fridge_guide"]
        # Any non-ImportError (missing/stale index, bad config) propagates → fail loud.

    registry = build_registry(tool_names, tools_cfg)
    if not registry:
        logging.getLogger(__name__).warning(
            "tools.enabled is true but no tools were constructed; LLM left unwrapped"
        )
        return None
    logging.getLogger(__name__).info("Tool-calling enabled with tools: %s", registry.names())
    return registry


def wrap_llm_with_tools(llm, registry, tools_cfg):
    """Wrap *llm* in :class:`ToolCallingLLM` using *registry*, or return it as-is.

    A no-op (returns *llm* unchanged) when *registry* is falsy, so callers can
    pass the output of :func:`build_tool_registry` directly.
    """
    if not registry:
        return llm
    from src.tools.tool_calling import ToolCallingLLM

    return ToolCallingLLM(
        llm,
        registry,
        max_tool_calls=tools_cfg.max_tool_calls,
        temperature_cap=getattr(tools_cfg, "temperature_cap", 0.3),
        tool_call_filler=getattr(tools_cfg, "tool_call_filler", ""),
    )


def _maybe_wrap_with_tools(llm, config):
    """Wrap *llm* with the tool-calling capability when ``config.tools.enabled``.

    The single seam where the (otherwise tool-agnostic) LLM gains tool-calling.
    When tools are disabled or none resolve, the original ``llm`` is returned
    unchanged.
    """
    return wrap_llm_with_tools(llm, build_tool_registry(config), getattr(config, "tools", None))
