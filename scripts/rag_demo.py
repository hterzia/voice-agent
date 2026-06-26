#!/usr/bin/env python3
"""End-to-end demo of the RAG knowledge-base tool on the live LLM.

Runs real fridge-support turns through the SAME tool-augmented LLM path the
phone gateway and Orb use (an inner VLLMClient wrapped by ToolCallingLLM),
against the live LLM at config.llm.url and the REAL built index in
``data/knowledge/index``. For each turn it prints the retrieved sources +
similarity scores + retrieval latency_ms (captured on ``last_trace``) and the
grounded spoken answer that would reach TTS.

Mirrors ``scripts/tool_demo.py`` but for the fridge troubleshooting persona.

Usage:
    .venv/bin/python scripts/rag_demo.py
    .venv/bin/python scripts/rag_demo.py "my freezer won't freeze"

Requires:
  * the LLM server up:   curl -s http://localhost:8012/v1/models
  * a built index:       python -m src.rag build
  * HF_HOME pointed at the shared cache so the embed model is reused:
        HF_HOME=/mnt/nvme_fast/resources/models/hf-cache .venv/bin/python scripts/rag_demo.py
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

# Allow `python scripts/rag_demo.py` from the repo root (matches the other scripts).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.llm.vllm_client import VLLMClient
from src.telephony.prompts import FRIDGE_SUPPORT_PROMPT
from src.tools.registry import build_registry
from src.tools.tool_calling import MARKER, ToolCallingLLM

# Spec §11 demo set: single-symptom, colloquial, ice-maker, multi-symptom, off-corpus.
DEFAULT_QUERIES = [
    "my fridge isn't getting cold",  # single symptom
    "there's water pooling under the crisper drawer",  # colloquial
    "the ice maker stopped working",  # single symptom
    "it's warm and making a loud noise",  # multi-symptom (does top_k cover both?)
    "what's the capital of France?",  # off-corpus → graceful "not in the guide"
]

_NO_INTERRUPT_RE = re.compile(r"</?no_interrupt>")


def clean_for_display(text: str) -> str:
    """Strip control markers so the printout matches the real spoken text."""
    text = _NO_INTERRUPT_RE.sub("", text)
    text = re.sub(re.escape(MARKER) + r".*", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


async def run_turn(llm: ToolCallingLLM, query: str, sampling: dict) -> None:
    print("\n" + "=" * 72)
    print(f"CALLER: {query}")
    print("-" * 72)
    messages = [
        {"role": "system", "content": FRIDGE_SUPPORT_PROMPT},
        {"role": "user", "content": query},
    ]
    tokens: list[str] = []
    async for tok in llm.chat_stream(messages, **sampling):
        tokens.append(tok)

    if llm.last_trace:
        for i, call in enumerate(llm.last_trace, 1):
            print(f"[tool call {i}] {call['tool']}  args={call['args']}")
            latency = call.get("latency_ms")
            sources = call.get("sources") or []
            if latency is not None:
                print(f"   retrieval latency: {latency} ms")
            if sources:
                print("   retrieved sources (score):")
                for s in sources:
                    print(f"      {s['score']:.3f}  {s['source']}")
            else:
                print("   retrieved sources: (none above min_score → graceful no-hit path)")
    else:
        print("[no tool call — answered directly]")
    print("-" * 72)
    print(f"AGENT (spoken): {clean_for_display(''.join(tokens))}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*", help="Queries to run (default: the spec §11 set)")
    args = parser.parse_args()

    config = load_settings(include_phone=True)
    queries = args.queries or DEFAULT_QUERIES

    # Build the EXACT provider path prod uses: inner vLLM client + tool wrapper.
    import src.tools.knowledge_base  # noqa: F401 — self-register
    import src.tools.weather  # noqa: F401 — self-register
    import src.tools.web_search  # noqa: F401 — self-register
    from src.tools.knowledge_base import get_retriever

    # Warm the retriever singleton up front (loads the embed model + validates
    # the index), exactly like src.providers does — so the first turn isn't slow
    # and a bad index fails loud before we start.
    print("Warming retriever (loading embedding model + validating index)…")
    get_retriever(config.tools.rag)

    registry = build_registry(list(config.tools.names), config.tools)
    inner = VLLMClient(base_url=config.llm.url, model=config.llm.model)
    llm = ToolCallingLLM(
        inner,
        registry,
        max_tool_calls=config.tools.max_tool_calls,
        temperature_cap=config.tools.temperature_cap,
        tool_call_filler=config.tools.tool_call_filler,
    )

    # Mirror PhonePipelineHooks.sampling_overrides() — the fridge line runs on the phone.
    sampling = {
        "temperature": config.phone.llm_temperature if config.phone else 0.1,
        "max_tokens": config.phone.llm_max_tokens if config.phone else 80,
        "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
        "repetition_penalty": 1.15,
        "top_p": 0.85,
        "frequency_penalty": 0.3,
    }

    print(f"Surface: phone (fridge_support)   |   LLM: {config.llm.model} @ {config.llm.url}")
    print(f"Tools available: {registry.names()}")
    print(f"Index: {config.tools.rag.index_dir}  |  top_k={config.tools.rag.top_k}  "
          f"min_score={config.tools.rag.min_score}  query_prefix={config.tools.rag.query_prefix!r}")
    print(f"Filler: {config.tools.tool_call_filler!r}")

    try:
        for query in queries:
            await run_turn(llm, query, sampling)
    finally:
        await llm.close()
    print("\n" + "=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
