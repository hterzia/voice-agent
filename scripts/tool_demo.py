#!/usr/bin/env python3
"""End-to-end demo of the prompt-based tool-calling seam.

Runs real turns through the SAME tool-augmented LLM path both Orb and the phone
gateway use (an inner VLLMClient wrapped by ToolCallingLLM), against the live
LLM at config.llm.url. Tools (weather via open-meteo, web_search via Firecrawl)
make real network calls. Prints, per turn: the user query, every tool call +
result the model made, and the final natural-language answer that would reach TTS.

Usage:
    .venv/bin/python scripts/tool_demo.py
    .venv/bin/python scripts/tool_demo.py "What's the weather in Paris?"
    .venv/bin/python scripts/tool_demo.py --phone "search the web for the latest SpaceX launch"

Requires the LLM server up:  curl -s http://localhost:8012/v1/models
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

# Allow `python scripts/tool_demo.py` from the repo root (matches the other scripts).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.llm.prompts import SYSTEM_PROMPT
from src.llm.vllm_client import VLLMClient
from src.telephony.prompts import INBOUND_PROMPT
from src.tools.registry import build_registry
from src.tools.tool_calling import MARKER, ToolCallingLLM

DEFAULT_QUERIES = [
    "What's the weather in Tokyo right now?",
    "Search the web for the latest SpaceX launch.",
]

# Mirror what the real pipeline removes before TTS so the printed "spoken" line
# matches what the user would actually hear. TextFlusher strips <no_interrupt>
# tags (src/pipeline/streaming.py); the tool wrapper suppresses TOOL_CALL lines,
# but we also drop any stray marker fragment defensively. Display-only.
_NO_INTERRUPT_RE = re.compile(r"</?no_interrupt>")


def clean_for_display(text: str) -> str:
    """Strip control markers from streamed text so the printout is the real spoken text."""
    text = _NO_INTERRUPT_RE.sub("", text)  # same tags TextFlusher removes pre-TTS
    text = re.sub(re.escape(MARKER) + r".*", "", text)  # defensive: any stray marker fragment
    return re.sub(r"[ \t]+", " ", text).strip()


async def run_turn(llm: ToolCallingLLM, system_prompt: str, query: str, sampling: dict) -> None:
    print("\n" + "=" * 72)
    print(f"USER: {query}")
    print("-" * 72)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    tokens: list[str] = []
    async for tok in llm.chat_stream(messages, **sampling):
        tokens.append(tok)

    if llm.last_trace:
        for i, call in enumerate(llm.last_trace, 1):
            print(f"[tool call {i}] {call['tool']}  args={call['args']}")
            result = call["result"].replace("\n", "\n              ")
            print(f"   -> result: {result}")
    else:
        print("[no tool call — answered directly]")
    print("-" * 72)
    print(f"AGENT (spoken): {clean_for_display(''.join(tokens))}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*", help="Queries to run (default: built-in two)")
    parser.add_argument(
        "--phone",
        action="store_true",
        help="Use the phone system prompt + phone sampling (proves it works for the phone surface too)",
    )
    args = parser.parse_args()

    config = load_settings()
    queries = args.queries or DEFAULT_QUERIES

    # Build the EXACT provider path prod uses: inner vLLM client + tool wrapper.
    import src.tools.weather  # noqa: F401 — self-register
    import src.tools.web_search  # noqa: F401 — self-register

    registry = build_registry(list(config.tools.names), config.tools)
    inner = VLLMClient(base_url=config.llm.url, model=config.llm.model)
    llm = ToolCallingLLM(
        inner,
        registry,
        max_tool_calls=config.tools.max_tool_calls,
        temperature_cap=config.tools.temperature_cap,
    )

    surface = "phone" if args.phone else "web/Orb"
    system_prompt = INBOUND_PROMPT if args.phone else SYSTEM_PROMPT
    if args.phone:
        # Mirror PhonePipelineHooks.sampling_overrides() so this is a faithful
        # phone-path run (stop seqs + penalties + low temp/short max_tokens).
        sampling = {
            "temperature": config.phone.llm_temperature if config.phone else 0.1,
            "max_tokens": config.phone.llm_max_tokens if config.phone else 80,
            "stop": ["\nUser:", "\nThem:", "\nHuman:", "\nAgent:"],
            "repetition_penalty": 1.15,
            "top_p": 0.85,
            "frequency_penalty": 0.3,
        }
    else:
        sampling = {"temperature": config.llm.temperature, "max_tokens": config.llm.max_tokens}

    print(f"Surface: {surface}   |   LLM: {config.llm.model} @ {config.llm.url}")
    print(f"Tools available: {registry.names()}")
    fc = registry._tools.get("web_search")  # noqa: SLF001 — demo introspection only
    if fc is not None:
        print(f"Firecrawl configured: {getattr(fc, 'configured', '?')}")

    try:
        for query in queries:
            await run_turn(llm, system_prompt, query, sampling)
    finally:
        await llm.close()
    print("\n" + "=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
