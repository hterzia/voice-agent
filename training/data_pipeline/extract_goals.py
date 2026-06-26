"""Extract goals and caller details from inbound conversations using local 30B.

Reads conversations, sends extraction prompts to 4 vLLM instances in parallel,
saves results for building outbound training data.

Usage:
    python -m training.extract_goals \
        --input training/data/converted_v3/train.jsonl \
        --output training/data/extracted_goals.jsonl \
        --endpoints http://localhost:8040,http://localhost:8041,http://localhost:8042,http://localhost:8043
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

EXTRACTION_PROMPT = """Read this phone call and extract:
1. goal: What the caller wanted, with ALL key specifics included (who, what, where, when, how much). Write it as a single actionable sentence a personal assistant would need to accomplish the task. Examples:
   - "Book a round-trip flight from SEA to PHX on Aug 6-8 for Ruth Hall"
   - "Schedule a dental cleaning with Dr. Park for next Monday morning"
   - "Dispute a $45 service fee on account 55821"
   - "Order 2 pork gyros, 1 chicken gyro, and 2L Mountain Dew for delivery"
   NOT vague like "Book a ticket" or "Order food" — include the specifics.
2. company_type: Type of business (e.g. "airline", "restaurant", "bank")
3. caller_details: Key details the caller provided (name, account numbers, dates, addresses, etc.) as "key: value" lines separated by newlines

TRANSCRIPT:
{transcript}

Return ONLY valid JSON: {{"goal": "...", "company_type": "...", "caller_details": "..."}}"""


async def extract_batch(
    conversations: list[dict],
    endpoints: list[str],
    max_concurrent: int = 64,
    max_tokens: int = 200,
    source_tags: list[str] | None = None,
) -> list[dict]:
    """Extract goals from conversations using round-robin across endpoints."""
    semaphore = asyncio.Semaphore(max_concurrent)
    results = [None] * len(conversations)
    stats = {"success": 0, "parse_error": 0, "request_error": 0, "skipped": 0}

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=120.0)) as client:

        async def process_one(idx: int, convo: dict) -> None:
            msgs = convo.get("messages", [])
            user_msgs = [m for m in msgs if m["role"] == "user"]

            # Skip non-swappable conversations
            if len(user_msgs) < 3:
                stats["skipped"] += 1
                return
            avg_words = sum(len(m["content"].split()) for m in user_msgs) / len(user_msgs)
            if avg_words < 5:
                stats["skipped"] += 1
                return

            # Build transcript (first 14 turns to keep prompt short)
            transcript_lines = []
            for m in msgs:
                if m["role"] == "system":
                    continue
                speaker = "Caller" if m["role"] == "user" else "Agent"
                transcript_lines.append(f"{speaker}: {m['content'][:150]}")
            transcript = "\n".join(transcript_lines[:14])

            prompt = EXTRACTION_PROMPT.format(transcript=transcript)
            endpoint = endpoints[idx % len(endpoints)]

            async with semaphore:
                try:
                    resp = await client.post(
                        f"{endpoint}/v1/chat/completions",
                        json={
                            "model": "Qwen/Qwen3-30B-A3B-GPTQ-Int4",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens,
                            "temperature": 0.1,
                            "stream": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"].strip()

                    # Parse JSON (handle markdown wrapping)
                    if content.startswith("```"):
                        import re

                        match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
                        content = match.group(1).strip() if match else content

                    extracted = json.loads(content)
                    results[idx] = {
                        "index": idx,
                        "source_file": source_tags[idx]
                        if source_tags and idx < len(source_tags)
                        else "",
                        "goal": extracted.get("goal", ""),
                        "company_type": extracted.get("company_type", ""),
                        "caller_details": extracted.get("caller_details", ""),
                        "source": convo.get("source", ""),
                        "domain": convo.get("domain", ""),
                    }
                    stats["success"] += 1

                except (json.JSONDecodeError, KeyError):
                    stats["parse_error"] += 1
                except Exception as e:
                    stats["request_error"] += 1
                    if stats["request_error"] <= 5:
                        log.warning("Request error at idx %d: %s", idx, str(e)[:100])

        # Create all tasks
        tasks = [process_one(i, c) for i, c in enumerate(conversations)]

        # Process with progress reporting
        done = 0
        batch_size = 500
        t0 = time.time()
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            await asyncio.gather(*batch)
            done += len(batch)
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (len(tasks) - done) / rate if rate > 0 else 0
            log.info(
                "Progress: %d/%d (%.0f%%) | %.0f req/s | ETA: %.0f min | OK: %d, skip: %d, err: %d",
                done,
                len(tasks),
                done / len(tasks) * 100,
                rate,
                eta / 60,
                stats["success"],
                stats["skipped"],
                stats["parse_error"] + stats["request_error"],
            )

    return [r for r in results if r is not None], stats


def main():
    parser = argparse.ArgumentParser(description="Extract goals from conversations")
    parser.add_argument(
        "--input",
        nargs="+",
        default=[
            "training/data/dual_role/inbound_raw.jsonl",
            "training/data/dual_role/outbound_candidates.jsonl",
        ],
    )
    parser.add_argument("--output", default="training/data/extracted_goals.jsonl")
    parser.add_argument(
        "--endpoints",
        default="http://localhost:8040,http://localhost:8041,http://localhost:8042,http://localhost:8043",
    )
    parser.add_argument("--max-concurrent", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0, help="Limit rows for testing (0=all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    endpoints = [e.strip() for e in args.endpoints.split(",")]

    # Load conversations from all input files
    conversations = []
    source_tags = []  # track which file each conversation came from
    for input_file in args.input:
        log.info("Loading from %s", input_file)
        file_start = len(conversations)
        with open(input_file) as f:
            for line in f:
                conversations.append(json.loads(line))
                source_tags.append(input_file)
                if args.limit and len(conversations) >= args.limit:
                    break
        log.info("  Loaded %d from %s", len(conversations) - file_start, input_file)
        if args.limit and len(conversations) >= args.limit:
            break

    log.info(
        "Loaded %d conversations, extracting with %d endpoints, %d concurrent",
        len(conversations),
        len(endpoints),
        args.max_concurrent,
    )

    t0 = time.time()
    results, stats = asyncio.run(
        extract_batch(
            conversations,
            endpoints,
            max_concurrent=args.max_concurrent,
            source_tags=source_tags,
        )
    )
    elapsed = time.time() - t0

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info(
        "Done in %.1f min. Saved %d extractions to %s", elapsed / 60, len(results), output_path
    )
    log.info("Stats: %s", stats)
    log.info("Throughput: %.0f conversations/sec", len(conversations) / elapsed)

    # Save stats
    stats["total_input"] = len(conversations)
    stats["total_extracted"] = len(results)
    stats["elapsed_seconds"] = round(elapsed, 1)
    stats["throughput_per_sec"] = round(len(conversations) / elapsed, 1)
    with open(output_path.parent / "extraction_stats.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
