"""Opus scorer for Sonnet-play conversations → DPO preference pairs.

Uses `claude -p --model opus` to:
1. Score each agent turn on 0.0-1.0
2. Rewrite turns scoring < threshold (default 0.5) into better responses
3. Emit DPO training pairs: (context, chosen=rewrite, rejected=original)

Input: directory of JSON conversations from sonnet_play.py
Output:
  - per-conversation scored JSONs
  - dpo_train.jsonl — ready for TRL DPOTrainer
  - summary.json — aggregate stats

Usage:
    python -m training.opus_score \
        --input training/data/sonnet_play_batch1 \
        --output training/data/opus_scored_batch1 \
        --rewrite-threshold 0.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path

from training.eval.retry import Retry, Success, parse_json_reply, retry_with_backoff
from training.eval.text_clean import strip_completion_signals_text

log = logging.getLogger(__name__)


SCORING_PROMPT = """You are evaluating an AI phone agent's performance in an outbound call. The agent is calling a business on behalf of a user to accomplish a specific goal.

Score each AGENT turn on a 0.0-1.0 scale. For each turn, assess:
- Did it advance toward the goal?
- Was it natural and concise (1-2 sentences, not overly long)?
- Did it avoid repetition, hallucination, or generating the other side's dialogue?
- Did it handle IVR/menu vs person correctly?
- Did it stay in the CALLER role (not pretending to be the business)?

You must also identify turns where the agent made a clear mistake and provide a BETTER rewrite. A rewrite is worth providing when:
- The agent was repetitive or verbose
- The agent misunderstood the context
- The agent failed to use known information (name, account #, etc.)
- The agent leaked internal metadata ("DONE:", "FAILED:", "[wait silently]")
- The agent pretended to be the other side
- The agent gave up too early

Return ONLY valid JSON in this exact format:
{
  "overall_score": 0.0-1.0,
  "goal_achieved": true/false,
  "turn_scores": [
    {"turn_index": 0, "score": 0.8, "issue": null, "rewrite": null},
    {"turn_index": 1, "score": 0.3, "issue": "repeated previous response", "rewrite": "what it should have said instead"}
  ],
  "critical_issues": ["list of serious problems"]
}

- turn_index is 0-based index into the list of agent turns (not all turns)
- rewrite is null unless score < 0.5
- Keep rewrites to 1-2 short sentences, matching how a real caller would speak"""


def _strip_completion_signals(text: str) -> str:
    """Remove DONE:/FAILED: signals from agent text (see shared helper).

    Delegates to ``strip_completion_signals_text`` so this path can never drift
    from ``benchmark_local``'s transcript-level stripping.
    """
    return strip_completion_signals_text(text)


def format_conversation_for_scoring(convo: dict) -> str:
    """Format a conversation for Opus to score.

    Strips DONE:/FAILED: from agent text to match production behavior.
    """
    lines = [
        f"## Scenario: {convo.get('scenario', 'unknown')}",
        f"## Goal: {convo.get('goal', 'unknown')}",
        f"## Caller: {convo.get('caller_name', 'unknown')}",
        f"## Company being called: {convo.get('company', 'unknown')}",
        "",
        "## Transcript (agent turns numbered 0, 1, 2... in turn_index)",
    ]
    agent_turn_idx = 0
    for t in convo.get("transcript", []):
        if t["role"] == "user":
            lines.append(f"[Human/company] {t['text']}")
        else:
            # Strip DONE:/FAILED: — matches production CompletionSignalFilter behavior
            clean_text = _strip_completion_signals(t["text"])
            if clean_text:  # Skip turns that were ONLY a DONE: signal
                lines.append(f"[Agent turn {agent_turn_idx}] {clean_text}")
            agent_turn_idx += 1
    return "\n".join(lines)


async def score_with_opus(convo: dict, timeout: float = 180.0, max_retries: int = 5) -> dict:
    """Score one conversation using `claude -p --model opus`.

    Retries with exponential backoff on rate-limit failures.
    """
    content = format_conversation_for_scoring(convo)
    full_input = f"{SCORING_PROMPT}\n\n{content}\n\nReturn only the JSON."

    async def attempt_score(attempt: int) -> Success | Retry:
        proc = await asyncio.create_subprocess_exec(
            "claude",
            "-p",
            "--model",
            "opus",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=full_input.encode()),
                timeout=timeout,
            )
        except TimeoutError:
            proc.kill()
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "    claude -p timeout (attempt %d/%d) — waiting %ds",
                attempt + 1,
                max_retries,
                wait,
            )
            return Retry(error="timeout", wait=wait)

        if proc.returncode != 0:
            stderr_text = stderr.decode()[:500].strip() or "(empty stderr)"
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "    claude -p opus failed (attempt %d/%d): %s — waiting %ds",
                attempt + 1,
                max_retries,
                stderr_text[:100],
                wait,
            )
            return Retry(error=stderr_text, wait=wait)

        text = stdout.decode().strip()
        if not text:
            wait = min(2 ** (attempt + 1), 60)
            log.warning(
                "    claude -p opus empty response (attempt %d/%d) — waiting %ds",
                attempt + 1,
                max_retries,
                wait,
            )
            return Retry(error="empty response", wait=wait)

        # Parse JSON (may be wrapped in markdown)
        return Success(
            parse_json_reply(
                text,
                default={
                    "error": "parse_failed",
                    "overall_score": 0.0,
                    "raw_response": text[:500],
                },
            )
        )

    return await retry_with_backoff(
        attempt_score,
        max_attempts=max_retries,
        on_exhausted="return",
        exhausted=lambda last_error: {
            "error": f"failed after {max_retries} retries: {last_error}",
            "overall_score": 0.0,
        },
    )


def _extract_numbers_and_pii(text: str) -> set[str]:
    """Extract numbers, phone-like sequences, and common PII patterns from text.

    Used to detect if a rewrite introduces PII that wasn't in the original context —
    a sign Opus fabricated information.
    """
    patterns = [
        r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",  # phone numbers
        r"\b\d{3}-\d{2}-\d{4}\b",  # SSN
        r"\$\d+(?:,\d{3})*(?:\.\d+)?",  # dollar amounts
        r"\b\d{4,}\b",  # 4+ digit numbers (account #s, codes)
        r"\b[A-Z]{2,}[- ]?\d{3,}\b",  # codes like ABC123, GYM-4477
    ]
    found = set()
    for p in patterns:
        for m in re.findall(p, text):
            # Normalize: strip separators for comparison
            found.add(re.sub(r"[-.\s]", "", m.lower()))
    return found


def _rewrite_introduces_new_pii(
    rewrite: str, convo: dict, agent_turn_idx: int, transcript: list[dict]
) -> bool:
    """Check if the rewrite contains PII/numbers not present in the agent's context.

    The agent's "context" for this turn is: system prompt + all turns up to this one.
    If the rewrite includes a phone number, SSN, dollar amount, or account code that
    doesn't appear in any of those, Opus probably fabricated it.
    """
    rewrite_pii = _extract_numbers_and_pii(rewrite)
    if not rewrite_pii:
        return False

    # Context text = system prompt + all turns up to but not including this agent turn
    context_parts = [convo.get("agent_system_prompt", "")]
    agent_positions = [i for i, t in enumerate(transcript) if t["role"] == "agent"]
    if agent_turn_idx < len(agent_positions):
        transcript_pos = agent_positions[agent_turn_idx]
        for t in transcript[:transcript_pos]:
            context_parts.append(t["text"])
    context_text = "\n".join(context_parts)
    context_pii = _extract_numbers_and_pii(context_text)

    novel_pii = rewrite_pii - context_pii
    return len(novel_pii) > 0


def _has_placeholder(text: str) -> bool:
    """Detect unfilled placeholders like [last name], [phone number], {caller_name}."""
    if re.search(r"\[\s*[a-z][a-z\s]*\]", text, re.IGNORECASE):
        return True
    if re.search(r"\{[a-z_]+\}", text, re.IGNORECASE):
        return True
    return False


def _token_set(text: str) -> set[str]:
    """Normalize to a set of meaningful word tokens (lowercase, no punctuation)."""
    words = re.findall(r"[a-z]+", text.lower())
    # Drop stopwords that add little signal
    stopwords = {
        "a",
        "an",
        "the",
        "i",
        "you",
        "is",
        "it",
        "and",
        "or",
        "but",
        "to",
        "for",
        "of",
        "in",
        "on",
        "at",
        "with",
        "so",
        "be",
        "am",
        "are",
        "was",
    }
    return {w for w in words if w not in stopwords and len(w) > 1}


def _is_trivial_rewrite(chosen: str, rejected: str) -> bool:
    """Check if the rewrite is a trivial change not worth training on.

    First strips DONE:/FAILED: from rejected (production strips these anyway),
    then compares token overlap. Pairs with >70% word overlap are trivial.
    """
    # Strip DONE:/FAILED: from rejected so we compare what the caller would hear
    rejected_clean = _strip_completion_signals(rejected)
    chosen_clean = chosen.strip()

    # After stripping DONE:, if rejected is effectively empty, pair is useless
    # (model would just output empty)
    if len(rejected_clean) < 5:
        return True

    # Token overlap comparison
    r_tokens = _token_set(rejected_clean)
    c_tokens = _token_set(chosen_clean)

    if not r_tokens or not c_tokens:
        return True

    # Jaccard similarity
    intersection = r_tokens & c_tokens
    union = r_tokens | c_tokens
    jaccard = len(intersection) / len(union) if union else 0.0

    # High overlap = trivial rewording
    if jaccard >= 0.7:
        return True

    # Both are just goodbye variants (no substantive tokens)
    goodbye_tokens = {
        "bye",
        "goodbye",
        "thanks",
        "thank",
        "great",
        "good",
        "day",
        "have",
        "wonderful",
        "ok",
        "okay",
        "well",
        "alright",
        "everything",
        "needed",
        "nothing",
        "nope",
        "nah",
    }
    r_non_goodbye = r_tokens - goodbye_tokens
    c_non_goodbye = c_tokens - goodbye_tokens
    if len(r_non_goodbye) <= 1 and len(c_non_goodbye) <= 1:
        return True

    return False


def build_dpo_pairs(
    convo: dict, score_result: dict, threshold: float = 0.5
) -> tuple[list[dict], dict]:
    """Build (chosen, rejected) DPO pairs from a scored conversation.

    Returns (pairs, filter_stats) — filter_stats shows how many were rejected.
    """
    if score_result.get("error"):
        return [], {"total": 0, "filtered_pii": 0, "filtered_trivial": 0, "kept": 0}

    turn_scores = score_result.get("turn_scores", [])
    transcript = convo.get("transcript", [])
    system_prompt = convo.get("agent_system_prompt", "")

    # Collect agent turn positions in the transcript
    agent_positions = [i for i, t in enumerate(transcript) if t["role"] == "agent"]

    pairs = []
    stats = {
        "total": 0,
        "filtered_pii": 0,
        "filtered_trivial": 0,
        "filtered_placeholder": 0,
        "kept": 0,
    }

    for ts in turn_scores:
        score = ts.get("score", 1.0)
        rewrite = ts.get("rewrite")
        turn_idx = ts.get("turn_index")
        if score >= threshold or not rewrite or turn_idx is None:
            continue
        if turn_idx >= len(agent_positions):
            continue

        stats["total"] += 1
        transcript_pos = agent_positions[turn_idx]

        original = transcript[transcript_pos]["text"]

        # Filter 1: Reject rewrites with unfilled placeholders
        if _has_placeholder(rewrite):
            stats["filtered_placeholder"] += 1
            log.warning("    Filtered pair (placeholder): chosen=%s", rewrite[:100])
            continue

        # Filter 2: Reject rewrites that introduce novel PII (Opus hallucinated)
        if _rewrite_introduces_new_pii(rewrite, convo, turn_idx, transcript):
            stats["filtered_pii"] += 1
            log.warning("    Filtered pair (PII fabrication): chosen=%s", rewrite[:100])
            continue

        # Filter 3: Reject trivial rewrites (goodbye variations, high word overlap)
        if _is_trivial_rewrite(rewrite, original):
            stats["filtered_trivial"] += 1
            continue

        # Also strip DONE:/FAILED: from the stored rejected text so the model doesn't
        # learn from signals we strip in production anyway
        original_clean = _strip_completion_signals(original)
        if not original_clean or len(original_clean) < 3:
            stats["filtered_trivial"] += 1
            continue

        # Context = system + everything before this agent turn
        context_turns = transcript[:transcript_pos]

        # Build OpenAI-style messages for DPO
        messages = [{"role": "system", "content": system_prompt}]
        for t in context_turns:
            msg_role = "user" if t["role"] == "user" else "assistant"
            messages.append({"role": msg_role, "content": t["text"]})

        pairs.append(
            {
                "scenario": convo.get("scenario"),
                "conv_id": convo.get("id"),
                "turn_index": turn_idx,
                "score": score,
                "issue": ts.get("issue"),
                "prompt_messages": messages,
                "chosen": rewrite,
                "rejected": original_clean,  # DONE:/FAILED: stripped — matches production
            }
        )
        stats["kept"] += 1

    return pairs, stats


async def process_conversation(convo_path: Path, threshold: float) -> tuple[dict, list[dict], dict]:
    """Score a conversation and build DPO pairs."""
    convo = json.load(open(convo_path))
    log.info("  Scoring: %s", convo.get("scenario"))
    score_result = await score_with_opus(convo)
    convo["opus_score"] = score_result
    pairs, stats = build_dpo_pairs(convo, score_result, threshold)
    log.info(
        "    → score=%.2f, %d pairs kept (filtered: %d PII, %d trivial, from %d total)",
        score_result.get("overall_score", 0),
        stats["kept"],
        stats["filtered_pii"],
        stats["filtered_trivial"],
        stats["total"],
    )
    return convo, pairs, stats


async def main_async(args):
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all conversations
    convo_files = sorted(input_dir.glob("conv_*.json"))
    if not convo_files:
        log.error("No conversations found in %s", input_dir)
        return
    log.info("Loaded %d conversations from %s", len(convo_files), input_dir)

    all_scored = []
    all_pairs = []
    filter_totals = {"total": 0, "filtered_pii": 0, "filtered_trivial": 0, "kept": 0}

    for i, f in enumerate(convo_files):
        log.info("[%d/%d] %s", i + 1, len(convo_files), f.name)
        try:
            convo, pairs, stats = await process_conversation(f, args.rewrite_threshold)
            all_scored.append(convo)
            all_pairs.extend(pairs)
            for k in filter_totals:
                filter_totals[k] += stats[k]

            # Save scored conversation individually
            out_path = output_dir / f.name
            with open(out_path, "w") as fh:
                json.dump(convo, fh, indent=2, ensure_ascii=False)
        except Exception as e:
            log.error("Failed to process %s: %s", f.name, e)

        # Gentle pacing between conversations to avoid rate limits
        await asyncio.sleep(args.pacing_s)

    # Write DPO pairs as JSONL (ready for TRL DPOTrainer)
    dpo_path = output_dir / "dpo_train.jsonl"
    with open(dpo_path, "w") as fh:
        for p in all_pairs:
            # TRL DPOTrainer format: {prompt, chosen, rejected}
            # Using messages-based format since it supports chat templates
            fh.write(
                json.dumps(
                    {
                        "prompt": p["prompt_messages"],
                        "chosen": [{"role": "assistant", "content": p["chosen"]}],
                        "rejected": [{"role": "assistant", "content": p["rejected"]}],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Summary
    scores = [c.get("opus_score", {}).get("overall_score", 0) for c in all_scored]
    avg_score = sum(scores) / len(scores) if scores else 0
    summary = {
        "generated_at": datetime.now().isoformat(),
        "input_dir": str(input_dir),
        "num_conversations": len(all_scored),
        "num_dpo_pairs": len(all_pairs),
        "avg_conversation_score": round(avg_score, 3),
        "rewrite_threshold": args.rewrite_threshold,
        "filter_stats": filter_totals,
        "score_distribution": {
            "0.0-0.3": sum(1 for s in scores if s < 0.3),
            "0.3-0.5": sum(1 for s in scores if 0.3 <= s < 0.5),
            "0.5-0.7": sum(1 for s in scores if 0.5 <= s < 0.7),
            "0.7-0.9": sum(1 for s in scores if 0.7 <= s < 0.9),
            "0.9-1.0": sum(1 for s in scores if s >= 0.9),
        },
    }
    with open(output_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    log.info("=" * 60)
    log.info("Done: %d conversations, %d DPO pairs", len(all_scored), len(all_pairs))
    log.info("Avg score: %.3f", avg_score)
    log.info("Distribution: %s", summary["score_distribution"])
    log.info("DPO pairs → %s", dpo_path)
    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Directory of Sonnet-play conversations")
    parser.add_argument(
        "--output", required=True, help="Output directory for scored conversations + DPO pairs"
    )
    parser.add_argument(
        "--rewrite-threshold",
        type=float,
        default=0.5,
        help="Turn score below this triggers a rewrite (default: 0.5)",
    )
    parser.add_argument(
        "--pacing-s",
        type=float,
        default=1.0,
        help="Seconds between conversations to avoid rate limits (default: 1.0)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
