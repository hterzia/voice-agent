"""Clean training data by filtering out known-bad conversations.

Based on a 30k-sample audit that found:
  - 15% of conversations had [Coach] tags (despite the prior session's design saying to remove them)
  - 60% of "outbound" conversations were inverted chatbot Q&A — the agent speaks first as a user,
    and the "user" turns are chatbot-style responses. These are NOT phone calls.
  - 2.56% had unfilled template placeholders like [insert email], [redacted], [new phone number]
  - Only the outbound half has DONE:/FAILED: signals (100% outbound, 0% inbound — expected)

Filter rules (ALL must pass):
  1. No [Coach] tags anywhere
  2. First non-system message must be role=user (matches production format; rejects inverted outbound
     and inbound conversations where assistant greets first instead of the production "Hello!")
  3. Message roles alternate (no consecutive same-role turns)
  4. No empty content
  5. 4 ≤ num messages ≤ 40
  6. No unfilled data placeholders in assistant turns (e.g. [insert email], [redacted])
     Allowed placeholders: [result], [reason] in system prompts only (these are template instructions)
  7. First message must be a system prompt

Usage:
    python -m training.data_pipeline.filter_clean \
        --input training/data/converted_v5/train_30k.jsonl \
        --output training/data/converted_v5/train_30k_clean.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)


# ─── Placeholder detection ───────────────────────────────────────────────────

# Allowed placeholders — these are intentional template markers in system prompts
# (the model learns to fill them in when emitting the DONE:/FAILED: signal)
ALLOWED_PLACEHOLDERS = {"[result]", "[reason]", "[coach]"}

# Patterns that match bad/unfilled data placeholders
BAD_PLACEHOLDER_RE = re.compile(
    r"\["
    r"(?:"
    r"(?:insert|new|old|fake|unknown|provided by|not provided|not specified|redacted|to be provided)"
    r"[^\]]*"
    r"|"
    r"(?:origin|destination|caller|date|username|email|phone number|account number|address|amount)"
    r"[^\]]*"
    r")"
    r"\]",
    re.IGNORECASE,
)

# Markdown link syntax like [text](url) — model would speak literal brackets/parens
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(\s*(?:https?://|mailto:)[^)]+\)")

# Raw URLs embedded in speech
URL_RE = re.compile(r"https?://\S+")

# Masked PII placeholders: xxxx, XXXX, ****, ____, ####
# Matches runs of 3+ of these characters, optionally separated by dashes/spaces/dots
MASKED_PII_RE = re.compile(
    r"[xX*_#]{3,}"  # 3+ consecutive mask chars
    r"|[xX*_#]{2,}[-.\s][xX*_#]{2,}"  # mask-sep-mask pattern (e.g. ***-****)
)

# Regex to extract the caller_name from an outbound system prompt: "help Wei by handling"
OUTBOUND_CALLER_NAME_RE = re.compile(r"help\s+(\w+)\s+by", re.IGNORECASE)

# Regex to catch assistant self-introductions
SELF_INTRO_RE = re.compile(r"(?:I'm|I am|my name is|this is)\s+(\w+)", re.IGNORECASE)

# Regex to detect a receptionist (user turn) addressing the caller by name
# e.g. "Sure thing, Bobby" or "Alright Jessie," or "Thank you, Mona."
USER_ADDRESSES_NAME_RE = re.compile(
    r"(?:thank you|sure|alright|okay|yes|of course|certainly|no problem|great|perfect|excellent|sorry|hello|hi)(?:\s+thing|\s+then)?,?\s+(\w+)[,.!]",
    re.IGNORECASE,
)
# Words that look like names but are actually pronouns/honorifics
NON_NAME_WORDS = {
    "sir",
    "ma'am",
    "maam",
    "mister",
    "miss",
    "missus",
    "madam",
    "there",
    "here",
    "well",
    "everyone",
    "anyone",
    "then",
    "now",
    "folks",
    "people",
    "friend",
    "honey",
    "dear",
    "buddy",
    "the",
    "a",
    "an",
    "this",
    "that",
    "they",
    "he",
    "she",
    "it",
    "we",
    "us",
    "you",
    "I",
    "me",
    "my",
    "your",
    "his",
    "her",
}


def has_coach_tag(conv: dict) -> bool:
    """Detect any [Coach] or [coach] marker in any message."""
    for m in conv.get("messages", []):
        if "[Coach]" in m.get("content", "") or "[coach]" in m.get("content", ""):
            return True
    return False


def has_bad_placeholder_in_assistant(conv: dict) -> bool:
    """Detect unfilled template placeholders in any assistant turn."""
    for m in conv.get("messages", []):
        if m.get("role") != "assistant":
            continue
        content = m.get("content", "")
        for match in BAD_PLACEHOLDER_RE.finditer(content):
            if match.group().lower() not in ALLOWED_PLACEHOLDERS:
                return True
    return False


def has_bad_placeholder_in_user(conv: dict) -> bool:
    """Detect unfilled template placeholders in any user turn (less severe but still malformed)."""
    for m in conv.get("messages", []):
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        for match in BAD_PLACEHOLDER_RE.finditer(content):
            if match.group().lower() not in ALLOWED_PLACEHOLDERS:
                return True
    return False


# ─── Structural checks ──────────────────────────────────────────────────────


def has_valid_first_message(conv: dict) -> bool:
    """First message must be system."""
    msgs = conv.get("messages", [])
    return bool(msgs) and msgs[0].get("role") == "system"


def has_valid_length(conv: dict) -> tuple[bool, str]:
    """Conversation must have 4-40 messages."""
    n = len(conv.get("messages", []))
    if n < 4:
        return False, "too_short"
    if n > 40:
        return False, "too_long"
    return True, ""


def first_non_system_is_user(conv: dict) -> bool:
    """After the system prompt, the first message should be from the user.

    This matches production:
      - Outbound: business answers the phone first (user)
      - Inbound: after the pre-generated "Hello!", caller speaks first (user)

    Rejects inverted outbound (where assistant starts asking questions) AND
    rejects inbound conversations where the assistant gives a second greeting.
    """
    msgs = conv.get("messages", [])
    if len(msgs) < 2:
        return False
    return msgs[1].get("role") == "user"


def has_valid_alternation(conv: dict) -> bool:
    """Messages after the system prompt must alternate user/assistant."""
    msgs = conv.get("messages", [])
    if len(msgs) < 2:
        return False
    prev_role = None
    for m in msgs[1:]:
        role = m.get("role")
        if role not in ("user", "assistant"):
            return False
        if prev_role == role:
            return False
        prev_role = role
    return True


def has_empty_messages(conv: dict) -> bool:
    """Any message with empty or whitespace-only content."""
    for m in conv.get("messages", []):
        if not m.get("content", "").strip():
            return True
    return False


def has_bad_system_prompt(conv: dict) -> bool:
    """System prompt must not contain unfilled data placeholders (only [result]/[reason] allowed)."""
    msgs = conv.get("messages", [])
    if not msgs or msgs[0].get("role") != "system":
        return True
    sys_content = msgs[0].get("content", "")
    for match in BAD_PLACEHOLDER_RE.finditer(sys_content):
        if match.group().lower() not in ALLOWED_PLACEHOLDERS:
            return True
    return False


def has_markdown_or_url(conv: dict) -> bool:
    """Detect markdown link syntax or raw URLs in any assistant turn.

    Speaking '[email](mailto:email)' aloud would sound terrible; same for raw URLs.
    """
    for m in conv.get("messages", []):
        if m.get("role") != "assistant":
            continue
        content = m.get("content", "")
        if MARKDOWN_LINK_RE.search(content) or URL_RE.search(content):
            return True
    return False


def has_masked_pii(conv: dict) -> bool:
    """Detect masked-out placeholders like 'xxxxx-xxxx-xxxx' in any turn.

    These are anonymization artifacts from the source datasets — the model
    should never speak literal 'xxxxx' on a call.
    """
    for m in conv.get("messages", []):
        content = m.get("content", "")
        if MASKED_PII_RE.search(content):
            return True
    return False


def has_name_mismatch(conv: dict) -> bool:
    """For outbound conversations, the caller_name in the system prompt must match
    the name the assistant introduces itself with (if any).

    Catches the v5 data corruption where the system says 'help Maria' but the
    assistant says 'Hi, I'm Elisa' because the inverted chatbot conversation
    kept the original speaker's name.

    Only applies to outbound. Inbound isn't affected (the receptionist introduces
    themselves with whatever name they want; the caller_name isn't a variable).
    """
    msgs = conv.get("messages", [])
    if not msgs:
        return False

    sys_content = msgs[0].get("content", "")
    if "Your job is to help" not in sys_content:
        return False  # Not outbound — skip this check

    name_match = OUTBOUND_CALLER_NAME_RE.search(sys_content)
    if not name_match:
        return False  # Can't determine expected name — skip
    expected = name_match.group(1).lower()

    # Check all assistant turns for self-introductions
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        content = m.get("content", "")
        intro = SELF_INTRO_RE.search(content)
        if intro:
            actual = intro.group(1).lower()
            # Skip common pronouns and generic phrases that the regex might match
            if actual in (
                "calling",
                "here",
                "looking",
                "trying",
                "hoping",
                "wondering",
                "sorry",
                "just",
                "not",
                "interested",
                "going",
            ):
                continue
            if actual != expected:
                return True
            # Matching name found — safe
            return False

    # No self-intro found — check if the receptionist addresses the caller by a wrong name
    for m in msgs:
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        for match in USER_ADDRESSES_NAME_RE.finditer(content):
            name = match.group(1).lower()
            if name in NON_NAME_WORDS or len(name) < 3:
                continue
            if name != expected:
                return True

    return False  # No name references found — assume OK


# ─── Main filter ────────────────────────────────────────────────────────────


def classify(conv: dict) -> tuple[bool, str]:
    """Apply all filters in order. Returns (keep, reason_if_rejected)."""

    # Structural validity first — these are show-stoppers
    if not has_valid_first_message(conv):
        return False, "no_system_prompt"

    valid_len, len_reason = has_valid_length(conv)
    if not valid_len:
        return False, len_reason

    if has_empty_messages(conv):
        return False, "empty_message"

    if not has_valid_alternation(conv):
        return False, "bad_alternation"

    # Role structure — rejects inverted outbound + assistant-greet inbound
    if not first_non_system_is_user(conv):
        return False, "assistant_speaks_first"

    # Content hygiene
    if has_coach_tag(conv):
        return False, "coach_contamination"

    if has_bad_placeholder_in_assistant(conv):
        return False, "placeholder_in_assistant"

    if has_bad_placeholder_in_user(conv):
        return False, "placeholder_in_user"

    if has_bad_system_prompt(conv):
        return False, "placeholder_in_system"

    if has_markdown_or_url(conv):
        return False, "markdown_or_url"

    if has_masked_pii(conv):
        return False, "masked_pii"

    if has_name_mismatch(conv):
        return False, "name_mismatch"

    return True, ""


def get_category(conv: dict) -> str:
    """Classify as inbound / outbound / unknown based on system prompt."""
    msgs = conv.get("messages", [])
    if not msgs or msgs[0].get("role") != "system":
        return "unknown"
    sys_content = msgs[0].get("content", "")
    if "Your job is to help" in sys_content:
        return "outbound"
    if "You are answering a phone call" in sys_content:
        return "inbound"
    return "unknown"


def filter_file(input_path: Path, output_path: Path) -> dict:
    """Filter a JSONL training file and write the clean subset."""
    stats = {
        "total": 0,
        "kept": 0,
        "rejected": 0,
    }
    rejection_reasons = Counter()
    kept_by_category = Counter()
    rejected_by_category = Counter()

    kept_conversations = []

    with open(input_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                conv = json.loads(line)
            except json.JSONDecodeError as e:
                log.warning("Skipping malformed JSON line: %s", e)
                continue

            stats["total"] += 1
            category = get_category(conv)

            keep, reason = classify(conv)
            if keep:
                stats["kept"] += 1
                kept_by_category[category] += 1
                kept_conversations.append(conv)
            else:
                stats["rejected"] += 1
                rejection_reasons[reason] += 1
                rejected_by_category[(category, reason)] += 1

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for conv in kept_conversations:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    stats["rejection_reasons"] = dict(rejection_reasons)
    stats["kept_by_category"] = dict(kept_by_category)
    return stats


def print_report(stats: dict, input_path: Path, output_path: Path) -> None:
    """Pretty-print the filter report."""
    total = stats["total"]
    kept = stats["kept"]
    rejected = stats["rejected"]

    log.info("=" * 70)
    log.info("FILTER REPORT")
    log.info("=" * 70)
    log.info("Input:  %s", input_path)
    log.info("Output: %s", output_path)
    log.info("")
    log.info("Total:    %d", total)
    log.info("Kept:     %d (%.1f%%)", kept, 100 * kept / total if total else 0)
    log.info("Rejected: %d (%.1f%%)", rejected, 100 * rejected / total if total else 0)
    log.info("")
    log.info("Kept by category:")
    for cat, n in sorted(stats["kept_by_category"].items()):
        log.info("  %-10s %d", cat, n)
    log.info("")
    log.info("Rejection reasons (ordered by count):")
    for reason, count in sorted(stats["rejection_reasons"].items(), key=lambda x: -x[1]):
        log.info("  %-30s %d (%.1f%%)", reason, count, 100 * count / total if total else 0)
    log.info("=" * 70)


def sample_verify(output_path: Path, n_samples: int = 3) -> None:
    """Print a few random samples from the output to sanity-check."""
    import random

    with open(output_path) as f:
        lines = f.readlines()
    if not lines:
        log.error("Output file is empty!")
        return

    log.info("")
    log.info("=" * 70)
    log.info("SAMPLE VERIFICATION — %d random conversations from output", n_samples)
    log.info("=" * 70)

    samples = random.sample(lines, min(n_samples, len(lines)))
    for i, line in enumerate(samples):
        conv = json.loads(line)
        msgs = conv["messages"]
        cat = get_category(conv)
        log.info("")
        log.info("--- Sample %d/%d [%s] (%d messages) ---", i + 1, n_samples, cat, len(msgs))
        for _j, m in enumerate(msgs[:8]):
            role = m["role"]
            content = m["content"]
            if role == "system":
                # Truncate system prompts
                content_preview = content[:100].replace("\n", " ")
                log.info("  [%s] %s...", role, content_preview)
            else:
                content_preview = content[:150].replace("\n", " ")
                log.info("  [%s] %s", role, content_preview)
        if len(msgs) > 8:
            log.info("  ... (%d more messages)", len(msgs) - 8)


def main():
    parser = argparse.ArgumentParser(description="Filter training data to clean subset")
    parser.add_argument("--input", required=True, help="Input JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument(
        "--samples", type=int, default=3, help="Number of samples to print for verification"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        log.error("Input file not found: %s", input_path)
        raise SystemExit(1)

    log.info("Filtering %s → %s", input_path, output_path)
    stats = filter_file(input_path, output_path)
    print_report(stats, input_path, output_path)
    sample_verify(output_path, args.samples)

    # Write stats JSON alongside the output
    stats_path = output_path.with_suffix(".stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Stats saved to: %s", stats_path)


if __name__ == "__main__":
    main()
