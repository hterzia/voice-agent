"""Prepare SFT and DPO training data from scored conversations.

Generates training datasets:
- SFT: high-scoring conversations (>0.8) with manager reasoning (Orca pattern)
- DPO: low-scoring turns (<0.5) with Opus rewrites as chosen/rejected pairs
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

log = logging.getLogger(__name__)


def prepare_sft_examples(conversation: dict, threshold: float = 0.8) -> list[dict]:
    """Extract SFT training examples from a high-scoring conversation."""
    score_data = conversation.get("score") or {}
    overall = score_data.get("overall_score") or 0.0
    if overall < threshold:
        return []

    transcript = conversation.get("transcript", [])
    guidance_log = conversation.get("manager_guidance", [])
    system_prompt = conversation.get("system_prompt", "")
    examples = []
    # Start history with system prompt if available
    history = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    for entry in transcript:
        if entry["role"] == "agent":
            turn_num = len([e for e in history if e["role"] == "user"])
            guidance = None
            for g in guidance_log:
                if g.get("before_turn") == turn_num:
                    guidance = g.get("guidance")
                    break

            messages = list(history)
            if guidance:
                messages.append(
                    {
                        "role": "system",
                        "content": f"[Manager reasoning]: {json.dumps(guidance)}",
                    }
                )

            examples.append(
                {
                    "messages": messages + [{"role": "assistant", "content": entry["text"]}],
                }
            )

        history.append(
            {
                "role": "user" if entry["role"] == "user" else "assistant",
                "content": entry["text"],
            }
        )

    return examples


def prepare_dpo_pairs(conversation: dict) -> list[dict]:
    """Extract DPO pairs from conversations with Opus rewrites."""
    score_data = conversation.get("score") or conversation.get("tier2_score") or {}
    rewrites = score_data.get("suggested_rewrites", [])
    if not rewrites:
        return []

    transcript = conversation.get("transcript", [])
    pairs = []

    system_prompt = conversation.get("system_prompt", "")

    for rw in rewrites:
        turn_idx = rw.get("turn", 0)
        original = rw.get("original", "")
        rewrite = rw.get("rewrite", "")
        if not original or not rewrite:
            continue

        context = []
        if system_prompt:
            context.append({"role": "system", "content": system_prompt})
        agent_turn_count = 0
        for entry in transcript:
            if entry["role"] == "agent":
                agent_turn_count += 1
                if agent_turn_count == turn_idx:
                    break
            context.append(
                {
                    "role": "user" if entry["role"] == "user" else "assistant",
                    "content": entry["text"],
                }
            )

        pairs.append({"prompt": context, "chosen": rewrite, "rejected": original})

    return pairs


def build_datasets(
    scored_dir: str,
    real_calls_dir: str | None,
    output_dir: str,
    sft_threshold: float = 0.8,
    val_split: float = 0.2,
    real_calls_assume_gold: bool = False,
) -> dict:
    """Build SFT and DPO datasets from scored conversations and real calls.

    Args:
        scored_dir: Directory of scored self-play conversation JSON files.
        real_calls_dir: Optional directory tree containing real-call
            ``transcript.json`` files (each optionally paired with a
            ``score.json`` sibling containing at least
            ``{"overall_score": <float 0-1>}`` — e.g. produced by
            ``training/eval/score.py`` for self-play, or manually for real calls).
        output_dir: Destination for the generated ``.jsonl`` datasets.
        sft_threshold: Minimum overall score to include a conversation as an
            SFT example (default 0.8).
        val_split: Fraction of examples held out for validation (default 0.2).
        real_calls_assume_gold: When *False* (the default), real calls that
            have no ``score.json`` sibling are **skipped** and a warning is
            logged — unscored recordings may be failed calls or partial logs
            and should not contribute to training data without explicit vetting.
            Set to *True* only when you have manually confirmed that all
            recordings in ``real_calls_dir`` are high-quality (e.g. controlled
            test fixtures) and want to treat them as implicit 1.0-score data.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_sft = []
    all_dpo = []

    scored_path = Path(scored_dir)
    if scored_path.exists():
        for f in sorted(scored_path.glob("*.json")):
            with open(f) as fh:
                convo = json.load(fh)
            all_sft.extend(prepare_sft_examples(convo, threshold=sft_threshold))
            all_dpo.extend(prepare_dpo_pairs(convo))

    if real_calls_dir:
        skipped_unscored = 0
        for transcript_file in sorted(Path(real_calls_dir).rglob("transcript.json")):
            score_file = transcript_file.parent / "score.json"
            with open(transcript_file) as f:
                transcript = json.load(f)
            if score_file.exists():
                with open(score_file) as f:
                    score = json.load(f)
            elif real_calls_assume_gold:
                log.info(
                    "Real call without score (assume_gold=True), treating as gold: %s",
                    transcript_file.parent.name,
                )
                score = {"overall_score": 1.0}
            else:
                skipped_unscored += 1
                log.debug("Skipping unscored real call: %s", transcript_file.parent.name)
                continue
            if transcript:
                convo = {"transcript": transcript, "score": score, "manager_guidance": []}
                all_sft.extend(prepare_sft_examples(convo, threshold=sft_threshold))
                all_dpo.extend(prepare_dpo_pairs(convo))
        if skipped_unscored:
            log.warning(
                "Skipped %d unscored real call(s) — each call dir needs a score.json sibling of "
                'transcript.json containing at least {"overall_score": <float 0-1>} (e.g. from '
                "training/eval/score.py), or pass real_calls_assume_gold=True to include them unconditionally.",
                skipped_unscored,
            )

    random.shuffle(all_sft)
    random.shuffle(all_dpo)

    sft_split = int(len(all_sft) * (1 - val_split))
    dpo_split = int(len(all_dpo) * (1 - val_split))

    datasets = {
        "sft_train": all_sft[:sft_split],
        "sft_val": all_sft[sft_split:],
        "dpo_train": all_dpo[:dpo_split],
        "dpo_val": all_dpo[dpo_split:],
    }

    for name, data in datasets.items():
        with open(output_path / f"{name}.jsonl", "w") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {k: len(v) for k, v in datasets.items()}
    with open(output_path / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info("Dataset stats: %s", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Prepare SFT/DPO training data")
    parser.add_argument("--scored", required=True)
    parser.add_argument("--real-calls", default=None)
    parser.add_argument("--output", default="training/data/prepared")
    parser.add_argument("--sft-threshold", type=float, default=0.8)
    parser.add_argument(
        "--real-calls-assume-gold",
        action="store_true",
        default=False,
        help=(
            "Treat real calls without a score.json as gold SFT data (score 1.0). "
            "By default unscored real calls are skipped to avoid training on "
            "unvetted recordings."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    build_datasets(
        args.scored,
        args.real_calls,
        args.output,
        args.sft_threshold,
        real_calls_assume_gold=args.real_calls_assume_gold,
    )


if __name__ == "__main__":
    main()
