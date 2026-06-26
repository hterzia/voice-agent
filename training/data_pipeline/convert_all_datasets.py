"""Comprehensive dataset converter — converts ALL available dialogue datasets
into unified phone agent training format with [Coach] supervision injection.

Output format per line (JSONL):
{
    "messages": [
        {"role": "system", "content": "You are a phone agent..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."},
        ...
    ],
    "source": "dataset_name",
    "domain": "booking"
}

Usage:
    python -m training.convert_all_datasets --output training/data/converted_v2
    python -m training.convert_all_datasets --only multiwoz --output training/data/converted_v2
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Phone-style system prompts
# ---------------------------------------------------------------------------

_INBOUND_STYLE = (
    "\n\nSTYLE:\n"
    "- One or two short sentences per turn, like a real person on the phone.\n"
    "- Listen to what they need, then help them with it.\n"
    "- When they give you details, repeat them back to confirm.\n"
    "- Each response should move the conversation forward."
)

PHONE_SYSTEM_PROMPTS = {
    "booking": "You are answering a phone call about a booking request." + _INBOUND_STYLE,
    "restaurant": "You are answering a phone call at a restaurant." + _INBOUND_STYLE,
    "hotel": "You are answering a phone call at a hotel front desk." + _INBOUND_STYLE,
    "flight": "You are answering a phone call about flight booking." + _INBOUND_STYLE,
    "taxi": "You are answering a phone call to arrange a taxi." + _INBOUND_STYLE,
    "train": "You are answering a phone call about train tickets." + _INBOUND_STYLE,
    "attraction": "You are answering a phone call about local attractions." + _INBOUND_STYLE,
    "customer_service": "You are answering a customer service phone call." + _INBOUND_STYLE,
    "negotiation": "You are answering a phone call to negotiate a deal." + _INBOUND_STYLE,
    "movie_tickets": "You are answering a phone call about movie tickets." + _INBOUND_STYLE,
    "food_ordering": "You are answering a phone call for a food order." + _INBOUND_STYLE,
    "coffee_ordering": "You are answering a phone call for a coffee order." + _INBOUND_STYLE,
    "auto_repair": "You are answering a phone call at an auto repair shop." + _INBOUND_STYLE,
    "rideshare": "You are answering a phone call to arrange a ride." + _INBOUND_STYLE,
    "music": "You are answering a phone call about music recommendations." + _INBOUND_STYLE,
    "sports": "You are answering a phone call about sports tickets." + _INBOUND_STYLE,
    "airline": "You are answering a phone call at an airline." + _INBOUND_STYLE,
    "banking": "You are answering a phone call at a bank." + _INBOUND_STYLE,
    "telecom": "You are answering a phone call at a telecom provider." + _INBOUND_STYLE,
    "travel": "You are answering a phone call about travel planning." + _INBOUND_STYLE,
    "scheduling": "You are answering a phone call to schedule an appointment." + _INBOUND_STYLE,
    "navigation": "You are answering a phone call about directions." + _INBOUND_STYLE,
    "weather": "You are answering a phone call about weather information." + _INBOUND_STYLE,
    "general": "You are answering a phone call." + _INBOUND_STYLE,
}


def phone_system_prompt(domain: str) -> str:
    """Get a phone-style system prompt for the given domain."""
    key = domain.lower().replace(" ", "_").replace(",", "")
    # Try exact match first
    if key in PHONE_SYSTEM_PROMPTS:
        return PHONE_SYSTEM_PROMPTS[key]
    # Try partial match
    for k, v in PHONE_SYSTEM_PROMPTS.items():
        if k in key or key in k:
            return v
    return PHONE_SYSTEM_PROMPTS["general"]


# ---------------------------------------------------------------------------
# [Coach] supervision injection
# ---------------------------------------------------------------------------

COACH_INTENTS = [
    "greeting",
    "confirming booking",
    "asking for details",
    "providing information",
    "handling objection",
    "closing the call",
    "verifying identity",
    "processing request",
    "offering alternative",
    "apologizing",
    "escalating issue",
    "summarizing order",
    "confirming payment",
    "scheduling appointment",
    "explaining policy",
    "upselling",
    "collecting feedback",
    "transferring call",
    "resolving complaint",
    "checking availability",
]

COACH_APPROACHES = [
    "ask for preferred time",
    "confirm the details before proceeding",
    "summarize what you heard",
    "offer two options",
    "ask if there is anything else",
    "empathize with the caller",
    "repeat back the key info",
    "move toward closing",
    "ask a clarifying question",
    "suggest the most popular option",
    "acknowledge their frustration",
    "provide a brief explanation",
    "confirm the name and number",
    "double-check the order",
    "offer to send a confirmation",
    "explain the next steps",
    "ask about preferences",
    "reassure the caller",
    "pivot to resolution",
    "keep it simple and direct",
]


def generate_coach_message(turn_idx: int, total_turns: int) -> str:
    """Generate a realistic [Coach] supervision message."""
    progress = min(100, int((turn_idx / max(total_turns, 1)) * 100))
    intent = random.choice(COACH_INTENTS)
    approach = random.choice(COACH_APPROACHES)
    return f'[Coach] progress={progress}% intent="{intent}" approach="{approach}"'


def inject_coach_messages(
    messages: list[dict],
    injection_rate: float = 0.30,
) -> list[dict]:
    """Inject [Coach] supervision messages into a conversation.

    Inserts a system message with coaching before ~30% of assistant turns.
    """
    result = []
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not assistant_indices:
        return messages

    total_turns = len(assistant_indices)
    inject_count = max(1, int(total_turns * injection_rate))
    # Pick random assistant turns to coach (not the first one usually)
    candidates = assistant_indices[1:] if len(assistant_indices) > 2 else assistant_indices
    inject_at = set(random.sample(candidates, min(inject_count, len(candidates))))

    for i, msg in enumerate(messages):
        if i in inject_at:
            turn_num = assistant_indices.index(i)
            coach_msg = generate_coach_message(turn_num, total_turns)
            result.append({"role": "system", "content": coach_msg})
        result.append(msg)

    return result


# ---------------------------------------------------------------------------
# Quality filter
# ---------------------------------------------------------------------------


def quality_filter(conversations: list[dict]) -> tuple[list[dict], dict]:
    """Remove low-quality conversations. Returns (clean, removal_stats)."""
    clean = []
    removed = {
        "too_short": 0,
        "too_long": 0,
        "empty_response": 0,
        "response_too_long": 0,
        "identical": 0,
        "repetition": 0,
        "chatbot_style": 0,
    }

    chatbot_patterns = re.compile(
        r"(as an ai|i'm an ai|language model|helpful assistant|"
        r"i don't have personal|i cannot feel|i'm just a program|"
        r"as a virtual assistant|i'm a chatbot)",
        re.IGNORECASE,
    )

    for convo in conversations:
        messages = convo["messages"]

        # Min 3 assistant turns
        assistant_texts = [m["content"] for m in messages if m["role"] == "assistant"]
        if len(assistant_texts) < 3:
            removed["too_short"] += 1
            continue

        # Max 40 assistant turns
        if len(assistant_texts) > 40:
            removed["too_long"] += 1
            continue

        # No empty responses
        if any(not t.strip() for t in assistant_texts):
            removed["empty_response"] += 1
            continue

        # No assistant response over 200 chars
        if any(len(t) > 200 for t in assistant_texts):
            removed["response_too_long"] += 1
            continue

        # All assistant turns identical
        if len(set(assistant_texts)) == 1 and len(assistant_texts) > 2:
            removed["identical"] += 1
            continue

        # Any phrase repeated 3+ times
        counts = Counter(assistant_texts)
        if any(v >= 3 for v in counts.values()):
            removed["repetition"] += 1
            continue

        # No chatbot-style responses
        all_text = " ".join(assistant_texts)
        if chatbot_patterns.search(all_text):
            removed["chatbot_style"] += 1
            continue

        clean.append(convo)

    total_removed = sum(removed.values())
    log.info(
        "Quality filter: %d -> %d (removed %d: %s)",
        len(conversations),
        len(clean),
        total_removed,
        removed,
    )
    return clean, removed


# ---------------------------------------------------------------------------
# Base converter
# ---------------------------------------------------------------------------


class DatasetConverter(ABC):
    name: str = "unknown"

    @abstractmethod
    def convert(self, raw_path: Path) -> list[dict]:
        """Convert raw dataset to unified chat format."""
        ...


# ---------------------------------------------------------------------------
# SGD (Schema-Guided Dialogue)
# ---------------------------------------------------------------------------


class SGDConverter(DatasetConverter):
    name = "sgd"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []
        for split_dir in ["train", "dev", "test"]:
            split_path = raw_path / split_dir
            if not split_path.exists():
                continue
            for json_file in sorted(split_path.glob("dialogues_*.json")):
                with open(json_file) as f:
                    dialogues = json.load(f)
                for dialogue in dialogues:
                    services = dialogue.get("services", [])
                    domain = "_".join(s.lower() for s in services) if services else "general"
                    messages = [{"role": "system", "content": phone_system_prompt(domain)}]
                    for turn in dialogue.get("turns", []):
                        speaker = turn.get("speaker", "").upper()
                        utterance = turn.get("utterance", "").strip()
                        if not utterance:
                            continue
                        if speaker == "USER":
                            messages.append({"role": "user", "content": utterance})
                        elif speaker == "SYSTEM":
                            messages.append({"role": "assistant", "content": utterance})
                    if len([m for m in messages if m["role"] != "system"]) >= 3:
                        results.append({"messages": messages, "source": "sgd", "domain": domain})
        log.info("SGD: converted %d dialogues", len(results))
        return results


# ---------------------------------------------------------------------------
# Customer Service 200K — USE ALL (no cap)
# ---------------------------------------------------------------------------


class CustomerService200KConverter(DatasetConverter):
    name = "customer_service_200k"

    def convert(self, raw_path: Path) -> list[dict]:
        from datasets import load_from_disk

        ds = load_from_disk(str(raw_path))
        results = []
        seen_ids: set[str] = set()

        for split in ds:
            for entry in ds[split]:
                conv_id = entry.get("conversation_id", "")
                if conv_id in seen_ids:
                    continue
                seen_ids.add(conv_id)

                history = entry.get("history") or []
                if len(history) < 3:
                    continue

                messages = [{"role": "system", "content": phone_system_prompt("customer_service")}]
                for turn in history:
                    speaker = turn.get("speaker", "")
                    text = (turn.get("text") or "").strip()
                    if not text:
                        continue
                    if speaker == "agent":
                        messages.append({"role": "assistant", "content": text})
                    else:
                        messages.append({"role": "user", "content": text})

                non_system = [m for m in messages if m["role"] != "system"]
                if len(non_system) >= 3:
                    results.append(
                        {
                            "messages": messages,
                            "source": "customer_service_200k",
                            "domain": "customer_service",
                        }
                    )

        log.info("Customer Service 200K: converted %d conversations", len(results))
        return results


# ---------------------------------------------------------------------------
# SpokenWOZ
# ---------------------------------------------------------------------------


class SpokenWOZConverter(DatasetConverter):
    name = "spokenwoz"

    def convert(self, raw_path: Path) -> list[dict]:
        from datasets import load_from_disk

        ds = load_from_disk(str(raw_path))
        results = []

        dialogues: dict[str, dict] = {}
        for split in ds:
            text_cols = [c for c in ds[split].column_names if c not in ("audio", "agent_audio")]
            text_ds = ds[split].select_columns(text_cols)
            for entry in text_ds:
                dial_id = entry.get("wav_id", "") or str(len(dialogues))
                text = (entry.get("text") or "").strip()
                agent_text = (entry.get("agent_text") or "").strip()
                domains = entry.get("domains") or []

                if dial_id not in dialogues:
                    dialogues[dial_id] = {"turns": [], "domains": domains}

                if text:
                    dialogues[dial_id]["turns"].append({"role": "user", "content": text})
                if agent_text:
                    dialogues[dial_id]["turns"].append({"role": "assistant", "content": agent_text})

        for _dial_id, data in dialogues.items():
            turns = data["turns"]
            if len(turns) < 3:
                continue
            domain = ", ".join(data["domains"]) if data["domains"] else "general"
            messages = [{"role": "system", "content": phone_system_prompt(domain)}]
            messages.extend(turns)
            results.append({"messages": messages, "source": "spokenwoz", "domain": domain})

        log.info("SpokenWOZ: converted %d dialogues", len(results))
        return results


# ---------------------------------------------------------------------------
# MultiWOZ 2.2
# ---------------------------------------------------------------------------


class MultiWOZConverter(DatasetConverter):
    name = "multiwoz"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []
        # Use MultiWOZ 2.2 format (SGD-style JSON)
        data_dir = raw_path / "data" / "MultiWOZ_2.2"
        if not data_dir.exists():
            log.warning("MultiWOZ 2.2 data not found at %s", data_dir)
            return results

        for split_dir in ["train", "dev", "test"]:
            split_path = data_dir / split_dir
            if not split_path.exists():
                continue
            for json_file in sorted(split_path.glob("dialogues_*.json")):
                with open(json_file) as f:
                    dialogues = json.load(f)
                for dialogue in dialogues:
                    services = dialogue.get("services", [])
                    domain = "_".join(s.lower() for s in services) if services else "general"
                    messages = [{"role": "system", "content": phone_system_prompt(domain)}]
                    for turn in dialogue.get("turns", []):
                        speaker = turn.get("speaker", "").upper()
                        utterance = turn.get("utterance", "").strip()
                        if not utterance:
                            continue
                        if speaker == "USER":
                            messages.append({"role": "user", "content": utterance})
                        elif speaker == "SYSTEM":
                            messages.append({"role": "assistant", "content": utterance})
                    non_system = [m for m in messages if m["role"] != "system"]
                    if len(non_system) >= 3:
                        results.append(
                            {"messages": messages, "source": "multiwoz", "domain": domain}
                        )

        log.info("MultiWOZ: converted %d dialogues", len(results))
        return results


# ---------------------------------------------------------------------------
# Taskmaster (TM-1, TM-2, TM-3, TM-4)
# ---------------------------------------------------------------------------

# Map instruction_id prefixes to domains
_TM_DOMAIN_MAP = {
    "restaurant": "restaurant",
    "pizza": "food_ordering",
    "coffee": "coffee_ordering",
    "movie": "movie_tickets",
    "auto": "auto_repair",
    "uber": "rideshare",
    "lyft": "rideshare",
    "flight": "flight",
    "hotel": "hotel",
    "food": "food_ordering",
    "music": "music",
    "sport": "sports",
}


def _tm_domain(instruction_id: str | None, vertical: str | None) -> str:
    """Infer domain from Taskmaster instruction_id or vertical field."""
    text = (instruction_id or vertical or "").lower()
    for key, domain in _TM_DOMAIN_MAP.items():
        if key in text:
            return domain
    return "general"


class TaskmasterConverter(DatasetConverter):
    name = "taskmaster"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []

        # TM-1: self-dialogs.json + woz-dialogs.json
        for fname in ["self-dialogs.json", "woz-dialogs.json"]:
            fpath = raw_path / "TM-1-2019" / fname
            if fpath.exists():
                results.extend(self._convert_tm_file(fpath, "taskmaster_1"))

        # TM-2: data/*.json (flights.json, hotels.json, etc.)
        tm2_dir = raw_path / "TM-2-2020" / "data"
        if tm2_dir.exists():
            for json_file in sorted(tm2_dir.glob("*.json")):
                results.extend(self._convert_tm_file(json_file, "taskmaster_2"))

        # TM-3: data/data_*.json
        tm3_dir = raw_path / "TM-3-2020" / "data"
        if tm3_dir.exists():
            for json_file in sorted(tm3_dir.glob("data_*.json")):
                results.extend(self._convert_tm_file(json_file, "taskmaster_3"))

        # TM-4: data/data_*.json
        tm4_dir = raw_path / "TM-4-2024" / "data"
        if tm4_dir.exists():
            for json_file in sorted(tm4_dir.glob("data_*.json")):
                results.extend(self._convert_tm_file(json_file, "taskmaster_4"))

        log.info("Taskmaster: converted %d dialogues total", len(results))
        return results

    def _convert_tm_file(self, fpath: Path, source: str) -> list[dict]:
        """Convert a single Taskmaster JSON file."""
        results = []
        with open(fpath) as f:
            dialogues = json.load(f)

        if isinstance(dialogues, dict):
            # Shouldn't happen for TM files, but handle gracefully
            return results

        for dialogue in dialogues:
            instruction_id = dialogue.get("instruction_id")
            vertical = dialogue.get("vertical")
            domain = _tm_domain(instruction_id, vertical)
            utterances = dialogue.get("utterances", [])
            if not utterances:
                continue

            messages = [{"role": "system", "content": phone_system_prompt(domain)}]
            for utt in utterances:
                speaker = (utt.get("speaker") or "").upper()
                text = (utt.get("text") or "").strip()
                if not text:
                    continue
                if speaker == "USER":
                    messages.append({"role": "user", "content": text})
                elif speaker == "ASSISTANT":
                    messages.append({"role": "assistant", "content": text})

            non_system = [m for m in messages if m["role"] != "system"]
            if len(non_system) >= 3:
                results.append({"messages": messages, "source": source, "domain": domain})

        return results


# ---------------------------------------------------------------------------
# ABCD (Actions-Based Conversations Dataset)
# ---------------------------------------------------------------------------


class ABCDConverter(DatasetConverter):
    name = "abcd"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []

        # Try gzipped full data first, then sample
        gz_path = raw_path / "data" / "abcd_v1.1.json.gz"
        sample_path = raw_path / "data" / "abcd_sample.json"

        if gz_path.exists():
            with gzip.open(gz_path, "rt") as f:
                data = json.load(f)
        elif sample_path.exists():
            with open(sample_path) as f:
                data = json.load(f)
        else:
            log.warning("ABCD data not found at %s", raw_path)
            return results

        # data is dict with keys: train, dev, test — each a list of conversations
        if isinstance(data, dict):
            all_convos = []
            for split_name in ["train", "dev", "test"]:
                all_convos.extend(data.get(split_name, []))
        else:
            all_convos = data

        for convo in all_convos:
            original = convo.get("original", [])
            if not original:
                continue

            scenario = convo.get("scenario", {})
            flow = scenario.get("flow", "customer_service")
            domain = flow.replace("_", " ")

            messages = [{"role": "system", "content": phone_system_prompt("customer_service")}]

            for turn in original:
                if not isinstance(turn, (list, tuple)) or len(turn) < 2:
                    continue
                speaker, text = turn[0], turn[1]
                text = text.strip()
                if not text:
                    continue
                # Skip action turns
                if speaker == "action":
                    continue
                if speaker == "agent":
                    messages.append({"role": "assistant", "content": text})
                elif speaker == "customer":
                    messages.append({"role": "user", "content": text})

            non_system = [m for m in messages if m["role"] != "system"]
            if len(non_system) >= 3:
                results.append({"messages": messages, "source": "abcd", "domain": domain})

        log.info("ABCD: converted %d conversations", len(results))
        return results


# ---------------------------------------------------------------------------
# DealOrNoDeal (negotiation dialogues from the cocoa repo)
# ---------------------------------------------------------------------------


class DealOrNoDealConverter(DatasetConverter):
    name = "dealornodeal"

    def convert(self, raw_path: Path) -> list[dict]:
        """Convert DealOrNoDeal from the craigslist/cocoa repo."""
        results = []

        for split_name in ["train", "val", "test"]:
            fpath = raw_path / "dealornodeal" / "data" / f"{split_name}.json"
            if not fpath.exists():
                continue
            with open(fpath) as f:
                dialogues = json.load(f)

            seen_uuids: set[str] = set()
            for dialogue in dialogues:
                uuid = dialogue.get("uuid", "")
                if uuid in seen_uuids:
                    continue
                seen_uuids.add(uuid)

                events = dialogue.get("events", [])
                message_events = [e for e in events if e.get("action") == "message"]
                if len(message_events) < 3:
                    continue

                messages = [{"role": "system", "content": phone_system_prompt("negotiation")}]
                for event in message_events:
                    agent_id = event.get("agent", 0)
                    text = (event.get("data") or "").strip()
                    if not text or not isinstance(text, str):
                        continue
                    # Agent 0 = user, Agent 1 = assistant (arbitrary but consistent)
                    role = "user" if agent_id == 0 else "assistant"
                    messages.append({"role": role, "content": text})

                non_system = [m for m in messages if m["role"] != "system"]
                if len(non_system) >= 3:
                    results.append(
                        {
                            "messages": messages,
                            "source": "dealornodeal",
                            "domain": "negotiation",
                        }
                    )

        log.info("DealOrNoDeal: converted %d dialogues", len(results))
        return results


# ---------------------------------------------------------------------------
# AirDialogue
# ---------------------------------------------------------------------------


class AirDialogueConverter(DatasetConverter):
    name = "airdialogue"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []

        data_dir = raw_path / "air_dialogue_data"
        if not data_dir.exists():
            log.warning("AirDialogue data not found at %s", data_dir)
            return results

        try:
            import pandas as pd
        except ImportError:
            log.warning("pandas/pyarrow not available, skipping AirDialogue")
            return results

        for parquet_file in sorted(data_dir.glob("*.parquet")):
            df = pd.read_parquet(parquet_file)
            for _, row in df.iterrows():
                dialogue = row.get("dialogue")
                if dialogue is None:
                    continue

                # dialogue is an array of strings like "customer: Hello."
                messages = [{"role": "system", "content": phone_system_prompt("airline")}]
                for line in dialogue:
                    line = str(line).strip()
                    if line.startswith("customer:"):
                        text = line[len("customer:") :].strip()
                        if text:
                            messages.append({"role": "user", "content": text})
                    elif line.startswith("agent:"):
                        text = line[len("agent:") :].strip()
                        if text:
                            messages.append({"role": "assistant", "content": text})

                non_system = [m for m in messages if m["role"] != "system"]
                if len(non_system) >= 3:
                    results.append(
                        {
                            "messages": messages,
                            "source": "airdialogue",
                            "domain": "airline",
                        }
                    )

        log.info("AirDialogue: converted %d dialogues", len(results))
        return results


# ---------------------------------------------------------------------------
# Persuasion for Good
# ---------------------------------------------------------------------------


class PersuasionConverter(DatasetConverter):
    name = "persuasion"

    def convert(self, raw_path: Path) -> list[dict]:
        """Convert PersuasionForGood dataset — pairs of speakers (B4=0/1)."""
        import csv

        results = []
        csv_path = raw_path / "data" / "FullData" / "full_dialog.csv"
        if not csv_path.exists():
            log.warning("Persuasion data not found at %s", csv_path)
            return results

        # Group by conversation ID (B2 column)
        convos: dict[str, list[tuple[str, str]]] = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cid = row.get("B2", "")
                speaker = row.get("B4", "")
                text = (row.get("Unit") or "").strip()
                if cid and text:
                    convos.setdefault(cid, []).append((speaker, text))

        for _cid, turns in convos.items():
            if len(turns) < 3:
                continue
            messages = [{"role": "system", "content": phone_system_prompt("customer_service")}]
            for speaker, text in turns:
                # B4=0 is the persuader (agent), B4=1 is the persuadee (user)
                if speaker == "0":
                    messages.append({"role": "assistant", "content": text})
                else:
                    messages.append({"role": "user", "content": text})

            non_system = [m for m in messages if m["role"] != "system"]
            if len(non_system) >= 3:
                results.append(
                    {"messages": messages, "source": "persuasion", "domain": "persuasion"}
                )

        log.info("Persuasion: converted %d dialogues", len(results))
        return results


# ---------------------------------------------------------------------------
# Real call transcripts
# ---------------------------------------------------------------------------


class RealCallConverter(DatasetConverter):
    name = "real_calls"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []
        for transcript_file in sorted(raw_path.rglob("transcript.json")):
            with open(transcript_file) as f:
                transcript = json.load(f)

            if not transcript or len(transcript) < 3:
                continue

            dir_name = transcript_file.parent.name
            is_outbound = "outbound" in dir_name

            messages = [
                {
                    "role": "system",
                    "content": phone_system_prompt("general"),
                }
            ]

            for entry in transcript:
                role = entry.get("role", "user")
                text = entry.get("text", "").strip()
                if not text:
                    continue
                if role == "agent":
                    messages.append({"role": "assistant", "content": text})
                elif role == "user":
                    messages.append({"role": "user", "content": text})

            if len(messages) >= 4:
                results.append(
                    {
                        "messages": messages,
                        "source": "real_calls",
                        "domain": "outbound_call" if is_outbound else "inbound_call",
                    }
                )

        log.info("Real calls: converted %d transcripts", len(results))
        return results


# ---------------------------------------------------------------------------
# HuggingFace-based datasets (bitext, allenai)
# These are bonus — not explicitly requested but present on disk
# ---------------------------------------------------------------------------


class BitextConverter(DatasetConverter):
    """Bitext customer service training dataset (HF format)."""

    name = "bitext"

    def convert(self, raw_path: Path) -> list[dict]:
        results = []
        try:
            from datasets import load_from_disk

            ds = load_from_disk(str(raw_path))
        except Exception as e:
            log.warning("Could not load bitext: %s", e)
            return results

        for split in ds:
            for entry in ds[split]:
                instruction = (entry.get("instruction") or "").strip()
                response = (entry.get("response") or "").strip()
                if not instruction or not response:
                    continue
                # Single-turn Q&A — make a minimal conversation
                messages = [
                    {"role": "system", "content": phone_system_prompt("customer_service")},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": response},
                ]
                # These are single-turn, so they will be filtered by the 3-assistant-turn rule.
                # Only include if we happen to have multi-turn data.
                results.append(
                    {
                        "messages": messages,
                        "source": "bitext",
                        "domain": "customer_service",
                    }
                )

        log.info("Bitext: loaded %d entries (most will be filtered as single-turn)", len(results))
        return results


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

CONVERTER_REGISTRY: dict[str, dict] = {
    "sgd": {
        "converter": SGDConverter,
        "path": "training/data/raw/sgd-github",
        "description": "Schema-Guided Dialogue -- multi-domain booking (22K+)",
    },
    "customer_service_200k": {
        "converter": CustomerService200KConverter,
        "path": "training/data/raw/customer_service_200k",
        "description": "Customer Service 200K -- ALL conversations (128K)",
    },
    "spokenwoz": {
        "converter": SpokenWOZConverter,
        "path": "training/data/raw/spokenwoz",
        "description": "SpokenWOZ -- ASR artifact robustness",
    },
    "multiwoz": {
        "converter": MultiWOZConverter,
        "path": "training/data/raw/multiwoz",
        "description": "MultiWOZ 2.2 -- multi-domain booking (10K)",
    },
    "taskmaster": {
        "converter": TaskmasterConverter,
        "path": "training/data/raw/taskmaster",
        "description": "Taskmaster TM-1/2/3/4 -- diverse task dialogues (57K+)",
    },
    "abcd": {
        "converter": ABCDConverter,
        "path": "training/data/raw/abcd",
        "description": "ABCD -- customer service with actions (10K)",
    },
    "dealornodeal": {
        "converter": DealOrNoDealConverter,
        "path": "training/data/raw/craigslist",
        "description": "DealOrNoDeal -- negotiation dialogues (5K+)",
    },
    "airdialogue": {
        "converter": AirDialogueConverter,
        "path": "training/data/raw/airdialogue",
        "description": "AirDialogue -- airline booking (360K)",
    },
    "persuasion": {
        "converter": PersuasionConverter,
        "path": "training/data/raw/persuasion",
        "description": "PersuasionForGood -- persuasion dialogues (1K)",
    },
    "real_calls": {
        "converter": RealCallConverter,
        "path": "recordings",
        "description": "Real phone call transcripts",
    },
}


# ---------------------------------------------------------------------------
# Consecutive-role deduplication
# ---------------------------------------------------------------------------


def merge_consecutive_roles(messages: list[dict]) -> list[dict]:
    """Merge consecutive messages from the same role into one.

    This handles datasets where the assistant says two things in a row, etc.
    We join them with a space. System messages are left as-is.
    """
    if not messages:
        return messages
    merged = [messages[0]]
    for msg in messages[1:]:
        if msg["role"] == "system":
            merged.append(msg)
        elif merged and merged[-1]["role"] == msg["role"]:
            merged[-1] = {
                "role": msg["role"],
                "content": merged[-1]["content"] + " " + msg["content"],
            }
        else:
            merged.append(msg)
    return merged


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    output_dir: str,
    only: str | None = None,
    coach_rate: float = 0.30,
    val_split: float = 0.05,
    seed: int = 42,
) -> dict:
    """Run the full conversion + filtering + coaching pipeline."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_conversations: list[dict] = []
    stats: dict = {}

    datasets_to_run = (
        {only: CONVERTER_REGISTRY[only]}
        if only and only in CONVERTER_REGISTRY
        else CONVERTER_REGISTRY
    )

    for name, config in datasets_to_run.items():
        path = Path(config["path"])
        if not path.exists():
            log.warning("Skipping %s -- path not found: %s", name, path)
            stats[name] = {"raw": 0, "skipped": True}
            continue

        converter = config["converter"]()
        log.info("Converting %s (%s)...", name, config["description"])
        try:
            conversations = converter.convert(path)
        except Exception:
            log.exception("Failed to convert %s", name)
            stats[name] = {"raw": 0, "error": True}
            continue
        stats[name] = {"raw": len(conversations)}
        all_conversations.extend(conversations)

    log.info("Total raw conversations: %d", len(all_conversations))

    # Merge consecutive same-role messages
    log.info("Merging consecutive same-role messages...")
    for convo in all_conversations:
        convo["messages"] = merge_consecutive_roles(convo["messages"])

    # Quality filter
    log.info("Running quality filter on %d conversations...", len(all_conversations))
    clean, filter_stats = quality_filter(all_conversations)
    stats["_filter"] = filter_stats
    stats["_total_raw"] = len(all_conversations)
    stats["_total_clean"] = len(clean)
    stats["_filtered_out"] = len(all_conversations) - len(clean)

    # Per-source clean counts
    source_counts: dict[str, int] = Counter()
    for c in clean:
        source_counts[c["source"]] += 1
    for name in stats:
        if name.startswith("_"):
            continue
        if isinstance(stats[name], dict) and "raw" in stats[name]:
            stats[name]["clean"] = source_counts.get(
                name,
                # Handle source name mismatches (e.g. taskmaster_1, taskmaster_2)
                sum(v for k, v in source_counts.items() if k.startswith(name)),
            )

    # Inject [Coach] supervision messages into 30% of conversations
    random.seed(seed)
    coach_count = int(len(clean) * coach_rate)
    coach_indices = set(random.sample(range(len(clean)), min(coach_count, len(clean))))
    log.info("Injecting [Coach] messages into %d conversations...", len(coach_indices))
    for idx in coach_indices:
        clean[idx]["messages"] = inject_coach_messages(clean[idx]["messages"])
    stats["_coach_injected"] = len(coach_indices)

    # Shuffle and split
    random.seed(seed + 1)
    random.shuffle(clean)
    split_idx = int(len(clean) * (1 - val_split))
    train = clean[:split_idx]
    val = clean[split_idx:]

    # Save
    train_path = output_path / "train.jsonl"
    val_path = output_path / "val.jsonl"

    with open(train_path, "w") as f:
        for convo in train:
            f.write(json.dumps(convo, ensure_ascii=False) + "\n")

    with open(val_path, "w") as f:
        for convo in val:
            f.write(json.dumps(convo, ensure_ascii=False) + "\n")

    stats["_train"] = len(train)
    stats["_val"] = len(val)

    # Save stats
    with open(output_path / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Save registry
    registry_info = {
        name: {"path": c["path"], "description": c["description"]}
        for name, c in CONVERTER_REGISTRY.items()
    }
    with open(output_path / "registry.json", "w") as f:
        json.dump(registry_info, f, indent=2)

    log.info("Pipeline complete: %d train, %d val", len(train), len(val))
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def print_stats(stats: dict) -> None:
    """Pretty-print conversion statistics."""
    print("\n" + "=" * 60)
    print("  DATASET CONVERSION STATS")
    print("=" * 60)

    print(f"\n{'Source':<25} {'Raw':>8} {'Clean':>8} {'Keep%':>7}")
    print("-" * 52)

    for name, info in sorted(stats.items()):
        if name.startswith("_"):
            continue
        if not isinstance(info, dict):
            continue
        raw = info.get("raw", 0)
        clean = info.get("clean", 0)
        if info.get("skipped"):
            print(f"  {name:<23} {'SKIPPED':>8}")
        elif info.get("error"):
            print(f"  {name:<23} {'ERROR':>8}")
        else:
            pct = f"{clean / raw * 100:.0f}%" if raw > 0 else "n/a"
            print(f"  {name:<23} {raw:>8,} {clean:>8,} {pct:>7}")

    print("-" * 52)
    print(f"  {'TOTAL':<23} {stats.get('_total_raw', 0):>8,} {stats.get('_total_clean', 0):>8,}")
    print()

    filter_stats = stats.get("_filter", {})
    if filter_stats:
        print("  Quality filter removals:")
        for reason, count in filter_stats.items():
            print(f"    {reason:<25} {count:>8,}")

    print(f"\n  [Coach] injected:  {stats.get('_coach_injected', 0):>8,}")
    print(f"  Train split:       {stats.get('_train', 0):>8,}")
    print(f"  Val split:         {stats.get('_val', 0):>8,}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Convert ALL dialogue datasets to unified phone agent training format"
    )
    parser.add_argument(
        "--output",
        default="training/data/converted_v2",
        help="Output directory (default: training/data/converted_v2)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Convert only this dataset (e.g., multiwoz, taskmaster)",
    )
    parser.add_argument(
        "--coach-rate",
        type=float,
        default=0.30,
        help="Fraction of conversations to inject [Coach] messages into (default: 0.30)",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.05,
        help="Validation split ratio (default: 0.05)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    stats = run_pipeline(
        output_dir=args.output,
        only=args.only,
        coach_rate=args.coach_rate,
        val_split=args.val_split,
        seed=args.seed,
    )

    print_stats(stats)


if __name__ == "__main__":
    main()
