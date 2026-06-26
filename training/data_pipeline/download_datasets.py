"""Download all telephone/dialogue datasets for phone agent training.

Usage:
    python -m training.download_datasets --output training/data/raw
    python -m training.download_datasets --only multiwoz taskmaster
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

# Registry of datasets to download
DATASETS = {
    "multiwoz": {
        "type": "huggingface",
        "id": "pfb30/multi_woz_v22",
        "description": "MultiWOZ 2.2 — 10K+ multi-domain task-oriented dialogues",
    },
    "taskmaster1": {
        "type": "huggingface",
        "id": "google/Taskmaster",
        "description": "Google Taskmaster-1 — 13K task-oriented dialogues (6 domains)",
    },
    "taskmaster2": {
        "type": "huggingface",
        "id": "taskmaster2",
        "description": "Taskmaster-2 — 17K restaurant booking dialogues",
    },
    "taskmaster3": {
        "type": "huggingface",
        "id": "taskmaster3",
        "description": "Taskmaster-3 — 23K movie ticket booking dialogues",
    },
    "metalwoz": {
        "type": "huggingface",
        "id": "meta-llama/MetaLWOZ",
        "description": "MetaLWOZ — 37K dialogues across 47 domains",
    },
    "abcd": {
        "type": "huggingface",
        "id": "asapp/abcd",
        "description": "ABCD — 10K customer service dialogues with actions",
    },
    "airdialogue": {
        "type": "huggingface",
        "id": "airdialogue/airdialogue",
        "description": "AirDialogue — airline booking dialogues",
    },
    "frames": {
        "type": "huggingface",
        "id": "Maluuba/frames",
        "description": "Frames — 1.4K travel booking dialogues with complex decisions",
    },
    "dstc2": {
        "type": "huggingface",
        "id": "dstc2",
        "description": "DSTC2 — restaurant information dialogues",
    },
    "bitod": {
        "type": "huggingface",
        "id": "AlibabaResearch/DAMO_ConvAI/BiTOD",
        "description": "BiTOD — bilingual task-oriented dialogues",
    },
    "kvret": {
        "type": "huggingface",
        "id": "kvret",
        "description": "Key-Value Retrieval dataset — 3K scheduling/weather/navigation dialogues",
    },
    "mudoco": {
        "type": "huggingface",
        "id": "mudoco",
        "description": "MuDoCo — multi-domain goal-oriented dialogues",
    },
    "prosocial_dialog": {
        "type": "huggingface",
        "id": "allenai/prosocial-dialog",
        "description": "Prosocial dialog — safety-aligned conversations",
    },
    "dailydialog": {
        "type": "huggingface",
        "id": "li2017dailydialog/daily_dialog",
        "description": "DailyDialog — 13K daily life conversations",
    },
    "persuasion_for_good": {
        "type": "huggingface",
        "id": "persuasion_for_good",
        "description": "PersuasionForGood — persuasive dialogues",
    },
    "craigslist_bargains": {
        "type": "huggingface",
        "id": "craigslist_bargains",
        "description": "CraigslistBargains — negotiation dialogues",
    },
}


def download_huggingface(dataset_id: str, output_dir: Path) -> bool:
    """Download a HuggingFace dataset."""
    try:
        from datasets import load_dataset

        log.info("Downloading %s...", dataset_id)
        ds = load_dataset(dataset_id, trust_remote_code=True)
        save_path = output_dir / dataset_id.replace("/", "_")
        ds.save_to_disk(str(save_path))
        log.info("Saved to %s (%s)", save_path, ds)
        return True
    except Exception as e:
        log.error("Failed to download %s: %s", dataset_id, e)
        return False


def download_git(repo_url: str, output_dir: Path, name: str) -> bool:
    """Clone a git repository."""
    target = output_dir / name
    if target.exists():
        log.info("Already exists: %s", target)
        return True
    try:
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target)], check=True)
        return True
    except Exception as e:
        log.error("Failed to clone %s: %s", repo_url, e)
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="training/data/raw")
    parser.add_argument("--only", nargs="*", help="Only download these datasets")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    targets = args.only if args.only else list(DATASETS.keys())
    succeeded, failed = [], []

    for name in targets:
        if name not in DATASETS:
            log.warning("Unknown dataset: %s", name)
            failed.append(name)
            continue

        ds = DATASETS[name]
        log.info("=== %s: %s ===", name, ds["description"])

        if ds["type"] == "huggingface":
            ok = download_huggingface(ds["id"], output)
        elif ds["type"] == "git":
            ok = download_git(ds["url"], output, name)
        else:
            log.error("Unknown type: %s", ds["type"])
            ok = False

        (succeeded if ok else failed).append(name)

    log.info("Done! Succeeded: %d, Failed: %d", len(succeeded), len(failed))
    if failed:
        log.warning("Failed: %s", failed)


if __name__ == "__main__":
    main()
