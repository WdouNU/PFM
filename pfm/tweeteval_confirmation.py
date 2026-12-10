"""Pure helpers for the one-time TweetEval official-test confirmation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from pfm.tweeteval_protocol import NUM_LABELS, normalized_text, sha_json


CONFIRMATION_TASKS = ("emotion", "irony")
CONFIRMATION_SEEDS = (42, 43, 44)
CONFIRMATION_ARMS = (
    "no_maintenance",
    "shared_kd",
    "matched_shared_kd",
    "shared_label",
    "private_label",
    "private_kd",
    "shuffled_private_kd",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_confirmation_split(root: Path, task: str, split: str) -> dict:
    """Load only the two frozen confirmation tasks and val/test splits."""
    if task not in CONFIRMATION_TASKS:
        raise ValueError(f"task is not frozen for confirmation: {task}")
    if split not in {"val", "test"}:
        raise ValueError(f"confirmation loader cannot open split={split}")
    task_root = root / task
    text_path = task_root / f"{split}_text.txt"
    label_path = task_root / f"{split}_labels.txt"
    if not text_path.is_file() or not label_path.is_file():
        raise FileNotFoundError(f"missing TweetEval files: {text_path}, {label_path}")
    texts = text_path.read_text(encoding="utf-8").splitlines()
    raw_labels = label_path.read_text(encoding="utf-8").splitlines()
    if len(texts) != len(raw_labels):
        raise RuntimeError(f"row mismatch for {task}/{split}")

    rows = []
    for index, (text, raw_label) in enumerate(zip(texts, raw_labels)):
        normalized = normalized_text(text)
        if not normalized:
            continue
        label = int(raw_label)
        if not 0 <= label < NUM_LABELS[task]:
            raise RuntimeError(f"invalid label task={task} split={split} row={index}")
        normalized_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        rows.append(
            {
                "text": text,
                "label": label,
                "normalized_hash": normalized_hash,
                "row_id": f"{task}/{split}/{index}/{normalized_hash}",
            }
        )
    if not rows:
        raise RuntimeError(f"empty confirmation split: {task}/{split}")
    return {
        "task": task,
        "split": split,
        "rows": rows,
        "texts": [row["text"] for row in rows],
        "labels": [row["label"] for row in rows],
        "normalized_hashes": [row["normalized_hash"] for row in rows],
        "row_ids": [row["row_id"] for row in rows],
        "row_ids_sha256": sha_json([row["row_id"] for row in rows]),
        "label_histogram": dict(sorted(Counter(str(row["label"]) for row in rows).items())),
    }


def source_entries(
    contract: Mapping,
    repository_root: Path,
    task: str,
) -> list[dict[str, object]]:
    if task not in CONFIRMATION_TASKS:
        raise ValueError(task)
    entries = []
    for seed in CONFIRMATION_SEEDS:
        source_root = repository_root / contract["source_roots"][task][str(seed)]
        entries.append(
            {
                "seed": seed,
                "arm": "post_initial_training",
                "checkpoint": source_root / "post_initial_training_full_trainable.pt",
                "summary": source_root / "parent_summary.json",
                "prediction": source_root / "post_initial_training_target_predictions.npz",
            }
        )
        for arm in CONFIRMATION_ARMS:
            arm_root = source_root / "arms" / arm
            entries.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "checkpoint": arm_root / "post_interference_full_trainable.pt",
                    "summary": arm_root / "summary.json",
                    "prediction": arm_root / "target_predictions.npz",
                }
            )
    return entries


def expected_validation_metric(summary: Mapping, arm: str) -> float:
    if arm == "post_initial_training":
        return float(summary["post_initial_training"]["active"]["raw"]["official_metric"])
    return float(summary["final_target"]["active"]["raw"]["official_metric"])


def confirmation_rule(
    per_seed_deltas: Sequence[float],
    mean_minimum: float = 0.01,
) -> dict[str, object]:
    values = [float(value) for value in per_seed_deltas]
    if len(values) != len(CONFIRMATION_SEEDS):
        raise ValueError("confirmation requires exactly three seed deltas")
    mean = sum(values) / len(values)
    gates = {
        "positive_in_all_three_seeds": all(value > 0.0 for value in values),
        "mean_gain_at_least_0p01": mean >= float(mean_minimum),
    }
    return {"passed": all(gates.values()), "gates": gates, "mean": mean, "values": values}
