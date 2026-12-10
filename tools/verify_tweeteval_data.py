#!/usr/bin/env python3
"""Audit an official TweetEval checkout for PFM protocol preparation.

The script never copies tweet text into its output. It emits only counts,
label histograms, hashes, and overlap statistics so the audit artifact can be
shared without redistributing the underlying datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path


DEFAULT_TASKS = ("emotion", "hate", "irony", "offensive", "sentiment", "stance")
SPLITS = ("train", "val", "test")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def normalized_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().lower()
    return " ".join(text.split())


def read_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8").splitlines()


def task_sources(dataset_root: Path, task: str, split: str) -> list[tuple[str, Path, Path]]:
    if task != "stance":
        task_root = dataset_root / task
        return [(task, task_root / f"{split}_text.txt", task_root / f"{split}_labels.txt")]

    sources = []
    stance_root = dataset_root / "stance"
    for target_root in sorted(path for path in stance_root.iterdir() if path.is_dir()):
        sources.append(
            (
                target_root.name,
                target_root / f"{split}_text.txt",
                target_root / f"{split}_labels.txt",
            )
        )
    if not sources:
        raise RuntimeError("TweetEval stance task has no target subdirectories")
    return sources


def load_task_split(
    dataset_root: Path, task: str, split: str
) -> tuple[list[dict], list[dict], list[dict]]:
    rows: list[dict] = []
    files: list[dict] = []
    empty_rows: list[dict] = []
    for subtask, text_path, label_path in task_sources(dataset_root, task, split):
        texts = read_lines(text_path)
        labels = read_lines(label_path)
        if len(texts) != len(labels):
            raise RuntimeError(
                f"Text/label count mismatch for {task}/{subtask}/{split}: "
                f"{len(texts)} != {len(labels)}"
            )
        files.extend(
            [
                {"path": str(text_path), "sha256": sha256_file(text_path), "rows": len(texts)},
                {"path": str(label_path), "sha256": sha256_file(label_path), "rows": len(labels)},
            ]
        )
        for local_index, (text, label) in enumerate(zip(texts, labels)):
            normalized = normalized_text(text)
            if not normalized:
                empty_rows.append(
                    {
                        "task": task,
                        "subtask": subtask,
                        "split": split,
                        "zero_based_row_index": local_index,
                        "label": label,
                    }
                )
                continue
            rows.append(
                {
                    "subtask": subtask,
                    "label": label,
                    "text_hash": sha256_bytes(text.encode("utf-8")),
                    "normalized_hash": sha256_bytes(normalized.encode("utf-8")),
                }
            )
    return rows, files, empty_rows


def overlap_count(left: set[str], right: set[str]) -> int:
    return len(left.intersection(right))


def audit(dataset_root: Path, tasks: tuple[str, ...], source_commit: str) -> dict:
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    task_payload: dict[str, dict] = {}
    global_split_hashes: dict[str, set[str]] = {split: set() for split in SPLITS}
    task_split_hashes: dict[str, dict[str, set[str]]] = {}
    all_files: list[dict] = []

    for task in tasks:
        task_payload[task] = {"splits": {}}
        task_split_hashes[task] = {}
        for split in SPLITS:
            rows, files, empty_rows = load_task_split(dataset_root, task, split)
            all_files.extend(files)
            normalized_hashes = [row["normalized_hash"] for row in rows]
            hash_set = set(normalized_hashes)
            task_split_hashes[task][split] = hash_set
            global_split_hashes[split].update(hash_set)
            task_payload[task]["splits"][split] = {
                "usable_rows": len(rows),
                "empty_rows_dropped": empty_rows,
                "raw_rows": len(rows) + len(empty_rows),
                "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
                "within_split_normalized_duplicates": len(rows) - len(hash_set),
                "row_manifest_sha256": sha256_bytes(
                    json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ),
            }
        task_payload[task]["cross_split_normalized_overlap"] = {
            "train_val": overlap_count(task_split_hashes[task]["train"], task_split_hashes[task]["val"]),
            "train_test": overlap_count(task_split_hashes[task]["train"], task_split_hashes[task]["test"]),
            "val_test": overlap_count(task_split_hashes[task]["val"], task_split_hashes[task]["test"]),
        }

    cross_task_train_overlap: dict[str, int] = {}
    for left_index, left in enumerate(tasks):
        for right in tasks[left_index + 1 :]:
            cross_task_train_overlap[f"{left}__{right}"] = overlap_count(
                task_split_hashes[left]["train"], task_split_hashes[right]["train"]
            )

    file_manifest = sorted(all_files, key=lambda item: item["path"])
    readiness_failures = []
    readiness_warnings = []
    for task, payload in task_payload.items():
        if payload["splits"]["train"]["usable_rows"] == 0:
            readiness_failures.append(f"{task}: empty train split")
        if payload["splits"]["val"]["usable_rows"] == 0:
            readiness_failures.append(f"{task}: empty val split")
        for split in ("val", "test"):
            if payload["splits"][split]["empty_rows_dropped"]:
                readiness_warnings.append(f"{task}: empty evaluation row in {split}; exclude deterministically")
        overlap = payload["cross_split_normalized_overlap"]
        if overlap["train_val"] or overlap["train_test"]:
            readiness_warnings.append(
                f"{task}: train/evaluation normalized overlap detected; report raw and decontaminated metrics"
            )

    return {
        "status": (
            "ready_for_protocol_only_with_exclusions" if not readiness_failures else "blocked"
        ),
        "training_authorized": False,
        "source": {
            "repository": "https://github.com/cardiffnlp/tweeteval",
            "commit": source_commit,
            "dataset_root": str(dataset_root),
            "license_status": "upstream_dataset_and_twitter_terms_apply; do_not_redistribute",
        },
        "suite": f"TweetEval-{len(tasks)}",
        "tasks": task_payload,
        "global_cross_split_normalized_overlap": {
            "train_val": overlap_count(global_split_hashes["train"], global_split_hashes["val"]),
            "train_test": overlap_count(global_split_hashes["train"], global_split_hashes["test"]),
            "val_test": overlap_count(global_split_hashes["val"], global_split_hashes["test"]),
        },
        "cross_task_train_normalized_overlap": cross_task_train_overlap,
        "file_manifest": file_manifest,
        "file_manifest_sha256": sha256_bytes(
            json.dumps(file_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "readiness_failures": readiness_failures,
        "readiness_warnings": readiness_warnings,
        "protocol_lock": {
            "primary_target": "emotion" if "emotion" in tasks else tasks[0],
            "conditional_replication_target": "irony" if "irony" in tasks else None,
            "p0_evaluation_split": "val",
            "test_policy": "untouched_until_final_confirmatory_run",
            "anchor_policy": "train_only; exclude any normalized hash observed in val/test",
            "evaluation_sensitivity": (
                "report official raw metric and a decontaminated metric excluding empty rows and "
                "normalized train/evaluation overlaps"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument(
        "--source-commit",
        default="4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66",
    )
    args = parser.parse_args()

    payload = audit(args.dataset_root, tuple(args.tasks), args.source_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": payload["status"],
        "suite": payload["suite"],
        "output": str(args.output),
        "file_manifest_sha256": payload["file_manifest_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
