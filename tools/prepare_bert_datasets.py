#!/usr/bin/env python3
"""Create a pinned, balanced, leakage-audited MTL5 short-P0 snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Mapping


TASKS = ("agnews", "yelp", "amazon", "yahoo", "dbpedia")
NUM_LABELS = {"agnews": 4, "yelp": 5, "amazon": 5, "yahoo": 10, "dbpedia": 14}
HF_SOURCES = {
    "agnews": ("fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4"),
    "yelp": ("Yelp/yelp_review_full", "c1f9ee939b7d05667af864ee1cb066393154bf85"),
    "yahoo": ("community-datasets/yahoo_answers_topics", "6652a1e7c94f7260a0bfd0c9092dd48e2d536ea1"),
    "dbpedia": ("fancyzhx/dbpedia_14", "9abd46cf7fc8b4c64290f26993c540b92aa145ac"),
}
PROGRESSIVE_COMMIT = "01572d6a73c0576b070ceee00dbe4f5bc278423f"
AMAZON_SHA256 = "53c7feb9accef436ffbce3d29e757815d50d3ff8fa883fc96f93dff855795d1c"


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"\s+", " ", value)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_text(task: str, row: Mapping[str, object]) -> str:
    if task in {"agnews", "yelp"}:
        return str(row["text"])
    if task == "yahoo":
        return " [SEP] ".join(
            str(row.get(key) or "")
            for key in ("question_title", "question_content", "best_answer")
        )
    if task == "dbpedia":
        return f"{row.get('title') or ''} [SEP] {row.get('content') or ''}"
    raise KeyError(task)


def row_label(task: str, row: Mapping[str, object]) -> int:
    return int(row["topic"] if task == "yahoo" else row["label"])


def make_record(task: str, split: str, position: int, text: str, label: int) -> dict[str, object]:
    normalized = normalize_text(text)
    text_hash = sha256_bytes(normalized.encode("utf-8"))
    return {
        "row_id": f"{task}:{split}:{position}:{text_hash[:16]}",
        "text": text.strip(),
        "normalized_text_sha256": text_hash,
        "label_id": int(label),
        "source_position": int(position),
    }


def collect_hf(
    task: str,
    split: str,
    quota: int,
    seed: int,
    exclude_hashes: set[str],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    from datasets import load_dataset

    repo, revision = HF_SOURCES[task]
    stream = load_dataset(repo, split=split, revision=revision, streaming=True)
    stream = stream.shuffle(seed=seed, buffer_size=20_000)
    counts = Counter()
    selected: list[dict[str, object]] = []
    selected_hashes: set[str] = set()
    scanned = 0
    rejected_short = 0
    rejected_overlap = 0
    rejected_duplicate = 0
    for position, source_row in enumerate(stream):
        scanned += 1
        label = row_label(task, source_row)
        if label not in range(NUM_LABELS[task]) or counts[label] >= quota:
            continue
        text = row_text(task, source_row)
        if len(normalize_text(text)) < 20:
            rejected_short += 1
            continue
        record = make_record(task, split, position, text, label)
        text_hash = str(record["normalized_text_sha256"])
        if text_hash in exclude_hashes:
            rejected_overlap += 1
            continue
        if text_hash in selected_hashes:
            rejected_duplicate += 1
            continue
        selected.append(record)
        selected_hashes.add(text_hash)
        counts[label] += 1
        if all(counts[index] == quota for index in range(NUM_LABELS[task])):
            break
    expected = quota * NUM_LABELS[task]
    if len(selected) != expected:
        raise RuntimeError(f"{task}/{split}: selected {len(selected)} != {expected}; counts={dict(counts)}")
    selected.sort(key=lambda row: (int(row["label_id"]), str(row["row_id"])))
    return selected, {
        "source": repo,
        "revision": revision,
        "split": split,
        "selection": "deterministic_buffered_stream_shuffle",
        "shuffle_seed": seed,
        "shuffle_buffer": 20_000,
        "scanned": scanned,
        "rejected_short": rejected_short,
        "rejected_overlap": rejected_overlap,
        "rejected_duplicate": rejected_duplicate,
    }


def collect_amazon(
    archive: Path,
    split: str,
    quota: int,
    seed: int,
    exclude_hashes: set[str],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    heaps: dict[int, list[tuple[int, int, dict[str, object]]]] = {
        label: [] for label in range(NUM_LABELS["amazon"])
    }
    seen_hashes: set[str] = set()
    scanned = 0
    rejected_short = 0
    rejected_overlap = 0
    rejected_duplicate = 0
    with zipfile.ZipFile(archive) as handle:
        with handle.open(f"{split}.csv") as raw:
            rows = csv.reader((line.decode("utf-8", errors="replace") for line in raw))
            for position, source_row in enumerate(rows):
                scanned += 1
                if len(source_row) < 3:
                    continue
                label = int(source_row[0]) - 1
                if label not in heaps:
                    raise RuntimeError(f"amazon/{split}: invalid label {label} at {position}")
                text = str(source_row[2])
                if len(normalize_text(text)) < 20:
                    rejected_short += 1
                    continue
                record = make_record("amazon", split, position, text, label)
                text_hash = str(record["normalized_text_sha256"])
                if text_hash in exclude_hashes:
                    rejected_overlap += 1
                    continue
                if text_hash in seen_hashes:
                    rejected_duplicate += 1
                    continue
                seen_hashes.add(text_hash)
                score = int.from_bytes(
                    hashlib.sha256(f"{seed}|{split}|{position}|{text_hash}".encode()).digest(),
                    "big",
                )
                item = (-score, position, record)
                heap = heaps[label]
                if len(heap) < quota:
                    heapq.heappush(heap, item)
                elif score < -heap[0][0]:
                    heapq.heapreplace(heap, item)
    selected = [item[2] for label in range(NUM_LABELS["amazon"]) for item in heaps[label]]
    expected = quota * NUM_LABELS["amazon"]
    if len(selected) != expected:
        raise RuntimeError(f"amazon/{split}: selected {len(selected)} != {expected}")
    selected.sort(key=lambda row: (int(row["label_id"]), str(row["row_id"])))
    return selected, {
        "source": "ProgressivePrompts/datasets/src/data/amazon/Archive.zip",
        "revision": PROGRESSIVE_COMMIT,
        "archive_sha256": sha256_file(archive),
        "split": split,
        "selection": "full_file_smallest_deterministic_hash_per_class",
        "selection_seed": seed,
        "scanned": scanned,
        "rejected_short": rejected_short,
        "rejected_overlap": rejected_overlap,
        "rejected_duplicate": rejected_duplicate,
    }


def write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--amazon-zip", type=Path, required=True)
    parser.add_argument("--train-per-class", type=int, default=768)
    parser.add_argument("--test-per-class", type=int, default=256)
    parser.add_argument("--selection-seed", type=int, default=20260720)
    args = parser.parse_args()

    if sha256_file(args.amazon_zip) != AMAZON_SHA256:
        raise RuntimeError("Progressive Prompts Amazon archive SHA256 mismatch")
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_audit: list[dict[str, object]] = []
    overlap_audit: list[dict[str, object]] = []
    file_manifest: dict[str, object] = {}
    for task_index, task in enumerate(TASKS):
        if task == "amazon":
            train_rows, train_source = collect_amazon(
                args.amazon_zip, "train", args.train_per_class, args.selection_seed + task_index, set()
            )
        else:
            train_rows, train_source = collect_hf(
                task, "train", args.train_per_class, args.selection_seed + task_index, set()
            )
        train_hashes = {str(row["normalized_text_sha256"]) for row in train_rows}
        if task == "amazon":
            test_rows, test_source = collect_amazon(
                args.amazon_zip, "test", args.test_per_class, args.selection_seed + 100 + task_index, train_hashes
            )
        else:
            test_rows, test_source = collect_hf(
                task, "test", args.test_per_class, args.selection_seed + 100 + task_index, train_hashes
            )
        test_hashes = {str(row["normalized_text_sha256"]) for row in test_rows}
        overlap = train_hashes & test_hashes
        train_counts = Counter(int(row["label_id"]) for row in train_rows)
        test_counts = Counter(int(row["label_id"]) for row in test_rows)
        expected_train = {label: args.train_per_class for label in range(NUM_LABELS[task])}
        expected_test = {label: args.test_per_class for label in range(NUM_LABELS[task])}
        if dict(train_counts) != expected_train or dict(test_counts) != expected_test or overlap:
            raise RuntimeError(f"{task}: label/overlap gate failed")
        train_path = args.output_root / task / "train.jsonl"
        test_path = args.output_root / task / "test.jsonl"
        write_jsonl(train_path, train_rows)
        write_jsonl(test_path, test_rows)
        file_manifest[task] = {
            "train": {"path": str(train_path), "rows": len(train_rows), "sha256": sha256_file(train_path)},
            "test": {"path": str(test_path), "rows": len(test_rows), "sha256": sha256_file(test_path)},
            "train_label_counts": {str(k): v for k, v in sorted(train_counts.items())},
            "test_label_counts": {str(k): v for k, v in sorted(test_counts.items())},
        }
        for payload in (train_source, test_source):
            source_audit.append({"task": task, **payload})
        overlap_audit.append({"task": task, "normalized_train_test_overlap": len(overlap), "passed": len(overlap) == 0})

    manifest = {
        "status": "data_ready",
        "tasks": list(TASKS),
        "num_labels": NUM_LABELS,
        "train_per_class": args.train_per_class,
        "test_per_class": args.test_per_class,
        "selection_seed": args.selection_seed,
        "progressive_prompts_commit": PROGRESSIVE_COMMIT,
        "amazon_archive_sha256": AMAZON_SHA256,
        "files": file_manifest,
        "test_used_for_training_or_selection": False,
    }
    manifest_path = args.output_root / "normalized_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    write_csv(args.output_root / "source_audit.csv", source_audit)
    write_csv(args.output_root / "overlap_audit.csv", overlap_audit)
    (args.output_root / "summary.json").write_text(
        json.dumps({"status": "data_ready", "manifest_sha256": sha256_file(manifest_path)}, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
