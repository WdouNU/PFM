"""TweetEval data, metric, and stream helpers for PFM experiments."""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score


TASKS = ("emotion", "hate", "irony", "offensive", "sentiment", "stance")
ALL_TASKS = ("emoji",) + TASKS
TARGET_TASK = "emotion"
PEER_TASKS = tuple(task for task in TASKS if task != TARGET_TASK)
STANCE_SUBTASKS = ("abortion", "atheism", "climate", "feminist", "hillary")
NUM_LABELS = {
    "emoji": 20,
    "emotion": 4,
    "hate": 2,
    "irony": 2,
    "offensive": 2,
    "sentiment": 3,
    "stance": 3,
}
ARMS = (
    "no_maintenance",
    "shared_kd",
    "matched_shared_kd",
    "shared_label",
    "private_label",
    "private_kd",
    "shuffled_private_kd",
)
CHECKPOINTS = (256, 512, 1024, 2048)
LOCKED_MANIFEST_SHA256 = "a076673ecd625eec802a1a8527ecf69cf7ba1d038614c959b7f422b6af68c46b"


def peer_tasks(target_task: str = TARGET_TASK) -> tuple[str, ...]:
    if target_task not in TASKS:
        raise ValueError(target_task)
    return tuple(task for task in TASKS if task != target_task)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha_json(payload: object) -> str:
    return sha256_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def normalized_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).strip().lower()
    return " ".join(text.split())


def stable_seed(base_seed: int, *parts: object) -> int:
    payload = "::".join([str(base_seed), *map(str, parts)]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_text(encoding="utf-8").splitlines()


def _sources(root: Path, task: str, split: str) -> list[tuple[str, Path, Path]]:
    if task != "stance":
        task_root = root / task
        return [(task, task_root / f"{split}_text.txt", task_root / f"{split}_labels.txt")]
    return [
        (
            subtask,
            root / "stance" / subtask / f"{split}_text.txt",
            root / "stance" / subtask / f"{split}_labels.txt",
        )
        for subtask in STANCE_SUBTASKS
    ]


def load_split(root: Path, task: str, split: str) -> dict:
    """Load train/validation only and preserve raw-text hashes for audits."""
    if split not in {"train", "val"}:
        raise ValueError("The train-only loader must not open the test split")
    if task not in ALL_TASKS:
        raise ValueError(task)
    rows = []
    for subtask, text_path, label_path in _sources(root, task, split):
        texts = _read_lines(text_path)
        labels = _read_lines(label_path)
        if len(texts) != len(labels):
            raise RuntimeError(f"row mismatch: {text_path} vs {label_path}")
        for local_index, (raw_text, raw_label) in enumerate(zip(texts, labels)):
            normalized = normalized_text(raw_text)
            if not normalized:
                continue
            label = int(raw_label)
            if not 0 <= label < NUM_LABELS[task]:
                raise RuntimeError(
                    f"invalid label task={task} split={split} index={local_index}: {label}"
                )
            model_text = raw_text
            if task == "stance":
                topic = subtask.replace("_", " ")
                model_text = f"Target: {topic}\nTweet: {raw_text}"
            normalized_hash = sha256_bytes(normalized.encode("utf-8"))
            rows.append(
                {
                    "task": task,
                    "subtask": subtask,
                    "split": split,
                    "local_index": local_index,
                    "text": model_text,
                    "label": label,
                    "normalized_hash": normalized_hash,
                    "row_id": f"{task}/{subtask}/{split}/{local_index}/{normalized_hash}",
                }
            )
    if not rows:
        raise RuntimeError(f"empty usable split: {task}/{split}")
    return {
        "task": task,
        "split": split,
        "rows": rows,
        "texts": [row["text"] for row in rows],
        "labels": [row["label"] for row in rows],
        "row_ids": [row["row_id"] for row in rows],
        "normalized_hashes": [row["normalized_hash"] for row in rows],
        "row_manifest_sha256": sha_json(
            [
                {
                    "subtask": row["subtask"],
                    "label": str(row["label"]),
                    "normalized_hash": row["normalized_hash"],
                }
                for row in rows
            ]
        ),
    }


def load_train_val(
    root: Path, tasks: Sequence[str] = TASKS
) -> dict[str, dict[str, dict]]:
    if not tasks or not set(tasks).issubset(ALL_TASKS):
        raise ValueError(f"unsupported TweetEval task universe: {tasks}")
    data = {
        task: {split: load_split(root, task, split) for split in ("train", "val")}
        for task in tasks
    }
    return data


def validate_against_audit(
    data: Mapping[str, Mapping[str, dict]],
    audit: Mapping,
    target_task: str = TARGET_TASK,
    *,
    enforce_target_zero_overlap: bool = True,
    tasks: Sequence[str] = TASKS,
    expected_manifest_sha256: str = LOCKED_MANIFEST_SHA256,
) -> dict:
    if audit.get("file_manifest_sha256") != expected_manifest_sha256:
        raise RuntimeError("TweetEval audit manifest hash drift")
    checks = {}
    if set(data) != set(tasks):
        raise RuntimeError(
            f"TweetEval task-universe mismatch: data={sorted(data)} expected={sorted(tasks)}"
        )
    for task in tasks:
        for split in ("train", "val"):
            key = f"{task}/{split}"
            expected = audit["tasks"][task]["splits"][split]
            observed = data[task][split]
            checks[key] = {
                "rows": len(observed["rows"]),
                "expected_rows": int(expected["usable_rows"]),
                "labels": dict(sorted(Counter(map(str, observed["labels"])).items())),
                "expected_labels": expected["labels"],
                "pass": (
                    len(observed["rows"]) == int(expected["usable_rows"])
                    and dict(sorted(Counter(map(str, observed["labels"])).items()))
                    == expected["labels"]
                ),
            }
    if not all(item["pass"] for item in checks.values()):
        raise RuntimeError(f"TweetEval train/val data audit failed: {checks}")
    target_overlap = audit["tasks"][target_task]["cross_split_normalized_overlap"]
    if enforce_target_zero_overlap and any(
        int(value) != 0 for value in target_overlap.values()
    ):
        raise RuntimeError(
            f"{target_task} split overlap is not zero: {target_overlap}"
        )
    return checks


class IndexBatchCycle:
    def __init__(self, size: int, batch_size: int, seed: int):
        if size <= 0 or batch_size <= 0:
            raise ValueError("size and batch_size must be positive")
        self.size = int(size)
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.batches: list[list[int]] = []
        self.offset = 0

    def _refill(self) -> None:
        order = self.rng.permutation(self.size).tolist()
        self.batches = [
            order[start : start + self.batch_size]
            for start in range(0, self.size, self.batch_size)
        ]
        self.offset = 0

    def next(self) -> list[int]:
        if self.offset >= len(self.batches):
            self._refill()
        result = self.batches[self.offset]
        self.offset += 1
        return result


def _plan_manifest(entries: Sequence[Mapping], row_ids: Mapping[str, Sequence[str]]) -> dict:
    task_counts = Counter(entry["task"] for entry in entries)
    selected_rows = [
        [entry["task"], [row_ids[entry["task"]][index] for index in entry["indices"]]]
        for entry in entries
    ]
    return {
        "microbatches": len(entries),
        "task_draw_counts": dict(sorted(task_counts.items())),
        "task_sequence_sha256": sha_json([entry["task"] for entry in entries]),
        "row_sequence_sha256": sha_json(selected_rows),
        "plan_sha256": sha_json(entries),
    }


def build_single_task_plan(
    task: str,
    row_ids: Mapping[str, Sequence[str]],
    microbatches: int,
    batch_size: int,
    data_seed: int,
) -> tuple[list[dict], dict]:
    cycle = IndexBatchCycle(
        len(row_ids[task]), batch_size, stable_seed(data_seed, task, "single_task_plan")
    )
    entries = [{"task": task, "indices": cycle.next()} for _ in range(microbatches)]
    return entries, _plan_manifest(entries, row_ids)


def build_proportional_peer_plan(
    row_ids: Mapping[str, Sequence[str]],
    microbatches: int,
    batch_size: int,
    data_seed: int,
    target_task: str = TARGET_TASK,
    task_sequence_seed_scope: str = "target_scoped_v2",
) -> tuple[list[dict], dict]:
    peers = peer_tasks(target_task)
    batch_counts = {
        task: int(math.ceil(len(row_ids[task]) / batch_size)) for task in peers
    }
    weights = [batch_counts[task] for task in peers]
    if task_sequence_seed_scope == "target_scoped_v2":
        sequence_seed = stable_seed(
            data_seed, "tweeteval_peer_task_sequence", target_task
        )
    elif task_sequence_seed_scope == "legacy_unscoped_v1":
        # The original Emotion runs predate multi-target support and therefore
        # did not include the target name in the task-sequence seed.
        sequence_seed = stable_seed(data_seed, "tweeteval_peer_task_sequence")
    else:
        raise ValueError(
            f"unknown task_sequence_seed_scope={task_sequence_seed_scope!r}"
        )
    chooser = random.Random(sequence_seed)
    task_sequence = chooser.choices(peers, weights=weights, k=microbatches)
    cycles = {
        task: IndexBatchCycle(
            len(row_ids[task]), batch_size, stable_seed(data_seed, task, "peer_rows")
        )
        for task in peers
    }
    entries = [{"task": task, "indices": cycles[task].next()} for task in task_sequence]
    manifest = _plan_manifest(entries, row_ids)
    manifest["sampling"] = "proportional_over_task_batch_counts"
    manifest["task_sequence_seed_scope"] = task_sequence_seed_scope
    manifest["task_batch_counts"] = batch_counts
    manifest["task_probabilities"] = {
        task: batch_counts[task] / sum(batch_counts.values()) for task in peers
    }
    return entries, manifest


def select_anchor_indices(
    train: Mapping,
    val: Mapping,
    count: int,
    data_seed: int,
    target_task: str = TARGET_TASK,
) -> tuple[list[int], dict]:
    forbidden = set(val["normalized_hashes"])
    eligible = [
        index
        for index, value in enumerate(train["normalized_hashes"])
        if value not in forbidden
    ]
    if len(eligible) < count:
        raise RuntimeError(f"only {len(eligible)} eligible target anchors for requested {count}")
    rng = np.random.default_rng(
        stable_seed(data_seed, target_task, "train_anchors")
    )
    selected = sorted(rng.choice(eligible, size=count, replace=False).tolist())
    manifest = {
        "source": f"{target_task}_train_only",
        "count": count,
        "excluded_validation_hash_count": len(forbidden),
        "indices_sha256": sha_json(selected),
        "row_ids_sha256": sha_json([train["row_ids"][index] for index in selected]),
    }
    return selected, manifest


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / float(temperature)
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probs.max(axis=-1)
    prediction = probs.argmax(axis=-1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(labels)
    result = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence > lower) & (confidence <= upper)
        if index == 0:
            mask |= confidence == 0.0
        if not mask.any():
            continue
        result += mask.mean() * abs((prediction[mask] == labels[mask]).mean() - confidence[mask].mean())
    return float(result if total else float("nan"))


def official_metric(task: str, labels: np.ndarray, predictions: np.ndarray) -> float:
    if task in {"emoji", "emotion", "hate", "offensive"}:
        return float(f1_score(labels, predictions, average="macro", zero_division=0))
    if task == "irony":
        return float(f1_score(labels, predictions, labels=[1], average="macro", zero_division=0))
    if task == "sentiment":
        return float(recall_score(labels, predictions, average="macro", zero_division=0))
    if task == "stance":
        per_class = f1_score(
            labels, predictions, labels=[1, 2], average=None, zero_division=0
        )
        return float(np.mean(per_class))
    raise ValueError(task)


def classification_metrics(
    task: str,
    logits: np.ndarray,
    labels: np.ndarray,
    teacher_logits: np.ndarray | None = None,
    temperature: float = 2.0,
) -> dict:
    probs = softmax(logits)
    predictions = probs.argmax(axis=-1)
    one_hot = np.eye(NUM_LABELS[task], dtype=np.float64)[labels]
    result = {
        "official_metric": official_metric(task, labels, predictions),
        "accuracy": float(accuracy_score(labels, predictions)),
        "nll": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean()),
        "brier": float(np.square(probs - one_hot).sum(axis=-1).mean()),
        "ece": expected_calibration_error(probs, labels),
    }
    if teacher_logits is not None:
        teacher = softmax(teacher_logits, temperature)
        student = softmax(logits, temperature)
        result["teacher_kl"] = float(
            (
                teacher
                * (
                    np.log(np.clip(teacher, 1e-12, None))
                    - np.log(np.clip(student, 1e-12, None))
                )
            ).sum(axis=-1).mean()
            * (temperature ** 2)
        )
    return result


def bootstrap_delta(
    labels: np.ndarray,
    candidate_logits: np.ndarray,
    baseline_logits: np.ndarray,
    task: str,
    seed: int,
    draws: int = 2000,
) -> dict:
    rng = np.random.default_rng(seed)
    candidate = candidate_logits.argmax(axis=-1)
    baseline = baseline_logits.argmax(axis=-1)
    observed = official_metric(task, labels, candidate) - official_metric(task, labels, baseline)
    values = []
    for _ in range(draws):
        index = rng.integers(0, len(labels), size=len(labels))
        values.append(
            official_metric(task, labels[index], candidate[index])
            - official_metric(task, labels[index], baseline[index])
        )
    return {
        "observed": float(observed),
        "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        "draws": draws,
    }
