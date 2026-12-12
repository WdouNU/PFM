"""Locked split and decision utilities for the Commonsense drift census."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np

SPLIT_NAMES = ("acquisition_fit", "gate_a", "gate_b", "maintenance")


def sha_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_seed(*parts: object) -> int:
    payload = "::".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**31 - 1)


def normalized_label(output: str) -> str:
    value = re.sub(r"\s+", " ", str(output).strip().lower())
    if not value:
        raise ValueError("empty Commonsense output label")
    return value


def row_identity(row: dict, index: int) -> str:
    payload = {
        "index": int(index),
        "task_id": int(row["task_id"]),
        "instruction": row.get("instruction", ""),
        "input": row.get("input", ""),
        "output": row.get("output", ""),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def stratified_global_four_way_split(
    rows: Sequence[dict], indices: Sequence[int], data_seed: int,
) -> tuple[dict[str, list[int]], dict]:
    """Return a deterministic label-stratified 70/10/10/10 global-index split."""
    indices = sorted(map(int, indices))
    if len(indices) < 40:
        raise ValueError("target split requires at least 40 rows")
    by_label: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_label[normalized_label(rows[index]["output"])].append(index)
    result = {name: [] for name in SPLIT_NAMES}
    per_label_counts = {}
    for label in sorted(by_label):
        group = np.asarray(by_label[label], dtype=np.int64)
        if len(group) < 10:
            raise ValueError(f"label {label!r} has fewer than 10 rows")
        rng = np.random.default_rng(stable_seed(data_seed, "commonsense_census_split", label))
        shuffled = group[rng.permutation(len(group))].tolist()
        n_acq = int(np.floor(0.70 * len(shuffled)))
        n_a = int(np.floor(0.10 * len(shuffled)))
        n_b = int(np.floor(0.10 * len(shuffled)))
        chunks = {
            "acquisition_fit": shuffled[:n_acq],
            "gate_a": shuffled[n_acq : n_acq + n_a],
            "gate_b": shuffled[n_acq + n_a : n_acq + n_a + n_b],
            "maintenance": shuffled[n_acq + n_a + n_b :],
        }
        if any(not values for values in chunks.values()):
            raise ValueError(f"label {label!r} produced an empty split")
        per_label_counts[label] = {}
        for name, values in chunks.items():
            result[name].extend(map(int, values))
            per_label_counts[label][name] = len(values)
    for name in result:
        result[name] = sorted(result[name])
    sets = {name: set(values) for name, values in result.items()}
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1 :]:
            if sets[left] & sets[right]:
                raise RuntimeError(f"split overlap: {left}/{right}")
    if set().union(*sets.values()) != set(indices):
        raise RuntimeError("four-way split does not cover the target rows")
    manifest = {
        "policy": "deterministic_label_stratified_70_10_10_10",
        "data_seed": int(data_seed),
        "total_rows": len(indices),
        "counts": {name: len(values) for name, values in result.items()},
        "per_label_counts": per_label_counts,
        "pairwise_disjoint": True,
        "full_coverage": True,
        "splits": {
            name: {
                "indices_sha256": sha_json(values),
                "row_identity_sha256": sha_json(
                    [row_identity(rows[index], index) for index in values]
                ),
                "label_counts": dict(sorted(Counter(
                    normalized_label(rows[index]["output"]) for index in values
                ).items())),
            }
            for name, values in result.items()
        },
    }
    return result, manifest


def stratified_probe(
    rows: Sequence[dict], indices: Iterable[int], cap: int, seed: int,
) -> list[int]:
    """Choose a fixed approximately label-balanced probe from one gate fold."""
    indices = sorted(map(int, indices))
    if cap <= 0 or not indices:
        raise ValueError("probe requires positive cap and nonempty indices")
    if len(indices) <= cap:
        return indices
    by_label: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        by_label[normalized_label(rows[index]["output"])].append(index)
    labels = sorted(by_label)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    cursor = {label: 0 for label in labels}
    shuffled = {
        label: np.asarray(values, dtype=np.int64)[
            rng.permutation(len(values))
        ].tolist()
        for label, values in by_label.items()
    }
    while len(selected) < cap:
        progressed = False
        for label in labels:
            position = cursor[label]
            if position < len(shuffled[label]) and len(selected) < cap:
                selected.append(int(shuffled[label][position]))
                cursor[label] += 1
                progressed = True
        if not progressed:
            break
    if len(selected) != cap:
        raise RuntimeError(f"probe selected {len(selected)} rows, expected {cap}")
    return sorted(selected)

VALID_OUTPUTS = {
    "boolq": {"the correct answer is true", "the correct answer is false"},
    "piqa": {"the correct answer is solution1", "the correct answer is solution2"},
    "social_i_qa": {f"the correct answer is answer{i}" for i in range(1, 4)},
    "hellaswag": {f"the correct answer is ending{i}" for i in range(1, 5)},
    "winogrande": {"the correct answer is option1", "the correct answer is option2"},
    "ARC-Challenge": {f"the correct answer is answer{i}" for i in range(1, 5)},
    "ARC-Easy": {f"the correct answer is answer{i}" for i in range(1, 5)},
    "openbookqa": {f"the correct answer is answer{i}" for i in range(1, 5)},
}
