"""Train-only split and harmful-drift utilities for TweetEval PFM gating."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

import numpy as np

from pfm.tweeteval_protocol import sha_json, softmax, stable_seed


SPLIT_NAMES = ("initial_training_fit", "gate_a", "gate_b", "maintenance")


def stratified_four_way_split(
    labels: Sequence[int],
    row_ids: Sequence[str],
    normalized_hashes: Sequence[str],
    data_seed: int,
) -> tuple[dict[str, list[int]], dict]:
    """Create the locked 70/10/10/10 target-train split by class."""
    if not (len(labels) == len(row_ids) == len(normalized_hashes)):
        raise ValueError("target split inputs must have identical lengths")
    if len(labels) < 40:
        raise ValueError("target split requires at least 40 rows")
    labels_array = np.asarray(labels, dtype=np.int64)
    result = {name: [] for name in SPLIT_NAMES}
    per_label_counts: dict[str, dict[str, int]] = {}

    for label in sorted(np.unique(labels_array).tolist()):
        indices = np.flatnonzero(labels_array == label)
        if len(indices) < 10:
            raise ValueError(f"label {label} has too few rows for four-way split")
        rng = np.random.default_rng(stable_seed(data_seed, "persistent_gate_split", label))
        shuffled = indices[rng.permutation(len(indices))].tolist()
        initial_training_count = int(np.floor(0.70 * len(shuffled)))
        gate_a_count = int(np.floor(0.10 * len(shuffled)))
        gate_b_count = int(np.floor(0.10 * len(shuffled)))
        boundaries = (
            initial_training_count,
            initial_training_count + gate_a_count,
            initial_training_count + gate_a_count + gate_b_count,
        )
        chunks = {
            "initial_training_fit": shuffled[: boundaries[0]],
            "gate_a": shuffled[boundaries[0] : boundaries[1]],
            "gate_b": shuffled[boundaries[1] : boundaries[2]],
            "maintenance": shuffled[boundaries[2] :],
        }
        if any(not chunk for chunk in chunks.values()):
            raise ValueError(f"label {label} produced an empty split")
        per_label_counts[str(label)] = {}
        for name, chunk in chunks.items():
            result[name].extend(chunk)
            per_label_counts[str(label)][name] = len(chunk)

    for name in SPLIT_NAMES:
        result[name] = sorted(result[name])
    index_sets = {name: set(indices) for name, indices in result.items()}
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1 :]:
            if index_sets[left] & index_sets[right]:
                raise RuntimeError(f"target split overlap: {left}/{right}")
    covered = set().union(*index_sets.values())
    if covered != set(range(len(labels))):
        raise RuntimeError("target split does not cover every train row exactly once")

    manifest = {
        "policy": "deterministic_stratified_70_10_10_10",
        "data_seed": int(data_seed),
        "total_rows": len(labels),
        "counts": {name: len(result[name]) for name in SPLIT_NAMES},
        "per_label_counts": per_label_counts,
        "pairwise_disjoint": True,
        "full_coverage": True,
        "splits": {
            name: {
                "indices_sha256": sha_json(result[name]),
                "row_ids_sha256": sha_json([row_ids[index] for index in result[name]]),
                "normalized_hashes_sha256": sha_json(
                    [normalized_hashes[index] for index in result[name]]
                ),
                "label_counts": dict(
                    sorted(Counter(str(labels[index]) for index in result[name]).items())
                ),
            }
            for name in SPLIT_NAMES
        },
    }
    return result, manifest


def indexed_single_task_plan(
    task: str,
    allowed_indices: Sequence[int],
    row_ids: Sequence[str],
    microbatches: int,
    batch_size: int,
    data_seed: int,
) -> tuple[list[dict], dict]:
    """Cycle only through a locked subset while retaining global row indices."""
    if not allowed_indices or microbatches <= 0 or batch_size <= 0:
        raise ValueError("indexed task plan requires nonempty positive inputs")
    allowed = list(map(int, allowed_indices))
    rng = np.random.default_rng(stable_seed(data_seed, task, "indexed_single_task_plan"))
    order: list[int] = []
    offset = 0
    entries = []
    for _ in range(microbatches):
        if offset + batch_size > len(order):
            order = [allowed[index] for index in rng.permutation(len(allowed)).tolist()]
            offset = 0
        batch = order[offset : offset + batch_size]
        offset += batch_size
        if not batch:
            raise RuntimeError("indexed task plan emitted an empty batch")
        entries.append({"task": task, "indices": batch})
    selected_rows = [[row_ids[index] for index in entry["indices"]] for entry in entries]
    return entries, {
        "task": task,
        "microbatches": len(entries),
        "allowed_count": len(allowed),
        "allowed_indices_sha256": sha_json(sorted(allowed)),
        "row_sequence_sha256": sha_json(selected_rows),
        "plan_sha256": sha_json(entries),
    }


def _paired_mean_delta(
    reference: np.ndarray,
    current: np.ndarray,
    draws: int,
    seed: int,
) -> dict:
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    if reference.ndim != 1 or current.shape != reference.shape or reference.size == 0:
        raise ValueError("paired delta requires matched nonempty vectors")
    delta = current - reference
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 500):
        count = min(500, draws - start)
        indices = rng.integers(0, len(delta), size=(count, len(delta)))
        estimates[start : start + count] = delta[indices].mean(axis=1)
    return {
        "delta": float(delta.mean()),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "draws": int(draws),
    }


def harmful_classification_drift_gate(
    reference_logits: np.ndarray,
    current_logits: np.ndarray,
    labels: np.ndarray,
    *,
    min_accuracy_drop: float = 0.02,
    min_ce_increase: float = 0.02,
    bootstrap_draws: int = 2_000,
    bootstrap_seed: int = 20260714,
) -> dict:
    """Require paired accuracy and CE harm on one train-only fold."""
    reference_logits = np.asarray(reference_logits, dtype=np.float64)
    current_logits = np.asarray(current_logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if reference_logits.shape != current_logits.shape:
        raise ValueError("reference/current logit shapes differ")
    if reference_logits.ndim != 2 or len(labels) != len(reference_logits):
        raise ValueError("classification gate inputs have invalid shapes")
    if not np.isfinite(reference_logits).all() or not np.isfinite(current_logits).all():
        raise ValueError("classification gate logits must be finite")

    reference_probs = softmax(reference_logits)
    current_probs = softmax(current_logits)
    row_index = np.arange(len(labels))
    reference_correct = (reference_probs.argmax(axis=-1) == labels).astype(np.float64)
    current_correct = (current_probs.argmax(axis=-1) == labels).astype(np.float64)
    reference_ce = -np.log(np.clip(reference_probs[row_index, labels], 1e-12, None))
    current_ce = -np.log(np.clip(current_probs[row_index, labels], 1e-12, None))
    accuracy = _paired_mean_delta(
        reference_correct,
        current_correct,
        bootstrap_draws,
        stable_seed(bootstrap_seed, "accuracy"),
    )
    ce = _paired_mean_delta(
        reference_ce,
        current_ce,
        bootstrap_draws,
        stable_seed(bootstrap_seed, "cross_entropy"),
    )
    accuracy_harm = accuracy["delta"] <= -min_accuracy_drop and accuracy["ci95_high"] < 0
    ce_harm = ce["delta"] >= min_ce_increase and ce["ci95_low"] > 0
    return {
        "triggered": bool(accuracy_harm and ce_harm),
        "decision": "maintenance_on" if accuracy_harm and ce_harm else "maintenance_off",
        "accuracy_harm": bool(accuracy_harm),
        "cross_entropy_harm": bool(ce_harm),
        "paired_deltas": {"accuracy": accuracy, "cross_entropy": ce},
        "reference": {
            "accuracy": float(reference_correct.mean()),
            "cross_entropy": float(reference_ce.mean()),
        },
        "current": {
            "accuracy": float(current_correct.mean()),
            "cross_entropy": float(current_ce.mean()),
        },
        "contract": {
            "min_accuracy_drop": float(min_accuracy_drop),
            "min_ce_increase": float(min_ce_increase),
            "requires_both": True,
            "requires_each_ci_to_exclude_zero": True,
        },
    }


def teacher_function_drift_gate(
    reference_logits: np.ndarray,
    current_logits: np.ndarray,
    labels: np.ndarray,
    *,
    temperature: float = 2.0,
    min_nll_increase: float = 0.02,
    min_teacher_kl: float = 0.02,
    bootstrap_draws: int = 2_000,
    bootstrap_seed: int = 20260715,
) -> dict:
    """Detect harmful function drift without a hard-accuracy veto.

    Label NLL determines whether drift is harmful.  Temperature-scaled
    teacher KL verifies that the post-initial_training function actually moved in
    the same function space optimized by PFM maintenance.  Accuracy and margin
    are diagnostics only.
    """
    reference_logits = np.asarray(reference_logits, dtype=np.float64)
    current_logits = np.asarray(current_logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if reference_logits.shape != current_logits.shape:
        raise ValueError("reference/current logit shapes differ")
    if reference_logits.ndim != 2 or len(labels) != len(reference_logits):
        raise ValueError("teacher-function gate inputs have invalid shapes")
    if reference_logits.shape[1] < 2:
        raise ValueError("teacher-function gate requires at least two classes")
    if not np.isfinite(reference_logits).all() or not np.isfinite(current_logits).all():
        raise ValueError("teacher-function gate logits must be finite")
    if np.any(labels < 0) or np.any(labels >= reference_logits.shape[1]):
        raise ValueError("teacher-function gate labels are out of range")
    if temperature <= 0 or min_nll_increase < 0 or min_teacher_kl < 0:
        raise ValueError("gate temperature must be positive and thresholds nonnegative")

    row_index = np.arange(len(labels))
    reference_probs = softmax(reference_logits)
    current_probs = softmax(current_logits)
    reference_nll = -np.log(np.clip(reference_probs[row_index, labels], 1e-12, None))
    current_nll = -np.log(np.clip(current_probs[row_index, labels], 1e-12, None))

    teacher_probs = softmax(reference_logits, temperature)
    student_probs = softmax(current_logits, temperature)
    scaled_teacher_kl = (temperature**2) * np.sum(
        teacher_probs
        * (
            np.log(np.clip(teacher_probs, 1e-12, None))
            - np.log(np.clip(student_probs, 1e-12, None))
        ),
        axis=-1,
    )

    reference_correct = (reference_probs.argmax(axis=-1) == labels).astype(np.float64)
    current_correct = (current_probs.argmax(axis=-1) == labels).astype(np.float64)
    masked_reference = reference_logits.copy()
    masked_current = current_logits.copy()
    masked_reference[row_index, labels] = -np.inf
    masked_current[row_index, labels] = -np.inf
    reference_margin = reference_logits[row_index, labels] - np.max(masked_reference, axis=-1)
    current_margin = current_logits[row_index, labels] - np.max(masked_current, axis=-1)

    nll = _paired_mean_delta(
        reference_nll,
        current_nll,
        bootstrap_draws,
        stable_seed(bootstrap_seed, "label_nll"),
    )
    teacher_kl = _paired_mean_delta(
        np.zeros_like(scaled_teacher_kl),
        scaled_teacher_kl,
        bootstrap_draws,
        stable_seed(bootstrap_seed, "scaled_teacher_kl"),
    )
    accuracy = _paired_mean_delta(
        reference_correct,
        current_correct,
        bootstrap_draws,
        stable_seed(bootstrap_seed, "accuracy_diagnostic"),
    )
    margin = _paired_mean_delta(
        reference_margin,
        current_margin,
        bootstrap_draws,
        stable_seed(bootstrap_seed, "gold_margin_diagnostic"),
    )
    nll_harm = nll["delta"] >= min_nll_increase and nll["ci95_low"] > 0
    function_drift = (
        teacher_kl["delta"] >= min_teacher_kl and teacher_kl["ci95_low"] > 0
    )
    triggered = bool(nll_harm and function_drift)
    return {
        "triggered": triggered,
        "decision": "maintenance_on" if triggered else "maintenance_off",
        "label_nll_harm": bool(nll_harm),
        "teacher_function_drift": bool(function_drift),
        "accuracy_harm_diagnostic": bool(
            accuracy["delta"] <= -0.02 and accuracy["ci95_high"] < 0
        ),
        "paired_deltas": {
            "label_nll": nll,
            "scaled_teacher_kl": teacher_kl,
            "accuracy_diagnostic": accuracy,
            "gold_margin_diagnostic": margin,
        },
        "reference": {
            "accuracy": float(reference_correct.mean()),
            "label_nll": float(reference_nll.mean()),
            "gold_margin": float(reference_margin.mean()),
        },
        "current": {
            "accuracy": float(current_correct.mean()),
            "label_nll": float(current_nll.mean()),
            "gold_margin": float(current_margin.mean()),
            "scaled_teacher_kl": float(scaled_teacher_kl.mean()),
        },
        "contract": {
            "gate_version": "teacher_function_v3",
            "temperature": float(temperature),
            "min_label_nll_increase": float(min_nll_increase),
            "min_scaled_teacher_kl": float(min_teacher_kl),
            "requires_nll_harm_and_teacher_kl": True,
            "requires_each_ci_to_exclude_zero": True,
            "hard_accuracy_is_diagnostic_only": True,
        },
    }
