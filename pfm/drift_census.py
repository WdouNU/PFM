"""Locked planning and aggregation primitives for the TweetEval drift census."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Mapping, Sequence

import numpy as np

from pfm.tweeteval_protocol import (
    IndexBatchCycle,
    TASKS,
    official_metric,
    peer_tasks,
    sha_json,
    softmax,
    stable_seed,
)


PEER_MIXTURES = ("proportional", "uniform")
CENSUS_ARMS = ("no_maintenance", "private_kd")
CENSUS_SEEDS = (42, 43, 44)
CENSUS_CHECKPOINTS = (512, 1024, 1536, 2048)


def numpy_compatible_seed(*parts: object) -> int:
    """Map the shared 64-bit stable seed into NumPy legacy RNG's uint32 range."""
    return int(stable_seed(*parts) % (2**32))


def resolve_source_data_seed(source_summary: Mapping, requested: int | None) -> int:
    """Bind a comparison run to the data seed recorded by its source parent."""
    if "data_seed" not in source_summary:
        raise KeyError("source parent does not record data_seed")
    source_seed = int(source_summary["data_seed"])
    if requested is not None and int(requested) != source_seed:
        raise ValueError(
            f"requested data_seed={requested} differs from source data_seed={source_seed}"
        )
    return source_seed


def _rebuild_split_payload(task: str, split: str, rows: Sequence[Mapping]) -> dict:
    rows = [dict(row) for row in rows]
    return {
        "task": task,
        "split": split,
        "rows": rows,
        "texts": [row["text"] for row in rows],
        "labels": [int(row["label"]) for row in rows],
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


def decontaminate_train_against_validation(
    data: Mapping[str, Mapping[str, Mapping]],
    audit: Mapping,
    tasks: Sequence[str] = TASKS,
) -> tuple[dict, dict]:
    """Remove train rows duplicated in validation for every locked task.

    The validation universe stays official and unchanged. The filter is applied
    before target selection, so tasks with known overlap are not silently
    excluded from the complete census.
    """
    filtered: dict[str, dict[str, dict]] = {}
    task_manifest = {}
    if set(data) != set(tasks):
        raise ValueError("data must exactly match the requested task universe")
    for task in tasks:
        train = data[task]["train"]
        validation = data[task]["val"]
        validation_hashes = set(validation["normalized_hashes"])
        train_hashes = set(train["normalized_hashes"])
        overlap_hashes = train_hashes & validation_hashes
        expected = int(
            audit["tasks"][task]["cross_split_normalized_overlap"]["train_val"]
        )
        if len(overlap_hashes) != expected:
            raise RuntimeError(
                f"{task} train/validation overlap drift: "
                f"observed={len(overlap_hashes)} expected={expected}"
            )
        kept_rows = [
            row for row in train["rows"]
            if row["normalized_hash"] not in validation_hashes
        ]
        removed_rows = [
            row for row in train["rows"]
            if row["normalized_hash"] in validation_hashes
        ]
        clean_train = _rebuild_split_payload(task, "train", kept_rows)
        if set(clean_train["normalized_hashes"]) & validation_hashes:
            raise RuntimeError(f"{task} remains contaminated after filtering")
        filtered[task] = {"train": clean_train, "val": dict(validation)}
        task_manifest[task] = {
            "expected_unique_overlap_hashes": expected,
            "observed_unique_overlap_hashes": len(overlap_hashes),
            "removed_train_rows": len(removed_rows),
            "remaining_train_rows": len(kept_rows),
            "validation_rows_unchanged": len(validation["rows"]),
            "removed_normalized_hashes_sha256": sha_json(sorted(overlap_hashes)),
            "filtered_train_manifest_sha256": clean_train["row_manifest_sha256"],
            "post_filter_train_validation_overlap": 0,
        }
    return filtered, {
        "policy": "drop_train_rows_with_normalized_hash_present_in_validation",
        "applied_before_target_selection": True,
        "validation_row_universe": "official_validation_unchanged",
        "test_opened": False,
        "tasks": task_manifest,
    }


def _apportioned_counts(
    tasks: Sequence[str], weights: Sequence[float], total: int
) -> dict[str, int]:
    """Allocate an exact draw budget with deterministic largest remainders."""
    if len(tasks) != len(weights) or not tasks or total < len(tasks):
        raise ValueError("peer allocation needs matched tasks/weights and one draw per task")
    weights_array = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weights_array).all() or np.any(weights_array <= 0):
        raise ValueError("peer weights must be finite and positive")
    remaining = total - len(tasks)
    quotas = weights_array / weights_array.sum() * remaining
    floors = np.floor(quotas).astype(np.int64)
    counts = floors + 1
    remainder = int(total - counts.sum())
    fractions = quotas - floors
    order = sorted(range(len(tasks)), key=lambda index: (-fractions[index], tasks[index]))
    for index in order[:remainder]:
        counts[index] += 1
    result = {task: int(count) for task, count in zip(tasks, counts)}
    if sum(result.values()) != total or any(count <= 0 for count in result.values()):
        raise RuntimeError("peer allocation did not preserve the exact positive budget")
    return result


def build_peer_mixture_plan(
    row_ids: Mapping[str, Sequence[str]],
    microbatches: int,
    batch_size: int,
    data_seed: int,
    *,
    target_task: str,
    mixture: str,
    order_id: int,
    task_universe: Sequence[str] = TASKS,
) -> tuple[list[dict], dict]:
    """Build a target-excluded peer stream with an exact locked mixture.

    The peer draw counts are fixed before order randomization. This prevents
    short smokes from accidentally omitting a peer and makes composition and
    sequence effects separately auditable.
    """
    if mixture not in PEER_MIXTURES:
        raise ValueError(f"unknown peer mixture: {mixture}")
    if target_task not in task_universe:
        raise ValueError(f"target {target_task!r} is outside the task universe")
    peers = tuple(task for task in task_universe if task != target_task)
    if set(row_ids) != set(task_universe):
        raise ValueError("row_ids must cover the requested TweetEval universe")
    batch_counts = {
        task: int(math.ceil(len(row_ids[task]) / batch_size)) for task in peers
    }
    weights = (
        [batch_counts[task] for task in peers]
        if mixture == "proportional"
        else [1.0 for _ in peers]
    )
    draw_counts = _apportioned_counts(peers, weights, microbatches)
    task_sequence = [task for task in peers for _ in range(draw_counts[task])]
    order_seed = stable_seed(
        data_seed, "pfm_all_target_census", target_task, mixture, order_id
    )
    random.Random(order_seed).shuffle(task_sequence)
    cycles = {
        task: IndexBatchCycle(
            len(row_ids[task]),
            batch_size,
            stable_seed(data_seed, "pfm_all_target_census_rows", target_task, task),
        )
        for task in peers
    }
    entries = [
        {"task": task, "indices": cycles[task].next()} for task in task_sequence
    ]
    selected_rows = [
        [entry["task"], [row_ids[entry["task"]][index] for index in entry["indices"]]]
        for entry in entries
    ]
    first_occurrence = sorted(
        peers, key=lambda task: task_sequence.index(task)
    )
    manifest = {
        "target_task": target_task,
        "peer_tasks": list(peers),
        "mixture": mixture,
        "microbatches": len(entries),
        "batch_size": int(batch_size),
        "order_id": int(order_id),
        "order_seed": int(order_seed),
        "first_occurrence_order": first_occurrence,
        "task_batch_counts": batch_counts,
        "task_draw_counts": dict(sorted(Counter(task_sequence).items())),
        "task_probabilities": {
            task: draw_counts[task] / microbatches for task in peers
        },
        "task_sequence_sha256": sha_json(task_sequence),
        "row_sequence_sha256": sha_json(selected_rows),
        "plan_sha256": sha_json(entries),
        "target_absent": target_task not in task_sequence,
        "all_peers_present": set(task_sequence) == set(peers),
    }
    return entries, manifest


def stratified_cap_indices(
    labels: Sequence[int],
    allowed_indices: Sequence[int],
    cap: int,
    seed: int,
) -> list[int]:
    """Select a deterministic approximately class-balanced subset."""
    allowed = sorted(map(int, allowed_indices))
    if not allowed or cap <= 0:
        raise ValueError("stratified cap requires nonempty positive inputs")
    if len(allowed) <= cap:
        return allowed
    by_label: dict[int, list[int]] = defaultdict(list)
    for index in allowed:
        by_label[int(labels[index])].append(index)
    rng = np.random.default_rng(seed)
    shuffled = {
        label: np.asarray(indices, dtype=np.int64)[
            rng.permutation(len(indices))
        ].tolist()
        for label, indices in by_label.items()
    }
    cursor = {label: 0 for label in shuffled}
    result: list[int] = []
    while len(result) < cap:
        progressed = False
        for label in sorted(shuffled):
            offset = cursor[label]
            if offset < len(shuffled[label]) and len(result) < cap:
                result.append(int(shuffled[label][offset]))
                cursor[label] += 1
                progressed = True
        if not progressed:
            break
    if len(result) != cap:
        raise RuntimeError(f"selected {len(result)} rows, expected {cap}")
    return sorted(result)


def source_competence(
    initial_folds: Mapping[str, Mapping[str, float]],
    post_folds: Mapping[str, Mapping[str, float]],
    *,
    min_metric_gain: float = 0.05,
    min_nll_reduction: float = 0.05,
) -> dict:
    """Stratify initial_training quality without removing a cell from the census."""
    checks = {}
    for fold in ("gate_a", "gate_b"):
        metric_gain = (
            float(post_folds[fold]["official_metric"])
            - float(initial_folds[fold]["official_metric"])
        )
        nll_reduction = (
            float(initial_folds[fold]["nll"])
            - float(post_folds[fold]["nll"])
        )
        checks[fold] = {
            "metric_gain": metric_gain,
            "nll_reduction": nll_reduction,
            "metric_gain_pass": metric_gain >= min_metric_gain,
            "nll_reduction_pass": nll_reduction >= min_nll_reduction,
        }
    passed = all(
        item["metric_gain_pass"] and item["nll_reduction_pass"]
        for item in checks.values()
    )
    return {
        "passed": bool(passed),
        "folds": checks,
        "contract": {
            "min_official_metric_gain_per_fold": float(min_metric_gain),
            "min_nll_reduction_per_fold": float(min_nll_reduction),
            "exclusion_policy": "never_exclude_from_unconditional_denominator",
        },
    }


def function_fidelity_summary(
    initial_training_logits: np.ndarray,
    candidate_logits: np.ndarray,
) -> dict:
    """Measure candidate fidelity to initial_training outputs on identical rows."""
    initial_training = np.asarray(initial_training_logits, dtype=np.float64)
    candidate = np.asarray(candidate_logits, dtype=np.float64)
    if (
        initial_training.shape != candidate.shape
        or initial_training.ndim != 2
        or not len(initial_training)
    ):
        raise ValueError("function fidelity requires nonempty matched 2D logits")
    reference_probs = softmax(initial_training)
    candidate_probs = softmax(candidate)
    row_kl = np.sum(
        reference_probs
        * (
            np.log(np.clip(reference_probs, 1e-15, None))
            - np.log(np.clip(candidate_probs, 1e-15, None))
        ),
        axis=-1,
    )
    agreement = initial_training.argmax(axis=-1) == candidate.argmax(axis=-1)
    centered_reference = initial_training - initial_training.mean(axis=-1, keepdims=True)
    centered_candidate = candidate - candidate.mean(axis=-1, keepdims=True)
    flat_reference = centered_reference.reshape(-1)
    flat_candidate = centered_candidate.reshape(-1)
    denominator = float(
        np.linalg.norm(flat_reference) * np.linalg.norm(flat_candidate)
    )
    correlation = (
        float(np.dot(flat_reference, flat_candidate) / denominator)
        if denominator > 0
        else None
    )
    return {
        "rows": int(len(initial_training)),
        "initial_training_to_candidate_kl": float(row_kl.mean()),
        "prediction_agreement": float(agreement.mean()),
        "centered_logit_correlation": correlation,
    }


def paired_metric_delta(
    labels: np.ndarray,
    left_logits: np.ndarray,
    right_logits: np.ndarray,
    task: str,
    *,
    seed: int,
    draws: int = 2000,
) -> dict:
    """Bootstrap official-metric(left) - official-metric(right) by row."""
    labels = np.asarray(labels, dtype=np.int64)
    left = np.asarray(left_logits)
    right = np.asarray(right_logits)
    if left.shape != right.shape or left.ndim != 2 or len(labels) != len(left):
        raise ValueError("paired metric delta requires matched row-level logits")
    left_predictions = left.argmax(axis=-1)
    right_predictions = right.argmax(axis=-1)
    observed = official_metric(task, labels, left_predictions) - official_metric(
        task, labels, right_predictions
    )
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        index = rng.integers(0, len(labels), size=len(labels))
        estimates[draw] = official_metric(
            task, labels[index], left_predictions[index]
        ) - official_metric(task, labels[index], right_predictions[index])
    return {
        "delta": float(observed),
        "ci95_low": float(np.quantile(estimates, 0.025)),
        "ci95_high": float(np.quantile(estimates, 0.975)),
        "draws": int(draws),
    }


def summarize_census_cell(
    *,
    source_competent: bool,
    post_initial_training: float,
    noop_endpoint: float,
    pfm_endpoint: float,
    noop_checkpoint_metrics: Mapping[str, float],
    drift_ci_low: float,
    peer_delta_mean: float,
) -> dict:
    """Compute the locked cell-level estimands without a positive-only filter."""
    drift = float(post_initial_training - noop_endpoint)
    recovery = float(pfm_endpoint - noop_endpoint)
    ordered = sorted(
        ((int(step), float(value)) for step, value in noop_checkpoint_metrics.items())
    )
    if len(ordered) < 2:
        raise ValueError("persistent drift needs at least two trajectory checkpoints")
    last_two_drops = [float(post_initial_training - value) for _, value in ordered[-2:]]
    descriptive_harm = bool(source_competent and drift >= 0.03)
    confirmed_persistent_harm = bool(
        descriptive_harm
        and all(drop >= 0.02 for drop in last_two_drops)
        and drift_ci_low > 0.0
    )
    return {
        "source_competent": bool(source_competent),
        "post_initial_training": float(post_initial_training),
        "noop_endpoint": float(noop_endpoint),
        "pfm_endpoint": float(pfm_endpoint),
        "drift_magnitude": drift,
        "pfm_recovery": recovery,
        "recovery_fraction": (float(recovery / drift) if drift > 0 else None),
        "descriptive_harm": descriptive_harm,
        "confirmed_persistent_harm": confirmed_persistent_harm,
        "last_two_noop_drops": last_two_drops,
        "drift_ci95_low": float(drift_ci_low),
        "peer_delta_pfm_minus_noop": float(peer_delta_mean),
    }


def summarize_prevalence(cells: Sequence[Mapping], expected_cells: int = 36) -> dict:
    """Keep all planned cells in the unconditional denominator."""
    if len(cells) != expected_cells:
        raise ValueError(f"census has {len(cells)} cells, expected {expected_cells}")
    keys = [(row["target"], int(row["seed"]), row["mixture"]) for row in cells]
    if len(set(keys)) != len(keys):
        raise ValueError("census grid contains duplicate target/seed/mixture cells")

    def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
        if total == 0:
            return None
        proportion = successes / total
        denominator = 1.0 + z * z / total
        center = (proportion + z * z / (2.0 * total)) / denominator
        radius = (
            z
            * math.sqrt(
                proportion * (1.0 - proportion) / total
                + z * z / (4.0 * total * total)
            )
            / denominator
        )
        return [float(max(0.0, center - radius)), float(min(1.0, center + radius))]

    def counts(rows: Sequence[Mapping]) -> dict:
        total = len(rows)
        descriptive = sum(bool(row["descriptive_harm"]) for row in rows)
        confirmed = sum(bool(row["confirmed_persistent_harm"]) for row in rows)
        return {
            "denominator": total,
            "descriptive_harm_count": descriptive,
            "descriptive_harm_rate": descriptive / total if total else None,
            "descriptive_harm_cell_wilson95": wilson(descriptive, total),
            "confirmed_persistent_harm_count": confirmed,
            "confirmed_persistent_harm_rate": confirmed / total if total else None,
            "confirmed_persistent_harm_cell_wilson95": wilson(confirmed, total),
        }

    competent = [row for row in cells if row["source_competent"]]
    by_target = {
        target: counts([row for row in cells if row["target"] == target])
        for target in TASKS
    }
    by_mixture = {
        mixture: counts([row for row in cells if row["mixture"] == mixture])
        for mixture in PEER_MIXTURES
    }
    return {
        "planned_grid_complete": True,
        "unconditional": counts(cells),
        "source_competent": counts(competent),
        "source_competent_count": len(competent),
        "by_target": by_target,
        "by_mixture": by_mixture,
        "selection_policy": "all_cells_retained_regardless_of_source_drift_or_recovery",
    }
