"""Pure helpers for the WinoGrande formal PFM confirmation."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch


SEEDS = (42, 43, 44)
TARGET = "winogrande"
PEERS = (
    "boolq",
    "piqa",
    "social_i_qa",
    "hellaswag",
    "ARC-Challenge",
    "ARC-Easy",
    "openbookqa",
)
SOURCE_ARMS = (
    "no_maintenance",
    "matched_shared_kd",
    "private_label",
    "private_kd",
    "shuffled_private_kd",
)

SOURCE_MIN_POST_INITIAL_TRAINING_ACCURACY = 0.65
SOURCE_MIN_ACQUISITION_GAIN = 0.05
SOURCE_MIN_TRAIN_ONLY_FOLD_ACCURACY = 0.65


def source_competence_gate(summary: Mapping[str, object]) -> dict:
    """Check that a learned target function exists before retention analysis."""

    try:
        initial = float(summary["initial"]["active_phrase_accuracy"])
        post = float(summary["post_initial_training"]["active_phrase_accuracy"])
        folds = summary["train_only_source_gate"]
        fold_accuracy = {
            fold: float(folds[fold]["accuracy"])
            for fold in ("gate_a", "gate_b")
        }
        fold_rows = {
            fold: int(folds[fold]["rows"])
            for fold in ("gate_a", "gate_b")
        }
    except (KeyError, TypeError, ValueError) as error:
        return {
            "passed": False,
            "status": "missing_or_invalid_source_metrics",
            "error": str(error),
            "thresholds": {
                "post_initial_training_accuracy": SOURCE_MIN_POST_INITIAL_TRAINING_ACCURACY,
                "initial_training_gain": SOURCE_MIN_ACQUISITION_GAIN,
                "train_only_fold_accuracy": SOURCE_MIN_TRAIN_ONLY_FOLD_ACCURACY,
            },
        }

    gain = post - initial
    gates = {
        "post_initial_training_accuracy_at_least_0p65": (
            post >= SOURCE_MIN_POST_INITIAL_TRAINING_ACCURACY
        ),
        "initial_training_gain_at_least_0p05": gain >= SOURCE_MIN_ACQUISITION_GAIN,
        "gate_a_accuracy_at_least_0p65": (
            fold_accuracy["gate_a"] >= SOURCE_MIN_TRAIN_ONLY_FOLD_ACCURACY
        ),
        "gate_b_accuracy_at_least_0p65": (
            fold_accuracy["gate_b"] >= SOURCE_MIN_TRAIN_ONLY_FOLD_ACCURACY
        ),
        "both_train_only_folds_nonempty": all(rows > 0 for rows in fold_rows.values()),
    }
    passed = all(gates.values())
    return {
        "passed": passed,
        "status": "source_competence_passed" if passed else "initial_training_gate_blocked",
        "metrics": {
            "initial_accuracy": initial,
            "post_initial_training_accuracy": post,
            "initial_training_gain": gain,
            "train_only_fold_accuracy": fold_accuracy,
            "train_only_fold_rows": fold_rows,
        },
        "thresholds": {
            "post_initial_training_accuracy": SOURCE_MIN_POST_INITIAL_TRAINING_ACCURACY,
            "initial_training_gain": SOURCE_MIN_ACQUISITION_GAIN,
            "train_only_fold_accuracy": SOURCE_MIN_TRAIN_ONLY_FOLD_ACCURACY,
        },
        "gates": gates,
    }


def total_matched_uniform_rank_map(
    tasks: Sequence[str], source_parameters: int, parameters_per_rank: int
) -> dict[str, int]:
    """Choose the nearest positive uniform rank under a total-storage match."""

    if not tasks or source_parameters <= 0 or parameters_per_rank <= 0:
        raise ValueError("tasks and parameter counts must be positive")
    rank = max(1, int(round(source_parameters / (len(tasks) * parameters_per_rank))))
    return {str(task): rank for task in tasks}


def parameter_ratio(
    rank_map: Mapping[str, int], parameters_per_rank: int, source_parameters: int
) -> float:
    return (
        sum(int(rank) for rank in rank_map.values())
        * int(parameters_per_rank)
        / int(source_parameters)
    )


def derpp_token_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> torch.Tensor:
    """DER++ label plus functional replay on response-token logits."""

    if student.shape != teacher.shape:
        raise ValueError("student/teacher shape mismatch")
    if student.ndim != 2 or labels.shape != student.shape[:1]:
        raise ValueError("expected [tokens,vocab] logits and [tokens] labels")
    if temperature <= 0 or alpha < 0 or beta < 0:
        raise ValueError("invalid DER++ coefficients")
    kd = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student.float() / temperature, dim=-1),
        torch.nn.functional.softmax(teacher.float() / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)
    label = torch.nn.functional.cross_entropy(student.float(), labels.long())
    return float(alpha) * kd + float(beta) * label


def formal_gate(
    per_seed: Mapping[int, Mapping[str, float | bool]],
    *,
    seeds: Sequence[int] = SEEDS,
) -> dict:
    """Evaluate the locked WinoGrande success contract for explicit seeds."""

    seeds = tuple(int(seed) for seed in seeds)
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("formal WinoGrande confirmation requires three unique seeds")
    if set(per_seed) != set(seeds):
        raise ValueError(f"expected seeds {seeds}, got {sorted(per_seed)}")
    pfm_noop = [
        float(per_seed[seed]["pfm_target"]) - float(per_seed[seed]["noop_target"])
        for seed in seeds
    ]
    pfm_shuffled = [
        float(per_seed[seed]["pfm_target"])
        - float(per_seed[seed]["shuffled_target"])
        for seed in seeds
    ]
    pfm_derpp_target = [
        float(per_seed[seed]["pfm_target"])
        - float(per_seed[seed]["derpp_target"])
        for seed in seeds
    ]
    pfm_derpp_peer = [
        float(per_seed[seed]["pfm_peer"])
        - float(per_seed[seed]["derpp_peer"])
        for seed in seeds
    ]
    structural_no_harm = all(
        bool(per_seed[seed]["pfm_structural_peer_no_harm"]) for seed in seeds
    )
    gates = {
        "pfm_minus_noop_positive_all_seeds": all(value > 0 for value in pfm_noop),
        "mean_pfm_minus_shuffled_at_least_0p01": float(np.mean(pfm_shuffled)) >= 0.01,
        "mean_pfm_minus_derpp_target_at_least_minus_0p005": float(
            np.mean(pfm_derpp_target)
        )
        >= -0.005,
        "peer_advantage_or_structural_no_harm": (
            float(np.mean(pfm_derpp_peer)) > 0 or structural_no_harm
        ),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "deltas": {
            "pfm_minus_noop_by_seed": pfm_noop,
            "mean_pfm_minus_noop": float(np.mean(pfm_noop)),
            "pfm_minus_shuffled_by_seed": pfm_shuffled,
            "mean_pfm_minus_shuffled": float(np.mean(pfm_shuffled)),
            "pfm_minus_derpp_target_by_seed": pfm_derpp_target,
            "mean_pfm_minus_derpp_target": float(np.mean(pfm_derpp_target)),
            "pfm_minus_derpp_peer_by_seed": pfm_derpp_peer,
            "mean_pfm_minus_derpp_peer": float(np.mean(pfm_derpp_peer)),
        },
        "structural_peer_no_harm": structural_no_harm,
    }
