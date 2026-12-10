"""Locked helpers for the QNLI PFM memory and loss ablations."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn.functional as F


MEMORY_SIZES = (16, 64, 256, 1024)
LOSS_ARMS = (
    "private_kd_ce",
    "private_mse",
)
LEGACY_ANCHOR_NAMESPACE = "pfm_anchor"
NESTED_ORDER_NAMESPACE = "pfm_anchor_nested_order_v1"
EXTENSION_NAMESPACE = "pfm_anchor_extension_v1"
UNSEEN_NAMESPACE = "pfm_anchor_unseen_v1"


def _sha256_indices(indices: np.ndarray) -> str:
    values = np.asarray(indices, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def nested_anchor_indices(
    dataset_size: int,
    *,
    data_seed: int,
    stable_seed,
) -> tuple[dict[int, np.ndarray], dict]:
    """Build nested sets while preserving the locked legacy 256-row set."""

    if dataset_size < max(MEMORY_SIZES):
        raise ValueError("dataset is too small for the locked 1024-row memory")

    legacy_rng = np.random.default_rng(
        stable_seed(data_seed, LEGACY_ANCHOR_NAMESPACE)
    )
    legacy_256 = np.sort(
        legacy_rng.choice(dataset_size, size=256, replace=False)
    ).astype(np.int64)

    nested_rng = np.random.default_rng(
        stable_seed(data_seed, NESTED_ORDER_NAMESPACE)
    )
    nested_order = legacy_256[nested_rng.permutation(len(legacy_256))]

    legacy_set = set(legacy_256.tolist())
    complement = np.asarray(
        [index for index in range(dataset_size) if index not in legacy_set],
        dtype=np.int64,
    )
    extension_rng = np.random.default_rng(
        stable_seed(data_seed, EXTENSION_NAMESPACE)
    )
    extension = extension_rng.choice(
        complement, size=1024 - len(legacy_256), replace=False
    ).astype(np.int64)

    selected = {
        16: np.sort(nested_order[:16]),
        64: np.sort(nested_order[:64]),
        256: legacy_256,
        1024: np.sort(np.concatenate([legacy_256, extension])),
    }
    sets = {size: set(indices.tolist()) for size, indices in selected.items()}
    if not (
        sets[16] < sets[64]
        and sets[64] < sets[256]
        and sets[256] < sets[1024]
    ):
        raise RuntimeError("nested-memory containment failed")

    manifest = {
        "schema": "qnli_pfm_nested_memory/v1",
        "dataset_size": int(dataset_size),
        "data_seed": int(data_seed),
        "selection": (
            "legacy locked 256-row sample; deterministic nested permutation "
            "for 16/64; deterministic complement extension for 1024"
        ),
        "namespaces": {
            "legacy_256": LEGACY_ANCHOR_NAMESPACE,
            "nested_order": NESTED_ORDER_NAMESPACE,
            "extension": EXTENSION_NAMESPACE,
        },
        "indices_sha256": {
            str(size): _sha256_indices(indices)
            for size, indices in selected.items()
        },
        "legacy_256_preserved": True,
        "strict_containment": True,
    }
    return selected, manifest


def unseen_train_indices(
    dataset_size: int,
    *,
    excluded: np.ndarray,
    count: int,
    data_seed: int,
    stable_seed,
) -> np.ndarray:
    """Select one fixed unseen-train audit set outside the largest memory."""

    excluded_set = set(np.asarray(excluded, dtype=np.int64).tolist())
    eligible = np.asarray(
        [index for index in range(dataset_size) if index not in excluded_set],
        dtype=np.int64,
    )
    if count <= 0 or count > len(eligible):
        raise ValueError("invalid unseen-train audit size")
    rng = np.random.default_rng(stable_seed(data_seed, UNSEEN_NAMESPACE))
    selected = np.sort(rng.choice(eligible, size=count, replace=False)).astype(
        np.int64
    )
    if set(selected.tolist()) & excluded_set:
        raise RuntimeError("unseen-train audit overlaps the maximum memory")
    return selected


def maintenance_loss(
    arm: str,
    student: torch.Tensor,
    teacher: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return an objective from the paper's PFM family.

    `private_kd` implements Eq. `pfm`: temperature-scaled KL from the initial
    target outputs. `private_label` and `private_kd_ce` are the label-only and
    equal-weight joint variants defined in the supplement.
    """

    labels = labels.view(-1).long()
    kl = F.kl_div(
        F.log_softmax(student / temperature, dim=-1),
        F.softmax(teacher / temperature, dim=-1),
        reduction="batchmean",
    ) * temperature**2
    ce = F.cross_entropy(student, labels)
    mse = F.mse_loss(student, teacher)

    if arm in ("private_kd", "no_maintenance"):
        total = kl
    elif arm == "private_label":
        total = ce
    elif arm == "private_kd_ce":
        total = 0.5 * kl + 0.5 * ce
    elif arm == "private_mse":
        total = mse
    else:
        raise ValueError(f"unsupported single-draw loss arm: {arm}")
    return total, {
        "kl_t2": float(kl.detach()),
        "label_ce": float(ce.detach()),
        "logit_mse": float(mse.detach()),
        "weighted_total": float(total.detach()),
    }


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-15, None)


def qnli_fidelity_metrics(
    labels: np.ndarray,
    initial_training_logits: np.ndarray,
    candidate_logits: np.ndarray,
    *,
    temperature: float = 2.0,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Measure output fidelity to the initial_training model on matched rows."""

    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    initial_training_logits = np.asarray(initial_training_logits, dtype=np.float64)
    candidate_logits = np.asarray(candidate_logits, dtype=np.float64)
    if initial_training_logits.shape != candidate_logits.shape:
        raise ValueError("initial_training and candidate logits are not matched")
    if initial_training_logits.ndim != 2 or len(labels) != len(initial_training_logits):
        raise ValueError("invalid labels/logits shape")

    initial_training_probs = _softmax(initial_training_logits, temperature)
    candidate_probs = _softmax(candidate_logits, temperature)
    row_kl = np.sum(
        initial_training_probs
        * (
            np.log(np.clip(initial_training_probs, 1e-15, None))
            - np.log(np.clip(candidate_probs, 1e-15, None))
        ),
        axis=-1,
    )
    initial_training_prediction = initial_training_logits.argmax(axis=-1)
    candidate_prediction = candidate_logits.argmax(axis=-1)
    agreement = candidate_prediction == initial_training_prediction
    correct = candidate_prediction == labels
    return (
        {
            "rows": int(len(labels)),
            "initial_training_to_arm_kl_t2": float(row_kl.mean()),
            "prediction_agreement": float(agreement.mean()),
            "accuracy": float(correct.mean()),
        },
        {
            "kl_t2": row_kl,
            "agreement": agreement.astype(np.float64),
            "correct": correct.astype(np.float64),
        },
    )


def recovery_fraction(noop_value: float, candidate_value: float) -> float:
    """Fraction of no-maintenance KL removed by a candidate."""

    if noop_value <= 0:
        raise ValueError("no-maintenance KL must be positive")
    return float((noop_value - candidate_value) / noop_value)
