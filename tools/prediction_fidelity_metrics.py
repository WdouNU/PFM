"""Row-matched function-fidelity metrics for frozen PFM predictions."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def stratified_holdout_indices(
    labels: np.ndarray,
    *,
    excluded: set[int],
    count: int,
    seed: int,
) -> np.ndarray:
    """Select a deterministic label-stratified holdout outside `excluded`."""
    labels = np.asarray(labels, dtype=np.int64)
    eligible = np.asarray(
        [index for index in range(len(labels)) if index not in excluded],
        dtype=np.int64,
    )
    if count <= 0 or count > len(eligible):
        raise ValueError("holdout count must be positive and no larger than eligibility")
    rng = np.random.default_rng(seed)
    classes, class_counts = np.unique(labels[eligible], return_counts=True)
    exact = count * class_counts.astype(np.float64) / class_counts.sum()
    quotas = np.floor(exact).astype(np.int64)
    remainder = count - int(quotas.sum())
    order = np.argsort(-(exact - quotas), kind="stable")
    quotas[order[:remainder]] += 1
    selected = []
    for label, quota in zip(classes.tolist(), quotas.tolist()):
        pool = eligible[labels[eligible] == label]
        if quota > len(pool):
            raise RuntimeError(f"class {label} cannot satisfy quota={quota}")
        selected.extend(rng.choice(pool, size=quota, replace=False).tolist())
    selected = np.asarray(sorted(selected), dtype=np.int64)
    if len(selected) != count or any(int(index) in excluded for index in selected):
        raise RuntimeError("invalid stratified holdout selection")
    return selected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-15, None)


def row_kl(reference_logits: np.ndarray, candidate_logits: np.ndarray, temperature: float) -> np.ndarray:
    reference = softmax(reference_logits, temperature)
    candidate = softmax(candidate_logits, temperature)
    return np.sum(
        reference
        * (
            np.log(np.clip(reference, 1e-15, None))
            - np.log(np.clip(candidate, 1e-15, None))
        ),
        axis=-1,
    )


def pearson(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    if first.shape != second.shape or not len(first):
        raise ValueError("correlation inputs must be nonempty and shape matched")
    first = first - first.mean()
    second = second - second.mean()
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.dot(first, second) / denominator) if denominator > 0 else float("nan")


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    confidence = probs.max(axis=-1)
    prediction = probs.argmax(axis=-1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        included = (confidence > lower) & (confidence <= upper)
        if index == 0:
            included |= confidence == 0.0
        if included.any():
            result += float(
                included.mean()
                * abs((prediction[included] == labels[included]).mean() - confidence[included].mean())
            )
    return result


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, classes: int) -> list[list[int]]:
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (labels.astype(np.int64), predictions.astype(np.int64)), 1)
    return matrix.tolist()


def class_f1(labels: np.ndarray, predictions: np.ndarray, label: int) -> float:
    true_positive = int(np.sum((labels == label) & (predictions == label)))
    false_positive = int(np.sum((labels != label) & (predictions == label)))
    false_negative = int(np.sum((labels == label) & (predictions != label)))
    denominator = 2 * true_positive + false_positive + false_negative
    return float(2 * true_positive / denominator) if denominator else 0.0


def official_metric(task: str, labels: np.ndarray, predictions: np.ndarray, classes: int) -> float:
    if task == "emotion":
        return float(np.mean([class_f1(labels, predictions, label) for label in range(classes)]))
    if task == "irony":
        return class_f1(labels, predictions, 1)
    raise ValueError(f"unsupported task: {task}")


def error_jaccard(labels: np.ndarray, reference_predictions: np.ndarray, candidate_predictions: np.ndarray) -> float:
    reference_error = reference_predictions != labels
    candidate_error = candidate_predictions != labels
    union = reference_error | candidate_error
    return float((reference_error & candidate_error).sum() / union.sum()) if union.any() else 1.0


def fidelity_metrics(
    task: str,
    labels: np.ndarray,
    initial_training_logits: np.ndarray,
    candidate_logits: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray]]:
    labels = np.asarray(labels, dtype=np.int64)
    initial_training_logits = np.asarray(initial_training_logits, dtype=np.float64)
    candidate_logits = np.asarray(candidate_logits, dtype=np.float64)
    if initial_training_logits.shape != candidate_logits.shape:
        raise ValueError("initial_training and candidate logit shapes differ")
    if initial_training_logits.ndim != 2 or len(labels) != len(initial_training_logits):
        raise ValueError("invalid row/logit shapes")
    classes = initial_training_logits.shape[1]
    initial_training_probs = softmax(initial_training_logits)
    candidate_probs = softmax(candidate_logits)
    initial_training_predictions = initial_training_probs.argmax(axis=-1)
    candidate_predictions = candidate_probs.argmax(axis=-1)
    initial_training_errors = initial_training_predictions != labels
    agreement_rows = candidate_predictions == initial_training_predictions
    kl_t1 = row_kl(initial_training_logits, candidate_logits, 1.0)
    kl_t2 = row_kl(initial_training_logits, candidate_logits, 2.0)
    centered_initial_training = initial_training_logits - initial_training_logits.mean(axis=-1, keepdims=True)
    centered_candidate = candidate_logits - candidate_logits.mean(axis=-1, keepdims=True)
    nll = -np.log(np.clip(candidate_probs[np.arange(len(labels)), labels], 1e-15, None))
    one_hot = np.eye(classes, dtype=np.float64)[labels]
    brier = np.sum((candidate_probs - one_hot) ** 2, axis=-1)
    metrics = {
        "rows": int(len(labels)),
        "classes": int(classes),
        "initial_training_to_arm_kl_t1": float(kl_t1.mean()),
        "initial_training_to_arm_kl_t2": float(kl_t2.mean()),
        "prediction_agreement": float(agreement_rows.mean()),
        "centered_logit_correlation": pearson(centered_initial_training, centered_candidate),
        "probability_correlation": pearson(initial_training_probs, candidate_probs),
        "accuracy": float((candidate_predictions == labels).mean()),
        "official_metric": official_metric(task, labels, candidate_predictions, classes),
        "nll": float(nll.mean()),
        "brier": float(brier.mean()),
        "ece_15": expected_calibration_error(candidate_probs, labels, 15),
        "initial_training_error_jaccard": error_jaccard(
            labels, initial_training_predictions, candidate_predictions
        ),
        "initial_training_error_rows": int(initial_training_errors.sum()),
        "agreement_on_initial_training_errors": (
            float(agreement_rows[initial_training_errors].mean()) if initial_training_errors.any() else 1.0
        ),
        "predicted_class_counts": np.bincount(
            candidate_predictions, minlength=classes
        ).astype(int).tolist(),
        "confusion_matrix": confusion_matrix(labels, candidate_predictions, classes),
    }
    if classes == 2:
        metrics["predicted_positive_rate"] = float((candidate_predictions == 1).mean())
    rows = {
        "kl_t1": kl_t1,
        "kl_t2": kl_t2,
        "agreement": agreement_rows.astype(np.float64),
        "correct": (candidate_predictions == labels).astype(np.float64),
    }
    return metrics, rows


def paired_bootstrap_delta(
    first: np.ndarray,
    second: np.ndarray,
    *,
    replicates: int,
    seed: int,
    chunk_size: int = 256,
) -> dict:
    """Bootstrap mean(first - second) with paired row resampling."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 1 or not len(first):
        raise ValueError("paired bootstrap inputs must be nonempty matched vectors")
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    offset = 0
    delta = first - second
    while offset < replicates:
        count = min(chunk_size, replicates - offset)
        indices = rng.integers(0, len(delta), size=(count, len(delta)))
        draws[offset : offset + count] = delta[indices].mean(axis=1)
        offset += count
    return {
        "point": float(delta.mean()),
        "ci95_low": float(np.percentile(draws, 2.5)),
        "ci95_high": float(np.percentile(draws, 97.5)),
        "replicates": int(replicates),
        "seed": int(seed),
    }
