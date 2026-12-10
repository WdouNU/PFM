"""Metrics for changes in non-target predictions."""

from __future__ import annotations

from typing import Any

import numpy as np


def _percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values.astype(np.float64), q))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def classification_displacement(
    reference_logits: np.ndarray,
    current_logits: np.ndarray,
    row_hashes: list[str],
) -> dict[str, Any]:
    """Measure distribution, prediction, margin, and logit changes."""
    reference = _softmax(reference_logits)
    current = _softmax(current_logits)
    eps = 1e-12
    kl = np.sum(
        reference
        * (
            np.log(np.clip(reference, eps, 1.0))
            - np.log(np.clip(current, eps, 1.0))
        ),
        axis=1,
    )
    disagreement = np.argmax(reference, axis=1) != np.argmax(current, axis=1)
    reference_sorted = np.sort(reference, axis=1)
    current_sorted = np.sort(current, axis=1)
    reference_margin = reference_sorted[:, -1] - reference_sorted[:, -2]
    current_margin = current_sorted[:, -1] - current_sorted[:, -2]
    margin_drift = np.abs(current_margin - reference_margin)
    probability_l1 = np.sum(np.abs(current - reference), axis=1)
    centered_delta = (
        current_logits - current_logits.mean(axis=1, keepdims=True)
    ) - (
        reference_logits - reference_logits.mean(axis=1, keepdims=True)
    )
    centered_logit_max = np.max(np.abs(centered_delta), axis=1)
    worst_index = int(np.argmax(kl))
    return {
        "rows": int(len(kl)),
        "kl_reference_to_treatment_mean": float(np.mean(kl)),
        "kl_reference_to_treatment_p95": _percentile(kl, 95),
        "kl_reference_to_treatment_max": float(np.max(kl)),
        "prediction_disagreement_rate": float(np.mean(disagreement)),
        "prediction_disagreement_rows": int(np.sum(disagreement)),
        "absolute_margin_drift_mean": float(np.mean(margin_drift)),
        "absolute_margin_drift_p95": _percentile(margin_drift, 95),
        "absolute_margin_drift_max": float(np.max(margin_drift)),
        "probability_l1_drift_mean": float(np.mean(probability_l1)),
        "probability_l1_drift_p95": _percentile(probability_l1, 95),
        "probability_l1_drift_max": float(np.max(probability_l1)),
        "centered_logit_max_abs_drift_mean": float(np.mean(centered_logit_max)),
        "centered_logit_max_abs_drift_max": float(np.max(centered_logit_max)),
        "worst_row_index": worst_index,
        "worst_row_hash": str(row_hashes[worst_index]),
    }


def regression_displacement(
    reference_outputs: np.ndarray,
    current_outputs: np.ndarray,
    row_hashes: list[str],
) -> dict[str, Any]:
    """Measure absolute output changes for a regression task."""
    reference = reference_outputs.reshape(-1).astype(np.float64)
    current = current_outputs.reshape(-1).astype(np.float64)
    drift = np.abs(current - reference)
    worst_index = int(np.argmax(drift))
    return {
        "rows": int(len(drift)),
        "absolute_output_drift_mean": float(np.mean(drift)),
        "absolute_output_drift_p95": _percentile(drift, 95),
        "absolute_output_drift_max": float(np.max(drift)),
        "prediction_disagreement_rate": None,
        "kl_reference_to_treatment_mean": None,
        "absolute_margin_drift_mean": None,
        "probability_l1_drift_mean": None,
        "worst_row_index": worst_index,
        "worst_row_hash": str(row_hashes[worst_index]),
    }
