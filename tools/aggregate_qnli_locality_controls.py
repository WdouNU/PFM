#!/usr/bin/env python3
"""Aggregate the three-seed matched-checkpoint QNLI locality controls."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pfm.qnli_maintenance import qnli_fidelity_metrics
from tools.prediction_fidelity_metrics import paired_bootstrap_delta


SEEDS = (42, 43, 44)
NEW_ARMS = (
    "private_kd_ce",
    "private_derpp_objective",
    "same_parent_derpp_full",
)
CLASSIFICATION_PEERS = ("cola", "mnli", "mrpc", "qqp", "rte", "sst2")
PEERS = (*CLASSIFICATION_PEERS, "stsb")


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits -= logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-15, None)


def classification_displacement(reference, candidate) -> dict:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    reference_probs = softmax(reference)
    candidate_probs = softmax(candidate)
    row_kl = np.sum(
        reference_probs
        * (
            np.log(np.clip(reference_probs, 1e-15, None))
            - np.log(np.clip(candidate_probs, 1e-15, None))
        ),
        axis=-1,
    )
    reference_prediction = reference.argmax(axis=-1)
    candidate_prediction = candidate.argmax(axis=-1)
    reference_sorted = np.sort(reference, axis=-1)
    candidate_sorted = np.sort(candidate, axis=-1)
    reference_margin = reference_sorted[:, -1] - reference_sorted[:, -2]
    candidate_margin = candidate_sorted[:, -1] - candidate_sorted[:, -2]
    centered_delta = (
        candidate - candidate.mean(axis=-1, keepdims=True)
        - reference
        + reference.mean(axis=-1, keepdims=True)
    )
    return {
        "rows": int(len(reference)),
        "mean_kl": float(row_kl.mean()),
        "max_row_kl": float(row_kl.max()),
        "prediction_disagreement": float(
            (reference_prediction != candidate_prediction).mean()
        ),
        "mean_abs_margin_drift": float(
            np.abs(candidate_margin - reference_margin).mean()
        ),
        "max_abs_centered_logit_drift": float(
            np.abs(centered_delta).max()
        ),
    }


def regression_displacement(reference, candidate) -> dict:
    delta = np.asarray(candidate, dtype=np.float64).reshape(-1) - np.asarray(
        reference, dtype=np.float64
    ).reshape(-1)
    return {
        "rows": int(len(delta)),
        "mean_abs_output_drift": float(np.abs(delta).mean()),
        "max_abs_output_drift": float(np.abs(delta).max()),
        "root_mean_squared_output_drift": float(
            np.sqrt(np.mean(delta**2))
        ),
    }


def load_artifact(summary_path: Path, name: str) -> dict:
    path = summary_path.parent / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def mean_std(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "n": int(len(array)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--existing_controls",
        default="artifacts/qnli/pfm_main_three_seed.json",
    )
    parser.add_argument("--bootstrap_replicates", type=int, default=2000)
    parser.add_argument("--allow_partial", action="store_true")
    args = parser.parse_args()

    batch_root = Path(args.batch_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_path = Path(args.existing_controls)
    existing = json.loads(existing_path.read_text())

    cells = {}
    for path in batch_root.rglob("summary.json"):
        summary = json.loads(path.read_text())
        if summary.get("study") != "same_parent_derpp_controls":
            continue
        key = (int(summary["seed"]), summary["arm"])
        if key in cells:
            raise RuntimeError(f"duplicate cell {key}")
        if summary.get("status") != "completed":
            raise RuntimeError(f"incomplete cell: {path}")
        integrity = summary["integrity"]
        if not integrity["same_seed_parent"]:
            raise RuntimeError(f"starting-checkpoint mismatch: {path}")
        if not integrity["main_stream_hash_match"]:
            raise RuntimeError(f"main-stream mismatch: {path}")
        if integrity["paired_noop_endpoint_parity_abs_diff"] > 1e-12:
            raise RuntimeError(f"paired no-op parity failure: {path}")
        cells[key] = (path, summary)

    expected = {(seed, arm) for seed in SEEDS for arm in NEW_ARMS}
    missing = sorted(expected - set(cells))
    extra = sorted(set(cells) - expected)
    if extra:
        raise RuntimeError(f"unexpected cells: {extra}")
    if missing and not args.allow_partial:
        raise RuntimeError(f"missing cells: {missing}")

    for seed in SEEDS:
        hashes = {
            cells[(seed, arm)][1]["maintenance"][
                "row_exposure_indices_sha256"
            ]
            for arm in NEW_ARMS
            if (seed, arm) in cells
        }
        if len(hashes) > 1:
            raise RuntimeError(f"replay-row sequence mismatch for seed {seed}")

    rows = []
    peer_rows = []
    for (seed, arm), (path, summary) in sorted(cells.items()):
        candidate_validation = summary["function_fidelity"]["metrics"][
            "validation"
        ]
        noop_validation = summary["function_fidelity"][
            "paired_noop_metrics"
        ]["validation"]
        initial_training_accuracy = float(summary["initial"]["active_accuracy"])
        candidate_accuracy = float(candidate_validation["accuracy"])
        noop_accuracy = float(noop_validation["accuracy"])
        score_denominator = initial_training_accuracy - noop_accuracy
        score_recovery = (
            (candidate_accuracy - noop_accuracy) / score_denominator
            if abs(score_denominator) > 1e-12
            else float("nan")
        )
        noop_kl = float(
            noop_validation["initial_training_to_arm_kl_t2"]
        )
        candidate_kl = float(
            candidate_validation["initial_training_to_arm_kl_t2"]
        )
        kl_recovery = (
            (noop_kl - candidate_kl) / noop_kl
            if noop_kl > 0
            else float("nan")
        )

        candidate_target = load_artifact(path, "fidelity_logits.pt")[
            "validation"
        ]
        noop_target = load_artifact(
            path, "paired_noop_fidelity_logits.pt"
        )["validation"]
        labels = candidate_target["labels"].numpy()
        initial_training_logits = candidate_target[
            "initial_training_logits"
        ].numpy()
        if not np.array_equal(
            initial_training_logits, noop_target["initial_training_logits"].numpy()
        ):
            raise RuntimeError(f"target initial_training logits differ: {path}")
        _, candidate_target_rows = qnli_fidelity_metrics(
            labels,
            initial_training_logits,
            candidate_target["candidate_logits"].numpy(),
        )
        _, noop_target_rows = qnli_fidelity_metrics(
            labels,
            initial_training_logits,
            noop_target["candidate_logits"].numpy(),
        )
        bootstrap = {
            "accuracy_gain": paired_bootstrap_delta(
                candidate_target_rows["correct"],
                noop_target_rows["correct"],
                replicates=args.bootstrap_replicates,
                seed=seed * 100 + 1,
            ),
            "kl_reduction": paired_bootstrap_delta(
                noop_target_rows["kl_t2"],
                candidate_target_rows["kl_t2"],
                replicates=args.bootstrap_replicates,
                seed=seed * 100 + 2,
            ),
        }

        peer_scores = summary["non_qnli_final"]["paper_scores"]
        noop_scores = existing["per_seed"][str(seed)]["points"][
            "no_maintenance"
        ]["peer_scores"]
        peer_deltas = {
            task: float(peer_scores[task]) - float(noop_scores[task])
            for task in PEERS
        }
        row = {
            "seed": seed,
            "arm": arm,
            "initial_training_accuracy": initial_training_accuracy,
            "no_maintenance_accuracy": noop_accuracy,
            "target_accuracy": candidate_accuracy,
            "score_recovery_fraction": score_recovery,
            "validation_kl_t2": candidate_kl,
            "validation_kl_recovery_fraction": kl_recovery,
            "validation_prediction_agreement": float(
                candidate_validation["prediction_agreement"]
            ),
            "peer_mean_delta": float(np.mean(list(peer_deltas.values()))),
            "worst_peer_delta": float(min(peer_deltas.values())),
            "writable_parameter_count": summary["resource_accounting"][
                "maintenance_trainable_parameter_count"
            ],
            "replay_rows": summary["resource_accounting"][
                "maintenance_rows"
            ],
            "replay_backward_calls": summary["resource_accounting"][
                "maintenance_backward_calls"
            ],
            "wall_seconds": summary["resource_accounting"][
                "wall_seconds_overwrite_and_eval"
            ],
            "cuda_peak_allocated_bytes": summary["resource_accounting"][
                "cuda_peak_allocated_bytes"
            ],
            "row_sequence_sha256": summary["maintenance"][
                "row_exposure_indices_sha256"
            ],
            "bootstrap_json": json.dumps(bootstrap, sort_keys=True),
            "source_summary": str(path),
        }
        rows.append(row)

        candidate_peers = load_artifact(path, "candidate_peer_logits.pt")
        noop_peers = load_artifact(path, "paired_noop_peer_logits.pt")
        for task in PEERS:
            if not torch.equal(
                candidate_peers[task]["labels"],
                noop_peers[task]["labels"],
            ):
                raise RuntimeError(f"peer row mismatch: {seed} {arm} {task}")
            candidate_logits = candidate_peers[task]["logits"].numpy()
            noop_logits = noop_peers[task]["logits"].numpy()
            displacement = (
                classification_displacement(noop_logits, candidate_logits)
                if task in CLASSIFICATION_PEERS
                else regression_displacement(noop_logits, candidate_logits)
            )
            peer_rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "task": task,
                    "task_score_delta": peer_deltas[task],
                    "displacement_json": json.dumps(
                        displacement, sort_keys=True
                    ),
                }
            )

    with (output_dir / "new_arms_per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    with (output_dir / "peer_displacement_per_task.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(peer_rows[0]) if peer_rows else []
        )
        if peer_rows:
            writer.writeheader()
            writer.writerows(peer_rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    aggregate = {}
    numeric = (
        "target_accuracy",
        "score_recovery_fraction",
        "validation_kl_t2",
        "validation_kl_recovery_fraction",
        "validation_prediction_agreement",
        "peer_mean_delta",
        "worst_peer_delta",
        "writable_parameter_count",
        "wall_seconds",
        "cuda_peak_allocated_bytes",
    )
    for arm, arm_rows in sorted(grouped.items()):
        aggregate[arm] = {
            metric: mean_std([row[metric] for row in arm_rows])
            for metric in numeric
        }
        aggregate[arm]["seeds"] = sorted(row["seed"] for row in arm_rows)

    existing_points = {
        arm: {
            str(seed): existing["per_seed"][str(seed)]["points"][arm]
            for seed in SEEDS
        }
        for arm in (
            "no_maintenance",
            "private_kd",
            "private_label",
            "matched_shared_kd",
        )
    }
    payload = {
        "status": "partial" if missing else "complete",
        "expected_cells": len(expected),
        "completed_cells": len(cells),
        "missing_cells": missing,
        "new_arms": aggregate,
        "existing_locked_points": existing_points,
        "strict_write_location_comparison": (
            "private_derpp_objective versus same_parent_derpp_full"
        ),
        "claim_limits": [
            "same_parent_derpp_full is a controlled DER++-objective branch, not an official DER++ reproduction",
            "private_derpp_objective is a private-only supervision/timing control",
            "private_kd_ce versus private_derpp_objective changes more than one factor"
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
