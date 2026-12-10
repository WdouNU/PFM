#!/usr/bin/env python3
"""Aggregate the matched QNLI PFM parameter-set experiment."""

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

from tools.aggregate_qnli_locality_controls import (  # noqa: E402
    CLASSIFICATION_PEERS,
    PEERS,
    classification_displacement,
    mean_std,
    regression_displacement,
)


SEEDS = (42, 43, 44)
REFERENCE_ARM = "private_kd_ce"
NEW_ARMS = ("all_peft_kd_ce",)
ARMS = (REFERENCE_ARM, *NEW_ARMS)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    if payload.get("status") != "completed":
        raise RuntimeError(f"incomplete cell: {path}")
    return payload


def cell_path(root: Path, seed: int, arm: str) -> Path:
    return root / f"formal_seed{seed}_{arm}" / "summary.json"


def load_tensor_artifact(summary_path: Path, name: str) -> dict:
    path = summary_path.parent / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def identity(summary: dict) -> dict:
    integrity = summary["integrity"]
    anchor = integrity["anchor_manifest"]
    return {
        "source_run_dir": integrity["source_run_dir"],
        "post_initial_training_parity": integrity["post_initial_training_parity_abs_diff"],
        "main_stream_sha256": integrity["main_stream_hash"],
        "anchor_indices_sha256": anchor["indices_sha256"],
        "teacher_logits_sha256": anchor["teacher_logits_sha256"],
        "maintenance_rows_sha256": summary["maintenance"][
            "row_exposure_indices_sha256"
        ],
        "maintenance_events": summary["maintenance"]["events"],
        "maintenance_updates": summary["maintenance"]["updates"],
        "maintenance_rows": summary["resource_accounting"]["maintenance_rows"],
        "maintenance_backward_calls": summary["resource_accounting"][
            "maintenance_backward_calls"
        ],
    }


def validate_cell(path: Path, summary: dict, arm: str) -> None:
    if summary.get("study") != "same_parent_derpp_controls":
        raise RuntimeError(f"study mismatch: {path}")
    if summary.get("arm") != arm:
        raise RuntimeError(f"arm mismatch: {path}")
    integrity = summary["integrity"]
    if not integrity["same_seed_parent"]:
        raise RuntimeError(f"same-parent failure: {path}")
    if not integrity["main_stream_hash_match"]:
        raise RuntimeError(f"main-stream mismatch: {path}")
    if integrity["paired_noop_endpoint_parity_abs_diff"] > 1e-12:
        raise RuntimeError(f"paired no-maintenance parity failure: {path}")
    if arm in NEW_ARMS:
        audits = summary["maintenance"]["isolation_audits"]
        if not audits:
            raise RuntimeError(f"missing maintenance audits: {path}")
        if any(item.get("objective_arm") != "private_kd_ce" for item in audits):
            raise RuntimeError(f"objective drift: {path}")
        if any(item.get("parameter_set_arm") != arm for item in audits):
            raise RuntimeError(f"updated-parameter-set check failed: {path}")
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    parser.add_argument("--reference_root", required=True)
    parser.add_argument("--existing_controls", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    batch_root = Path(args.batch_root)
    reference_root = Path(args.reference_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_path = Path(args.existing_controls)
    if not existing_path.is_file():
        raise FileNotFoundError(existing_path)
    existing = json.loads(existing_path.read_text())

    cells = {}
    identities = {}
    for seed in SEEDS:
        for arm in ARMS:
            root = reference_root if arm == REFERENCE_ARM else batch_root
            path = cell_path(root, seed, arm)
            summary = load_json(path)
            validate_cell(path, summary, arm)
            cells[(seed, arm)] = (path, summary)
            identities[(seed, arm)] = identity(summary)

        reference_identity = identities[(seed, REFERENCE_ARM)]
        for arm in NEW_ARMS:
            observed = identities[(seed, arm)]
            mismatches = {
                key: (reference_identity[key], observed[key])
                for key in reference_identity
                if reference_identity[key] != observed[key]
            }
            if mismatches:
                raise RuntimeError(
                    f"matched-protocol identity failure seed={seed} "
                    f"arm={arm}: {mismatches}"
                )

    rows = []
    peer_rows = []
    for (seed, arm), (path, summary) in sorted(cells.items()):
        validation = summary["function_fidelity"]["metrics"]["validation"]
        noop_validation = summary["function_fidelity"][
            "paired_noop_metrics"
        ]["validation"]
        initial_accuracy = float(summary["initial"]["active_accuracy"])
        noop_accuracy = float(noop_validation["accuracy"])
        target_accuracy = float(validation["accuracy"])
        denominator = initial_accuracy - noop_accuracy
        recovery = (
            (target_accuracy - noop_accuracy) / denominator
            if abs(denominator) > 1e-12
            else float("nan")
        )
        peer_scores = summary["non_qnli_final"]["paper_scores"]
        noop_scores = existing["per_seed"][str(seed)]["points"][
            "no_maintenance"
        ]["peer_scores"]
        peer_deltas = {
            task: float(peer_scores[task]) - float(noop_scores[task])
            for task in PEERS
        }
        candidate = load_tensor_artifact(path, "candidate_peer_logits.pt")
        private_path = cells[(seed, REFERENCE_ARM)][0]
        private_reference = load_tensor_artifact(
            private_path, "candidate_peer_logits.pt"
        )
        scope_reference_endpoint_max_abs_logit_delta = 0.0
        for task in PEERS:
            if not torch.equal(
                candidate[task]["labels"],
                private_reference[task]["labels"],
            ):
                raise RuntimeError(f"peer row mismatch: {seed} {arm} {task}")
            scope_reference_endpoint_max_abs_logit_delta = max(
                scope_reference_endpoint_max_abs_logit_delta,
                float(
                    (
                        candidate[task]["logits"]
                        - private_reference[task]["logits"]
                    )
                    .abs()
                    .max()
                ),
            )
        resources = summary["resource_accounting"]
        row = {
            "seed": seed,
            "arm": arm,
            "initial_accuracy": initial_accuracy,
            "no_maintenance_accuracy": noop_accuracy,
            "target_accuracy": target_accuracy,
            "score_recovery_fraction": recovery,
            "validation_kl_t2": float(
                validation["initial_training_to_arm_kl_t2"]
            ),
            "validation_prediction_agreement": float(
                validation["prediction_agreement"]
            ),
            "peer_mean_delta": float(np.mean(list(peer_deltas.values()))),
            "worst_peer_delta": float(min(peer_deltas.values())),
            "maintenance_peer_probe_max_abs_logit_delta": summary[
                "maintenance"
            ]["peer_probe_max_abs_logit_delta"],
            "scope_reference_endpoint_max_abs_logit_delta": (
                scope_reference_endpoint_max_abs_logit_delta
            ),
            "optimizer_parameter_count": int(
                resources["maintenance_trainable_parameter_count"]
            ),
            "effective_writable_parameter_count": int(
                resources.get(
                    "maintenance_effective_parameter_count",
                    resources["maintenance_trainable_parameter_count"],
                )
            ),
            "maintenance_rows": int(resources["maintenance_rows"]),
            "maintenance_backward_calls": int(
                resources["maintenance_backward_calls"]
            ),
            "wall_seconds": float(resources["wall_seconds_overwrite_and_eval"]),
            "cuda_peak_allocated_bytes": int(
                resources["cuda_peak_allocated_bytes"]
            ),
            "maintenance_rows_sha256": summary["maintenance"][
                "row_exposure_indices_sha256"
            ],
            "source_summary": str(path),
        }
        rows.append(row)

        for task in PEERS:
            candidate_logits = candidate[task]["logits"].numpy()
            reference_logits = private_reference[task]["logits"].numpy()
            displacement = (
                classification_displacement(reference_logits, candidate_logits)
                if task in CLASSIFICATION_PEERS
                else regression_displacement(reference_logits, candidate_logits)
            )
            peer_rows.append({
                "seed": seed,
                "arm": arm,
                "task": task,
                "task_score_delta": peer_deltas[task],
                "reference_arm": REFERENCE_ARM,
                "displacement_json": json.dumps(
                    displacement, sort_keys=True
                ),
            })

    with (output_dir / "per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "peer_displacement.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(peer_rows[0]))
        writer.writeheader()
        writer.writerows(peer_rows)

    grouped = defaultdict(list)
    by_key = {}
    for row in rows:
        grouped[row["arm"]].append(row)
        by_key[(row["seed"], row["arm"])] = row
    numeric = (
        "target_accuracy",
        "score_recovery_fraction",
        "validation_kl_t2",
        "validation_prediction_agreement",
        "peer_mean_delta",
        "worst_peer_delta",
        "optimizer_parameter_count",
        "effective_writable_parameter_count",
        "wall_seconds",
        "cuda_peak_allocated_bytes",
    )
    aggregate = {
        arm: {
            **{
                metric: mean_std([row[metric] for row in grouped[arm]])
                for metric in numeric
            },
            "seeds": [42, 43, 44],
        }
        for arm in ARMS
    }
    paired = {}
    for arm in NEW_ARMS:
        paired[arm] = {
            metric: {
                "per_seed": {
                    str(seed): (
                        by_key[(seed, arm)][metric]
                        - by_key[(seed, REFERENCE_ARM)][metric]
                    )
                    for seed in SEEDS
                }
            }
            for metric in (
                "target_accuracy",
                "validation_kl_t2",
                "validation_prediction_agreement",
                "peer_mean_delta",
                "worst_peer_delta",
            )
        }
        for metric in paired[arm]:
            values = list(paired[arm][metric]["per_seed"].values())
            paired[arm][metric]["summary"] = mean_std(values)

    payload = {
        "status": "complete",
        "experiment": "qnli_pfm_parameter_set",
        "seeds": list(SEEDS),
        "arms": aggregate,
        "paired_differences_from_private": paired,
        "identity_audit": {
            f"seed{seed}_{arm}": identities[(seed, arm)]
            for seed in SEEDS
            for arm in ARMS
        },
        "peer_displacement_reference": {
            "arm": REFERENCE_ARM,
            "artifact": "candidate_peer_logits.pt",
            "reason": (
                "The updated-parameter question requires direct comparison with "
                "the validated private branch under the same parent and "
                "subsequent-task stream. The legacy paired-no_maintenance peer artifact "
                "has a known lineage mismatch and is not used for row-level "
                "displacement."
            ),
        },
        "allowed_claim": (
            "Same-parent, same-objective updated-parameter-set comparison for "
            "post-step PFM-KD+label."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
