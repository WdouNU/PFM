#!/usr/bin/env python3
"""Aggregate the same-parent QNLI DER parameter-set experiment."""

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
ARMS = ("private_der", "all_peft_der")
REFERENCE_ARM = "private_der"


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    if payload.get("status") != "completed" or payload.get("smoke"):
        raise RuntimeError(f"incomplete formal cell: {path}")
    return payload


def cell_path(root: Path, seed: int, arm: str) -> Path:
    return root / f"formal_seed{seed}_{arm}" / "summary.json"


def tensor_artifact(summary_path: Path, name: str) -> dict:
    path = summary_path.parent / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def identity(summary: dict) -> dict:
    integrity = summary["integrity"]
    anchor = integrity["anchor_manifest"]
    resources = summary["resource_accounting"]
    return {
        "source_run_dir": integrity["source_run_dir"],
        "main_stream_sha256": integrity["main_stream_hash"],
        "anchor_indices_sha256": anchor["indices_sha256"],
        "teacher_logits_sha256": anchor["teacher_logits_sha256"],
        "replay_rows_sha256": summary["maintenance"][
            "row_exposure_indices_sha256"
        ],
        "events": summary["maintenance"]["events"],
        "updates": summary["maintenance"]["updates"],
        "rows": resources["maintenance_rows"],
        "backward_calls": resources["maintenance_backward_calls"],
    }


def validate(path: Path, summary: dict, seed: int, arm: str) -> None:
    if summary.get("study") != "same_parent_derpp_controls":
        raise RuntimeError(f"study mismatch: {path}")
    if summary.get("seed") != seed or summary.get("arm") != arm:
        raise RuntimeError(f"cell identity mismatch: {path}")
    integrity = summary["integrity"]
    if not integrity["same_seed_parent"] or not integrity["main_stream_hash_match"]:
        raise RuntimeError(f"parent or stream audit failed: {path}")
    if integrity["paired_noop_endpoint_parity_abs_diff"] > 1e-12:
        raise RuntimeError(f"paired-no_maintenance parity failed: {path}")
    audits = summary["maintenance"]["isolation_audits"]
    if len(audits) != 32:
        raise RuntimeError(f"expected 32 replay events: {path}")
    for audit in audits:
        if audit.get("replay_rule") != "DER":
            raise RuntimeError(f"wrong replay rule: {path}")
        if audit.get("memory_labels_used") is not False:
            raise RuntimeError(f"memory labels entered DER: {path}")
        components = audit.get("loss_components", [])
        if len(components) != 4:
            raise RuntimeError(f"wrong replay draw count: {path}")
        if {item.get("draw") for item in components} != {"logit_mse"}:
            raise RuntimeError(f"non-MSE replay component: {path}")
    if arm == "private_der":
        if summary["maintenance"][
            "online_forbidden_gradient_max_abs_delta"
        ] != 0.0:
            raise RuntimeError(f"private replay gradient escaped mask: {path}")
        # This is an online replay control, not an isolated maintenance step.
        # A private replay gradient cannot write directly to peer parameters,
        # but inserting replay into the shared optimizer trajectory may still
        # change later main-stream updates. Endpoint peer displacement is
        # therefore a measured outcome, not a validity gate.
        if summary["maintenance"]["endpoint_peer_logits_exact"] is None:
            raise RuntimeError(f"private DER endpoint audit missing: {path}")
        if summary["maintenance"][
            "endpoint_peer_logits_max_abs_delta"
        ] is None:
            raise RuntimeError(f"private DER endpoint delta missing: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    parser.add_argument("--existing_controls", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    root = Path(args.batch_root)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    existing = json.loads(Path(args.existing_controls).read_text())

    cells = {}
    identities = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = cell_path(root, seed, arm)
            summary = load_json(path)
            validate(path, summary, seed, arm)
            cells[(seed, arm)] = (path, summary)
            identities[(seed, arm)] = identity(summary)
        if identities[(seed, "private_der")] != identities[(seed, "all_peft_der")]:
            raise RuntimeError(f"paired protocol mismatch for seed {seed}")

    rows = []
    peer_rows = []
    for seed in SEEDS:
        private_path, _ = cells[(seed, REFERENCE_ARM)]
        private_candidate = tensor_artifact(
            private_path, "candidate_peer_logits.pt"
        )
        private_noop = tensor_artifact(
            private_path, "paired_noop_peer_logits.pt"
        )
        noop_scores = existing["per_seed"][str(seed)]["points"][
            "no_maintenance"
        ]["peer_scores"]
        for arm in ARMS:
            path, summary = cells[(seed, arm)]
            validation = summary["function_fidelity"]["metrics"]["validation"]
            candidate = tensor_artifact(path, "candidate_peer_logits.pt")
            paired_noop = tensor_artifact(
                path, "paired_noop_peer_logits.pt"
            )
            peer_scores = summary["non_qnli_final"]["paper_scores"]
            deltas = {
                task: float(peer_scores[task]) - float(noop_scores[task])
                for task in PEERS
            }
            max_logit_delta = 0.0
            for task in PEERS:
                if not torch.equal(
                    candidate[task]["labels"],
                    private_candidate[task]["labels"],
                ):
                    raise RuntimeError(
                        f"peer row mismatch: seed={seed} arm={arm} task={task}"
                    )
                if not torch.equal(
                    paired_noop[task]["labels"],
                    private_noop[task]["labels"],
                ):
                    raise RuntimeError(
                        "paired-no_maintenance peer row mismatch: "
                        f"seed={seed} arm={arm} task={task}"
                    )
                if not torch.equal(
                    paired_noop[task]["logits"],
                    private_noop[task]["logits"],
                ):
                    raise RuntimeError(
                        "paired-no_maintenance peer logits differ across arms: "
                        f"seed={seed} arm={arm} task={task}"
                    )
                max_logit_delta = max(
                    max_logit_delta,
                    float(
                        (
                            candidate[task]["logits"]
                            - paired_noop[task]["logits"]
                        ).abs().max()
                    ),
                )
                before = paired_noop[task]["logits"].numpy()
                after = candidate[task]["logits"].numpy()
                displacement = (
                    classification_displacement(before, after)
                    if task in CLASSIFICATION_PEERS
                    else regression_displacement(before, after)
                )
                peer_rows.append({
                    "seed": seed,
                    "arm": arm,
                    "task": task,
                    "task_score_delta": deltas[task],
                    "paired_noop_displacement_json": json.dumps(
                        displacement, sort_keys=True
                    ),
                })

            resources = summary["resource_accounting"]
            rows.append({
                "seed": seed,
                "arm": arm,
                "target_accuracy": float(validation["accuracy"]),
                "validation_kl_t2": float(
                    validation["initial_training_to_arm_kl_t2"]
                ),
                "validation_prediction_agreement": float(
                    validation["prediction_agreement"]
                ),
                "peer_mean_delta": float(np.mean(list(deltas.values()))),
                "worst_peer_delta": float(min(deltas.values())),
                "endpoint_peer_max_abs_logit_delta_vs_noop": max_logit_delta,
                "endpoint_peer_logits_exact": bool(
                    summary["maintenance"]["endpoint_peer_logits_exact"]
                ),
                "direct_replay_gradient_ownership_exact": bool(
                    arm != "private_der"
                    or summary["maintenance"][
                        "online_forbidden_gradient_max_abs_delta"
                    ] == 0.0
                ),
                "replay_parameter_count": int(
                    resources["maintenance_trainable_parameter_count"]
                ),
                "replay_rows": int(resources["maintenance_rows"]),
                "replay_backward_calls": int(
                    resources["maintenance_backward_calls"]
                ),
                "wall_seconds": float(
                    resources["wall_seconds_overwrite_and_eval"]
                ),
                "cuda_peak_allocated_bytes": int(
                    resources["cuda_peak_allocated_bytes"]
                ),
                "replay_rows_sha256": summary["maintenance"][
                    "row_exposure_indices_sha256"
                ],
                "source_summary": str(path),
            })

    with (output / "per_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "peer_displacement.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(peer_rows[0]))
        writer.writeheader()
        writer.writerows(peer_rows)

    grouped = defaultdict(list)
    by_key = {}
    for row in rows:
        grouped[row["arm"]].append(row)
        by_key[(row["seed"], row["arm"])] = row
    metrics = (
        "target_accuracy",
        "validation_kl_t2",
        "validation_prediction_agreement",
        "peer_mean_delta",
        "worst_peer_delta",
        "endpoint_peer_max_abs_logit_delta_vs_noop",
        "replay_parameter_count",
        "wall_seconds",
        "cuda_peak_allocated_bytes",
    )
    arms = {
        arm: {
            **{
                metric: mean_std([row[metric] for row in grouped[arm]])
                for metric in metrics
            },
            "seeds": list(SEEDS),
        }
        for arm in ARMS
    }
    paired = {}
    for metric in (
        "target_accuracy",
        "validation_kl_t2",
        "validation_prediction_agreement",
        "peer_mean_delta",
        "worst_peer_delta",
    ):
        values = {
            str(seed): (
                by_key[(seed, "all_peft_der")][metric]
                - by_key[(seed, "private_der")][metric]
            )
            for seed in SEEDS
        }
        paired[metric] = {
            "per_seed": values,
            "summary": mean_std(list(values.values())),
        }

    result = {
        "status": "complete",
        "experiment": "qnli_der_parameter_set",
        "seeds": list(SEEDS),
        "arms": arms,
        "all_peft_minus_private": paired,
        "identity_audit": {
            f"seed{seed}_{arm}": identities[(seed, arm)]
            for seed in SEEDS
            for arm in ARMS
        },
        "baseline_identity": (
            "Clean-room QNLI language-PEFT implementation of DER: online "
            "stored-raw-logit MSE replay with no replay-memory label CE."
        ),
        "allowed_claim": (
            "Same-parent, same-stream, same-memory comparison of private "
            "versus all-PEFT updated parameter set under the locked DER rule."
        ),
        "interpretation_boundary": (
            "The private mask proves direct replay-gradient ownership. Because "
            "DER is inserted into the online main-optimizer trajectory, exact "
            "peer-output invariance is measured rather than assumed."
        ),
        "blocked_claim": (
            "Official DER reproduction, universal DER behavior, or an exact "
            "maintenance-step locality guarantee for online replay."
        )
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True)
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
