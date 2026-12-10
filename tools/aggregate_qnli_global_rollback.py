#!/usr/bin/env python3
"""Aggregate the three formal QNLI S1-to-S0 rollback evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "values": array.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    args = parser.parse_args()
    root = Path(args.batch_root)
    payloads = []
    for seed in (42, 43, 44):
        path = root / "cells" / f"formal_seed{seed}" / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text())
        if payload.get("status") != "completed" or payload.get("smoke"):
            raise RuntimeError(f"invalid formal payload: {path}")
        if int(payload["seed"]) != seed:
            raise RuntimeError(f"seed mismatch: {path}")
        payloads.append(payload)

    target_initial = [p["target"]["initial_accuracy"] for p in payloads]
    target_endpoint = [p["target"]["post_interference_accuracy"] for p in payloads]
    target_rollback = [p["target"]["S0_rollback_accuracy"] for p in payloads]
    later_endpoint = [p["later_tasks"]["post_interference_mean"] for p in payloads]
    later_rollback = [p["later_tasks"]["S0_rollback_mean"] for p in payloads]
    target_kl_endpoint = [
        p["target"]["post_interference_fidelity"]["initial_training_to_arm_kl_t2"]
        for p in payloads
    ]
    target_kl_rollback = [
        p["target"]["S0_rollback_fidelity"]["initial_training_to_arm_kl_t2"]
        for p in payloads
    ]
    target_agreement_endpoint = [
        p["target"]["post_interference_fidelity"]["prediction_agreement"]
        for p in payloads
    ]
    target_agreement_rollback = [
        p["target"]["S0_rollback_fidelity"]["prediction_agreement"]
        for p in payloads
    ]
    result = {
        "status": "completed",
        "experiment": "qnli_s1_to_s0_rollback",
        "seeds": [42, 43, 44],
        "target": {
            "initial_accuracy": mean_std(target_initial),
            "post_interference_accuracy": mean_std(target_endpoint),
            "S0_rollback_accuracy": mean_std(target_rollback),
            "rollback_gain": mean_std(
                np.asarray(target_rollback) - np.asarray(target_endpoint)
            ),
            "post_interference_kl_t2": mean_std(target_kl_endpoint),
            "S0_rollback_kl_t2": mean_std(target_kl_rollback),
            "post_interference_agreement": mean_std(target_agreement_endpoint),
            "S0_rollback_agreement": mean_std(target_agreement_rollback),
        },
        "later_tasks": {
            "post_interference_mean": mean_std(later_endpoint),
            "S0_rollback_mean": mean_std(later_rollback),
            "rollback_mean_delta": mean_std(
                np.asarray(later_rollback) - np.asarray(later_endpoint)
            ),
            "per_seed_worst_delta": mean_std(
                [p["later_tasks"]["worst_delta"] for p in payloads]
            ),
            "per_task_score_deltas": {
                task: mean_std(
                    [p["later_tasks"]["score_deltas"][task] for p in payloads]
                )
                for task in payloads[0]["later_tasks"]["score_deltas"]
            },
        },
        "resources": {
            "S0_shared_state_bytes": int(
                payloads[0]["resources"]["S0_shared_state_bytes"]
            ),
            "S0_shared_parameter_count": int(
                payloads[0]["resources"]["S0_shared_parameter_count"]
            ),
            "evaluation_wall_seconds": mean_std(
                [p["resources"]["evaluation_wall_seconds"] for p in payloads]
            ),
        },
        "integrity": {
            "all_locked_endpoints_reproduced": all(
                p["audits"]["locked_endpoint"]["passed"] for p in payloads
            ),
            "all_ordered_labels_equal": all(
                p["audits"]["ordered_labels_equal"] for p in payloads
            ),
            "all_zero_optimizer_steps": all(
                p["audits"]["optimizer_steps"] == 0 for p in payloads
            ),
            "all_selected_exact_to_S0": all(
                p["intervention"]["selected_exact_to_S0"] for p in payloads
            ),
            "all_nonselected_exact_to_S1": all(
                p["intervention"]["nonselected_exact_to_S1"] for p in payloads
            ),
        },
    }
    aggregate_dir = root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    (aggregate_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    with (aggregate_dir / "per_seed.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "target_initial",
                "target_post_interference",
                "target_S0_rollback",
                "later_post_interference_mean",
                "later_S0_rollback_mean",
                "later_mean_delta",
                "worst_later_delta",
            ]
        )
        for payload in payloads:
            writer.writerow(
                [
                    payload["seed"],
                    payload["target"]["initial_accuracy"],
                    payload["target"]["post_interference_accuracy"],
                    payload["target"]["S0_rollback_accuracy"],
                    payload["later_tasks"]["post_interference_mean"],
                    payload["later_tasks"]["S0_rollback_mean"],
                    payload["later_tasks"]["mean_delta"],
                    payload["later_tasks"]["worst_delta"],
                ]
            )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
