#!/usr/bin/env python3
"""Aggregate the two-seed frozen-shared causal comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = (
    "ordinary_noop",
    "ordinary_private_kd",
    "frozen_noop",
    "frozen_private_kd",
)
SEEDS = (42, 43)


def _rankdata(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def spearman(values_a, values_b):
    a = _rankdata(values_a)
    b = _rankdata(values_b)
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _endpoint(summary):
    step = str(max(int(key) for key in summary["interference"]))
    return summary["interference"][step]


def _arm_integrity(summary):
    arm = summary["arm"]
    integrity = summary["integrity"]
    audit = summary["maintenance"]["isolation_audit"]
    is_frozen = arm.startswith("frozen_")
    is_private = arm.endswith("private_kd")
    return bool(
        summary.get("status") == "completed"
        and integrity["same_seed_parent"]
        and integrity["main_stream_hash_match"]
        and integrity["peer_private_unchanged"]
        and audit["optimizer_membership_exact"]
        and audit["forbidden_parameter_max_abs_delta"] == 0.0
        and audit["rte_probe_max_abs_logit_delta"] == 0.0
        and (integrity["frozen_shared_tensor_count"] > 0) == is_frozen
        and integrity["shared_substrate_unchanged"] == is_frozen
        and (not is_private or audit["selected_parameter_count"] == 1_048_576)
        # Ordinary PFM must update private memory. Under frozen shared
        # coordinates the teacher and student may already match exactly, so a
        # zero private update is a valid causal-collapse signature.
        and (not is_private or is_frozen or integrity["qnli_private_changed"])
        and (is_private or not integrity["qnli_private_changed"])
    )


def seed_verdict(summaries):
    integrity_by_arm = {arm: _arm_integrity(payload) for arm, payload in summaries.items()}
    references = {payload["reference_logits_sha256"] for payload in summaries.values()}
    streams = {payload["integrity"]["main_stream_hash"] for payload in summaries.values()}
    parents = {payload["integrity"]["source_run_dir"] for payload in summaries.values()}
    ordinary_shared_match = (
        summaries["ordinary_noop"]["integrity"]["shared_substrate_hash_after"]
        == summaries["ordinary_private_kd"]["integrity"]["shared_substrate_hash_after"]
    )
    frozen_shared_match = (
        summaries["frozen_noop"]["integrity"]["shared_substrate_hash_after"]
        == summaries["frozen_private_kd"]["integrity"]["shared_substrate_hash_after"]
    )
    pair_integrity = bool(
        all(integrity_by_arm.values())
        and len(references) == 1
        and len(streams) == 1
        and len(parents) == 1
        and ordinary_shared_match
        and frozen_shared_match
    )

    endpoints = {arm: _endpoint(payload) for arm, payload in summaries.items()}
    ordinary_gain = (
        endpoints["ordinary_private_kd"]["active_accuracy"]
        - endpoints["ordinary_noop"]["active_accuracy"]
    )
    frozen_gain = (
        endpoints["frozen_private_kd"]["active_accuracy"]
        - endpoints["frozen_noop"]["active_accuracy"]
    )
    collapse_ratio = abs(frozen_gain) / ordinary_gain if ordinary_gain > 1e-12 else float("inf")

    ordinary_drift = max(
        0.0,
        float(endpoints["ordinary_noop"]["function_drift"]["uncompensated"]["margin_rmse"]),
    )
    frozen_drift = max(
        0.0,
        float(endpoints["frozen_noop"]["function_drift"]["uncompensated"]["margin_rmse"]),
    )
    drift_ratio = frozen_drift / ordinary_drift if ordinary_drift > 1e-12 else float("inf")

    checkpoint_steps = sorted(int(key) for key in summaries["ordinary_noop"]["interference"])
    drift_dose = []
    kl_recovery = []
    for step in checkpoint_steps:
        key = str(step)
        noop_point = summaries["ordinary_noop"]["interference"][key]
        pfm_point = summaries["ordinary_private_kd"]["interference"][key]
        drift_dose.append(float(
            noop_point["function_drift"]["uncompensated"]["margin_rmse"]
        ))
        kl_recovery.append(float(
            noop_point["function_drift"]["active"]["mean_kl"]
            - pfm_point["function_drift"]["active"]["mean_kl"]
        ))
    dose_spearman = spearman(drift_dose, kl_recovery)

    gates = {
        "integrity": pair_integrity,
        "ordinary_gain_at_least_0p05": ordinary_gain >= 0.05,
        "frozen_absolute_gain_at_most_0p01": abs(frozen_gain) <= 0.01,
        "frozen_to_ordinary_gain_ratio_at_most_0p25": collapse_ratio <= 0.25,
        "frozen_to_ordinary_drift_ratio_at_most_0p10": drift_ratio <= 0.10,
        "drift_to_kl_recovery_spearman_at_least_0p60": dose_spearman >= 0.60,
        "endpoint_kl_recovery_positive": kl_recovery[-1] > 0.0,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "diagnostics": {
            "ordinary_gain": ordinary_gain,
            "frozen_gain": frozen_gain,
            "collapse_ratio": collapse_ratio,
            "ordinary_uncompensated_margin_rmse": ordinary_drift,
            "frozen_uncompensated_margin_rmse": frozen_drift,
            "frozen_to_ordinary_drift_ratio": drift_ratio,
            "checkpoint_steps": checkpoint_steps,
            "drift_dose": drift_dose,
            "kl_recovery": kl_recovery,
            "drift_to_kl_recovery_spearman": dose_spearman,
            "integrity_by_arm": integrity_by_arm,
            "reference_hash_match": len(references) == 1,
            "stream_hash_match": len(streams) == 1,
            "source_parent_match": len(parents) == 1,
            "ordinary_shared_trajectory_match": ordinary_shared_match,
            "frozen_shared_trajectory_match": frozen_shared_match,
        },
        "endpoints": {
            arm: {
                "qnli": float(point["active_accuracy"]),
                "qnli_knockout": float(point["private_knockout_accuracy"]),
                "active_kl": float(point["function_drift"]["active"]["mean_kl"]),
                "uncompensated_kl": float(point["function_drift"]["uncompensated"]["mean_kl"]),
                "peer_average": float(summaries[arm]["non_qnli_final"]["paper_average"]),
            }
            for arm, point in endpoints.items()
        },
    }


def aggregate(seed_dirs):
    per_seed = {}
    missing = []
    for seed in SEEDS:
        summaries = {}
        for arm in ARMS:
            path = seed_dirs[seed] / arm / "summary.json"
            if not path.is_file():
                missing.append(str(path))
            else:
                summaries[arm] = json.loads(path.read_text())
        if len(summaries) == len(ARMS):
            per_seed[str(seed)] = seed_verdict(summaries)
    complete = not missing
    passed = complete and all(per_seed[str(seed)]["passed"] for seed in SEEDS)
    return {
        "experiment": "frozen_shared_moving_coordinate_falsification",
        "status": "complete" if complete else "pending",
        "passed": passed,
        "decision": (
            "authorize_p2b_teacher_interference_jacobian_tests"
            if passed
            else "stop_moving_coordinate_claim"
            if complete
            else "wait_for_artifacts"
        ),
        "per_seed": per_seed,
        "missing_artifacts": missing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed42_dir", type=Path, required=True)
    parser.add_argument("--seed43_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate({42: args.seed42_dir, 43: args.seed43_dir})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
