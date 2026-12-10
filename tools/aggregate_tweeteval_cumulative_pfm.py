#!/usr/bin/env python3
"""Aggregate audited cumulative TweetEval PFM runs across fixed seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


SEEDS = (42, 43, 44)
ARMS = ("no_maintenance", "cumulative_pfm_kd")
METRICS = (
    "final_average_task_performance",
    "average_forgetting",
    "average_normalized_retention",
    "backward_transfer",
)
PAIRED_METRICS = METRICS
REQUIRED_GATES = (
    "shared_trajectory_exact",
    "maintenance_locality_exact",
    "complete_no_maintenance_matrix",
    "complete_cumulative_pfm_matrix",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summary(values: list[float]) -> dict:
    return {
        "mean": float(statistics.fmean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def mean_fidelity(arm: dict, key: str) -> float:
    values = [
        float(task_metrics[key])
        for task_metrics in arm["final_fidelity_by_task"].values()
    ]
    if not values:
        raise ValueError("final_fidelity_by_task is empty")
    return float(statistics.fmean(values))


def aggregate(batch: Path) -> tuple[dict, list[dict]]:
    per_seed = []
    runner_hashes = set()
    task_orders = set()
    raw = {}

    for seed in SEEDS:
        seed_dir = batch / f"seed{seed}"
        paired_path = seed_dir / "paired_summary.json"
        audit_path = seed_dir / "runtime_audit.json"
        if not paired_path.is_file() or not audit_path.is_file():
            raise FileNotFoundError(f"incomplete seed {seed}: {seed_dir}")
        paired = read_json(paired_path)
        audit = read_json(audit_path)
        if paired.get("status") != "completed_formal":
            raise ValueError(f"seed {seed} is not formal: {paired.get('status')}")
        if paired.get("claim_scope") != "single_seed_formal":
            raise ValueError(f"seed {seed} has wrong claim scope")
        if int(paired.get("seed")) != seed:
            raise ValueError(f"seed identity mismatch for {seed}")
        if not paired.get("scientific_interpretation_authorized"):
            raise ValueError(f"seed {seed} failed scientific interpretation gate")
        if audit.get("status") != "passed" or audit.get("smoke") is not False:
            raise ValueError(f"seed {seed} runtime audit is not formal/pass")
        gates = audit.get("runtime_gates", {})
        if not all(gates.get(name) is True for name in REQUIRED_GATES):
            raise ValueError(f"seed {seed} failed runtime gates: {gates}")

        runner_hashes.add(str(paired["runner_sha256"]))
        task_orders.add(tuple(paired["task_order"]))
        raw[seed] = paired

        row = {"seed": seed}
        for arm_name in ARMS:
            arm = paired["arms"][arm_name]
            for metric in METRICS:
                row[f"{arm_name}.{metric}"] = float(arm["metrics"][metric])
            row[f"{arm_name}.mean_teacher_kl"] = mean_fidelity(
                arm, "teacher_kl"
            )
            row[f"{arm_name}.mean_prediction_agreement"] = mean_fidelity(
                arm, "prediction_agreement"
            )
            resources = arm["resource_accounting"]
            for key in (
                "wall_seconds",
                "maintenance_wall_seconds",
                "maintenance_example_presentations_total",
                "maintenance_backward_calls",
                "anchor_rows_total",
            ):
                row[f"{arm_name}.{key}"] = float(resources[key])
        for metric in PAIRED_METRICS:
            row[f"paired.{metric}"] = float(paired["paired_deltas"][metric])
        per_seed.append(row)

    if len(runner_hashes) != 1:
        raise ValueError(f"runner hash mismatch: {runner_hashes}")
    if len(task_orders) != 1:
        raise ValueError(f"task-order mismatch: {task_orders}")

    aggregate_payload = {
        "experiment": "tweeteval_cumulative_pfm",
        "status": "complete",
        "seeds": list(SEEDS),
        "task_order": list(next(iter(task_orders))),
        "runner_sha256": next(iter(runner_hashes)),
        "runtime_gates_passed_all_seeds": True,
        "arms": {},
        "paired_deltas": {},
        "per_seed_final_by_task": {
            str(seed): {
                arm: raw[seed]["arms"][arm]["metrics"]["final_by_task"]
                for arm in ARMS
            }
            for seed in SEEDS
        },
        "claim_scope": (
            "Three-seed paired cumulative TweetEval result under the "
            "prespecified task order; not an official continual-learning "
            "benchmark protocol."
        ),
    }
    for arm in ARMS:
        aggregate_payload["arms"][arm] = {}
        keys = [
            *METRICS,
            "mean_teacher_kl",
            "mean_prediction_agreement",
            "wall_seconds",
            "maintenance_wall_seconds",
            "maintenance_example_presentations_total",
            "maintenance_backward_calls",
            "anchor_rows_total",
        ]
        for key in keys:
            aggregate_payload["arms"][arm][key] = summary(
                [row[f"{arm}.{key}"] for row in per_seed]
            )
    for metric in PAIRED_METRICS:
        aggregate_payload["paired_deltas"][metric] = summary(
            [row[f"paired.{metric}"] for row in per_seed]
        )
    return aggregate_payload, per_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()

    payload, rows = aggregate(args.batch)
    output_dir = args.batch / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "per_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
