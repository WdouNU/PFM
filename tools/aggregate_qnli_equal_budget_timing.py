#!/usr/bin/env python3
"""Aggregate the locked equal-budget QNLI PFM timing study."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


SEEDS = (42, 43, 44)
POINTS = (
    "timing_e1_u32",
    "timing_e4_u8",
    "timing_e8_u4",
    "timing_e32_u1",
)
CHECKPOINTS = (256, 512, 1024, 2048)
EXPECTED_EVENTS = {
    "timing_e1_u32": 1,
    "timing_e4_u8": 4,
    "timing_e8_u4": 8,
    "timing_e32_u1": 32,
}
EXPECTED_UPDATES = 32
EXPECTED_ROWS = 1024
EXPECTED_CALLS = 128


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def describe(values: list[float]) -> dict:
    return {
        "mean": float(statistics.fmean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def accuracy_at(summary: dict, step: int) -> float:
    return float(summary["interference"][str(step)]["active_accuracy"])


def retention_auc(initial: float, scores: dict[int, float]) -> float:
    x = (0, *CHECKPOINTS)
    y = (initial, *(scores[step] for step in CHECKPOINTS))
    area = sum(
        (x[index] - x[index - 1]) * (y[index] + y[index - 1]) / 2.0
        for index in range(1, len(x))
    )
    return float(area / CHECKPOINTS[-1])


def check_summary(summary: dict, seed: int, point: str) -> None:
    if summary.get("status") != "completed":
        raise ValueError(f"{seed}/{point}: status is not completed")
    if summary.get("smoke") is not False:
        raise ValueError(f"{seed}/{point}: formal cell marked as smoke")
    if int(summary.get("seed")) != seed:
        raise ValueError(f"{seed}/{point}: seed mismatch")
    if summary.get("arm") != "private_kd":
        raise ValueError(f"{seed}/{point}: wrong arm")
    if summary.get("operating_point") != point:
        raise ValueError(f"{seed}/{point}: operating-point mismatch")

    integrity = summary["integrity"]
    required_true = (
        "same_seed_parent",
        "loaded_acquired_parent_for_operating_point",
        "main_stream_hash_match",
        "task_residual_all_modules_auditable",
        "task_residual_all_modules_match",
        "maintenance_all_event_optimizer_membership_exact",
        "maintenance_all_event_gradient_ownership_exact",
    )
    failed = [key for key in required_true if integrity.get(key) is not True]
    if failed:
        raise ValueError(f"{seed}/{point}: failed integrity flags {failed}")
    if float(integrity["post_initial_training_parity_abs_diff"]) > 1e-12:
        raise ValueError(f"{seed}/{point}: parent parity failed")
    if float(integrity["maintenance_forbidden_parameter_max_abs_delta"]) != 0.0:
        raise ValueError(f"{seed}/{point}: forbidden parameter changed")
    if float(integrity["maintenance_peer_probe_max_abs_logit_delta"]) != 0.0:
        raise ValueError(f"{seed}/{point}: peer output changed during maintenance")

    maintenance = summary["maintenance"]
    resources = summary["resource_accounting"]
    if int(maintenance["events"]) != EXPECTED_EVENTS[point]:
        raise ValueError(f"{seed}/{point}: wrong event count")
    if int(maintenance["updates"]) != EXPECTED_UPDATES:
        raise ValueError(f"{seed}/{point}: wrong update count")
    if int(resources["maintenance_rows"]) != EXPECTED_ROWS:
        raise ValueError(f"{seed}/{point}: wrong example presentation count")
    if int(resources["maintenance_forward_calls"]) != EXPECTED_CALLS:
        raise ValueError(f"{seed}/{point}: wrong maintenance forward calls")
    if int(resources["maintenance_backward_calls"]) != EXPECTED_CALLS:
        raise ValueError(f"{seed}/{point}: wrong maintenance backward calls")
    if tuple(sorted(int(step) for step in summary["interference"])) != CHECKPOINTS:
        raise ValueError(f"{seed}/{point}: wrong evaluation checkpoints")


def aggregate(batch: Path) -> tuple[dict, list[dict]]:
    rows = []
    raw: dict[tuple[int, str], dict] = {}
    baseline_by_seed = {}

    for seed in SEEDS:
        point_summaries = {}
        for point in POINTS:
            path = batch / "cells" / f"formal_seed{seed}_{point}" / "summary.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            summary = read_json(path)
            check_summary(summary, seed, point)
            point_summaries[point] = summary
            raw[(seed, point)] = summary

        reference = point_summaries[POINTS[0]]
        source_dir = Path(reference["integrity"]["source_run_dir"])
        source = read_json(source_dir / "retention_results.json")
        if int(source["seed"]) != seed:
            raise ValueError(f"seed {seed}: source identity mismatch")
        initial = float(source["post_initial_training"]["active_accuracy"])
        no_maintenance = {
            step: float(source["interference"][str(step)]["active_accuracy"])
            for step in CHECKPOINTS
        }
        no_maintenance_auc = retention_auc(initial, no_maintenance)
        baseline_by_seed[seed] = {
            "initial": initial,
            "no_maintenance": no_maintenance,
            "retention_auc": no_maintenance_auc,
        }

        anchor_identities = {
            (
                item["integrity"]["anchor_manifest"]["indices_sha256"],
                item["integrity"]["anchor_manifest"]["teacher_logits_sha256"],
            )
            for item in point_summaries.values()
        }
        row_order_hashes = {
            item["integrity"]["maintenance_row_order_sha256"]
            for item in point_summaries.values()
        }
        stream_hashes = {
            item["integrity"]["main_stream_hash"]
            for item in point_summaries.values()
        }
        non_target_trajectories = {
            json.dumps(
                item["integrity"][
                    "non_target_trainable_state_sha256_by_step"
                ],
                sort_keys=True,
            )
            for item in point_summaries.values()
        }
        initial_scores = {
            float(item["initial"]["active_accuracy"])
            for item in point_summaries.values()
        }
        source_dirs = {
            item["integrity"]["source_run_dir"]
            for item in point_summaries.values()
        }
        paired_checks = {
            "anchor_identity": len(anchor_identities) == 1,
            "maintenance_row_order": len(row_order_hashes) == 1,
            "main_stream": len(stream_hashes) == 1,
            "non_target_trainable_trajectory": len(non_target_trajectories) == 1,
            "initial_score": len(initial_scores) == 1,
            "source_run": len(source_dirs) == 1,
        }
        if not all(paired_checks.values()):
            raise ValueError(f"seed {seed}: paired identity failure {paired_checks}")

        for point, summary in point_summaries.items():
            scores = {
                step: accuracy_at(summary, step)
                for step in CHECKPOINTS
            }
            endpoint = scores[CHECKPOINTS[-1]]
            drop = initial - no_maintenance[CHECKPOINTS[-1]]
            endpoint_recovery = (
                (endpoint - no_maintenance[CHECKPOINTS[-1]]) / drop
                if drop != 0.0
                else float("nan")
            )
            auc = retention_auc(initial, scores)
            auc_headroom = initial - no_maintenance_auc
            auc_recovery = (
                (auc - no_maintenance_auc) / auc_headroom
                if auc_headroom != 0.0
                else float("nan")
            )
            resources = summary["resource_accounting"]
            row = {
                "seed": seed,
                "point": point,
                "events": EXPECTED_EVENTS[point],
                "updates_per_event": EXPECTED_UPDATES // EXPECTED_EVENTS[point],
                "initial_accuracy": initial,
                "no_maintenance_final_accuracy": no_maintenance[
                    CHECKPOINTS[-1]
                ],
                "final_accuracy": endpoint,
                "endpoint_recovery_fraction": endpoint_recovery,
                "retention_auc": auc,
                "no_maintenance_retention_auc": no_maintenance_auc,
                "auc_recovery_fraction": auc_recovery,
                "maintenance_wall_seconds": float(
                    resources["maintenance_wall_seconds"]
                ),
                "maintenance_cuda_milliseconds": float(
                    resources["maintenance_cuda_milliseconds"]
                ),
                "wall_seconds_end_to_end": float(
                    resources["wall_seconds_end_to_end"]
                ),
                "cuda_peak_allocated_bytes": int(
                    resources["cuda_peak_allocated_bytes"]
                ),
            }
            for step in CHECKPOINTS:
                row[f"accuracy_step_{step}"] = scores[step]
                row[f"no_maintenance_accuracy_step_{step}"] = no_maintenance[
                    step
                ]
            rows.append(row)

    payload = {
        "experiment": "qnli_pfm_equal_budget_timing",
        "status": "complete",
        "seeds": list(SEEDS),
        "points": {},
        "fixed_budget": {
            "maintenance_optimizer_updates": EXPECTED_UPDATES,
            "maintenance_example_presentations": EXPECTED_ROWS,
            "maintenance_forward_calls": EXPECTED_CALLS,
            "maintenance_backward_calls": EXPECTED_CALLS,
        },
        "paired_identity_checks_passed_all_seeds": True,
        "baseline_by_seed": {
            str(seed): baseline_by_seed[seed] for seed in SEEDS
        },
        "claim_scope": (
            "Three-seed, four-schedule QNLI comparison with fixed total "
            "private PFM-KD updates and example presentations; the study does not "
            "select an optimal schedule outside these locked points."
        ),
    }
    metric_keys = (
        "final_accuracy",
        "endpoint_recovery_fraction",
        "retention_auc",
        "auc_recovery_fraction",
        "maintenance_wall_seconds",
        "maintenance_cuda_milliseconds",
        "wall_seconds_end_to_end",
        "cuda_peak_allocated_bytes",
        *(f"accuracy_step_{step}" for step in CHECKPOINTS),
    )
    for point in POINTS:
        point_rows = [row for row in rows if row["point"] == point]
        payload["points"][point] = {
            "events": EXPECTED_EVENTS[point],
            "updates_per_event": EXPECTED_UPDATES // EXPECTED_EVENTS[point],
            **{
                key: describe([float(row[key]) for row in point_rows])
                for key in metric_keys
            },
        }
    return payload, rows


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
