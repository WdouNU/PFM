#!/usr/bin/env python3
"""Aggregate the locked three-seed QNLI O-LoRA Table 2 addendum."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Mapping


SEEDS = (42, 43, 44)
ARM = "total_param_matched"
METRICS = (
    "post_initial_training_qnli",
    "endpoint_qnli",
    "forgetting",
    "validation_kl_t2",
    "validation_prediction_agreement",
    "peer_average_absolute",
    "worst_peer_absolute",
    "wall_seconds_training",
    "cuda_peak_allocated_bytes_training",
)


def load(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def seed_row(seed: int, source: Mapping[str, object]) -> Dict[str, object]:
    run_dir = Path(str(source["run_dir"]))
    fidelity_dir = Path(str(source["fidelity_dir"]))
    summary = load(run_dir / "summary.json")
    fidelity = load(fidelity_dir / "table2_fidelity_summary.json")
    if (
        summary.get("status") != "completed"
        or int(summary.get("seed", -1)) != seed
        or summary.get("arm") != ARM
        or summary.get("optimizer_protocol") != "local_calibrated"
        or not summary.get("integrity", {}).get("all_audits_passed", False)
    ):
        raise RuntimeError(f"seed {seed} source summary failed identity/integrity gate")
    if (
        fidelity.get("status") != "completed"
        or int(fidelity.get("seed", -1)) != seed
        or fidelity.get("arm") != ARM
        or not fidelity.get("integrity", {}).get("all_audits_passed", False)
    ):
        raise RuntimeError(f"seed {seed} fidelity failed identity/integrity gate")

    validation = fidelity["validation"]
    if abs(float(validation["endpoint_accuracy"]) - float(summary["endpoint_qnli"])) > 1e-12:
        raise RuntimeError(f"seed {seed} endpoint mismatch between training and fidelity")
    peer_scores = {
        task: float(value)
        for task, value in summary["non_qnli_final"]["paper_scores"].items()
    }
    return {
        "seed": seed,
        "source_run_dir": str(run_dir),
        "fidelity_dir": str(fidelity_dir),
        "post_initial_training_qnli": float(summary["post_initial_training"]["active_accuracy"]),
        "endpoint_qnli": float(summary["endpoint_qnli"]),
        "forgetting": float(summary["forgetting"]),
        "validation_kl_t2": float(validation["initial_training_to_endpoint_kl_t2"]),
        "validation_prediction_agreement": float(validation["prediction_agreement"]),
        "peer_average_absolute": float(summary["non_qnli_final"]["paper_average"]),
        "worst_peer_absolute": float(min(peer_scores.values())),
        "peer_scores": peer_scores,
        "wall_seconds_training": float(summary["resource_accounting"]["wall_seconds"]),
        "cuda_peak_allocated_bytes_training": int(
            summary["resource_accounting"]["cuda_peak_allocated_bytes"]
        ),
        "total_deployment_parameters": int(
            summary["resource_accounting"]["total_deployment_parameters"]
        ),
        "replay_or_anchor_bytes": int(
            summary["resource_accounting"]["replay_or_anchor_bytes"]
        ),
    }


def aggregate(source_manifest: Path) -> Dict[str, object]:
    sources = load(source_manifest)
    if tuple(sorted(int(value) for value in sources)) != SEEDS:
        raise RuntimeError(f"source manifest must contain exactly seeds {SEEDS}")
    rows = {
        str(seed): seed_row(seed, sources[str(seed)])
        for seed in SEEDS
    }
    summary = {}
    for metric in METRICS:
        values = [float(rows[str(seed)][metric]) for seed in SEEDS]
        summary[metric] = {
            "mean": mean(values),
            "sample_std": stdev(values),
            "per_seed": {str(seed): rows[str(seed)][metric] for seed in SEEDS},
        }
    parameter_counts = {
        int(rows[str(seed)]["total_deployment_parameters"]) for seed in SEEDS
    }
    if len(parameter_counts) != 1:
        raise RuntimeError("O-LoRA deployment parameter count differs across seeds")
    if any(int(rows[str(seed)]["replay_or_anchor_bytes"]) != 0 for seed in SEEDS):
        raise RuntimeError("O-LoRA replay/anchor byte gate failed")
    return {
        "status": "completed",
        "method": "O-LoRA",
        "arm": ARM,
        "seeds": list(SEEDS),
        "per_seed": rows,
        "aggregate": summary,
        "total_deployment_parameters": parameter_counts.pop(),
        "integrity": {
            "all_three_seeds_present": True,
            "all_training_audits_passed": True,
            "all_fidelity_audits_passed": True,
            "zero_replay_or_anchor_bytes": True,
            "prospective_arm_selection": True,
            "all_audits_passed": True
        },
        "allowed_claim": (
            "Under the same QNLI-to-seven-peer stream and evaluator, the "
            "protocol-calibrated O-LoRA port obtains the reported three-seed "
            "target retention and fidelity."
        ),
        "claim_limit": (
            "O-LoRA is trained end to end from the same pretrained initialization; "
            "it is not a same-checkpoint updated-parameter-set arm."
        ),
    }


def write_csv(path: Path, result: Mapping[str, object]) -> None:
    fields = [
        "seed",
        "post_initial_training_qnli",
        "endpoint_qnli",
        "forgetting",
        "validation_kl_t2",
        "validation_prediction_agreement",
        "peer_average_absolute",
        "worst_peer_absolute",
        "wall_seconds_training",
        "cuda_peak_allocated_bytes_training",
        "total_deployment_parameters",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for seed in SEEDS:
            row = result["per_seed"][str(seed)]
            writer.writerow({field: row[field] for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = aggregate(Path(args.source_manifest))
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    write_csv(output.with_suffix(".csv"), result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
