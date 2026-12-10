#!/usr/bin/env python3
"""Aggregate the locked QNLI shared/private rank-ratio robustness matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


RATIOS = {
    "r2_p2": {"shared_rank": 2, "private_rank": 2},
    "r1_p4": {"shared_rank": 1, "private_rank": 4},
}
SEEDS = (42, 43, 44)
ENDPOINT = "2048"


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def accuracy(payload: dict, endpoint: str = ENDPOINT) -> float:
    return float(payload["interference"][endpoint]["active_accuracy"])


def peer_average(payload: dict) -> float:
    return float(payload["non_qnli_final"]["paper_average"])


def topology(shared_rank: int, private_rank: int) -> dict:
    return {
        "task_r": private_rank,
        "shared_r": shared_rank,
        "shared_b_experts": 2,
        "gamma": 0.75,
    }


def summarize(values: list[float]) -> dict:
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def fidelity(endpoint: dict, component: str) -> dict:
    drift = endpoint["function_drift"][component]
    return {
        "validation_kl": float(drift["mean_kl"]),
        "validation_agreement": 1.0 - float(drift["prediction_flip_fraction"]),
        "margin_rmse": float(drift["margin_rmse"]),
    }


def cell(root: Path, ratio_id: str, seed: int) -> dict:
    ratio = RATIOS[ratio_id]
    expected = topology(ratio["shared_rank"], ratio["private_rank"])
    base = root / "formal" / ratio_id / f"seed{seed}"
    source_path = base / "source" / "retention_results.json"
    source = load(source_path)
    source_contract = load(base / "source" / "training.json")
    pfm = load(base / "pfm" / "summary.json")
    frozen = load(base / "frozen" / "summary.json")

    if source.get("status") != "completed" or source.get("smoke"):
        raise RuntimeError(f"invalid formal source: {source_path}")
    for name, payload in (("pfm", pfm), ("frozen", frozen)):
        if payload.get("status") != "completed" or payload.get("smoke"):
            raise RuntimeError(f"invalid formal {name}: {base}")
        if int(payload["seed"]) != seed:
            raise RuntimeError(f"{name} seed mismatch at {base}")
        if payload.get("topology_meta") != expected:
            raise RuntimeError(
                f"{name} topology mismatch: {payload.get('topology_meta')} != {expected}"
            )
        integrity = payload["integrity"]
        if not integrity["same_seed_parent"] or not integrity["main_stream_hash_match"]:
            raise RuntimeError(f"{name} same-parent/stream gate failed at {base}")
        if not integrity["peer_private_unchanged"]:
            raise RuntimeError(f"{name} changed peer-private parameters at {base}")

    if int(source["seed"]) != seed or source.get("topology_meta") != expected:
        raise RuntimeError(f"source identity mismatch at {base}")
    source_hash = source["stream_manifest"]["interference"]["stream_hash"]
    if pfm["integrity"]["main_stream_hash"] != source_hash:
        raise RuntimeError(f"PFM stream mismatch at {base}")
    if frozen["integrity"]["main_stream_hash"] != source_hash:
        raise RuntimeError(f"frozen stream mismatch at {base}")
    if not pfm["integrity"]["qnli_private_changed"]:
        raise RuntimeError(f"PFM did not change QNLI private parameters at {base}")
    if pfm["integrity"]["shared_substrate_unchanged"]:
        raise RuntimeError(f"PFM branch did not evolve the shared substrate at {base}")
    if not frozen["integrity"]["shared_substrate_unchanged"]:
        raise RuntimeError(f"frozen branch changed the shared substrate at {base}")
    if frozen["integrity"]["qnli_private_changed"]:
        raise RuntimeError(f"frozen no-maintenance branch changed QNLI private at {base}")

    initial = float(source["post_initial_training"]["active_accuracy"])
    no_maintenance = accuracy(source)
    pfm_score = accuracy(pfm)
    frozen_score = accuracy(frozen)
    initial_pfm = float(pfm["initial"]["active_accuracy"])
    initial_frozen = float(frozen["initial"]["active_accuracy"])
    if max(abs(initial - initial_pfm), abs(initial - initial_frozen)) > 1e-12:
        raise RuntimeError(f"post-initial_training parity failed at {base}")

    drop = initial - no_maintenance
    recovery = pfm_score - no_maintenance
    pfm_endpoint = pfm["interference"][ENDPOINT]
    frozen_endpoint = frozen["interference"][ENDPOINT]
    isolation = pfm["maintenance"]["isolation_audit"]
    if isolation["forbidden_parameter_max_abs_delta"] != 0.0:
        raise RuntimeError(f"PFM isolation gate failed at {base}")

    return {
        "ratio_id": ratio_id,
        "shared_rank": ratio["shared_rank"],
        "private_rank": ratio["private_rank"],
        "seed": seed,
        "initial_qnli": initial,
        "no_maintenance_qnli": no_maintenance,
        "no_maintenance_drop": drop,
        "pfm_qnli": pfm_score,
        "pfm_gain": recovery,
        "recovery_fraction": recovery / drop if drop > 0 else None,
        "frozen_qnli": frozen_score,
        "frozen_target_change": frozen_score - initial,
        "no_maintenance_later_average": peer_average(source),
        "pfm_later_average": peer_average(pfm),
        "frozen_later_average": peer_average(frozen),
        "frozen_later_cost": peer_average(source) - peer_average(frozen),
        "no_maintenance_fidelity": fidelity(pfm_endpoint, "uncompensated"),
        "pfm_fidelity": fidelity(pfm_endpoint, "active"),
        "frozen_fidelity": fidelity(frozen_endpoint, "active"),
        "peft_parameter_count": int(source_contract["trainable_params"]),
        "pfm_trainable_parameter_count": int(
            pfm["integrity"]["maintenance_trainable_parameter_count"]
        ),
        "stream_hash": source_hash,
    }


def aggregate(cells: list[dict]) -> dict:
    by_ratio = {}
    metric_names = (
        "initial_qnli",
        "no_maintenance_qnli",
        "no_maintenance_drop",
        "pfm_qnli",
        "pfm_gain",
        "frozen_qnli",
        "frozen_target_change",
        "no_maintenance_later_average",
        "pfm_later_average",
        "frozen_later_average",
        "frozen_later_cost",
    )
    for ratio_id in RATIOS:
        rows = [row for row in cells if row["ratio_id"] == ratio_id]
        if len(rows) != len(SEEDS):
            raise RuntimeError(f"incomplete ratio {ratio_id}: {len(rows)}/{len(SEEDS)}")
        metrics = {
            name: summarize([float(row[name]) for row in rows])
            for name in metric_names
        }
        valid_fractions = [
            float(row["recovery_fraction"])
            for row in rows
            if row["recovery_fraction"] is not None
        ]
        metrics["recovery_fraction"] = (
            summarize(valid_fractions) if valid_fractions else None
        )
        metrics["no_maintenance_validation_kl"] = summarize(
            [row["no_maintenance_fidelity"]["validation_kl"] for row in rows]
        )
        metrics["pfm_validation_kl"] = summarize(
            [row["pfm_fidelity"]["validation_kl"] for row in rows]
        )
        metrics["no_maintenance_validation_agreement"] = summarize(
            [row["no_maintenance_fidelity"]["validation_agreement"] for row in rows]
        )
        metrics["pfm_validation_agreement"] = summarize(
            [row["pfm_fidelity"]["validation_agreement"] for row in rows]
        )
        by_ratio[ratio_id] = {
            **RATIOS[ratio_id],
            "seed_count": len(rows),
            "metrics": metrics,
            "all_seeds_shared_drift": all(row["no_maintenance_drop"] > 0 for row in rows),
            "all_seeds_positive_pfm_gain": all(row["pfm_gain"] > 0 for row in rows),
            "all_seeds_frozen_later_cost": all(row["frozen_later_cost"] > 0 for row in rows),
        }
    return {
        "status": "completed",
        "experiment_id": "qnli_rank_allocation_sensitivity",
        "cells": cells,
        "by_ratio": by_ratio,
    }


def write_csv(path: Path, cells: list[dict]) -> None:
    fields = [
        "ratio_id",
        "shared_rank",
        "private_rank",
        "seed",
        "initial_qnli",
        "no_maintenance_qnli",
        "no_maintenance_drop",
        "pfm_qnli",
        "pfm_gain",
        "recovery_fraction",
        "frozen_qnli",
        "frozen_target_change",
        "no_maintenance_later_average",
        "pfm_later_average",
        "frozen_later_average",
        "frozen_later_cost",
        "peft_parameter_count",
        "pfm_trainable_parameter_count",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in cells:
            writer.writerow({field: row.get(field) for field in fields})


def write_markdown(path: Path, result: dict) -> None:
    lines = [
        "# QNLI Shared/Private Rank-Allocation Robustness",
        "",
        "| Shared/private rank | Initial | No maintenance | PFM-KD | PFM gain | Recovery | Frozen shared | Later avg. | Frozen later avg. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ratio_id, payload in result["by_ratio"].items():
        metric = payload["metrics"]
        recovery = metric["recovery_fraction"]
        lines.append(
            "| "
            f"{payload['shared_rank']}/{payload['private_rank']} | "
            f"{100 * metric['initial_qnli']['mean']:.2f} | "
            f"{100 * metric['no_maintenance_qnli']['mean']:.2f} | "
            f"{100 * metric['pfm_qnli']['mean']:.2f} | "
            f"{100 * metric['pfm_gain']['mean']:+.2f} | "
            f"{100 * recovery['mean']:.1f}% | "
            f"{100 * metric['frozen_qnli']['mean']:.2f} | "
            f"{100 * metric['no_maintenance_later_average']['mean']:.2f} | "
            f"{100 * metric['frozen_later_average']['mean']:.2f} |"
        )
    lines.extend(
        [
            "",
            "All values are paired three-seed means. See the JSON and CSV for per-seed values, validation fidelity, parameter counts, and integrity hashes.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()

    root = Path(args.batch_root)
    cells = [
        cell(root, ratio_id, seed)
        for ratio_id in RATIOS
        for seed in SEEDS
    ]
    result = aggregate(cells)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_csv(Path(args.csv), cells)
    write_markdown(Path(args.markdown), result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
