#!/usr/bin/env python3
"""Mechanical verdict for the MTL5 simple-parent causal closure."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (42, 43, 44)
TARGET = "agnews"


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def target_accuracy(summary: dict) -> float:
    if "target_endpoint_accuracy" in summary:
        return float(summary["target_endpoint_accuracy"])
    return float(summary["endpoint"][TARGET]["accuracy"])


def arm_paths(batch_root: Path, source_root: Path, seed: int) -> dict[str, Path]:
    if seed in (42, 43):
        normal_noop = source_root / f"seed{seed}" / "arms" / "seq_simlora" / "summary.json"
        normal_pfm = source_root / f"seed{seed}" / "arms" / "pmt_kd" / "summary.json"
    else:
        normal_noop = batch_root / f"seed{seed}" / "arms" / "normal_noop" / "summary.json"
        normal_pfm = batch_root / f"seed{seed}" / "arms" / "normal_pfm_kd" / "summary.json"
    return {
        "normal_noop": normal_noop,
        "normal_pfm_kd": normal_pfm,
        "frozen_noop": batch_root / f"seed{seed}" / "arms" / "frozen_noop" / "summary.json",
        "frozen_pfm_kd": batch_root / f"seed{seed}" / "arms" / "frozen_pfm_kd" / "summary.json",
        "transplant": batch_root / f"seed{seed}" / "transplant" / "summary.json",
    }


def source_acquisition_path(batch_root: Path, source_root: Path, seed: int) -> Path:
    root = source_root if seed in (42, 43) else batch_root
    return root / f"seed{seed}" / "acquisition_summary.json"


def aggregate(batch_root: Path, source_root: Path) -> dict:
    per_seed: dict[str, dict] = {}
    missing: list[str] = []
    blocked: dict[str, dict] = {}
    expected = {
        42: {"normal_noop": 0.7890625, "normal_pfm_kd": 0.8544921875},
        43: {"normal_noop": 0.7197265625, "normal_pfm_kd": 0.8564453125},
    }
    for seed in SEEDS:
        acquisition_path = source_acquisition_path(batch_root, source_root, seed)
        if acquisition_path.is_file():
            acquisition = load_json(acquisition_path)
            if acquisition.get("status") != "acquisition_passed" or not all(acquisition.get("gate", {}).values()):
                blocked[str(seed)] = {
                    "reason": "source_competence",
                    "status": acquisition.get("status"),
                    "gate": acquisition.get("gate", {}),
                }
                continue
        else:
            missing.append(str(acquisition_path))
            continue

        paths = arm_paths(batch_root, source_root, seed)
        absent = [str(path) for path in paths.values() if not path.is_file()]
        if absent:
            missing.extend(absent)
            continue
        arms = {name: load_json(path) for name, path in paths.items()}
        normal_noop = target_accuracy(arms["normal_noop"])
        normal_pfm = target_accuracy(arms["normal_pfm_kd"])
        frozen_noop = target_accuracy(arms["frozen_noop"])
        frozen_pfm = target_accuracy(arms["frozen_pfm_kd"])
        normal_gain = normal_pfm - normal_noop
        frozen_gain = frozen_pfm - frozen_noop
        transplant = arms["transplant"]
        provenance_match = True
        if seed in expected:
            provenance_match = (
                abs(normal_noop - expected[seed]["normal_noop"]) <= 1e-12
                and abs(normal_pfm - expected[seed]["normal_pfm_kd"]) <= 1e-12
            )
        arm_integrity = all(
            arms[name].get("status") == "arm_complete"
            for name in ("frozen_noop", "frozen_pfm_kd")
        )
        if seed == 44:
            arm_integrity = arm_integrity and all(
                arms[name].get("status") == "arm_complete"
                for name in ("normal_noop", "normal_pfm_kd")
            )
        gates = {
            "source_normal_provenance": provenance_match,
            "arm_integrity": arm_integrity,
            "normal_paired_shared_hash_equal": arms["normal_noop"].get("shared_endpoint_hash") == arms["normal_pfm_kd"].get("shared_endpoint_hash"),
            "frozen_paired_shared_hash_equal": arms["frozen_noop"].get("shared_endpoint_hash") == arms["frozen_pfm_kd"].get("shared_endpoint_hash"),
            "frozen_shared_equals_parent": arms["frozen_noop"].get("shared_endpoint_hash") == arms["frozen_noop"].get("shared_parent_hash"),
            "normal_pfm_gain_at_least_0p01": normal_gain >= 0.01,
            "frozen_pfm_absolute_gain_at_most_0p01": abs(frozen_gain) <= 0.01,
            "normal_minus_frozen_gain_at_least_0p03": normal_gain - frozen_gain >= 0.03,
            "transplant_complete": transplant.get("status") == "transplant_complete",
            "forward_shared_drop_fraction_at_least_0p8": float(transplant.get("shared_only_drop_fraction", -np.inf)) >= 0.8,
            "reverse_shared_restore_fraction_at_least_0p8": float(transplant.get("reverse_shared_restore_fraction", -np.inf)) >= 0.8,
            "transplant_logit_errors_at_most_1e_minus_4": max(float(value) for value in transplant.get("max_logit_errors", {"missing": np.inf}).values()) <= 1e-4,
        }
        per_seed[str(seed)] = {
            "passed": all(gates.values()),
            "gates": gates,
            "metrics": {
                "normal_noop_target": normal_noop,
                "normal_pfm_target": normal_pfm,
                "normal_pfm_gain": normal_gain,
                "frozen_noop_target": frozen_noop,
                "frozen_pfm_target": frozen_pfm,
                "frozen_pfm_gain": frozen_gain,
                "normal_minus_frozen_gain": normal_gain - frozen_gain,
                "shared_only_drop_fraction": transplant.get("shared_only_drop_fraction"),
                "reverse_shared_restore_fraction": transplant.get("reverse_shared_restore_fraction"),
                "max_logit_errors": transplant.get("max_logit_errors"),
            },
            "artifacts": {name: str(path) for name, path in paths.items()},
        }

    complete = not missing and not blocked and len(per_seed) == len(SEEDS)
    passed = complete and all(per_seed[str(seed)]["passed"] for seed in SEEDS)
    if blocked:
        decision = "blocked_source_competence"
        status = "complete_blocked"
    elif missing:
        decision = "wait_for_artifacts"
        status = "pending"
    elif passed:
        decision = "second_topology_causal_replication_supported"
        status = "complete"
    else:
        decision = "second_topology_causal_replication_not_supported"
        status = "complete"
    normal_gains = [payload["metrics"]["normal_pfm_gain"] for payload in per_seed.values()]
    frozen_gains = [payload["metrics"]["frozen_pfm_gain"] for payload in per_seed.values()]
    return {
        "experiment": "mtl5_simple_parent_second_topology_causal_closure",
        "status": status,
        "passed": passed,
        "decision": decision,
        "scope": "architecture-local causal replication; not an official full-data MTL5/MoCL comparison",
        "per_seed": per_seed,
        "blocked_seeds": blocked,
        "missing_artifacts": sorted(set(missing)),
        "aggregate": {
            "mean_normal_pfm_gain": float(np.mean(normal_gains)) if normal_gains else None,
            "mean_frozen_pfm_gain": float(np.mean(frozen_gains)) if frozen_gains else None,
            "mean_normal_minus_frozen_gain": float(np.mean(np.asarray(normal_gains) - np.asarray(frozen_gains))) if normal_gains else None,
        },
    }


def write_table(path: Path, result: dict) -> None:
    rows = []
    for seed, payload in result["per_seed"].items():
        row = {"seed": seed, "passed": payload["passed"]}
        row.update({key: value for key, value in payload["metrics"].items() if not isinstance(value, dict)})
        rows.append(row)
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate(args.batch_root, args.source_root)
    args.batch_root.mkdir(parents=True, exist_ok=True)
    (args.batch_root / "aggregate_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_table(args.batch_root / "aggregate_table.csv", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
