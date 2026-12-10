#!/usr/bin/env python3
"""Aggregate three formal Emotion full-data private-CE runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (42, 43, 44)


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "values": array.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    payloads = {}
    for seed in SEEDS:
        path = args.batch_root / "cells" / f"formal_seed{seed}" / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text())
        if payload.get("status") != "completed" or int(payload["seed"]) != seed:
            raise RuntimeError(f"invalid formal result: {path}")
        if payload["locality"]["peer_max_abs_logit_delta"] != 0.0:
            raise RuntimeError(f"peer-output locality failed: seed={seed}")
        if payload["locality"]["parameter_audit"]["forbidden_max_abs_delta"] != 0.0:
            raise RuntimeError(f"parameter locality failed: seed={seed}")
        if payload["protocol"]["used_unique_train_rows"] != 3257:
            raise RuntimeError(f"full-data exposure failed: seed={seed}")
        payloads[seed] = payload
        rows.append(
            {
                "seed": seed,
                "initial_test_macro_f1": payload["official_test"]["initial_metrics"]["official_metric"],
                "no_maintenance_test_macro_f1": payload["official_test"]["no_maintenance_metrics"]["official_metric"],
                "full_data_private_ce_test_macro_f1": payload["official_test"]["full_data_private_ce_metrics"]["official_metric"],
                "test_gain": payload["official_test"]["gain_over_no_maintenance"],
                "test_recovery_fraction": payload["official_test"]["recovery_fraction"],
                "initial_validation_macro_f1": payload["validation"]["initial_macro_f1"],
                "no_maintenance_validation_macro_f1": payload["validation"]["no_maintenance_macro_f1"],
                "full_data_private_ce_validation_macro_f1": payload["validation"]["full_data_private_ce_macro_f1"],
                "validation_kl_t2": payload["validation"]["full_data_private_ce_fidelity"]["initial_training_to_arm_kl_t2"],
                "validation_prediction_agreement": payload["validation"]["full_data_private_ce_fidelity"]["prediction_agreement"],
                "peer_max_abs_logit_delta": payload["locality"]["peer_max_abs_logit_delta"],
                "wall_seconds": payload["resource_accounting"]["wall_seconds"],
                "optimizer_steps": payload["resource_accounting"]["optimizer_steps"],
                "example_presentations": payload["resource_accounting"]["example_presentations"],
            }
        )
    csv_path = args.batch_root / "aggregate_per_seed.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        key: mean_std([float(row[key]) for row in rows])
        for key in rows[0]
        if key != "seed"
    }
    summary = {
        "status": "complete",
        "experiment": "emotion_full_data_private_ce",
        "seeds": list(SEEDS),
        "metrics": metrics,
        "all_seeds_positive_test_gain": all(row["test_gain"] > 0 for row in rows),
        "all_seeds_exact_peer_invariance": all(
            row["peer_max_abs_logit_delta"] == 0 for row in rows
        ),
        "per_seed_csv": str(csv_path),
    }
    (args.batch_root / "aggregate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
