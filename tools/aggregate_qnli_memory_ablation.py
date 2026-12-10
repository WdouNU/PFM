#!/usr/bin/env python3
"""Aggregate the locked QNLI PFM memory and loss ablation batch."""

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

from pfm.qnli_maintenance import (
    LOSS_ARMS,
    MEMORY_SIZES,
    qnli_fidelity_metrics,
    recovery_fraction,
)
from tools.prediction_fidelity_metrics import paired_bootstrap_delta


SEEDS = (42, 43, 44)
LOSS_STUDY_ARMS = (
    "private_kd",
    "private_label",
    *LOSS_ARMS,
)
UNIVERSES = ("anchor", "unseen_train", "validation")


def endpoint(summary: dict) -> float:
    return float(summary["interference"]["2048"]["active_accuracy"])


def artifact(summary_path: Path) -> dict:
    path = summary_path.parent / "fidelity_logits.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def matched_payload(candidate: dict, no_maintenance: dict, universe: str) -> tuple[dict, dict]:
    candidate_payload = candidate[universe]
    noop_payload = no_maintenance[universe]
    candidate_indices = candidate_payload["indices"].numpy().astype(np.int64)
    noop_indices = noop_payload["indices"].numpy().astype(np.int64)
    if universe != "anchor":
        if not np.array_equal(candidate_indices, noop_indices):
            raise RuntimeError(f"{universe} row mismatch")
        return candidate_payload, noop_payload

    position = {int(value): index for index, value in enumerate(noop_indices)}
    try:
        take = np.asarray(
            [position[int(value)] for value in candidate_indices],
            dtype=np.int64,
        )
    except KeyError as error:
        raise RuntimeError("candidate memory is not a subset of no-op memory") from error
    subset = {
        key: value[torch.from_numpy(take)]
        for key, value in noop_payload.items()
    }
    if not torch.equal(candidate_payload["indices"], subset["indices"]):
        raise RuntimeError("anchor subset order mismatch")
    return candidate_payload, subset


def paired_metrics(
    candidate_payload: dict,
    noop_payload: dict,
    *,
    bootstrap_seed: int,
    replicates: int,
) -> dict:
    labels = candidate_payload["labels"].numpy()
    initial_training = candidate_payload["initial_training_logits"].numpy()
    if not np.array_equal(labels, noop_payload["labels"].numpy()):
        raise RuntimeError("paired labels differ")
    if not np.array_equal(
        initial_training, noop_payload["initial_training_logits"].numpy()
    ):
        raise RuntimeError("paired initial_training logits differ")

    candidate_metrics, candidate_rows = qnli_fidelity_metrics(
        labels, initial_training, candidate_payload["candidate_logits"].numpy()
    )
    noop_metrics, noop_rows = qnli_fidelity_metrics(
        labels, initial_training, noop_payload["candidate_logits"].numpy()
    )
    return {
        "candidate": candidate_metrics,
        "no_maintenance": noop_metrics,
        "kl_recovery_fraction": recovery_fraction(
            noop_metrics["initial_training_to_arm_kl_t2"],
            candidate_metrics["initial_training_to_arm_kl_t2"],
        ),
        "paired_bootstrap": {
            "kl_reduction": paired_bootstrap_delta(
                noop_rows["kl_t2"],
                candidate_rows["kl_t2"],
                replicates=replicates,
                seed=bootstrap_seed,
            ),
            "agreement_gain": paired_bootstrap_delta(
                candidate_rows["agreement"],
                noop_rows["agreement"],
                replicates=replicates,
                seed=bootstrap_seed + 1,
            ),
            "accuracy_gain": paired_bootstrap_delta(
                candidate_rows["correct"],
                noop_rows["correct"],
                replicates=replicates,
                seed=bootstrap_seed + 2,
            ),
        },
    }


def mean_std(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "n": int(len(array)),
    }


def aggregate_groups(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    result = []
    numeric = (
        "validation_accuracy",
        "accuracy_recovery_fraction",
        "anchor_kl",
        "anchor_agreement",
        "anchor_kl_recovery_fraction",
        "unseen_train_kl",
        "unseen_train_agreement",
        "unseen_train_kl_recovery_fraction",
        "validation_kl",
        "validation_agreement",
        "validation_kl_recovery_fraction",
    )
    for group, items in sorted(grouped.items()):
        if len(items) != len(SEEDS):
            raise RuntimeError(f"incomplete group {group}: {len(items)}/3 seeds")
        record = {key: value for key, value in zip(keys, group)}
        record["seeds"] = sorted(int(item["seed"]) for item in items)
        record["metrics"] = {
            metric: mean_std([float(item[metric]) for item in items])
            for metric in numeric
        }
        result.append(record)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--bootstrap_replicates", type=int, default=2000)
    parser.add_argument("--allow_partial", action="store_true")
    args = parser.parse_args()

    batch_root = Path(args.batch_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    discovered = {}
    for path in batch_root.rglob("summary.json"):
        summary = json.loads(path.read_text())
        if summary.get("study") not in ("memory_curve", "loss_decomposition"):
            continue
        key = (
            summary["study"],
            int(summary["seed"]),
            int(summary["anchor_rows"]),
            summary["arm"],
        )
        if key in discovered:
            raise RuntimeError(f"duplicate cell {key}")
        if summary.get("status") != "completed":
            raise RuntimeError(f"incomplete cell {path}")
        if not summary["integrity"]["same_seed_parent"]:
            raise RuntimeError(f"same-parent failure {path}")
        if not summary["integrity"]["main_stream_hash_match"]:
            raise RuntimeError(f"stream mismatch {path}")
        if (
            summary["integrity"][
                "maintenance_peer_probe_max_abs_logit_delta"
            ]
            != 0.0
        ):
            raise RuntimeError(f"peer-output isolation failure {path}")
        discovered[key] = (path, summary)

    expected = set()
    for seed in SEEDS:
        expected.add(("memory_curve", seed, 1024, "no_maintenance"))
        expected.update(
            ("memory_curve", seed, size, "private_kd")
            for size in MEMORY_SIZES
        )
        expected.update(
            ("loss_decomposition", seed, 256, arm)
            for arm in LOSS_STUDY_ARMS
        )
    missing = sorted(expected - set(discovered))
    extra = sorted(set(discovered) - expected)
    if extra:
        raise RuntimeError(f"unexpected cells: {extra}")
    if missing and not args.allow_partial:
        raise RuntimeError(f"missing cells: {missing}")

    no_maintenance = {}
    noop_artifact = {}
    for seed in SEEDS:
        key = ("memory_curve", seed, 1024, "no_maintenance")
        if key in discovered:
            no_maintenance[seed] = discovered[key][1]
            noop_artifact[seed] = artifact(discovered[key][0])

    rows = []
    for key, (path, summary) in sorted(discovered.items()):
        study, seed, anchor_rows, arm = key
        if arm == "no_maintenance" or seed not in no_maintenance:
            continue
        candidate_artifact = artifact(path)
        no_maintenance = no_maintenance[seed]
        initial_training_accuracy = float(summary["initial"]["active_accuracy"])
        no_maintenance_accuracy = endpoint(no_maintenance)
        candidate_accuracy = endpoint(summary)
        denominator = initial_training_accuracy - no_maintenance_accuracy
        accuracy_recovery = (
            (candidate_accuracy - no_maintenance_accuracy) / denominator
            if abs(denominator) > 1e-12
            else float("nan")
        )
        record = {
            "study": study,
            "seed": seed,
            "arm": arm,
            "anchor_rows": anchor_rows,
            "initial_training_accuracy": initial_training_accuracy,
            "no_maintenance_accuracy": no_maintenance_accuracy,
            "validation_accuracy": candidate_accuracy,
            "accuracy_recovery_fraction": accuracy_recovery,
        }
        paired = {}
        for universe_index, universe in enumerate(UNIVERSES):
            candidate_payload, noop_payload = matched_payload(
                candidate_artifact, noop_artifact[seed], universe
            )
            metrics = paired_metrics(
                candidate_payload,
                noop_payload,
                bootstrap_seed=seed * 100 + universe_index * 10,
                replicates=args.bootstrap_replicates,
            )
            paired[universe] = metrics
            record[f"{universe}_kl"] = metrics["candidate"][
                "initial_training_to_arm_kl_t2"
            ]
            record[f"{universe}_agreement"] = metrics["candidate"][
                "prediction_agreement"
            ]
            record[f"{universe}_kl_recovery_fraction"] = metrics[
                "kl_recovery_fraction"
            ]
        record["paired_bootstrap_json"] = json.dumps(
            {
                universe: paired[universe]["paired_bootstrap"]
                for universe in UNIVERSES
            },
            sort_keys=True,
        )
        record["source_summary"] = str(path)
        rows.append(record)

    memory_rows = [row for row in rows if row["study"] == "memory_curve"]
    loss_rows = [
        row for row in rows if row["study"] == "loss_decomposition"
    ]
    write_csv(output_dir / "memory_curve_per_seed.csv", memory_rows)
    write_csv(output_dir / "loss_decomposition_per_seed.csv", loss_rows)

    payload = {
        "status": "partial" if missing else "complete",
        "batch_root": str(batch_root),
        "expected_cells": len(expected),
        "completed_cells": len(discovered),
        "missing_cells": missing,
        "memory_curve": aggregate_groups(
            memory_rows, ("study", "anchor_rows", "arm")
        )
        if not missing or len(memory_rows) == 12
        else [],
        "loss_decomposition": aggregate_groups(
            loss_rows, ("study", "arm")
        )
        if not missing or len(loss_rows) == 15
        else [],
        "claim_limits": {
            "memory": (
                "post-hoc sensitivity under the controlled QNLI protocol; "
                "no best memory size replaces the fixed paper default"
            ),
            "loss": (
                "same-checkpoint private-mask supervision ablation; "
                "private_derpp_objective is not standard end-to-end DER++"
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
