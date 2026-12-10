#!/usr/bin/env python3
"""Aggregate the six formal published-topology QNLI cells."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


MODES = ("train", "frozen")
SEEDS = (42, 43, 44)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_rows_pass(path: Path) -> bool:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return bool(rows) and all(row["pass"].lower() in {"true", "1"} for row in rows)


def valid_cell(cell: Path) -> bool:
    required = (
        cell / "retention_results.json",
        cell / "faithful_topology_audit.json",
        cell / "implementation_audit.csv",
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        result = read_json(required[0])
        return result["status"] == "completed" and audit_rows_pass(required[2])
    except (KeyError, ValueError, OSError, json.JSONDecodeError):
        return False


def resolve_cell(batch: Path, mode: str, seed: int) -> tuple[Path, str]:
    canonical = batch / "cells" / f"{mode}_seed{seed}"
    if valid_cell(canonical):
        return canonical, "canonical"

    retry_candidates = sorted(
        cell
        for cell in (batch / "cells").glob(f"{mode}_seed{seed}_retry*")
        if valid_cell(cell)
    )
    if len(retry_candidates) != 1:
        raise RuntimeError(
            f"Expected one valid cell for {mode} seed {seed}; "
            f"canonical_valid={valid_cell(canonical)}, "
            f"valid_retry_candidates={[str(path) for path in retry_candidates]}"
        )
    return retry_candidates[0], "retry_fallback"


def build_row(batch: Path, mode: str, seed: int) -> dict[str, Any]:
    cell, resolution = resolve_cell(batch, mode, seed)
    result = read_json(cell / "retention_results.json")
    audit = read_json(cell / "faithful_topology_audit.json")
    final = result["interference"]["2048"]
    initial_training = result["post_initial_training"]

    target_change = audit["target_routing_mixing_head_change"]["max_abs_change"]
    shared_change = audit["shared_parameter_change"]["max_abs_change"]
    if target_change != 0:
        raise RuntimeError(f"Target state changed in {cell}: {target_change}")
    if mode == "train" and shared_change <= 0:
        raise RuntimeError(f"Shared state did not change in train cell {cell}")
    if mode == "frozen" and shared_change != 0:
        raise RuntimeError(f"Shared state changed in frozen cell {cell}: {shared_change}")

    return {
        "mode": mode,
        "seed": seed,
        "cell": str(cell),
        "cell_resolution": resolution,
        "status": result["status"],
        "stream_hash": result["stream_manifest"]["interference"]["stream_hash"],
        "post_initial_training_accuracy": initial_training["active_accuracy"],
        "post_stream_accuracy": final["active_accuracy"],
        "accuracy_change": final["active_accuracy"] - initial_training["active_accuracy"],
        "validation_kl_t2": final["validation_kl_t2_to_post_initial_training"],
        "validation_agreement": final[
            "validation_prediction_agreement_to_post_initial_training"
        ],
        "shared_max_abs_change": shared_change,
        "target_max_abs_change": target_change,
        "later_task_average": result["non_qnli_final"]["paper_average"],
    }


def aggregate(batch: Path) -> dict[str, Any]:
    rows = [
        build_row(batch, mode, seed)
        for mode in MODES
        for seed in SEEDS
    ]
    summary: dict[str, Any] = {
        "status": "complete",
        "batch_dir": str(batch),
        "rows": rows,
        "all_six_complete": True,
    }
    for mode in MODES:
        subset = [row for row in rows if row["mode"] == mode]
        summary[mode] = {
            key: statistics.mean(row[key] for row in subset)
            for key in (
                "post_initial_training_accuracy",
                "post_stream_accuracy",
                "accuracy_change",
                "validation_kl_t2",
                "validation_agreement",
                "later_task_average",
            )
        }

    paired_streams = {
        str(seed): (
            next(
                row["stream_hash"]
                for row in rows
                if row["seed"] == seed and row["mode"] == "train"
            )
            == next(
                row["stream_hash"]
                for row in rows
                if row["seed"] == seed and row["mode"] == "frozen"
            )
        )
        for seed in SEEDS
    }
    summary["paired_stream_hash_match_by_seed"] = paired_streams
    summary["paired_stream_hashes_match"] = all(paired_streams.values())
    if not summary["paired_stream_hashes_match"]:
        raise RuntimeError(f"Paired stream hashes do not match: {paired_streams}")
    return summary


def write_outputs(batch: Path, summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    (batch / "aggregate_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    fields = sorted({key for row in rows for key in row})
    with (batch / "aggregate_rows.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    summary = aggregate(args.batch)
    write_outputs(args.batch, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
