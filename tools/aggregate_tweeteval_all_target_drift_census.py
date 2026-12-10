#!/usr/bin/env python3
"""Aggregate the complete TweetEval-6 drift census without outcome filtering."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pfm.drift_census import (  # noqa: E402
    CENSUS_SEEDS,
    PEER_MIXTURES,
    function_fidelity_summary,
    paired_metric_delta,
    summarize_census_cell,
    summarize_prevalence,
)
from pfm.tweeteval_protocol import TASKS, stable_seed  # noqa: E402


def _mean(values) -> float:
    return float(np.mean(list(values)))


def _rank_average(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def spearman(values_x, values_y) -> float | None:
    x = np.asarray(values_x, dtype=np.float64)
    y = np.asarray(values_y, dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(_rank_average(x), _rank_average(y))[0, 1])


def target_cluster_bootstrap_spearman(
    cells,
    *,
    x_key: str = "crossfit_gate_metric_drift",
    y_key: str = "pfm_recovery",
    draws: int = 5000,
) -> dict:
    targets = sorted({row["target"] for row in cells})
    observed = spearman(
        [row[x_key] for row in cells],
        [row[y_key] for row in cells],
    )
    if observed is None or len(targets) < 2:
        return {"spearman": observed, "ci95": None, "draws": 0}
    grouped = {target: [row for row in cells if row["target"] == target] for target in targets}
    rng = np.random.default_rng(20260720)
    estimates = []
    for _ in range(draws):
        sampled = rng.choice(targets, size=len(targets), replace=True)
        rows = [row for target in sampled for row in grouped[str(target)]]
        value = spearman(
            [row[x_key] for row in rows],
            [row[y_key] for row in rows],
        )
        if value is not None and np.isfinite(value):
            estimates.append(value)
    return {
        "spearman": observed,
        "ci95": (
            [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]
            if estimates else None
        ),
        "draws": len(estimates),
        "bootstrap_unit": "target_cluster",
        "x": x_key,
        "y": y_key,
    }


def target_cluster_bootstrap_rate(
    cells, key: str, *, source_competent_only: bool, draws: int = 5000
) -> dict:
    targets = sorted({row["target"] for row in cells})
    grouped = {target: [row for row in cells if row["target"] == target] for target in targets}

    def rate(rows):
        eligible = (
            [row for row in rows if row["source_competent"]]
            if source_competent_only else list(rows)
        )
        if not eligible:
            return None
        return float(np.mean([bool(row[key]) for row in eligible]))

    observed = rate(cells)
    rng = np.random.default_rng(stable_seed(20260720, key, source_competent_only))
    estimates = []
    for _ in range(draws):
        sampled = rng.choice(targets, size=len(targets), replace=True)
        rows = [row for target in sampled for row in grouped[str(target)]]
        value = rate(rows)
        if value is not None:
            estimates.append(value)
    return {
        "rate": observed,
        "ci95": (
            [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]
            if estimates else None
        ),
        "draws": len(estimates),
        "bootstrap_unit": "target_cluster",
        "source_competent_only": source_competent_only,
    }


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


def load_cell(run_dir: Path, target: str, seed: int, mixture: str) -> dict:
    seed_summary_path = run_dir / "seed_summary.json"
    parent_summary_path = run_dir / "parent_summary.json"
    if not seed_summary_path.is_file() or not parent_summary_path.is_file():
        raise FileNotFoundError(f"missing census summaries in {run_dir}")
    seed_summary = json.loads(seed_summary_path.read_text())
    parent_summary = json.loads(parent_summary_path.read_text())
    if not (
        seed_summary["status"] == "complete"
        and seed_summary["target"] == target
        and int(seed_summary["seed"]) == seed
        and seed_summary["selection_policy"]
        == "all_cells_run_and_reported_without_outcome_filtering"
    ):
        raise RuntimeError(f"invalid seed summary provenance: {seed_summary_path}")
    integrity = seed_summary["paired_integrity"][mixture]
    if not all(integrity.values()):
        raise RuntimeError(f"paired integrity failed for {target}/{seed}/{mixture}")

    parent = _load_npz(run_dir / "post_initial_training_target_predictions.npz")
    no_maintenance = _load_npz(
        run_dir / "arms" / mixture / "no_maintenance" / "target_predictions.npz"
    )
    pfm = _load_npz(
        run_dir / "arms" / mixture / "private_kd" / "target_predictions.npz"
    )
    if not (
        np.array_equal(parent["labels"], no_maintenance["labels"])
        and np.array_equal(parent["labels"], pfm["labels"])
    ):
        raise RuntimeError(f"row labels differ for {target}/{seed}/{mixture}")
    drift_bootstrap = paired_metric_delta(
        parent["labels"],
        parent["logits"],
        no_maintenance["logits"],
        target,
        seed=stable_seed(seed, target, mixture, "drift_bootstrap"),
    )
    recovery_bootstrap = paired_metric_delta(
        parent["labels"],
        pfm["logits"],
        no_maintenance["logits"],
        target,
        seed=stable_seed(seed, target, mixture, "recovery_bootstrap"),
    )
    noop_fidelity = function_fidelity_summary(parent["logits"], no_maintenance["logits"])
    pfm_fidelity = function_fidelity_summary(parent["logits"], pfm["logits"])
    cell_arms = seed_summary["cells"][mixture]
    noop_cell = cell_arms["no_maintenance"]
    pfm_cell = cell_arms["private_kd"]
    noop_peer = noop_cell["peer_metrics"]
    pfm_peer = pfm_cell["peer_metrics"]
    if set(noop_peer) != set(pfm_peer):
        raise RuntimeError("peer metric universes differ")
    peer_deltas = {
        task: float(pfm_peer[task] - noop_peer[task]) for task in noop_peer
    }
    cell = summarize_census_cell(
        source_competent=bool(seed_summary["source_competence"]["passed"]),
        post_initial_training=float(seed_summary["post_initial_training_official_metric"]),
        noop_endpoint=float(noop_cell["final_target_official_metric"]),
        pfm_endpoint=float(pfm_cell["final_target_official_metric"]),
        noop_checkpoint_metrics=noop_cell["trajectory"],
        drift_ci_low=float(drift_bootstrap["ci95_low"]),
        peer_delta_mean=_mean(peer_deltas.values()),
    )
    crossfit_gate_metric_drift = _mean(
        fold["official_metric_drop"]
        for fold in noop_cell["source_fold_drift"].values()
    )
    crossfit_gate_nll_drift = _mean(
        fold["nll_increase"]
        for fold in noop_cell["source_fold_drift"].values()
    )
    cell.update({
        "target": target,
        "seed": seed,
        "mixture": mixture,
        "initial_target_metric": float(
            parent_summary["initial_target"]["raw"]["official_metric"]
        ),
        "initial_training_gain": float(
            seed_summary["post_initial_training_official_metric"]
            - parent_summary["initial_target"]["raw"]["official_metric"]
        ),
        "crossfit_gate_metric_drift": crossfit_gate_metric_drift,
        "crossfit_gate_nll_drift": crossfit_gate_nll_drift,
        "drift_ci95_high": float(drift_bootstrap["ci95_high"]),
        "recovery_ci95_low": float(recovery_bootstrap["ci95_low"]),
        "recovery_ci95_high": float(recovery_bootstrap["ci95_high"]),
        "peer_delta_worst": float(min(peer_deltas.values())),
        "peer_delta_best": float(max(peer_deltas.values())),
        "peer_output_hash_exact": bool(integrity["peer_prediction_hashes_equal"]),
        "shared_hash_exact": bool(integrity["shared_hash_equal"]),
        "function_kl_noop": noop_fidelity["initial_training_to_candidate_kl"],
        "function_kl_pfm": pfm_fidelity["initial_training_to_candidate_kl"],
        "function_kl_recovered": float(
            noop_fidelity["initial_training_to_candidate_kl"]
            - pfm_fidelity["initial_training_to_candidate_kl"]
        ),
        "function_kl_recovery_fraction": (
            float(
                (
                    noop_fidelity["initial_training_to_candidate_kl"]
                    - pfm_fidelity["initial_training_to_candidate_kl"]
                )
                / noop_fidelity["initial_training_to_candidate_kl"]
            )
            if noop_fidelity["initial_training_to_candidate_kl"] > 0
            else None
        ),
        "function_agreement_noop": noop_fidelity["prediction_agreement"],
        "function_agreement_pfm": pfm_fidelity["prediction_agreement"],
        "function_agreement_recovered": float(
            pfm_fidelity["prediction_agreement"]
            - noop_fidelity["prediction_agreement"]
        ),
        "function_logit_correlation_noop": noop_fidelity[
            "centered_logit_correlation"
        ],
        "function_logit_correlation_pfm": pfm_fidelity[
            "centered_logit_correlation"
        ],
        "run_dir": str(run_dir),
    })
    cell["score_improves_but_function_kl_does_not"] = bool(
        cell["pfm_recovery"] > 0 and cell["function_kl_recovered"] <= 0
    )
    return cell


def aggregate(batch_root: Path) -> dict:
    cells = []
    for target in TASKS:
        for seed in CENSUS_SEEDS:
            run_dir = batch_root / "runs" / target / f"seed{seed}"
            for mixture in PEER_MIXTURES:
                cells.append(load_cell(run_dir, target, seed, mixture))
    prevalence = summarize_prevalence(cells, expected_cells=36)
    competent = [row for row in cells if row["source_competent"]]
    harmful = [row for row in cells if row["confirmed_persistent_harm"]]
    result = {
        "status": "complete",
        "experiment": "tweeteval6_all_target_drift_census",
        "cell_count": len(cells),
        "prevalence": prevalence,
        "prevalence_target_cluster_bootstrap": {
            "unconditional_descriptive": target_cluster_bootstrap_rate(
                cells, "descriptive_harm", source_competent_only=False
            ),
            "unconditional_confirmed": target_cluster_bootstrap_rate(
                cells, "confirmed_persistent_harm", source_competent_only=False
            ),
            "source_competent_descriptive": target_cluster_bootstrap_rate(
                cells, "descriptive_harm", source_competent_only=True
            ),
            "source_competent_confirmed": target_cluster_bootstrap_rate(
                cells, "confirmed_persistent_harm", source_competent_only=True
            ),
        },
        "drift_recovery_association": {
            "primary_crossfit_all_cells": target_cluster_bootstrap_spearman(cells),
            "primary_crossfit_source_competent_cells": target_cluster_bootstrap_spearman(competent),
            "primary_crossfit_confirmed_harm_cells": target_cluster_bootstrap_spearman(harmful),
            "descriptive_same_validation_rows": target_cluster_bootstrap_spearman(
                cells, x_key="drift_magnitude"
            ),
            "score_recovery_vs_function_kl_recovery": (
                target_cluster_bootstrap_spearman(
                    cells,
                    x_key="pfm_recovery",
                    y_key="function_kl_recovered",
                )
            ),
        },
        "function_fidelity": {
            "mean_kl_noop": _mean(row["function_kl_noop"] for row in cells),
            "mean_kl_pfm": _mean(row["function_kl_pfm"] for row in cells),
            "mean_kl_recovered": _mean(
                row["function_kl_recovered"] for row in cells
            ),
            "mean_agreement_noop": _mean(
                row["function_agreement_noop"] for row in cells
            ),
            "mean_agreement_pfm": _mean(
                row["function_agreement_pfm"] for row in cells
            ),
            "score_only_sign_mismatch_count": int(
                sum(
                    row["score_improves_but_function_kl_does_not"]
                    for row in cells
                )
            ),
            "denominator": len(cells),
            "interpretation": (
                "Secondary zero-training analysis on the same held-out logits; "
                "the preregistered score-level census remains primary."
            ),
        },
        "means": {
            "drift_all_cells": _mean(row["drift_magnitude"] for row in cells),
            "recovery_all_cells": _mean(row["pfm_recovery"] for row in cells),
            "peer_delta_all_cells": _mean(
                row["peer_delta_pfm_minus_noop"] for row in cells
            ),
            "recovery_confirmed_harm_cells": (
                _mean(row["pfm_recovery"] for row in harmful) if harmful else None
            ),
        },
        "integrity": {
            "all_36_cells_present": len(cells) == 36,
            "all_shared_hashes_exact": all(row["shared_hash_exact"] for row in cells),
            "all_peer_output_hashes_exact": all(
                row["peer_output_hash_exact"] for row in cells
            ),
            "test_not_accessed": True,
            "no_outcome_filtering": True,
        },
        "cells": cells,
        "claim_policy": {
            "allowed": "TweetEval-6 census prevalence and conditional PFM recovery",
            "blocked": "universal drift, static leaderboard, or positive-target-only claims",
        },
    }
    if not all(result["integrity"].values()):
        raise RuntimeError(f"aggregate integrity failed: {result['integrity']}")
    return result


def write_cells_csv(path: Path, cells) -> None:
    columns = [
        "target", "seed", "mixture", "source_competent", "initial_target_metric",
        "post_initial_training", "initial_training_gain", "noop_endpoint", "pfm_endpoint",
        "crossfit_gate_metric_drift", "crossfit_gate_nll_drift",
        "drift_magnitude", "drift_ci95_low", "drift_ci95_high", "pfm_recovery",
        "recovery_ci95_low", "recovery_ci95_high", "recovery_fraction",
        "descriptive_harm", "confirmed_persistent_harm",
        "peer_delta_pfm_minus_noop", "peer_delta_worst", "peer_delta_best",
        "function_kl_noop", "function_kl_pfm", "function_kl_recovered",
        "function_kl_recovery_fraction", "function_agreement_noop",
        "function_agreement_pfm", "function_agreement_recovered",
        "function_logit_correlation_noop", "function_logit_correlation_pfm",
        "score_improves_but_function_kl_does_not",
        "shared_hash_exact", "peer_output_hash_exact", "run_dir",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for cell in cells:
            writer.writerow({key: cell.get(key) for key in columns})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cells_csv", type=Path)
    args = parser.parse_args()
    output = args.output or args.batch_root / "drift_census_summary.json"
    cells_csv = args.cells_csv or args.batch_root / "drift_census_cells.csv"
    result = aggregate(args.batch_root)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_cells_csv(cells_csv, result["cells"])
    print(json.dumps({
        "status": result["status"],
        "cell_count": result["cell_count"],
        "prevalence": result["prevalence"],
        "association": result["drift_recovery_association"],
        "output": str(output),
        "cells_csv": str(cells_csv),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
