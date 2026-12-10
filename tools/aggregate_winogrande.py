#!/usr/bin/env python3
"""Aggregate the three-seed WinoGrande formal PFM confirmation."""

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

from pfm.winogrande_protocol import (  # noqa: E402
    SEEDS,
    SOURCE_ARMS,
    formal_gate,
    source_competence_gate,
)


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def target(summary: dict) -> float:
    return float(summary["target"]["active_phrase_accuracy"])


def peer(summary: dict) -> float:
    return float(summary["peer_final"]["phrase_macro"])


def _source_summary_path(
    seed: int,
    source: dict[str, dict],
    explicit_paths: dict[int, Path] | None,
) -> Path | None:
    if explicit_paths is not None and seed in explicit_paths:
        return explicit_paths[seed]
    embedded = source["no_maintenance"]["source"].get("source_summary")
    if embedded:
        return Path(embedded)
    historical = source["no_maintenance"]["source"].get("summary")
    if historical:
        return Path(historical)
    return None


def _source_gate(
    seed: int,
    source: dict[str, dict],
    explicit_paths: dict[int, Path] | None,
) -> dict:
    if explicit_paths is not None and seed in explicit_paths:
        path = explicit_paths[seed]
        if not path.is_file():
            return {
                "passed": False,
                "status": "missing_source_competence_artifact",
                "artifact": str(path),
            }
        payload = load(path)
        gate = source_competence_gate(payload)
        gate["artifact"] = str(path)
        gate["seed_matches"] = int(payload.get("seed", seed)) == seed
        gate["target_matches"] = payload.get("target", "winogrande") == "winogrande"
        gate["passed"] = bool(
            gate["passed"] and gate["seed_matches"] and gate["target_matches"]
        )
        if not gate["passed"] and gate["status"] == "source_competence_passed":
            gate["status"] = "source_identity_mismatch"
        return gate
    embedded = source["no_maintenance"]["source"].get("source_competence")
    if embedded is not None:
        gate = dict(embedded)
        gate["artifact"] = "embedded_in_full_eval_summary"
        return gate
    path = _source_summary_path(seed, source, explicit_paths)
    if path is None or not path.is_file():
        return {
            "passed": False,
            "status": "missing_source_competence_artifact",
            "artifact": str(path) if path is not None else None,
        }
    payload = load(path)
    gate = source_competence_gate(payload)
    gate["artifact"] = str(path)
    return gate


def _mean_points(per_seed: dict, seeds: list[int]) -> dict:
    means = {}
    if not seeds:
        return means
    for arm in (*SOURCE_ARMS, "derpp_budget_matched"):
        means[arm] = {
            metric: float(
                np.mean(
                    [
                        per_seed[str(seed)]["same_parent_points"][arm][metric]
                        for seed in seeds
                    ]
                )
            )
            for metric in ("target", "peer_mean")
        }
    means["independent_total_matched"] = {
        metric: float(
            np.mean(
                [
                    per_seed[str(seed)]["end_to_end_isolation"][
                        "independent_total_matched"
                    ][metric]
                    for seed in seeds
                ]
            )
        )
        for metric in ("target", "post_initial_training_target", "peer_mean")
    }
    return means


def aggregate(
    seed_dirs: dict[int, Path],
    source_summaries: dict[int, Path] | None = None,
    *,
    seeds: tuple[int, ...] = SEEDS,
) -> dict:
    seeds = tuple(int(seed) for seed in seeds)
    if set(seed_dirs) != set(seeds):
        raise ValueError(f"seed directory keys must equal {seeds}")
    per_seed = {}
    gate_rows = {}
    missing = []
    for seed in seeds:
        root = seed_dirs[seed]
        paths = {
            **{
                arm: root / "full_eval" / arm / "summary.json"
                for arm in SOURCE_ARMS
            },
            "derpp_budget_matched": root / "derpp_budget_matched" / "summary.json",
            "independent_total_matched": root
            / "independent_total_matched"
            / "summary.json",
        }
        for path in paths.values():
            if not path.is_file():
                missing.append(str(path))
        if any(not path.is_file() for path in paths.values()):
            continue
        rows = {arm: load(path) for arm, path in paths.items()}
        source = {arm: rows[arm] for arm in SOURCE_ARMS}
        derpp = rows["derpp_budget_matched"]
        independent = rows["independent_total_matched"]
        if not all(item["integrity"]["source_integrity_passed"] for item in source.values()):
            raise RuntimeError(f"seed {seed} source integrity failed")
        if derpp["integrity"].get("all_audits_passed") is not True:
            raise RuntimeError(f"seed {seed} DER++ audit failed")
        if independent["integrity"].get("all_audits_passed") is not True:
            raise RuntimeError(f"seed {seed} Independent LoRA audit failed")
        target_hashes = {
            item["integrity"]["target_row_sha256"] for item in source.values()
        }
        target_hashes.add(derpp["target"]["row_sha256"])
        target_hashes.add(independent["final_target"]["row_sha256"])
        if len(target_hashes) != 1:
            raise RuntimeError(f"seed {seed} target row-universe mismatch")
        if any(item["integrity"]["target_rows"] != 1267 for item in source.values()):
            raise RuntimeError(f"seed {seed} source full validation mismatch")
        parent_hashes = {
            source[arm]["source"]["parent_sha256"] for arm in SOURCE_ARMS
        }
        parent_hashes.add(derpp["parent"]["checkpoint_sha256"])
        if len(parent_hashes) != 1:
            raise RuntimeError(f"seed {seed} same-parent hash mismatch")
        stream_hashes = {
            source[arm]["source"]["interference_stream_sha256"]
            for arm in SOURCE_ARMS
        }
        stream_hashes.add(derpp["stream"]["interference_stream_sha256"])
        if len(stream_hashes) != 1:
            raise RuntimeError(f"seed {seed} stream mismatch")
        noop_hash = source["no_maintenance"]["source"]["non_target_adapter_sha256"]
        pfm_hash = source["private_kd"]["source"]["non_target_adapter_sha256"]
        structural_no_harm = noop_hash == pfm_hash
        peer_equal = source["no_maintenance"]["peer_final"]["phrase_scores"] == source[
            "private_kd"
        ]["peer_final"]["phrase_scores"]
        structural_no_harm = structural_no_harm and peer_equal
        source_gate = _source_gate(seed, source, source_summaries)
        points = {
            arm: {"target": target(source[arm]), "peer_mean": peer(source[arm])}
            for arm in SOURCE_ARMS
        }
        points["derpp_budget_matched"] = {
            "target": target(derpp),
            "peer_mean": peer(derpp),
        }
        independent_point = {
            "target": float(independent["final_target"]["accuracy"]),
            "post_initial_training_target": float(
                independent["post_initial_training"]["accuracy"]
            ),
            "peer_mean": float(independent["peer_final"]["phrase_macro"]),
            "parameter_ratio_vs_shared_private_lora": float(
                independent["parameter_accounting"][
                    "total_parameter_ratio_vs_source"
                ]
            ),
        }
        seed_gate_row = {
            "noop_target": points["no_maintenance"]["target"],
            "pfm_target": points["private_kd"]["target"],
            "shuffled_target": points["shuffled_private_kd"]["target"],
            "derpp_target": points["derpp_budget_matched"]["target"],
            "pfm_peer": points["private_kd"]["peer_mean"],
            "derpp_peer": points["derpp_budget_matched"]["peer_mean"],
            "pfm_structural_peer_no_harm": structural_no_harm,
        }
        gate_rows[seed] = seed_gate_row
        per_seed[str(seed)] = {
            "interpretation_status": (
                "retention_interpretable"
                if source_gate["passed"]
                else "initial_training_gate_blocked"
            ),
            "source_competence": source_gate,
            "same_parent_points": points,
            "end_to_end_isolation": {
                "independent_total_matched": independent_point
            },
            "structural_peer_no_harm": structural_no_harm,
            "resource_accounting": {
                "derpp": derpp["resource_accounting"],
                "independent": independent["resource_accounting"],
                "independent_parameters": independent["parameter_accounting"],
            },
        }

    artifacts_complete = not missing and set(gate_rows) == set(seeds)
    valid_seeds = [
        seed
        for seed in seeds
        if str(seed) in per_seed and per_seed[str(seed)]["source_competence"]["passed"]
    ]
    blocked_seeds = [seed for seed in seeds if seed not in valid_seeds]
    source_gate_passed = artifacts_complete and not blocked_seeds
    gate = formal_gate(gate_rows, seeds=seeds) if source_gate_passed else None
    historical_gate = (
        formal_gate(gate_rows, seeds=seeds) if artifacts_complete else None
    )
    means = _mean_points(per_seed, list(seeds)) if source_gate_passed else {}
    descriptive_valid_seed_means = _mean_points(per_seed, valid_seeds)
    passed = bool(source_gate_passed and gate and gate["passed"])
    if not artifacts_complete:
        status = "pending"
        decision = "wait_for_artifacts"
    elif blocked_seeds:
        status = "blocked_source_competence"
        decision = "blocked_by_initial_training_gate"
    else:
        status = "complete"
        decision = (
            "authorize_winogrande_main_paper_result"
            if passed
            else "retain_as_supporting_or_negative_result"
        )
    return {
        "experiment": "winogrande_formal_confirmation",
        "seeds": list(seeds),
        "status": status,
        "passed": passed,
        "decision": decision,
        "primary_gate": gate,
        "source_competence_gate": {
            "passed": source_gate_passed,
            "valid_seeds": valid_seeds,
            "blocked_seeds": blocked_seeds,
            "rule": (
                "Retention is interpretable only after post-initial_training accuracy "
                ">=0.65, initial_training gain >=0.05, and both train-only source "
                "fold accuracies >=0.65."
            ),
        },
        "historical_preregistered_gate_analysis_only": historical_gate,
        "means": means,
        "source_valid_seed_means_analysis_only": descriptive_valid_seed_means,
        "per_seed": per_seed,
        "missing_artifacts": missing,
        "row_universe": {
            "target": "all 1267 locked labeled WinoGrande validation rows",
            "peers": "fixed first 250 labeled rows per peer task",
        },
        "provenance_note": (
            "Independent LoRA is an end-to-end separate-architecture tier and "
            "is not included in the same-parent pass/fail gate. A seed that "
            "fails source competence is excluded from retention aggregation, "
            "but the remaining seeds cannot be promoted to a retroactive formal pass."
        ),
    }


def write_table(
    result: dict,
    path: Path,
    *,
    seeds: tuple[int, ...] = SEEDS,
) -> None:
    if result["status"] == "pending":
        return
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed", "source_competence_passed", "interpretation_status",
                "provenance_tier", "arm", "target_accuracy", "peer_mean",
            ]
        )
        for seed in seeds:
            item = result["per_seed"][str(seed)]
            for arm, point in item["same_parent_points"].items():
                writer.writerow(
                    [
                        seed, item["source_competence"]["passed"],
                        item["interpretation_status"], "same_parent", arm,
                        point["target"], point["peer_mean"],
                    ]
                )
            point = item["end_to_end_isolation"]["independent_total_matched"]
            writer.writerow(
                [
                    seed,
                    item["source_competence"]["passed"],
                    item["interpretation_status"],
                    "end_to_end_separate",
                    "independent_total_matched",
                    point["target"],
                    point["peer_mean"],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    for seed in SEEDS:
        parser.add_argument(f"--seed{seed}", type=Path, required=True)
        parser.add_argument(f"--source{seed}", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_summaries = {
        seed: getattr(args, f"source{seed}")
        for seed in SEEDS
        if getattr(args, f"source{seed}") is not None
    }
    result = aggregate(
        {seed: getattr(args, f"seed{seed}") for seed in SEEDS},
        source_summaries or None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_table(result, args.output.with_suffix(".csv"), seeds=SEEDS)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
