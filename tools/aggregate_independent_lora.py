#!/usr/bin/env python3
"""Aggregate Frozen Independent Task LoRA against locked PFM/DER++ controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Dict, Mapping


SEEDS = (42, 43)
ARMS = ("total_param_matched", "active_rank_matched")
STEPS = (0, 256, 512, 1024, 2048)


def load(path: Path) -> dict:
    value = json.loads(path.read_text())
    if value.get("status") != "completed":
        raise RuntimeError(f"incomplete artifact: {path}")
    return value


def endpoint(summary: Mapping[str, object]) -> float:
    return float(summary["interference"]["2048"]["active_accuracy"])


def peer_mean(summary: Mapping[str, object]) -> float:
    return float(summary["non_qnli_final"]["paper_average"])


def retention_auc(summary: Mapping[str, object]) -> float:
    values = [float(summary["post_initial_training"]["active_accuracy"])]
    values.extend(float(summary["interference"][str(step)]["active_accuracy"]) for step in STEPS[1:])
    area = 0.0
    for left, right, x0, x1 in zip(values[:-1], values[1:], STEPS[:-1], STEPS[1:]):
        area += 0.5 * (left + right) * (x1 - x0)
    return area / STEPS[-1]


def pfm_auc(summary: Mapping[str, object]) -> float:
    values = [float(summary["initial"]["active_accuracy"])]
    values.extend(float(summary["interference"][str(step)]["active_accuracy"]) for step in STEPS[1:])
    area = 0.0
    for left, right, x0, x1 in zip(values[:-1], values[1:], STEPS[:-1], STEPS[1:]):
        area += 0.5 * (left + right) * (x1 - x0)
    return area / STEPS[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--independent_root", required=True)
    parser.add_argument("--pfm_root", required=True)
    parser.add_argument("--der_summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    independent_root = Path(args.independent_root)
    pfm_root = Path(args.pfm_root)
    records: Dict[str, Dict[str, dict]] = {arm: {} for arm in ARMS}
    pfm_records: Dict[str, dict] = {}
    for seed in SEEDS:
        pfm_records[str(seed)] = load(pfm_root / f"seed{seed}" / "private_kd" / "summary.json")
        for arm in ARMS:
            summary = load(independent_root / f"seed{seed}" / arm / "summary.json")
            if not summary["integrity"]["all_audits_passed"]:
                raise RuntimeError(f"independent audit failed seed={seed} arm={arm}")
            records[arm][str(seed)] = summary

    der = json.loads(Path(args.der_summary).read_text())
    table = {}
    for arm in ARMS:
        table[arm] = {
            "by_seed": {
                str(seed): {
                    "target_endpoint": endpoint(records[arm][str(seed)]),
                    "target_auc": retention_auc(records[arm][str(seed)]),
                    "peer_mean": peer_mean(records[arm][str(seed)]),
                    "trainable_parameters": int(records[arm][str(seed)]["resource_accounting"]["trainable_parameter_count"]),
                    "replay_or_anchor_bytes": 0,
                }
                for seed in SEEDS
            }
        }
        table[arm]["mean"] = {
            key: mean(table[arm]["by_seed"][str(seed)][key] for seed in SEEDS)
            for key in ("target_endpoint", "target_auc", "peer_mean", "trainable_parameters")
        }

    table["pfm_kd"] = {
        "by_seed": {
            str(seed): {
                "target_endpoint": endpoint(pfm_records[str(seed)]),
                "target_auc": pfm_auc(pfm_records[str(seed)]),
                "peer_mean": peer_mean(pfm_records[str(seed)]),
            }
            for seed in SEEDS
        }
    }
    table["pfm_kd"]["mean"] = {
        key: mean(table["pfm_kd"]["by_seed"][str(seed)][key] for seed in SEEDS)
        for key in ("target_endpoint", "target_auc", "peer_mean")
    }

    total = table["total_param_matched"]["mean"]
    upper = table["active_rank_matched"]["mean"]
    pfm = table["pfm_kd"]["mean"]
    deltas = {
        "total_minus_pfm_target": total["target_endpoint"] - pfm["target_endpoint"],
        "total_minus_pfm_auc": total["target_auc"] - pfm["target_auc"],
        "total_minus_pfm_peer": total["peer_mean"] - pfm["peer_mean"],
        "upper_minus_pfm_target": upper["target_endpoint"] - pfm["target_endpoint"],
        "upper_minus_pfm_peer": upper["peer_mean"] - pfm["peer_mean"],
        "upper_vs_total_parameter_ratio": upper["trainable_parameters"] / total["trainable_parameters"],
    }
    total_matches_target = deltas["total_minus_pfm_target"] >= -0.005
    total_matches_peers = deltas["total_minus_pfm_peer"] >= -0.005
    pfm_transfer = deltas["total_minus_pfm_target"] <= 0.005 and deltas["total_minus_pfm_peer"] <= -0.01
    upper_matches = deltas["upper_minus_pfm_target"] >= -0.005 and deltas["upper_minus_pfm_peer"] >= -0.005
    if total_matches_target and total_matches_peers:
        decision = "independent_total_budget_dominates_or_matches_pfm"
    elif pfm_transfer:
        decision = "pfm_transfer_advantage_supported"
    elif upper_matches:
        decision = "pfm_storage_tradeoff_supported"
    else:
        decision = "mixed_pareto_inconclusive"

    result = {
        "status": "completed",
        "claim_scope": "two-seed QNLI initial_training-to-interference comparison only",
        "decision": decision,
        "table": table,
        "deltas": deltas,
        "locked_derpp_context": {
            "decision": der.get("decision"),
            "source": str(Path(args.der_summary)),
        },
        "scientific_interpretation_authorized": True,
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
