#!/usr/bin/env python3
"""Aggregate the locked two-scenario Llama-3.1 PFM replication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


SEEDS = (42, 43)
MODEL_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def final_step(payload: dict) -> str:
    return str(max(map(int, payload["interference"])))


def qnli_point(payload: dict, arm: str) -> dict:
    step = final_step(payload)
    endpoint = payload["interference"][step]
    initial_training = payload.get("post_initial_training", payload.get("initial"))
    target = float(endpoint["active_accuracy"])
    peer_average = float(payload["non_qnli_final"]["paper_average"])
    resource = payload.get("resource_accounting", {})
    maintenance = payload.get("maintenance", {})
    return {
        "arm": arm,
        "post_initial_training_target": float(initial_training["active_accuracy"]),
        "endpoint_target": target,
        "forgetting": float(initial_training["active_accuracy"]) - target,
        "target_private_knockout": float(endpoint["private_knockout_accuracy"]),
        "peer_average": peer_average,
        "peer_scores": payload["non_qnli_final"]["paper_scores"],
        "resources": {
            "extra_replay_rows": int(resource.get("total_replay_rows", maintenance.get("updates", 0) * 32)),
            "extra_replay_events": int(resource.get("total_replay_events", maintenance.get("updates", 0))),
            "stored_tensor_bytes": int(resource.get("buffer_tensor_bytes", 0)),
            "wall_seconds": resource.get("wall_seconds"),
            "peak_cuda_allocated_bytes": resource.get("cuda_peak_allocated_bytes"),
        },
    }


def qnli_seed(root: Path, seed: int) -> dict:
    source = load(root / f"seed{seed}" / "sequential" / "retention_results.json")
    pfm = load(root / f"seed{seed}" / "pfm_kd" / "summary.json")
    der = load(root / f"seed{seed}" / "derpp_budget_matched" / "summary.json")
    points = {
        "sequential_no_maintenance": qnli_point(source, "sequential_no_maintenance"),
        "pfm_kd": qnli_point(pfm, "pfm_kd"),
        "derpp_budget_matched": qnli_point(der, "derpp_budget_matched"),
    }
    seq = points["sequential_no_maintenance"]
    candidate = points["pfm_kd"]
    replay = points["derpp_budget_matched"]
    return {
        "points": points,
        "deltas": {
            "pfm_minus_sequential_target": candidate["endpoint_target"] - seq["endpoint_target"],
            "pfm_minus_derpp_target": candidate["endpoint_target"] - replay["endpoint_target"],
            "pfm_minus_sequential_peer_average": candidate["peer_average"] - seq["peer_average"],
            "pfm_minus_derpp_peer_average": candidate["peer_average"] - replay["peer_average"],
        },
        "integrity": {
            "source_seed": int(source["seed"]) == seed,
            "pfm_status": pfm["status"] == "completed",
            "der_status": der["status"] == "completed",
            "pfm_stream_match": bool(pfm["integrity"]["main_stream_hash_match"]),
            "der_stream_match": bool(der["integrity"]["stream_manifest"]["overwrite"]["hash_match"]),
            "der_audits": bool(der["integrity"]["all_audits_passed"]),
        },
    }


def tweeteval_seed(root: Path, seed: int) -> dict:
    seed_summary = load(root / f"seed{seed}" / "seed_summary.json")
    if seed_summary["model_revision"] != MODEL_REVISION:
        raise RuntimeError("TweetEval model revision drift")
    points = seed_summary["arms"]
    seq = points["sequential_no_maintenance"]
    candidate = points["pfm_kd"]
    replay = points["derpp_budget_matched"]
    arm_payloads = {
        arm: load(root / f"seed{seed}" / "arms" / arm / "summary.json")
        for arm in points
    }
    integrity = {
        arm: (
            payload["status"] == "completed"
            and payload["model_revision"] == MODEL_REVISION
            and payload["integrity"]["same_parent"] is True
            and payload["integrity"]["target_absent_from_overwrite"] is True
        )
        for arm, payload in arm_payloads.items()
    }
    integrity["pfm_private_isolation"] = (
        arm_payloads["pfm_kd"]["integrity"]["pfm_isolation_audit"][
            "forbidden_parameter_max_abs_delta"
        ]
        == 0.0
    )
    integrity["der_two_draws"] = (
        arm_payloads["derpp_budget_matched"]["integrity"]["derpp_draw_count"]
        == arm_payloads["derpp_budget_matched"]["integrity"][
            "derpp_expected_draw_count"
        ]
    )
    return {
        "points": points,
        "deltas": {
            "pfm_minus_sequential_target": candidate["endpoint_target"] - seq["endpoint_target"],
            "pfm_minus_derpp_target": candidate["endpoint_target"] - replay["endpoint_target"],
            "pfm_minus_sequential_peer_delta": candidate["peer_delta_mean"] - seq["peer_delta_mean"],
            "pfm_minus_derpp_peer_delta": candidate["peer_delta_mean"] - replay["peer_delta_mean"],
        },
        "integrity": integrity,
    }


def scenario_aggregate(seed_payloads: dict[str, dict]) -> dict:
    target_deltas = [
        seed_payloads[str(seed)]["deltas"]["pfm_minus_sequential_target"]
        for seed in SEEDS
    ]
    pfm_der_deltas = [
        seed_payloads[str(seed)]["deltas"]["pfm_minus_derpp_target"]
        for seed in SEEDS
    ]
    return {
        "mean_pfm_minus_sequential_target": mean(target_deltas),
        "pfm_improves_retention_both_seeds": all(delta > 0 for delta in target_deltas),
        "mean_pfm_minus_derpp_target": mean(pfm_der_deltas),
        "pfm_minus_derpp_same_sign": all(delta >= 0 for delta in pfm_der_deltas)
        or all(delta <= 0 for delta in pfm_der_deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qnli_root", type=Path, required=True)
    parser.add_argument("--tweeteval_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    qnli = {str(seed): qnli_seed(args.qnli_root, seed) for seed in SEEDS}
    tweet = {str(seed): tweeteval_seed(args.tweeteval_root, seed) for seed in SEEDS}
    all_integrity = all(
        all(bool(value) for value in payload["integrity"].values())
        for scenario in (qnli, tweet)
        for payload in scenario.values()
    )
    qnli_aggregate = scenario_aggregate(qnli)
    tweet_aggregate = scenario_aggregate(tweet)
    both_scenarios = (
        qnli_aggregate["pfm_improves_retention_both_seeds"]
        and tweet_aggregate["pfm_improves_retention_both_seeds"]
    )
    if not all_integrity:
        decision = "invalid_integrity_failure"
    elif both_scenarios:
        decision = "llama31_backbone_replication_pass"
    else:
        decision = "llama31_backbone_replication_not_established"
    result = {
        "status": "completed",
        "model_revision": MODEL_REVISION,
        "decision": decision,
        "integrity_pass": all_integrity,
        "scenarios": {
            "qnli": {"seeds": qnli, "aggregate": qnli_aggregate},
            "tweeteval_emotion": {"seeds": tweet, "aggregate": tweet_aggregate},
        },
        "claim_limit": "Two controlled initial_training-to-overwrite scenarios on Llama-3.1-8B; target/peer/cost Pareto comparison, not static benchmark superiority.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
