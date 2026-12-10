#!/usr/bin/env python3
"""Verify included aggregates without model or dataset access."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "artifacts"


def require_close(actual: float, expected: float, label: str, atol: float = 1e-10) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=atol):
        raise RuntimeError(f"{label} mismatch: expected {expected}, found {actual}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Unexpected Boolean value: {value}")
    return normalized == "true"


def verify_checksums() -> int:
    checksum_path = ROOT / "ARTIFACTS.sha256"
    checked = 0
    for line in checksum_path.read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = ROOT / relative.strip()
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {relative}")
        checked += 1
    return checked


def verify_census() -> None:
    path = ARTIFACT_ROOT / "tweeteval" / "census" / "cells.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    tasks = {"emotion", "hate", "irony", "offensive", "sentiment", "stance"}
    seeds = {"42", "43", "44"}
    mixtures = {"proportional", "uniform"}
    observed = {(row["target"], row["seed"], row["mixture"]) for row in rows}
    expected = {
        (task, seed, mixture)
        for task in tasks
        for seed in seeds
        for mixture in mixtures
    }
    if len(rows) != 36 or observed != expected:
        raise RuntimeError("TweetEval census coverage mismatch")

    competent = [row for row in rows if as_bool(row["source_competent"])]
    harmful = [
        row for row in competent if as_bool(row["confirmed_persistent_harm"])
    ]
    if len(competent) != 30 or len(harmful) != 28:
        raise RuntimeError("TweetEval census count mismatch")
    for mixture in mixtures:
        count = sum(row["mixture"] == mixture for row in harmful)
        if count != 14:
            raise RuntimeError(f"Unexpected harmful-cell count for {mixture}")
    if {row["target"] for row in harmful} != tasks:
        raise RuntimeError("Not every TweetEval target contributes harmful cells")
    if not all(float(row["pfm_endpoint"]) > float(row["noop_endpoint"]) for row in harmful):
        raise RuntimeError("PFM does not improve every confirmed harmful cell")


def verify_memory_curve() -> None:
    path = ARTIFACT_ROOT / "qnli" / "memory" / "per_seed.csv"
    with path.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["study"] == "memory_curve" and row["arm"] == "private_kd"
        ]
    observed = {(int(row["anchor_rows"]), int(row["seed"])) for row in rows}
    expected = {
        (size, seed)
        for size in (16, 64, 256, 1024)
        for seed in (42, 43, 44)
    }
    if len(rows) != 12 or observed != expected:
        raise RuntimeError("QNLI memory-curve coverage mismatch")


def verify_cumulative_tweeteval() -> None:
    root = ARTIFACT_ROOT / "tweeteval" / "cumulative_pfm"
    payload = json.loads((root / "summary.json").read_text())
    if (
        payload.get("status") != "complete"
        or payload.get("seeds") != [42, 43, 44]
        or payload.get("runtime_gates_passed_all_seeds") is not True
    ):
        raise RuntimeError("Cumulative TweetEval aggregate did not pass")
    expected_order = [
        "emotion",
        "hate",
        "irony",
        "offensive",
        "sentiment",
        "stance",
    ]
    if payload.get("task_order") != expected_order:
        raise RuntimeError("Cumulative TweetEval task order mismatch")
    audit = json.loads((root / "runtime_gates.json").read_text())
    gates = audit.get("runtime_gates", {})
    if (
        audit.get("status") != "passed"
        or audit.get("smoke") is not False
        or audit.get("seeds") != [42, 43, 44]
        or not all(gates.values())
    ):
        raise RuntimeError("Cumulative TweetEval formal runtime gates failed")

    no_maintenance = payload["arms"]["no_maintenance"]
    cumulative = payload["arms"]["cumulative_pfm_kd"]
    require_close(
        no_maintenance["final_average_task_performance"]["mean"],
        0.7242451439428205,
        "Cumulative TweetEval no-maintenance final average",
    )
    require_close(
        cumulative["final_average_task_performance"]["mean"],
        0.7888082432915614,
        "Cumulative TweetEval PFM final average",
    )
    require_close(
        no_maintenance["average_forgetting"]["mean"],
        0.09816085247395218,
        "Cumulative TweetEval no-maintenance forgetting",
    )
    require_close(
        cumulative["average_forgetting"]["mean"],
        0.021612567399939008,
        "Cumulative TweetEval PFM forgetting",
    )
    require_close(
        cumulative["maintenance_backward_calls"]["mean"],
        480.0,
        "Cumulative TweetEval maintenance calls",
    )
    require_close(
        cumulative["anchor_rows_total"]["mean"],
        1536.0,
        "Cumulative TweetEval stored rows",
    )


def verify_summaries() -> None:
    frozen = json.loads(
        (ARTIFACT_ROOT / "qnli" / "frozen_shared" / "summary.json").read_text()
    )
    if frozen.get("status") != "complete" or frozen.get("passed") is not True:
        raise RuntimeError("Frozen-shared summary did not pass")

    locality_controls = json.loads(
        (ARTIFACT_ROOT / "qnli" / "locality_controls" / "summary.json").read_text()
    )
    if (
        locality_controls.get("status") != "complete"
        or locality_controls.get("completed_cells") != 9
        or locality_controls.get("missing_cells")
    ):
        raise RuntimeError("QNLI locality-control summary is incomplete")

    private_variants = json.loads(
        (ARTIFACT_ROOT / "qnli" / "private_variants" / "summary.json").read_text()
    )
    if (
        private_variants.get("status") != "completed"
        or private_variants.get("completed_cells") != 9
    ):
        raise RuntimeError("Private-variant summary is incomplete")

    winogrande = json.loads(
        (ARTIFACT_ROOT / "winogrande" / "three_seed_summary.json").read_text()
    )
    if winogrande.get("status") != "complete" or winogrande.get("passed") is not True:
        raise RuntimeError("WinoGrande three-seed summary did not pass")


def verify_rank_allocations() -> None:
    path = ARTIFACT_ROOT / "qnli" / "rank_allocations" / "summary.json"
    payload = json.loads(path.read_text())
    rows = payload.get("cells", [])
    observed = {
        (row["ratio_id"], int(row["seed"]))
        for row in rows
    }
    expected = {
        (ratio, seed)
        for ratio in ("r2_p2", "r1_p4")
        for seed in (42, 43, 44)
    }
    if payload.get("status") != "completed" or len(rows) != 6 or observed != expected:
        raise RuntimeError("QNLI rank-allocation coverage mismatch")
    if not all(float(row["pfm_gain"]) > 0 for row in rows):
        raise RuntimeError("A QNLI rank-allocation run lacks positive recovery")


def verify_supplementary_controls() -> None:
    topology = json.loads(
        (
            ARTIFACT_ROOT
            / "qnli"
            / "published_mtl_lora"
            / "summary.json"
        ).read_text()
    )
    rows = topology.get("rows", [])
    coverage = {(row["mode"], int(row["seed"])) for row in rows}
    expected = {
        (mode, seed)
        for mode in ("train", "frozen")
        for seed in (42, 43, 44)
    }
    if (
        topology.get("status") != "complete"
        or topology.get("all_six_complete") is not True
        or topology.get("paired_stream_hashes_match") is not True
        or coverage != expected
    ):
        raise RuntimeError("Published MTL-LoRA topology aggregate is incomplete")
    require_close(
        topology["train"]["post_stream_accuracy"],
        0.7068684895833334,
        "Published-topology trainable-shared QNLI",
    )
    require_close(
        topology["train"]["later_task_average"],
        0.7917311833523111,
        "Published-topology trainable-shared later-task mean",
    )
    require_close(
        topology["frozen"]["post_stream_accuracy"],
        0.93994140625,
        "Published-topology frozen-shared QNLI",
    )
    require_close(
        topology["frozen"]["later_task_average"],
        0.5803848600986112,
        "Published-topology frozen-shared later-task mean",
    )

    rollback = json.loads(
        (ARTIFACT_ROOT / "qnli" / "global_rollback" / "summary.json").read_text()
    )
    if (
        rollback.get("status") != "completed"
        or rollback.get("seeds") != [42, 43, 44]
        or not all(rollback.get("integrity", {}).values())
    ):
        raise RuntimeError("Global rollback aggregate did not pass")
    require_close(
        rollback["target"]["S0_rollback_accuracy"]["mean"],
        0.9373372395833334,
        "Global rollback QNLI",
    )
    require_close(
        rollback["target"]["S0_rollback_agreement"]["mean"],
        1.0,
        "Global rollback agreement",
    )
    require_close(
        rollback["later_tasks"]["S0_rollback_mean"]["mean"],
        0.3602516794246404,
        "Global rollback later-task mean",
    )

    timing = json.loads(
        (
            ARTIFACT_ROOT
            / "qnli"
            / "equal_budget_timing"
            / "summary.json"
        ).read_text()
    )
    expected_points = {
        "timing_e1_u32",
        "timing_e4_u8",
        "timing_e8_u4",
        "timing_e32_u1",
    }
    if (
        timing.get("status") != "complete"
        or timing.get("seeds") != [42, 43, 44]
        or timing.get("paired_identity_checks_passed_all_seeds") is not True
        or set(timing.get("points", {})) != expected_points
    ):
        raise RuntimeError("Equal-budget timing aggregate is incomplete")
    budget = timing["fixed_budget"]
    if (
        budget["maintenance_optimizer_updates"] != 32
        or budget["maintenance_example_presentations"] != 1024
        or budget["maintenance_backward_calls"] != 128
    ):
        raise RuntimeError("Equal-budget timing work is not fixed")
    endpoints = {
        key: value["final_accuracy"]["mean"]
        for key, value in timing["points"].items()
    }
    require_close(
        max(endpoints.values()) - min(endpoints.values()),
        0.00390625,
        "Equal-budget timing endpoint range",
    )
    aucs = {
        key: value["retention_auc"]["mean"]
        for key, value in timing["points"].items()
    }
    if max(aucs, key=aucs.get) != "timing_e4_u8":
        raise RuntimeError("Equal-budget timing AUC ordering mismatch")


def verify_new_controls() -> None:
    parameter_set = json.loads(
        (
            ARTIFACT_ROOT
            / "qnli"
            / "pfm_kd_parameter_set"
            / "per_seed.json"
        ).read_text()
    )
    rows = parameter_set.get("rows", [])
    core = {
        (row["arm"], int(row["seed"]))
        for row in rows
        if row["arm"] in {"private_kd", "all_peft_kd"}
    }
    expected = {
        (arm, seed)
        for arm in ("private_kd", "all_peft_kd")
        for seed in (42, 43, 44)
    }
    if parameter_set.get("status") != "complete" or core != expected:
        raise RuntimeError("PFM-KD updated-parameter-set coverage mismatch")
    private = [row for row in rows if row["arm"] == "private_kd"]
    all_peft = [row for row in rows if row["arm"] == "all_peft_kd"]
    if not all(row["maintenance_peer_max_abs_logit_delta"] == 0 for row in private):
        raise RuntimeError("Private PFM does not have exact maintenance locality")
    if not all(row["maintenance_peer_max_abs_logit_delta"] > 0 for row in all_peft):
        raise RuntimeError("All-PEFT PFM lacks the expected peer-output change")
    private_mean = sum(float(row["target_accuracy"]) for row in private) / len(private)
    all_peft_mean = sum(float(row["target_accuracy"]) for row in all_peft) / len(all_peft)
    require_close(private_mean, 0.9251302083333334, "Private PFM target mean")
    require_close(all_peft_mean, 0.9319661458333334, "All-PEFT PFM target mean")
    require_close(
        all_peft_mean - private_mean,
        0.0068359375,
        "All-PEFT minus private PFM target difference",
    )

    der = json.loads(
        (ARTIFACT_ROOT / "qnli" / "der_parameter_set" / "summary.json").read_text()
    )
    if set(der.get("arms", {})) != {"private_der", "all_peft_der"}:
        raise RuntimeError("DER updated-parameter-set aggregate is incomplete")
    for arm in der["arms"].values():
        if arm.get("seeds") != [42, 43, 44]:
            raise RuntimeError("DER updated-parameter-set seed coverage mismatch")
    require_close(
        der["arms"]["private_der"]["target_accuracy"]["mean"],
        0.91357421875,
        "Private DER target mean",
    )
    require_close(
        der["arms"]["all_peft_der"]["target_accuracy"]["mean"],
        0.9270833333333334,
        "All-PEFT DER target mean",
    )

    olora = json.loads(
        (ARTIFACT_ROOT / "qnli" / "olora" / "summary.json").read_text()
    )
    if (
        olora.get("method") != "O-LoRA"
        or olora.get("integrity", {}).get("all_three_seeds_present") is not True
        or olora.get("integrity", {}).get("all_audits_passed") is not True
    ):
        raise RuntimeError("O-LoRA aggregate did not pass")
    require_close(
        olora["aggregate"]["endpoint_qnli"]["mean"],
        0.9099934895833334,
        "O-LoRA endpoint QNLI mean",
    )
    require_close(
        olora["aggregate"]["forgetting"]["mean"],
        0.021809895833333332,
        "O-LoRA forgetting mean",
    )

    independent = json.loads(
        (ARTIFACT_ROOT / "qnli" / "independent_lora" / "summary.json").read_text()
    )
    if (
        independent.get("status") != "completed"
        or independent.get("decision") != "mixed_pareto_inconclusive"
        or set(independent.get("table", {}).get("total_param_matched", {}).get("by_seed", {}))
        != {"42", "43"}
    ):
        raise RuntimeError("Independent-LoRA aggregate identity or coverage mismatch")

    full_data = json.loads(
        (
            ARTIFACT_ROOT
            / "tweeteval"
            / "full_data_private_ce"
            / "summary.json"
        ).read_text()
    )
    if (
        full_data.get("status") != "complete"
        or full_data.get("seeds") != [42, 43, 44]
        or full_data.get("all_seeds_exact_peer_invariance") is not True
    ):
        raise RuntimeError("Full-data private-CE aggregate did not pass")
    require_close(
        full_data["metrics"]["full_data_private_ce_test_macro_f1"]["mean"],
        0.8266347158763319,
        "Full-data private-CE test macro-F1 mean",
    )
    require_close(
        full_data["metrics"]["example_presentations"]["mean"],
        3257.0,
        "Full-data private-CE example presentation",
    )


def verify_llama3_1() -> None:
    payload = json.loads(
        (ARTIFACT_ROOT / "llama3_1_replication" / "summary.json").read_text()
    )
    if (
        payload.get("status") != "completed"
        or payload.get("integrity_pass") is not True
        or payload.get("decision") != "llama31_backbone_replication_not_established"
    ):
        raise RuntimeError("Llama-3.1 aggregate status mismatch")
    scenarios = payload.get("scenarios", {})
    if set(scenarios) != {"qnli", "tweeteval_emotion"}:
        raise RuntimeError("Llama-3.1 scenario coverage mismatch")
    for scenario in scenarios.values():
        if set(scenario.get("seeds", {})) != {"42", "43"}:
            raise RuntimeError("Llama-3.1 seed coverage mismatch")
    if scenarios["qnli"]["aggregate"]["pfm_improves_retention_both_seeds"] is not True:
        raise RuntimeError("Llama-3.1 QNLI direction mismatch")
    if scenarios["tweeteval_emotion"]["aggregate"]["pfm_improves_retention_both_seeds"] is not False:
        raise RuntimeError("Llama-3.1 Emotion gate mismatch")


def verify_emotion_residual() -> None:
    payload = json.loads(
        (
            ARTIFACT_ROOT
            / "tweeteval"
            / "emotion"
            / "residual_summary.json"
        ).read_text()
    )
    rows = payload.get("seed_level", [])
    if [row.get("seed") for row in rows] != [42, 43, 44]:
        raise RuntimeError("Emotion residual-analysis seed coverage mismatch")
    means = payload["seed_level_mean_sd"]
    require_close(
        means["kl_residual_fraction"]["mean"],
        0.2700516959285285,
        "Emotion KL residual fraction",
        atol=1e-12,
    )
    require_close(
        means["changed_top1_restored"]["mean"],
        0.6765478025222921,
        "Emotion restored changed predictions",
        atol=1e-12,
    )


def main() -> None:
    checked = verify_checksums()
    verify_census()
    verify_memory_curve()
    verify_cumulative_tweeteval()
    verify_summaries()
    verify_rank_allocations()
    verify_supplementary_controls()
    verify_new_controls()
    verify_llama3_1()
    verify_emotion_residual()
    print(f"Artifact verification passed: {checked} files")


if __name__ == "__main__":
    main()
