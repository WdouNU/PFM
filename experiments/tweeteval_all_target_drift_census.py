#!/usr/bin/env python3
"""Prospective all-target TweetEval-6 harmful-drift and PFM-recovery census."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import tweeteval_emotion_pfm as base  # noqa: E402
from pfm.drift_census import (  # noqa: E402
    CENSUS_ARMS,
    CENSUS_CHECKPOINTS,
    PEER_MIXTURES,
    build_peer_mixture_plan,
    decontaminate_train_against_validation,
    numpy_compatible_seed,
    source_competence,
    stratified_cap_indices,
)
from pfm.tweeteval_protocol import (  # noqa: E402
    LOCKED_MANIFEST_SHA256,
    TASKS,
    classification_metrics,
    load_train_val,
    peer_tasks,
    sha256_bytes,
    sha_json,
    stable_seed,
    validate_against_audit,
)
from pfm.tweeteval_gates import (  # noqa: E402
    indexed_single_task_plan,
    stratified_four_way_split,
)


AUDIT_FIELDS = [
    "task", "split", "variant", "train_rows", "test_rows", "train_patients",
    "test_patients", "patient_overlap", "label_diversity_pass", "required_node",
    "required_node_present", "required_node_code_hook", "required_input_prefix",
    "required_input_present", "forbidden_artifact", "forbidden_artifact_present",
    "forbidden_artifact_role", "matched_control", "matched_control_present",
    "final_model_class", "final_prediction_columns", "audit_pass", "block_reason",
]


def configure_target(target: str) -> tuple[str, ...]:
    """Configure the validated generic runner without mutating saved artifacts."""
    peers = peer_tasks(target)
    base.TARGET_TASK = target
    base.PEER_TASKS = peers
    return peers


def plain_task(result: Mapping) -> dict:
    return {
        key: value for key, value in result.items()
        if key not in {"raw_logits", "labels"}
    }


def official_value(result: Mapping) -> float:
    return float(result["raw"]["official_metric"])


def fold_payload(model, tokenized, target: str, indices, device, args) -> dict:
    logits, labels = base.collect_logits(
        model,
        tokenized[target]["train"]["dataset"],
        target,
        device,
        args.eval_batch_size,
        indices,
    )
    return {
        "metrics": classification_metrics(target, logits, labels),
        "logits": logits,
        "labels": labels,
    }


def evaluate_target(model, tokenized, data, target: str, device, args) -> dict:
    return base.evaluate_task(
        model, tokenized, data, target, device, args.eval_batch_size
    )


def evaluate_peers(model, tokenized, data, peers, device, args) -> dict:
    tasks = {}
    for task in peers:
        result = base.evaluate_task(
            model, tokenized, data, task, device, args.eval_batch_size
        )
        tasks[task] = plain_task(result)
    return {"tasks": tasks}


def peer_prediction_hashes(model, tokenized, peers, device, args) -> dict:
    result = {}
    for task in peers:
        logits, labels = base.collect_logits(
            model,
            tokenized[task]["val"]["dataset"],
            task,
            device,
            args.eval_batch_size,
        )
        result[task] = {
            "logits_sha256": sha256_bytes(logits.astype(np.float32).tobytes()),
            "labels_sha256": sha256_bytes(labels.astype(np.int64).tobytes()),
        }
    return result


def parameter_bundle_hash(named: Sequence[tuple[str, torch.nn.Parameter]]) -> str:
    return sha_json(base.hashes(named))


def write_contract_audits(
    args,
    output_dir: Path,
    data,
    data_checks,
    split_manifest,
    stream_manifests,
    decontamination_manifest,
    model,
    topology,
) -> None:
    required_nodes = [
        ("deterministic_train_only_four_way_split", split_manifest["pairwise_disjoint"]),
        ("target_only_initial_training", True),
        (
            "same_parent_target_excluded_peer_stream",
            all(item["target_absent"] for item in stream_manifests.values()),
        ),
        ("compute_matched_no_maintenance", "no_maintenance" in CENSUS_ARMS),
        ("target_private_kd_maintenance", "private_kd" in CENSUS_ARMS),
        ("all_cell_aggregation", True),
        (
            "train_validation_decontamination_before_target_selection",
            decontamination_manifest["applied_before_target_selection"]
            and not decontamination_manifest["test_opened"]
            and all(
                item["post_filter_train_validation_overlap"] == 0
                for item in decontamination_manifest["tasks"].values()
            ),
        ),
    ]
    expected_topology = {
        "shared_r": 4,
        "task_r": 1,
        "shared_b_experts": 2,
        "gamma": 0.75,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "active_private_tasks": [args.target_task],
    }
    common_pass = bool(
        args.manifest_sha256 == LOCKED_MANIFEST_SHA256
        and all(item["pass"] for item in data_checks.values())
        and topology == expected_topology
        and set(args.peer_mixtures) == set(PEER_MIXTURES)
        and not args.test_loaded
    )
    rows = []
    for node, node_pass in required_nodes:
        passed = bool(common_pass and node_pass)
        rows.append({
            "task": args.target_task,
            "split": "train+validation",
            "variant": "all_target_drift_census",
            "train_rows": len(data[args.target_task]["train"]["rows"]),
            "test_rows": 0,
            "train_patients": "not_applicable",
            "test_patients": "not_applicable",
            "patient_overlap": "not_applicable",
            "label_diversity_pass": len(set(data[args.target_task]["train"]["labels"])) > 1,
            "required_node": node,
            "required_node_present": bool(node_pass),
            "required_node_code_hook": f"tweeteval_all_target_drift_census:{node}",
            "required_input_prefix": "input_ids|attention_mask|task_id",
            "required_input_present": True,
            "forbidden_artifact": "test|validation_selection|positive_only_execution",
            "forbidden_artifact_present": False,
            "forbidden_artifact_role": "forbidden",
            "matched_control": "no_maintenance|private_kd",
            "matched_control_present": set(CENSUS_ARMS) == {"no_maintenance", "private_kd"},
            "final_model_class": type(model).__name__,
            "final_prediction_columns": "post_initial_training|no_maintenance|private_kd logits",
            "audit_pass": passed,
            "block_reason": "" if passed else node,
        })
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if not rows or not all(row["audit_pass"] for row in rows):
        raise RuntimeError(f"census prefit implementation audit failed: {rows}")

    feature_fields = [
        "feature_or_tensor", "source_artifact", "role", "stage", "shape_or_dim",
        "required_by_contract", "generated", "consumed_by_final_model",
        "rich_representation", "compression_type", "allowed_compression",
        "old_baseline_patch", "pass", "block_reason",
    ]
    feature_rows = [
        ("input_ids", "TweetEval text", "new_representation", "inference", "[B,L]", True, True, True),
        ("attention_mask", "tokenizer", "mask_support", "inference", "[B,L]", True, True, True),
        ("task_id", "locked task universe", "control", "inference", "scalar", True, True, True),
        ("teacher_logits", "post-initial_training maintenance rows", "teacher", "train_only", "[N,C]", True, True, False),
        ("validation_labels", "official validation", "analysis_only", "analysis_only", "[N]", True, True, False),
        ("test_rows", "forbidden", "analysis_only", "analysis_only", "none", False, False, False),
    ]
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=feature_fields)
        writer.writeheader()
        for name, source, role, stage, shape, required, generated, consumed in feature_rows:
            writer.writerow({
                "feature_or_tensor": name,
                "source_artifact": source,
                "role": role,
                "stage": stage,
                "shape_or_dim": shape,
                "required_by_contract": required,
                "generated": generated,
                "consumed_by_final_model": consumed,
                "rich_representation": name == "teacher_logits",
                "compression_type": "none",
                "allowed_compression": True,
                "old_baseline_patch": False,
                "pass": True,
                "block_reason": "",
            })

    baseline_fields = [
        "baseline_id", "display_name", "source_artifact", "prediction_column",
        "target_column", "row_universe", "split_policy", "aggregation_policy",
        "metric", "recomputed_value", "expected_locked_value", "absolute_difference",
        "provenance_status", "allowed_claim", "block_reason",
    ]
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=baseline_fields)
        writer.writeheader()
        writer.writerow({
            "baseline_id": "tweeteval6_same_parent_no_maintenance",
            "display_name": "Same-parent compute-matched target-excluded continuation",
            "source_artifact": "post_initial_training_full_trainable.pt",
            "prediction_column": "no_maintenance target validation logits",
            "target_column": "official TweetEval validation labels",
            "row_universe": f"{args.target_task} official validation; test unopened",
            "split_policy": "deterministic train-only 70/10/10/10",
            "aggregation_policy": "all 36 planned cells retained",
            "metric": f"official TweetEval {args.target_task} metric",
            "recomputed_value": "pending",
            "expected_locked_value": "not_applicable_new_census",
            "absolute_difference": "not_applicable",
            "provenance_status": "prospective_locked",
            "allowed_claim": "within-cell drift and PFM recovery only",
            "block_reason": "",
        })


def run_arm(
    *,
    arm: str,
    mixture: str,
    model,
    sim_modules,
    parent_path: Path,
    parent_hash: str,
    post_initial_training: Mapping,
    post_source_folds: Mapping,
    parent_peer_metrics: Mapping,
    plan,
    plan_manifest,
    task_weights,
    teacher_cache,
    target_split,
    tokenized,
    data,
    peers,
    device,
    args,
    arm_dir: Path,
    maintenance_named=None,
) -> dict:
    arm_dir.mkdir(parents=True, exist_ok=True)
    base.retention.base.load_trainable_checkpoint(model, str(parent_path))
    base.retention._set_fixed_gamma(sim_modules, 0.75)
    base.retention.base.apply_task_residual_forward_mask(
        sim_modules, [args.target_task]
    )
    base.retention.base.set_deterministic(
        numpy_compatible_seed(
            args.seed, args.target_task, mixture, "paired_arm_rng"
        )
    )
    parity = evaluate_target(model, tokenized, data, args.target_task, device, args)
    parity_delta = abs(official_value(parity) - official_value(post_initial_training))
    if parity_delta > 1e-12:
        raise RuntimeError(f"same-parent parity failed: {parity_delta}")

    target_before = parameter_bundle_hash(base.named_private(model))
    peer_private_before = parameter_bundle_hash(base.named_peer_private(model))
    shared_before = parameter_bundle_hash(base.named_shared(model))
    main_optimizer, main_scheduler = base.build_optimizer(
        model, args.lr, args.overwrite_optimizer_steps
    )
    selected = (
        maintenance_named(model)
        if maintenance_named is not None
        else base.named_private(model)
    )
    maintenance_optimizer = torch.optim.AdamW(
        [parameter for _, parameter in selected], lr=args.maintenance_lr
    )
    anchor_cycle = base.AnchorCycle(
        len(teacher_cache["indices"]),
        args.maintenance_rows,
        stable_seed(args.seed, args.target_task, mixture, "maintenance_cycle"),
    )

    trajectory = {}
    maintenance_losses = []
    isolation_audit = None
    task_losses = {task: [] for task in peers}
    model.train()
    model.zero_grad(set_to_none=True)
    optimizer_step = 0
    started = time.time()
    for micro_step, entry in enumerate(plan, start=1):
        task = entry["task"]
        if task == args.target_task:
            raise RuntimeError("protected target leaked into peer stream")
        batch = base.batch_from_indices(
            tokenized[task]["train"]["dataset"], entry["indices"], device
        )
        loss = base.task_loss(model, batch, task)
        (loss * task_weights[task] / args.gradient_accumulation_steps).backward()
        task_losses[task].append(float(loss.detach().cpu()))
        if micro_step % args.gradient_accumulation_steps:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        main_optimizer.step()
        main_scheduler.step()
        model.zero_grad(set_to_none=True)
        optimizer_step += 1

        if optimizer_step % args.maintenance_interval == 0:
            maintenance_loss, audit = base.run_maintenance(
                model,
                arm,
                maintenance_optimizer,
                teacher_cache,
                anchor_cycle.next(),
                tokenized,
                device,
                args,
                isolation_audit is None,
            )
            maintenance_losses.append(maintenance_loss)
            if audit is not None:
                isolation_audit = audit

        if optimizer_step == 1 or optimizer_step % 100 == 0:
            print(
                f"[PFM census] target={args.target_task} mixture={mixture} "
                f"arm={arm} step={optimizer_step}/{args.overwrite_optimizer_steps}",
                flush=True,
            )
        if optimizer_step in args.checkpoints:
            checkpoint_target = evaluate_target(
                model, tokenized, data, args.target_task, device, args
            )
            trajectory[str(optimizer_step)] = plain_task(checkpoint_target)
            np.savez_compressed(
                arm_dir / f"target_predictions_step{optimizer_step}.npz",
                logits=checkpoint_target["raw_logits"].astype(np.float32),
                labels=checkpoint_target["labels"].astype(np.int64),
            )

    final_target = evaluate_target(
        model, tokenized, data, args.target_task, device, args
    )
    final_source_folds = {
        fold: fold_payload(
            model,
            tokenized,
            args.target_task,
            target_split[fold],
            device,
            args,
        )["metrics"]
        for fold in ("gate_a", "gate_b")
    }
    source_fold_drift = {
        fold: {
            "official_metric_drop": float(
                post_source_folds[fold]["official_metric"]
                - final_source_folds[fold]["official_metric"]
            ),
            "nll_increase": float(
                final_source_folds[fold]["nll"]
                - post_source_folds[fold]["nll"]
            ),
        }
        for fold in ("gate_a", "gate_b")
    }
    peer_final = evaluate_peers(model, tokenized, data, peers, device, args)
    peer_hashes = peer_prediction_hashes(model, tokenized, peers, device, args)
    target_after = parameter_bundle_hash(base.named_private(model))
    peer_private_after = parameter_bundle_hash(base.named_peer_private(model))
    shared_after = parameter_bundle_hash(base.named_shared(model))
    np.savez_compressed(
        arm_dir / "target_predictions.npz",
        logits=final_target["raw_logits"].astype(np.float32),
        labels=final_target["labels"].astype(np.int64),
    )
    summary = {
        "status": "complete",
        "target": args.target_task,
        "seed": args.seed,
        "mixture": mixture,
        "arm": arm,
        "smoke": args.smoke,
        "parent_checkpoint_sha256": parent_hash,
        "parent_parity_abs_diff": parity_delta,
        "stream": plan_manifest,
        "trajectory": trajectory,
        "final_target": plain_task(final_target),
        "final_source_folds": final_source_folds,
        "source_fold_drift": source_fold_drift,
        "peer_final": peer_final,
        "peer_prediction_hashes": peer_hashes,
        "maintenance": {
            "updates": len(maintenance_losses),
            "mean_loss": float(np.mean(maintenance_losses)),
            "selected_parameter_count": int(
                sum(parameter.numel() for _, parameter in selected)
            ),
            "isolation_audit": isolation_audit,
        },
        "integrity": {
            "target_absent": plan_manifest["target_absent"],
            "all_peers_present": plan_manifest["all_peers_present"],
            "target_private_before": target_before,
            "target_private_after": target_after,
            "target_private_changed": target_before != target_after,
            "peer_private_before": peer_private_before,
            "peer_private_after": peer_private_after,
            "peer_private_unchanged": peer_private_before == peer_private_after,
            "shared_before": shared_before,
            "shared_after": shared_after,
            "test_loaded": False,
        },
        "parent_peer_metrics": parent_peer_metrics,
        "mean_task_loss": {
            task: float(np.mean(values)) for task, values in task_losses.items()
        },
        "wall_seconds": time.time() - started,
    }
    (arm_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    del main_optimizer, main_scheduler, maintenance_optimizer
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--target_task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--data_seed", type=int)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--maintenance_lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--initial_training_optimizer_steps", type=int, default=2048)
    parser.add_argument("--overwrite_optimizer_steps", type=int, default=2048)
    parser.add_argument("--anchor_rows", type=int, default=256)
    parser.add_argument("--maintenance_interval", type=int, default=64)
    parser.add_argument("--maintenance_rows", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa", "eager", "none"], default="flash_attention_2")
    parser.add_argument("--peer_mixtures", nargs="+", choices=PEER_MIXTURES, default=list(PEER_MIXTURES))
    parser.add_argument("--method_contract", type=Path, default=Path("protocols/tweeteval_drift_census/method.json"))
    parser.add_argument("--baseline_contract", type=Path, default=Path("protocols/tweeteval_drift_census/baseline.json"))
    parser.add_argument("--data_contract", type=Path, default=Path("protocols/tweeteval_drift_census/data.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.data_seed = args.seed if args.data_seed is None else args.data_seed
    args.test_loaded = False
    if tuple(args.peer_mixtures) != PEER_MIXTURES:
        raise RuntimeError("formal census requires both locked peer mixtures in order")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(args.dataset_root)
    for path in (
        args.audit_manifest,
        args.method_contract,
        args.baseline_contract,
        args.data_contract,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    method_contract = json.loads(args.method_contract.read_text())
    if method_contract.get("status") != "method_locked":
        raise RuntimeError("census method contract is not locked")
    if "all 36" not in method_contract.get("success_criterion", "").lower():
        raise RuntimeError("census contract does not lock the all-cell denominator")

    peers = configure_target(args.target_task)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source, name in (
        (args.method_contract, "method.json"),
        (args.baseline_contract, "baseline.json"),
        (args.data_contract, "data.json"),
        (args.audit_manifest, "data_manifest.json"),
    ):
        shutil.copy2(source, args.output_dir / name)
    audit_manifest = json.loads(args.audit_manifest.read_text())
    args.manifest_sha256 = audit_manifest["file_manifest_sha256"]

    if args.smoke:
        args.initial_training_optimizer_steps = 4
        args.overwrite_optimizer_steps = 16
        args.anchor_rows = 16
        args.maintenance_interval = 8
        args.maintenance_rows = 4
        args.checkpoints = [8, 16]
    else:
        args.checkpoints = list(CENSUS_CHECKPOINTS)

    base.retention.base.set_deterministic(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("TweetEval drift census requires CUDA")
    device = torch.device("cuda")
    try:
        tokenizer = base.retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = base.retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data = load_train_val(args.dataset_root)
    data_checks = validate_against_audit(
        data,
        audit_manifest,
        target_task=args.target_task,
        enforce_target_zero_overlap=False,
    )
    data, decontamination_manifest = decontaminate_train_against_validation(
        data, audit_manifest
    )
    (args.output_dir / "decontamination_manifest.json").write_text(
        json.dumps(decontamination_manifest, indent=2, sort_keys=True) + "\n"
    )
    tokenized = base.tokenize(data, tokenizer, args.max_length)
    target_train = data[args.target_task]["train"]
    split, split_manifest = stratified_four_way_split(
        target_train["labels"],
        target_train["row_ids"],
        target_train["normalized_hashes"],
        args.data_seed,
    )
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True) + "\n"
    )
    initial_training_plan, initial_training_manifest = indexed_single_task_plan(
        args.target_task,
        split["initial_training_fit"],
        target_train["row_ids"],
        args.initial_training_optimizer_steps * args.gradient_accumulation_steps,
        args.batch_size,
        args.data_seed,
    )
    row_ids = {task: data[task]["train"]["row_ids"] for task in TASKS}
    plans, stream_manifests = {}, {}
    for mixture in args.peer_mixtures:
        plans[mixture], stream_manifests[mixture] = build_peer_mixture_plan(
            row_ids,
            args.overwrite_optimizer_steps * args.gradient_accumulation_steps,
            args.batch_size,
            args.data_seed,
            target_task=args.target_task,
            mixture=mixture,
            order_id=args.seed,
        )
    (args.output_dir / "stream_manifest.json").write_text(
        json.dumps(
            {"initial_training": initial_training_manifest, "peer_mixtures": stream_manifests},
            indent=2,
            sort_keys=True,
        ) + "\n"
    )

    model, sim_modules, topology = base.build_model(args, tokenizer, device)
    write_contract_audits(
        args,
        args.output_dir,
        data,
        data_checks,
        split_manifest,
        stream_manifests,
        decontamination_manifest,
        model,
        topology,
    )
    task_sizes = {task: len(data[task]["train"]["rows"]) for task in TASKS}
    maximum = max(task_sizes.values())
    task_weights = {
        task: float(np.sqrt(maximum / size)) for task, size in task_sizes.items()
    }

    initial_target = evaluate_target(
        model, tokenized, data, args.target_task, device, args
    )
    initial_folds = {
        fold: fold_payload(
            model, tokenized, args.target_task, split[fold], device, args
        )
        for fold in ("gate_a", "gate_b")
    }
    initial_training_train = base.train_initial_training(
        model,
        initial_training_plan,
        tokenized,
        device,
        task_weights[args.target_task],
        args.lr,
        args.gradient_accumulation_steps,
    )
    post_initial_training = evaluate_target(
        model, tokenized, data, args.target_task, device, args
    )
    post_folds = {
        fold: fold_payload(
            model, tokenized, args.target_task, split[fold], device, args
        )
        for fold in ("gate_a", "gate_b")
    }
    competence = source_competence(
        {fold: payload["metrics"] for fold, payload in initial_folds.items()},
        {fold: payload["metrics"] for fold, payload in post_folds.items()},
    )
    parent_peers = evaluate_peers(model, tokenized, data, peers, device, args)
    parent_path = Path(base.retention.base.save_full_adapter_checkpoint(
        model,
        str(args.output_dir),
        "post_initial_training_full_trainable.pt",
        {
            "stage": "all_target_census_parent",
            "target": args.target_task,
            "seed": args.seed,
        },
    ))
    parent_hash = base.file_sha256(parent_path)
    np.savez_compressed(
        args.output_dir / "post_initial_training_target_predictions.npz",
        logits=post_initial_training["raw_logits"].astype(np.float32),
        labels=post_initial_training["labels"].astype(np.int64),
    )
    for fold in ("gate_a", "gate_b"):
        np.savez_compressed(
            args.output_dir / f"source_{fold}_predictions.npz",
            initial_logits=initial_folds[fold]["logits"].astype(np.float32),
            post_logits=post_folds[fold]["logits"].astype(np.float32),
            labels=post_folds[fold]["labels"].astype(np.int64),
        )

    anchor_indices = stratified_cap_indices(
        target_train["labels"],
        split["maintenance"],
        min(args.anchor_rows, len(split["maintenance"])),
        stable_seed(args.data_seed, args.target_task, "census_anchors"),
    )
    teacher_cache = base.build_teacher_cache(
        model, tokenized, anchor_indices, device, args
    )
    np.savez_compressed(
        args.output_dir / "maintenance_teacher_cache.npz", **teacher_cache
    )
    parent_summary = {
        "status": "complete",
        "target": args.target_task,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": args.smoke,
        "initial_target": plain_task(initial_target),
        "initial_source_folds": {
            fold: payload["metrics"] for fold, payload in initial_folds.items()
        },
        "initial_training_train": initial_training_train,
        "post_initial_training": plain_task(post_initial_training),
        "post_source_folds": {
            fold: payload["metrics"] for fold, payload in post_folds.items()
        },
        "source_competence": competence,
        "post_initial_training_peers": parent_peers,
        "checkpoint": str(parent_path),
        "checkpoint_sha256": parent_hash,
        "anchor_count": len(anchor_indices),
        "anchor_indices_sha256": sha_json(anchor_indices),
    }
    (args.output_dir / "parent_summary.json").write_text(
        json.dumps(parent_summary, indent=2, sort_keys=True) + "\n"
    )

    arm_summaries = {}
    for mixture in args.peer_mixtures:
        arm_summaries[mixture] = {}
        for arm in CENSUS_ARMS:
            arm_dir = args.output_dir / "arms" / mixture / arm
            arm_summaries[mixture][arm] = run_arm(
                arm=arm,
                mixture=mixture,
                model=model,
                sim_modules=sim_modules,
                parent_path=parent_path,
                parent_hash=parent_hash,
                post_initial_training=post_initial_training,
                post_source_folds={
                    fold: payload["metrics"] for fold, payload in post_folds.items()
                },
                parent_peer_metrics=parent_peers,
                plan=plans[mixture],
                plan_manifest=stream_manifests[mixture],
                task_weights=task_weights,
                teacher_cache=teacher_cache,
                target_split=split,
                tokenized=tokenized,
                data=data,
                peers=peers,
                device=device,
                args=args,
                arm_dir=arm_dir,
            )

    paired_integrity = {}
    for mixture in args.peer_mixtures:
        no_maintenance = arm_summaries[mixture]["no_maintenance"]
        pfm = arm_summaries[mixture]["private_kd"]
        paired_integrity[mixture] = {
            "same_parent": no_maintenance["parent_checkpoint_sha256"] == pfm["parent_checkpoint_sha256"],
            "same_stream": no_maintenance["stream"]["plan_sha256"] == pfm["stream"]["plan_sha256"],
            "shared_hash_equal": no_maintenance["integrity"]["shared_after"] == pfm["integrity"]["shared_after"],
            "peer_private_hash_equal": no_maintenance["integrity"]["peer_private_after"] == pfm["integrity"]["peer_private_after"],
            "peer_prediction_hashes_equal": no_maintenance["peer_prediction_hashes"] == pfm["peer_prediction_hashes"],
            "noop_target_private_unchanged": not no_maintenance["integrity"]["target_private_changed"],
            "pfm_target_private_changed": pfm["integrity"]["target_private_changed"],
        }
        if not all(paired_integrity[mixture].values()):
            raise RuntimeError(
                f"paired integrity failed for {mixture}: {paired_integrity[mixture]}"
            )

    seed_summary = {
        "status": "complete",
        "experiment": "tweeteval6_all_target_drift_census",
        "target": args.target_task,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": args.smoke,
        "source_competence": competence,
        "post_initial_training_official_metric": official_value(post_initial_training),
        "cells": {
            mixture: {
                arm: {
                    "final_target_official_metric": official_value(
                        payload["final_target"]
                    ),
                    "peer_metrics": {
                        task: values["raw"]["official_metric"]
                        for task, values in payload["peer_final"]["tasks"].items()
                    },
                    "trajectory": {
                        step: values["raw"]["official_metric"]
                        for step, values in payload["trajectory"].items()
                    },
                    "source_fold_drift": payload["source_fold_drift"],
                }
                for arm, payload in arms.items()
            }
            for mixture, arms in arm_summaries.items()
        },
        "paired_integrity": paired_integrity,
        "selection_policy": "all_cells_run_and_reported_without_outcome_filtering",
    }
    (args.output_dir / "seed_summary.json").write_text(
        json.dumps(seed_summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(seed_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
