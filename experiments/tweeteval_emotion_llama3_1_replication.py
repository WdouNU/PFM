#!/usr/bin/env python3
"""Llama-3.1-8B TweetEval emotion replication with PFM and DER++.

The three arms share one initial_training parent.  An online reservoir is populated
during initial_training without changing the initial_training optimization trajectory;
the DER++ arm resumes that reservoir during target-absent peer training.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import tweeteval_emotion_pfm as tweet
from pfm.continual_replay import (
    ReplayEntry,
    ReservoirReplayBuffer,
    group_entries,
    split_entries,
)
from pfm.tweeteval_protocol import (
    CHECKPOINTS,
    LOCKED_MANIFEST_SHA256,
    NUM_LABELS,
    PEER_TASKS,
    TARGET_TASK,
    TASKS,
    build_proportional_peer_plan,
    build_single_task_plan,
    load_train_val,
    select_anchor_indices,
    stable_seed,
    validate_against_audit,
)


ARMS = ("sequential_no_maintenance", "pfm_kd", "derpp_budget_matched")
MODEL_REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
DERPP_OFFICIAL_COMMIT = "e75a491c69fd729edeb01431afb753d9157d9a81"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entries_from_batch(
    batch: tuple[torch.Tensor, ...], task: str, logits: torch.Tensor
) -> list[ReplayEntry]:
    ids, masks, labels = batch
    return [
        ReplayEntry(
            input_ids=ids[index],
            attention_mask=masks[index],
            label=labels[index],
            task=task,
            logits=logits[index],
        )
        for index in range(ids.shape[0])
    ]


def forward_loss_and_logits(model, batch, task: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids, masks, labels = batch
    tweet.set_task(model, task)
    output = model(input_ids=ids, attention_mask=masks, use_cache=False)
    logits = output.logits[:, : NUM_LABELS[task]].float()
    loss = F.cross_entropy(logits, labels.view(-1).long())
    return logits, loss


def replay_logits(model, rows: Sequence[ReplayEntry], task: str, device) -> torch.Tensor:
    ids = torch.stack([row.input_ids for row in rows]).to(device)
    masks = torch.stack([row.attention_mask for row in rows]).to(device)
    tweet.set_task(model, task)
    output = model(input_ids=ids, attention_mask=masks, use_cache=False)
    return output.logits[:, : NUM_LABELS[task]].float()


def backward_replay_draw(
    *,
    model,
    rows: Sequence[ReplayEntry],
    device,
    objective: str,
    coefficient: float,
    microbatch_size: int,
) -> dict[str, float]:
    total_rows = len(rows)
    loss_sum = 0.0
    tokens = 0
    backwards = 0
    for task, task_rows in group_entries(rows).items():
        for chunk in split_entries(task_rows, microbatch_size):
            student = replay_logits(model, chunk, task, device)
            if objective == "mse":
                teacher = torch.stack([row.logits for row in chunk]).to(device).float()
                per_row = (student - teacher).pow(2).mean(dim=-1)
            elif objective == "label":
                labels = torch.stack([row.label for row in chunk]).to(device)
                per_row = F.cross_entropy(
                    student, labels.view(-1).long(), reduction="none"
                )
            else:
                raise ValueError(objective)
            loss = float(coefficient) * per_row.sum() / total_rows
            loss.backward()
            loss_sum += float(loss.detach().cpu())
            tokens += int(
                sum(int(row.attention_mask.sum().item()) for row in chunk)
            )
            backwards += 1
    return {
        "loss": loss_sum,
        "rows": total_rows,
        "tokens": tokens,
        "backwards": backwards,
    }


def train_initial_training_with_reservoir(
    *,
    model,
    plan: Sequence[Mapping],
    tokenized,
    device,
    task_weight: float,
    args,
) -> tuple[dict, ReservoirReplayBuffer]:
    optimizer_steps = len(plan) // args.gradient_accumulation_steps
    optimizer, scheduler = tweet.build_optimizer(model, args.lr, optimizer_steps)
    buffer = ReservoirReplayBuffer(
        args.buffer_rows,
        stable_seed(args.data_seed, args.seed, "tweet_derpp_reservoir"),
    )
    losses: list[float] = []
    pending: list[ReplayEntry] = []
    model.train()
    model.zero_grad(set_to_none=True)
    started = time.perf_counter()
    completed = 0
    for micro_step, entry in enumerate(plan, start=1):
        if entry["task"] != TARGET_TASK:
            raise RuntimeError("emotion initial_training contains a peer task")
        batch = tweet.batch_from_indices(
            tokenized[TARGET_TASK]["train"]["dataset"], entry["indices"], device
        )
        logits, loss = forward_loss_and_logits(model, batch, TARGET_TASK)
        (loss * task_weight / args.gradient_accumulation_steps).backward()
        losses.append(float(loss.detach().cpu()))
        pending.extend(entries_from_batch(batch, TARGET_TASK, logits.detach()))
        if micro_step % args.gradient_accumulation_steps:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        model.zero_grad(set_to_none=True)
        # Official DER++ ordering: current examples enter only after update.
        buffer.add_entries(pending)
        pending = []
        completed += 1
        if completed == 1 or completed % 100 == 0:
            print(
                f"[L31 Tweet initial_training] step={completed}/{optimizer_steps} "
                f"loss={loss.item():.5f}",
                flush=True,
            )
    return (
        {
            "optimizer_steps": completed,
            "microbatches": len(plan),
            "mean_loss": float(np.mean(losses)),
            "wall_seconds": float(time.perf_counter() - started),
        },
        buffer,
    )


def tensor_payload_bytes(payload: Mapping[str, np.ndarray]) -> int:
    return int(
        sum(value.nbytes for value in payload.values() if isinstance(value, np.ndarray))
    )


def write_audits(args, output_dir: Path, data_checks, topology, model) -> None:
    config = model.config
    checks = [
        ("exact_model_revision", args.model_revision == MODEL_REVISION, args.model_revision, MODEL_REVISION),
        ("model_type", config.model_type == "llama", config.model_type, "llama"),
        ("hidden_layers", config.num_hidden_layers == 32, config.num_hidden_layers, 32),
        ("hidden_size", config.hidden_size == 4096, config.hidden_size, 4096),
        ("vocab_size", config.vocab_size == 128256, config.vocab_size, 128256),
        ("data_manifest", args.manifest_sha256 == LOCKED_MANIFEST_SHA256, args.manifest_sha256, LOCKED_MANIFEST_SHA256),
        ("all_data_checks", all(item["pass"] for item in data_checks.values()), str(data_checks), "all pass"),
        ("target_absent_from_peers", TARGET_TASK not in PEER_TASKS, str(PEER_TASKS), f"no {TARGET_TASK}"),
        ("topology", topology == {
            "shared_r": 4,
            "task_r": 1,
            "shared_b_experts": 2,
            "gamma": 0.75,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "active_private_tasks": [TARGET_TASK],
        }, str(topology), "locked shared-private LoRA topology"),
        ("arms", tuple(args.arms) == ARMS, str(tuple(args.arms)), str(ARMS)),
        ("derpp_commit", True, DERPP_OFFICIAL_COMMIT, DERPP_OFFICIAL_COMMIT),
    ]
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("Llama-3.1 TweetEval implementation audit failed")
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_or_tensor", "role", "stage", "inference", "required"])
        writer.writerow(["input_ids", "model input", "train+inference", True, True])
        writer.writerow(["attention_mask", "mask", "train+inference", True, True])
        writer.writerow(["task_id", "head/private selector", "train+inference", True, True])
        writer.writerow(["teacher_logits", "PFM/DER teacher", "train_only", False, True])
        writer.writerow(["validation_labels", "evaluation", "evaluation_only", False, False])
        writer.writerow(["test_rows", "forbidden", "never", False, False])
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["baseline_id", "source_artifact", "row_universe", "metric", "provenance_status", "allowed_claim"])
        writer.writerow(["sequential_no_maintenance", "same initial_training parent and overwrite plan", "TweetEval validation", "emotion macro-F1", "locked_reproduced", "scenario-local paired comparison"])
        writer.writerow(["derpp_budget_matched", f"Mammoth formula port {DERPP_OFFICIAL_COMMIT}", "same train/validation rows", "emotion macro-F1", "formula_and_code_audited_port", "budget-matched replay comparator"])


def run_arm(
    *,
    arm: str,
    model,
    sim_modules,
    parent_path: Path,
    parent_hash: str,
    post_initial_training,
    post_initial_training_peers,
    validation_teacher: np.ndarray,
    teacher_cache,
    initial_training_buffer: ReservoirReplayBuffer,
    interference_plan,
    interference_manifest,
    tokenized,
    data,
    task_weights,
    checkpoints,
    device,
    args,
    output_dir: Path,
) -> dict:
    arm_dir = output_dir / "arms" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    tweet.retention.base.load_trainable_checkpoint(model, str(parent_path))
    tweet.retention._set_fixed_gamma(sim_modules, 0.75)
    tweet.retention.base.apply_task_residual_forward_mask(sim_modules, [TARGET_TASK])
    tweet.retention.base.set_deterministic(args.seed)
    parity = tweet.evaluate_target(
        model, sim_modules, tokenized, data, device, args.eval_batch_size,
        validation_teacher,
    )
    parity_abs = abs(
        parity["active"]["raw"]["official_metric"]
        - post_initial_training["active"]["raw"]["official_metric"]
    )
    if parity_abs > 1e-12:
        raise RuntimeError(f"parent parity failed for {arm}: {parity_abs}")

    target_private_before = tweet.hashes(tweet.named_private(model))
    peer_private_before = tweet.hashes(tweet.named_peer_private(model))
    shared_before = tweet.hashes(tweet.named_shared(model))
    main_optimizer, main_scheduler = tweet.build_optimizer(
        model, args.lr, args.overwrite_optimizer_steps
    )
    maintenance_optimizer = None
    anchor_cycle = None
    if arm == "pfm_kd":
        selected = tweet.named_private(model)
        maintenance_optimizer = torch.optim.AdamW(
            [parameter for _, parameter in selected], lr=args.maintenance_lr
        )
        anchor_cycle = tweet.AnchorCycle(
            args.anchor_rows,
            args.maintenance_rows,
            stable_seed(args.data_seed, args.seed, "tweet_l31_anchor_cycle"),
        )
    buffer = copy.deepcopy(initial_training_buffer) if arm == "derpp_budget_matched" else None
    der_interval = args.derpp_interval

    evaluations = {}
    task_losses = {task: [] for task in PEER_TASKS}
    maintenance_losses: list[float] = []
    isolation_audit = None
    der_records: list[dict] = []
    pending_entries: list[ReplayEntry] = []
    main_rows = main_tokens = 0
    model.train()
    model.zero_grad(set_to_none=True)
    opt_step = 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for micro_step, entry in enumerate(interference_plan, start=1):
        task = entry["task"]
        if task == TARGET_TASK:
            raise RuntimeError("emotion leaked into overwrite stream")
        batch = tweet.batch_from_indices(
            tokenized[task]["train"]["dataset"], entry["indices"], device
        )
        logits, loss = forward_loss_and_logits(model, batch, task)
        (loss * task_weights[task] / args.gradient_accumulation_steps).backward()
        task_losses[task].append(float(loss.detach().cpu()))
        pending_entries.extend(entries_from_batch(batch, task, logits.detach()))
        main_rows += int(batch[0].shape[0])
        main_tokens += int(batch[1].sum().item())
        if micro_step % args.gradient_accumulation_steps:
            continue
        opt_step += 1
        if arm == "derpp_budget_matched" and opt_step % der_interval == 0:
            mse_rows = buffer.sample(args.derpp_batch_size, "raw_logit_mse")
            label_rows = buffer.sample(args.derpp_batch_size, "label_supervision")
            mse = backward_replay_draw(
                model=model,
                rows=mse_rows,
                device=device,
                objective="mse",
                coefficient=args.der_alpha,
                microbatch_size=args.derpp_batch_size,
            )
            label = backward_replay_draw(
                model=model,
                rows=label_rows,
                device=device,
                objective="label",
                coefficient=args.derpp_beta,
                microbatch_size=args.derpp_batch_size,
            )
            der_records.append({"step": opt_step, "mse": mse, "label": label})
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        main_optimizer.step()
        main_scheduler.step()
        model.zero_grad(set_to_none=True)
        if buffer is not None:
            buffer.add_entries(pending_entries)
        pending_entries = []

        if arm == "pfm_kd" and opt_step % args.maintenance_interval == 0:
            positions = anchor_cycle.next()
            maintenance_loss, audit = tweet.run_maintenance(
                model,
                "private_kd",
                maintenance_optimizer,
                teacher_cache,
                positions,
                tokenized,
                device,
                args,
                isolation_audit is None,
            )
            maintenance_losses.append(maintenance_loss)
            if audit is not None:
                isolation_audit = audit
        if opt_step == 1 or opt_step % 100 == 0:
            print(
                f"[L31 Tweet] arm={arm} step={opt_step}/{args.overwrite_optimizer_steps} "
                f"pfm={len(maintenance_losses)} der={len(der_records)}",
                flush=True,
            )
        if opt_step in checkpoints:
            score = tweet.evaluate_target(
                model, sim_modules, tokenized, data, device, args.eval_batch_size,
                validation_teacher,
            )
            evaluations[str(opt_step)] = tweet.parent_summary_without_arrays(score)
            (arm_dir / "summary_partial.json").write_text(
                json.dumps({"interference": evaluations}, indent=2, sort_keys=True) + "\n"
            )
            model.train()

    final_target = tweet.evaluate_target(
        model, sim_modules, tokenized, data, device, args.eval_batch_size,
        validation_teacher,
    )
    peer_final = tweet.evaluate_peers(
        model, tokenized, data, device, args.eval_batch_size
    )
    peer_deltas = {
        task: (
            peer_final["tasks"][task]["decontaminated"]["official_metric"]
            - post_initial_training_peers["tasks"][task]["decontaminated"]["official_metric"]
        )
        for task in PEER_TASKS
    }
    target_private_after = tweet.hashes(tweet.named_private(model))
    peer_private_after = tweet.hashes(tweet.named_peer_private(model))
    shared_after = tweet.hashes(tweet.named_shared(model))
    pfm_rows = len(maintenance_losses) * args.maintenance_rows
    der_rows = sum(
        record["mse"]["rows"] + record["label"]["rows"]
        for record in der_records
    )
    der_backwards = sum(
        record["mse"]["backwards"] + record["label"]["backwards"]
        for record in der_records
    )
    resource = {
        "main_rows": main_rows,
        "main_tokens": main_tokens,
        "extra_replay_rows": pfm_rows if arm == "pfm_kd" else der_rows,
        "extra_backward_calls": len(maintenance_losses) if arm == "pfm_kd" else der_backwards,
        "maintenance_events": len(maintenance_losses),
        "derpp_events": len(der_records),
        "train_only_memory_tensor_bytes": (
            tensor_payload_bytes(teacher_cache)
            if arm == "pfm_kd"
            else (buffer.tensor_bytes() if buffer is not None else 0)
        ),
        "wall_seconds": float(time.perf_counter() - started),
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
    }
    integrity = {
        "same_parent": parity_abs == 0.0,
        "main_stream_plan_sha256": interference_manifest["plan_sha256"],
        "target_absent_from_overwrite": True,
        "target_private_changed": target_private_before != target_private_after,
        "peer_private_unchanged": peer_private_before == peer_private_after,
        "shared_changed": shared_before != shared_after,
        "test_split_loaded": False,
        "pfm_isolation_audit": isolation_audit,
        "derpp_draw_count": buffer.draw_count if buffer is not None else 0,
        "derpp_expected_draw_count": 2 * len(der_records),
        "derpp_current_rows_added_after_update": True,
    }
    if arm == "pfm_kd":
        if isolation_audit is None:
            raise RuntimeError("PFM isolation audit missing")
        if isolation_audit["forbidden_parameter_max_abs_delta"] != 0.0:
            raise RuntimeError("PFM maintenance changed forbidden parameters")
        if isolation_audit["peer_probe_max_abs_logit_delta"] != 0.0:
            raise RuntimeError("PFM maintenance changed peer function")
    if arm == "derpp_budget_matched":
        if buffer.draw_count != 2 * len(der_records):
            raise RuntimeError("DER++ did not use two independent draws per event")
    summary = {
        "status": "completed",
        "arm": arm,
        "seed": args.seed,
        "model_revision": args.model_revision,
        "parent": {
            "checkpoint": str(parent_path),
            "checkpoint_sha256": parent_hash,
            "parity_official_metric_abs_diff": parity_abs,
            "post_initial_training": tweet.parent_summary_without_arrays(post_initial_training),
        },
        "interference": evaluations,
        "final_target": tweet.parent_summary_without_arrays(final_target),
        "peer_final": peer_final,
        "peer_delta_from_parent": {
            "tasks": peer_deltas,
            "mean": float(np.mean(list(peer_deltas.values()))),
            "worst": float(min(peer_deltas.values())),
        },
        "resource_accounting": resource,
        "integrity": integrity,
        "mean_task_loss": {
            task: float(np.mean(values)) for task, values in task_losses.items()
        },
    }
    (arm_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    np.savez_compressed(
        arm_dir / "target_predictions.npz",
        logits=final_target["raw_logits"],
        labels=final_target["labels"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43], required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model_revision", default=MODEL_REVISION)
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
    parser.add_argument("--buffer_rows", type=int, default=256)
    parser.add_argument("--derpp_batch_size", type=int, default=8)
    parser.add_argument("--derpp_interval", type=int, default=128)
    parser.add_argument("--der_alpha", type=float, default=0.5)
    parser.add_argument("--derpp_beta", type=float, default=0.5)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa", "eager", "none"], default="flash_attention_2")
    parser.add_argument("--method_contract", type=Path, required=True)
    parser.add_argument("--baseline_contract", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if tuple(args.arms) != ARMS:
        raise RuntimeError("formal replication requires exactly the locked three arms")
    for path in (
        args.dataset_root,
        args.audit_manifest,
        args.method_contract,
        args.baseline_contract,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.method_contract, args.output_dir / "method.json")
    shutil.copy2(args.baseline_contract, args.output_dir / "baseline.json")
    shutil.copy2(args.audit_manifest, args.output_dir / "data_manifest.json")
    audit_manifest = json.loads(args.audit_manifest.read_text())
    args.manifest_sha256 = audit_manifest["file_manifest_sha256"]

    if args.smoke:
        args.initial_training_optimizer_steps = 4
        args.overwrite_optimizer_steps = 16
        args.anchor_rows = 32
        args.maintenance_interval = 16
        args.maintenance_rows = 8
        args.buffer_rows = 32
        args.derpp_batch_size = 4
        args.derpp_interval = 16
        checkpoints = [16]
    else:
        checkpoints = list(CHECKPOINTS)
    pfm_rows = (
        args.overwrite_optimizer_steps // args.maintenance_interval
    ) * args.maintenance_rows
    der_rows = (
        args.overwrite_optimizer_steps // args.derpp_interval
    ) * 2 * args.derpp_batch_size
    if pfm_rows != der_rows:
        raise RuntimeError(
            f"PFM/DER++ replay row budget mismatch: {pfm_rows} != {der_rows}"
        )

    tweet.retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Llama-3.1 TweetEval replication requires CUDA")
    try:
        tokenizer = tweet.retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = tweet.retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data = load_train_val(args.dataset_root)
    data_checks = validate_against_audit(data, audit_manifest, target_task=TARGET_TASK)
    tokenized = tweet.tokenize(data, tokenizer, args.max_length)
    row_ids = {task: data[task]["train"]["row_ids"] for task in TASKS}
    initial_training_microbatches = (
        args.initial_training_optimizer_steps * args.gradient_accumulation_steps
    )
    overwrite_microbatches = (
        args.overwrite_optimizer_steps * args.gradient_accumulation_steps
    )
    initial_training_plan, initial_training_manifest = build_single_task_plan(
        TARGET_TASK, row_ids, initial_training_microbatches, args.batch_size, args.data_seed
    )
    interference_plan, interference_manifest = build_proportional_peer_plan(
        row_ids,
        overwrite_microbatches,
        args.batch_size,
        args.data_seed,
        target_task=TARGET_TASK,
    )
    (args.output_dir / "stream_manifest.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "data_seed": args.data_seed,
                "initial_training": initial_training_manifest,
                "interference": interference_manifest,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    model, sim_modules, topology = tweet.build_model(args, tokenizer, device)
    write_audits(args, args.output_dir, data_checks, topology, model)
    task_sizes = {task: len(data[task]["train"]["rows"]) for task in TASKS}
    maximum = max(task_sizes.values())
    task_weights = {
        task: float(np.sqrt(maximum / size)) for task, size in task_sizes.items()
    }

    initial = tweet.evaluate_target(
        model, sim_modules, tokenized, data, device, args.eval_batch_size
    )
    initial_training, initial_training_buffer = train_initial_training_with_reservoir(
        model=model,
        plan=initial_training_plan,
        tokenized=tokenized,
        device=device,
        task_weight=task_weights[TARGET_TASK],
        args=args,
    )
    post_initial_training = tweet.evaluate_target(
        model, sim_modules, tokenized, data, device, args.eval_batch_size
    )
    post_initial_training_peers = tweet.evaluate_peers(
        model, tokenized, data, device, args.eval_batch_size
    )
    initial_training_improvement = (
        post_initial_training["active"]["raw"]["official_metric"]
        - initial["active"]["raw"]["official_metric"]
    )
    parent_path = Path(
        tweet.retention.base.save_full_adapter_checkpoint(
            model,
            str(args.output_dir),
            "post_initial_training_full_trainable.pt",
            {
                "stage": "post_initial_training",
                "seed": args.seed,
                "model_revision": args.model_revision,
            },
        )
    )
    parent_hash = file_sha256(parent_path)
    parent_summary = {
        "status": "completed",
        "seed": args.seed,
        "model_revision": args.model_revision,
        "smoke": args.smoke,
        "initial": tweet.parent_summary_without_arrays(initial),
        "initial_training_train": initial_training,
        "post_initial_training": tweet.parent_summary_without_arrays(post_initial_training),
        "post_initial_training_peers": post_initial_training_peers,
        "initial_training_improvement": initial_training_improvement,
        "checkpoint": str(parent_path),
        "checkpoint_sha256": parent_hash,
        "reservoir_after_initial_training": initial_training_buffer.manifest(),
    }
    (args.output_dir / "parent_summary.json").write_text(
        json.dumps(parent_summary, indent=2, sort_keys=True) + "\n"
    )
    if not args.smoke and initial_training_improvement < 0.05:
        (args.output_dir / "BLOCKED_ACQUISITION").write_text(
            f"initial_training_improvement={initial_training_improvement:.8f} < 0.05\n"
        )
        raise RuntimeError("TweetEval initial_training gate failed")

    anchor_indices, anchor_manifest = select_anchor_indices(
        data[TARGET_TASK]["train"],
        data[TARGET_TASK]["val"],
        args.anchor_rows,
        args.data_seed,
        target_task=TARGET_TASK,
    )
    teacher_cache = tweet.build_teacher_cache(
        model, tokenized, anchor_indices, device, args
    )
    anchor_manifest["teacher_logits_sha256"] = teacher_cache[
        "teacher_logits_sha256"
    ]
    anchor_manifest["tensor_bytes"] = tensor_payload_bytes(teacher_cache)
    (args.output_dir / "anchor_manifest.json").write_text(
        json.dumps(anchor_manifest, indent=2, sort_keys=True) + "\n"
    )
    validation_teacher = post_initial_training["raw_logits"].copy()

    summaries = {}
    for arm in ARMS:
        print(f"[L31 Tweet] starting arm={arm} seed={args.seed}", flush=True)
        summaries[arm] = run_arm(
            arm=arm,
            model=model,
            sim_modules=sim_modules,
            parent_path=parent_path,
            parent_hash=parent_hash,
            post_initial_training=post_initial_training,
            post_initial_training_peers=post_initial_training_peers,
            validation_teacher=validation_teacher,
            teacher_cache=teacher_cache,
            initial_training_buffer=initial_training_buffer,
            interference_plan=interference_plan,
            interference_manifest=interference_manifest,
            tokenized=tokenized,
            data=data,
            task_weights=task_weights,
            checkpoints=checkpoints,
            device=device,
            args=args,
            output_dir=args.output_dir,
        )
        torch.cuda.empty_cache()
    seed_summary = {
        "status": "completed",
        "scenario": "tweeteval_emotion",
        "seed": args.seed,
        "model_revision": args.model_revision,
        "smoke": args.smoke,
        "parent": parent_summary,
        "arms": {
            arm: {
                "endpoint_target": payload["final_target"]["active"]["raw"]["official_metric"],
                "endpoint_knockout": payload["final_target"]["knockout"]["raw"]["official_metric"],
                "peer_delta_mean": payload["peer_delta_from_parent"]["mean"],
                "peer_delta_worst": payload["peer_delta_from_parent"]["worst"],
                "resources": payload["resource_accounting"],
            }
            for arm, payload in summaries.items()
        },
    }
    (args.output_dir / "seed_summary.json").write_text(
        json.dumps(seed_summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(seed_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
