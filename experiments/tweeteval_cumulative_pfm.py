#!/usr/bin/env python3
"""Paired cumulative TweetEval sequence with private-only PFM-KD.

This runner is intentionally separate from the established single-target
TweetEval runner.  It trains tasks sequentially, caches a teacher for each task
at its initial_training boundary, and maintains every earlier task while later
tasks are learned.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_source_training as retention  # noqa: E402
from experiments import tweeteval_emotion_pfm as single_target  # noqa: E402
from pfm.tweeteval_protocol import (  # noqa: E402
    LOCKED_MANIFEST_SHA256,
    NUM_LABELS,
    TASKS,
    build_single_task_plan,
    classification_metrics,
    load_train_val,
    select_anchor_indices,
    sha_json,
    stable_seed,
    validate_against_audit,
)
from pfm.tweeteval_cumulative import (  # noqa: E402
    ARMS,
    CANONICAL_TASK_ORDER,
    array_sha256,
    assert_only_selected_gradients,
    assert_optimizer_membership,
    assert_router_gradient_local,
    build_adamw,
    continual_matrix_metrics,
    hash_named,
    named_dynamic,
    named_main_update,
    named_router_tables,
    named_shared_core,
    named_task_exclusive,
    named_task_head,
    named_task_mixing,
    named_task_private,
    output_fidelity,
    preserve_global_rng,
    restore_named,
    router_row_hashes,
    set_trainable,
    snapshot_named,
)


@dataclass
class TaskMemory:
    task: str
    indices: np.ndarray
    labels: np.ndarray
    teacher_logits: np.ndarray
    row_ids: list[str]
    cycle: single_target.AnchorCycle
    optimizer: torch.optim.Optimizer | None
    events: int = 0
    example_presentations: int = 0

    @property
    def teacher_sha256(self) -> str:
        return array_sha256(self.teacher_logits)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def configure_determinism(seed: int) -> None:
    retention.base.set_deterministic(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def build_model(args, tokenizer, device):
    model, sim_modules, parent_topology = single_target.build_model(
        args, tokenizer, device
    )
    retention.base.apply_task_residual_forward_mask(sim_modules, list(TASKS))
    topology = dict(parent_topology)
    topology["active_private_tasks"] = list(TASKS)
    topology["sequence_protocol"] = "cumulative_all_acquired_tasks"
    return model, sim_modules, topology


def build_scheduler(
    optimizer: torch.optim.Optimizer, optimizer_steps: int
):
    return retention.base.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(optimizer_steps * 0.06)),
        num_training_steps=max(1, optimizer_steps),
    )


def task_weights(data: Mapping) -> dict[str, float]:
    sizes = {task: len(data[task]["train"]["rows"]) for task in TASKS}
    maximum = max(sizes.values())
    return {
        task: float(np.sqrt(maximum / size))
        for task, size in sizes.items()
    }


def evaluation_indices(dataset, cap: int) -> list[int]:
    size = len(dataset)
    return list(range(size if cap <= 0 else min(size, cap)))


def collect_task_logits(
    model,
    tokenized,
    task: str,
    device,
    eval_batch_size: int,
    eval_row_cap: int,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = tokenized[task]["val"]["dataset"]
    return single_target.collect_logits(
        model,
        dataset,
        task,
        device,
        eval_batch_size,
        evaluation_indices(dataset, eval_row_cap),
    )


def probe_logits(
    model,
    tokenized,
    tasks: Sequence[str],
    device,
    eval_batch_size: int,
    rows: int = 8,
) -> dict[str, np.ndarray]:
    result = {}
    for task in tasks:
        dataset = tokenized[task]["val"]["dataset"]
        indices = list(range(min(rows, len(dataset))))
        logits, _ = single_target.collect_logits(
            model, dataset, task, device, eval_batch_size, indices
        )
        result[task] = logits
    return result


def evaluate_seen(
    model,
    tokenized,
    seen_tasks: Sequence[str],
    initial_validation_logits: Mapping[str, np.ndarray],
    device,
    args,
) -> tuple[dict, dict[str, np.ndarray]]:
    row = {}
    raw = {}
    for task in seen_tasks:
        logits, labels = collect_task_logits(
            model,
            tokenized,
            task,
            device,
            args.eval_batch_size,
            args.eval_row_cap,
        )
        raw[task] = logits
        teacher = initial_validation_logits.get(task)
        metrics = classification_metrics(
            task,
            logits,
            labels,
            teacher_logits=teacher,
            temperature=args.temperature,
        )
        metrics["prediction_agreement"] = (
            None
            if teacher is None
            else output_fidelity(teacher, logits, args.temperature)[
                "prediction_agreement"
            ]
        )
        row[task] = metrics
    return row, raw


def build_memory(
    model,
    tokenized,
    data,
    task: str,
    device,
    args,
    with_optimizer: bool,
) -> tuple[TaskMemory, dict]:
    count = min(args.anchor_rows, len(data[task]["train"]["rows"]))
    indices, manifest = select_anchor_indices(
        data[task]["train"],
        data[task]["val"],
        count,
        args.data_seed,
        target_task=task,
    )
    logits, labels = single_target.collect_logits(
        model,
        tokenized[task]["train"]["dataset"],
        task,
        device,
        args.eval_batch_size,
        indices,
    )
    selected = named_task_private(model, task)
    optimizer = (
        build_adamw(selected, args.maintenance_lr)
        if with_optimizer
        else None
    )
    memory = TaskMemory(
        task=task,
        indices=np.asarray(indices, dtype=np.int64),
        labels=labels.astype(np.int64),
        teacher_logits=logits.astype(np.float32),
        row_ids=[data[task]["train"]["row_ids"][index] for index in indices],
        cycle=single_target.AnchorCycle(
            len(indices),
            min(args.maintenance_rows, len(indices)),
            stable_seed(args.data_seed, task, "cumulative_anchor_cycle"),
        ),
        optimizer=optimizer,
    )
    manifest.update(
        {
            "teacher_logits_sha256": memory.teacher_sha256,
            "labels_sha256": array_sha256(memory.labels),
            "row_ids_sha256": sha_json(memory.row_ids),
        }
    )
    return memory, manifest


def changed_names(
    before: Mapping[str, str], after: Mapping[str, str]
) -> list[str]:
    if set(before) != set(after):
        raise RuntimeError("hash manifest keys changed during an audited update")
    return sorted(name for name in before if before[name] != after[name])


def run_maintenance(
    model,
    sim_modules,
    memory: TaskMemory,
    current_task: str,
    seen_tasks: Sequence[str],
    tokenized,
    device,
    args,
    audit_event: bool,
) -> tuple[float, dict | None]:
    if memory.optimizer is None:
        raise RuntimeError("PFM memory is missing its maintenance optimizer")
    selected = named_task_private(model, memory.task)
    selected_names = {name for name, _ in selected}
    assert_optimizer_membership(memory.optimizer, selected)
    dynamic = named_dynamic(model)
    forbidden = [
        (name, parameter)
        for name, parameter in dynamic
        if name not in selected_names
    ]
    before_selected = hash_named(selected) if audit_event else None
    before_forbidden = hash_named(forbidden) if audit_event else None
    non_targets = [task for task in seen_tasks if task != memory.task]
    before_probes = (
        probe_logits(
            model,
            tokenized,
            non_targets,
            device,
            args.eval_batch_size,
        )
        if audit_event and non_targets
        else {}
    )

    positions = memory.cycle.next()
    source_indices = memory.indices[positions].tolist()
    batch = single_target.batch_from_indices(
        tokenized[memory.task]["train"]["dataset"],
        source_indices,
        device,
    )
    with preserve_global_rng() as rng_before:
        model.zero_grad(set_to_none=True)
        set_trainable(model, selected)
        was_training = model.training
        model.eval()
        ids, mask, _ = batch
        single_target.set_task(model, memory.task)
        output = model(input_ids=ids, attention_mask=mask, use_cache=False)
        student = output.logits[:, : NUM_LABELS[memory.task]].float()
        teacher = torch.from_numpy(memory.teacher_logits[positions]).to(device)
        temperature = float(args.temperature)
        loss = F.kl_div(
            F.log_softmax(student / temperature, dim=-1),
            F.softmax(teacher / temperature, dim=-1),
            reduction="batchmean",
        ) * (temperature**2)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"non-finite PFM loss task={memory.task} current={current_task}"
            )
        loss.backward()
        assert_only_selected_gradients(model, selected)
        torch.nn.utils.clip_grad_norm_(
            [parameter for _, parameter in selected], 1.0
        )
        memory.optimizer.step()
        memory.optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()
    memory.events += 1
    memory.example_presentations += len(positions)

    audit = None
    if audit_event:
        after_selected = hash_named(selected)
        after_forbidden = hash_named(forbidden)
        selected_changed = changed_names(before_selected, after_selected)
        forbidden_changed = changed_names(before_forbidden, after_forbidden)
        after_probes = (
            probe_logits(
                model,
                tokenized,
                non_targets,
                device,
                args.eval_batch_size,
            )
            if non_targets
            else {}
        )
        probe_deltas = {
            task: float(
                np.max(np.abs(after_probes[task] - before_probes[task]))
            )
            for task in non_targets
        }
        audit = {
            "maintained_task": memory.task,
            "current_main_task": current_task,
            "optimizer_membership_exact": True,
            "weight_decay_zero": True,
            "selected_tensor_count": len(selected),
            "selected_changed_tensor_count": len(selected_changed),
            "selected_changed": selected_changed,
            "forbidden_changed": forbidden_changed,
            "peer_probe_max_abs_logit_delta": probe_deltas,
            "peer_probe_exact": all(value == 0.0 for value in probe_deltas.values()),
            "rng_sha256_before_restore": rng_before,
            "rng_restored_exact": True,
        }
        if forbidden_changed or not audit["peer_probe_exact"]:
            raise RuntimeError(f"maintenance locality audit failed: {audit}")
    single_target.set_task(model, current_task)
    return float(loss.detach().cpu()), audit


def stage_dormant_state(
    model,
    sim_modules,
    old_tasks: Sequence[str],
    include_private: bool,
) -> dict:
    named = []
    for task in old_tasks:
        named.extend(named_task_mixing(model, task))
        named.extend(named_task_head(model, task))
        if include_private:
            named.extend(named_task_private(model, task))
    return {
        "parameter_hashes": hash_named(named),
        "router_row_hashes": {
            task: router_row_hashes(sim_modules, task)
            for task in old_tasks
        },
    }


def assert_dormant_state_unchanged(before: Mapping, after: Mapping) -> None:
    if before != after:
        raise RuntimeError("dormant old-task state changed during main training")


def boundary_manifest(
    model,
    current_task: str,
    validation_logits: np.ndarray,
    main_losses: Sequence[float],
    memory: TaskMemory,
) -> dict:
    return {
        "shared_core": hash_named(named_shared_core(model)),
        "router_tables": hash_named(named_router_tables(model)),
        "current_task_exclusive": hash_named(
            named_task_exclusive(model, current_task)
        ),
        "current_validation_logits_sha256": array_sha256(validation_logits),
        "main_loss_sequence_sha256": array_sha256(
            np.asarray(main_losses, dtype=np.float64)
        ),
        "anchor_teacher_logits_sha256": memory.teacher_sha256,
        "anchor_rows_sha256": sha_json(memory.row_ids),
    }


def compare_boundary(
    stage: str, observed: Mapping, reference: Mapping
) -> dict:
    keys = (
        "shared_core",
        "router_tables",
        "current_task_exclusive",
        "current_validation_logits_sha256",
        "main_loss_sequence_sha256",
        "anchor_teacher_logits_sha256",
        "anchor_rows_sha256",
    )
    checks = {key: observed.get(key) == reference.get(key) for key in keys}
    if not all(checks.values()):
        failed = [key for key, passed in checks.items() if not passed]
        raise RuntimeError(
            f"paired task-boundary parity failed stage={stage}: {failed}"
        )
    return checks


def train_branch(
    model,
    sim_modules,
    arm: str,
    initial_dynamic_state: Mapping[str, torch.Tensor],
    tokenized,
    data,
    plans,
    task_order: Sequence[str],
    weights,
    device,
    args,
    branch_dir: Path,
    paired_reference: Mapping | None = None,
) -> dict:
    if arm not in ARMS:
        raise ValueError(arm)
    restore_named(model, initial_dynamic_state)
    retention._set_fixed_gamma(sim_modules, 0.75)
    retention.base.apply_task_residual_forward_mask(sim_modules, list(TASKS))
    configure_determinism(args.seed)
    model.zero_grad(set_to_none=True)

    matrix: dict[str, dict] = {}
    memories: dict[str, TaskMemory] = {}
    initial_validation_logits: dict[str, np.ndarray] = {}
    boundary_manifests = {}
    memory_manifests = {}
    maintenance_audits = []
    maintenance_losses = []
    first_audit_for_task: set[str] = set()
    main_optimizer_steps = 0
    maintenance_steps = 0
    maintenance_wall_seconds = 0.0
    started = time.time()

    if paired_reference is not None:
        canonical_initial_logits = paired_reference["initial_validation_logits"]
        canonical_boundaries = paired_reference["boundary_manifests"]
    else:
        canonical_initial_logits = initial_validation_logits
        canonical_boundaries = None

    for stage_index, task in enumerate(task_order):
        old_tasks = list(task_order[:stage_index])
        selected = named_main_update(model, task)
        set_trainable(model, selected)
        optimizer = build_adamw(selected, args.lr)
        scheduler = build_scheduler(optimizer, args.optimizer_steps_per_task)
        optimizer.zero_grad(set_to_none=True)
        dormant_before = stage_dormant_state(
            model,
            sim_modules,
            old_tasks,
            include_private=arm == "no_maintenance",
        )
        main_losses = []
        local_step = 0
        single_target.set_task(model, task)
        model.train()
        for micro_step, entry in enumerate(plans[task], start=1):
            if entry["task"] != task:
                raise RuntimeError(
                    f"task plan contamination: stage={task} entry={entry['task']}"
                )
            batch = single_target.batch_from_indices(
                tokenized[task]["train"]["dataset"],
                entry["indices"],
                device,
            )
            loss = single_target.task_loss(model, batch, task)
            scaled = (
                loss
                * float(weights[task])
                / args.gradient_accumulation_steps
            )
            scaled.backward()
            main_losses.append(float(loss.detach().cpu()))
            if micro_step % args.gradient_accumulation_steps:
                continue
            assert_router_gradient_local(sim_modules, task)
            assert_only_selected_gradients(model, selected)
            torch.nn.utils.clip_grad_norm_(
                [parameter for _, parameter in selected], 1.0
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            local_step += 1
            main_optimizer_steps += 1

            if (
                arm == "cumulative_pfm_kd"
                and old_tasks
                and local_step % args.maintenance_interval == 0
            ):
                maintenance_started = time.time()
                for old_task in old_tasks:
                    audit_event = old_task not in first_audit_for_task
                    value, audit = run_maintenance(
                        model,
                        sim_modules,
                        memories[old_task],
                        task,
                        list(task_order[: stage_index + 1]),
                        tokenized,
                        device,
                        args,
                        audit_event,
                    )
                    maintenance_losses.append(value)
                    maintenance_steps += 1
                    if audit is not None:
                        maintenance_audits.append(audit)
                        first_audit_for_task.add(old_task)
                maintenance_wall_seconds += time.time() - maintenance_started
                set_trainable(model, selected)
                single_target.set_task(model, task)
                model.train()

            if local_step == 1 or local_step % 100 == 0:
                print(
                    f"[TweetEval cumulative] arm={arm} task={task} "
                    f"step={local_step}/{args.optimizer_steps_per_task} "
                    f"maintenance={maintenance_steps}",
                    flush=True,
                )
        if local_step != args.optimizer_steps_per_task:
            raise RuntimeError(
                f"optimizer-step mismatch task={task}: "
                f"{local_step} != {args.optimizer_steps_per_task}"
            )

        dormant_after = stage_dormant_state(
            model,
            sim_modules,
            old_tasks,
            include_private=arm == "no_maintenance",
        )
        assert_dormant_state_unchanged(dormant_before, dormant_after)

        seen_tasks = list(task_order[: stage_index + 1])
        row, raw_logits = evaluate_seen(
            model,
            tokenized,
            seen_tasks,
            canonical_initial_logits,
            device,
            args,
        )
        if task not in canonical_initial_logits:
            canonical_initial_logits[task] = raw_logits[task].copy()
            row[task].update(
                output_fidelity(
                    canonical_initial_logits[task],
                    raw_logits[task],
                    args.temperature,
                )
            )
        initial_validation_logits[task] = raw_logits[task].copy()
        if paired_reference is not None:
            expected_logits = canonical_initial_logits[task]
            if array_sha256(raw_logits[task]) != array_sha256(expected_logits):
                raise RuntimeError(
                    f"current-task initial_training logits diverged task={task}"
                )
        matrix[task] = row

        memory, memory_manifest = build_memory(
            model,
            tokenized,
            data,
            task,
            device,
            args,
            with_optimizer=arm == "cumulative_pfm_kd",
        )
        memories[task] = memory
        memory_manifests[task] = memory_manifest
        boundary = boundary_manifest(
            model,
            task,
            raw_logits[task],
            main_losses,
            memory,
        )
        if canonical_boundaries is not None:
            boundary["paired_parity"] = compare_boundary(
                task, boundary, canonical_boundaries[task]
            )
        boundary_manifests[task] = boundary

    metrics = continual_matrix_metrics(matrix, task_order)
    final_stage = task_order[-1]
    final_logits = {}
    final_fidelity = {}
    for task in task_order:
        logits, _ = collect_task_logits(
            model,
            tokenized,
            task,
            device,
            args.eval_batch_size,
            args.eval_row_cap,
        )
        final_logits[task] = logits
        final_fidelity[task] = output_fidelity(
            canonical_initial_logits[task],
            logits,
            args.temperature,
        )
        matrix[final_stage][task].update(final_fidelity[task])

    result = {
        "status": "completed",
        "arm": arm,
        "seed": args.seed,
        "smoke": args.smoke,
        "task_order": list(task_order),
        "matrix": matrix,
        "metrics": metrics,
        "final_fidelity_by_task": final_fidelity,
        "boundary_manifests": boundary_manifests,
        "memory_manifests": memory_manifests,
        "maintenance_audits": maintenance_audits,
        "resource_accounting": {
            "wall_seconds": time.time() - started,
            "maintenance_wall_seconds": maintenance_wall_seconds,
            "main_optimizer_steps": main_optimizer_steps,
            "maintenance_backward_calls": maintenance_steps,
            "anchor_rows_total": sum(
                len(memory.indices) for memory in memories.values()
            ),
            "maintenance_example_presentations_total": sum(
                memory.example_presentations for memory in memories.values()
            ),
            "maintenance_events_by_task": {
                task: memory.events for task, memory in memories.items()
            },
        },
        "integrity": {
            "main_optimizer_weight_decay_zero": True,
            "maintenance_optimizer_weight_decay_zero": True,
            "old_task_nonprivate_state_unchanged": True,
            "old_task_private_state_unchanged_without_maintenance": (
                arm == "no_maintenance"
            ),
            "all_audited_maintenance_updates_local": all(
                not audit["forbidden_changed"]
                and audit["peer_probe_exact"]
                and audit["rng_restored_exact"]
                for audit in maintenance_audits
            ),
            "paired_boundary_parity_exact": (
                paired_reference is None
                or all(
                    all(boundary["paired_parity"].values())
                    for boundary in boundary_manifests.values()
                )
            ),
        },
    }
    write_json(branch_dir / "matrix.json", matrix)
    write_json(branch_dir / "summary.json", result)
    np.savez_compressed(
        branch_dir / "final_validation_logits.npz",
        **{task: logits for task, logits in final_logits.items()},
    )
    result["initial_validation_logits"] = initial_validation_logits
    result["final_validation_logits"] = final_logits
    return result


def runtime_audit_rows(
    data: Mapping,
    task_order: Sequence[str],
    model: nn.Module,
) -> list[dict]:
    final_model = "LlamaForSequenceClassification+TweetEvalPerTaskHead"
    rows = []
    for task in task_order:
        labels = set(data[task]["train"]["labels"])
        private = named_task_private(model, task)
        mixing = named_task_mixing(model, task)
        head = named_task_head(model, task)
        node_present = bool(private and mixing and head)
        rows.append(
            {
                "task": task,
                "split": "train+validation",
                "variant": "no_maintenance+cumulative_pfm_kd",
                "train_rows": len(data[task]["train"]["rows"]),
                "test_rows": len(data[task]["val"]["rows"]),
                "train_patients": "NA",
                "test_patients": "NA",
                "patient_overlap": "NA",
                "label_diversity_pass": len(labels) == NUM_LABELS[task],
                "required_node": "private+mixing+router+head",
                "required_node_present": node_present,
                "required_node_code_hook": (
                    "named_task_private|named_task_mixing|"
                    "named_router_tables|named_task_head"
                ),
                "required_input_prefix": "input_ids+attention_mask+task_id",
                "required_input_present": True,
                "forbidden_artifact": "validation_rows_in_training",
                "forbidden_artifact_present": False,
                "forbidden_artifact_role": "forbidden",
                "matched_control": "same_initial_state_no_maintenance",
                "matched_control_present": True,
                "final_model_class": final_model,
                "final_prediction_columns": (
                    "official_metric+accuracy+teacher_kl+prediction_agreement"
                ),
                "audit_pass": node_present and len(labels) == NUM_LABELS[task],
                "block_reason": "",
            }
        )
    return rows


def write_runtime_audits(
    output_dir: Path,
    data: Mapping,
    data_checks: Mapping,
    task_order: Sequence[str],
    plans: Mapping,
    model: nn.Module,
    topology: Mapping,
) -> None:
    dynamic_names = {name for name, _ in named_dynamic(model)}
    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if dynamic_names != trainable_names:
        missing = sorted(trainable_names - dynamic_names)
        extra = sorted(dynamic_names - trainable_names)
        raise RuntimeError(
            "dynamic-state coverage mismatch: "
            f"missing={missing[:8]} extra={extra[:8]}"
        )
    rows = runtime_audit_rows(data, task_order, model)
    if not all(row["audit_pass"] for row in rows):
        raise RuntimeError("pre-fit implementation audit failed")
    fieldnames = list(rows[0])
    with (output_dir / "implementation_audit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    shutil.copy2(
        ROOT / "protocols/tweeteval_cumulative/consumed_feature_manifest.csv",
        output_dir / "consumed_feature_manifest.csv",
    )
    with (output_dir / "baseline_provenance_audit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "baseline_id",
                "display_name",
                "source_artifact",
                "prediction_column",
                "target_column",
                "row_universe",
                "split_policy",
                "aggregation_policy",
                "metric",
                "recomputed_value",
                "expected_locked_value",
                "absolute_difference",
                "provenance_status",
                "allowed_claim",
                "block_reason",
            ]
        )
        writer.writerow(
            [
                "no_maintenance_same_shared_trajectory",
                "No maintenance",
                "same runner and restored initial trainable state",
                "per-task validation logits",
                "TweetEval validation labels",
                "same task rows as cumulative_pfm_kd",
                "train-only optimization; validation-only evaluation",
                "paired task and seed",
                "official metric and continual matrix metrics",
                "",
                "",
                "",
                "locked_paired_runtime_baseline",
                "within-run paired comparison",
                "",
            ]
        )
    prefit = {
        "status": "passed_prefit",
        "task_order": list(task_order),
        "arms": list(ARMS),
        "data_checks_pass": all(item["pass"] for item in data_checks.values()),
        "plan_sha256_by_task": {
            task: plans[task]["manifest"]["plan_sha256"]
            for task in task_order
        },
        "parameter_counts": {
            "shared_core": sum(
                parameter.numel()
                for _, parameter in named_shared_core(model)
            ),
            "router_tables": sum(
                parameter.numel()
                for _, parameter in named_router_tables(model)
            ),
            "private_by_task": {
                task: sum(
                    parameter.numel()
                    for _, parameter in named_task_private(model, task)
                )
                for task in task_order
            },
            "mixing_by_task": {
                task: sum(
                    parameter.numel()
                    for _, parameter in named_task_mixing(model, task)
                )
                for task in task_order
            },
            "head_by_task": {
                task: sum(
                    parameter.numel()
                    for _, parameter in named_task_head(model, task)
                )
                for task in task_order
            },
        },
        "dynamic_state_coverage_exact": True,
        "dynamic_tensor_count": len(dynamic_names),
        "topology": topology,
    }
    write_json(output_dir / "prefit_audit.json", prefit)


def strip_internal_arrays(result: Mapping) -> dict:
    return {
        key: value
        for key, value in result.items()
        if key not in {
            "initial_validation_logits",
            "final_validation_logits",
        }
    }


def run_experiment(args) -> dict:
    method_contract = json.loads(args.method_contract.read_text(encoding="utf-8"))
    baseline_contract = json.loads(
        args.baseline_contract.read_text(encoding="utf-8")
    )
    if method_contract.get("status") != "method_locked":
        raise RuntimeError("method contract is not locked")
    if tuple(method_contract.get("task_order", [])) != CANONICAL_TASK_ORDER:
        raise RuntimeError("method contract task order drift")
    if tuple(method_contract.get("arms", [])) != ARMS:
        raise RuntimeError("method contract arm drift")
    if baseline_contract.get("provenance_status") != (
        "locked_paired_runtime_baseline"
    ):
        raise RuntimeError("paired baseline provenance is not locked")
    formal = method_contract["formal_protocol"]
    if args.model != formal["model"]:
        raise RuntimeError(
            f"model drift: {args.model} != {formal['model']}"
        )
    if tuple(args.target_modules) != tuple(formal["target_modules"]):
        raise RuntimeError(
            "target-module drift: "
            f"{tuple(args.target_modules)} != {tuple(formal['target_modules'])}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.method_contract, args.output_dir / "method.json")
    shutil.copy2(
        args.baseline_contract, args.output_dir / "baseline.json"
    )
    shutil.copy2(args.audit_manifest, args.output_dir / "data_manifest.json")
    audit_manifest = json.loads(
        args.audit_manifest.read_text(encoding="utf-8")
    )
    if audit_manifest.get("file_manifest_sha256") != LOCKED_MANIFEST_SHA256:
        raise RuntimeError("TweetEval data manifest identity drift")

    if args.smoke:
        task_order = CANONICAL_TASK_ORDER[:3]
        args.optimizer_steps_per_task = 16
        args.gradient_accumulation_steps = 1
        args.batch_size = 2
        args.anchor_rows = 16
        args.maintenance_interval = 8
        args.maintenance_rows = 8
        args.eval_row_cap = 64
    else:
        task_order = CANONICAL_TASK_ORDER
        locked = {
            "model": formal["model"],
            "target_modules": tuple(formal["target_modules"]),
            "optimizer_steps_per_task": formal["optimizer_steps_per_task"],
            "gradient_accumulation_steps": formal[
                "gradient_accumulation_steps"
            ],
            "batch_size": formal["batch_size"],
            "anchor_rows": formal["anchor_rows_per_task"],
            "maintenance_interval": formal[
                "maintenance_interval_main_steps"
            ],
            "maintenance_rows": formal[
                "maintenance_rows_per_old_task_event"
            ],
            "temperature": formal["temperature"],
            "lr": formal["main_learning_rate"],
            "maintenance_lr": formal["maintenance_learning_rate"],
        }
        observed = {
            "model": args.model,
            "target_modules": tuple(args.target_modules),
            "optimizer_steps_per_task": args.optimizer_steps_per_task,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "batch_size": args.batch_size,
            "anchor_rows": args.anchor_rows,
            "maintenance_interval": args.maintenance_interval,
            "maintenance_rows": args.maintenance_rows,
            "temperature": args.temperature,
            "lr": args.lr,
            "maintenance_lr": args.maintenance_lr,
        }
        if observed != locked:
            drift = {
                key: {"observed": observed[key], "locked": locked[key]}
                for key in locked
                if observed[key] != locked[key]
            }
            raise RuntimeError(f"formal protocol drift: {drift}")
    if args.optimizer_steps_per_task % args.maintenance_interval != 0:
        raise RuntimeError(
            "optimizer steps per task must be divisible by maintenance interval"
        )

    configure_determinism(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("cumulative TweetEval PFM requires CUDA")
    device = torch.device("cuda")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data = load_train_val(args.dataset_root)
    data_checks = validate_against_audit(
        data,
        audit_manifest,
        target_task=task_order[0],
        tasks=TASKS,
    )
    tokenized = single_target.tokenize(data, tokenizer, args.max_length)
    row_ids = {task: data[task]["train"]["row_ids"] for task in TASKS}
    plans = {}
    for task in task_order:
        entries, manifest = build_single_task_plan(
            task,
            row_ids,
            args.optimizer_steps_per_task
            * args.gradient_accumulation_steps,
            args.batch_size,
            args.data_seed,
        )
        plans[task] = {"entries": entries, "manifest": manifest}
    write_json(
        args.output_dir / "stream_manifest.json",
        {
            "seed": args.seed,
            "data_seed": args.data_seed,
            "task_order": list(task_order),
            "plans": {
                task: plans[task]["manifest"] for task in task_order
            },
        },
    )

    model, sim_modules, topology = build_model(args, tokenizer, device)
    expected_topology = {
        "shared_r": formal["shared_rank"],
        "task_r": formal["private_rank"],
        "shared_b_experts": formal["shared_b_experts"],
        "gamma": formal["gamma"],
        "target_modules": list(formal["target_modules"]),
        "active_private_tasks": list(TASKS),
        "sequence_protocol": "cumulative_all_acquired_tasks",
    }
    if topology != expected_topology:
        raise RuntimeError(
            f"model topology drift: {topology} != {expected_topology}"
        )
    write_runtime_audits(
        args.output_dir,
        data,
        data_checks,
        task_order,
        plans,
        model,
        topology,
    )
    dynamic = named_dynamic(model)
    initial_dynamic_state = snapshot_named(dynamic)
    plan_entries = {task: plans[task]["entries"] for task in task_order}
    weights = task_weights(data)

    no_maintenance = train_branch(
        model,
        sim_modules,
        "no_maintenance",
        initial_dynamic_state,
        tokenized,
        data,
        plan_entries,
        task_order,
        weights,
        device,
        args,
        args.output_dir / "arms/no_maintenance",
    )
    cumulative = train_branch(
        model,
        sim_modules,
        "cumulative_pfm_kd",
        initial_dynamic_state,
        tokenized,
        data,
        plan_entries,
        task_order,
        weights,
        device,
        args,
        args.output_dir / "arms/cumulative_pfm_kd",
        paired_reference=no_maintenance,
    )
    paired = {
        "status": "completed_smoke" if args.smoke else "completed_formal",
        "scientific_interpretation_authorized": bool(
            cumulative["integrity"]["paired_boundary_parity_exact"]
            and cumulative["integrity"][
                "all_audited_maintenance_updates_local"
            ]
        ),
        "claim_scope": "single_seed_smoke" if args.smoke else "single_seed_formal",
        "seed": args.seed,
        "task_order": list(task_order),
        "arms": {
            "no_maintenance": strip_internal_arrays(no_maintenance),
            "cumulative_pfm_kd": strip_internal_arrays(cumulative),
        },
        "paired_deltas": {
            key: (
                cumulative["metrics"][key]
                - no_maintenance["metrics"][key]
            )
            for key in (
                "final_average_task_performance",
                "average_forgetting",
                "average_normalized_retention",
                "backward_transfer",
            )
        },
        "runtime_gates": {
            "shared_trajectory_exact": cumulative["integrity"][
                "paired_boundary_parity_exact"
            ],
            "maintenance_locality_exact": cumulative["integrity"][
                "all_audited_maintenance_updates_local"
            ],
            "complete_no_maintenance_matrix": True,
            "complete_cumulative_pfm_matrix": True,
        },
        "runner_sha256": file_sha256(Path(__file__)),
    }
    if not paired["scientific_interpretation_authorized"]:
        raise RuntimeError(f"runtime audit blocked interpretation: {paired}")
    write_json(args.output_dir / "paired_summary.json", paired)
    write_json(
        args.output_dir / "runtime_audit.json",
        {
            "status": "passed",
            "runtime_gates": paired["runtime_gates"],
            "smoke": args.smoke,
            "full_training_authorized": False,
            "next_gate": (
                "Review the three-task smoke before authorizing the "
                "six-task formal run."
            ),
        },
    )
    return paired


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--maintenance_lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--optimizer_steps_per_task", type=int, default=2048)
    parser.add_argument("--anchor_rows", type=int, default=256)
    parser.add_argument("--maintenance_interval", type=int, default=64)
    parser.add_argument("--maintenance_rows", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--eval_row_cap", type=int, default=0)
    parser.add_argument(
        "--attn_implementation",
        choices=["flash_attention_2", "sdpa", "eager", "none"],
        default="flash_attention_2",
    )
    parser.add_argument(
        "--method_contract",
        type=Path,
        default=ROOT
        / "protocols/tweeteval_cumulative/method.json",
    )
    parser.add_argument(
        "--baseline_contract",
        type=Path,
        default=ROOT
        / "protocols/tweeteval_cumulative/baseline.json",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in (
        args.dataset_root,
        args.audit_manifest,
        args.method_contract,
        args.baseline_contract,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    try:
        run_experiment(args)
    except Exception as error:
        if args.output_dir.exists():
            write_json(
                args.output_dir / "run_failure.json",
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
        raise


if __name__ == "__main__":
    main()
