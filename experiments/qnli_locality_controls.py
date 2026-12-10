#!/usr/bin/env python3
"""Matched-checkpoint QNLI PFM and DER++ locality-control runner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_source_training as retention  # noqa: E402
from pfm.integrity import (  # noqa: E402
    other_private_b_is_zero,
    private_selector,
    tensor_hashes,
)
from pfm.replay_accounting import (  # noqa: E402
    LLAMA2_7B_ACTIVE_PARAMETERS,
    PFM_POINTS,
    estimated_transformer_flops,
    locked_point,
    pfm_budget,
)
from pfm.qnli_maintenance import (  # noqa: E402
    maintenance_loss,
    nested_anchor_indices,
    qnli_fidelity_metrics,
    unseen_train_indices,
)


ARMS = (
    "private_kd",
    "all_peft_kd",
    "private_kd_ce",
    "all_peft_kd_ce",
    "private_der",
    "all_peft_der",
    "private_derpp_objective",
    "same_parent_derpp_full",
    "isolated_private_derpp_objective",
)
STUDIES = ("qnli_locality_controls",)
POST_STEP_KD_ARMS = (
    "private_kd",
    "all_peft_kd",
)
POST_STEP_KD_CE_ARMS = (
    "private_kd_ce",
    "all_peft_kd_ce",
)
POST_STEP_PFM_ARMS = (*POST_STEP_KD_ARMS, *POST_STEP_KD_CE_ARMS)
ONLINE_DERPP_ARMS = (
    "private_derpp_objective",
    "same_parent_derpp_full",
)
ONLINE_DER_ARMS = (
    "private_der",
    "all_peft_der",
)
ONLINE_REPLAY_ARMS = (*ONLINE_DER_ARMS, *ONLINE_DERPP_ARMS)
PRIVATE_ONLINE_REPLAY_ARMS = (
    "private_der",
    "private_derpp_objective",
)
INDEPENDENT_PRIVATE_ARMS = (
    *POST_STEP_PFM_ARMS,
    "isolated_private_derpp_objective",
)
PEER_EXACT_MAINTENANCE_ARMS = (
    "private_kd",
    "private_kd_ce",
    "isolated_private_derpp_objective",
)
ISOLATED_PRIVATE_DERPP_ARM = "isolated_private_derpp_objective"
TASK_RESIDUAL_ROUTING_SCOPES = ("target_only", "all_tasks")
MAINTENANCE_AUDIT_POLICIES = ("boundary_full", "full_every_update")


def sha_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_named_cpu_tensors(tensors) -> str:
    """Hash an ordered named-tensor snapshot without another device transfer."""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def sha_json_value(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def maintenance_audit_level(policy: str, update_index: int, total_updates: int) -> str:
    """Return the locked audit level for one maintenance optimizer update."""
    if policy not in MAINTENANCE_AUDIT_POLICIES:
        raise ValueError(f"unknown maintenance audit policy: {policy}")
    if total_updates <= 0 or not 1 <= update_index <= total_updates:
        raise ValueError(
            "invalid maintenance audit index: "
            f"update={update_index} total={total_updates}"
        )
    if policy == "full_every_update":
        return "full_legacy"
    if total_updates == 1:
        return "full_first_final"
    if update_index == 1:
        return "full_first"
    if update_index == total_updates:
        return "full_final"
    return "lightweight"


def logits_fingerprint(model, loader, task, device):
    """Hash ordered float32 logits for parity without retaining row tensors."""
    digest = hashlib.sha256()
    rows = 0
    batches = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for batch in loader:
            ids, mask, _ = batch
            logits = logits_for(model, ids, mask, task, device).detach().cpu().contiguous()
            digest.update(str(tuple(logits.shape)).encode("ascii"))
            digest.update(logits.view(torch.uint8).numpy().tobytes())
            rows += int(logits.shape[0])
            batches += 1
    if was_training:
        model.train()
    return {
        "task": task,
        "rows": rows,
        "batches": batches,
        "dtype": "torch.float32",
        "sha256": digest.hexdigest(),
    }


def expected_task_residual_enabled_tasks(scope: str) -> list[str]:
    if scope == "target_only":
        return [retention.TARGET_TASK]
    if scope == "all_tasks":
        return list(retention.TASKS)
    raise ValueError(f"unknown task-residual routing scope: {scope}")


def apply_and_audit_task_residual_routing(sim_modules, scope: str) -> dict:
    """Apply one explicit routing identity and verify every wrapped module."""
    expected = expected_task_residual_enabled_tasks(scope)
    expected_set = set(expected)
    modules = list(sim_modules)
    if not modules:
        raise RuntimeError("task-residual routing audit found no shared-private LoRA modules")

    retention.base.apply_task_residual_forward_mask(modules, expected)
    records = []
    for index, module in enumerate(modules):
        has_setter = hasattr(module, "set_task_residual_enabled_tasks")
        observed_raw = getattr(module, "task_residual_enabled_tasks", None)
        observed = sorted(observed_raw) if observed_raw is not None else None
        observed_set = set(observed or [])
        record = {
            "module_index": int(index),
            "module_class": type(module).__name__,
            "has_routing_setter": bool(has_setter),
            "enabled_tasks": observed,
            "matches_expected": bool(
                has_setter
                and observed_raw is not None
                and observed_set == expected_set
            ),
        }
        records.append(record)

    serialized = json.dumps(
        records, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    auditable = sum(
        int(record["has_routing_setter"] and record["enabled_tasks"] is not None)
        for record in records
    )
    matching = sum(int(record["matches_expected"]) for record in records)
    audit = {
        "schema": "qnli_fairness_routing/v1",
        "scope": scope,
        "expected_enabled_tasks": sorted(expected_set),
        "module_count": len(records),
        "auditable_module_count": auditable,
        "matching_module_count": matching,
        "all_modules_auditable": auditable == len(records),
        "all_modules_match": matching == len(records),
        "module_audit_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        "per_module": records,
    }
    if not audit["all_modules_auditable"] or not audit["all_modules_match"]:
        raise RuntimeError(
            "task-residual routing audit failed: "
            f"scope={scope} auditable={auditable}/{len(records)} "
            f"matching={matching}/{len(records)}"
        )
    return audit


def validate_routing_correction_contract(path: Path, scope: str) -> dict:
    payload = json.loads(path.read_text())
    required = payload.get("machine_contract", {}).get(
        "required_routing_record", {}
    )
    if payload.get("status") != "paper_final_semantic_correction_locked":
        raise RuntimeError("routing correction contract is not locked")
    if payload.get("correction_id") != "qnli_fairness_routing_and_peer_reference_v1":
        raise RuntimeError("unexpected routing correction identity")
    if required.get("scope") != scope:
        raise RuntimeError(
            "routing correction scope mismatch: "
            f"contract={required.get('scope')} requested={scope}"
        )
    if sorted(required.get("expected_enabled_tasks", [])) != sorted(
        expected_task_residual_enabled_tasks(scope)
    ):
        raise RuntimeError("routing correction task universe mismatch")
    return payload


def optimizer_tensor_bytes(optimizer: torch.optim.Optimizer) -> int:
    return int(
        sum(
            value.numel() * value.element_size()
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
        )
    )


def named_private(model):
    """Select the target-private LoRA A/B factors writable in primary PFM.

    This implements the writable subset specified below Eq. `pfm`. Shared
    LoRA, routing, mixing, heads, and peer-private factors are excluded.
    """
    return [
        (n, p) for n, p in model.named_parameters()
        if f".task_lora.{retention.TARGET_TASK}." in n
        and (n.endswith("lora_A") or n.endswith("lora_B"))
    ]


def named_shared(model):
    return [
        (n, p) for n, p in model.named_parameters()
        if p.requires_grad and ".task_lora." not in n
    ]


def named_matched_shared(model):
    """Pick a deterministic shared-LoRA subset matching one private memory."""
    private_count = sum(param.numel() for _, param in named_private(model))
    candidates = sorted(
        (
            (name, param) for name, param in named_shared(model)
            if ".shared_lora." in name
            and (name.endswith("lora_A") or name.endswith("lora_B"))
        ),
        key=lambda item: item[0],
    )
    selected = []
    selected_count = 0
    for name, param in candidates:
        if selected_count + param.numel() > private_count:
            continue
        selected.append((name, param))
        selected_count += param.numel()
        if selected_count == private_count:
            break
    if selected_count != private_count:
        raise RuntimeError(
            "cannot construct exact matched shared subset: "
            f"selected={selected_count} private={private_count}"
        )
    return selected


def named_for_arm(model, arm):
    """Return the exact parameter set used by an arm's maintenance update."""
    if arm not in ARMS:
        raise ValueError(f"unsupported ablation arm: {arm}")
    if arm in {
        "all_peft_der",
        "same_parent_derpp_full",
        "all_peft_kd",
        "all_peft_kd_ce",
    }:
        return [
            (name, param)
            for name, param in model.named_parameters()
            if param.requires_grad
        ]
    return named_private(model)


def maintenance_objective_for_arm(arm):
    if arm in POST_STEP_KD_ARMS:
        return "private_kd"
    if arm in POST_STEP_KD_CE_ARMS:
        return "private_kd_ce"
    raise ValueError(f"arm has no post-step PFM objective: {arm}")


def build_maintenance_optimizer(model, arm, lr):
    selected = named_for_arm(model, arm)
    if not selected:
        raise RuntimeError(f"no maintenance parameters selected for arm={arm}")
    optimizer = torch.optim.AdamW([param for _, param in selected], lr=lr)
    return optimizer, {name for name, _ in selected}


@contextmanager
def only_train(model, selected_names):
    old = {name: bool(param.requires_grad) for name, param in model.named_parameters()}
    try:
        for name, param in model.named_parameters():
            param.requires_grad = name in selected_names
        yield
    finally:
        for name, param in model.named_parameters():
            param.requires_grad = old[name]


def logits_for(model, ids, mask, task, device):
    retention.base.set_model_task(model, task)
    out = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
    n_labels = 3 if task == "mnli" else (1 if task == "stsb" else 2)
    return out.logits[:, :n_labels].float()


def stack_dataset_rows(dataset, indices):
    ids, masks, labels = [], [], []
    for index in np.asarray(indices, dtype=np.int64).tolist():
        row = dataset[index]
        ids.append(row[0])
        masks.append(row[1])
        labels.append(row[2])
    return torch.stack(ids), torch.stack(masks), torch.stack(labels)


def predict_rows(model, ids, masks, task, device, batch_size):
    was_training = model.training
    model.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            values.append(
                logits_for(
                    model,
                    ids[start : start + batch_size],
                    masks[start : start + batch_size],
                    task,
                    device,
                ).cpu()
            )
    if was_training:
        model.train()
    return torch.cat(values, dim=0)


def build_anchor(model, dataset, args, device, output_dir):
    selected, nested_manifest = nested_anchor_indices(
        len(dataset),
        data_seed=args.data_seed,
        stable_seed=retention.base.stable_int_seed,
    )
    indices = selected[int(args.anchor_rows)]
    ids, masks, labels = stack_dataset_rows(dataset, indices)
    was_training = model.training
    model.eval()
    teacher_cuda_start = None
    teacher_cuda_end = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        teacher_cuda_start = torch.cuda.Event(enable_timing=True)
        teacher_cuda_end = torch.cuda.Event(enable_timing=True)
        teacher_cuda_start.record()
    teacher_wall_start = time.perf_counter()
    teacher = predict_rows(
        model,
        ids,
        masks,
        retention.TARGET_TASK,
        device,
        args.maintenance_batch_size,
    )
    teacher_cuda_milliseconds = 0.0
    if device.type == "cuda":
        teacher_cuda_end.record()
        torch.cuda.synchronize(device)
        teacher_cuda_milliseconds = float(
            teacher_cuda_start.elapsed_time(teacher_cuda_end)
        )
    teacher_wall_seconds = float(time.perf_counter() - teacher_wall_start)
    if was_training:
        model.train()
    generator = torch.Generator().manual_seed(
        retention.base.stable_int_seed(args.data_seed, "pfm_teacher_shuffle")
    )
    permutation = torch.randperm(len(teacher), generator=generator)
    manifest = {
        "source_split": "qnli_train_only",
        "row_count": len(indices),
        "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
        "teacher_logits_sha256": sha_tensor(teacher),
        "shuffled_teacher_logits_sha256": sha_tensor(teacher[permutation]),
        "teacher_temperature": args.temperature,
        "teacher_forward_calls": int((len(ids) + args.maintenance_batch_size - 1) // args.maintenance_batch_size),
        "teacher_nonpadding_tokens": int(masks.sum().item()),
        "teacher_wall_seconds": teacher_wall_seconds,
        "teacher_cuda_milliseconds": teacher_cuda_milliseconds,
        "nested_memory": nested_manifest,
        "selected_indices": indices.tolist(),
        "maximum_memory_indices_sha256": nested_manifest["indices_sha256"][
            "1024"
        ],
    }
    torch.save(
        {"ids": ids, "masks": masks, "labels": labels, "teacher": teacher},
        output_dir / "anchor_payload.pt",
    )
    manifest["serialized_payload_bytes"] = int(
        (output_dir / "anchor_payload.pt").stat().st_size
    )
    (output_dir / "anchor_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    np.save(output_dir / "anchor_indices.npy", indices)
    np.save(output_dir / "maximum_memory_indices.npy", selected[1024])
    return {
        "ids": ids,
        "masks": masks,
        "labels": labels,
        "teacher": teacher,
        "permutation": permutation,
        "indices": torch.from_numpy(indices),
        "maximum_memory_indices": torch.from_numpy(selected[1024]),
    }, manifest


def build_fidelity_reference(
    model,
    train_dataset,
    val_loader,
    anchor,
    args,
    device,
    output_dir,
):
    unseen_indices = unseen_train_indices(
        len(train_dataset),
        excluded=anchor["maximum_memory_indices"].numpy(),
        count=args.unseen_train_rows,
        data_seed=args.data_seed,
        stable_seed=retention.base.stable_int_seed,
    )
    unseen_ids, unseen_masks, unseen_labels = stack_dataset_rows(
        train_dataset, unseen_indices
    )
    unseen_teacher = predict_rows(
        model,
        unseen_ids,
        unseen_masks,
        retention.TARGET_TASK,
        device,
        args.eval_batch_size,
    )

    validation_ids = []
    validation_masks = []
    validation_labels = []
    for ids, masks, labels in val_loader:
        validation_ids.append(ids)
        validation_masks.append(masks)
        validation_labels.append(labels)
    validation_ids = torch.cat(validation_ids)
    validation_masks = torch.cat(validation_masks)
    validation_labels = torch.cat(validation_labels)
    validation_teacher = predict_rows(
        model,
        validation_ids,
        validation_masks,
        retention.TARGET_TASK,
        device,
        args.eval_batch_size,
    )

    reference = {
        "anchor": {
            "ids": anchor["ids"],
            "masks": anchor["masks"],
            "labels": anchor["labels"],
            "initial_training_logits": anchor["teacher"],
            "indices": anchor["indices"],
        },
        "unseen_train": {
            "ids": unseen_ids,
            "masks": unseen_masks,
            "labels": unseen_labels,
            "initial_training_logits": unseen_teacher,
            "indices": torch.from_numpy(unseen_indices),
        },
        "validation": {
            "ids": validation_ids,
            "masks": validation_masks,
            "labels": validation_labels,
            "initial_training_logits": validation_teacher,
            "indices": torch.arange(len(validation_labels)),
        },
    }
    manifest = {
        "schema": "qnli_pfm_fidelity_reference/v1",
        "universes": {
            name: {
                "rows": int(len(payload["labels"])),
                "indices_sha256": sha_tensor(payload["indices"]),
                "labels_sha256": sha_tensor(payload["labels"]),
                "initial_training_logits_sha256": sha_tensor(
                    payload["initial_training_logits"]
                ),
            }
            for name, payload in reference.items()
        },
        "unseen_train_excludes_maximum_memory": not bool(
            set(unseen_indices.tolist())
            & set(anchor["maximum_memory_indices"].numpy().tolist())
        ),
        "validation_split": "official_qnli_validation_first_2048",
    }
    if not manifest["unseen_train_excludes_maximum_memory"]:
        raise RuntimeError("unseen-train fidelity rows overlap the memory")
    (output_dir / "fidelity_reference_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    np.save(output_dir / "unseen_train_indices.npy", unseen_indices)
    return reference, manifest


def evaluate_fidelity(
    model,
    reference,
    args,
    device,
    output_dir,
    artifact_name="fidelity_logits.pt",
):
    metrics = {}
    rows = {}
    artifact = {}
    for name, payload in reference.items():
        candidate = predict_rows(
            model,
            payload["ids"],
            payload["masks"],
            retention.TARGET_TASK,
            device,
            args.eval_batch_size,
        )
        universe_metrics, universe_rows = qnli_fidelity_metrics(
            payload["labels"].numpy(),
            payload["initial_training_logits"].numpy(),
            candidate.numpy(),
            temperature=args.temperature,
        )
        metrics[name] = universe_metrics
        rows[name] = universe_rows
        artifact[name] = {
            "indices": payload["indices"],
            "labels": payload["labels"],
            "initial_training_logits": payload["initial_training_logits"],
            "candidate_logits": candidate,
        }
    path = output_dir / artifact_name
    torch.save(artifact, path)
    return metrics, rows, {
        "path": str(path),
        "sha256": sha_file(path),
        "bytes": int(path.stat().st_size),
    }


def save_task_outputs(
    model,
    val_loaders,
    tasks,
    device,
    output_dir,
    artifact_name,
):
    outputs = {}
    for task in tasks:
        logits = []
        labels = []
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for ids, masks, batch_labels in val_loaders[task]:
                logits.append(
                    logits_for(model, ids, masks, task, device).cpu()
                )
                labels.append(batch_labels.cpu())
        if was_training:
            model.train()
        outputs[task] = {
            "logits": torch.cat(logits),
            "labels": torch.cat(labels),
        }
    path = output_dir / artifact_name
    torch.save(outputs, path)
    return {
        "path": str(path),
        "sha256": sha_file(path),
        "bytes": int(path.stat().st_size),
        "tasks": list(tasks),
        "rows": {
            task: int(len(payload["labels"]))
            for task, payload in outputs.items()
        },
    }


class AnchorCycle:
    def __init__(self, anchor, batch_size, seed):
        self.anchor = anchor
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.offset = 0

    def next(self):
        if self.offset + self.batch_size > len(self.order):
            self.order = torch.randperm(len(self.anchor["ids"]), generator=self.generator)
            self.offset = 0
        index = self.order[self.offset:self.offset + self.batch_size]
        self.offset += self.batch_size
        return {
            key: self.anchor[key][index]
            for key in ("ids", "masks", "labels", "teacher")
        }, index


class CountingStream:
    """Add row/token accounting without changing the wrapped stream order."""

    def __init__(self, stream):
        self.stream = stream
        self.rows = 0
        self.tokens = 0

    def __len__(self):
        return len(self.stream)

    def __iter__(self):
        for batch, task in self.stream:
            self.rows += int(batch[0].shape[0])
            self.tokens += int(batch[1].sum().item())
            yield batch, task

    @property
    def stream_hash(self):
        return self.stream.stream_hash


def peer_probe(model, batch, task, device):
    ids, mask, _ = batch
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = logits_for(model, ids, mask, task, device).cpu()
    if was_training:
        model.train()
    return logits


def run_maintenance(
    model,
    optimizer,
    arm,
    micro_batches,
    anchor,
    args,
    device,
    peer_batch,
    audit_level,
    audit_peer_logits=False,
):
    """Apply one PFM update and audit the hard-routing locality condition.

    The objective matches Eq. `pfm`. Parameter membership and gradients are
    checked against the target-private selector, while the optional peer probe
    verifies the immediate output identity in Eq. `locality`.
    """
    if arm not in POST_STEP_PFM_ARMS:
        raise ValueError(
            "post-step PFM maintenance received an unsupported arm: "
            f"{arm}"
        )
    objective_arm = maintenance_objective_for_arm(arm)
    private = named_private(model)
    if len(private) != 256:
        raise RuntimeError(f"expected 256 QNLI private A/B tensors, found {len(private)}")
    selected = named_for_arm(model, arm)
    selected_names = {name for name, _ in selected}
    optimizer_param_ids = {
        id(param) for group in optimizer.param_groups for param in group["params"]
    }
    selected_param_ids = {id(param) for _, param in selected}
    if optimizer_param_ids != selected_param_ids:
        raise RuntimeError(
            "maintenance selector/optimizer mismatch: "
            f"arm={arm} selected={len(selected_param_ids)} "
            f"optimizer={len(optimizer_param_ids)}"
        )
    audit_parameters = audit_level.startswith("full")
    audit_hashes = audit_level in {"full_final", "full_first_final"}
    before_forbidden = None
    before_peers = None
    before_selected = None
    if audit_parameters:
        before_selected = {n: p.detach().cpu().clone() for n, p in selected}
        before_forbidden = {
            n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if p.requires_grad and n not in selected_names
        }
    if audit_peer_logits:
        peer_batches = peer_batch if isinstance(peer_batch, dict) else {"rte": peer_batch}
        before_peers = {
            task: peer_probe(model, batch, task, device)
            for task, batch in peer_batches.items()
        }

    # Main and maintenance optimizers share a model. Clearing globally prevents
    # an unowned maintenance gradient from leaking into the next main update.
    model.zero_grad(set_to_none=True)
    was_training = model.training
    model.eval()
    component_records = []
    objective_value = 0.0
    with only_train(model, selected_names):
        for batch, _ in micro_batches:
            student = logits_for(model, batch["ids"], batch["masks"], retention.TARGET_TASK, device)
            teacher = batch["teacher"].to(device).float()
            labels = batch["labels"].to(device).view(-1).long()
            raw_loss, parts = maintenance_loss(
                objective_arm,
                student,
                teacher,
                labels,
                temperature=float(args.temperature),
            )
            loss = raw_loss / len(micro_batches)
            parts = {
                **parts,
                "draw": "joint",
                "weighted_contribution": float(loss.detach()),
            }
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite maintenance loss")
            loss.backward()
            objective_value += float(loss.detach().cpu())
            component_records.append(parts)
        grad_tensors = [p.grad for _, p in selected if p.grad is not None]
        grad_tensor_count = len(grad_tensors)
        gradient_param_names = {
            name for name, param in model.named_parameters()
            if param.grad is not None
        }
        forbidden_gradient_names = sorted(gradient_param_names - selected_names)
        gradient_ownership_exact = not forbidden_gradient_names
        grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in selected], 1.0)
        grad_l2 = float(grad_norm.detach().cpu()) if audit_parameters else None
        optimizer_membership_exact = optimizer_param_ids == selected_param_ids
        maintenance_lrs = sorted({float(group["lr"]) for group in optimizer.param_groups})
        if not optimizer_membership_exact:
            raise RuntimeError("maintenance optimizer membership changed during update")
        if not gradient_ownership_exact:
            raise RuntimeError(
                "maintenance gradient escaped selected parameters: "
                f"count={len(forbidden_gradient_names)} "
                f"first={forbidden_gradient_names[:3]}"
            )
        if arm != "no_maintenance":
            optimizer.step()
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    max_selected = None
    changed_selected = None
    max_forbidden = None
    selected_before_sha256 = None
    selected_after_sha256 = None
    forbidden_before_sha256 = None
    forbidden_after_sha256 = None
    peer_probe_deltas = {}
    if audit_parameters:
        if audit_hashes:
            selected_before_sha256 = sha_named_cpu_tensors(before_selected)
            forbidden_before_sha256 = sha_named_cpu_tensors(before_forbidden)
        named_parameters = dict(model.named_parameters())
        after_selected = {
            name: named_parameters[name].detach().cpu().clone()
            for name in before_selected
        }
        after_forbidden = {
            name: named_parameters[name].detach().cpu().clone()
            for name in before_forbidden
        }
        if audit_hashes:
            selected_after_sha256 = sha_named_cpu_tensors(after_selected)
            forbidden_after_sha256 = sha_named_cpu_tensors(after_forbidden)
        max_selected = 0.0
        changed_selected = 0
        for name, old in before_selected.items():
            now = after_selected[name]
            delta = float((now - old).abs().max().item())
            max_selected = max(max_selected, delta)
            changed_selected += int(delta > 0.0)
        max_forbidden = 0.0
        for name, old in before_forbidden.items():
            now = after_forbidden[name]
            max_forbidden = max(max_forbidden, float((now - old).abs().max().item()))
        if audit_peer_logits:
            after_peers = {
                task: peer_probe(model, peer_batches[task], task, device)
                for task in before_peers
            }
            peer_probe_deltas = {
                task: float((after_peers[task] - before).abs().max().item())
                for task, before in before_peers.items()
            }
        if max_forbidden != 0.0:
            raise RuntimeError(
                "maintenance changed a forbidden parameter: "
                f"max_abs_delta={max_forbidden}"
            )
        peer_exact_required = arm in PEER_EXACT_MAINTENANCE_ARMS
        if (
            audit_peer_logits
            and peer_exact_required
            and max(peer_probe_deltas.values(), default=0.0) != 0.0
        ):
            raise RuntimeError(
                "private maintenance changed a peer probe: "
                f"max_abs_delta={max(peer_probe_deltas.values())}"
            )
    audit = {
        "audit_level": audit_level,
        "parameter_delta_audited": audit_parameters,
        "parameter_hash_audited": audit_hashes,
        "peer_logits_audited": bool(audit_peer_logits),
        "selected_tensor_count": len(selected),
        "selected_parameter_count": int(sum(p.numel() for _, p in selected)),
        "selected_gradient_tensor_count": grad_tensor_count,
        "selected_gradient_l2_before_clip": grad_l2,
        "gradient_ownership_exact": gradient_ownership_exact,
        "gradient_parameter_count": len(gradient_param_names),
        "forbidden_gradient_tensor_count": len(forbidden_gradient_names),
        "forbidden_gradient_names": forbidden_gradient_names,
        "optimizer_membership_exact": optimizer_membership_exact,
        "maintenance_lrs": maintenance_lrs,
        "selected_changed_tensor_count": changed_selected,
        "selected_parameter_max_abs_delta": max_selected,
        "selected_before_sha256": selected_before_sha256,
        "selected_after_sha256": selected_after_sha256,
        "forbidden_parameter_max_abs_delta": max_forbidden,
        "forbidden_before_sha256": forbidden_before_sha256,
        "forbidden_after_sha256": forbidden_after_sha256,
        "peer_probe_scope": (
            "all_supplied_peers" if audit_peer_logits else "not_audited"
        ),
        "peer_probe_tasks": sorted(peer_probe_deltas),
        "peer_probe_max_abs_logit_delta_by_task": peer_probe_deltas,
        "peer_probe_max_abs_logit_delta": (
            max(peer_probe_deltas.values(), default=0.0)
            if audit_peer_logits else None
        ),
        "rte_probe_max_abs_logit_delta": (
            peer_probe_deltas.get("rte", 0.0) if audit_peer_logits else None
        ),
        "maintenance_loss": float(objective_value),
        "loss_components": component_records,
        "objective_arm": objective_arm,
        "parameter_set_arm": arm,
    }
    return float(objective_value), audit


def _gradient_snapshot(named_parameters):
    return {
        name: (
            None
            if parameter.grad is None
            else parameter.grad.detach().clone()
        )
        for name, parameter in named_parameters
    }


def _gradient_delta(before, after):
    if before is None and after is None:
        return 0.0
    if before is None:
        return float(after.detach().abs().max().item())
    if after is None:
        return float(before.detach().abs().max().item())
    return float((after.detach() - before).abs().max().item())


def run_online_replay(
    model,
    main_optimizer,
    arm,
    micro_batches,
    args,
    device,
    audit_level,
    target_task_weight,
):
    """Inject matched DER or DER++ replay before the main optimizer step."""

    if arm not in ONLINE_REPLAY_ARMS:
        raise ValueError(f"not an online DER/DER++ control: {arm}")
    if len(micro_batches) != 4:
        raise RuntimeError("online DER/DER++ controls require exactly four draws")

    all_trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    selected = named_for_arm(model, arm)
    selected_names = {name for name, _ in selected}
    all_names = {name for name, _ in all_trainable}
    optimizer_ids = {
        id(parameter)
        for group in main_optimizer.param_groups
        for parameter in group["params"]
    }
    all_ids = {id(parameter) for _, parameter in all_trainable}
    selected_ids = {id(parameter) for _, parameter in selected}
    if optimizer_ids != all_ids:
        raise RuntimeError("main optimizer no longer matches trainable parameters")
    if not selected_ids.issubset(optimizer_ids):
        raise RuntimeError("replay parameter mask escapes the main optimizer")

    audit_gradients = audit_level.startswith("full")
    before_gradients = (
        _gradient_snapshot(all_trainable) if audit_gradients else None
    )
    forbidden_names = all_names - selected_names
    half = len(micro_batches) // 2
    objective_value = 0.0
    component_records = []

    context = (
        only_train(model, selected_names)
        if arm in PRIVATE_ONLINE_REPLAY_ARMS
        else nullcontext()
    )
    with context:
        for draw_index, (batch, _) in enumerate(micro_batches):
            student = logits_for(
                model,
                batch["ids"],
                batch["masks"],
                retention.TARGET_TASK,
                device,
            )
            if arm in ONLINE_DER_ARMS or draw_index < half:
                teacher = batch["teacher"].to(device).float()
                raw_loss = F.mse_loss(student, teacher)
                draw = "logit_mse"
            else:
                labels = batch["labels"].to(device).view(-1).long()
                raw_loss = F.cross_entropy(student, labels)
                draw = "label_ce"
            weight = (
                float(target_task_weight)
                if draw == "label_ce"
                else 1.0
            )
            contribution = (
                weight * raw_loss / len(micro_batches)
                if arm in ONLINE_DER_ARMS
                else 0.5 * weight * raw_loss / half
            )
            if not torch.isfinite(contribution):
                raise RuntimeError("non-finite online replay loss")
            contribution.backward()
            objective_value += float(contribution.detach().cpu())
            component_records.append(
                {
                    "draw": draw,
                    "raw_loss": float(raw_loss.detach().cpu()),
                    "task_weight": weight,
                    "weighted_contribution": float(
                        contribution.detach().cpu()
                    ),
                }
            )

    forbidden_gradient_max_abs_delta = None
    selected_gradient_max_abs_delta = None
    if audit_gradients:
        named = dict(model.named_parameters())
        forbidden_gradient_max_abs_delta = max(
            (
                _gradient_delta(before_gradients[name], named[name].grad)
                for name in forbidden_names
            ),
            default=0.0,
        )
        selected_gradient_max_abs_delta = max(
            (
                _gradient_delta(before_gradients[name], named[name].grad)
                for name in selected_names
            ),
            default=0.0,
        )
        if (
            arm in PRIVATE_ONLINE_REPLAY_ARMS
            and forbidden_gradient_max_abs_delta != 0.0
        ):
            raise RuntimeError(
                "private DER/DER++ replay changed a forbidden gradient: "
                f"{forbidden_gradient_max_abs_delta}"
            )
        if selected_gradient_max_abs_delta <= 0.0:
            raise RuntimeError("online replay produced no selected gradient")

    return float(objective_value), {
        "audit_level": audit_level,
        "audit_type": "incremental_replay_gradient",
        "parameter_delta_audited": False,
        "parameter_hash_audited": False,
        "peer_logits_audited": False,
        "selected_tensor_count": len(selected),
        "selected_parameter_count": int(
            sum(parameter.numel() for _, parameter in selected)
        ),
        "optimizer_membership_exact": optimizer_ids == all_ids,
        "selected_subset_of_optimizer": selected_ids.issubset(optimizer_ids),
        "gradient_ownership_exact": (
            forbidden_gradient_max_abs_delta == 0.0
            if arm in PRIVATE_ONLINE_REPLAY_ARMS and audit_gradients
            else True
        ),
        "forbidden_gradient_max_abs_delta": (
            forbidden_gradient_max_abs_delta
        ),
        "selected_gradient_max_abs_delta": selected_gradient_max_abs_delta,
        "forbidden_parameter_max_abs_delta": None,
        "forbidden_before_sha256": None,
        "forbidden_after_sha256": None,
        "peer_probe_tasks": [],
        "peer_probe_max_abs_logit_delta": None,
        "maintenance_loss": float(objective_value),
        "loss_components": component_records,
        "replay_rule": "DER" if arm in ONLINE_DER_ARMS else "DER++",
        "memory_labels_used": arm in ONLINE_DERPP_ARMS,
        "replay_timing": "before_shared_main_optimizer_step",
        "replay_write_scope": (
            "qnli_private_A_B_only"
            if arm in PRIVATE_ONLINE_REPLAY_ARMS
            else "all_parameters_reached_by_main_optimizer"
        ),
    }


def run_isolated_private_derpp_replay(
    model,
    optimizer,
    micro_batches,
    args,
    device,
    peer_batch,
    audit_level,
    target_task_weight,
    audit_peer_logits=False,
):
    """Run the matched DER++ objective without coupling it to main gradients."""

    if len(micro_batches) != 4:
        raise RuntimeError("isolated DER++ control requires exactly four draws")
    selected = named_private(model)
    if len(selected) != 256:
        raise RuntimeError(
            f"expected 256 QNLI private A/B tensors, found {len(selected)}"
        )
    selected_names = {name for name, _ in selected}
    selected_ids = {id(parameter) for _, parameter in selected}
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if optimizer_ids != selected_ids:
        raise RuntimeError("isolated replay optimizer is not exactly QNLI-private")

    all_trainable = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    all_names = {name for name, _ in all_trainable}
    forbidden_names = all_names - selected_names
    audit_parameters = audit_level.startswith("full")
    audit_hashes = audit_level in {"full_final", "full_first_final"}
    before_selected = None
    before_forbidden = None
    before_peers = None
    if audit_parameters:
        before_selected = {
            name: parameter.detach().cpu().clone()
            for name, parameter in selected
        }
        before_forbidden = {
            name: parameter.detach().cpu().clone()
            for name, parameter in all_trainable
            if name in forbidden_names
        }
    if audit_peer_logits:
        peer_batches = (
            peer_batch if isinstance(peer_batch, dict) else {"rte": peer_batch}
        )
        before_peers = {
            task: peer_probe(model, batch, task, device)
            for task, batch in peer_batches.items()
        }

    # Preserve the exact later-task update. Replay receives its own gradients,
    # clipping, optimizer, and RNG interval.
    main_gradients = {
        name: parameter.grad
        for name, parameter in all_trainable
    }
    for _, parameter in all_trainable:
        parameter.grad = None
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state(device)

    component_records = []
    objective_value = 0.0
    half = len(micro_batches) // 2
    was_training = model.training
    try:
        optimizer.zero_grad(set_to_none=True)
        with only_train(model, selected_names):
            for draw_index, (batch, _) in enumerate(micro_batches):
                student = logits_for(
                    model,
                    batch["ids"],
                    batch["masks"],
                    retention.TARGET_TASK,
                    device,
                )
                if draw_index < half:
                    teacher = batch["teacher"].to(device).float()
                    raw_loss = F.mse_loss(student, teacher)
                    draw = "logit_mse"
                    weight = 1.0
                else:
                    labels = batch["labels"].to(device).view(-1).long()
                    raw_loss = F.cross_entropy(student, labels)
                    draw = "label_ce"
                    weight = float(target_task_weight)
                contribution = 0.5 * weight * raw_loss / half
                if not torch.isfinite(contribution):
                    raise RuntimeError("non-finite isolated replay loss")
                contribution.backward()
                objective_value += float(contribution.detach().cpu())
                component_records.append(
                    {
                        "draw": draw,
                        "raw_loss": float(raw_loss.detach().cpu()),
                        "task_weight": weight,
                        "weighted_contribution": float(
                            contribution.detach().cpu()
                        ),
                    }
                )

        gradient_names = {
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        forbidden_gradient_names = sorted(gradient_names - selected_names)
        gradient_ownership_exact = not forbidden_gradient_names
        if not gradient_ownership_exact:
            raise RuntimeError(
                "isolated replay gradient escaped QNLI-private parameters: "
                f"{forbidden_gradient_names[:3]}"
            )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for _, parameter in selected],
            1.0,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    finally:
        torch.set_rng_state(cpu_rng_before)
        torch.cuda.set_rng_state(cuda_rng_before, device)
        for name, parameter in all_trainable:
            parameter.grad = main_gradients[name]
        if was_training:
            model.train()

    main_gradient_restore_exact = all(
        parameter.grad is main_gradients[name]
        for name, parameter in all_trainable
    )
    rng_restore_exact = bool(
        torch.equal(torch.get_rng_state(), cpu_rng_before)
        and torch.equal(torch.cuda.get_rng_state(device), cuda_rng_before)
    )
    if not main_gradient_restore_exact:
        raise RuntimeError("main gradients were not restored exactly")
    if not rng_restore_exact:
        raise RuntimeError("CPU/CUDA RNG states were not restored exactly")

    max_selected = None
    changed_selected = None
    max_forbidden = None
    selected_before_sha256 = None
    selected_after_sha256 = None
    forbidden_before_sha256 = None
    forbidden_after_sha256 = None
    peer_probe_deltas = {}
    if audit_parameters:
        if audit_hashes:
            selected_before_sha256 = sha_named_cpu_tensors(before_selected)
            forbidden_before_sha256 = sha_named_cpu_tensors(before_forbidden)
        named_parameters = dict(model.named_parameters())
        after_selected = {
            name: named_parameters[name].detach().cpu().clone()
            for name in before_selected
        }
        after_forbidden = {
            name: named_parameters[name].detach().cpu().clone()
            for name in before_forbidden
        }
        if audit_hashes:
            selected_after_sha256 = sha_named_cpu_tensors(after_selected)
            forbidden_after_sha256 = sha_named_cpu_tensors(after_forbidden)
        max_selected = 0.0
        changed_selected = 0
        for name, old in before_selected.items():
            delta = float((after_selected[name] - old).abs().max().item())
            max_selected = max(max_selected, delta)
            changed_selected += int(delta > 0.0)
        max_forbidden = max(
            (
                float((after_forbidden[name] - old).abs().max().item())
                for name, old in before_forbidden.items()
            ),
            default=0.0,
        )
        if audit_peer_logits:
            after_peers = {
                task: peer_probe(model, peer_batches[task], task, device)
                for task in before_peers
            }
            peer_probe_deltas = {
                task: float((after_peers[task] - before).abs().max().item())
                for task, before in before_peers.items()
            }
        if max_forbidden != 0.0:
            raise RuntimeError(
                "isolated replay changed a forbidden parameter: "
                f"max_abs_delta={max_forbidden}"
            )
        if max(peer_probe_deltas.values(), default=0.0) != 0.0:
            raise RuntimeError("isolated replay changed a peer probe")

    return float(objective_value), {
        "audit_level": audit_level,
        "audit_type": "isolated_private_derpp_replay",
        "parameter_delta_audited": audit_parameters,
        "parameter_hash_audited": audit_hashes,
        "peer_logits_audited": bool(audit_peer_logits),
        "selected_tensor_count": len(selected),
        "selected_parameter_count": int(
            sum(parameter.numel() for _, parameter in selected)
        ),
        "selected_gradient_tensor_count": len(gradient_names),
        "selected_gradient_l2_before_clip": float(grad_norm.detach().cpu()),
        "gradient_ownership_exact": gradient_ownership_exact,
        "gradient_parameter_count": len(gradient_names),
        "forbidden_gradient_tensor_count": len(forbidden_gradient_names),
        "forbidden_gradient_names": forbidden_gradient_names,
        "optimizer_membership_exact": optimizer_ids == selected_ids,
        "maintenance_lrs": sorted(
            {float(group["lr"]) for group in optimizer.param_groups}
        ),
        "selected_changed_tensor_count": changed_selected,
        "selected_parameter_max_abs_delta": max_selected,
        "selected_before_sha256": selected_before_sha256,
        "selected_after_sha256": selected_after_sha256,
        "forbidden_parameter_max_abs_delta": max_forbidden,
        "forbidden_before_sha256": forbidden_before_sha256,
        "forbidden_after_sha256": forbidden_after_sha256,
        "peer_probe_scope": (
            "all_supplied_peers" if audit_peer_logits else "not_audited"
        ),
        "peer_probe_tasks": sorted(peer_probe_deltas),
        "peer_probe_max_abs_logit_delta_by_task": peer_probe_deltas,
        "peer_probe_max_abs_logit_delta": (
            max(peer_probe_deltas.values(), default=0.0)
            if audit_peer_logits
            else None
        ),
        "rte_probe_max_abs_logit_delta": (
            peer_probe_deltas.get("rte", 0.0) if audit_peer_logits else None
        ),
        "maintenance_loss": float(objective_value),
        "loss_components": component_records,
        "main_gradient_restore_exact": main_gradient_restore_exact,
        "rng_restore_exact": rng_restore_exact,
        "replay_timing": "before_unchanged_shared_main_optimizer_step",
        "replay_write_scope": "qnli_private_A_B_only",
        "optimizer_isolation": "independent_private_adamw_and_private_clip",
    }


def write_audits(
    args,
    output_dir,
    topology,
    parent_parity,
    parent_observed,
    parent_expected,
    initial_training_reproduced,
    initial_training_stream_hash,
    expected_initial_training_stream_hash,
    anchor_manifest,
    model,
    source_run,
    routing_audit,
    routing_correction_contract_sha256,
):
    overwrite_steps = args.interference_microbatches // args.gradient_accumulation_steps
    expected_events = overwrite_steps // args.maintenance_interval
    expected_updates = expected_events * args.maintenance_steps_per_event
    if args.smoke:
        expected_point_budget = {
            "events": 1,
            "maintenance_optimizer_steps": 1,
            "replay_rows": 32,
        }
    else:
        expected_point_budget = {
            "events": 32,
            "maintenance_optimizer_steps": 32,
            "replay_rows": 1024,
        }
    allowed_anchor_rows = (256,)
    allowed_arms = ARMS
    checks = [
        ("method_contract_locked", True, "method_locked", "method_locked"),
        ("arm_valid", args.arm in ARMS, args.arm, str(ARMS)),
        ("topology_exact", topology == {"task_r": 1, "shared_r": 4, "shared_b_experts": 2, "gamma": 0.75}, str(topology), "r4/t1/B2/gamma.75"),
        ("post_initial_training_parity", parent_parity <= 1e-12 or args.smoke, parent_parity, "<=1e-12"),
        (
            "initial_training_stream_match",
            args.smoke
            or not initial_training_reproduced
            or initial_training_stream_hash == expected_initial_training_stream_hash,
            initial_training_stream_hash,
            expected_initial_training_stream_hash,
        ),
        ("anchor_train_only", anchor_manifest["source_split"] == "qnli_train_only", anchor_manifest["source_split"], "qnli_train_only"),
        (
            "study_locked",
            args.study in STUDIES,
            args.study,
            str(STUDIES),
        ),
        (
            "arm_allowed_for_study",
            args.arm in allowed_arms,
            args.arm,
            str(allowed_arms),
        ),
        (
            "anchor_rows_locked",
            args.anchor_rows in allowed_anchor_rows or args.smoke,
            args.anchor_rows,
            str(allowed_anchor_rows),
        ),
        ("maintenance_events_locked", expected_events == expected_point_budget["events"], expected_events, expected_point_budget["events"]),
        ("maintenance_updates_locked", expected_updates == expected_point_budget["maintenance_optimizer_steps"], expected_updates, expected_point_budget["maintenance_optimizer_steps"]),
        ("maintenance_effective_batch_locked", args.maintenance_batch_size * args.maintenance_gradient_accumulation_steps == 32, args.maintenance_batch_size * args.maintenance_gradient_accumulation_steps, 32),
        (
            "operating_point_locked",
            args.operating_point == "locked",
            args.operating_point,
            "locked same-checkpoint parent",
        ),
        (
            "maintenance_audit_policy_locked",
            args.maintenance_audit_policy in MAINTENANCE_AUDIT_POLICIES,
            args.maintenance_audit_policy,
            str(MAINTENANCE_AUDIT_POLICIES),
        ),
        (
            "task_residual_routing_scope_locked",
            args.task_residual_routing_scope in TASK_RESIDUAL_ROUTING_SCOPES,
            args.task_residual_routing_scope,
            str(TASK_RESIDUAL_ROUTING_SCOPES),
        ),
        (
            "task_residual_routing_modules_auditable",
            routing_audit["all_modules_auditable"],
            routing_audit["auditable_module_count"],
            routing_audit["module_count"],
        ),
        (
            "task_residual_routing_modules_match",
            routing_audit["all_modules_match"],
            routing_audit["matching_module_count"],
            routing_audit["module_count"],
        ),
        (
            "routing_correction_contract_present_for_all_tasks",
            args.task_residual_routing_scope != "all_tasks"
            or bool(routing_correction_contract_sha256),
            routing_correction_contract_sha256 or "not_supplied",
            "required SHA256 for corrected all_tasks routing",
        ),
        ("teacher_not_inference_input", True, "train_only", "train_only"),
        ("all_controls_in_contract", True, str(ARMS), str(ARMS)),
    ]
    for record in routing_audit["per_module"]:
        checks.append(
            (
                f"task_residual_routing_module_{record['module_index']:04d}",
                record["matches_expected"],
                json.dumps(record["enabled_tasks"], separators=(",", ":")),
                json.dumps(
                    routing_audit["expected_enabled_tasks"],
                    separators=(",", ":"),
                ),
            )
        )
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["check", "pass", "observed", "expected"]); writer.writerows(checks)
    if not all(row[1] for row in checks):
        raise RuntimeError("PFM pre-fit implementation audit failed")
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_or_tensor", "source_artifact", "role", "stage", "consumed_by_final_model", "required_by_contract"])
        writer.writerow(["input_ids", "GLUE", "new_representation", "inference", True, True])
        writer.writerow(["attention_mask", "GLUE", "mask_support", "inference", True, True])
        writer.writerow(["task_id", "runner", "control", "inference", True, True])
        writer.writerow(["teacher_logits", "same-seed post-initial_training checkpoint", "teacher", "train_only", False, True])
        writer.writerow([
            "anchor_labels",
            "QNLI train",
            "label",
            "train_only",
            False,
            args.arm in (
                *POST_STEP_KD_CE_ARMS,
                "private_derpp_objective",
                "same_parent_derpp_full",
                "isolated_private_derpp_objective",
            ),
        ])
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "baseline_id", "display_name", "source_artifact", "prediction_column",
            "target_column", "row_universe", "split_policy", "aggregation_policy",
            "metric", "recomputed_value", "expected_locked_value",
            "absolute_difference", "provenance_status", "allowed_claim",
            "block_reason",
        ])
        writer.writerow([
            "same_seed_acquired_parent",
            "PFM post-initial_training parent",
            str(source_run / "retention_results.json"),
            "post_initial_training.active_accuracy",
            "GLUE task label",
            "seed-specific QNLI initial_training stream and first 2048 validation rows",
            "official GLUE train/validation split; deterministic validation cap",
            "QNLI accuracy",
            "accuracy",
            parent_observed,
            parent_expected,
            parent_parity,
            "locked_reproduced" if parent_parity <= 1e-12 or args.smoke else "wrong_baseline",
            "same-parent PFM repair and source-local no-maintenance comparison",
            "" if parent_parity <= 1e-12 or args.smoke else "post-initial_training parity failed",
        ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--source_root", required=True)
    parser.add_argument(
        "--source_run_dir",
        default="",
        help="Exact same-seed residual source run. Defaults to source_root/seed{seed}_residual.",
    )
    parser.add_argument("--post_initial_training_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--method_contract",
        default=(
            "protocols/qnli_locality_controls/"
            "method.json"
        ),
    )
    parser.add_argument(
        "--baseline_contract",
        default=(
            "protocols/qnli_locality_controls/"
            "baseline.json"
        ),
    )
    parser.add_argument(
        "--data_contract",
        default=(
            "protocols/qnli_locality_controls/"
            "data.json"
        ),
    )
    parser.add_argument(
        "--routing_correction_contract",
        default="",
        help=(
            "Required provenance contract for corrected all_tasks fairness runs; "
            "optional for legacy target_only runs."
        ),
    )
    parser.add_argument(
        "--task_residual_routing_scope",
        choices=TASK_RESIDUAL_ROUTING_SCOPES,
        default="target_only",
        help=(
            "Runtime task-private residual routing identity. The legacy PFM "
            "default is target_only; corrected fairness batches must pass all_tasks."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--initial_training_microbatches", type=int, default=8192)
    parser.add_argument("--interference_microbatches", type=int, default=8192)
    parser.add_argument("--interference_checkpoints", default="256,512,1024,2048")
    parser.add_argument("--anchor_rows", type=int, default=256)
    parser.add_argument("--unseen_train_rows", type=int, default=512)
    parser.add_argument("--maintenance_interval", type=int, default=64)
    parser.add_argument("--maintenance_steps_per_event", type=int, default=1)
    parser.add_argument(
        "--operating_point",
        choices=("locked", *PFM_POINTS),
        default="locked",
    )
    parser.add_argument("--maintenance_batch_size", type=int, default=8)
    parser.add_argument("--maintenance_gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--single_max_length", type=int, default=128)
    parser.add_argument("--pair_max_length", type=int, default=256)
    parser.add_argument("--max_val_samples_per_task", type=int, default=2048)
    parser.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa", "eager", "none"], default="flash_attention_2")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--maintenance_audit_policy",
        choices=MAINTENANCE_AUDIT_POLICIES,
        default="boundary_full",
        help=(
            "boundary_full performs full tensor/logit isolation on the first "
            "update, lightweight ownership checks in the middle, and a final "
            "full tensor/hash audit. full_every_update performs the full "
            "audit after every update for diagnostic timing."
        ),
    )
    parser.add_argument(
        "--emit_parity_artifacts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Hash final private tensors and ordered target/peer logits after timed execution.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--save_checkpoint", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()

    if args.operating_point != "locked":
        raise ValueError("ablation runner requires the locked acquired parent")
    if args.maintenance_steps_per_event != 1:
        raise ValueError("ablation runner fixes one update per event")
    if args.study != "qnli_locality_controls":
        raise ValueError("unexpected locality-control study identifier")
    if args.arm not in ARMS:
        raise ValueError("unsupported locality-control condition")
    if args.anchor_rows != 256:
        raise ValueError("locality controls fix 256 stored examples")
    args.maintenance_interval = 64

    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    for source in (
        Path(args.method_contract),
        Path(args.baseline_contract),
        Path(args.data_contract),
    ):
        if not source.is_file(): raise FileNotFoundError(source)
        shutil.copy2(source, output_dir / source.name)
    routing_correction_contract_path = None
    routing_correction_contract_sha256 = None
    routing_correction_contract_payload = None
    if args.routing_correction_contract:
        routing_correction_contract_path = Path(args.routing_correction_contract)
        if not routing_correction_contract_path.is_file():
            raise FileNotFoundError(routing_correction_contract_path)
        routing_correction_contract_payload = validate_routing_correction_contract(
            routing_correction_contract_path,
            args.task_residual_routing_scope,
        )
        routing_correction_contract_sha256 = sha_file(
            routing_correction_contract_path
        )
        shutil.copy2(
            routing_correction_contract_path,
            output_dir / "routing_correction.json",
        )
    if (
        args.task_residual_routing_scope == "all_tasks"
        and routing_correction_contract_path is None
    ):
        raise RuntimeError(
            "all_tasks routing requires --routing_correction_contract"
        )
    method_payload = json.loads(Path(args.method_contract).read_text())
    baseline_payload = json.loads(Path(args.baseline_contract).read_text())
    data_payload = json.loads(Path(args.data_contract).read_text())
    if method_payload.get("status") != "method_locked":
        raise RuntimeError("ablation method contract is not locked")
    if method_payload.get("experiment") != "qnli_locality_controls":
        raise RuntimeError("wrong ablation method contract")
    if args.arm not in method_payload.get("arms", {}):
        raise RuntimeError("arm absent from method contract")
    if baseline_payload.get("status") != "baseline_locked":
        raise RuntimeError("ablation baseline contract is not locked")
    if data_payload.get("status") != "data_locked":
        raise RuntimeError("ablation data contract is not locked")
    source_root = Path(args.source_root)
    source_run = Path(args.source_run_dir) if args.source_run_dir else source_root / f"seed{args.seed}_residual"
    original = json.loads((source_run / "retention_results.json").read_text())
    if int(original["seed"]) != int(args.seed):
        raise RuntimeError(
            f"same-seed parent violation: source seed={original['seed']} requested seed={args.seed}"
        )
    expected_stream_hash = original["stream_manifest"]["interference"]["stream_hash"]
    checkpoints = sorted(int(x) for x in args.interference_checkpoints.split(",") if x)
    if args.smoke:
        args.initial_training_microbatches = 16
        args.interference_microbatches = 64
        args.interference_checkpoints = "16"
        checkpoints = [16]
        args.anchor_rows = 16
        args.unseen_train_rows = 16
        args.max_val_samples_per_task = 64
        args.maintenance_interval = 16
        args.maintenance_batch_size = 8
        args.maintenance_gradient_accumulation_steps = 4
    if max(checkpoints) != args.interference_microbatches // args.gradient_accumulation_steps:
        raise ValueError("final checkpoint mismatch")

    retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda": raise RuntimeError("the same-checkpoint QNLI experiment requires CUDA")
    try: tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception: tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    work, train_loaders, val_loaders, task_weights = retention.prepare_data(args, tokenizer)
    build_args = argparse.Namespace(**{**vars(args), "topology": "residual"})
    model, sim_modules, topology = retention.build_model(build_args, tokenizer, device)
    retention._set_fixed_gamma(sim_modules, 0.75)
    routing_audit = apply_and_audit_task_residual_routing(
        sim_modules, args.task_residual_routing_scope
    )
    reproduce_initial_training = args.operating_point != "locked"
    torch.cuda.reset_peak_memory_stats(device)
    full_cuda_start = torch.cuda.Event(enable_timing=True)
    full_cuda_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    full_cuda_start.record()
    full_wall_start = time.perf_counter()
    pretrained_initial = retention.qnli_scores(
        model,
        val_loaders[retention.TARGET_TASK],
        device,
        sim_modules,
        "residual",
    )
    pretrained_initial_parity = abs(
        float(pretrained_initial["active_accuracy"])
        - float(original["initial"]["active_accuracy"])
    )
    if not args.smoke and pretrained_initial_parity > 1e-12:
        raise RuntimeError(
            f"pretrained initialization parity failed: {pretrained_initial_parity}"
        )
    initial_training_train = None
    initial_training_rows = 0
    initial_training_tokens = 0
    initial_training_stream_hash = None
    expected_initial_training_stream_hash = original["stream_manifest"]["initial_training"]["stream_hash"]
    if reproduce_initial_training:
        initial_training_stream = CountingStream(retention.FixedSingleTaskStream(
            train_loaders[retention.TARGET_TASK],
            retention.TARGET_TASK,
            args.initial_training_microbatches,
        ))
        initial_training_train = retention.train_initial_training(
            model,
            initial_training_stream,
            device,
            task_weights[retention.TARGET_TASK],
            args.lr,
            args.gradient_accumulation_steps,
        )
        initial_training_rows = initial_training_stream.rows
        initial_training_tokens = initial_training_stream.tokens
        initial_training_stream_hash = initial_training_stream.stream_hash
    else:
        retention.base.load_trainable_checkpoint(
            model, args.post_initial_training_checkpoint
        )
    initial = retention.qnli_scores(model, val_loaders[retention.TARGET_TASK], device, sim_modules, "residual")
    parity = abs(float(initial["active_accuracy"]) - float(original["post_initial_training"]["active_accuracy"]))
    peer_b_count, peer_b_max = other_private_b_is_zero(model)
    if peer_b_count != 7 * 128 or peer_b_max != 0.0:
        raise RuntimeError("peer private B parent invariant failed")
    private_before = tensor_hashes(model, private_selector(task=retention.TARGET_TASK))
    peer_private_before = tensor_hashes(model, private_selector(exclude_task=retention.TARGET_TASK))
    if not reproduce_initial_training:
        torch.cuda.reset_peak_memory_stats(device)
    anchor, anchor_manifest = build_anchor(model, train_loaders[retention.TARGET_TASK].dataset, args, device, output_dir)
    fidelity_reference, fidelity_reference_manifest = build_fidelity_reference(
        model,
        train_loaders[retention.TARGET_TASK].dataset,
        val_loaders[retention.TARGET_TASK],
        anchor,
        args,
        device,
        output_dir,
    )
    write_audits(
        args,
        output_dir,
        topology,
        parity,
        float(initial["active_accuracy"]),
        float(original["post_initial_training"]["active_accuracy"]),
        reproduce_initial_training,
        initial_training_stream_hash,
        expected_initial_training_stream_hash,
        anchor_manifest,
        model,
        source_run,
        routing_audit,
        routing_correction_contract_sha256,
    )

    stream, _ = retention.make_interference_stream(args, train_loaders)
    optimizer_steps = len(stream) // args.gradient_accumulation_steps
    expected_maintenance_events = optimizer_steps // args.maintenance_interval
    expected_maintenance_updates = (
        expected_maintenance_events * args.maintenance_steps_per_event
    )
    optimizer, scheduler = retention._optimizer_and_scheduler(model, args.lr, optimizer_steps)
    if args.arm in ONLINE_REPLAY_ARMS:
        maintenance_optimizer = None
        maintenance_names = {
            name for name, _ in named_for_arm(model, args.arm)
        }
    else:
        maintenance_optimizer, maintenance_names = build_maintenance_optimizer(
            model, args.arm, args.lr
        )
    anchor_cycle = AnchorCycle(anchor, args.maintenance_batch_size, retention.base.stable_int_seed(args.data_seed, "pfm_anchor_order"))
    peer_probe_batches = {
        task: next(iter(val_loaders[task]))
        for task in retention.INTERFERENCE_TASKS
    }
    evaluations = {}; loss_by_task = {t: [] for t in retention.INTERFERENCE_TASKS}
    maintenance_losses = []; isolation_audits = []; opt_step = 0
    maintenance_events = 0
    maintenance_rows = 0
    maintenance_row_indices = []
    maintenance_tokens = 0
    maintenance_forward_calls = 0
    maintenance_backward_calls = 0
    main_rows = 0
    main_tokens = 0
    maintenance_cuda_events = []
    maintenance_wall_seconds = 0.0
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    cuda_start.record()
    wall_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True); model.train()
    for micro_step, (batch, task) in enumerate(stream, start=1):
        loss = retention._task_loss(model, batch, task, device)
        main_rows += int(batch[0].shape[0])
        main_tokens += int(batch[1].sum().item())
        (task_weights[task] * loss / args.gradient_accumulation_steps).backward()
        loss_by_task[task].append(float(loss.detach().cpu()))
        if micro_step % args.gradient_accumulation_steps:
            continue
        next_opt_step = opt_step + 1
        replay_due = next_opt_step % args.maintenance_interval == 0
        micro_batches = None
        event_start = None
        event_end = None
        event_wall_start = None
        event_closed = False
        maintenance_update_index = None
        audit_level = None
        if replay_due:
            maintenance_events += 1
            micro_batches = [
                anchor_cycle.next()
                for _ in range(
                    args.maintenance_gradient_accumulation_steps
                )
            ]
            maintenance_rows += int(
                sum(len(item[0]["ids"]) for item in micro_batches)
            )
            maintenance_row_indices.extend(
                int(index)
                for item in micro_batches
                for index in item[1].tolist()
            )
            maintenance_tokens += int(
                sum(item[0]["masks"].sum().item() for item in micro_batches)
            )
            maintenance_forward_calls += len(micro_batches)
            maintenance_backward_calls += len(micro_batches)
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            event_start.record()
            event_wall_start = time.perf_counter()
            maintenance_update_index = len(maintenance_losses) + 1
            audit_level = maintenance_audit_level(
                args.maintenance_audit_policy,
                maintenance_update_index,
                expected_maintenance_updates,
            )
            if args.arm in ONLINE_REPLAY_ARMS:
                aux_loss, aux_audit = run_online_replay(
                    model,
                    optimizer,
                    args.arm,
                    micro_batches,
                    args,
                    device,
                    audit_level,
                    task_weights[retention.TARGET_TASK],
                )
                maintenance_losses.append(aux_loss)
                aux_audit[
                    "maintenance_update_index"
                ] = maintenance_update_index
                isolation_audits.append(aux_audit)
                maintenance_wall_seconds += float(
                    time.perf_counter() - event_wall_start
                )
                event_end.record()
                maintenance_cuda_events.append((event_start, event_end))
                event_closed = True
            elif args.arm == ISOLATED_PRIVATE_DERPP_ARM:
                assert maintenance_optimizer is not None
                aux_loss, aux_audit = run_isolated_private_derpp_replay(
                    model,
                    maintenance_optimizer,
                    micro_batches,
                    args,
                    device,
                    peer_probe_batches,
                    audit_level,
                    task_weights[retention.TARGET_TASK],
                    audit_peer_logits=maintenance_update_index == 1,
                )
                maintenance_losses.append(aux_loss)
                aux_audit[
                    "maintenance_update_index"
                ] = maintenance_update_index
                isolation_audits.append(aux_audit)
                maintenance_wall_seconds += float(
                    time.perf_counter() - event_wall_start
                )
                event_end.record()
                maintenance_cuda_events.append((event_start, event_end))
                event_closed = True
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step = next_opt_step
        if replay_due:
            if args.arm in POST_STEP_PFM_ARMS:
                assert maintenance_optimizer is not None
                aux_loss, aux_audit = run_maintenance(
                    model,
                    maintenance_optimizer,
                    args.arm,
                    micro_batches,
                    anchor,
                    args,
                    device,
                    peer_probe_batches,
                    audit_level,
                    audit_peer_logits=maintenance_update_index == 1,
                )
                maintenance_losses.append(aux_loss)
                aux_audit[
                    "maintenance_update_index"
                ] = maintenance_update_index
                isolation_audits.append(aux_audit)
            if not event_closed:
                maintenance_wall_seconds += float(
                    time.perf_counter() - event_wall_start
                )
                event_end.record()
                maintenance_cuda_events.append((event_start, event_end))
        if opt_step == 1 or opt_step % 100 == 0:
            print(f"[PFM] arm={args.arm} main_step={opt_step}/{optimizer_steps} maintenance={len(maintenance_losses)}", flush=True)
        if opt_step in checkpoints:
            evaluations[str(opt_step)] = retention.qnli_scores(model, val_loaders[retention.TARGET_TASK], device, sim_modules, "residual")
            (output_dir / "results_partial.json").write_text(json.dumps({"interference": evaluations}, indent=2, sort_keys=True))
            model.train()

    peer_final = retention.evaluate_tasks(model, val_loaders, device, retention.INTERFERENCE_TASKS)
    cuda_end.record()
    full_cuda_end.record()
    torch.cuda.synchronize(device)
    wall_seconds = float(time.perf_counter() - wall_start)
    cuda_milliseconds = float(cuda_start.elapsed_time(cuda_end))
    full_wall_seconds = float(time.perf_counter() - full_wall_start)
    full_cuda_milliseconds = float(
        full_cuda_start.elapsed_time(full_cuda_end)
    )
    maintenance_cuda_milliseconds = float(
        sum(start.elapsed_time(end) for start, end in maintenance_cuda_events)
    )
    fidelity_metrics, fidelity_rows, fidelity_artifact = evaluate_fidelity(
        model,
        fidelity_reference,
        args,
        device,
        output_dir,
    )
    candidate_peer_output_artifact = save_task_outputs(
        model,
        val_loaders,
        retention.INTERFERENCE_TASKS,
        device,
        output_dir,
        "candidate_peer_logits.pt",
    )
    target_private_names = {
        name for name, _ in named_private(model)
    }
    candidate_non_target_endpoint_sha256 = sha_named_cpu_tensors(
        {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name not in target_private_names
        }
    )
    stream_hash = stream.stream_hash
    private_after = tensor_hashes(model, private_selector(task=retention.TARGET_TASK))
    peer_private_after = tensor_hashes(model, private_selector(exclude_task=retention.TARGET_TASK))
    maintenance_audit_count = len(isolation_audits)
    maintenance_optimizer_membership_all_exact = bool(
        isolation_audits
        and all(item["optimizer_membership_exact"] for item in isolation_audits)
    )
    maintenance_gradient_ownership_all_exact = bool(
        isolation_audits
        and all(item["gradient_ownership_exact"] for item in isolation_audits)
    )
    full_parameter_audits = [
        item for item in isolation_audits if item["parameter_delta_audited"]
    ]
    lightweight_audits = [
        item for item in isolation_audits if not item["parameter_delta_audited"]
    ]
    full_parameter_audit_indices = [
        int(item["maintenance_update_index"]) for item in full_parameter_audits
    ]
    expected_full_parameter_audit_indices = (
        list(range(1, expected_maintenance_updates + 1))
        if args.maintenance_audit_policy == "full_every_update"
        else sorted({1, expected_maintenance_updates})
    )
    maintenance_forbidden_parameter_max_abs_delta = (
        max(
            float(item["forbidden_parameter_max_abs_delta"])
            for item in full_parameter_audits
        )
        if full_parameter_audits
        else None
    )
    online_gradient_audits = [
        item
        for item in isolation_audits
        if item.get("audit_type") == "incremental_replay_gradient"
        and item.get("forbidden_gradient_max_abs_delta") is not None
    ]
    online_gradient_audit_indices = [
        int(item["maintenance_update_index"])
        for item in online_gradient_audits
    ]
    online_forbidden_gradient_max_abs_delta = (
        max(
            float(item["forbidden_gradient_max_abs_delta"])
            for item in online_gradient_audits
        )
        if online_gradient_audits
        and args.arm in PRIVATE_ONLINE_REPLAY_ARMS
        else None
    )
    peer_probe_audits = [
        item for item in isolation_audits if item["peer_probe_tasks"]
    ]
    maintenance_peer_probe_tasks = sorted(
        {
            task
            for item in peer_probe_audits
            for task in item["peer_probe_tasks"]
        }
    )
    maintenance_peer_probe_max_abs_logit_delta = (
        max(
            float(item["peer_probe_max_abs_logit_delta"])
            for item in peer_probe_audits
        )
        if peer_probe_audits
        else None
    )
    isolated_replay_audits = [
        item
        for item in isolation_audits
        if item.get("audit_type") == "isolated_private_derpp_replay"
    ]
    isolated_main_gradient_restore_all_exact = bool(
        isolated_replay_audits
        and all(
            item.get("main_gradient_restore_exact", False)
            for item in isolated_replay_audits
        )
    )
    isolated_rng_restore_all_exact = bool(
        isolated_replay_audits
        and all(
            item.get("rng_restore_exact", False)
            for item in isolated_replay_audits
        )
    )
    if maintenance_audit_count != len(maintenance_losses):
        raise RuntimeError(
            "maintenance audit/update count mismatch: "
            f"audit={maintenance_audit_count} updates={len(maintenance_losses)}"
        )
    if not maintenance_optimizer_membership_all_exact:
        raise RuntimeError("maintenance optimizer membership audit failed")
    if not maintenance_gradient_ownership_all_exact:
        raise RuntimeError("maintenance gradient ownership audit failed")
    if args.arm in INDEPENDENT_PRIVATE_ARMS:
        if full_parameter_audit_indices != expected_full_parameter_audit_indices:
            raise RuntimeError(
                "maintenance full-audit schedule mismatch: "
                f"observed={full_parameter_audit_indices} "
                f"expected={expected_full_parameter_audit_indices}"
            )
        if maintenance_forbidden_parameter_max_abs_delta != 0.0:
            raise RuntimeError(
                "maintenance-local forbidden-parameter audit failed"
            )
    elif online_gradient_audit_indices != expected_full_parameter_audit_indices:
        raise RuntimeError(
            "online replay gradient-audit schedule mismatch: "
            f"observed={online_gradient_audit_indices} "
            f"expected={expected_full_parameter_audit_indices}"
        )
    if (
        args.arm in PRIVATE_ONLINE_REPLAY_ARMS
        and online_forbidden_gradient_max_abs_delta != 0.0
    ):
        raise RuntimeError("private online replay gradient escaped its mask")
    hashed_parameter_audits = [
        item for item in full_parameter_audits if item["parameter_hash_audited"]
    ]
    if any(
        item["forbidden_before_sha256"] != item["forbidden_after_sha256"]
        for item in hashed_parameter_audits
    ):
        raise RuntimeError("maintenance full hash audit found a forbidden change")
    if args.arm in INDEPENDENT_PRIVATE_ARMS and args.maintenance_audit_policy == "boundary_full" and (
        len(hashed_parameter_audits) != 1
        or hashed_parameter_audits[0]["maintenance_update_index"]
        != expected_maintenance_updates
    ):
        raise RuntimeError("maintenance final hash audit is missing")
    if args.arm in INDEPENDENT_PRIVATE_ARMS and maintenance_peer_probe_tasks != sorted(retention.INTERFERENCE_TASKS):
        raise RuntimeError(
            "maintenance peer-probe task coverage mismatch: "
            f"observed={maintenance_peer_probe_tasks} "
            f"expected={sorted(retention.INTERFERENCE_TASKS)}"
        )
    if (
        args.arm in PEER_EXACT_MAINTENANCE_ARMS
        and maintenance_peer_probe_max_abs_logit_delta != 0.0
    ):
        raise RuntimeError("maintenance-local peer-probe audit failed")
    if args.arm == ISOLATED_PRIVATE_DERPP_ARM:
        if not isolated_main_gradient_restore_all_exact:
            raise RuntimeError("isolated replay did not restore all main gradients")
        if not isolated_rng_restore_all_exact:
            raise RuntimeError("isolated replay did not restore all RNG states")
    parity_artifacts = None
    if args.emit_parity_artifacts:
        output_fingerprints = {
            task: logits_fingerprint(model, val_loaders[task], task, device)
            for task in retention.TASKS
        }
        parity_artifacts = {
            "schema": "pfm_audit_policy_parity/v1",
            "seed": int(args.seed),
            "data_seed": int(args.data_seed),
            "arm": args.arm,
            "operating_point": args.operating_point,
            "audit_policy": args.maintenance_audit_policy,
            "main_stream_hash": stream_hash,
            "private_tensor_hashes": private_after,
            "private_tensor_hashes_sha256": sha_json_value(private_after),
            "target_logits": output_fingerprints[retention.TARGET_TASK],
            "peer_logits": {
                task: output_fingerprints[task]
                for task in retention.INTERFERENCE_TASKS
            },
            "maintenance_losses": maintenance_losses,
            "maintenance_losses_sha256": sha_json_value(maintenance_losses),
            "timing_excludes_parity_fingerprint_evaluation": True,
        }
        parity_path = output_dir / "parity_artifacts.json"
        parity_path.write_text(json.dumps(parity_artifacts, indent=2, sort_keys=True))
        parity_artifacts["artifact_path"] = str(parity_path)
        parity_artifacts["artifact_sha256"] = sha_file(parity_path)

    candidate_checkpoint = None
    if not args.smoke and args.save_checkpoint:
        candidate_checkpoint = retention.base.save_full_adapter_checkpoint(
            model,
            str(output_dir),
            "post_control_interference.pt",
            {"arm": args.arm, "seed": args.seed},
        )

    paired_noop_checkpoint = source_run / "post_interference_full_trainable.pt"
    if not paired_noop_checkpoint.is_file():
        raise FileNotFoundError(
            "paired no-maintenance checkpoint is required for row-level "
            f"displacement: {paired_noop_checkpoint}"
        )
    retention.base.load_trainable_checkpoint(
        model, str(paired_noop_checkpoint)
    )
    noop_fidelity_metrics, _, noop_fidelity_artifact = evaluate_fidelity(
        model,
        fidelity_reference,
        args,
        device,
        output_dir,
        artifact_name="paired_noop_fidelity_logits.pt",
    )
    noop_peer_output_artifact = save_task_outputs(
        model,
        val_loaders,
        retention.INTERFERENCE_TASKS,
        device,
        output_dir,
        "paired_noop_peer_logits.pt",
    )
    paired_noop_non_target_endpoint_sha256 = sha_named_cpu_tensors(
        {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name not in target_private_names
        }
    )
    endpoint_non_target_parameter_exact = (
        candidate_non_target_endpoint_sha256
        == paired_noop_non_target_endpoint_sha256
    )
    endpoint_peer_logits_max_abs_delta = None
    endpoint_peer_logits_exact = None
    if not args.smoke:
        candidate_peer_payload = torch.load(
            candidate_peer_output_artifact["path"],
            map_location="cpu",
            weights_only=False,
        )
        noop_peer_payload = torch.load(
            noop_peer_output_artifact["path"],
            map_location="cpu",
            weights_only=False,
        )
        peer_logit_deltas = {
            task: float(
                (
                    candidate_peer_payload[task]["logits"]
                    - noop_peer_payload[task]["logits"]
                )
                .abs()
                .max()
                .item()
            )
            for task in retention.INTERFERENCE_TASKS
        }
        endpoint_peer_logits_max_abs_delta = max(
            peer_logit_deltas.values(),
            default=0.0,
        )
        endpoint_peer_logits_exact = (
            endpoint_peer_logits_max_abs_delta == 0.0
        )
        if args.arm == ISOLATED_PRIVATE_DERPP_ARM:
            if not endpoint_non_target_parameter_exact:
                raise RuntimeError(
                    "isolated replay changed the paired no-maintenance "
                    "non-target parameter endpoint"
                )
            if not endpoint_peer_logits_exact:
                raise RuntimeError(
                    "isolated replay changed paired no-maintenance peer logits"
                )
    noop_expected_accuracy = float(
        original["interference"]["2048"]["active_accuracy"]
    )
    noop_observed_accuracy = float(
        noop_fidelity_metrics["validation"]["accuracy"]
    )
    noop_endpoint_parity = abs(
        noop_expected_accuracy - noop_observed_accuracy
    )
    if not args.smoke and noop_endpoint_parity > 1e-12:
        raise RuntimeError(
            "paired no-maintenance endpoint parity failed: "
            f"{noop_endpoint_parity}"
        )

    maintenance_optimizer_state_bytes = (
        0
        if maintenance_optimizer is None
        else optimizer_tensor_bytes(maintenance_optimizer)
    )
    result = {
        "status": "completed", "arm": args.arm, "smoke": bool(args.smoke),
        "study": args.study,
        "anchor_rows": int(args.anchor_rows),
        "seed": int(args.seed), "data_seed": int(args.data_seed),
        "task_residual_routing_scope": args.task_residual_routing_scope,
        "pretrained_initial": pretrained_initial,
        "initial": initial, "interference": evaluations, "non_qnli_final": peer_final,
        "initial_training_train": initial_training_train,
        "maintenance": {
            "events": maintenance_events,
            "updates": len(maintenance_losses), "mean_loss": float(np.mean(maintenance_losses)),
            "losses": maintenance_losses,
            "row_exposure_count": len(maintenance_row_indices),
            "row_exposure_indices_sha256": hashlib.sha256(
                np.asarray(
                    maintenance_row_indices, dtype=np.int64
                ).tobytes()
            ).hexdigest(),
            "audit_schema": "maintenance_isolation_audit/v2",
            "audit_policy": args.maintenance_audit_policy,
            "isolation_audit": isolation_audits[0],
            "isolation_audits": isolation_audits,
            "update_audit_count": maintenance_audit_count,
            "all_update_optimizer_membership_exact": maintenance_optimizer_membership_all_exact,
            "all_update_gradient_ownership_exact": maintenance_gradient_ownership_all_exact,
            "full_parameter_audit_count": len(full_parameter_audits),
            "full_parameter_audit_update_indices": full_parameter_audit_indices,
            "parameter_hash_audit_count": len(hashed_parameter_audits),
            "parameter_hash_audit_update_indices": [
                int(item["maintenance_update_index"])
                for item in hashed_parameter_audits
            ],
            "lightweight_audit_count": len(lightweight_audits),
            "forbidden_parameter_max_abs_delta": maintenance_forbidden_parameter_max_abs_delta,
            "forbidden_parameter_delta_scope": "full_parameter_audit_updates_only",
            "peer_probe_scope": "first_maintenance_update_all_seven_peers",
            "peer_probe_event_count": len(peer_probe_audits),
            "peer_probe_task_count": len(maintenance_peer_probe_tasks),
            "peer_probe_tasks": maintenance_peer_probe_tasks,
            "peer_probe_max_abs_logit_delta": maintenance_peer_probe_max_abs_logit_delta,
            "maintenance_event_audit_count": maintenance_audit_count,
            "maintenance_all_event_optimizer_membership_exact": maintenance_optimizer_membership_all_exact,
            "maintenance_all_event_gradient_ownership_exact": maintenance_gradient_ownership_all_exact,
            "isolated_main_gradient_restore_all_exact": isolated_main_gradient_restore_all_exact,
            "isolated_rng_restore_all_exact": isolated_rng_restore_all_exact,
            "maintenance_full_parameter_audit_count": len(full_parameter_audits),
            "maintenance_full_parameter_audit_update_indices": full_parameter_audit_indices,
            "maintenance_parameter_hash_audit_count": len(hashed_parameter_audits),
            "maintenance_parameter_hash_audit_update_indices": [
                int(item["maintenance_update_index"])
                for item in hashed_parameter_audits
            ],
            "maintenance_lightweight_audit_count": len(lightweight_audits),
            "maintenance_forbidden_parameter_max_abs_delta": maintenance_forbidden_parameter_max_abs_delta,
            "maintenance_peer_probe_scope": "first_maintenance_update_all_seven_peers",
            "maintenance_peer_probe_event_count": len(peer_probe_audits),
            "maintenance_peer_probe_task_count": len(maintenance_peer_probe_tasks),
            "maintenance_peer_probe_tasks": maintenance_peer_probe_tasks,
            "maintenance_peer_probe_max_abs_logit_delta": maintenance_peer_probe_max_abs_logit_delta,
            "online_gradient_audit_count": len(online_gradient_audits),
            "online_gradient_audit_update_indices": online_gradient_audit_indices,
            "online_forbidden_gradient_max_abs_delta": online_forbidden_gradient_max_abs_delta,
            "optimizer": (
                "main_adamw_integrated_replay"
                if args.arm in ONLINE_REPLAY_ARMS
                else "independent_fixed_lr_adamw"
            ),
            "optimizer_selected_name_count": len(maintenance_names),
            "endpoint_non_target_parameter_exact": endpoint_non_target_parameter_exact,
            "endpoint_peer_logits_exact": endpoint_peer_logits_exact,
            "endpoint_peer_logits_max_abs_delta": endpoint_peer_logits_max_abs_delta,
        },
        "operating_point": args.operating_point,
        "parity_artifacts": parity_artifacts,
        "function_fidelity": {
            "metrics": fidelity_metrics,
            "reference_manifest": fidelity_reference_manifest,
            "logit_artifact": fidelity_artifact,
            "paired_noop_metrics": noop_fidelity_metrics,
            "paired_noop_logit_artifact": noop_fidelity_artifact,
            "paired_noop_endpoint_parity_abs_diff": noop_endpoint_parity,
            "candidate_peer_logit_artifact": candidate_peer_output_artifact,
            "paired_noop_peer_logit_artifact": noop_peer_output_artifact,
            "recovery_fraction_requires_paired_noop": False,
        },
        "integrity": {
            "source_run_dir": str(source_run),
            "candidate_checkpoint": candidate_checkpoint,
            "paired_noop_checkpoint": str(paired_noop_checkpoint),
            "paired_noop_endpoint_parity_abs_diff": noop_endpoint_parity,
            "source_seed": int(original["seed"]),
            "requested_seed": int(args.seed),
            "same_seed_parent": int(original["seed"]) == int(args.seed),
            "post_initial_training_parity_abs_diff": parity,
            "pretrained_initial_parity_abs_diff": pretrained_initial_parity,
            "initial_training_reproduced_from_pretrained": reproduce_initial_training,
            "initial_training_stream_hash": initial_training_stream_hash,
            "expected_initial_training_stream_hash": expected_initial_training_stream_hash,
            "initial_training_stream_hash_match": bool(
                args.smoke
                or not reproduce_initial_training
                or initial_training_stream_hash == expected_initial_training_stream_hash
            ),
            "main_stream_hash": stream_hash,
            "expected_main_stream_hash": expected_stream_hash,
            "main_stream_hash_match": bool(args.smoke or stream_hash == expected_stream_hash),
            "peer_private_B_parent_count": peer_b_count,
            "peer_private_B_parent_max_abs": peer_b_max,
            "qnli_private_tensor_count": len(private_after),
            "qnli_private_changed": private_before != private_after,
            "peer_private_unchanged": peer_private_before == peer_private_after,
            "main_stream_peer_private_changed": peer_private_before != peer_private_after,
            "peer_private_comparison_scope": (
                "pre_overwrite_to_post_overwrite_includes_main_stream_updates; "
                "not a maintenance-local isolation test"
            ),
            "task_residual_routing_scope": args.task_residual_routing_scope,
            "task_residual_expected_enabled_tasks": routing_audit["expected_enabled_tasks"],
            "task_residual_module_count": routing_audit["module_count"],
            "task_residual_auditable_module_count": routing_audit["auditable_module_count"],
            "task_residual_matching_module_count": routing_audit["matching_module_count"],
            "task_residual_all_modules_auditable": routing_audit["all_modules_auditable"],
            "task_residual_all_modules_match": routing_audit["all_modules_match"],
            "task_residual_module_audit_sha256": routing_audit["module_audit_sha256"],
            "task_residual_routing_audit": routing_audit,
            "routing_correction_contract_path": (
                str(routing_correction_contract_path)
                if routing_correction_contract_path is not None
                else None
            ),
            "routing_correction_contract_sha256": routing_correction_contract_sha256,
            "routing_correction_id": (
                routing_correction_contract_payload.get("correction_id")
                if routing_correction_contract_payload is not None
                else None
            ),
            "maintenance_event_audit_count": maintenance_audit_count,
            "maintenance_all_event_optimizer_membership_exact": maintenance_optimizer_membership_all_exact,
            "maintenance_all_event_gradient_ownership_exact": maintenance_gradient_ownership_all_exact,
            "isolated_main_gradient_restore_all_exact": isolated_main_gradient_restore_all_exact,
            "isolated_rng_restore_all_exact": isolated_rng_restore_all_exact,
            "maintenance_audit_schema": "maintenance_isolation_audit/v2",
            "maintenance_audit_policy": args.maintenance_audit_policy,
            "maintenance_full_parameter_audit_count": len(full_parameter_audits),
            "maintenance_full_parameter_audit_update_indices": full_parameter_audit_indices,
            "maintenance_parameter_hash_audit_count": len(hashed_parameter_audits),
            "maintenance_parameter_hash_audit_update_indices": [
                int(item["maintenance_update_index"])
                for item in hashed_parameter_audits
            ],
            "maintenance_lightweight_audit_count": len(lightweight_audits),
            "maintenance_forbidden_parameter_max_abs_delta": maintenance_forbidden_parameter_max_abs_delta,
            "maintenance_forbidden_parameter_delta_scope": "full_parameter_audit_updates_only",
            "maintenance_peer_probe_scope": "first_maintenance_update_all_seven_peers",
            "maintenance_peer_probe_event_count": len(peer_probe_audits),
            "maintenance_peer_probe_task_count": len(maintenance_peer_probe_tasks),
            "maintenance_peer_probe_tasks": maintenance_peer_probe_tasks,
            "maintenance_peer_probe_max_abs_logit_delta": maintenance_peer_probe_max_abs_logit_delta,
            "online_gradient_audit_count": len(online_gradient_audits),
            "online_gradient_audit_update_indices": online_gradient_audit_indices,
            "online_forbidden_gradient_max_abs_delta": online_forbidden_gradient_max_abs_delta,
            "candidate_non_target_endpoint_sha256": candidate_non_target_endpoint_sha256,
            "paired_noop_non_target_endpoint_sha256": paired_noop_non_target_endpoint_sha256,
            "endpoint_non_target_parameter_exact": endpoint_non_target_parameter_exact,
            "endpoint_peer_logits_exact": endpoint_peer_logits_exact,
            "endpoint_peer_logits_max_abs_delta": endpoint_peer_logits_max_abs_delta,
            "anchor_manifest": anchor_manifest,
        },
        "interference_mean_task_loss": {t: float(np.mean(v)) for t, v in loss_by_task.items()},
        "resource_accounting": {
            "active_backbone_parameter_count_for_flops": LLAMA2_7B_ACTIVE_PARAMETERS,
            "deployment_trainable_parameter_count": int(sum(param.numel() for param in model.parameters() if param.requires_grad)),
            "maintenance_trainable_parameter_count": int(sum(param.numel() for _, param in named_for_arm(model, args.arm))),
            "maintenance_effective_parameter_count": int(
                sum(param.numel() for _, param in named_for_arm(model, args.arm))
            ),
            "maintenance_optimizer_state_bytes": maintenance_optimizer_state_bytes,
            "main_optimizer_state_bytes": optimizer_tensor_bytes(optimizer),
            "total_optimizer_state_bytes": (
                optimizer_tensor_bytes(optimizer)
                + maintenance_optimizer_state_bytes
            ),
            "anchor_tensor_bytes": int(
                sum(
                    anchor[key].numel() * anchor[key].element_size()
                    for key in ("ids", "masks", "labels", "teacher")
                )
            ),
            "anchor_serialized_bytes": int(anchor_manifest["serialized_payload_bytes"]),
            "initial_training_main_rows": initial_training_rows,
            "initial_training_main_tokens": initial_training_tokens,
            "overwrite_main_rows": main_rows,
            "overwrite_main_tokens": main_tokens,
            "total_main_rows": initial_training_rows + main_rows,
            "total_main_tokens": initial_training_tokens + main_tokens,
            "main_forward_tokens": initial_training_tokens + main_tokens,
            "main_backward_tokens": initial_training_tokens + main_tokens,
            "main_forward_calls": (
                (args.initial_training_microbatches if reproduce_initial_training else 0)
                + args.interference_microbatches
            ),
            "main_backward_calls": (
                (args.initial_training_microbatches if reproduce_initial_training else 0)
                + args.interference_microbatches
            ),
            "teacher_forward_calls": int(anchor_manifest["teacher_forward_calls"]),
            "teacher_forward_tokens": int(anchor_manifest["teacher_nonpadding_tokens"]),
            "maintenance_events": maintenance_events,
            "maintenance_optimizer_steps": len(maintenance_losses),
            "maintenance_audit_policy": args.maintenance_audit_policy,
            "maintenance_full_parameter_audit_count": len(full_parameter_audits),
            "maintenance_lightweight_audit_count": len(lightweight_audits),
            "maintenance_rows": maintenance_rows,
            "maintenance_forward_calls": maintenance_forward_calls,
            "maintenance_backward_calls": maintenance_backward_calls,
            "maintenance_forward_tokens": maintenance_tokens,
            "maintenance_backward_tokens": maintenance_tokens,
            "auxiliary_forward_tokens": (
                int(anchor_manifest["teacher_nonpadding_tokens"])
                + maintenance_tokens
            ),
            "auxiliary_backward_tokens": maintenance_tokens,
            "total_forward_tokens": (
                initial_training_tokens
                + main_tokens
                + int(anchor_manifest["teacher_nonpadding_tokens"])
                + maintenance_tokens
            ),
            "total_backward_tokens": (
                initial_training_tokens + main_tokens + maintenance_tokens
            ),
            "total_forward_calls": (
                (args.initial_training_microbatches if reproduce_initial_training else 0)
                + args.interference_microbatches
                + int(anchor_manifest["teacher_forward_calls"])
                + maintenance_forward_calls
            ),
            "total_backward_calls": (
                (args.initial_training_microbatches if reproduce_initial_training else 0)
                + args.interference_microbatches
                + maintenance_backward_calls
            ),
            "wall_seconds_overwrite_and_eval": wall_seconds,
            "wall_seconds_end_to_end": full_wall_seconds,
            "wall_scope": (
                "pretrained initial_training+teacher+overwrite+evaluation"
                if reproduce_initial_training
                else "loaded-parent teacher+overwrite+evaluation"
            ),
            "fidelity_evaluation_excluded_from_timing": True,
            "teacher_wall_seconds": float(anchor_manifest["teacher_wall_seconds"]),
            "maintenance_wall_seconds": maintenance_wall_seconds,
            "auxiliary_wall_seconds": (
                float(anchor_manifest["teacher_wall_seconds"])
                + maintenance_wall_seconds
            ),
            "cuda_milliseconds_overwrite_and_eval": cuda_milliseconds,
            "cuda_milliseconds_end_to_end": full_cuda_milliseconds,
            "teacher_cuda_milliseconds": float(
                anchor_manifest["teacher_cuda_milliseconds"]
            ),
            "maintenance_cuda_milliseconds": maintenance_cuda_milliseconds,
            "auxiliary_cuda_milliseconds": (
                float(anchor_manifest["teacher_cuda_milliseconds"])
                + maintenance_cuda_milliseconds
            ),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "estimated_auxiliary_flops": estimated_transformer_flops(
                model_parameters=LLAMA2_7B_ACTIVE_PARAMETERS,
                forward_tokens=int(anchor_manifest["teacher_nonpadding_tokens"]) + maintenance_tokens,
                backward_tokens=maintenance_tokens,
            ),
            "estimated_total_flops": estimated_transformer_flops(
                model_parameters=LLAMA2_7B_ACTIVE_PARAMETERS,
                forward_tokens=(
                    initial_training_tokens
                    + main_tokens
                    + int(anchor_manifest["teacher_nonpadding_tokens"])
                    + maintenance_tokens
                ),
                backward_tokens=(
                    initial_training_tokens + main_tokens + maintenance_tokens
                ),
            ),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
