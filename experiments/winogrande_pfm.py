#!/usr/bin/env python3
"""WinoGrande implementation of Private Functional Maintenance (PFM).

The source stage acquires the target and writes one adapter parent. Each arm
reloads that exact parent, reconstructs train-only teacher anchors, and follows
the same target-excluded overwrite stream. The private-KD arm implements
Eq. `pfm`; optimizer membership and pre/post peer probes audit Eq. `locality`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pfm.commonsense_maintenance import (  # noqa: E402
    ARMS,
    answer_token_logits,
    apply_gradient_masks,
    length_matched_derangement,
    matched_shared_gradient_masks,
    selected_parameters,
    task_private_parameters,
    tensor_sha256,
    token_kd_loss,
    token_label_loss,
)
from tools.build_commonsense_streams import TASKS, TASK_TO_ID, sha_json, stable_seed  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def import_runtime(runtime_repo: Path):
    sys.path.insert(0, str(runtime_repo))
    train_runtime = importlib.import_module("shared_private_finetune")
    eval_runtime = importlib.import_module("commonsense_forced_choice_eval")
    return train_runtime, eval_runtime


def adapter_named_parameters(model):
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if any(token in name.lower() for token in ("lora", "mixing"))
    ]


def configure_adapter_trainability(model) -> None:
    for _, parameter in model.named_parameters():
        parameter.requires_grad = False
    for _, parameter in adapter_named_parameters(model):
        parameter.requires_grad = True
    if not adapter_named_parameters(model):
        raise RuntimeError("No adapter parameters were instantiated")
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def set_model_task(model, task: str) -> None:
    changed = 0
    for module in model.modules():
        if hasattr(module, "set_task") and hasattr(module, "task_lora_A"):
            module.set_task(task)
            changed += 1
        elif hasattr(module, "current_task") and hasattr(module, "task_lora_A"):
            module.current_task = task
            changed += 1
    if changed == 0:
        raise RuntimeError("No shared-private LoRA modules accepted task routing")


def set_gamma(model, gamma: float) -> None:
    count = 0
    for module in model.modules():
        if hasattr(module, "set_gamma") and hasattr(module, "task_lora_A"):
            module.set_gamma(gamma)
            count += 1
    if count == 0:
        raise RuntimeError("No shared-private LoRA gamma buffers found")


def build_model(args, train_runtime, tokenizer, device):
    model = train_runtime.LlamaForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.requires_grad_(False)
    injection_args = SimpleNamespace(
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_r=1,
        lora_alpha=16,
        lora_dropout=0.05,
        gamma_init=0.75,
        shared_r=5,
        enable_mixing=True,
    )
    model = train_runtime.inject_shared_private_lora_into_llama(
        model, injection_args, torch.device("cpu"), list(TASKS)
    )
    configure_adapter_trainability(model)
    set_gamma(model, 0.75)
    model.config.use_cache = False
    model.to(device)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def adapter_state(model):
    result = {
        name: parameter.detach().cpu().to(torch.bfloat16).clone()
        for name, parameter in adapter_named_parameters(model)
    }
    for name, buffer in model.named_buffers():
        if "gamma" in name.lower():
            result[name] = buffer.detach().cpu().to(torch.bfloat16).clone()
    if not result:
        raise RuntimeError("Adapter checkpoint would be empty")
    return result


def named_tensors_sha256(named_tensors) -> str:
    """Hash a named tensor partition without depending on state-dict ordering."""
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors, key=lambda item: item[0]):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def adapter_partition_hashes(model, target: str) -> dict[str, str]:
    named = adapter_named_parameters(model)
    target_private = task_private_parameters(model, target)
    target_names = {name for name, _ in target_private}
    non_target = [(name, value) for name, value in named if name not in target_names]
    return {
        "target_private_sha256": named_tensors_sha256(target_private),
        "non_target_adapter_sha256": named_tensors_sha256(non_target),
        "all_adapter_sha256": named_tensors_sha256(named),
    }


def normalize_action_plan(plan: dict, target: str, anchor_rows: int = 256) -> dict:
    """Adapt either the original transfer plan or a four-way census plan.

    Census plans reserve a disjoint ``maintenance`` split instead of storing an
    ``anchor_indices`` field. Selecting anchors here lets action arms reuse the
    exact initial_training parent and peer stream without contaminating initial_training
    or either gate fold.
    """
    normalized = dict(plan)
    if "anchor_indices" not in normalized:
        target_split = normalized.get("target_split", {})
        pool = list(map(int, target_split.get("maintenance", [])))
        if len(pool) < anchor_rows:
            raise RuntimeError(
                f"Census maintenance pool has {len(pool)} rows; need {anchor_rows}"
            )
        rng = random.Random(stable_seed(normalized["data_seed"], target, "pfm_action_anchor"))
        normalized["anchor_indices"] = sorted(rng.sample(pool, anchor_rows))
        normalized["anchor_rows"] = anchor_rows
        normalized["anchor_source"] = "census_target_split.maintenance"
        normalized["anchor_disjoint_required"] = True
    else:
        normalized["anchor_indices"] = list(map(int, normalized["anchor_indices"]))
        normalized["anchor_rows"] = int(normalized.get("anchor_rows", len(normalized["anchor_indices"])))
        normalized["anchor_source"] = normalized.get("anchor_source", "transfer_plan.anchor_indices")
        normalized["anchor_disjoint_required"] = bool(
            normalized.get("anchor_disjoint_required", False)
        )
    normalized["maintenance_interval"] = int(normalized.get("maintenance_interval", 64))
    normalized["anchor_indices_sha256"] = sha_json(normalized["anchor_indices"])

    initial_training_rows = {
        int(index)
        for batch in normalized["initial_training_batches"]
        for index in batch["row_indices"]
    }
    anchors = set(normalized["anchor_indices"])
    if target == "winogrande":
        split = normalized.get("target_split", {})
        folds = {name: set(split.get(name, ())) for name in
                 ("acquisition_fit", "gate_a", "gate_b", "maintenance")}
        if not all(folds.values()) or len(set.union(*folds.values())) != sum(map(len, folds.values())):
            raise ValueError("WinoGrande requires four nonempty, disjoint folds; rebuild the plan")
        if not anchors <= folds["maintenance"] or not initial_training_rows <= folds["acquisition_fit"]:
            raise ValueError("WinoGrande rows outside reserved folds")
        for name in ("gate_a", "gate_b"):
            probe = normalized["gate_probes"][name]
            if not probe or len(set(probe)) != len(probe) or not set(probe) <= folds[name]:
                raise ValueError(f"Invalid probe: {name}")
        normalized["anchor_disjoint_required"] = True
    if len(anchors) != normalized["anchor_rows"]:
        raise RuntimeError("Action anchors must be unique")
    if normalized["anchor_disjoint_required"] and anchors & initial_training_rows:
        raise RuntimeError("Action anchors overlap initial_training rows")
    if any(int(batch["task_id"]) == TASK_TO_ID[target] for batch in normalized["interference_batches"]):
        raise RuntimeError("Target task leaked into action interference stream")
    return normalized


def source_parent_sha256(source_summary: dict) -> str:
    value = source_summary.get("parent_sha256", source_summary.get("checkpoint_sha256"))
    if not value:
        raise RuntimeError("Source summary does not contain a parent/checkpoint SHA256")
    return str(value)


def save_adapter(model, path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = adapter_state(model)
    if any(not torch.isfinite(value).all().item() for value in state.values()):
        raise RuntimeError("Cannot save non-finite adapter")
    torch.save({"state_dict": state, "metadata": metadata}, path)


def load_adapter(model, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    state = {name.replace("module.", ""): value for name, value in state.items()}
    _, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected adapter keys: {unexpected[:10]}")
    return payload.get("metadata", {})


class TokenCache:
    def __init__(self, rows, tokenizer, train_runtime, cutoff_len: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.train_runtime = train_runtime
        self.cutoff_len = cutoff_len
        self.cache = {}

    def get(self, index: int) -> dict:
        if index not in self.cache:
            item = self.train_runtime.generate_and_tokenize_prompt(
                self.rows[index], self.tokenizer, self.cutoff_len
            )
            if not any(label != -100 for label in item["labels"]):
                raise RuntimeError(f"Row {index} has zero supervised response tokens")
            self.cache[index] = item
        return self.cache[index]


def collate_rows(indices, cache: TokenCache, collator, device):
    batch = collator([cache.get(index) for index in indices])
    return {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels": batch["labels"].to(device),
    }


def optimizer_and_scheduler(parameters, lr: float, steps: int):
    params = list(parameters)
    if not params:
        raise RuntimeError("Optimizer received no parameters")
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    warmup_steps = max(1, int(0.03 * steps))

    def lr_multiplier(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = (current_step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    return optimizer, scheduler


def train_batches(model, batches, cache, collator, device, lr: float, log_prefix: str):
    named = adapter_named_parameters(model)
    optimizer, scheduler = optimizer_and_scheduler((parameter for _, parameter in named), lr, len(batches))
    model.train()
    losses = []
    for step, item in enumerate(batches, start=1):
        task = TASKS[int(item["task_id"])]
        set_model_task(model, task)
        batch = collate_rows(item["row_indices"], cache, collator, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite {log_prefix} loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in named], 0.3)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % 100 == 0 or step == len(batches):
            print(f"[{log_prefix}] step={step}/{len(batches)} loss={losses[-1]:.6f}", flush=True)
    return {"optimizer_steps": len(batches), "mean_loss": float(np.mean(losses))}


def eval_phrase(model, tokenizer, eval_runtime, eval_root: Path, task: str, limit: int, dump=None):
    set_model_task(model, task)
    rows = eval_runtime.load_data(str(eval_root), task, limit)
    candidates = eval_runtime.candidates_for_task(task)
    eval_args = SimpleNamespace(adapter="shared_private_lora", cutoff_len=512)
    was_training = model.training
    model.eval()
    correct = 0
    prediction_rows = []
    row_hasher = hashlib.sha256()
    for row_index, item in enumerate(rows):
        row_hasher.update(json.dumps({
            "task": task,
            "row_index": row_index,
            "instruction": item.get("instruction", ""),
            "input": item.get("input", ""),
            "answer": item.get("answer", ""),
        }, sort_keys=True).encode("utf-8"))
        scores = eval_runtime.candidate_nll_batch(
            model, tokenizer, eval_args, task, item, candidates, "phrase"
        )
        ranked = sorted(scores, key=lambda value: value[1])
        prediction = ranked[0][0]
        gold = eval_runtime.normalize_answer(task, item["answer"])
        correct += int(prediction == gold)
        prediction_rows.append({
            "task": task,
            "row_index": row_index,
            "gold": gold,
            "prediction": prediction,
            "correct": prediction == gold,
            "scores": [
                {"candidate": candidate, "nll": float(nll), "tokens": int(tokens)}
                for candidate, nll, tokens in ranked
            ],
        })
    if was_training:
        model.train()
    if dump is not None:
        dump.parent.mkdir(parents=True, exist_ok=True)
        with dump.open("w") as handle:
            for row in prediction_rows:
                handle.write(json.dumps(row) + "\n")
    return {
        "accuracy": correct / len(rows),
        "correct": correct,
        "rows": len(rows),
        "row_sha256": row_hasher.hexdigest(),
    }


@contextmanager
def zero_target_private_b(model, task: str):
    selected = [
        parameter for name, parameter in task_private_parameters(model, task)
        if "task_lora_B" in name
    ]
    saved = [parameter.detach().clone() for parameter in selected]
    try:
        with torch.no_grad():
            for parameter in selected:
                parameter.zero_()
        yield len(selected)
    finally:
        with torch.no_grad():
            for parameter, value in zip(selected, saved):
                parameter.copy_(value)


def target_scores(model, tokenizer, eval_runtime, eval_root, target, limit, dump=None):
    active = eval_phrase(model, tokenizer, eval_runtime, eval_root, target, limit, dump)
    with zero_target_private_b(model, target) as tensor_count:
        knockout = eval_phrase(model, tokenizer, eval_runtime, eval_root, target, limit)
    if active["row_sha256"] != knockout["row_sha256"]:
        raise RuntimeError("Active/knockout evaluation row universe mismatch")
    return {
        "active_phrase_accuracy": active["accuracy"],
        "private_knockout_phrase_accuracy": knockout["accuracy"],
        "active_minus_knockout": active["accuracy"] - knockout["accuracy"],
        "private_b_tensor_count": tensor_count,
        "rows": active["rows"],
        "row_sha256": active["row_sha256"],
    }


def build_teacher_cache(model, anchor_indices, cache, collator, target, device, seed):
    """Store train-only target rows and initial outputs for Eq. `pfm`."""
    teacher = []
    answer_labels = []
    lengths = []
    was_training = model.training
    model.eval()
    set_model_task(model, target)
    with torch.no_grad():
        for index in anchor_indices:
            batch = collate_rows([index], cache, collator, device)
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            ).logits[0]
            selected = answer_token_logits(logits, batch["labels"][0]).cpu().to(torch.bfloat16)
            valid = batch["labels"][0, 1:].ne(-100)
            labels = batch["labels"][0, 1:][valid].cpu()
            teacher.append(selected)
            answer_labels.append(labels)
            lengths.append(selected.shape[0])
    if was_training:
        model.train()
    permutation = length_matched_derangement(lengths, seed)
    digest = hashlib.sha256()
    for tensor in teacher:
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return {
        "teacher": teacher,
        "labels": answer_labels,
        "lengths": lengths,
        "permutation": permutation,
        "teacher_logits_sha256": digest.hexdigest(),
    }


class AnchorCycle:
    def __init__(self, count: int, batch_size: int, seed: int):
        self.count = count
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.offset = 0

    def next(self):
        if self.offset + self.batch_size > len(self.order):
            self.order = torch.randperm(self.count, generator=self.generator)
            self.offset = 0
        result = self.order[self.offset : self.offset + self.batch_size]
        self.offset += self.batch_size
        return result.tolist()


@contextmanager
def only_train(model, selected_names):
    old = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name in selected_names
        yield
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = old[name]


def run_maintenance(
    model, arm, optimizer, named, masks, anchor_rows, anchor_cache, teacher_cache,
    cache, collator, target, device, temperature, first_audit,
):
    """Apply one PFM update to the selected target-private coordinates."""
    selected_names = {name for name, _ in named}
    before = None
    if first_audit:
        before = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if any(token in name.lower() for token in ("lora", "mixing"))
        }
    optimizer.zero_grad(set_to_none=True)
    losses = []
    model.eval()
    with only_train(model, selected_names):
        for anchor_position in anchor_rows:
            source_index = anchor_cache[anchor_position]
            batch = collate_rows([source_index], cache, collator, device)
            set_model_task(model, target)
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            ).logits[0]
            student = answer_token_logits(logits, batch["labels"][0])
            if arm in ("private_label", "shared_label"):
                labels = teacher_cache["labels"][anchor_position].to(device)
                loss = token_label_loss(student, labels)
            else:
                teacher_position = anchor_position
                if arm == "shuffled_private_kd":
                    teacher_position = int(teacher_cache["permutation"][anchor_position])
                teacher = teacher_cache["teacher"][teacher_position].to(device)
                loss = token_kd_loss(student, teacher, temperature)
            (loss / len(anchor_rows)).backward()
            losses.append(float(loss.detach().cpu()))
        effective_coordinates = sum(parameter.numel() for _, parameter in named)
        if masks is not None:
            effective_coordinates = apply_gradient_masks(named, masks)
        gradients = [parameter.grad for _, parameter in named if parameter.grad is not None]
        gradient_norm = float(torch.sqrt(sum(grad.float().pow(2).sum() for grad in gradients)).item())
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in named], 1.0)
        if arm != "no_maintenance":
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.train()

    audit = None
    if first_audit:
        changed_selected = 0
        max_forbidden = 0.0
        for name, old_value in before.items():
            current = dict(model.named_parameters())[name].detach().cpu()
            delta = float((current - old_value).abs().max().item())
            if name in selected_names:
                changed_selected += int(delta > 0)
            else:
                max_forbidden = max(max_forbidden, delta)
        audit = {
            "selected_tensor_count": len(named),
            "selected_parameter_storage_count": sum(parameter.numel() for _, parameter in named),
            "effective_coordinate_count": effective_coordinates,
            "selected_changed_tensor_count": changed_selected,
            "forbidden_parameter_max_abs_delta": max_forbidden,
            "gradient_l2_before_clip": gradient_norm,
            "optimizer_membership_exact": {
                id(parameter) for group in optimizer.param_groups for parameter in group["params"]
            } == {id(parameter) for _, parameter in named},
        }
    return float(np.mean(losses)), audit


def write_prefit_audits(args, output_dir, model, plan, arm, parent_hash, teacher_cache):
    private_count = sum(parameter.numel() for _, parameter in task_private_parameters(model, args.target))
    named = selected_parameters(model, args.target, arm)
    masks = matched_shared_gradient_masks(model, args.target) if arm == "matched_shared_kd" else None
    effective_count = (
        sum(int(mask.sum().item()) for mask in masks.values())
        if masks is not None else sum(parameter.numel() for _, parameter in named)
    )
    checks = [
        ("method_contract_present", Path(args.method_contract).is_file(), args.method_contract, "exists"),
        ("baseline_contract_present", Path(args.baseline_contract).is_file(), args.baseline_contract, "exists"),
        ("arm_valid", arm in ARMS, arm, str(ARMS)),
        ("target_matches_plan", args.target == plan["target"], args.target, plan["target"]),
        ("target_excluded", all(item["task_id"] != TASK_TO_ID[args.target] for item in plan["interference_batches"]), True, True),
        ("parent_hash_present", bool(parent_hash), parent_hash, "nonempty"),
        ("anchor_count", len(plan["anchor_indices"]) == plan["anchor_rows"], len(plan["anchor_indices"]), plan["anchor_rows"]),
        ("anchor_indices_unique", len(set(plan["anchor_indices"])) == plan["anchor_rows"], len(set(plan["anchor_indices"])), plan["anchor_rows"]),
        ("anchors_are_target_rows", all(int(args.rows[index]["task_id"]) == TASK_TO_ID[args.target] for index in plan["anchor_indices"]), True, True),
        ("anchors_are_eligible", all(index in args.eligible_indices for index in plan["anchor_indices"]), True, True),
        ("anchors_disjoint_from_initial_training", not plan["anchor_disjoint_required"] or not set(plan["anchor_indices"]) & {index for item in plan["initial_training_batches"] for index in item["row_indices"]}, True, True),
        ("teacher_count", len(teacher_cache["teacher"]) == plan["anchor_rows"], len(teacher_cache["teacher"]), plan["anchor_rows"]),
        ("eligibility_manifest_hash", file_sha256(args.eligibility_manifest) == plan["eligibility_manifest_sha256"], file_sha256(args.eligibility_manifest), plan["eligibility_manifest_sha256"]),
        ("all_planned_rows_eligible", all(index in args.eligible_indices for item in plan["initial_training_batches"] + plan["interference_batches"] for index in item["row_indices"]), True, True),
        ("private_tensor_count_nonzero", len(task_private_parameters(model, args.target)) > 0, len(task_private_parameters(model, args.target)), ">0"),
        ("matched_effective_count", arm != "matched_shared_kd" or effective_count == private_count, effective_count, private_count),
    ]
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(check[1] for check in checks):
        raise RuntimeError("Commonsense PFM pre-fit audit failed")
    shutil.copy2(args.method_contract, output_dir / "method.json")
    shutil.copy2(args.baseline_contract, output_dir / "baseline.json")
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "feature_or_tensor", "source_artifact", "role", "stage", "shape_or_dim",
            "required_by_contract", "generated", "consumed_by_final_model",
        ])
        writer.writerow(["input_ids", "commonsense", "new_representation", "inference", "[B,L]", True, True, True])
        writer.writerow(["attention_mask", "commonsense", "mask_support", "inference", "[B,L]", True, True, True])
        writer.writerow(["task_id", "stream plan", "control", "inference", "scalar", True, True, True])
        writer.writerow(["teacher_logits", "post initial_training", "teacher", "train_only", "ragged[T,V]", True, True, False])
        writer.writerow(["anchor_labels", "target train", "label", "train_only", "ragged[T]", arm in ("private_label", "shared_label"), True, False])
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "baseline_id", "source_artifact", "row_universe", "metric",
            "provenance_status", "allowed_claim",
        ])
        writer.writerow([
            "same_seed_noop", str(args.parent),
            f"first {args.eval_limit} official-style test rows per task",
            "phrase forced-choice accuracy", "generated_same_contract_pending",
            "same-seed initial_training-to-interference comparison only",
        ])
    return named, masks, effective_count


@torch.no_grad()
def score_gate_probes(model, tokenizer, eval_runtime, plan, rows, target, cutoff):
    """Score reserved training probes, separately from the validation probe."""
    set_model_task(model, target)
    candidates = eval_runtime.candidates_for_task(target)
    options = SimpleNamespace(adapter="shared_private_lora", cutoff_len=cutoff)
    was_training = model.training
    model.eval()
    results = {}
    try:
        for fold, indices in plan["gate_probes"].items():
            correct = 0
            for index in indices:
                item = rows[index]
                gold = eval_runtime.normalize_answer(target, item.get("answer", item["output"]))
                scores = eval_runtime.candidate_nll_batch(
                    model, tokenizer, options, target, item, candidates, "phrase"
                )
                if gold not in candidates or any(not n or not math.isfinite(v) for _, v, n in scores):
                    raise ValueError(f"Invalid forced-choice row: {index}")
                correct += min(scores, key=lambda s: s[1])[0] == gold
            results[fold] = {"rows": len(indices), "accuracy": correct / len(indices)}
    finally:
        model.train(was_training)
    return results


def run_source(args, plan, rows, train_runtime, eval_runtime, tokenizer, device, output_dir):
    model = build_model(args, train_runtime, tokenizer, device)
    cache = TokenCache(rows, tokenizer, train_runtime, args.cutoff_len)
    collator = train_runtime.TaskAwareDataCollator(tokenizer)
    initial = target_scores(
        model, tokenizer, eval_runtime, args.eval_root, args.target, args.eval_limit
    )
    initial_training = train_batches(
        model, plan["initial_training_batches"], cache, collator, device,
        args.main_lr, "Acquisition",
    )
    post_initial_training = target_scores(
        model, tokenizer, eval_runtime, args.eval_root, args.target, args.eval_limit,
        output_dir / "post_initial_training_predictions.jsonl",
    )
    parent = output_dir / "post_initial_training_adapter.pt"
    metadata = {
        "target": args.target,
        "model_seed": args.seed,
        "data_seed": plan["data_seed"],
        "initial_training_stream_sha256": plan["initial_training_stream_sha256"],
        "eligibility_manifest_sha256": plan["eligibility_manifest_sha256"],
    }
    save_adapter(model, parent, metadata)
    summary = {
        "status": "completed",
        "stage": "source",
        "target": args.target,
        "seed": args.seed,
        "initial": initial,
        "initial_training_train": initial_training,
        "post_initial_training": post_initial_training,
        "parent": str(parent),
        "parent_sha256": file_sha256(parent),
        "plan_sha256": file_sha256(args.plan),
        "initial_training_stream_sha256": plan["initial_training_stream_sha256"],
    }
    if args.target == "winogrande":
        if initial["rows"] != 250 or post_initial_training["rows"] != 250:
            raise ValueError("WinoGrande acquisition requires the 250-row validation probe")
        summary["train_only_source_gate"] = score_gate_probes(
            model, tokenizer, eval_runtime, plan, rows, args.target, args.cutoff_len
        )
    (output_dir / "source_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def run_arm(args, plan, rows, train_runtime, eval_runtime, tokenizer, device, output_dir):
    model = build_model(args, train_runtime, tokenizer, device)
    metadata = load_adapter(model, args.parent)
    configure_adapter_trainability(model)
    set_gamma(model, 0.75)
    parent_hash = file_sha256(args.parent)
    source_summary = json.loads(Path(args.source_summary).read_text())
    if metadata.get("target") != args.target or int(metadata.get("model_seed", -1)) != args.seed:
        raise RuntimeError(f"Parent metadata mismatch: {metadata}")
    expected_plan_hash = plan.get("source_plan_sha256", file_sha256(args.plan))
    if metadata.get("plan_sha256") and metadata["plan_sha256"] != expected_plan_hash:
        raise RuntimeError("Census parent was not produced by the claimed source plan")
    if (
        metadata.get("initial_training_stream_sha256")
        and metadata["initial_training_stream_sha256"] != plan["initial_training_stream_sha256"]
    ):
        raise RuntimeError("Transfer parent initial_training stream does not match the action plan")

    cache = TokenCache(rows, tokenizer, train_runtime, args.cutoff_len)
    collator = train_runtime.TaskAwareDataCollator(tokenizer)
    parent_scores = target_scores(
        model, tokenizer, eval_runtime, args.eval_root, args.target, args.eval_limit
    )
    teacher_cache = build_teacher_cache(
        model, plan["anchor_indices"], cache, collator, args.target, device,
        stable_seed(plan["data_seed"], args.target, "teacher_shuffle"),
    )
    named, masks, effective_count = write_prefit_audits(
        args, output_dir, model, plan, args.arm, parent_hash, teacher_cache
    )
    maintenance_optimizer, _ = optimizer_and_scheduler(
        (parameter for _, parameter in named), args.maintenance_lr,
        plan["interference_optimizer_steps"] // plan["maintenance_interval"],
    )
    main_named = adapter_named_parameters(model)
    main_optimizer, main_scheduler = optimizer_and_scheduler(
        (parameter for _, parameter in main_named), args.main_lr,
        len(plan["interference_batches"]),
    )
    anchor_cycle = AnchorCycle(
        len(plan["anchor_indices"]), args.maintenance_anchor_rows,
        stable_seed(plan["data_seed"], args.target, args.arm, "anchor_cycle"),
    )
    checkpoints = set(args.interference_checkpoints)
    results = {}
    maintenance_losses = []
    isolation_audit = None
    model.train()
    for step, item in enumerate(plan["interference_batches"], start=1):
        if int(item["task_id"]) == TASK_TO_ID[args.target]:
            raise RuntimeError("Target task leaked into interference")
        task = TASKS[int(item["task_id"])]
        set_model_task(model, task)
        batch = collate_rows(item["row_indices"], cache, collator, device)
        main_optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite interference loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in main_named], 0.3)
        main_optimizer.step()
        main_scheduler.step()
        if step % plan["maintenance_interval"] == 0:
            rows_for_update = anchor_cycle.next()
            maintenance_loss, audit = run_maintenance(
                model, args.arm, maintenance_optimizer, named, masks, rows_for_update,
                plan["anchor_indices"], teacher_cache, cache, collator, args.target,
                device, args.temperature, isolation_audit is None,
            )
            maintenance_losses.append(maintenance_loss)
            if audit is not None:
                isolation_audit = audit
        if step in checkpoints:
            results[str(step)] = target_scores(
                model, tokenizer, eval_runtime, args.eval_root, args.target,
                args.eval_limit,
                output_dir / f"target_predictions_step{step}.jsonl" if step == max(checkpoints) else None,
            )
            (output_dir / "results_partial.json").write_text(
                json.dumps({"interference": results}, indent=2) + "\n"
            )
            print(
                f"[Retention] arm={args.arm} step={step} "
                f"active={results[str(step)]['active_phrase_accuracy']:.6f} "
                f"knockout={results[str(step)]['private_knockout_phrase_accuracy']:.6f}",
                flush=True,
            )
            model.train()

    peer_scores = {}
    peer_row_hashes = {}
    for task in TASKS:
        if task == args.target:
            continue
        peer_result = eval_phrase(
            model, tokenizer, eval_runtime, args.eval_root, task, args.eval_limit,
            output_dir / f"peer_predictions_{task}.jsonl",
        )
        peer_scores[task] = peer_result["accuracy"]
        peer_row_hashes[task] = peer_result["row_sha256"]
    final_checkpoint = output_dir / "post_interference_adapter.pt"
    save_adapter(model, final_checkpoint, {
        "target": args.target,
        "model_seed": args.seed,
        "arm": args.arm,
        "parent_sha256": parent_hash,
        "interference_stream_sha256": plan["interference_stream_sha256"],
    })
    summary = {
        "status": "completed",
        "stage": "arm",
        "arm": args.arm,
        "target": args.target,
        "seed": args.seed,
        "initial": json.loads(Path(args.source_summary).read_text())["initial"],
        "post_initial_training": parent_scores,
        "interference": results,
        "peer_final": {
            "phrase_scores": peer_scores,
            "phrase_macro": float(np.mean(list(peer_scores.values()))),
            "row_sha256": peer_row_hashes,
        },
        "maintenance": {
            "calls": len(maintenance_losses),
            "mean_loss": float(np.mean(maintenance_losses)),
            "effective_coordinate_count": effective_count,
            "isolation_audit": isolation_audit,
        },
        "teacher": {
            "anchor_rows": len(plan["anchor_indices"]),
            "teacher_logits_sha256": teacher_cache["teacher_logits_sha256"],
            "eligibility_manifest_sha256": plan["eligibility_manifest_sha256"],
            "answer_token_lengths": teacher_cache["lengths"],
        },
        "integrity": {
            "parent_sha256": parent_hash,
            "interference_stream_sha256": plan["interference_stream_sha256"],
            "target_eval_row_sha256": results[str(max(checkpoints))]["row_sha256"],
            "peer_eval_row_sha256": peer_row_hashes,
            "teacher_logits_sha256": teacher_cache["teacher_logits_sha256"],
            "parent_hash_match": parent_hash == source_parent_sha256(source_summary),
            "parent_plan_match": (
                not metadata.get("plan_sha256")
                or metadata["plan_sha256"] == expected_plan_hash
            ),
            "interference_stream_hash_match": sha_json(plan["interference_batches"]) == plan["interference_stream_sha256"],
            "target_excluded_from_interference": all(
                int(item["task_id"]) != TASK_TO_ID[args.target]
                for item in plan["interference_batches"]
            ),
            "maintenance_isolation_pass": isolation_audit is not None
            and isolation_audit["optimizer_membership_exact"]
            and isolation_audit["forbidden_parameter_max_abs_delta"] == 0.0,
            "adapter_partitions": adapter_partition_hashes(model, args.target),
            "anchor_indices_sha256": plan["anchor_indices_sha256"],
            "anchor_source": plan["anchor_source"],
        },
        "checkpoint": str(final_checkpoint),
        "checkpoint_sha256": file_sha256(final_checkpoint),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["source", "arm"], required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--target", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--source-summary", type=Path)
    parser.add_argument("--method-contract", default="protocols/winogrande_pfm/method.json")
    parser.add_argument("--baseline-contract", default="protocols/winogrande_pfm/baseline.json")
    parser.add_argument("--eligibility-manifest", type=Path, required=True)
    parser.add_argument("--base-model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--cutoff-len", type=int, default=512)
    parser.add_argument("--main-lr", type=float, default=3e-4)
    parser.add_argument("--maintenance-lr", type=float, default=6e-5)
    parser.add_argument("--maintenance-anchor-rows", type=int, default=8)
    parser.add_argument("--action-anchor-rows", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--eval-limit", type=int, default=250)
    parser.add_argument("--interference-checkpoints", default="256,512,1024,2048")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    args.interference_checkpoints = sorted(
        {int(value) for value in args.interference_checkpoints.split(",") if value}
    )
    if args.stage == "arm" and (args.arm is None or args.parent is None or args.source_summary is None):
        parser.error("arm stage requires --arm, --parent, and --source-summary")
    return args


def validate_interference_checkpoints(stage: str, checkpoints: list[int], planned_steps: int) -> None:
    """Arm evaluations must end at the locked stream endpoint; source has no endpoint eval."""
    if stage == "arm" and max(checkpoints) != int(planned_steps):
        raise RuntimeError("Final evaluation checkpoint must equal planned interference steps")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_runtime, eval_runtime = import_runtime(args.runtime_repo)
    tokenizer = train_runtime.LlamaTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    rows = json.loads(args.data.read_text())
    if isinstance(rows, dict):
        rows = rows["train"]
    plan = normalize_action_plan(
        json.loads(args.plan.read_text()), args.target, args.action_anchor_rows
    )
    args.rows = rows
    eligibility = json.loads(args.eligibility_manifest.read_text())
    args.eligible_indices = frozenset(int(index) for index in eligibility["eligible_indices"])
    if plan["target"] != args.target or int(plan["model_seed"]) != args.seed:
        raise RuntimeError("Plan target/seed mismatch")
    if file_sha256(args.data) != plan.get("source_sha256"):
        raise RuntimeError("Training source hash does not match the stream plan")
    if file_sha256(args.eligibility_manifest) != plan.get("eligibility_manifest_sha256"):
        raise RuntimeError("Token eligibility manifest hash does not match the stream plan")
    validate_interference_checkpoints(
        args.stage,
        args.interference_checkpoints,
        int(plan["interference_optimizer_steps"]),
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.stage == "source":
        run_source(args, plan, rows, train_runtime, eval_runtime, tokenizer, device, args.output_dir)
    else:
        run_arm(args, plan, rows, train_runtime, eval_runtime, tokenizer, device, args.output_dir)


if __name__ == "__main__":
    main()
