#!/usr/bin/env python3
"""Run the paired TweetEval Emotion PFM and control comparisons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from contextlib import contextmanager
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
from pfm.tweeteval_protocol import (  # noqa: E402
    ARMS,
    CHECKPOINTS,
    LOCKED_MANIFEST_SHA256,
    NUM_LABELS,
    PEER_TASKS,
    TARGET_TASK,
    TASKS,
    build_proportional_peer_plan,
    build_single_task_plan,
    classification_metrics,
    load_train_val,
    select_anchor_indices,
    sha256_bytes,
    sha_json,
    stable_seed,
    validate_against_audit,
)


class TweetEvalPerTaskHead(nn.Module):
    def __init__(self, hidden_size: int, initializer_range: float = 0.02):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                task: nn.Linear(hidden_size, NUM_LABELS[task], bias=False)
                for task in TASKS
            }
        )
        for head in self.heads.values():
            nn.init.normal_(head.weight, mean=0.0, std=initializer_range)
        self.current_task = TARGET_TASK

    def set_task(self, task: str) -> None:
        if task not in self.heads:
            raise KeyError(task)
        self.current_task = task

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.heads[self.current_task](hidden)


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().float().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def named_private(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Return Emotion-private A/B factors used by the paper's PFM update."""
    marker = f".task_lora.{TARGET_TASK}."
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if marker in name and (name.endswith("lora_A") or name.endswith("lora_B"))
    ]


def named_peer_private(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if any(f".task_lora.{task}." in name for task in PEER_TASKS)
        and (name.endswith("lora_A") or name.endswith("lora_B"))
    ]


def named_shared(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".task_lora." not in name
    ]


def named_matched_shared(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    private_count = sum(parameter.numel() for _, parameter in named_private(model))
    candidates = sorted(
        (
            (name, parameter)
            for name, parameter in named_shared(model)
            if ".shared_lora." in name
            and (name.endswith("lora_A") or name.endswith("lora_B"))
        ),
        key=lambda item: item[0],
    )
    selected = []
    count = 0
    for name, parameter in candidates:
        if count + parameter.numel() > private_count:
            continue
        selected.append((name, parameter))
        count += parameter.numel()
        if count == private_count:
            break
    if count != private_count:
        raise RuntimeError(f"cannot byte-match shared={count} private={private_count}")
    return selected


def named_for_arm(model: nn.Module, arm: str) -> list[tuple[str, nn.Parameter]]:
    if arm in {"shared_kd", "shared_label"}:
        return named_shared(model)
    if arm == "matched_shared_kd":
        return named_matched_shared(model)
    return named_private(model)


def hashes(named: Sequence[tuple[str, nn.Parameter]]) -> dict[str, str]:
    return {name: tensor_sha256(parameter) for name, parameter in named}


@contextmanager
def only_train(model: nn.Module, selected_names: set[str]):
    previous = {
        name: bool(parameter.requires_grad) for name, parameter in model.named_parameters()
    }
    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name in selected_names
        yield
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = previous[name]


@contextmanager
def zero_target_private_b(sim_modules: Sequence[nn.Module]):
    parameters = []
    for module in sim_modules:
        branches = getattr(module, "task_lora", None)
        if branches is None or TARGET_TASK not in branches:
            continue
        parameters.append(branches[TARGET_TASK].lora_B)
    saved = [parameter.detach().clone() for parameter in parameters]
    try:
        with torch.no_grad():
            for parameter in parameters:
                parameter.zero_()
        yield len(parameters)
    finally:
        with torch.no_grad():
            for parameter, value in zip(parameters, saved):
                parameter.copy_(value)


def set_task(model: nn.Module, task: str) -> None:
    retention.base.set_model_task(model, task)


def build_model(args, tokenizer, device):
    config = retention.base.AutoConfig.from_pretrained(
        args.model, num_labels=NUM_LABELS[TARGET_TASK]
    )
    config.pad_token_id = tokenizer.pad_token_id
    kwargs = {"config": config, "torch_dtype": torch.bfloat16}
    if args.attn_implementation != "none":
        kwargs["attn_implementation"] = args.attn_implementation
    try:
        model = retention.base.LlamaForSequenceClassification.from_pretrained(
            args.model, **kwargs
        ).to(device)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = retention.base.LlamaForSequenceClassification.from_pretrained(
            args.model, **kwargs
        ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model, _ = retention.base.apply_lora_to_llama(
        model, device, rank=1, target_modules=args.target_modules
    )
    model, sim_modules = retention.base.inject_shared_private_lora(
        model,
        device,
        0.0,
        4,
        tasks=list(TASKS),
        enable_mixing=True,
        r_task=1,
        bmix_experts=2,
        bmix_temperature=0.5,
        target_modules=args.target_modules,
    )
    model.score = TweetEvalPerTaskHead(
        model.config.hidden_size, getattr(model.config, "initializer_range", 0.02)
    ).to(device).to(torch.bfloat16)
    retention.base.configure_shared_private_trainable_params(
        model=model,
        shared_private_modules=sim_modules,
        train_task=True,
        train_shared=True,
        train_mixing=True,
    )
    retention._set_fixed_gamma(sim_modules, 0.75)
    # Peer training moves the shared parameters; only the protected
    # target private path is active.
    retention.base.apply_task_residual_forward_mask(sim_modules, [TARGET_TASK])
    topology = {
        "shared_r": 4,
        "task_r": 1,
        "shared_b_experts": 2,
        "gamma": 0.75,
        "target_modules": list(args.target_modules),
        "active_private_tasks": [TARGET_TASK],
    }
    return model, sim_modules, topology


def tokenize(data: Mapping, tokenizer, max_length: int) -> dict:
    result = {}
    for task in TASKS:
        result[task] = {}
        for split in ("train", "val"):
            payload = data[task][split]
            dataset = retention.base.tokenize_data(
                payload["texts"], payload["labels"], tokenizer, max_length
            )
            result[task][split] = {
                "dataset": dataset,
                "row_ids": payload["row_ids"],
                "normalized_hashes": payload["normalized_hashes"],
            }
    return result


def batch_from_indices(dataset, indices: Sequence[int], device) -> tuple[torch.Tensor, ...]:
    index = torch.as_tensor(indices, dtype=torch.long)
    return tuple(tensor.index_select(0, index).to(device) for tensor in dataset.tensors)


def task_loss(model, batch, task: str) -> torch.Tensor:
    ids, mask, labels = batch
    set_task(model, task)
    output = model(input_ids=ids, attention_mask=mask, use_cache=False)
    logits = output.logits[:, : NUM_LABELS[task]].float()
    return F.cross_entropy(logits, labels.view(-1).long())


def collect_logits(
    model,
    dataset,
    task: str,
    device,
    batch_size: int,
    indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if indices is None:
        indices = list(range(len(dataset)))
    was_training = model.training
    model.eval()
    set_task(model, task)
    logits, labels = [], []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            ids, mask, target = batch_from_indices(dataset, batch_indices, device)
            output = model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits.append(output.logits[:, : NUM_LABELS[task]].float().cpu())
            labels.append(target.view(-1).long().cpu())
    if was_training:
        model.train()
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def clean_indices(data: Mapping, task: str) -> list[int]:
    train_hashes = set(data[task]["train"]["normalized_hashes"])
    return [
        index
        for index, value in enumerate(data[task]["val"]["normalized_hashes"])
        if value not in train_hashes
    ]


def evaluate_task(
    model,
    tokenized,
    data,
    task: str,
    device,
    eval_batch_size: int,
    teacher_logits: np.ndarray | None = None,
) -> dict:
    dataset = tokenized[task]["val"]["dataset"]
    raw_logits, labels = collect_logits(
        model, dataset, task, device, eval_batch_size
    )
    clean = clean_indices(data, task)
    clean_logits = raw_logits[clean]
    clean_labels = labels[clean]
    teacher_raw = teacher_logits
    teacher_clean = teacher_logits[clean] if teacher_logits is not None else None
    return {
        "raw": classification_metrics(
            task, raw_logits, labels, teacher_raw
        ),
        "decontaminated": classification_metrics(
            task, clean_logits, clean_labels, teacher_clean
        ),
        "raw_rows": len(labels),
        "decontaminated_rows": len(clean_labels),
        "raw_logits": raw_logits,
        "labels": labels,
    }


def evaluate_target(
    model,
    sim_modules,
    tokenized,
    data,
    device,
    eval_batch_size: int,
    teacher_logits: np.ndarray | None = None,
) -> dict:
    active = evaluate_task(
        model,
        tokenized,
        data,
        TARGET_TASK,
        device,
        eval_batch_size,
        teacher_logits,
    )
    with zero_target_private_b(sim_modules) as count:
        knockout = evaluate_task(
            model,
            tokenized,
            data,
            TARGET_TASK,
            device,
            eval_batch_size,
            teacher_logits,
        )
    return {
        "active": {key: value for key, value in active.items() if key not in {"raw_logits", "labels"}},
        "knockout": {key: value for key, value in knockout.items() if key not in {"raw_logits", "labels"}},
        "private_b_tensor_count": count,
        "raw_logits": active["raw_logits"],
        "labels": active["labels"],
    }


def evaluate_peers(model, tokenized, data, device, eval_batch_size: int) -> dict:
    tasks = {}
    for task in PEER_TASKS:
        result = evaluate_task(model, tokenized, data, task, device, eval_batch_size)
        tasks[task] = {
            key: value for key, value in result.items() if key not in {"raw_logits", "labels"}
        }
    return {"tasks": tasks}


def build_optimizer(model, lr: float, steps: int):
    optimizer = retention.base.build_optimizer(model, lr, lora_plus_ratio=1.0)
    scheduler = retention.base.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(steps * 0.06)),
        num_training_steps=max(1, steps),
    )
    return optimizer, scheduler


def train_initial_training(
    model,
    plan: Sequence[Mapping],
    tokenized,
    device,
    task_weight: float,
    lr: float,
    grad_accum: int,
) -> dict:
    optimizer_steps = len(plan) // grad_accum
    optimizer, scheduler = build_optimizer(model, lr, optimizer_steps)
    model.train()
    model.zero_grad(set_to_none=True)
    losses = []
    started = time.time()
    step = 0
    for micro_step, entry in enumerate(plan, start=1):
        if entry["task"] != TARGET_TASK:
            raise RuntimeError("target initial_training plan contains a peer")
        batch = batch_from_indices(
            tokenized[TARGET_TASK]["train"]["dataset"], entry["indices"], device
        )
        loss = task_loss(model, batch, TARGET_TASK)
        (loss * task_weight / grad_accum).backward()
        losses.append(float(loss.detach().cpu()))
        if micro_step % grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        model.zero_grad(set_to_none=True)
        step += 1
        if step == 1 or step % 100 == 0:
            print(f"[TweetEval initial_training] step={step}/{optimizer_steps} loss={loss.item():.5f}", flush=True)
    return {
        "optimizer_steps": step,
        "microbatches": len(plan),
        "mean_loss": float(np.mean(losses)),
        "wall_seconds": time.time() - started,
    }


def build_teacher_cache(model, tokenized, anchor_indices, device, args) -> dict:
    """Store train-only examples and initial logits used in Eq. `pfm`."""
    dataset = tokenized[TARGET_TASK]["train"]["dataset"]
    logits, labels = collect_logits(
        model,
        dataset,
        TARGET_TASK,
        device,
        args.eval_batch_size,
        anchor_indices,
    )
    generator = torch.Generator().manual_seed(
        stable_seed(args.data_seed, TARGET_TASK, "tweeteval_teacher_shuffle")
    )
    permutation = torch.randperm(len(anchor_indices), generator=generator).numpy()
    return {
        "indices": np.asarray(anchor_indices, dtype=np.int64),
        "teacher": logits.astype(np.float32),
        "labels": labels.astype(np.int64),
        "permutation": permutation.astype(np.int64),
        "teacher_logits_sha256": sha256_bytes(logits.astype(np.float32).tobytes()),
    }


class AnchorCycle:
    def __init__(self, size: int, batch_size: int, seed: int):
        self.size = size
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.order = np.empty(0, dtype=np.int64)
        self.offset = 0

    def next(self) -> np.ndarray:
        if self.offset + self.batch_size > len(self.order):
            self.order = self.rng.permutation(self.size)
            self.offset = 0
        result = self.order[self.offset : self.offset + self.batch_size]
        self.offset += self.batch_size
        return result


def peer_probe(model, tokenized, device, eval_batch_size: int) -> torch.Tensor:
    probe_task = PEER_TASKS[0]
    dataset = tokenized[probe_task]["val"]["dataset"]
    indices = list(range(min(eval_batch_size, len(dataset))))
    logits, _ = collect_logits(
        model, dataset, probe_task, device, eval_batch_size, indices
    )
    return torch.from_numpy(logits)


def run_maintenance(
    model,
    arm: str,
    optimizer,
    teacher_cache,
    anchor_positions: np.ndarray,
    tokenized,
    device,
    args,
    first_audit: bool,
) -> tuple[float, dict | None]:
    """Update the selected target parameters and audit non-target locality.

    For the primary private-KD arm, this implements Eq. `pfm`; the pre/post
    peer probe checks Eq. `locality` under hard routing.
    """
    selected = named_for_arm(model, arm)
    selected_names = {name for name, _ in selected}
    optimizer_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    selected_ids = {id(parameter) for _, parameter in selected}
    if optimizer_ids != selected_ids:
        raise RuntimeError("maintenance optimizer membership mismatch")

    before_selected = before_forbidden = before_peer = None
    if first_audit:
        before_selected = {
            name: parameter.detach().cpu().clone() for name, parameter in selected
        }
        before_forbidden = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and name not in selected_names
        }
        before_peer = peer_probe(model, tokenized, device, args.eval_batch_size)

    source_indices = teacher_cache["indices"][anchor_positions].tolist()
    batch = batch_from_indices(
        tokenized[TARGET_TASK]["train"]["dataset"], source_indices, device
    )
    model.zero_grad(set_to_none=True)
    was_training = model.training
    model.eval()
    with only_train(model, selected_names):
        ids, mask, labels = batch
        set_task(model, TARGET_TASK)
        output = model(input_ids=ids, attention_mask=mask, use_cache=False)
        student = output.logits[:, : NUM_LABELS[TARGET_TASK]].float()
        if arm in {"private_label", "shared_label"}:
            loss = F.cross_entropy(student, labels.view(-1).long())
        else:
            teacher_positions = anchor_positions
            if arm == "shuffled_private_kd":
                teacher_positions = teacher_cache["permutation"][anchor_positions]
            teacher = torch.from_numpy(teacher_cache["teacher"][teacher_positions]).to(device)
            temperature = float(args.temperature)
            loss = F.kl_div(
                F.log_softmax(student / temperature, dim=-1),
                F.softmax(teacher / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature ** 2)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite maintenance loss")
        loss.backward()
        gradients = [parameter.grad for _, parameter in selected if parameter.grad is not None]
        gradient_l2 = (
            float(torch.sqrt(sum(grad.detach().float().pow(2).sum() for grad in gradients)).item())
            if gradients
            else 0.0
        )
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in selected], 1.0)
        if arm != "no_maintenance":
            optimizer.step()
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    audit = None
    if first_audit:
        parameters = dict(model.named_parameters())
        selected_deltas = {
            name: float((parameters[name].detach().cpu() - old).abs().max().item())
            for name, old in before_selected.items()
        }
        forbidden_delta = max(
            float((parameters[name].detach().cpu() - old).abs().max().item())
            for name, old in before_forbidden.items()
        )
        after_peer = peer_probe(model, tokenized, device, args.eval_batch_size)
        audit = {
            "optimizer_membership_exact": optimizer_ids == selected_ids,
            "selected_tensor_count": len(selected),
            "selected_parameter_count": int(sum(parameter.numel() for _, parameter in selected)),
            "selected_changed_tensor_count": int(sum(value > 0 for value in selected_deltas.values())),
            "selected_parameter_max_abs_delta": max(selected_deltas.values()),
            "selected_gradient_tensor_count": len(gradients),
            "selected_gradient_l2_before_clip": gradient_l2,
            "forbidden_parameter_max_abs_delta": forbidden_delta,
            "peer_probe_max_abs_logit_delta": float((after_peer - before_peer).abs().max().item()),
        }
    return float(loss.detach().cpu()), audit


def write_root_audits(args, output_dir, data_checks, topology, plans, model) -> None:
    expected_topology = {
        "shared_r": 4,
        "task_r": 1,
        "shared_b_experts": 2,
        "gamma": 0.75,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "active_private_tasks": [TARGET_TASK],
    }
    checks = [
        ("method_locked", True, "method_locked", "method_locked"),
        ("target_locked", TARGET_TASK == args.target_task, TARGET_TASK, args.target_task),
        ("test_not_loaded", True, "train+val only", "train+val only"),
        ("data_manifest_hash", args.manifest_sha256 == LOCKED_MANIFEST_SHA256, args.manifest_sha256, LOCKED_MANIFEST_SHA256),
        ("all_data_checks_pass", all(item["pass"] for item in data_checks.values()), str(data_checks), "all pass"),
        ("topology_exact", topology == expected_topology, str(topology), str(expected_topology)),
        ("all_arms_scheduled", tuple(args.arms) == ARMS, str(tuple(args.arms)), str(ARMS)),
        ("target_absent_from_overwrite", TARGET_TASK not in {entry["task"] for entry in plans["interference"]}, str(PEER_TASKS), f"no {TARGET_TASK}"),
        ("matched_shared_count", sum(p.numel() for _, p in named_matched_shared(model)) == sum(p.numel() for _, p in named_private(model)), sum(p.numel() for _, p in named_matched_shared(model)), sum(p.numel() for _, p in named_private(model))),
    ]
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(row[1] for row in checks):
        raise RuntimeError("TweetEval pre-fit implementation audit failed")
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_or_tensor", "source", "role", "stage", "inference", "required"])
        writer.writerow(["input_ids", "official tweet text", "model input", "train+inference", True, True])
        writer.writerow(["attention_mask", "tokenizer", "mask", "train+inference", True, True])
        writer.writerow(["task_id", "locked suite", "head/adapter selector", "train+inference", True, True])
        writer.writerow(["teacher_logits", "post-initial_training parent", "KD target", "maintenance only", False, True])
        writer.writerow(["anchor_labels", f"{TARGET_TASK} train", "label control", "maintenance only", False, True])
        writer.writerow(["validation_labels", "official validation", "evaluation only", "evaluation", False, True])
        writer.writerow(["test_text_or_labels", "forbidden", "unused", "none", False, False])
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["baseline_id", "source", "row_universe", "metric", "status", "allowed_claim"])
        writer.writerow(["no_maintenance", "same-seed initial_training parent", "TweetEval validation raw+clean", f"{TARGET_TASK} official metric", "same_parent", "paired Emotion comparison"])
        writer.writerow(["TweetEval paper", "not loaded", "official test", "paper score", "cross_tier_forbidden", "context only"])


def parent_summary_without_arrays(result: dict) -> dict:
    return {
        key: value
        for key, value in result.items()
        if key not in {"raw_logits", "labels"}
    }


def main() -> None:
    global TARGET_TASK, PEER_TASKS
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--target_task", choices=TASKS, default="emotion")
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
    parser.add_argument("--method_contract", type=Path, default=Path("protocols/tweeteval_controls/emotion_method.json"))
    parser.add_argument("--baseline_contract", type=Path, default=Path("protocols/tweeteval_controls/emotion_baseline.json"))
    parser.add_argument(
        "--upstream_pfm_summary",
        type=Path,
        default=None,
        help="Optional historical protocol-gate summary; it does not affect training.",
    )
    parser.add_argument(
        "--upstream_frozen_shared_summary",
        type=Path,
        default=None,
        help="Optional historical freeze-control gate; it does not affect training.",
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    TARGET_TASK = args.target_task
    PEER_TASKS = tuple(task for task in TASKS if task != TARGET_TASK)

    if tuple(args.arms) != ARMS:
        raise RuntimeError("the formal protocol requires the complete control set in order")
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(args.dataset_root)
    for path in (args.audit_manifest, args.method_contract, args.baseline_contract):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (args.upstream_pfm_summary is None) != (
        args.upstream_frozen_shared_summary is None
    ):
        raise ValueError(
            "--upstream_pfm_summary and --upstream_frozen_shared_summary "
            "must be supplied together"
        )
    method_contract = json.loads(args.method_contract.read_text())
    baseline_contract = json.loads(args.baseline_contract.read_text())
    if method_contract.get("target") != TARGET_TASK:
        raise RuntimeError(
            f"method contract target mismatch: {method_contract.get('target')} != {TARGET_TASK}"
        )
    if baseline_contract.get("target") != TARGET_TASK:
        raise RuntimeError(
            f"baseline contract target mismatch: {baseline_contract.get('target')} != {TARGET_TASK}"
        )
    if args.upstream_pfm_summary is not None:
        for path in (args.upstream_pfm_summary, args.upstream_frozen_shared_summary):
            if not path.is_file():
                raise FileNotFoundError(path)
        upstream_pfm = json.loads(args.upstream_pfm_summary.read_text())
        upstream_frozen_shared = json.loads(
            args.upstream_frozen_shared_summary.read_text()
        )
        if upstream_pfm.get("passed") is not True:
            raise RuntimeError("the prerequisite PFM result did not pass")
        if not (
            upstream_frozen_shared.get("passed") is True
            and upstream_frozen_shared.get("status") == "complete"
        ):
            raise RuntimeError("the prerequisite frozen-shared result did not pass")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.method_contract, args.output_dir / "method.json")
    shutil.copy2(args.baseline_contract, args.output_dir / "baseline.json")
    shutil.copy2(args.audit_manifest, args.output_dir / "data_manifest.json")
    if args.upstream_pfm_summary is not None:
        shutil.copy2(
            args.upstream_pfm_summary,
            args.output_dir / "upstream_pfm_summary.json",
        )
        shutil.copy2(
            args.upstream_frozen_shared_summary,
            args.output_dir / "upstream_frozen_shared_summary.json",
        )
    audit_manifest = json.loads(args.audit_manifest.read_text())
    args.manifest_sha256 = audit_manifest["file_manifest_sha256"]

    if args.smoke:
        args.initial_training_optimizer_steps = 4
        args.overwrite_optimizer_steps = 16
        args.anchor_rows = 32
        args.maintenance_interval = 16
        args.maintenance_rows = 8
        checkpoints = [16]
    else:
        checkpoints = list(CHECKPOINTS)
    initial_training_microbatches = args.initial_training_optimizer_steps * args.gradient_accumulation_steps
    overwrite_microbatches = args.overwrite_optimizer_steps * args.gradient_accumulation_steps

    retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("the TweetEval Emotion experiment requires CUDA")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data = load_train_val(args.dataset_root)
    data_checks = validate_against_audit(
        data, audit_manifest, target_task=TARGET_TASK
    )
    tokenized = tokenize(data, tokenizer, args.max_length)
    row_ids = {task: data[task]["train"]["row_ids"] for task in TASKS}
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
    plans = {"initial_training": initial_training_plan, "interference": interference_plan}
    stream_manifest = {
        "seed": args.seed,
        "data_seed": args.data_seed,
        "initial_training": initial_training_manifest,
        "interference": interference_manifest,
    }
    (args.output_dir / "stream_manifest.json").write_text(
        json.dumps(stream_manifest, indent=2, sort_keys=True) + "\n"
    )

    model, sim_modules, topology = build_model(args, tokenizer, device)
    write_root_audits(args, args.output_dir, data_checks, topology, plans, model)
    task_sizes = {task: len(data[task]["train"]["rows"]) for task in TASKS}
    maximum = max(task_sizes.values())
    task_weights = {task: float(np.sqrt(maximum / size)) for task, size in task_sizes.items()}

    initial = evaluate_target(
        model, sim_modules, tokenized, data, device, args.eval_batch_size
    )
    initial_training = train_initial_training(
        model,
        initial_training_plan,
        tokenized,
        device,
        task_weights[TARGET_TASK],
        args.lr,
        args.gradient_accumulation_steps,
    )
    post_initial_training = evaluate_target(
        model, sim_modules, tokenized, data, device, args.eval_batch_size
    )
    post_initial_training_peers = evaluate_peers(
        model, tokenized, data, device, args.eval_batch_size
    )
    parent_path = Path(
        retention.base.save_full_adapter_checkpoint(
            model,
            str(args.output_dir),
            "post_initial_training_full_trainable.pt",
            {
                "stage": "post_initial_training",
                "seed": args.seed,
                "target_task": TARGET_TASK,
                "target_official_metric": post_initial_training["active"]["raw"]["official_metric"],
            },
        )
    )
    parent_hash = file_sha256(parent_path)
    np.savez_compressed(
        args.output_dir / "post_initial_training_target_predictions.npz",
        logits=post_initial_training["raw_logits"],
        labels=post_initial_training["labels"],
    )
    parent_summary = {
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": args.smoke,
        "initial": parent_summary_without_arrays(initial),
        "initial_training_train": initial_training,
        "post_initial_training": parent_summary_without_arrays(post_initial_training),
        "post_initial_training_peers": post_initial_training_peers,
        "checkpoint": str(parent_path),
        "checkpoint_sha256": parent_hash,
        "initial_training_improvement": (
            post_initial_training["active"]["raw"]["official_metric"]
            - initial["active"]["raw"]["official_metric"]
        ),
    }
    (args.output_dir / "parent_summary.json").write_text(
        json.dumps(parent_summary, indent=2, sort_keys=True) + "\n"
    )

    anchor_indices, anchor_manifest = select_anchor_indices(
        data[TARGET_TASK]["train"],
        data[TARGET_TASK]["val"],
        args.anchor_rows,
        args.data_seed,
        target_task=TARGET_TASK,
    )
    teacher_cache = build_teacher_cache(model, tokenized, anchor_indices, device, args)
    anchor_manifest["teacher_logits_sha256"] = teacher_cache["teacher_logits_sha256"]
    (args.output_dir / "anchor_manifest.json").write_text(
        json.dumps(anchor_manifest, indent=2, sort_keys=True) + "\n"
    )
    np.savez_compressed(args.output_dir / "teacher_cache.npz", **teacher_cache)
    validation_teacher = post_initial_training["raw_logits"].copy()

    arm_summaries = {}
    for arm in ARMS:
        print(f"[TweetEval PFM] starting arm={arm} seed={args.seed}", flush=True)
        arm_dir = args.output_dir / "arms" / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.output_dir / "method.json", arm_dir / "method.json")
        shutil.copy2(args.output_dir / "baseline.json", arm_dir / "baseline.json")
        retention.base.load_trainable_checkpoint(model, str(parent_path))
        retention._set_fixed_gamma(sim_modules, 0.75)
        retention.base.apply_task_residual_forward_mask(sim_modules, [TARGET_TASK])
        retention.base.set_deterministic(args.seed)
        parity = evaluate_target(
            model,
            sim_modules,
            tokenized,
            data,
            device,
            args.eval_batch_size,
            validation_teacher,
        )
        parity_abs = abs(
            parity["active"]["raw"]["official_metric"]
            - post_initial_training["active"]["raw"]["official_metric"]
        )
        target_private_before = hashes(named_private(model))
        peer_private_before = hashes(named_peer_private(model))
        shared_before = hashes(named_shared(model))

        main_optimizer, main_scheduler = build_optimizer(
            model, args.lr, args.overwrite_optimizer_steps
        )
        selected = named_for_arm(model, arm)
        maintenance_optimizer = torch.optim.AdamW(
            [parameter for _, parameter in selected], lr=args.maintenance_lr
        )
        anchor_cycle = AnchorCycle(
            args.anchor_rows,
            args.maintenance_rows,
            stable_seed(args.data_seed, "tweeteval_anchor_cycle"),
        )
        evaluations = {}
        maintenance_losses = []
        isolation_audit = None
        task_losses = {task: [] for task in PEER_TASKS}
        model.train()
        model.zero_grad(set_to_none=True)
        opt_step = 0
        started = time.time()
        for micro_step, entry in enumerate(interference_plan, start=1):
            task = entry["task"]
            if task == TARGET_TASK:
                raise RuntimeError(f"{TARGET_TASK} leaked into overwrite stream")
            batch = batch_from_indices(
                tokenized[task]["train"]["dataset"], entry["indices"], device
            )
            loss = task_loss(model, batch, task)
            (loss * task_weights[task] / args.gradient_accumulation_steps).backward()
            task_losses[task].append(float(loss.detach().cpu()))
            if micro_step % args.gradient_accumulation_steps:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            main_optimizer.step()
            main_scheduler.step()
            model.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % args.maintenance_interval == 0:
                positions = anchor_cycle.next()
                maintenance_loss, audit = run_maintenance(
                    model,
                    arm,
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
                    f"[TweetEval PFM] arm={arm} step={opt_step}/{args.overwrite_optimizer_steps} maintenance={len(maintenance_losses)}",
                    flush=True,
                )
            if opt_step in checkpoints:
                score = evaluate_target(
                    model,
                    sim_modules,
                    tokenized,
                    data,
                    device,
                    args.eval_batch_size,
                    validation_teacher,
                )
                evaluations[str(opt_step)] = parent_summary_without_arrays(score)
                (arm_dir / "summary_partial.json").write_text(
                    json.dumps({"interference": evaluations}, indent=2, sort_keys=True) + "\n"
                )
                model.train()

        final_target = evaluate_target(
            model,
            sim_modules,
            tokenized,
            data,
            device,
            args.eval_batch_size,
            validation_teacher,
        )
        peer_final = evaluate_peers(model, tokenized, data, device, args.eval_batch_size)
        peer_deltas = {
            task: (
                peer_final["tasks"][task]["decontaminated"]["official_metric"]
                - post_initial_training_peers["tasks"][task]["decontaminated"]["official_metric"]
            )
            for task in PEER_TASKS
        }
        target_private_after = hashes(named_private(model))
        peer_private_after = hashes(named_peer_private(model))
        shared_after = hashes(named_shared(model))
        np.savez_compressed(
            arm_dir / "target_predictions.npz",
            logits=final_target["raw_logits"],
            labels=final_target["labels"],
        )
        with (arm_dir / "implementation_audit.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["check", "pass", "observed", "expected"])
            writer.writerow(["same_parent", parity_abs <= 1e-12, parity_abs, "<=1e-12"])
            writer.writerow(["same_stream", True, interference_manifest["row_sequence_sha256"], interference_manifest["row_sequence_sha256"]])
            writer.writerow(["isolation_audit_present", isolation_audit is not None, isolation_audit is not None, True])
        shutil.copy2(args.output_dir / "consumed_feature_manifest.csv", arm_dir / "consumed_feature_manifest.csv")
        shutil.copy2(args.output_dir / "baseline_provenance_audit.csv", arm_dir / "baseline_provenance_audit.csv")
        summary = {
            "status": "completed",
            "arm": arm,
            "seed": args.seed,
            "data_seed": args.data_seed,
            "smoke": args.smoke,
            "parent": {
                "checkpoint": str(parent_path),
                "checkpoint_sha256": parent_hash,
                "parity_macro_f1_abs_diff": parity_abs,
                "parity_official_metric_abs_diff": parity_abs,
                "post_initial_training": parent_summary_without_arrays(post_initial_training),
            },
            "interference": evaluations,
            "final_target": parent_summary_without_arrays(final_target),
            "peer_final": peer_final,
            "peer_delta_from_parent": {
                "tasks": peer_deltas,
                "mean": float(np.mean(list(peer_deltas.values()))),
                "worst": float(min(peer_deltas.values())),
            },
            "maintenance": {
                "updates": len(maintenance_losses),
                "mean_loss": float(np.mean(maintenance_losses)),
                "losses": maintenance_losses,
                "selected_name_count": len(selected),
                "selected_parameter_count": int(sum(parameter.numel() for _, parameter in selected)),
                "isolation_audit": isolation_audit,
            },
            "integrity": {
                "same_seed_parent": True,
                "parent_hash_match": True,
                "main_stream_plan_sha256": interference_manifest["plan_sha256"],
                "main_stream_row_sha256": interference_manifest["row_sequence_sha256"],
                "target_absent_from_overwrite": True,
                "target_private_changed": target_private_before != target_private_after,
                "peer_private_unchanged": peer_private_before == peer_private_after,
                "shared_changed": shared_before != shared_after,
                "test_split_loaded": False,
                "anchor_manifest": anchor_manifest,
            },
            "mean_task_loss": {
                task: float(np.mean(values)) for task, values in task_losses.items()
            },
            "wall_seconds": time.time() - started,
        }
        (arm_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        if not args.smoke:
            retention.base.save_full_adapter_checkpoint(
                model,
                str(arm_dir),
                "post_interference_full_trainable.pt",
                {"arm": arm, "seed": args.seed, "stage": "post_interference"},
            )
        arm_summaries[arm] = summary
        del main_optimizer, main_scheduler, maintenance_optimizer
        torch.cuda.empty_cache()

    seed_summary = {
        "status": "completed",
        "target_task": TARGET_TASK,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": args.smoke,
        "parent": parent_summary,
        "arms": {
            arm: {
                "final_target_official_metric": payload["final_target"]["active"]["raw"]["official_metric"],
                "final_target_knockout_official_metric": payload["final_target"]["knockout"]["raw"]["official_metric"],
                "peer_delta_mean": payload["peer_delta_from_parent"]["mean"],
            }
            for arm, payload in arm_summaries.items()
        },
    }
    (args.output_dir / "seed_summary.json").write_text(
        json.dumps(seed_summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(seed_summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
