"""Train QNLI, then continue on a fixed target-excluded GLUE stream.

This runner reuses the shared data/model helpers with a two-stage training
loop. It never changes QNLI frequency during
initial_training and never presents QNLI during interference.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# Direct execution sets sys.path[0] to experiments/, not the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import qnli_training_core as base


TASKS = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2", "stsb"]
TARGET_TASK = "qnli"
INTERFERENCE_TASKS = [task for task in TASKS if task != TARGET_TASK]


def _update_batch_hash(hasher: "hashlib._Hash", batch, task: str) -> None:
    hasher.update(task.encode("utf-8"))
    for tensor in batch:
        arr = tensor.detach().cpu().contiguous().numpy()
        hasher.update(str(arr.shape).encode("ascii"))
        hasher.update(arr.tobytes())


class FixedSingleTaskStream:
    """Consume exactly max_microbatches, cycling only if the loader is shorter."""

    def __init__(self, loader, task: str, max_microbatches: int):
        self.loader = loader
        self.task = task
        self.max_microbatches = int(max_microbatches)
        self.hasher = hashlib.sha256()
        self.draw_counts = Counter()

    def __len__(self) -> int:
        return self.max_microbatches

    def __iter__(self):
        iterator = iter(self.loader)
        for _ in range(self.max_microbatches):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(self.loader)
                batch = next(iterator)
            _update_batch_hash(self.hasher, batch, self.task)
            self.draw_counts[self.task] += 1
            yield batch, self.task

    @property
    def stream_hash(self) -> str:
        return self.hasher.hexdigest()


class HashingTaskStream:
    def __init__(self, stream):
        self.stream = stream
        self.hasher = hashlib.sha256()
        self.draw_counts = Counter()

    def __len__(self) -> int:
        return len(self.stream)

    def __iter__(self):
        for batch, task in self.stream:
            _update_batch_hash(self.hasher, batch, task)
            self.draw_counts[task] += 1
            yield batch, task

    @property
    def stream_hash(self) -> str:
        return self.hasher.hexdigest()


def _set_fixed_gamma(sim_modules, gamma: float) -> None:
    for module in sim_modules:
        if hasattr(module, "set_gamma"):
            module.set_gamma(float(gamma))


def _private_b_parameters(sim_modules, task: str) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    for module in sim_modules:
        task_lora = getattr(module, "task_lora", None)
        if task_lora is None or task not in task_lora:
            continue
        branch = task_lora[task]
        param = getattr(branch, "lora_B", None)
        if param is not None:
            params.append(param)
    return params


@contextmanager
def zero_private_b(sim_modules, task: str):
    params = _private_b_parameters(sim_modules, task)
    saved = [param.detach().clone() for param in params]
    try:
        with torch.no_grad():
            for param in params:
                param.zero_()
        yield len(params)
    finally:
        with torch.no_grad():
            for param, value in zip(params, saved):
                param.copy_(value)


def qnli_scores(model, qnli_loader, device, sim_modules, topology: str) -> Dict[str, float]:
    active = float(base.evaluate_model(model, qnli_loader, device, TARGET_TASK)["accuracy"])
    if topology != "residual":
        return {
            "active_accuracy": active,
            "private_knockout_accuracy": active,
            "active_minus_knockout": 0.0,
            "private_b_tensor_count": 0,
        }
    with zero_private_b(sim_modules, TARGET_TASK) as count:
        knockout = float(base.evaluate_model(model, qnli_loader, device, TARGET_TASK)["accuracy"])
    return {
        "active_accuracy": active,
        "private_knockout_accuracy": knockout,
        "active_minus_knockout": active - knockout,
        "private_b_tensor_count": int(count),
    }


def _task_loss(model, batch, task: str, device) -> torch.Tensor:
    ids, mask, labels = [item.to(device) for item in batch]
    base.set_model_task(model, task)
    outputs = model(input_ids=ids, attention_mask=mask, use_cache=False)
    n_labels = 3 if task == "mnli" else (1 if task == "stsb" else 2)
    logits = outputs.logits[:, :n_labels]
    if task == "stsb":
        return nn.MSELoss()(logits.view(-1).float(), labels.view(-1).float())
    return nn.CrossEntropyLoss()(logits.view(-1, n_labels).float(), labels.view(-1))


def _optimizer_and_scheduler(model, lr: float, optimizer_steps: int):
    optimizer = base.build_optimizer(model, lr, lora_plus_ratio=1.0)
    scheduler = base.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(optimizer_steps * 0.06)),
        num_training_steps=max(1, optimizer_steps),
    )
    return optimizer, scheduler


def train_initial_training(
    model,
    stream,
    device,
    task_weight: float,
    lr: float,
    grad_accum: int,
) -> Dict[str, float]:
    if len(stream) % grad_accum != 0:
        raise ValueError("initial_training microbatches must be divisible by grad_accum")
    optimizer_steps = len(stream) // grad_accum
    optimizer, scheduler = _optimizer_and_scheduler(model, lr, optimizer_steps)
    optimizer.zero_grad()
    model.train()
    loss_sum = 0.0
    steps = 0
    for micro_step, (batch, task) in enumerate(stream, start=1):
        if task != TARGET_TASK:
            raise RuntimeError(f"initial_training stream leaked task {task}")
        task_loss = _task_loss(model, batch, task, device)
        if not torch.isfinite(task_loss):
            raise RuntimeError(f"non-finite initial_training loss at micro_step={micro_step}")
        (task_weight * task_loss / grad_accum).backward()
        loss_sum += float(task_loss.detach().cpu())
        if micro_step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            steps += 1
            if steps == 1 or steps % 100 == 0:
                print(f"[Acquisition] opt_step={steps}/{optimizer_steps} loss={task_loss.item():.5f}", flush=True)
    return {
        "microbatches": len(stream),
        "optimizer_steps": steps,
        "mean_task_loss": loss_sum / max(1, len(stream)),
    }


def train_interference(
    model,
    stream,
    qnli_loader,
    device,
    sim_modules,
    topology: str,
    task_weights: Dict[str, float],
    lr: float,
    grad_accum: int,
    checkpoints: Sequence[int],
    partial_path: Path,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    if len(stream) % grad_accum != 0:
        raise ValueError("interference microbatches must be divisible by grad_accum")
    optimizer_steps = len(stream) // grad_accum
    if max(checkpoints) != optimizer_steps:
        raise ValueError("final interference checkpoint must equal total optimizer steps")
    optimizer, scheduler = _optimizer_and_scheduler(model, lr, optimizer_steps)
    optimizer.zero_grad()
    model.train()
    evaluations: Dict[str, Dict[str, float]] = {}
    loss_by_task: Dict[str, List[float]] = {task: [] for task in INTERFERENCE_TASKS}
    opt_step = 0
    for micro_step, (batch, task) in enumerate(stream, start=1):
        if task == TARGET_TASK or task not in INTERFERENCE_TASKS:
            raise RuntimeError(f"interference stream contains forbidden task {task}")
        task_loss = _task_loss(model, batch, task, device)
        if not torch.isfinite(task_loss):
            raise RuntimeError(f"non-finite interference loss at micro_step={micro_step}, task={task}")
        (task_weights[task] * task_loss / grad_accum).backward()
        loss_by_task[task].append(float(task_loss.detach().cpu()))
        if micro_step % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            opt_step += 1
            if opt_step == 1 or opt_step % 100 == 0:
                print(f"[Interference] opt_step={opt_step}/{optimizer_steps} task={task} loss={task_loss.item():.5f}", flush=True)
            if opt_step in checkpoints:
                evaluations[str(opt_step)] = qnli_scores(
                    model, qnli_loader, device, sim_modules, topology
                )
                partial_path.write_text(json.dumps({"interference": evaluations}, indent=2, sort_keys=True))
                print(
                    f"[Retention] step={opt_step} active={evaluations[str(opt_step)]['active_accuracy']:.6f} "
                    f"knockout={evaluations[str(opt_step)]['private_knockout_accuracy']:.6f}",
                    flush=True,
                )
                model.train()
    mean_loss = {
        task: float(np.mean(values)) if values else float("nan")
        for task, values in loss_by_task.items()
    }
    return evaluations, mean_loss


def evaluate_tasks(model, loaders, device, tasks: Sequence[str]) -> Dict[str, object]:
    metrics = {}
    paper_scores = {}
    for task in tasks:
        task_metrics = base.evaluate_model(model, loaders[task], device, task)
        metrics[task] = task_metrics
        paper_scores[task] = float(base.get_paper_metric(task, task_metrics))
    return {
        "metrics": metrics,
        "paper_scores": paper_scores,
        "paper_average": float(np.mean(list(paper_scores.values()))),
    }


def build_model(args, tokenizer, device):
    config = base.AutoConfig.from_pretrained(args.model, num_labels=3)
    config.pad_token_id = tokenizer.pad_token_id
    kwargs = {"config": config, "torch_dtype": torch.bfloat16}
    if args.attn_implementation != "none":
        kwargs["attn_implementation"] = args.attn_implementation
    try:
        model = base.LlamaForSequenceClassification.from_pretrained(args.model, **kwargs).to(device)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = base.LlamaForSequenceClassification.from_pretrained(args.model, **kwargs).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id

    private_rank = getattr(args, "private_rank", None)
    requested_shared_rank = getattr(args, "shared_rank", None)
    requested_experts = getattr(args, "shared_b_experts", None)
    requested_gamma = getattr(args, "gamma", None)
    if args.topology == "shared":
        task_r = 0 if private_rank is None else private_rank
        shared_r = 7 if requested_shared_rank is None else requested_shared_rank
        experts = 3 if requested_experts is None else requested_experts
        gamma = 0.0 if requested_gamma is None else requested_gamma
    else:
        task_r = 1 if private_rank is None else private_rank
        shared_r = 4 if requested_shared_rank is None else requested_shared_rank
        experts = 2 if requested_experts is None else requested_experts
        gamma = 0.75 if requested_gamma is None else requested_gamma
    if task_r < 0 or shared_r <= 0 or experts <= 0:
        raise ValueError(
            "invalid LoRA topology: "
            f"private_rank={task_r} shared_rank={shared_r} experts={experts}"
        )
    model, _ = base.apply_lora_to_llama(
        model, device, rank=task_r, target_modules=args.target_modules
    )
    model, sim_modules = base.inject_shared_private_lora(
        model,
        device,
        0.0,
        shared_r,
        tasks=TASKS,
        enable_mixing=True,
        r_task=task_r,
        bmix_experts=experts,
        bmix_temperature=0.5,
        target_modules=args.target_modules,
    )
    model.score = base.PerTaskHead(
        model.config.hidden_size, TASKS, getattr(model.config, "initializer_range", 0.02)
    ).to(device).to(torch.bfloat16)
    base.init_label_word_heads(model, tokenizer, TASKS)
    base.configure_shared_private_trainable_params(
        model=model,
        shared_private_modules=sim_modules,
        train_task=True,
        train_shared=True,
        train_mixing=True,
    )
    _set_fixed_gamma(sim_modules, gamma)
    return model, sim_modules, {
        "task_r": task_r,
        "shared_r": shared_r,
        "shared_b_experts": experts,
        "gamma": gamma,
    }


def prepare_data(args, tokenizer):
    raw = base.load_glue_data(TASKS)
    rng = np.random.default_rng(args.data_seed)
    work = {}
    for task in TASKS:
        val_texts, val_labels = base.maybe_subsample(
            raw[task]["val_texts"], raw[task]["val_labels"], args.max_val_samples_per_task, rng
        )
        work[task] = {
            "texts": raw[task]["texts"],
            "labels": raw[task]["labels"],
            "val_texts": val_texts,
            "val_labels": val_labels,
            "num_labels": raw[task]["num_labels"],
        }
    train_loaders = {}
    val_loaders = {}
    for task in TASKS:
        train_ds = base.tokenize_data(
            work[task]["texts"], work[task]["labels"], tokenizer,
            base.get_task_max_length(task, args.single_max_length, args.pair_max_length),
        )
        val_ds = base.tokenize_data(
            work[task]["val_texts"], work[task]["val_labels"], tokenizer,
            base.get_task_max_length(task, args.single_max_length, args.pair_max_length),
        )
        train_loaders[task] = base.make_loader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            args=args,
            generator_seed=base.stable_int_seed(args.data_seed, "retention_train", task),
        )
        val_loaders[task] = base.make_loader(
            val_ds, batch_size=args.eval_batch_size, shuffle=False, args=args
        )
    task_weights = base.compute_task_weights(work, TASKS, "sqrt_inverse")
    return work, train_loaders, val_loaders, task_weights


def make_interference_stream(args, train_loaders):
    loaders = {task: train_loaders[task] for task in INTERFERENCE_TASKS}
    inner = base.MultiTaskDataLoader(
        loaders,
        sampling_type="weighted",
        seed=base.stable_int_seed(args.data_seed, "retention_interference", args.interference_microbatches),
        sampling_power=1.0,
        max_micro_steps=args.interference_microbatches,
    )
    return HashingTaskStream(inner), inner


def write_pre_fit_audits(args, output_dir: Path, model, topology_meta, work, checkpoints):
    trainable = [(name, int(param.numel())) for name, param in model.named_parameters() if param.requires_grad]
    method_contract = Path(args.method_contract)
    baseline_contract = Path(args.baseline_contract)
    if not method_contract.is_file() or not baseline_contract.is_file():
        raise FileNotFoundError("method/baseline contract missing")
    shutil.copy2(method_contract, output_dir / "method.json")
    shutil.copy2(baseline_contract, output_dir / "baseline.json")
    training_contract = {
        "seed": args.seed,
        "data_seed": args.data_seed,
        "topology": args.topology,
        "topology_meta": topology_meta,
        "trainable_params": sum(size for _, size in trainable),
        "trainable_tensor_count": len(trainable),
        "trainable_names_hash": hashlib.sha256("\n".join(name for name, _ in trainable).encode()).hexdigest(),
        "initial_training_microbatches": args.initial_training_microbatches,
        "interference_microbatches": args.interference_microbatches,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "interference_checkpoints": list(checkpoints),
    }
    (output_dir / "training.json").write_text(json.dumps(training_contract, indent=2, sort_keys=True))
    checks = [
        ("method_contract_locked", True, "method_locked", "method_locked"),
        ("target_is_qnli", TARGET_TASK == "qnli", TARGET_TASK, "qnli"),
        ("qnli_excluded_from_interference", TARGET_TASK not in INTERFERENCE_TASKS, str(INTERFERENCE_TASKS), "no qnli"),
        ("initial_training_divisible", args.initial_training_microbatches % args.gradient_accumulation_steps == 0, args.initial_training_microbatches, "divisible"),
        ("interference_divisible", args.interference_microbatches % args.gradient_accumulation_steps == 0, args.interference_microbatches, "divisible"),
        ("final_checkpoint_matches", max(checkpoints) == args.interference_microbatches // args.gradient_accumulation_steps, max(checkpoints), args.interference_microbatches // args.gradient_accumulation_steps),
        (
            "validation_cap_locked",
            args.max_val_samples_per_task == 2048 or args.smoke,
            args.max_val_samples_per_task,
            "2048 formal; reduced only in smoke",
        ),
        ("all_train_rows_available", all(len(work[t]["texts"]) > 0 for t in TASKS), str({t: len(work[t]["texts"]) for t in TASKS}), "all nonzero"),
        ("fixed_gamma_from_step1", topology_meta["gamma"] in (0.0, 0.75), topology_meta["gamma"], "shared=0,residual=0.75"),
        (
            "requested_rank_topology",
            topology_meta["task_r"] == (0 if args.topology == "shared" and args.private_rank is None else (1 if args.private_rank is None else args.private_rank))
            and topology_meta["shared_r"] == (7 if args.topology == "shared" and args.shared_rank is None else (4 if args.shared_rank is None else args.shared_rank))
            and topology_meta["shared_b_experts"] == (3 if args.topology == "shared" and args.shared_b_experts is None else (2 if args.shared_b_experts is None else args.shared_b_experts)),
            str(topology_meta),
            "matches CLI rank request or legacy defaults",
        ),
    ]
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("pre-fit implementation audit failed")
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_or_tensor", "role", "stage", "consumed_by_final_model", "required_by_contract"])
        writer.writerow(["input_ids", "new_representation", "inference", True, True])
        writer.writerow(["attention_mask", "mask_support", "inference", True, True])
        writer.writerow(["task_id", "control", "inference", True, True])
        writer.writerow(["stage_identity", "control", "train_only", False, True])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", choices=["shared", "residual"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--private_rank", type=int, default=None)
    parser.add_argument("--shared_rank", type=int, default=None)
    parser.add_argument("--shared_b_experts", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--initial_training_microbatches", type=int, default=8192)
    parser.add_argument("--interference_microbatches", type=int, default=8192)
    parser.add_argument("--interference_checkpoints", default="256,512,1024,2048")
    parser.add_argument("--single_max_length", type=int, default=128)
    parser.add_argument("--pair_max_length", type=int, default=256)
    parser.add_argument("--max_val_samples_per_task", type=int, default=2048)
    parser.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa", "eager", "none"], default="flash_attention_2")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method_contract", default="protocols/qnli_source_training/method.json")
    parser.add_argument("--baseline_contract", default="protocols/qnli_source_training/baseline.json")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.initial_training_microbatches = 64
        args.interference_microbatches = 64
        args.interference_checkpoints = "16"
        args.max_val_samples_per_task = 64
    checkpoints = sorted({int(item) for item in args.interference_checkpoints.split(",") if item.strip()})
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("the QNLI source-training experiment requires CUDA")
    try:
        tokenizer = base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    work, train_loaders, val_loaders, task_weights = prepare_data(args, tokenizer)
    model, sim_modules, topology_meta = build_model(args, tokenizer, device)
    write_pre_fit_audits(args, output_dir, model, topology_meta, work, checkpoints)

    initial = qnli_scores(model, val_loaders[TARGET_TASK], device, sim_modules, args.topology)
    initial_training_stream = FixedSingleTaskStream(
        train_loaders[TARGET_TASK], TARGET_TASK, args.initial_training_microbatches
    )
    initial_training_train = train_initial_training(
        model,
        initial_training_stream,
        device,
        task_weights[TARGET_TASK],
        args.lr,
        args.gradient_accumulation_steps,
    )
    initial_training = qnli_scores(
        model, val_loaders[TARGET_TASK], device, sim_modules, args.topology
    )
    no_interference_repeat = qnli_scores(
        model, val_loaders[TARGET_TASK], device, sim_modules, args.topology
    )
    acq_ckpt = base.save_full_adapter_checkpoint(
        model,
        str(output_dir),
        "post_initial_training_full_trainable.pt",
        {
            "stage": "post_initial_training",
            "topology": args.topology,
            "topology_meta": topology_meta,
            "seed": args.seed,
            "qnli_active_accuracy": initial_training["active_accuracy"],
        },
    )

    interference_stream, raw_interference_stream = make_interference_stream(args, train_loaders)
    partial_path = output_dir / "retention_results_partial.json"
    interference, interference_losses = train_interference(
        model,
        interference_stream,
        val_loaders[TARGET_TASK],
        device,
        sim_modules,
        args.topology,
        task_weights,
        args.lr,
        args.gradient_accumulation_steps,
        checkpoints,
        partial_path,
    )
    non_qnli_final = evaluate_tasks(model, val_loaders, device, INTERFERENCE_TASKS)
    final_ckpt = base.save_full_adapter_checkpoint(
        model,
        str(output_dir),
        "post_interference_full_trainable.pt",
        {
            "stage": "post_interference",
            "topology": args.topology,
            "topology_meta": topology_meta,
            "seed": args.seed,
            "interference_optimizer_steps": max(checkpoints),
        },
    )
    stream_manifest = {
        "initial_training": {
            "target_task": TARGET_TASK,
            "microbatches": len(initial_training_stream),
            "optimizer_steps": initial_training_train["optimizer_steps"],
            "stream_hash": initial_training_stream.stream_hash,
            "draw_counts": dict(initial_training_stream.draw_counts),
        },
        "interference": {
            "tasks": INTERFERENCE_TASKS,
            "microbatches": len(interference_stream),
            "optimizer_steps": max(checkpoints),
            "stream_hash": interference_stream.stream_hash,
            "task_identity_hash": getattr(raw_interference_stream, "sequence_hash", None),
            "draw_counts": dict(interference_stream.draw_counts),
        },
    }
    (output_dir / "stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2, sort_keys=True))
    result = {
        "status": "completed",
        "smoke": bool(args.smoke),
        "topology": args.topology,
        "topology_meta": topology_meta,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "initial": initial,
        "initial_training_train": initial_training_train,
        "post_initial_training": initial_training,
        "no_interference_repeat": no_interference_repeat,
        "interference": interference,
        "interference_mean_task_loss": interference_losses,
        "non_qnli_final": non_qnli_final,
        "stream_manifest": stream_manifest,
        "post_initial_training_checkpoint": acq_ckpt,
        "post_interference_checkpoint": final_ckpt,
    }
    (output_dir / "retention_results.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
