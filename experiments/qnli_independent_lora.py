#!/usr/bin/env python3
"""Frozen independent-task LoRA control for the QNLI retention protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_source_training as retention  # noqa: E402
from pfm.independent_task_lora import (  # noqa: E402
    IndependentTaskLoRALinear,
    configure_independent_trainable,
    inject_independent_task_lora,
    named_task_parameters,
    parameter_accounting,
)


ARMS = ("total_param_matched", "active_rank_matched")
PFM_TRAINABLE_PARAMETERS = 14_764_032
TOTAL_PARAM_RANK_MAP = {
    "cola": 2,
    "mnli": 1,
    "mrpc": 2,
    "qnli": 2,
    "qqp": 1,
    "rte": 2,
    "sst2": 2,
    "stsb": 2,
}
ACTIVE_RANK_MAP = {task: 5 for task in retention.TASKS}


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def tensor_sha256(named: Sequence[Tuple[str, torch.nn.Parameter]]) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(named, key=lambda pair: pair[0]):
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def independent_state(model) -> Dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def save_independent_checkpoint(model, output_dir: Path, name: str, meta: Mapping[str, object]) -> str:
    state = independent_state(model)
    path = output_dir / name
    torch.save(state, path)
    manifest = {
        **dict(meta),
        "checkpoint": str(path),
        "tensor_count": len(state),
        "parameter_count": int(sum(tensor.numel() for tensor in state.values())),
        "names_sha256": hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest(),
    }
    (output_dir / f"{path.stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    return str(path)


def rank_map_for_arm(arm: str) -> Dict[str, int]:
    if arm == "total_param_matched":
        return dict(TOTAL_PARAM_RANK_MAP)
    if arm == "active_rank_matched":
        return dict(ACTIVE_RANK_MAP)
    raise KeyError(arm)


def restore_reference_peer_heads(model, reference: Mapping[str, object]) -> Dict[str, object]:
    checkpoint = Path(str(reference["post_initial_training_checkpoint"]))
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_params = dict(model.named_parameters())
    restored = []
    for task in retention.INTERFERENCE_TASKS:
        key = f"score.heads.{task}.weight"
        if key not in state or key not in model_params:
            raise RuntimeError(f"peer-head parity tensor missing: {key}")
        source = state[key]
        target = model_params[key]
        if tuple(source.shape) != tuple(target.shape):
            raise RuntimeError(f"peer-head parity shape mismatch: {key}")
        with torch.no_grad():
            target.copy_(source.to(device=target.device, dtype=target.dtype))
        restored.append(key)
    return {
        "source_checkpoint": str(checkpoint),
        "restored_tensor_count": len(restored),
        "restored_names_sha256": hashlib.sha256("\n".join(restored).encode()).hexdigest(),
    }


def build_model(args, tokenizer, device, reference):
    config = retention.base.AutoConfig.from_pretrained(args.model, num_labels=3)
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

    ranks = rank_map_for_arm(args.arm)
    model, wrappers = inject_independent_task_lora(
        model,
        ranks,
        target_modules=args.target_modules,
        effective_scaling=args.effective_scaling,
        dropout=args.lora_dropout,
    )
    model.score = retention.base.PerTaskHead(
        model.config.hidden_size,
        retention.TASKS,
        getattr(model.config, "initializer_range", 0.02),
    ).to(device).to(torch.bfloat16)
    retention.base.init_label_word_heads(model, tokenizer, retention.TASKS)
    peer_head_parity = restore_reference_peer_heads(model, reference)
    configure_independent_trainable(model)
    return model, wrappers, ranks, peer_head_parity


def target_scores(model, loader, device) -> Dict[str, float]:
    metrics = retention.base.evaluate_model(
        model, loader, device, retention.TARGET_TASK
    )
    return {"active_accuracy": float(metrics["accuracy"])}


def max_forbidden_grad(named: Sequence[Tuple[str, torch.nn.Parameter]]) -> float:
    value = 0.0
    for _, parameter in named:
        if parameter.grad is not None:
            value = max(value, float(parameter.grad.detach().abs().max().cpu()))
    return value


def train_stage(
    *,
    model,
    stream,
    stage: str,
    task_weights: Mapping[str, float],
    device,
    args,
    qnli_loader=None,
    checkpoints: Sequence[int] = (),
    partial_path: Path | None = None,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, float]]]:
    if len(stream) % args.gradient_accumulation_steps:
        raise ValueError(f"{stage} stream is not divisible by accumulation")
    optimizer_steps = len(stream) // args.gradient_accumulation_steps
    optimizer, scheduler = retention._optimizer_and_scheduler(
        model, args.lr, optimizer_steps
    )
    trainable_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if trainable_ids != optimizer_ids:
        raise RuntimeError("independent optimizer membership mismatch")

    target_named = named_task_parameters(model, retention.TARGET_TASK)
    if not target_named:
        raise RuntimeError("QNLI independent branch is missing")
    losses: Dict[str, List[float]] = {}
    evaluations: Dict[str, Dict[str, float]] = {}
    forbidden_grad = 0.0
    main_rows = 0
    main_tokens = 0
    iterator = iter(stream)
    model.train()
    for step in range(1, optimizer_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.gradient_accumulation_steps):
            batch, task = next(iterator)
            if stage == "initial_training" and task != retention.TARGET_TASK:
                raise RuntimeError(f"initial_training task leak: {task}")
            if stage == "overwrite" and task not in retention.INTERFERENCE_TASKS:
                raise RuntimeError(f"overwrite task leak: {task}")
            loss = retention._task_loss(model, batch, task, device)
            weighted = float(task_weights[task]) * loss
            (weighted / args.gradient_accumulation_steps).backward()
            losses.setdefault(task, []).append(float(loss.detach().cpu()))
            main_rows += int(batch[0].shape[0])
            main_tokens += int(batch[1].sum().item())
        if stage == "overwrite":
            forbidden_grad = max(forbidden_grad, max_forbidden_grad(target_named))
            if forbidden_grad != 0.0:
                raise RuntimeError(f"QNLI branch received overwrite gradient: {forbidden_grad}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print(f"[Independent] arm={args.arm} stage={stage} step={step}/{optimizer_steps}", flush=True)
        if stage == "overwrite" and step in checkpoints:
            evaluations[str(step)] = target_scores(model, qnli_loader, device)
            if partial_path is not None:
                partial_path.write_text(json.dumps({"interference": evaluations}, indent=2, sort_keys=True))
            model.train()
    return {
        "stage": stage,
        "optimizer_steps": optimizer_steps,
        "main_rows": main_rows,
        "main_tokens": main_tokens,
        "optimizer_membership_exact": trainable_ids == optimizer_ids,
        "forbidden_qnli_grad_max_abs": forbidden_grad,
        "mean_task_loss": {
            task: float(np.mean(values)) for task, values in losses.items()
        },
    }, evaluations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--reference_source_dir", required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--effective_scaling", type=float, default=12.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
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
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method_contract", default="protocols/independent_lora/method.json")
    parser.add_argument("--baseline_contract", default="protocols/independent_lora/baseline.json")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for contract in (Path(args.method_contract), Path(args.baseline_contract)):
        if not contract.is_file():
            raise FileNotFoundError(contract)
        shutil.copy2(contract, output_dir / contract.name)

    reference_dir = Path(args.reference_source_dir)
    reference = json.loads((reference_dir / "retention_results.json").read_text())
    if int(reference["seed"]) != args.seed:
        raise RuntimeError("same-seed reference violation")
    if args.seed not in (42, 43) or args.data_seed != 42:
        raise RuntimeError("the formal protocol uses model seeds 42/43 and data seed 42")

    checkpoints = sorted({int(value) for value in args.interference_checkpoints.split(",") if value})
    if args.smoke:
        args.initial_training_microbatches = 16
        args.interference_microbatches = 16
        args.max_val_samples_per_task = 64
        checkpoints = [4]
        args.save_checkpoint = False
    if max(checkpoints) != args.interference_microbatches // args.gradient_accumulation_steps:
        raise RuntimeError("overwrite checkpoint contract mismatch")

    retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("the Independent LoRA experiment requires CUDA")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    work, train_loaders, val_loaders, task_weights = retention.prepare_data(args, tokenizer)
    two_largest = sorted(retention.TASKS, key=lambda task: len(work[task]["texts"]), reverse=True)[:2]
    if args.arm == "total_param_matched" and two_largest != ["mnli", "qqp"]:
        raise RuntimeError(f"train-size rank-map provenance changed: {two_largest}")
    model, wrappers, ranks, peer_head_parity = build_model(args, tokenizer, device, reference)
    accounting = parameter_accounting(model, retention.TASKS)
    trainable_count = int(accounting["trainable_total"])
    budget_ratio = trainable_count / PFM_TRAINABLE_PARAMETERS
    initial = target_scores(model, val_loaders[retention.TARGET_TASK], device)
    reference_initial = float(reference["initial"]["active_accuracy"])
    initial_diff = abs(initial["active_accuracy"] - reference_initial)

    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    allowed_names = all(
        ".task_A." in name or ".task_B." in name or "score.heads." in name
        for name in trainable_names
    )
    static_checks = [
        ("arm_valid", args.arm in ARMS, args.arm, str(ARMS)),
        ("wrapper_count_qkvo_32_layers", len(wrappers) == 128, len(wrappers), 128),
        ("rank_map_exact", ranks == rank_map_for_arm(args.arm), str(ranks), str(rank_map_for_arm(args.arm))),
        ("effective_scaling_matches_pfm_private", args.effective_scaling == 12.0, args.effective_scaling, 12.0),
        ("only_independent_and_heads_trainable", allowed_names, len(trainable_names), "task_A/task_B/task heads only"),
        ("initial_qnli_parity", args.smoke or initial_diff <= 1e-12, initial_diff, "<=1e-12"),
        ("total_budget_near_exact", args.arm != "total_param_matched" or abs(budget_ratio - 1.0) <= 0.002, budget_ratio, "within 0.2%"),
        ("active_rank_upper_exact", args.arm != "active_rank_matched" or all(rank == 5 for rank in ranks.values()), str(ranks), "all rank5"),
    ]
    if not all(bool(row[1]) for row in static_checks):
        write_csv(output_dir / "implementation_audit.csv", ["check", "pass", "observed", "expected"], static_checks)
        raise RuntimeError("independent LoRA static audit failed")

    torch.cuda.reset_peak_memory_stats(device)
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    cuda_start.record()
    wall_start = time.perf_counter()

    initial_training_stream = retention.FixedSingleTaskStream(
        train_loaders[retention.TARGET_TASK], retention.TARGET_TASK, args.initial_training_microbatches
    )
    initial_training_stats, _ = train_stage(
        model=model,
        stream=initial_training_stream,
        stage="initial_training",
        task_weights=task_weights,
        device=device,
        args=args,
    )
    post_initial_training = target_scores(model, val_loaders[retention.TARGET_TASK], device)
    qnli_named = named_task_parameters(model, retention.TARGET_TASK)
    qnli_hash_after_initial_training = tensor_sha256(qnli_named)
    post_initial_training_checkpoint = None
    if args.save_checkpoint:
        post_initial_training_checkpoint = save_independent_checkpoint(
            model, output_dir, "post_initial_training_independent.pt",
            {"seed": args.seed, "arm": args.arm, "stage": "post_initial_training"},
        )

    overwrite_stream, raw_overwrite = retention.make_interference_stream(args, train_loaders)
    overwrite_stats, evaluations = train_stage(
        model=model,
        stream=overwrite_stream,
        stage="overwrite",
        task_weights=task_weights,
        device=device,
        args=args,
        qnli_loader=val_loaders[retention.TARGET_TASK],
        checkpoints=checkpoints,
        partial_path=output_dir / "results_partial.json",
    )
    qnli_hash_after_overwrite = tensor_sha256(qnli_named)
    peer_final = retention.evaluate_tasks(model, val_loaders, device, retention.INTERFERENCE_TASKS)
    cuda_end.record()
    torch.cuda.synchronize(device)
    wall_seconds = float(time.perf_counter() - wall_start)
    cuda_milliseconds = float(cuda_start.elapsed_time(cuda_end))
    post_overwrite_checkpoint = None
    if args.save_checkpoint:
        post_overwrite_checkpoint = save_independent_checkpoint(
            model, output_dir, "post_overwrite_independent.pt",
            {"seed": args.seed, "arm": args.arm, "stage": "post_overwrite"},
        )

    stream_manifest = {
        "initial_training": {
            "stream_hash": initial_training_stream.stream_hash,
            "expected_stream_hash": reference["stream_manifest"]["initial_training"]["stream_hash"],
            "hash_match": bool(args.smoke or initial_training_stream.stream_hash == reference["stream_manifest"]["initial_training"]["stream_hash"]),
            "draw_counts": dict(initial_training_stream.draw_counts),
        },
        "overwrite": {
            "stream_hash": overwrite_stream.stream_hash,
            "expected_stream_hash": reference["stream_manifest"]["interference"]["stream_hash"],
            "hash_match": bool(args.smoke or overwrite_stream.stream_hash == reference["stream_manifest"]["interference"]["stream_hash"]),
            "task_identity_hash": getattr(raw_overwrite, "sequence_hash", None),
            "draw_counts": dict(overwrite_stream.draw_counts),
        },
    }
    target_frozen = qnli_hash_after_initial_training == qnli_hash_after_overwrite
    endpoint = evaluations[str(max(checkpoints))]["active_accuracy"]
    functional_frozen = abs(endpoint - post_initial_training["active_accuracy"]) <= 1e-12
    dynamic_checks = [
        ("initial_training_stream_match", stream_manifest["initial_training"]["hash_match"], initial_training_stream.stream_hash, stream_manifest["initial_training"]["expected_stream_hash"]),
        ("overwrite_stream_match", stream_manifest["overwrite"]["hash_match"], overwrite_stream.stream_hash, stream_manifest["overwrite"]["expected_stream_hash"]),
        ("initial_training_optimizer_membership", initial_training_stats["optimizer_membership_exact"], initial_training_stats["optimizer_membership_exact"], True),
        ("overwrite_optimizer_membership", overwrite_stats["optimizer_membership_exact"], overwrite_stats["optimizer_membership_exact"], True),
        ("qnli_forbidden_gradient_zero", overwrite_stats["forbidden_qnli_grad_max_abs"] == 0.0, overwrite_stats["forbidden_qnli_grad_max_abs"], 0.0),
        ("qnli_adapter_and_head_bitwise_frozen", target_frozen, qnli_hash_after_overwrite, qnli_hash_after_initial_training),
        ("qnli_function_exactly_frozen", functional_frozen, endpoint, post_initial_training["active_accuracy"]),
    ]
    checks = static_checks + dynamic_checks
    write_csv(output_dir / "implementation_audit.csv", ["check", "pass", "observed", "expected"], checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("independent LoRA post-run audit failed")

    write_csv(
        output_dir / "consumed_feature_manifest.csv",
        ["feature_or_tensor", "source", "role", "stage", "consumed_by_deployed_model"],
        [
            ("input_ids", "locked stream", "task input", "train+inference", True),
            ("attention_mask", "locked stream", "mask", "train+inference", True),
            ("task_id", "locked task boundary", "hard adapter/head routing", "train+inference", True),
            ("task_A/task_B", "independent adapter", "task-private function", "train+inference", True),
        ],
    )
    write_csv(
        output_dir / "baseline_provenance_audit.csv",
        ["baseline_id", "source_artifact", "row_universe", "provenance_status", "allowed_claim"],
        [
            (args.arm, str(output_dir / "summary.json"), "QNLI initial_training followed by seven-peer training", "fixed_subset_recomputed", "same-protocol Independent LoRA comparison only"),
            ("stream_reference", str(reference_dir / "retention_results.json"), "same seed/data stream", "locked_reproduced", "initialization and stream parity"),
        ],
    )
    (output_dir / "stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2, sort_keys=True))
    (output_dir / "training.json").write_text(json.dumps({
        "arm": args.arm,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "rank_map": ranks,
        "rank_map_rule": "two largest train tasks rank1 and six remaining tasks rank2" if args.arm == "total_param_matched" else "all tasks rank5",
        "effective_scaling": args.effective_scaling,
        "parameter_accounting": accounting,
        "pfm_trainable_reference": PFM_TRAINABLE_PARAMETERS,
        "total_parameter_ratio_vs_pfm": budget_ratio,
        "peer_head_parity": peer_head_parity,
        "initial_training_optimizer_steps": initial_training_stats["optimizer_steps"],
        "overwrite_optimizer_steps": overwrite_stats["optimizer_steps"],
    }, indent=2, sort_keys=True))

    result = {
        "status": "completed",
        "arm": args.arm,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": bool(args.smoke),
        "initial": initial,
        "post_initial_training": post_initial_training,
        "interference": evaluations,
        "non_qnli_final": peer_final,
        "stage_stats": {"initial_training": initial_training_stats, "overwrite": overwrite_stats},
        "resource_accounting": {
            "trainable_parameter_count": trainable_count,
            "total_parameter_ratio_vs_pfm": budget_ratio,
            "deployment_adapter_parameter_count": trainable_count,
            "active_task_parameter_count": accounting["per_task_trainable"],
            "replay_or_anchor_bytes": 0,
            "extra_maintenance_steps": 0,
            "wall_seconds": wall_seconds,
            "cuda_milliseconds": cuda_milliseconds,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        },
        "integrity": {
            "reference_source_dir": str(reference_dir),
            "initial_parity_abs_diff": initial_diff,
            "stream_manifest": stream_manifest,
            "qnli_hash_after_initial_training": qnli_hash_after_initial_training,
            "qnli_hash_after_overwrite": qnli_hash_after_overwrite,
            "target_branch_bitwise_frozen": target_frozen,
            "target_function_exactly_frozen": functional_frozen,
            "all_audits_passed": True,
        },
        "post_initial_training_checkpoint": post_initial_training_checkpoint,
        "post_overwrite_checkpoint": post_overwrite_checkpoint,
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
