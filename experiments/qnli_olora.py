#!/usr/bin/env python3
"""End-to-end O-LoRA on the fixed QNLI-to-seven-peer stream.

This is a faithful algorithmic port of the author code, not an execution of
the repository's UIE benchmark runner.  It preserves the official O-LoRA
stage transition and code-level A-space penalty while using the same backbone,
rows, heads, evaluator, and task stream as the QNLI PFM/DER++ comparison.
"""

from __future__ import annotations

import argparse
import csv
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
from experiments.qnli_independent_lora import (  # noqa: E402
    restore_reference_peer_heads,
)
from pfm.olora_continual import (  # noqa: E402
    OFFICIAL_COMMIT,
    OFFICIAL_REPO,
    OLoRALinear,
    commit_olora_stage,
    configure_olora_stage_trainable,
    inject_olora,
    named_old_adapter_parameters,
    olora_orthogonality_loss,
    olora_parameter_accounting,
    tensor_sha256,
)


ARMS = ("active_param_matched", "total_param_matched")
STAGE_RANK = {"active_param_matched": 7, "total_param_matched": 14}
PFM_TOTAL_PARAMETERS = 14_764_032
PFM_QNLI_ACTIVE_PARAMETERS = 7_366_656
OFFICIAL_FILE_SHA256 = {
    "src/uie_trainer_lora.py": "5843626829ad3ab9d401c223965b96f80baa927023e200b15d7e79a0e4df2e15",
    "src/run_uie_lora.py": "f338117bc2a0f63680b06b827ca62f8660f29f3c6ffa3730f2d8a05d056dd0ab",
    "src/peft/tuners/lora.py": "999261a982e6030a99709bd66c4e47db56fb981bb81e15ffec88549a71b613a2",
    "src/peft/utils/save_and_load.py": "439659ce70d00db79778fd85f20ab5b43664cfb9e59d62320bbfcd735ec4eb3b",
    "scripts_llama/order_1.sh": "c372dcfe1937ad25385f62dea1035295a2aac5856bd50e9cc63b9bd9f6707d27",
}


def validate_method_contract(method_contract: Mapping[str, object], seed: int, arm: str) -> None:
    """Fail closed when a launch falls outside its prospective method contract."""

    required_seeds = tuple(int(value) for value in method_contract.get("required_seeds", ()))
    if not required_seeds or seed not in required_seeds:
        raise RuntimeError(
            f"seed {seed} is not authorized by method contract seeds {required_seeds}"
        )

    required_arms = method_contract.get("required_arms", ())
    if isinstance(required_arms, Mapping):
        declared = required_arms.get("new", required_arms)
        allowed_arms = tuple(str(value) for value in declared)
    else:
        allowed_arms = tuple(str(value) for value in required_arms)
    if not allowed_arms or arm not in allowed_arms:
        raise RuntimeError(
            f"arm {arm!r} is not authorized by method contract arms {allowed_arms}"
        )


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def named_head_parameters(model, tasks: Sequence[str]) -> List[Tuple[str, torch.nn.Parameter]]:
    tokens = tuple(f"score.heads.{task}." for task in tasks)
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if any(token in name for token in tokens)
    ]


def first_batch_logits(model, loader, device, task: str) -> torch.Tensor:
    batch = next(iter(loader))
    ids, mask, _ = [item.to(device) for item in batch]
    retention.base.set_model_task(model, task)
    model.eval()
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask, use_cache=False).logits.detach().cpu()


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

    model, wrappers = inject_olora(
        model,
        stage_rank=STAGE_RANK[args.arm],
        target_modules=args.target_modules,
        lora_alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    model.score = retention.base.PerTaskHead(
        model.config.hidden_size,
        retention.TASKS,
        getattr(model.config, "initializer_range", 0.02),
    ).to(device).to(torch.bfloat16)
    retention.base.init_label_word_heads(model, tokenizer, retention.TASKS)
    peer_head_parity = restore_reference_peer_heads(model, reference)
    configure_olora_stage_trainable(model, [retention.TARGET_TASK])
    return model, wrappers, peer_head_parity


def qnli_score(model, loader, device) -> Dict[str, float]:
    return {
        "active_accuracy": float(
            retention.base.evaluate_model(model, loader, device, retention.TARGET_TASK)["accuracy"]
        )
    }


def _max_abs_grad(named: Sequence[Tuple[str, torch.nn.Parameter]]) -> float:
    result = 0.0
    for _, parameter in named:
        if parameter.grad is not None:
            result = max(result, float(parameter.grad.detach().abs().max().cpu()))
    return result


def train_stage(
    *,
    model,
    wrappers: Sequence[OLoRALinear],
    stream,
    stage: str,
    task_weights: Mapping[str, float],
    device,
    lr: float,
    optimizer_protocol: str,
    gradient_accumulation_steps: int,
    orthogonality_lambda: float,
    qnli_loader=None,
    checkpoints: Sequence[int] = (),
    partial_path: Path | None = None,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, float]]]:
    if len(stream) % gradient_accumulation_steps:
        raise ValueError(f"{stage} stream is not divisible by accumulation")
    optimizer_steps = len(stream) // gradient_accumulation_steps
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if optimizer_protocol == "official_constant":
        optimizer = torch.optim.AdamW(
            [parameter for _, parameter in trainable],
            lr=float(lr),
            weight_decay=0.0,
        )
        scheduler = None
    elif optimizer_protocol == "local_calibrated":
        optimizer, scheduler = retention._optimizer_and_scheduler(
            model, float(lr), optimizer_steps
        )
    else:
        raise ValueError(f"unknown optimizer protocol: {optimizer_protocol}")
    optimizer_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    trainable_ids = {id(parameter) for _, parameter in trainable}
    if optimizer_ids != trainable_ids:
        raise RuntimeError("O-LoRA optimizer membership mismatch")

    frozen_old = named_old_adapter_parameters(model)
    losses: Dict[str, List[float]] = {}
    orth_values: List[float] = []
    weighted_orth_values: List[float] = []
    evaluations: Dict[str, Dict[str, float]] = {}
    old_grad_max = 0.0
    main_rows = 0
    main_tokens = 0
    iterator = iter(stream)
    model.train()
    for step in range(1, optimizer_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(gradient_accumulation_steps):
            batch, task = next(iterator)
            if stage == "initial_training" and task != retention.TARGET_TASK:
                raise RuntimeError(f"initial_training task leak: {task}")
            if stage == "overwrite" and task not in retention.INTERFERENCE_TASKS:
                raise RuntimeError(f"overwrite task leak: {task}")
            task_loss = retention._task_loss(model, batch, task, device)
            orth_loss = olora_orthogonality_loss(wrappers)
            total = float(task_weights[task]) * task_loss + float(orthogonality_lambda) * orth_loss
            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite O-LoRA loss at {stage} step={step} task={task}")
            (total / gradient_accumulation_steps).backward()
            losses.setdefault(task, []).append(float(task_loss.detach().cpu()))
            orth_values.append(float(orth_loss.detach().cpu()))
            weighted_orth_values.append(float((orthogonality_lambda * orth_loss).detach().cpu()))
            main_rows += int(batch[0].shape[0])
            main_tokens += int(batch[1].sum().item())
        old_grad_max = max(old_grad_max, _max_abs_grad(frozen_old))
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in trainable], 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if step == 1 or step % 100 == 0:
            print(
                f"[O-LoRA] arm_stage_rank={wrappers[0].stage_rank} stage={stage} "
                f"step={step}/{optimizer_steps} task_loss={task_loss.item():.6f} "
                f"orth={orth_loss.item():.6f}",
                flush=True,
            )
        if stage == "overwrite" and step in checkpoints:
            evaluations[str(step)] = qnli_score(model, qnli_loader, device)
            if partial_path is not None:
                partial_path.write_text(json.dumps({"interference": evaluations}, indent=2, sort_keys=True))
            model.train()
    return {
        "stage": stage,
        "optimizer_steps": optimizer_steps,
        "learning_rate": float(lr),
        "optimizer_protocol": optimizer_protocol,
        "scheduler": "constant" if scheduler is None else "6pct_warmup_cosine",
        "main_rows": main_rows,
        "main_tokens": main_tokens,
        "optimizer_membership_exact": optimizer_ids == trainable_ids,
        "frozen_old_gradient_max_abs": old_grad_max,
        "mean_task_loss": {task: float(np.mean(values)) for task, values in losses.items()},
        "mean_orthogonality_loss": float(np.mean(orth_values)) if orth_values else 0.0,
        "max_orthogonality_loss": float(np.max(orth_values)) if orth_values else 0.0,
        "mean_weighted_orthogonality_loss": float(np.mean(weighted_orth_values)) if weighted_orth_values else 0.0,
    }, evaluations


def save_olora_checkpoint(model, output_dir: Path, name: str, meta: Mapping[str, object]) -> str:
    state = {
        parameter_name: parameter.detach().cpu().clone()
        for parameter_name, parameter in model.named_parameters()
        if any(
            token in parameter_name
            for token in (".old_A", ".old_B", ".new_A", ".new_B", "score.heads.")
        )
    }
    path = output_dir / name
    torch.save(state, path)
    (output_dir / f"{path.stem}_manifest.json").write_text(
        json.dumps(
            {
                **dict(meta),
                "checkpoint": str(path),
                "tensor_count": len(state),
                "parameter_count": int(sum(tensor.numel() for tensor in state.values())),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return str(path)


def orthogonality_diagnostics(wrappers: Sequence[OLoRALinear]) -> Dict[str, float]:
    values = []
    for module in wrappers:
        if module.old_rank:
            values.append(torch.abs(module.old_A.float() @ module.new_A.float().T).detach().cpu().reshape(-1))
    flat = torch.cat(values) if values else torch.zeros(1)
    return {
        "mean_abs_Aold_AnewT": float(flat.mean()),
        "max_abs_Aold_AnewT": float(flat.max()),
        "l1_Aold_AnewT": float(flat.sum()),
        "element_count": int(flat.numel()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--reference_source_dir", required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--initial_training_lr", type=float, default=1e-3)
    parser.add_argument("--overwrite_lr", type=float, default=1e-4)
    parser.add_argument(
        "--optimizer_protocol",
        choices=["official_constant", "local_calibrated"],
        default="official_constant",
    )
    parser.add_argument("--calibration_gate_summary", default="")
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument("--orthogonality_lambda", type=float, default=0.5)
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
    parser.add_argument("--method_contract", default="protocols/qnli_olora/method.json")
    parser.add_argument("--baseline_contract", default="protocols/qnli_olora/baseline.json")
    parser.add_argument("--official_source_manifest", default="protocols/qnli_olora/official_source_manifest.json")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    method_contract_path = Path(args.method_contract)
    method_contract = json.loads(method_contract_path.read_text())
    validate_method_contract(method_contract, args.seed, args.arm)
    for contract in (
        method_contract_path,
        Path(args.baseline_contract),
        Path(args.official_source_manifest),
    ):
        if not contract.is_file():
            raise FileNotFoundError(contract)
        shutil.copy2(contract, output_dir / contract.name)

    reference_dir = Path(args.reference_source_dir)
    reference = json.loads((reference_dir / "retention_results.json").read_text())
    if int(reference["seed"]) != args.seed:
        raise RuntimeError("same-seed reference violation")
    if args.data_seed != 42:
        raise RuntimeError("the formal O-LoRA protocol uses data seed 42")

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
        raise RuntimeError("the O-LoRA experiment requires CUDA")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    work, train_loaders, val_loaders, task_weights = retention.prepare_data(args, tokenizer)
    model, wrappers, peer_head_parity = build_model(args, tokenizer, device, reference)
    initial = qnli_score(model, val_loaders[retention.TARGET_TASK], device)
    reference_initial = float(reference["initial"]["active_accuracy"])
    initial_diff = abs(initial["active_accuracy"] - reference_initial)
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    only_new_and_target_head = all(
        name.endswith((".new_A", ".new_B")) or f"score.heads.{retention.TARGET_TASK}." in name
        for name in trainable_names
    )
    source_manifest = json.loads(Path(args.official_source_manifest).read_text())
    calibration_gate = None
    if args.optimizer_protocol == "local_calibrated":
        calibration_path = Path(args.calibration_gate_summary)
        if not calibration_path.is_file():
            raise FileNotFoundError(
                "local_calibrated O-LoRA requires --calibration_gate_summary"
            )
        calibration_gate = json.loads(calibration_path.read_text())
        calibration_gate_pass = bool(
            calibration_gate.get("status") == "completed"
            and float(calibration_gate.get("final_qnli", 0.0)) >= 0.90
            and calibration_gate.get("decision") == "optimizer_mismatch_supported"
            and calibration_gate.get("integrity", {}).get("all_audits_passed", False)
        )
        optimizer_contract_pass = bool(
            args.initial_training_lr == 6e-5 and args.overwrite_lr == 6e-5
        )
        optimizer_contract_observed = (
            f"protocol={args.optimizer_protocol};lrs="
            f"{args.initial_training_lr},{args.overwrite_lr}"
        )
        optimizer_contract_expected = "local_calibrated;6e-5,6e-5"
    else:
        calibration_gate_pass = True
        optimizer_contract_pass = bool(
            args.initial_training_lr == 1e-3 and args.overwrite_lr == 1e-4
        )
        optimizer_contract_observed = (
            f"protocol={args.optimizer_protocol};lrs="
            f"{args.initial_training_lr},{args.overwrite_lr}"
        )
        optimizer_contract_expected = "official_constant;1e-3,1e-4"
    static_checks = [
        ("official_repo_exact", source_manifest["repository"] == OFFICIAL_REPO, source_manifest["repository"], OFFICIAL_REPO),
        ("official_commit_exact", source_manifest["commit"] == OFFICIAL_COMMIT, source_manifest["commit"], OFFICIAL_COMMIT),
        ("official_core_hashes_exact", source_manifest["files"] == OFFICIAL_FILE_SHA256, str(source_manifest["files"]), str(OFFICIAL_FILE_SHA256)),
        ("arm_valid", args.arm in ARMS, args.arm, str(ARMS)),
        ("official_qv_targets", args.target_modules == ["q_proj", "v_proj"], str(args.target_modules), "q_proj,v_proj"),
        ("wrapper_count_qv_32_layers", len(wrappers) == 64, len(wrappers), 64),
        ("stage_rank_exact", wrappers[0].stage_rank == STAGE_RANK[args.arm], wrappers[0].stage_rank, STAGE_RANK[args.arm]),
        ("official_alpha", args.lora_alpha == 32.0, args.lora_alpha, 32.0),
        ("official_dropout", args.lora_dropout == 0.1, args.lora_dropout, 0.1),
        ("official_code_lambda", args.orthogonality_lambda == 0.5, args.orthogonality_lambda, 0.5),
        ("optimizer_protocol_contract", optimizer_contract_pass, optimizer_contract_observed, optimizer_contract_expected),
        ("calibrated_initial_training_gate", calibration_gate_pass, None if calibration_gate is None else calibration_gate.get("final_qnli"), ">=0.90 or official protocol"),
        ("only_new_factors_and_qnli_head_trainable", only_new_and_target_head, len(trainable_names), "new_A/new_B and QNLI head only"),
        ("initial_qnli_parity", args.smoke or initial_diff <= 1e-12, initial_diff, "<=1e-12"),
    ]
    if not all(bool(row[1]) for row in static_checks):
        write_csv(output_dir / "implementation_audit.csv", ["check", "pass", "observed", "expected"], static_checks)
        raise RuntimeError("O-LoRA static audit failed")

    torch.cuda.reset_peak_memory_stats(device)
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    cuda_start.record()
    wall_start = time.perf_counter()

    initial_training_stream = retention.FixedSingleTaskStream(
        train_loaders[retention.TARGET_TASK],
        retention.TARGET_TASK,
        args.initial_training_microbatches,
    )
    initial_training_stats, _ = train_stage(
        model=model,
        wrappers=wrappers,
        stream=initial_training_stream,
        stage="initial_training",
        task_weights=task_weights,
        device=device,
        lr=args.initial_training_lr,
        optimizer_protocol=args.optimizer_protocol,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        orthogonality_lambda=args.orthogonality_lambda,
    )
    post_initial_training = qnli_score(model, val_loaders[retention.TARGET_TASK], device)
    qnli_head_named = named_head_parameters(model, [retention.TARGET_TASK])
    qnli_head_hash_before = tensor_sha256(qnli_head_named)
    logits_before_commit = first_batch_logits(model, val_loaders[retention.TARGET_TASK], device, retention.TARGET_TASK)
    post_initial_training_checkpoint = None
    if args.save_checkpoint:
        post_initial_training_checkpoint = save_olora_checkpoint(
            model,
            output_dir,
            "post_initial_training_olora.pt",
            {"seed": args.seed, "arm": args.arm, "stage": "post_initial_training"},
        )

    commit_olora_stage(wrappers)
    configure_olora_stage_trainable(model, retention.INTERFERENCE_TASKS)
    logits_after_commit = first_batch_logits(model, val_loaders[retention.TARGET_TASK], device, retention.TARGET_TASK)
    commit_max_abs_diff = float((logits_before_commit - logits_after_commit).abs().max())
    old_hash_before_overwrite = tensor_sha256(named_old_adapter_parameters(model))
    accounting = olora_parameter_accounting(model, wrappers, retention.TASKS)
    total_budget_ratio = float(accounting["total_deployment_parameters"]) / PFM_TOTAL_PARAMETERS
    active_budget_ratio = float(accounting["active_parameters_per_task"][retention.TARGET_TASK]) / PFM_QNLI_ACTIVE_PARAMETERS

    overwrite_stream, raw_overwrite = retention.make_interference_stream(args, train_loaders)
    overwrite_stats, evaluations = train_stage(
        model=model,
        wrappers=wrappers,
        stream=overwrite_stream,
        stage="overwrite",
        task_weights=task_weights,
        device=device,
        lr=args.overwrite_lr,
        optimizer_protocol=args.optimizer_protocol,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        orthogonality_lambda=args.orthogonality_lambda,
        qnli_loader=val_loaders[retention.TARGET_TASK],
        checkpoints=checkpoints,
        partial_path=output_dir / "results_partial.json",
    )
    qnli_head_hash_after = tensor_sha256(qnli_head_named)
    old_hash_after_overwrite = tensor_sha256(named_old_adapter_parameters(model))
    peer_final = retention.evaluate_tasks(model, val_loaders, device, retention.INTERFERENCE_TASKS)
    orth_diag = orthogonality_diagnostics(wrappers)
    cuda_end.record()
    torch.cuda.synchronize(device)
    wall_seconds = float(time.perf_counter() - wall_start)
    cuda_milliseconds = float(cuda_start.elapsed_time(cuda_end))

    post_overwrite_checkpoint = None
    if args.save_checkpoint:
        post_overwrite_checkpoint = save_olora_checkpoint(
            model,
            output_dir,
            "post_overwrite_olora.pt",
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
    budget_check = (
        abs(active_budget_ratio - 1.0) <= 0.003
        if args.arm == "active_param_matched"
        else abs(total_budget_ratio - 1.0) <= 0.002
    )
    dynamic_checks = [
        ("stage_commit_function_parity", commit_max_abs_diff == 0.0, commit_max_abs_diff, 0.0),
        ("calibrated_initial_training_adequate", args.smoke or args.optimizer_protocol != "local_calibrated" or float(post_initial_training["active_accuracy"]) >= 0.90, post_initial_training["active_accuracy"], ">=0.90 for calibrated formal"),
        ("initial_training_stream_match", stream_manifest["initial_training"]["hash_match"], initial_training_stream.stream_hash, stream_manifest["initial_training"]["expected_stream_hash"]),
        ("overwrite_stream_match", stream_manifest["overwrite"]["hash_match"], overwrite_stream.stream_hash, stream_manifest["overwrite"]["expected_stream_hash"]),
        ("initial_training_optimizer_membership", initial_training_stats["optimizer_membership_exact"], initial_training_stats["optimizer_membership_exact"], True),
        ("overwrite_optimizer_membership", overwrite_stats["optimizer_membership_exact"], overwrite_stats["optimizer_membership_exact"], True),
        ("old_adapter_grad_zero", overwrite_stats["frozen_old_gradient_max_abs"] == 0.0, overwrite_stats["frozen_old_gradient_max_abs"], 0.0),
        ("old_adapter_bitwise_frozen", old_hash_before_overwrite == old_hash_after_overwrite, old_hash_after_overwrite, old_hash_before_overwrite),
        ("qnli_head_bitwise_frozen", qnli_head_hash_before == qnli_head_hash_after, qnli_head_hash_after, qnli_head_hash_before),
        ("matched_budget", budget_check, active_budget_ratio if args.arm == "active_param_matched" else total_budget_ratio, "within locked tolerance"),
    ]
    checks = static_checks + dynamic_checks
    write_csv(output_dir / "implementation_audit.csv", ["check", "pass", "observed", "expected"], checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("O-LoRA post-run audit failed")

    write_csv(
        output_dir / "consumed_feature_manifest.csv",
        ["feature_or_tensor", "source", "role", "stage", "consumed_by_deployed_model"],
        [
            ("input_ids", "locked stream", "task input", "train+inference", True),
            ("attention_mask", "locked stream", "mask", "train+inference", True),
            ("task_id", "locked protocol", "classification-head selection only", "train+inference", True),
            ("old_A/old_B", "committed initial_training adapter", "frozen cumulative LoRA", "overwrite+inference", True),
            ("new_A/new_B", "peer stage", "orthogonally regularized cumulative LoRA", "overwrite+inference", True),
        ],
    )
    write_csv(
        output_dir / "baseline_provenance_audit.csv",
        ["baseline_id", "source_artifact", "row_universe", "provenance_status", "allowed_claim"],
        [
            (args.arm, str(output_dir / "summary.json"), "QNLI initial_training followed by seven-peer training", "fixed_subset_recomputed", "same-protocol calibrated O-LoRA formula-port comparison only" if args.optimizer_protocol == "local_calibrated" else "same-protocol O-LoRA algorithmic-port comparison only"),
            ("stream_reference", str(reference_dir / "retention_results.json"), "same seed/data stream", "locked_reproduced", "initialization and stream parity"),
        ],
    )
    (output_dir / "stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2, sort_keys=True))
    (output_dir / "training.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "seed": args.seed,
                "data_seed": args.data_seed,
                "official_repo": OFFICIAL_REPO,
                "official_commit": OFFICIAL_COMMIT,
                "implementation_identity": "formula-faithful, protocol-calibrated O-LoRA port" if args.optimizer_protocol == "local_calibrated" else "faithful O-LoRA algorithmic port under locked GLUE protocol",
                "stage_mapping": "QNLI is stage1; the exact mixed seven-peer overwrite stream is stage2",
                "stage_rank": STAGE_RANK[args.arm],
                "target_modules": args.target_modules,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "orthogonality_loss": "abs(A_old @ A_new.T).sum(), matching official code",
                "orthogonality_lambda": args.orthogonality_lambda,
                "initial_training_lr": args.initial_training_lr,
                "overwrite_lr": args.overwrite_lr,
                "optimizer_protocol": args.optimizer_protocol,
                "scheduler": "6pct_warmup_cosine" if args.optimizer_protocol == "local_calibrated" else "constant",
                "calibration_gate_summary": args.calibration_gate_summary or None,
                "parameter_accounting": accounting,
                "pfm_total_parameter_reference": PFM_TOTAL_PARAMETERS,
                "pfm_qnli_active_parameter_reference": PFM_QNLI_ACTIVE_PARAMETERS,
                "total_budget_ratio": total_budget_ratio,
                "active_budget_ratio": active_budget_ratio,
                "peer_head_parity": peer_head_parity,
            },
            indent=2,
            sort_keys=True,
        )
    )

    endpoint = float(evaluations[str(max(checkpoints))]["active_accuracy"])
    result = {
        "status": "completed",
        "arm": args.arm,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": bool(args.smoke),
        "optimizer_protocol": args.optimizer_protocol,
        "calibration_gate_summary": args.calibration_gate_summary or None,
        "initial": initial,
        "post_initial_training": post_initial_training,
        "interference": evaluations,
        "endpoint_qnli": endpoint,
        "forgetting": float(post_initial_training["active_accuracy"] - endpoint),
        "non_qnli_final": peer_final,
        "orthogonality_diagnostics": orth_diag,
        "stage_stats": {"initial_training": initial_training_stats, "overwrite": overwrite_stats},
        "resource_accounting": {
            **accounting,
            "total_budget_ratio_vs_pfm": total_budget_ratio,
            "active_qnli_budget_ratio_vs_pfm": active_budget_ratio,
            "replay_or_anchor_bytes": 0,
            "extra_model_forward_or_backward_steps": 0,
            "orthogonality_regularizer_only": True,
            "wall_seconds": wall_seconds,
            "cuda_milliseconds": cuda_milliseconds,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        },
        "integrity": {
            "reference_source_dir": str(reference_dir),
            "initial_parity_abs_diff": initial_diff,
            "stream_manifest": stream_manifest,
            "commit_max_abs_logit_diff": commit_max_abs_diff,
            "old_adapter_bitwise_frozen": old_hash_before_overwrite == old_hash_after_overwrite,
            "qnli_head_bitwise_frozen": qnli_head_hash_before == qnli_head_hash_after,
            "all_audits_passed": True,
        },
        "post_initial_training_checkpoint": post_initial_training_checkpoint,
        "post_overwrite_checkpoint": post_overwrite_checkpoint,
        "claim_limit": "same-protocol formula-faithful calibrated O-LoRA port; not an official O-LoRA benchmark reproduction" if args.optimizer_protocol == "local_calibrated" else "same-protocol two-stage O-LoRA algorithmic port; not an official O-LoRA benchmark reproduction",
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
