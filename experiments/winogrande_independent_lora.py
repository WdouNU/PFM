#!/usr/bin/env python3
"""Total-storage-matched Frozen Independent LoRA for WinoGrande retention."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import winogrande_pfm as base  # noqa: E402
from pfm.independent_task_lora import (  # noqa: E402
    configure_independent_trainable,
    inject_independent_task_lora,
    named_task_parameters,
    parameter_accounting,
    set_independent_task,
)
from pfm.winogrande_protocol import (  # noqa: E402
    PEERS,
    TARGET,
    parameter_ratio,
    total_matched_uniform_rank_map,
)
from tools.build_commonsense_streams import TASKS, TASK_TO_ID  # noqa: E402


def source_adapter_parameters(path: Path) -> int:
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    return int(
        sum(tensor.numel() for name, tensor in state.items() if "gamma" not in name.lower())
    )


def parameters_per_rank(model, target_modules) -> int:
    targets = set(target_modules)
    return int(
        sum(
            module.in_features + module.out_features
            for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear)
            and name.rsplit(".", 1)[-1] in targets
        )
    )


def tensor_partition_sha(named) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(named):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def eval_phrase(model, tokenizer, eval_runtime, eval_root, task, limit, dump=None):
    set_independent_task(model, task)
    rows = eval_runtime.load_data(str(eval_root), task, limit)
    candidates = eval_runtime.candidates_for_task(task)
    eval_args = SimpleNamespace(adapter="shared_private_lora", cutoff_len=512)
    was_training = model.training
    model.eval()
    correct = 0
    row_hasher = hashlib.sha256()
    prediction_rows = []
    for row_index, item in enumerate(rows):
        row_hasher.update(
            json.dumps(
                {
                    "task": task,
                    "row_index": row_index,
                    "instruction": item.get("instruction", ""),
                    "input": item.get("input", ""),
                    "answer": item.get("answer", ""),
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        scores = eval_runtime.candidate_nll_batch(
            model, tokenizer, eval_args, task, item, candidates, "phrase"
        )
        ranked = sorted(scores, key=lambda value: value[1])
        prediction = ranked[0][0]
        gold = eval_runtime.normalize_answer(task, item["answer"])
        correct += int(prediction == gold)
        prediction_rows.append(
            {
                "task": task,
                "row_index": row_index,
                "gold": gold,
                "prediction": prediction,
                "correct": prediction == gold,
                "scores": [
                    {"candidate": candidate, "nll": float(nll), "tokens": int(tokens)}
                    for candidate, nll, tokens in ranked
                ],
            }
        )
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


def train_batches(model, batches, cache, collator, device, lr, stage, target_named):
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    optimizer, scheduler = base.optimizer_and_scheduler(
        (parameter for _, parameter in trainable), lr, len(batches)
    )
    target_ids = {id(parameter) for _, parameter in target_named}
    target_grad_max = 0.0
    losses = []
    model.train()
    for step, item in enumerate(batches, start=1):
        task = TASKS[int(item["task_id"])]
        if stage == "overwrite" and task == TARGET:
            raise RuntimeError("target leaked into independent overwrite stream")
        set_independent_task(model, task)
        batch = base.collate_rows(item["row_indices"], cache, collator, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite independent loss at {stage} step {step}")
        loss.backward()
        if stage == "overwrite":
            for _, parameter in target_named:
                if parameter.grad is not None:
                    target_grad_max = max(
                        target_grad_max, float(parameter.grad.detach().abs().max().item())
                    )
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in trainable], 0.3)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % 100 == 0 or step == len(batches):
            print(
                f"[Wino Independent] stage={stage} step={step}/{len(batches)} "
                f"task={task} loss={losses[-1]:.6f}",
                flush=True,
            )
    optimizer_ids = {
        id(parameter) for group in optimizer.param_groups for parameter in group["params"]
    }
    return {
        "optimizer_steps": len(batches),
        "mean_loss": float(np.mean(losses)),
        "optimizer_membership_exact": optimizer_ids
        == {id(parameter) for _, parameter in trainable},
        "target_forbidden_gradient_max_abs": target_grad_max,
        "target_parameter_ids": len(target_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(42, 43, 44, 45), required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eligibility-manifest", type=Path, required=True)
    parser.add_argument("--source-parent", type=Path, required=True)
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method-contract", type=Path, required=True)
    parser.add_argument("--baseline-contract", type=Path, required=True)
    parser.add_argument("--base-model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--effective-scaling", type=float, default=8.0)
    parser.add_argument("--peer-limit", type=int, default=250)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for path in (
        args.plan,
        args.data,
        args.eligibility_manifest,
        args.source_parent,
        args.method_contract,
        args.baseline_contract,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_runtime, eval_runtime = base.import_runtime(args.runtime_repo)
    tokenizer = train_runtime.LlamaTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    rows = json.loads(args.data.read_text())
    if isinstance(rows, dict):
        rows = rows["train"]
    plan = base.normalize_action_plan(json.loads(args.plan.read_text()), TARGET, 256)
    if int(plan["model_seed"]) != args.seed:
        raise RuntimeError("plan seed mismatch")
    if base.file_sha256(args.data) != plan["source_sha256"]:
        raise RuntimeError("training-data hash mismatch")
    if args.smoke:
        plan["initial_training_batches"] = plan["initial_training_batches"][:4]
        plan["interference_batches"] = plan["interference_batches"][:16]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("independent true-backward control requires CUDA")
    model = train_runtime.LlamaForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.requires_grad_(False)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    per_rank = parameters_per_rank(model, target_modules)
    source_parameters = source_adapter_parameters(args.source_parent)
    rank_map = total_matched_uniform_rank_map(TASKS, source_parameters, per_rank)
    ratio = parameter_ratio(rank_map, per_rank, source_parameters)
    model, wrappers = inject_independent_task_lora(
        model,
        rank_map,
        target_modules=target_modules,
        effective_scaling=args.effective_scaling,
        dropout=0.05,
    )
    configure_independent_trainable(model)
    model.config.use_cache = False
    model.to(device)
    # Gradient checkpointing needs at least one grad-carrying input even when
    # the frozen embedding table itself is not optimized.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    accounting = parameter_accounting(model, TASKS)
    token_cache = base.TokenCache(rows, tokenizer, train_runtime, 512)
    collator = train_runtime.TaskAwareDataCollator(tokenizer)
    target_named = named_task_parameters(model, TARGET)
    initial = eval_phrase(
        model, tokenizer, eval_runtime, args.eval_root, TARGET, 4 if args.smoke else 250
    )
    wall_start = time.perf_counter()
    initial_training_stats = train_batches(
        model,
        plan["initial_training_batches"],
        token_cache,
        collator,
        device,
        args.lr,
        "initial_training",
        target_named,
    )
    post_initial_training_predictions = args.output_dir / "target_predictions_post_initial_training.jsonl"
    post_initial_training = eval_phrase(
        model,
        tokenizer,
        eval_runtime,
        args.eval_root,
        TARGET,
        4 if args.smoke else 0,
        post_initial_training_predictions,
    )
    target_hash_after_initial_training = tensor_partition_sha(target_named)
    overwrite_stats = train_batches(
        model,
        plan["interference_batches"],
        token_cache,
        collator,
        device,
        args.lr,
        "overwrite",
        target_named,
    )
    final_predictions = args.output_dir / "target_predictions_final.jsonl"
    final_target = eval_phrase(
        model,
        tokenizer,
        eval_runtime,
        args.eval_root,
        TARGET,
        4 if args.smoke else 0,
        final_predictions,
    )
    target_hash_after_overwrite = tensor_partition_sha(target_named)
    target_function_equal = (
        post_initial_training_predictions.read_bytes() == final_predictions.read_bytes()
    )
    peer_scores = {}
    peer_hashes = {}
    for peer in PEERS:
        point = eval_phrase(
            model,
            tokenizer,
            eval_runtime,
            args.eval_root,
            peer,
            4 if args.smoke else args.peer_limit,
            args.output_dir / f"peer_predictions_{peer}.jsonl",
        )
        peer_scores[peer] = float(point["accuracy"])
        peer_hashes[peer] = point["row_sha256"]
    allowed_trainable = all(
        ".task_A." in name or ".task_B." in name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    checks = [
        ("wrapper_count", len(wrappers) == 128, len(wrappers), 128),
        ("target_full_rows", args.smoke or final_target["rows"] == 1267, final_target["rows"], 1267),
        ("only_independent_trainable", allowed_trainable, allowed_trainable, True),
        ("total_parameter_budget_within_5pct", abs(ratio - 1.0) <= 0.05, ratio, "within 5%"),
        ("initial_training_optimizer_membership", initial_training_stats["optimizer_membership_exact"], initial_training_stats["optimizer_membership_exact"], True),
        ("overwrite_optimizer_membership", overwrite_stats["optimizer_membership_exact"], overwrite_stats["optimizer_membership_exact"], True),
        ("target_overwrite_gradient_zero", overwrite_stats["target_forbidden_gradient_max_abs"] == 0.0, overwrite_stats["target_forbidden_gradient_max_abs"], 0.0),
        ("target_tensors_bitwise_frozen", target_hash_after_initial_training == target_hash_after_overwrite, target_hash_after_overwrite, target_hash_after_initial_training),
        ("target_function_bitwise_frozen", target_function_equal, target_function_equal, True),
        ("target_absent_from_overwrite", all(int(item["task_id"]) != TASK_TO_ID[TARGET] for item in plan["interference_batches"]), True, True),
    ]
    with (args.output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("WinoGrande Independent LoRA audit failed")
    checkpoint = args.output_dir / "post_overwrite_independent_trainable.pt"
    torch.save(
        {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        },
        checkpoint,
    )
    summary = {
        "status": "completed",
        "arm": "independent_total_matched",
        "provenance_tier": "end_to_end_separate_architecture",
        "seed": args.seed,
        "initial": initial,
        "post_initial_training": post_initial_training,
        "final_target": final_target,
        "peer_final": {
            "phrase_scores": peer_scores,
            "phrase_macro": float(np.mean(list(peer_scores.values()))),
            "row_sha256": peer_hashes,
        },
        "stage_stats": {
            "initial_training": initial_training_stats,
            "overwrite": overwrite_stats,
        },
        "parameter_accounting": {
            **accounting,
            "source_shared_private_lora_parameters": source_parameters,
            "parameters_per_rank": per_rank,
            "rank_map": rank_map,
            "total_parameter_ratio_vs_source": ratio,
            "active_target_parameters": accounting["per_task_trainable"][TARGET],
        },
        "resource_accounting": {
            "replay_or_anchor_bytes": 0,
            "extra_maintenance_backwards": 0,
            "wall_seconds": float(time.perf_counter() - wall_start),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
        "integrity": {
            "all_audits_passed": True,
            "target_branch_bitwise_frozen": True,
            "target_function_bitwise_frozen": True,
            "initial_training_stream_sha256": plan["initial_training_stream_sha256"],
            "interference_stream_sha256": plan["interference_stream_sha256"],
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": base.file_sha256(checkpoint),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
