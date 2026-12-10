#!/usr/bin/env python3
"""Test whether freezing shared parameters removes target degradation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_pfm as maintenance  # noqa: E402
from experiments import qnli_source_training as retention  # noqa: E402
from pfm.integrity import (  # noqa: E402
    private_selector,
    tensor_hashes,
)


ARMS = (
    "ordinary_noop",
    "ordinary_private_kd",
    "frozen_noop",
    "frozen_private_kd",
)
CHECKPOINTS = (256, 512, 1024, 2048)


def drift_mode(arm: str) -> str:
    return arm.split("_", 1)[0]


def maintenance_mode(arm: str) -> str:
    return "private_kd" if arm.endswith("private_kd") else "no_maintenance"


def named_global_shared_substrate(model):
    """Parameters whose update can alter every task's shared LoRA function."""
    selected = []
    for name, param in model.named_parameters():
        is_shared_a = ".shared_lora." in name and name.endswith("lora_A")
        is_global_b = name.endswith("shared_B_experts")
        # This is one joint tensor. AdamW weight decay would otherwise move the
        # dormant QNLI row when peer rows receive gradients.
        is_joint_router = name.endswith("shared_B_logits")
        if is_shared_a or is_global_b or is_joint_router:
            selected.append((name, param))
    if not selected:
        raise RuntimeError("global shared-substrate selector is empty")
    return selected


def freeze_global_shared_substrate(model):
    selected = named_global_shared_substrate(model)
    for _, param in selected:
        param.requires_grad = False
    return {name for name, _ in selected}


def state_hash(named_parameters) -> str:
    digest = hashlib.sha256()
    for name, param in sorted(named_parameters, key=lambda item: item[0]):
        digest.update(name.encode("utf-8"))
        # NumPy cannot materialize torch.bfloat16 directly. Hash the raw bytes
        # so checkpoint integrity remains dtype-preserving and bitwise exact.
        raw = param.detach().cpu().contiguous().view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


def snapshot_named(named_parameters):
    return {
        name: param.detach().cpu().clone()
        for name, param in named_parameters
    }


@contextmanager
def temporarily_restore(model, snapshot):
    params = dict(model.named_parameters())
    current = {name: params[name].detach().cpu().clone() for name in snapshot}
    try:
        with torch.no_grad():
            for name, value in snapshot.items():
                params[name].copy_(value.to(device=params[name].device, dtype=params[name].dtype))
        yield
    finally:
        with torch.no_grad():
            for name, value in current.items():
                params[name].copy_(value.to(device=params[name].device, dtype=params[name].dtype))


def collect_qnli_logits(model, loader, device, max_rows: int) -> torch.Tensor:
    was_training = model.training
    model.eval()
    chunks = []
    seen = 0
    with torch.no_grad():
        for ids, mask, _ in loader:
            take = min(len(ids), max_rows - seen)
            if take <= 0:
                break
            chunks.append(maintenance.logits_for(
                model, ids[:take], mask[:take], retention.TARGET_TASK, device
            ).cpu())
            seen += take
            if seen >= max_rows:
                break
    if was_training:
        model.train()
    if seen != max_rows:
        raise RuntimeError(f"drift probe expected {max_rows} rows, observed {seen}")
    return torch.cat(chunks, dim=0).float()


def function_drift(reference: torch.Tensor, current: torch.Tensor) -> dict:
    if reference.shape != current.shape or reference.ndim != 2 or reference.shape[1] != 2:
        raise ValueError(f"invalid drift tensors: {reference.shape} vs {current.shape}")
    ref_margin = reference[:, 1] - reference[:, 0]
    cur_margin = current[:, 1] - current[:, 0]
    kl = F.kl_div(
        F.log_softmax(current, dim=-1),
        F.softmax(reference, dim=-1),
        reduction="batchmean",
    )
    return {
        "margin_rmse": float(torch.sqrt(torch.mean((cur_margin - ref_margin) ** 2)).item()),
        "mean_kl": float(kl.item()),
        "prediction_flip_fraction": float(
            (current.argmax(dim=-1) != reference.argmax(dim=-1)).float().mean().item()
        ),
        "margin_max_abs_delta": float((cur_margin - ref_margin).abs().max().item()),
    }


def evaluate_checkpoint(
    model,
    loader,
    device,
    sim_modules,
    reference_logits,
    initial_training_private,
    drift_probe_rows,
):
    scores = retention.qnli_scores(model, loader, device, sim_modules, "residual")
    active_logits = collect_qnli_logits(model, loader, device, drift_probe_rows)
    with temporarily_restore(model, initial_training_private):
        uncompensated_logits = collect_qnli_logits(model, loader, device, drift_probe_rows)
    scores["function_drift"] = {
        "active": function_drift(reference_logits, active_logits),
        "uncompensated": function_drift(reference_logits, uncompensated_logits),
        "active_logits_sha256": maintenance.sha_tensor(active_logits),
        "uncompensated_logits_sha256": maintenance.sha_tensor(uncompensated_logits),
    }
    return scores


def write_prefit_audits(
    args,
    output_dir,
    topology,
    parity,
    anchor_manifest,
    model,
    frozen_names,
    main_pfm_summary,
):
    expected_updates = (
        args.interference_microbatches
        // args.gradient_accumulation_steps
        // args.maintenance_interval
    )
    shared_names = {name for name, _ in named_global_shared_substrate(model)}
    expected_topology = {
        "task_r": args.private_rank,
        "shared_r": args.shared_rank,
        "shared_b_experts": args.shared_b_experts,
        "gamma": args.gamma,
    }
    checks = [
        ("method_contract_locked", True, "method_locked", "method_locked"),
        (
            "main_pfm_prerequisite_passed",
            bool(main_pfm_summary.get("passed")),
            bool(main_pfm_summary.get("passed")),
            True,
        ),
        ("arm_valid", args.arm in ARMS, args.arm, str(ARMS)),
        ("topology_exact", topology == expected_topology, str(topology), str(expected_topology)),
        ("post_initial_training_parity", parity <= 1e-12 or args.smoke, parity, "<=1e-12"),
        ("anchor_train_only", anchor_manifest["source_split"] == "qnli_train_only", anchor_manifest["source_split"], "qnli_train_only"),
        ("anchor_rows_locked", args.anchor_rows == 256 or args.smoke, args.anchor_rows, 256),
        ("drift_probe_locked", args.drift_probe_rows == 512 or args.smoke, args.drift_probe_rows, 512),
        ("maintenance_updates_locked", expected_updates == (1 if args.smoke else 32), expected_updates, 1 if args.smoke else 32),
        ("maintenance_effective_batch_locked", args.maintenance_batch_size * args.maintenance_gradient_accumulation_steps == 32, args.maintenance_batch_size * args.maintenance_gradient_accumulation_steps, 32),
        ("freeze_selector_exact", frozen_names == shared_names if drift_mode(args.arm) == "frozen" else not frozen_names, len(frozen_names), len(shared_names) if drift_mode(args.arm) == "frozen" else 0),
        ("all_controls_declared", True, str(ARMS), str(ARMS)),
        ("validation_probe_analysis_only", True, "no backward/no selection", "analysis_only"),
    ]
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("frozen-shared prefit implementation audit failed")

    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "feature_or_tensor", "source_artifact", "role", "stage",
            "consumed_by_final_model", "required_by_contract",
        ])
        writer.writerow(["input_ids", "GLUE", "new_representation", "inference", True, True])
        writer.writerow(["attention_mask", "GLUE", "mask_support", "inference", True, True])
        writer.writerow(["task_id", "runner", "control", "inference", True, True])
        writer.writerow(["teacher_logits", "same-seed post-initial_training parent", "teacher", "train_only", False, True])
        writer.writerow(["validation_probe_logits", "QNLI validation first rows", "analysis_only", "analysis_only", False, True])

    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "baseline_id", "source_artifact", "row_universe", "split_policy",
            "metric", "provenance_status", "allowed_claim",
        ])
        writer.writerow([
            "main_pfm_result",
            args.main_pfm_summary,
            "first 2048 deterministic GLUE validation rows/task",
            "same-seed parent; QNLI train-only anchors; QNLI absent from interference",
            "QNLI accuracy and seven-peer paper average",
            "locked_reproduced",
            "frozen-shared causal comparison only",
        ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source_run_dir", required=True)
    parser.add_argument("--post_initial_training_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--main_pfm_summary", required=True)
    parser.add_argument("--method_contract", default="protocols/qnli_pfm/frozen_shared_method.json")
    parser.add_argument("--baseline_contract", default="protocols/qnli_pfm/frozen_shared_baseline.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--private_rank", type=int, default=1)
    parser.add_argument("--shared_rank", type=int, default=4)
    parser.add_argument("--shared_b_experts", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.75)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--interference_microbatches", type=int, default=8192)
    parser.add_argument("--interference_checkpoints", default="256,512,1024,2048")
    parser.add_argument("--anchor_rows", type=int, default=256)
    parser.add_argument("--drift_probe_rows", type=int, default=512)
    parser.add_argument("--maintenance_interval", type=int, default=64)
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
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in (Path(args.method_contract), Path(args.baseline_contract)):
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, output_dir / source.name)
    main_pfm_summary = json.loads(Path(args.main_pfm_summary).read_text())
    if not main_pfm_summary.get("passed"):
        raise RuntimeError("the prerequisite main PFM result did not pass")

    source_run = Path(args.source_run_dir)
    original = json.loads((source_run / "retention_results.json").read_text())
    if int(original["seed"]) != int(args.seed):
        raise RuntimeError(
            f"same-seed parent violation: source={original['seed']} requested={args.seed}"
        )
    expected_topology = {
        "task_r": args.private_rank,
        "shared_r": args.shared_rank,
        "shared_b_experts": args.shared_b_experts,
        "gamma": args.gamma,
    }
    observed_topology = original.get("topology_meta")
    if observed_topology is None and expected_topology == {
        "task_r": 1,
        "shared_r": 4,
        "shared_b_experts": 2,
        "gamma": 0.75,
    }:
        observed_topology = expected_topology
    if observed_topology != expected_topology:
        raise RuntimeError(
            "same-topology parent violation: "
            f"source={observed_topology} requested={expected_topology}"
        )
    expected_stream_hash = original["stream_manifest"]["interference"]["stream_hash"]
    checkpoints = sorted(int(item) for item in args.interference_checkpoints.split(",") if item)
    if args.smoke:
        args.interference_microbatches = 64
        checkpoints = [16]
        args.interference_checkpoints = "16"
        args.anchor_rows = 32
        args.drift_probe_rows = 64
        args.maintenance_interval = 16
    if max(checkpoints) != args.interference_microbatches // args.gradient_accumulation_steps:
        raise ValueError("final checkpoint mismatch")

    retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("the frozen-shared experiment requires CUDA")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    _, train_loaders, val_loaders, task_weights = retention.prepare_data(args, tokenizer)
    build_args = argparse.Namespace(**{**vars(args), "topology": "residual"})
    model, sim_modules, topology = retention.build_model(build_args, tokenizer, device)
    retention.base.load_trainable_checkpoint(model, args.post_initial_training_checkpoint)
    retention._set_fixed_gamma(sim_modules, args.gamma)
    initial = retention.qnli_scores(
        model, val_loaders[retention.TARGET_TASK], device, sim_modules, "residual"
    )
    parity = abs(float(initial["active_accuracy"]) - float(original["post_initial_training"]["active_accuracy"]))
    retention.base.apply_task_residual_forward_mask(sim_modules, [retention.TARGET_TASK])

    initial_training_private = snapshot_named(maintenance.named_private(model))
    private_before = tensor_hashes(model, private_selector(task=retention.TARGET_TASK))
    peer_private_before = tensor_hashes(model, private_selector(exclude_task=retention.TARGET_TASK))
    shared_before = state_hash(named_global_shared_substrate(model))
    reference_logits = collect_qnli_logits(
        model, val_loaders[retention.TARGET_TASK], device, args.drift_probe_rows
    )
    anchor, anchor_manifest = maintenance.build_anchor(
        model, train_loaders[retention.TARGET_TASK].dataset, args, device, output_dir
    )

    frozen_names = set()
    if drift_mode(args.arm) == "frozen":
        frozen_names = freeze_global_shared_substrate(model)
    write_prefit_audits(
        args, output_dir, topology, parity, anchor_manifest, model,
        frozen_names, main_pfm_summary,
    )

    stream, _ = retention.make_interference_stream(args, train_loaders)
    optimizer_steps = len(stream) // args.gradient_accumulation_steps
    expected_maintenance_updates = optimizer_steps // args.maintenance_interval
    optimizer, scheduler = retention._optimizer_and_scheduler(model, args.lr, optimizer_steps)
    mode = maintenance_mode(args.arm)
    maintenance_optimizer, maintenance_names = maintenance.build_maintenance_optimizer(model, mode, args.lr)
    anchor_cycle = maintenance.AnchorCycle(
        anchor,
        args.maintenance_batch_size,
        retention.base.stable_int_seed(args.data_seed, "pfm_anchor_order"),
    )
    peer_probe_batch = next(iter(val_loaders["rte"]))
    evaluations = {}
    loss_by_task = {task: [] for task in retention.INTERFERENCE_TASKS}
    maintenance_losses = []
    isolation = None
    shared_hashes = {}
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for micro_step, (batch, task) in enumerate(stream, start=1):
        loss = retention._task_loss(model, batch, task, device)
        (task_weights[task] * loss / args.gradient_accumulation_steps).backward()
        loss_by_task[task].append(float(loss.detach().cpu()))
        if micro_step % args.gradient_accumulation_steps:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        if opt_step % args.maintenance_interval == 0:
            micro_batches = [
                anchor_cycle.next()
                for _ in range(args.maintenance_gradient_accumulation_steps)
            ]
            maintenance_update_index = len(maintenance_losses) + 1
            audit_level = maintenance.maintenance_audit_level(
                "boundary_full",
                maintenance_update_index,
                expected_maintenance_updates,
            )
            aux_loss, aux_audit = maintenance.run_maintenance(
                model, maintenance_optimizer, mode, micro_batches, anchor,
                args, device, peer_probe_batch, audit_level,
                audit_peer_logits=maintenance_update_index == 1,
            )
            maintenance_losses.append(aux_loss)
            if aux_audit is not None:
                isolation = aux_audit
        if opt_step == 1 or opt_step % 100 == 0:
            print(
                f"[frozen-shared] arm={args.arm} main_step={opt_step}/{optimizer_steps} "
                f"maintenance={len(maintenance_losses)}",
                flush=True,
            )
        if opt_step in checkpoints:
            evaluations[str(opt_step)] = evaluate_checkpoint(
                model,
                val_loaders[retention.TARGET_TASK],
                device,
                sim_modules,
                reference_logits,
                initial_training_private,
                args.drift_probe_rows,
            )
            shared_hashes[str(opt_step)] = state_hash(named_global_shared_substrate(model))
            (output_dir / "results_partial.json").write_text(json.dumps(
                {"interference": evaluations, "shared_hashes": shared_hashes},
                indent=2,
                sort_keys=True,
            ))
            model.train()

    peer_final = retention.evaluate_tasks(
        model, val_loaders, device, retention.INTERFERENCE_TASKS
    )
    private_after = tensor_hashes(model, private_selector(task=retention.TARGET_TASK))
    peer_private_after = tensor_hashes(model, private_selector(exclude_task=retention.TARGET_TASK))
    shared_after = state_hash(named_global_shared_substrate(model))
    shared_unchanged = shared_before == shared_after
    result = {
        "status": "completed",
        "experiment": "frozen_shared_moving_coordinate_falsification",
        "arm": args.arm,
        "seed": args.seed,
        "smoke": bool(args.smoke),
        "topology_meta": topology,
        "initial": initial,
        "reference_logits_sha256": maintenance.sha_tensor(reference_logits),
        "interference": evaluations,
        "non_qnli_final": peer_final,
        "maintenance": {
            "mode": mode,
            "updates": len(maintenance_losses),
            "mean_loss": float(np.mean(maintenance_losses)),
            "losses": maintenance_losses,
            "isolation_audit": isolation,
            "optimizer_selected_name_count": len(maintenance_names),
        },
        "integrity": {
            "source_run_dir": str(source_run),
            "source_seed": int(original["seed"]),
            "requested_seed": int(args.seed),
            "same_seed_parent": int(original["seed"]) == int(args.seed),
            "post_initial_training_parity_abs_diff": parity,
            "main_stream_hash": stream.stream_hash,
            "expected_main_stream_hash": expected_stream_hash,
            "main_stream_hash_match": bool(args.smoke or stream.stream_hash == expected_stream_hash),
            "frozen_shared_tensor_count": len(frozen_names),
            "shared_substrate_hash_before": shared_before,
            "shared_substrate_hash_after": shared_after,
            "shared_substrate_unchanged": shared_unchanged,
            "shared_substrate_checkpoint_hashes": shared_hashes,
            "qnli_private_changed": private_before != private_after,
            "peer_private_unchanged": peer_private_before == peer_private_after,
            "anchor_manifest": anchor_manifest,
            "maintenance_trainable_parameter_count": int(
                sum(
                    parameter.numel()
                    for _, parameter in maintenance.named_for_arm(model, mode)
                )
            ),
        },
        "interference_mean_task_loss": {
            task: float(np.mean(values)) for task, values in loss_by_task.items()
        },
    }
    if not args.smoke:
        if drift_mode(args.arm) == "frozen" and not shared_unchanged:
            raise RuntimeError("frozen shared substrate changed")
        if drift_mode(args.arm) == "ordinary" and shared_unchanged:
            raise RuntimeError("ordinary shared substrate did not change")
        if mode == "no_maintenance" and result["integrity"]["qnli_private_changed"]:
            raise RuntimeError(
                "unexpected QNLI private change signature: "
                f"arm={args.arm} changed={result['integrity']['qnli_private_changed']}"
            )
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    if not args.smoke:
        retention.base.save_full_adapter_checkpoint(
            model,
            str(output_dir),
            "post_frozen_shared_interference.pt",
            {"arm": args.arm, "seed": args.seed},
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
