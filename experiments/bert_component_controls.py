#!/usr/bin/env python3
"""Second-topology causal closure for MTL5 private functional maintenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from experiments.bert_replication import (
    batch,
    build_model,
    epoch_plan,
    evaluate,
    load_rows,
    main_step,
    maintenance_step,
    split_data,
    subset,
    tokenize_rows,
    train_acquisition,
)
from pfm.bert_replication import (
    EncoderSimLoRALinear,
    PEERS,
    TARGET,
    TASKS,
    adapter_state,
    changed_names,
    file_sha256,
    hashes,
    load_adapter_state,
    named_main_parameters,
    named_shared,
    named_target_private,
    seed_everything,
    sha256_json,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT_ROOT = ROOT / "docs" / "pfm_mtl5_second_parent_causal"
ARMS = ("normal_noop", "normal_pfm_kd", "frozen_noop", "frozen_pfm_kd")


def is_pfm_arm(arm: str) -> bool:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return arm in {"normal_pfm_kd", "frozen_pfm_kd"}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().float().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def state_hashes(state: Mapping[str, torch.Tensor], names: Iterable[str] | None = None) -> dict[str, str]:
    selected = sorted(state) if names is None else sorted(names)
    return {name: tensor_sha256(state[name]) for name in selected}


def load_torch(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def copy_contracts(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("method_contract.json", "baseline_contract.json", "data_contract.json"):
        (output_dir / name).write_bytes((CONTRACT_ROOT / name).read_bytes())


def topology_audit(model: torch.nn.Module) -> dict[str, object]:
    wrappers = [module for module in model.modules() if isinstance(module, EncoderSimLoRALinear)]
    names = [name for name, _ in model.named_parameters()]
    return {
        "wrapper_count": len(wrappers),
        "has_single_shared_lora": bool(wrappers)
        and all(hasattr(module, "shared_A") and hasattr(module, "shared_B") for module in wrappers),
        "has_hard_routed_private_lora": bool(wrappers)
        and all(set(module.private_A) == set(TASKS) and set(module.private_B) == set(TASKS) for module in wrappers),
        "has_expert_bank": any("expert" in name.lower() for name in names),
        "has_lambda_mixing": any("lambda" in name.lower() or "mixing" in name.lower() for name in names),
    }


def target_head_named(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if f"heads.{TARGET}." in name
    ]


def peer_only_parameters(model: torch.nn.Module, task: str) -> list[tuple[str, torch.nn.Parameter]]:
    if task == TARGET or task not in PEERS:
        raise ValueError(f"peer-only selection requires a peer task, got {task}")
    selected = [
        (name, parameter)
        for name, parameter in named_main_parameters(model, task)
        if not name.endswith(("shared_A", "shared_B"))
    ]
    names = [name for name, _ in selected]
    if not selected:
        raise RuntimeError("empty frozen-shared peer parameter set")
    if any(f"private_A.{TARGET}" in name or f"private_B.{TARGET}" in name or f"heads.{TARGET}." in name for name in names):
        raise RuntimeError("frozen-shared peer update selected target-specific parameters")
    if any(name.endswith(("shared_A", "shared_B")) for name in names):
        raise RuntimeError("frozen-shared peer update selected shared parameters")
    if not any(f"private_A.{task}" in name or f"private_B.{task}" in name for name in names):
        raise RuntimeError(f"frozen-shared peer update omitted {task} private LoRA")
    if not any(f"heads.{task}." in name for name in names):
        raise RuntimeError(f"frozen-shared peer update omitted {task} head")
    return selected


def prepare_data(args):
    from transformers import AutoTokenizer

    rows = load_rows(args.data_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    data = tokenize_rows(rows, tokenizer, args.max_length)
    return split_data(data, args.seed, args.cal_per_class)


def load_source(args, partitions):
    parent_path = args.source_dir / "post_acquisition_parent.pt"
    summary_path = args.source_dir / "acquisition_summary.json"
    if not parent_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(f"missing source parent or summary under {args.source_dir}")
    parent = load_torch(parent_path)
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "acquisition_passed" or not all(summary.get("gate", {}).values()):
        raise RuntimeError("source competence gate did not pass")
    metadata = parent.get("metadata", {})
    if metadata.get("fit_indices_sha256") != sha256_json(partitions[TARGET]["fit_indices"]):
        raise RuntimeError("source fit split does not match reconstructed seed split")
    if metadata.get("cal_indices_sha256") != sha256_json(partitions[TARGET]["cal_indices"]):
        raise RuntimeError("source train-cal split does not match reconstructed seed split")
    anchor_indices = [int(value) for value in metadata["anchor_relative_indices"]]
    anchor_payload = subset(partitions[TARGET]["fit"], anchor_indices)
    if anchor_payload["row_ids"] != metadata["anchor_row_ids"]:
        raise RuntimeError("source anchor row identities do not match reconstructed rows")
    teacher = torch.tensor(metadata["teacher_logits"], dtype=torch.float32)
    if len(teacher) != len(anchor_payload["labels"]):
        raise RuntimeError("source teacher and anchor lengths differ")
    return parent, anchor_payload, teacher, {
        "parent_path": str(parent_path),
        "parent_sha256": file_sha256(parent_path),
        "acquisition_summary_path": str(summary_path),
        "acquisition_summary_sha256": file_sha256(summary_path),
    }


def write_runtime_audits(output_dir: Path, model, args, source_provenance: Mapping[str, object]) -> None:
    copy_contracts(output_dir)
    topology = topology_audit(model)
    implementation_rows = [
        {"gate": "single_shared_lora", "passed": topology["has_single_shared_lora"], "value": topology["wrapper_count"]},
        {"gate": "hard_routed_private_lora", "passed": topology["has_hard_routed_private_lora"]},
        {"gate": "no_expert_bank", "passed": not topology["has_expert_bank"]},
        {"gate": "no_lambda_mixing", "passed": not topology["has_lambda_mixing"]},
        {"gate": "agnews_absent_from_peer_stream", "passed": TARGET not in PEERS},
        {"gate": "source_parent_bound", "passed": bool(source_provenance.get("parent_sha256"))},
    ]
    if not all(bool(row["passed"]) for row in implementation_rows):
        raise RuntimeError(f"implementation audit failed: {implementation_rows}")
    write_csv(output_dir / "implementation_audit.csv", implementation_rows)
    write_csv(
        output_dir / "consumed_feature_manifest.csv",
        [
            {"feature_or_tensor": "input_ids", "role": "inference", "stage": "inference", "consumed_by_final_model": True, "compression_type": "none"},
            {"feature_or_tensor": "attention_mask", "role": "inference", "stage": "inference", "consumed_by_final_model": True, "compression_type": "none"},
            {"feature_or_tensor": "task_id", "role": "private_adapter_and_head_route", "stage": "inference", "consumed_by_final_model": True, "compression_type": "none"},
            {"feature_or_tensor": "acquisition_teacher_logits", "role": "teacher", "stage": "train_only", "consumed_by_final_model": False, "compression_type": "none"},
        ],
    )
    write_csv(
        output_dir / "baseline_provenance_audit.csv",
        [
            {"baseline_id": "normal_noop", "source_artifact": source_provenance.get("parent_path"), "row_universe": "pinned_mtl5_official_test", "split_policy": "seed_stratified_train_only", "metric": "accuracy", "provenance_status": "locked_reproduced_or_pending_seed44", "allowed_claim": "architecture_local_causal_replication"},
            {"baseline_id": "source_parent_hash", "source_artifact": source_provenance.get("parent_path"), "recomputed_value": source_provenance.get("parent_sha256"), "provenance_status": "locked_reproduced", "allowed_claim": "same_parent_pairing"},
        ],
    )


def run_acquisition(args) -> None:
    from transformers import AutoTokenizer

    copy_contracts(args.output_dir)
    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")
    rows = load_rows(args.data_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    data = tokenize_rows(rows, tokenizer, args.max_length)
    partitions = split_data(data, args.seed, args.cal_per_class)
    parent, _, _ = train_acquisition(args, data, tokenizer, partitions, device)
    model, _, _ = build_model(args, device)
    load_adapter_state(model, parent["adapter_state"])
    source = {
        "parent_path": str(args.output_dir / "post_acquisition_parent.pt"),
        "parent_sha256": file_sha256(args.output_dir / "post_acquisition_parent.pt"),
        "acquisition_summary_path": str(args.output_dir / "acquisition_summary.json"),
        "acquisition_summary_sha256": file_sha256(args.output_dir / "acquisition_summary.json"),
    }
    write_runtime_audits(args.output_dir, model, args, source)
    (args.output_dir / "source_ready.json").write_text(
        json.dumps({"status": "source_ready", "seed": args.seed, **source}, indent=2, sort_keys=True) + "\n"
    )


def run_arm(args) -> None:
    if args.arm not in ARMS:
        raise ValueError(args.arm)
    frozen_shared = args.arm.startswith("frozen_")
    apply_pfm = is_pfm_arm(args.arm)
    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")
    partitions = prepare_data(args)
    parent, anchor_payload, teacher_logits, source = load_source(args, partitions)
    model, _, _ = build_model(args, device)
    load_adapter_state(model, parent["adapter_state"])
    write_runtime_audits(args.output_dir, model, args, source)

    seed_everything(args.seed + 7000)
    target_private = named_target_private(model, TARGET)
    target_head = target_head_named(model)
    parent_shared_hash = hashes(named_shared(model))
    parent_private_hash = hashes(target_private)
    parent_head_hash = hashes(target_head)
    private_optimizer = torch.optim.AdamW(
        [parameter for _, parameter in target_private], lr=args.maintenance_lr, weight_decay=0.0
    )
    total_peer_steps = sum(
        len(epoch_plan(len(partitions[task]["fit"]["labels"]), args.peer_epochs, args.batch_size, args.seed + 5000 + index * 100))
        for index, task in enumerate(PEERS)
    )
    expected_calls = total_peer_steps // args.maintenance_interval
    anchor_plan = epoch_plan(
        len(anchor_payload["labels"]),
        max(1, (expected_calls * args.maintenance_batch_size + len(anchor_payload["labels"]) - 1) // len(anchor_payload["labels"])),
        args.maintenance_batch_size,
        args.seed + 8000,
    )[:expected_calls]

    trajectory = {"post_acquisition": {TARGET: parent["metadata"]["acquisition_test"]}}
    stream_manifest: dict[str, dict[str, object]] = {}
    maintenance_log: list[dict[str, object]] = []
    main_parameter_manifest: dict[str, list[str]] = {}
    global_step = 0
    anchor_cursor = 0
    started = time.time()
    stop = False
    for peer_index, peer in enumerate(PEERS):
        plan = epoch_plan(
            len(partitions[peer]["fit"]["labels"]),
            args.peer_epochs,
            args.batch_size,
            args.seed + 5000 + peer_index * 100,
        )
        if args.max_peer_steps is not None:
            remaining = max(0, args.max_peer_steps - global_step)
            plan = plan[:remaining]
        if not plan:
            break
        stream_manifest[peer] = {
            "plan_sha256": sha256_json(plan),
            "row_ids_sha256": sha256_json([[partitions[peer]["fit"]["row_ids"][position] for position in indices] for indices in plan]),
            "steps": len(plan),
            "contains_target_rows": False,
        }
        selected = peer_only_parameters(model, peer) if frozen_shared else named_main_parameters(model, peer)
        main_parameter_manifest[peer] = [name for name, _ in selected]
        optimizer = torch.optim.AdamW([parameter for _, parameter in selected], lr=args.learning_rate, weight_decay=0.0)
        for local_step, indices in enumerate(plan, 1):
            global_step += 1
            loss = main_step(model, optimizer, selected, partitions[peer]["fit"], indices, peer, device)
            if global_step % args.maintenance_interval == 0:
                shared_before = hashes(named_shared(model))
                private_before = hashes(target_private)
                head_before = hashes(target_head)
                maintenance_loss = maintenance_step(
                    model,
                    "pmt_kd" if apply_pfm else "seq_simlora",
                    private_optimizer,
                    private_optimizer,
                    anchor_payload,
                    anchor_plan[anchor_cursor],
                    teacher_logits,
                    teacher_logits.flip(0),
                    device,
                    args.seed * 100000 + global_step,
                )
                shared_after = hashes(named_shared(model))
                private_after = hashes(target_private)
                head_after = hashes(target_head)
                if shared_before != shared_after or head_before != head_after:
                    raise RuntimeError("maintenance changed shared tensors or the target head")
                if not apply_pfm and private_before != private_after:
                    raise RuntimeError("no-op maintenance changed target-private tensors")
                maintenance_log.append(
                    {
                        "global_step": global_step,
                        "loss": maintenance_loss,
                        "shared_changed": changed_names(shared_before, shared_after),
                        "private_changed": changed_names(private_before, private_after),
                        "head_changed": changed_names(head_before, head_after),
                    }
                )
                anchor_cursor += 1
            if local_step % args.log_every == 0 or local_step == len(plan):
                print(json.dumps({"arm": args.arm, "peer": peer, "step": local_step, "steps": len(plan), "loss": loss}), flush=True)
            if args.max_peer_steps is not None and global_step >= args.max_peer_steps:
                stop = True
                break
        trajectory[peer] = {
            task: evaluate(model, partitions[task]["test"], task, device, args.eval_batch_size)[0]
            for task in TASKS[: peer_index + 2]
        }
        if stop:
            break

    endpoint = {
        task: evaluate(model, partitions[task]["test"], task, device, args.eval_batch_size)[0]
        for task in TASKS
    }
    target_metrics, target_logits = evaluate(model, partitions[TARGET]["test"], TARGET, device, args.eval_batch_size)
    shared_end = hashes(named_shared(model))
    private_end = hashes(target_private)
    head_end = hashes(target_head)
    formal = args.max_peer_steps is None
    gates = {
        "simple_parent_topology": not topology_audit(model)["has_expert_bank"] and not topology_audit(model)["has_lambda_mixing"],
        "target_absent_from_peer_stream": TARGET not in PEERS and all(not value["contains_target_rows"] for value in stream_manifest.values()),
        "target_head_unchanged": head_end == parent_head_hash,
        "shared_frozen_exact": (shared_end == parent_shared_hash) if frozen_shared else True,
        "shared_moved_when_enabled": (shared_end != parent_shared_hash) if (not frozen_shared and formal) else True,
        "noop_target_private_unchanged": (private_end == parent_private_hash) if not apply_pfm else True,
        # A normal PFM arm must carry a non-zero repair. With shared frozen,
        # the acquisition teacher may already be matched exactly, so a valid
        # PFM backward can have zero gradient and leave the private tensors fixed.
        "normal_pfm_target_private_changed": (
            private_end != parent_private_hash
        ) if (apply_pfm and not frozen_shared) else True,
        "maintenance_calls_exact": len(maintenance_log) == (expected_calls if formal else global_step // args.maintenance_interval),
    }
    summary = {
        "status": "arm_complete" if all(gates.values()) else "arm_failed",
        "arm": args.arm,
        "seed": args.seed,
        "frozen_shared": frozen_shared,
        "pfm_applied": apply_pfm,
        "source_provenance": source,
        "gates": gates,
        "trajectory": trajectory,
        "endpoint": endpoint,
        "target_acquisition_accuracy": parent["metadata"]["acquisition_test"]["accuracy"],
        "target_endpoint_accuracy": target_metrics["accuracy"],
        "target_endpoint_drop": parent["metadata"]["acquisition_test"]["accuracy"] - target_metrics["accuracy"],
        "maintenance_calls": len(maintenance_log),
        "global_peer_steps": global_step,
        "shared_parent_hash": parent_shared_hash,
        "shared_endpoint_hash": shared_end,
        "target_private_parent_hash": parent_private_hash,
        "target_private_endpoint_hash": private_end,
        "target_head_parent_hash": parent_head_hash,
        "target_head_endpoint_hash": head_end,
        "stream_manifest": stream_manifest,
        "main_parameter_manifest": main_parameter_manifest,
        "wall_seconds": time.time() - started,
        "formal": formal,
    }
    torch.save({"adapter_state": adapter_state(model)}, args.output_dir / "endpoint_adapter.pt")
    np.savez_compressed(
        args.output_dir / "target_predictions.npz",
        logits=target_logits,
        labels=partitions[TARGET]["test"]["labels"].numpy(),
        row_ids=np.asarray(partitions[TARGET]["test"]["row_ids"], dtype=str),
    )
    (args.output_dir / "maintenance_log.json").write_text(json.dumps(maintenance_log, indent=2) + "\n")
    (args.output_dir / "stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if summary["status"] != "arm_complete":
        raise SystemExit(4)


def role_names(state: Mapping[str, torch.Tensor]) -> dict[str, list[str]]:
    shared = sorted(name for name in state if name.endswith(("shared_A", "shared_B")))
    target_private = sorted(name for name in state if f"private_A.{TARGET}" in name or f"private_B.{TARGET}" in name)
    target_head = sorted(name for name in state if f"heads.{TARGET}." in name)
    target_relevant = sorted(set(shared + target_private + target_head))
    other = sorted(set(state) - set(target_relevant))
    if not shared or not target_private or not target_head:
        raise RuntimeError("checkpoint role inventory is incomplete")
    return {
        "shared": shared,
        "target_private": target_private,
        "target_head": target_head,
        "target_relevant": target_relevant,
        "other": other,
    }


def transplant_state(base: Mapping[str, torch.Tensor], donor: Mapping[str, torch.Tensor], names: Sequence[str]) -> dict[str, torch.Tensor]:
    if set(base) != set(donor):
        raise RuntimeError("transplant checkpoints have different tensor inventories")
    result = {name: value.detach().clone() for name, value in base.items()}
    for name in names:
        result[name] = donor[name].detach().clone()
    return result


def evaluate_adapter_state(args, partitions, state: Mapping[str, torch.Tensor], device: torch.device):
    model, _, _ = build_model(args, device)
    load_adapter_state(model, state)
    metrics, logits = evaluate(model, partitions[TARGET]["test"], TARGET, device, args.eval_batch_size)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, logits


def run_transplant(args) -> None:
    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")
    partitions = prepare_data(args)
    parent, _, _, source = load_source(args, partitions)
    noop_payload = load_torch(args.normal_noop_endpoint)
    pfm_payload = load_torch(args.normal_pfm_endpoint)
    acq = parent["adapter_state"]
    noop = noop_payload["adapter_state"]
    pfm = pfm_payload["adapter_state"]
    roles = role_names(acq)
    if set(acq) != set(noop) or set(acq) != set(pfm):
        raise RuntimeError("transplant source inventories differ")

    hash_checks = {
        "acq_noop_target_private_equal": state_hashes(acq, roles["target_private"]) == state_hashes(noop, roles["target_private"]),
        "acq_noop_target_head_equal": state_hashes(acq, roles["target_head"]) == state_hashes(noop, roles["target_head"]),
        "noop_pfm_shared_equal": state_hashes(noop, roles["shared"]) == state_hashes(pfm, roles["shared"]),
        "noop_pfm_target_head_equal": state_hashes(noop, roles["target_head"]) == state_hashes(pfm, roles["target_head"]),
        "noop_pfm_other_equal": state_hashes(noop, roles["other"]) == state_hashes(pfm, roles["other"]),
        "noop_pfm_target_private_changed": state_hashes(noop, roles["target_private"]) != state_hashes(pfm, roles["target_private"]),
    }
    if not all(hash_checks.values()):
        raise RuntimeError(f"component hash gate failed: {hash_checks}")

    variants = {
        "acquisition": acq,
        "normal_noop": noop,
        "normal_pfm": pfm,
        "forward_shared_transplant": transplant_state(acq, noop, roles["shared"]),
        "reverse_shared_transplant": transplant_state(noop, acq, roles["shared"]),
        "private_repair_transplant": transplant_state(noop, pfm, roles["target_private"]),
    }
    metrics: dict[str, dict[str, object]] = {}
    logits: dict[str, np.ndarray] = {}
    for name, state in variants.items():
        metrics[name], logits[name] = evaluate_adapter_state(args, partitions, state, device)
    max_errors = {
        "forward_vs_noop": float(np.max(np.abs(logits["forward_shared_transplant"] - logits["normal_noop"]))),
        "reverse_vs_acquisition": float(np.max(np.abs(logits["reverse_shared_transplant"] - logits["acquisition"]))),
        "private_repair_vs_pfm": float(np.max(np.abs(logits["private_repair_transplant"] - logits["normal_pfm"]))),
    }
    acq_acc = float(metrics["acquisition"]["accuracy"])
    noop_acc = float(metrics["normal_noop"]["accuracy"])
    denominator = acq_acc - noop_acc
    forward_fraction = None if denominator <= 0 else (acq_acc - float(metrics["forward_shared_transplant"]["accuracy"])) / denominator
    reverse_fraction = None if denominator <= 0 else (float(metrics["reverse_shared_transplant"]["accuracy"]) - noop_acc) / denominator
    gates = {
        **hash_checks,
        "harmful_drift_present": denominator >= 0.03,
        "forward_shared_drop_fraction_at_least_0p8": forward_fraction is not None and forward_fraction >= 0.8,
        "reverse_shared_restore_fraction_at_least_0p8": reverse_fraction is not None and reverse_fraction >= 0.8,
        "forward_logits_reproduced": max_errors["forward_vs_noop"] <= 1e-4,
        "reverse_logits_reproduced": max_errors["reverse_vs_acquisition"] <= 1e-4,
        "private_repair_logits_reproduced": max_errors["private_repair_vs_pfm"] <= 1e-4,
    }
    copy_contracts(args.output_dir)
    summary = {
        "status": "transplant_complete" if all(gates.values()) else "transplant_gate_failed",
        "seed": args.seed,
        "source_provenance": source,
        "normal_noop_endpoint": str(args.normal_noop_endpoint),
        "normal_noop_endpoint_sha256": file_sha256(args.normal_noop_endpoint),
        "normal_pfm_endpoint": str(args.normal_pfm_endpoint),
        "normal_pfm_endpoint_sha256": file_sha256(args.normal_pfm_endpoint),
        "role_counts": {name: len(values) for name, values in roles.items()},
        "metrics": metrics,
        "max_logit_errors": max_errors,
        "shared_only_drop_fraction": forward_fraction,
        "reverse_shared_restore_fraction": reverse_fraction,
        "gates": gates,
    }
    np.savez_compressed(
        args.output_dir / "transplant_predictions.npz",
        **{name: value for name, value in logits.items()},
        labels=partitions[TARGET]["test"]["labels"].numpy(),
        row_ids=np.asarray(partitions[TARGET]["test"]["row_ids"], dtype=str),
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if summary["status"] != "transplant_complete":
        raise SystemExit(5)


def run_tiny_smoke(args) -> None:
    device = torch.device("cpu")
    model, _, _ = build_model(args, device, tiny=True)
    topology = topology_audit(model)
    frozen = peer_only_parameters(model, PEERS[0])
    acq = adapter_state(model)
    roles = role_names(acq)
    noop = transplant_state(acq, acq, [])
    pfm = transplant_state(acq, acq, [])
    with torch.no_grad():
        noop[roles["shared"][0]].add_(0.25)
        pfm = transplant_state(noop, noop, [])
        pfm[roles["target_private"][0]].add_(0.125)
    forward = transplant_state(acq, noop, roles["shared"])
    reverse = transplant_state(noop, acq, roles["shared"])
    repair = transplant_state(noop, pfm, roles["target_private"])
    gates = {
        "simple_parent": topology["has_single_shared_lora"] and topology["has_hard_routed_private_lora"],
        "no_experts": not topology["has_expert_bank"],
        "no_mixing": not topology["has_lambda_mixing"],
        "frozen_selector_has_no_shared": not any(name.endswith(("shared_A", "shared_B")) for name, _ in frozen),
        "forward_transplant_exact": state_hashes(forward, roles["shared"]) == state_hashes(noop, roles["shared"]),
        "reverse_transplant_exact": state_hashes(reverse, roles["shared"]) == state_hashes(acq, roles["shared"]),
        "repair_transplant_exact": state_hashes(repair, roles["target_private"]) == state_hashes(pfm, roles["target_private"]),
    }
    copy_contracts(args.output_dir)
    write_csv(args.output_dir / "implementation_audit.csv", [{"gate": key, "passed": value} for key, value in gates.items()])
    write_csv(args.output_dir / "consumed_feature_manifest.csv", [{"feature_or_tensor": "task_id", "role": "hard_route", "stage": "inference", "consumed_by_final_model": True}])
    write_csv(args.output_dir / "baseline_provenance_audit.csv", [{"baseline_id": "tiny_smoke", "provenance_status": "analysis_only", "allowed_claim": "implementation_smoke_only"}])
    summary = {"status": "smoke_passed" if all(gates.values()) else "smoke_failed", "gates": gates, "topology": topology}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if summary["status"] != "smoke_passed":
        raise SystemExit(2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("tiny-smoke", "acquire", "arm", "transplant"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--normal-noop-endpoint", type=Path)
    parser.add_argument("--normal-pfm-endpoint", type=Path)
    parser.add_argument("--model", default="google-bert/bert-base-uncased")
    parser.add_argument("--model-revision", default="86b5e0934494bd15c9632b12f734a8a67f723594")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--target-modules", nargs="+", default=["query", "key", "value", "output"])
    parser.add_argument("--shared-rank", type=int, default=4)
    parser.add_argument("--private-rank", type=int, default=1)
    parser.add_argument("--gamma", type=float, default=0.75)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--maintenance-lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--cal-per-class", type=int, default=128)
    parser.add_argument("--acquisition-max-epochs", type=int, default=10)
    parser.add_argument("--acquisition-patience", type=int, default=3)
    parser.add_argument("--peer-epochs", type=int, default=2)
    parser.add_argument("--anchor-rows", type=int, default=256)
    parser.add_argument("--maintenance-interval", type=int, default=64)
    parser.add_argument("--maintenance-batch-size", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=128)
    parser.add_argument("--max-peer-steps", type=int)
    args = parser.parse_args()
    if args.mode != "tiny-smoke" and args.data_root is None:
        parser.error(f"{args.mode} requires --data-root")
    if args.mode in {"arm", "transplant"} and args.source_dir is None:
        parser.error(f"{args.mode} requires --source-dir")
    if args.mode == "arm" and args.arm is None:
        parser.error("arm mode requires --arm")
    if args.mode == "transplant" and (args.normal_noop_endpoint is None or args.normal_pfm_endpoint is None):
        parser.error("transplant mode requires both normal endpoint checkpoints")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "tiny-smoke":
        run_tiny_smoke(args)
    elif args.mode == "acquire":
        run_acquisition(args)
    elif args.mode == "arm":
        run_arm(args)
    else:
        run_transplant(args)


if __name__ == "__main__":
    main()
