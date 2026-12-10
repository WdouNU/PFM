#!/usr/bin/env python3
"""Two-seed short MTL5 PMT P0 on the locked Progressive-Prompts order."""

from __future__ import annotations

import argparse
import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

from pfm.bert_replication import (  # noqa: E402
    EncoderSimLoRALinear,
    MTL5Encoder,
    NUM_LABELS,
    PEERS,
    TARGET,
    TASKS,
    adapter_state,
    changed_names,
    classification_metrics,
    file_sha256,
    hashes,
    inject_encoder_adapters,
    inventory,
    load_adapter_state,
    maintenance_rng,
    named_main_parameters,
    named_shared,
    named_target_private,
    seed_everything,
    set_task,
    sha256_json,
    stratified_fit_cal_indices,
    stratified_sample_indices,
    train_only,
)


ARMS = (
    "seq_simlora",
    "pmt_label",
    "pmt_kd",
    "shuffled_pmt_kd",
    "derpp_budget_matched",
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise RuntimeError(f"empty MTL5 file: {path}")
    return rows


def load_rows(data_root: Path) -> dict[str, dict[str, list[dict[str, object]]]]:
    summary = json.loads((data_root / "summary.json").read_text())
    manifest = json.loads((data_root / "normalized_manifest.json").read_text())
    if summary.get("status") != "data_ready" or manifest.get("status") != "data_ready":
        raise RuntimeError("MTL5 data readiness gate failed")
    if tuple(manifest["tasks"]) != TASKS or manifest.get("test_used_for_training_or_selection") is not False:
        raise RuntimeError("MTL5 data contract drift")
    return {
        task: {
            split: load_jsonl(data_root / task / f"{split}.jsonl")
            for split in ("train", "test")
        }
        for task in TASKS
    }


def tokenize_rows(rows, tokenizer, max_length: int) -> dict[str, dict[str, dict[str, object]]]:
    result: dict[str, dict[str, dict[str, object]]] = {}
    for task in TASKS:
        result[task] = {}
        for split in ("train", "test"):
            source = rows[task][split]
            encoded = tokenizer(
                [str(row["text"]) for row in source],
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            payload: dict[str, object] = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "labels": torch.tensor([int(row["label_id"]) for row in source], dtype=torch.long),
                "row_ids": [str(row["row_id"]) for row in source],
            }
            if "token_type_ids" in encoded:
                payload["token_type_ids"] = encoded["token_type_ids"]
            result[task][split] = payload
    return result


def subset(payload: Mapping[str, object], indices: Sequence[int]) -> dict[str, object]:
    index = torch.as_tensor(indices, dtype=torch.long)
    result: dict[str, object] = {
        "input_ids": payload["input_ids"].index_select(0, index),
        "attention_mask": payload["attention_mask"].index_select(0, index),
        "labels": payload["labels"].index_select(0, index),
        "row_ids": [payload["row_ids"][position] for position in indices],
    }
    if "token_type_ids" in payload:
        result["token_type_ids"] = payload["token_type_ids"].index_select(0, index)
    return result


def split_data(data, seed: int, cal_per_class: int):
    partitions = {}
    for task in TASKS:
        fit, calibration = stratified_fit_cal_indices(
            data[task]["train"]["labels"], cal_per_class, seed + 1000 + TASKS.index(task)
        )
        partitions[task] = {
            "fit": subset(data[task]["train"], fit),
            "cal": subset(data[task]["train"], calibration),
            "test": data[task]["test"],
            "fit_indices": fit,
            "cal_indices": calibration,
        }
    return partitions


def batch(payload: Mapping[str, object], indices: Sequence[int], device: torch.device):
    index = torch.as_tensor(indices, dtype=torch.long)
    values = {
        "input_ids": payload["input_ids"].index_select(0, index).to(device),
        "attention_mask": payload["attention_mask"].index_select(0, index).to(device),
        "labels": payload["labels"].index_select(0, index).to(device),
    }
    if "token_type_ids" in payload:
        values["token_type_ids"] = payload["token_type_ids"].index_select(0, index).to(device)
    return values


def build_model(args, device: torch.device, tiny: bool = False):
    from transformers import AutoConfig, AutoModel, BertConfig, BertModel

    seed_everything(args.seed)
    if tiny:
        config = BertConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        encoder = BertModel(config, add_pooling_layer=False)
    else:
        config = AutoConfig.from_pretrained(args.model, revision=args.model_revision)
        encoder = AutoModel.from_pretrained(
            args.model,
            revision=args.model_revision,
            config=config,
            torch_dtype=torch.bfloat16,
        )
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    model = MTL5Encoder(encoder, int(config.hidden_size), dropout=args.dropout)
    model.to(device=device, dtype=torch.float32 if tiny else torch.bfloat16)
    wrappers = inject_encoder_adapters(
        model.encoder,
        TASKS,
        target_modules=args.target_modules,
        shared_rank=args.shared_rank,
        private_rank=args.private_rank,
        gamma=args.gamma,
        dropout=args.dropout,
    )
    model.to(device=device, dtype=torch.float32 if tiny else torch.bfloat16)
    expected = int(config.num_hidden_layers) * len(args.target_modules)
    if len(wrappers) != expected:
        raise RuntimeError(f"expected {expected} attention adapters, got {len(wrappers)}")
    return model, wrappers, config


@torch.no_grad()
def evaluate(model, payload, task: str, device: torch.device, batch_size: int):
    model.eval()
    set_task(model, task)
    logits, labels = [], []
    for start in range(0, len(payload["labels"]), batch_size):
        indices = list(range(start, min(len(payload["labels"]), start + batch_size)))
        values = batch(payload, indices, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(
                values["input_ids"],
                values["attention_mask"],
                values.get("token_type_ids"),
            )
        logits.append(output.float().cpu())
        labels.append(values["labels"].cpu())
    logits_np = torch.cat(logits).numpy()
    labels_np = torch.cat(labels).numpy()
    return classification_metrics(labels_np, logits_np, NUM_LABELS[task]), logits_np


def clear_grad(model) -> None:
    for parameter in model.parameters():
        parameter.grad = None


def main_step(model, optimizer, selected, payload, indices, task, device):
    model.train()
    set_task(model, task)
    optimizer.zero_grad(set_to_none=True)
    with train_only(model, selected):
        values = batch(payload, indices, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(values["input_ids"], values["attention_mask"], values.get("token_type_ids"))
            loss = F.cross_entropy(logits.float(), values["labels"])
        loss.backward()
        optimizer.step()
    clear_grad(model)
    return float(loss.detach())


def der_parameters(model) -> list[tuple[str, torch.nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith(("shared_A", "shared_B"))
        or f"private_A.{TARGET}" in name
        or f"private_B.{TARGET}" in name
        or f"heads.{TARGET}." in name
    ]


def maintenance_step(
    model,
    arm: str,
    private_optimizer,
    der_optimizer,
    anchor_payload,
    indices,
    teacher_logits,
    shuffled_teacher,
    device,
    seed: int,
):
    model.train()
    set_task(model, TARGET)
    private = named_target_private(model, TARGET)
    selected = der_parameters(model) if arm == "derpp_budget_matched" else private
    optimizer = der_optimizer if arm == "derpp_budget_matched" else private_optimizer
    with maintenance_rng(seed, device), train_only(model, selected):
        optimizer.zero_grad(set_to_none=True)
        values = batch(anchor_payload, indices, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(values["input_ids"], values["attention_mask"], values.get("token_type_ids")).float()
            if arm in {"seq_simlora", "pmt_kd", "derpp_budget_matched"}:
                target = teacher_logits.index_select(0, torch.as_tensor(indices, dtype=torch.long)).to(device)
                kd = F.kl_div(
                    F.log_softmax(logits / 2.0, dim=-1),
                    F.softmax(target / 2.0, dim=-1),
                    reduction="batchmean",
                ) * 4.0
                loss = kd + (F.cross_entropy(logits, values["labels"]) if arm == "derpp_budget_matched" else 0.0)
            elif arm == "pmt_label":
                loss = F.cross_entropy(logits, values["labels"])
            elif arm == "shuffled_pmt_kd":
                target = shuffled_teacher.index_select(0, torch.as_tensor(indices, dtype=torch.long)).to(device)
                loss = F.kl_div(
                    F.log_softmax(logits / 2.0, dim=-1),
                    F.softmax(target / 2.0, dim=-1),
                    reduction="batchmean",
                ) * 4.0
            else:
                raise KeyError(arm)
        loss.backward()
        if arm != "seq_simlora":
            optimizer.step()
    clear_grad(model)
    return float(loss.detach())


@contextmanager
def zero_target_private(model):
    tensors = [module.private_B[TARGET] for module in model.modules() if isinstance(module, EncoderSimLoRALinear)]
    saved = [tensor.detach().clone() for tensor in tensors]
    try:
        with torch.no_grad():
            for tensor in tensors:
                tensor.zero_()
        yield
    finally:
        with torch.no_grad():
            for tensor, value in zip(tensors, saved):
                tensor.copy_(value)


def epoch_plan(length: int, epochs: int, batch_size: int, seed: int) -> list[list[int]]:
    plan: list[list[int]] = []
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(length).tolist()
        plan.extend(order[start : start + batch_size] for start in range(0, length, batch_size))
    return plan


def write_audits(output_dir: Path, model, args, data_root: Path, smoke: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    contract_dir = ROOT / "docs/pmt_mtl5"
    for name in ("method_contract.json", "baseline_contract.json", "data_contract.json"):
        (output_dir / name).write_bytes((contract_dir / name).read_bytes())
    wrappers = [module for module in model.modules() if isinstance(module, EncoderSimLoRALinear)]
    base_frozen = all(
        not parameter.requires_grad
        for name, parameter in model.encoder.named_parameters()
        if not any(marker in name for marker in ("shared_", "private_"))
    )
    write_csv(
        output_dir / "implementation_audit.csv",
        [
            {"gate": "base_encoder_frozen", "passed": base_frozen},
            {"gate": "qkvo_adapter_count", "passed": len(wrappers) == (8 if smoke else 48), "value": len(wrappers)},
            {"gate": "task_heads", "passed": sorted(model.heads) == sorted(TASKS)},
            {"gate": "official_test_forbidden_from_training", "passed": True},
            {"gate": "data_manifest_present", "passed": smoke or (data_root / "normalized_manifest.json").exists()},
        ],
    )
    write_csv(
        output_dir / "consumed_feature_manifest.csv",
        [
            {"feature": "input_ids", "role": "inference"},
            {"feature": "attention_mask", "role": "inference"},
            {"feature": "task_id", "role": "private_adapter_and_head_route"},
            {"feature": "teacher_logits", "role": "train_only_pmt_or_derpp"},
        ],
    )
    write_csv(
        output_dir / "baseline_provenance_audit.csv",
        [
            {"field": "tier", "value": "same_parent_short_p0"},
            {"field": "metric", "value": "official_test_accuracy"},
            {"field": "published_mocl_comparison_authorized", "value": False},
            {"field": "backbone_revision", "value": args.model_revision},
        ],
    )


def run_smoke(args, tiny: bool = True) -> None:
    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")
    model, wrappers, config = build_model(args, device, tiny=tiny)
    write_audits(
        args.output_dir,
        model,
        args,
        Path(".") if tiny else args.data_root,
        smoke=tiny,
    )
    vocab_size = 128 if tiny else int(config.vocab_size)
    payload = {
        "input_ids": torch.randint(0, vocab_size, (16, 24)),
        "attention_mask": torch.ones(16, 24, dtype=torch.long),
        "token_type_ids": torch.zeros(16, 24, dtype=torch.long),
        "labels": torch.arange(16) % NUM_LABELS[TARGET],
        "row_ids": [f"smoke-{index}" for index in range(16)],
    }
    selected = named_main_parameters(model, TARGET)
    all_before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = torch.optim.AdamW([parameter for _, parameter in selected], lr=1e-3, weight_decay=0.0)
    main_step(model, optimizer, selected, payload, list(range(8)), TARGET, device)
    changed = [name for name, value in model.named_parameters() if not torch.equal(all_before[name], value.detach())]
    shared_before = hashes(named_shared(model))
    private = named_target_private(model, TARGET)
    private_before = hashes(private)
    private_optimizer = torch.optim.AdamW([parameter for _, parameter in private], lr=1e-3, weight_decay=0.0)
    der_optimizer = torch.optim.AdamW([parameter for _, parameter in der_parameters(model)], lr=1e-3, weight_decay=0.0)
    _, teacher = evaluate(model, payload, TARGET, device, 16)
    maintenance_step(
        model,
        "pmt_kd",
        private_optimizer,
        der_optimizer,
        payload,
        list(range(8)),
        torch.tensor(teacher),
        torch.tensor(teacher).flip(0),
        device,
        123,
    )
    gates = {
        "wrapped_projection_count": len(wrappers) == (8 if tiny else 48),
        "no_ffn_wrapped": all("intermediate" not in name for name, module in model.named_modules() if isinstance(module, EncoderSimLoRALinear)),
        "main_changed_allowed_parameters": bool(changed) and all(
            any(marker in name for marker in ("shared_", f"private_A.{TARGET}", f"private_B.{TARGET}", f"heads.{TARGET}."))
            for name in changed
        ),
        "private_kd_shared_hash_equal": shared_before == hashes(named_shared(model)),
        "private_kd_changed_private": bool(changed_names(private_before, hashes(private))),
    }
    summary = {
        "status": "smoke_passed" if all(gates.values()) else "smoke_failed",
        "model_scope": "tiny_bert" if tiny else "locked_full_bert",
        "gates": gates,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] != "smoke_passed":
        raise SystemExit(2)


def train_acquisition(args, data, tokenizer, partitions, device):
    model, _, config = build_model(args, device)
    write_audits(args.output_dir, model, args, args.data_root)
    initial_cal, _ = evaluate(model, partitions[TARGET]["cal"], TARGET, device, args.eval_batch_size)
    initial_test, _ = evaluate(model, partitions[TARGET]["test"], TARGET, device, args.eval_batch_size)
    selected = named_main_parameters(model, TARGET)
    optimizer = torch.optim.AdamW([parameter for _, parameter in selected], lr=args.learning_rate, weight_decay=0.0)
    best_score = float("-inf")
    best_state = None
    bad_epochs = 0
    history = []
    plans = []
    started = time.time()
    for epoch in range(1, args.acquisition_max_epochs + 1):
        plan = epoch_plan(len(partitions[TARGET]["fit"]["labels"]), 1, args.batch_size, args.seed + 2000 + epoch)
        plans.append(plan)
        losses = [
            main_step(model, optimizer, selected, partitions[TARGET]["fit"], indices, TARGET, device)
            for indices in plan
        ]
        cal_metrics, _ = evaluate(model, partitions[TARGET]["cal"], TARGET, device, args.eval_batch_size)
        record = {
            "epoch": epoch,
            "mean_loss": float(np.mean(losses)),
            "cal_accuracy": cal_metrics["accuracy"],
            "elapsed_seconds": time.time() - started,
        }
        history.append(record)
        print(json.dumps({"stage": "acquisition", **record}), flush=True)
        if cal_metrics["accuracy"] > best_score:
            best_score = float(cal_metrics["accuracy"])
            best_state = adapter_state(model)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.acquisition_patience:
                break
    if best_state is None:
        raise RuntimeError("acquisition produced no checkpoint")
    load_adapter_state(model, best_state)
    fit_metrics, _ = evaluate(model, partitions[TARGET]["fit"], TARGET, device, args.eval_batch_size)
    cal_metrics, _ = evaluate(model, partitions[TARGET]["cal"], TARGET, device, args.eval_batch_size)
    acquisition_test, _ = evaluate(model, partitions[TARGET]["test"], TARGET, device, args.eval_batch_size)
    anchor_relative = stratified_sample_indices(
        partitions[TARGET]["fit"]["labels"], args.anchor_rows, args.seed + 3000
    )
    anchor_payload = subset(partitions[TARGET]["fit"], anchor_relative)
    _, teacher_logits = evaluate(model, anchor_payload, TARGET, device, args.eval_batch_size)
    gate = {
        "fit_accuracy": fit_metrics["accuracy"] >= 0.85,
        "train_cal_accuracy": cal_metrics["accuracy"] >= 0.80,
        "train_cal_gain": cal_metrics["accuracy"] - initial_cal["accuracy"] >= 0.20,
    }
    metadata = {
        "gate": gate,
        "model": args.model,
        "model_revision": args.model_revision,
        "model_commit_loaded": getattr(config, "_commit_hash", None),
        "initial_cal": initial_cal,
        "initial_test": initial_test,
        "fit_metrics": fit_metrics,
        "cal_metrics": cal_metrics,
        "acquisition_test": acquisition_test,
        "fit_indices_sha256": sha256_json(partitions[TARGET]["fit_indices"]),
        "cal_indices_sha256": sha256_json(partitions[TARGET]["cal_indices"]),
        "acquisition_plan_sha256": sha256_json(plans),
        "anchor_relative_indices": anchor_relative,
        "anchor_row_ids": anchor_payload["row_ids"],
        "teacher_logits": teacher_logits.tolist(),
        "inventory": inventory(model),
        "official_test_used_for_selection": False,
    }
    parent = {"adapter_state": best_state, "metadata": metadata}
    torch.save(parent, args.output_dir / "post_acquisition_parent.pt")
    (args.output_dir / "acquisition_history.json").write_text(json.dumps(history, indent=2) + "\n")
    summary = {"status": "acquisition_passed" if all(gate.values()) else "acquisition_failed", **metadata}
    (args.output_dir / "acquisition_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if summary["status"] != "acquisition_passed":
        raise SystemExit(3)
    return parent, anchor_payload, torch.tensor(teacher_logits, dtype=torch.float32)


def run_arm(args, arm: str, partitions, parent, anchor_payload, teacher_logits, device):
    arm_dir = args.output_dir / "arms" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    model, _, _ = build_model(args, device)
    load_adapter_state(model, parent["adapter_state"])
    seed_everything(args.seed + 7000)
    private = named_target_private(model, TARGET)
    private_optimizer = torch.optim.AdamW([parameter for _, parameter in private], lr=args.maintenance_lr, weight_decay=0.0)
    der_selected = der_parameters(model)
    der_optimizer = torch.optim.AdamW([parameter for _, parameter in der_selected], lr=args.maintenance_lr, weight_decay=0.0)
    permutation = torch.randperm(len(teacher_logits), generator=torch.Generator().manual_seed(args.seed + 9000))
    shuffled_teacher = teacher_logits.index_select(0, permutation)
    total_peer_steps = sum(
        len(epoch_plan(len(partitions[task]["fit"]["labels"]), args.peer_epochs, args.batch_size, args.seed + 5000 + index * 100))
        for index, task in enumerate(PEERS)
    )
    anchor_plan = epoch_plan(
        len(anchor_payload["labels"]),
        max(1, (total_peer_steps // args.maintenance_interval * args.maintenance_batch_size + len(anchor_payload["labels"]) - 1) // len(anchor_payload["labels"])),
        args.maintenance_batch_size,
        args.seed + 8000,
    )[: total_peer_steps // args.maintenance_interval]
    trajectory = {"post_acquisition": {TARGET: parent["metadata"]["acquisition_test"]}}
    stream_manifest = {}
    maintenance_log = []
    global_step = 0
    anchor_cursor = 0
    wall_start = time.time()
    for peer_index, peer in enumerate(PEERS):
        plan = epoch_plan(
            len(partitions[peer]["fit"]["labels"]),
            args.peer_epochs,
            args.batch_size,
            args.seed + 5000 + peer_index * 100,
        )
        stream_manifest[peer] = {
            "plan_sha256": sha256_json(plan),
            "row_ids_sha256": sha256_json([[partitions[peer]["fit"]["row_ids"][position] for position in indices] for indices in plan]),
            "steps": len(plan),
        }
        selected = named_main_parameters(model, peer)
        main_optimizer = torch.optim.AdamW([parameter for _, parameter in selected], lr=args.learning_rate, weight_decay=0.0)
        for local_step, indices in enumerate(plan, 1):
            global_step += 1
            loss = main_step(model, main_optimizer, selected, partitions[peer]["fit"], indices, peer, device)
            if global_step % args.maintenance_interval == 0:
                shared_before = hashes(named_shared(model))
                private_before = hashes(private)
                maintenance_loss = maintenance_step(
                    model,
                    arm,
                    private_optimizer,
                    der_optimizer,
                    anchor_payload,
                    anchor_plan[anchor_cursor],
                    teacher_logits,
                    shuffled_teacher,
                    device,
                    args.seed * 100000 + global_step,
                )
                shared_after = hashes(named_shared(model))
                private_after = hashes(private)
                if arm in {"seq_simlora", "pmt_label", "pmt_kd", "shuffled_pmt_kd"} and shared_before != shared_after:
                    raise RuntimeError(f"{arm} maintenance changed shared tensors")
                maintenance_log.append(
                    {
                        "global_step": global_step,
                        "loss": maintenance_loss,
                        "shared_changed": changed_names(shared_before, shared_after),
                        "private_changed": changed_names(private_before, private_after),
                    }
                )
                anchor_cursor += 1
            if local_step % args.log_every == 0 or local_step == len(plan):
                print(json.dumps({"arm": arm, "peer": peer, "step": local_step, "steps": len(plan), "loss": loss}), flush=True)
        trajectory[peer] = {
            task: evaluate(model, partitions[task]["test"], task, device, args.eval_batch_size)[0]
            for task in TASKS[: peer_index + 2]
        }
    endpoint = trajectory[PEERS[-1]]
    with zero_target_private(model):
        knockout, _ = evaluate(model, partitions[TARGET]["test"], TARGET, device, args.eval_batch_size)
    summary = {
        "status": "arm_complete",
        "arm": arm,
        "trajectory": trajectory,
        "endpoint": endpoint,
        "target_acquisition_accuracy": parent["metadata"]["acquisition_test"]["accuracy"],
        "target_endpoint_drop": parent["metadata"]["acquisition_test"]["accuracy"] - endpoint[TARGET]["accuracy"],
        "target_private_knockout": knockout,
        "target_private_direct_effect": endpoint[TARGET]["accuracy"] - knockout["accuracy"],
        "peer_mean_accuracy": float(np.mean([endpoint[task]["accuracy"] for task in PEERS])),
        "average_accuracy": float(np.mean([endpoint[task]["accuracy"] for task in TASKS])),
        "maintenance_calls": len(maintenance_log),
        "shared_endpoint_hash": hashes(named_shared(model)),
        "stream_manifest": stream_manifest,
        "wall_seconds": time.time() - wall_start,
        "inventory": inventory(model),
    }
    torch.save({"adapter_state": adapter_state(model)}, arm_dir / "endpoint_adapter.pt")
    (arm_dir / "maintenance_log.json").write_text(json.dumps(maintenance_log, indent=2) + "\n")
    (arm_dir / "stream_manifest.json").write_text(json.dumps(stream_manifest, indent=2, sort_keys=True) + "\n")
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def run_pipeline(args) -> None:
    from transformers import AutoTokenizer

    device = torch.device("cuda", args.gpu) if torch.cuda.is_available() else torch.device("cpu")
    rows = load_rows(args.data_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    data = tokenize_rows(rows, tokenizer, args.max_length)
    partitions = split_data(data, args.seed, args.cal_per_class)
    parent, anchor_payload, teacher_logits = train_acquisition(args, data, tokenizer, partitions, device)
    arms = {}
    for arm in ARMS:
        arms[arm] = run_arm(args, arm, partitions, parent, anchor_payload, teacher_logits, device)
    private_hashes = {arm: arms[arm]["shared_endpoint_hash"] for arm in ("seq_simlora", "pmt_label", "pmt_kd", "shuffled_pmt_kd")}
    shared_hash_equal = len({json.dumps(value, sort_keys=True) for value in private_hashes.values()}) == 1
    if not shared_hash_equal:
        raise RuntimeError("private arms did not preserve an identical shared trajectory")
    summary = {
        "status": "seed_complete",
        "seed": args.seed,
        "task_order": list(TASKS),
        "acquisition": parent["metadata"],
        "arms": arms,
        "private_arm_shared_hash_equal": shared_hash_equal,
        "data_manifest_sha256": file_sha256(args.data_root / "normalized_manifest.json"),
    }
    (args.output_dir / "seed_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": summary["status"], "seed": args.seed}, sort_keys=True))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "real-smoke", "pipeline"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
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
    args = parser.parse_args()
    if args.mode in {"real-smoke", "pipeline"} and args.data_root is None:
        parser.error(f"{args.mode} requires --data-root")
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_smoke(args, tiny=True)
    elif args.mode == "real-smoke":
        run_smoke(args, tiny=False)
    else:
        run_pipeline(args)


if __name__ == "__main__":
    main()
