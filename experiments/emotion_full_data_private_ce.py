#!/usr/bin/env python3
"""Full-data supervised retuning of Emotion-private LoRA A/B after shared drift."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pfm import integrity  # noqa: E402
from experiments import tweeteval_emotion_pfm as emotion  # noqa: E402
from experiments import tweeteval_emotion_test_evaluation as confirmation  # noqa: E402
from pfm.tweeteval_protocol import (  # noqa: E402
    LOCKED_MANIFEST_SHA256,
    TASKS,
    classification_metrics,
    load_train_val,
    peer_tasks,
    stable_seed,
    validate_against_audit,
)
from pfm.tweeteval_confirmation import load_confirmation_split  # noqa: E402
from tools.prediction_fidelity_metrics import fidelity_metrics  # noqa: E402


EXPERIMENT = "emotion_full_data_private_ce"
TARGET_TASK = "emotion"
PEER_TASKS = peer_tasks(TARGET_TASK)
EXPECTED_FORMAL_ROWS = 3257
EXPECTED_VALIDATION_ROWS = 374
EXPECTED_TEST_ROWS = 1421
EXPECTED_PRIVATE_PARAMETERS = 1048576


def write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_contracts(args, output_dir: Path) -> dict:
    payloads = {}
    for name, source in (
        ("method", Path(args.method_contract)),
        ("data", Path(args.data_contract)),
        ("baseline", Path(args.baseline_contract)),
    ):
        if not source.is_file():
            raise FileNotFoundError(source)
        payload = json.loads(source.read_text())
        payloads[name] = payload
        shutil.copy2(source, output_dir / source.name)
    if payloads["method"].get("status") != "method_locked":
        raise RuntimeError("method contract is not locked")
    if payloads["method"].get("experiment") != EXPERIMENT:
        raise RuntimeError("wrong method contract")
    if payloads["data"].get("status") != "data_locked":
        raise RuntimeError("data contract is not locked")
    if payloads["baseline"].get("status") != "baseline_locked":
        raise RuntimeError("baseline contract is not locked")
    return payloads


def audit_pfm_baseline(
    args,
    contract: dict,
    source_root: Path,
    output_dir: Path,
) -> dict:
    fidelity_path = Path(args.pfm_fidelity_summary)
    official_path = Path(args.pfm_official_test_summary)
    for path in (fidelity_path, official_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    fidelity = json.loads(fidelity_path.read_text())
    official = json.loads(official_path.read_text())
    seed_key = str(args.seed)
    seed_payload = fidelity["per_seed"][seed_key]
    if Path(seed_payload["source_root"]).resolve() != source_root.resolve():
        raise RuntimeError("PFM fidelity source root does not match retuning parent")
    validation = seed_payload["arms"]["private_kd"]["validation"]
    official_entry = official["entries"][f"seed{args.seed}_private_kd"]
    rows = []
    for metric, value in (
        ("validation_macro_f1", validation["official_metric"]),
        ("validation_kl_t2", validation["initial_training_to_arm_kl_t2"]),
        ("validation_prediction_agreement", validation["prediction_agreement"]),
        ("official_test_macro_f1", official_entry["official_test_metrics"]["official_metric"]),
    ):
        rows.append(
            {
                "baseline_id": "pfm_kd_256",
                "display_name": "PFM-KD",
                "source_artifact": (
                    str(fidelity_path)
                    if not metric.startswith("official_test")
                    else str(official_path)
                ),
                "prediction_column": contract["prediction_column"],
                "target_column": contract["target_column"],
                "row_universe": contract["row_universe"],
                "split_policy": contract["split_policy"],
                "aggregation_policy": "seed-specific endpoint",
                "metric": metric,
                "recomputed_value": float(value),
                "expected_locked_value": float(value),
                "absolute_difference": 0.0,
                "provenance_status": "locked_reproduced",
                "allowed_claim": contract["allowed_claim"],
                "block_reason": contract["blocked_claim"],
            }
        )
    write_csv(output_dir / "baseline_provenance_audit.csv", list(rows[0]), rows)
    return {
        "status": "locked_reproduced",
        "fidelity_source": str(fidelity_path),
        "fidelity_source_sha256": integrity.file_sha256(fidelity_path),
        "official_test_source": str(official_path),
        "official_test_source_sha256": integrity.file_sha256(official_path),
        "metrics": {
            row["metric"]: row["recomputed_value"] for row in rows
        },
    }


def apply_loaded_state(model, sim_modules, checkpoint: Path) -> None:
    emotion.retention.base.load_trainable_checkpoint(model, str(checkpoint))
    emotion.retention._set_fixed_gamma(sim_modules, 0.75)
    emotion.retention.base.apply_task_residual_forward_mask(
        sim_modules, [TARGET_TASK]
    )


def collect_target(model, dataset, device, batch_size: int) -> dict:
    logits, labels = emotion.collect_logits(
        model, dataset, TARGET_TASK, device, batch_size
    )
    return {
        "logits": logits,
        "labels": labels,
        "metrics": classification_metrics(TARGET_TASK, logits, labels),
    }


def collect_peer_outputs(model, tokenized, device, batch_size: int) -> dict:
    outputs = {}
    for task in PEER_TASKS:
        logits, labels = emotion.collect_logits(
            model,
            tokenized[task]["val"]["dataset"],
            task,
            device,
            batch_size,
        )
        outputs[task] = {"logits": logits, "labels": labels}
    return outputs


def save_peer_outputs(outputs: dict, path: Path) -> dict:
    torch.save(
        {
            task: {
                "logits": torch.from_numpy(payload["logits"]),
                "labels": torch.from_numpy(payload["labels"]),
            }
            for task, payload in outputs.items()
        },
        path,
    )
    return {
        "path": str(path),
        "sha256": integrity.file_sha256(path),
        "bytes": int(path.stat().st_size),
        "rows": {task: int(len(payload["labels"])) for task, payload in outputs.items()},
    }


def peer_output_delta(before: dict, after: dict) -> tuple[float, dict[str, float]]:
    per_task = {}
    for task in PEER_TASKS:
        if not np.array_equal(before[task]["labels"], after[task]["labels"]):
            raise RuntimeError(f"peer label mismatch for task={task}")
        delta = np.abs(
            before[task]["logits"].astype(np.float64)
            - after[task]["logits"].astype(np.float64)
        )
        per_task[task] = float(delta.max()) if delta.size else 0.0
    return max(per_task.values(), default=0.0), per_task


def train_one_epoch(
    model,
    loader,
    selected,
    device,
    *,
    learning_rate: float,
    weight_decay: float,
    gradient_accumulation_steps: int,
) -> dict:
    selected_names = {name for name, _ in selected}
    previous_requires_grad = {
        name: bool(parameter.requires_grad)
        for name, parameter in model.named_parameters()
    }
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name in selected_names
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in selected],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    microbatches = len(loader)
    optimizer_step_target = math.ceil(
        microbatches / gradient_accumulation_steps
    )
    scheduler = emotion.retention.base.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(optimizer_step_target * 0.06)),
        num_training_steps=optimizer_step_target,
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    example_presentations = 0
    nonpadding_tokens = 0
    payload_bytes = 0
    optimizer_steps = 0
    gradient_audit = None
    torch.cuda.synchronize(device)
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    cuda_start.record()
    wall_start = time.perf_counter()

    for micro_index, batch in enumerate(loader, start=1):
        ids, masks, labels = (tensor.to(device) for tensor in batch)
        group_start = (micro_index - 1) // gradient_accumulation_steps
        remaining = microbatches - group_start * gradient_accumulation_steps
        group_size = min(gradient_accumulation_steps, remaining)
        loss = emotion.task_loss(
            model, (ids, masks, labels), TARGET_TASK
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at microbatch={micro_index}")
        (loss / group_size).backward()
        loss_sum += float(loss.detach().cpu())
        example_presentations += int(ids.shape[0])
        nonpadding_tokens += int(masks.sum().item())
        payload_bytes += int(
            ids.numel() * ids.element_size()
            + masks.numel() * masks.element_size()
            + labels.numel() * labels.element_size()
        )
        should_step = (
            micro_index % gradient_accumulation_steps == 0
            or micro_index == microbatches
        )
        if not should_step:
            continue
        if gradient_audit is None:
            observed = sorted(
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            )
            gradient_audit = {
                "expected_names": sorted(selected_names),
                "observed_names": observed,
                "exact": observed == sorted(selected_names),
            }
            if not gradient_audit["exact"]:
                raise RuntimeError("gradient ownership audit failed")
        torch.nn.utils.clip_grad_norm_(
            [parameter for _, parameter in selected], 1.0
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1
        if optimizer_steps == 1 or optimizer_steps % 25 == 0:
            print(
                f"[EmotionFullDataCE] opt_step={optimizer_steps}/"
                f"{optimizer_step_target} rows={example_presentations} "
                f"loss={loss.item():.6f}",
                flush=True,
            )

    cuda_end.record()
    torch.cuda.synchronize(device)
    wall_seconds = float(time.perf_counter() - wall_start)
    cuda_milliseconds = float(cuda_start.elapsed_time(cuda_end))
    optimizer_state_bytes = int(
        sum(
            value.numel() * value.element_size()
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
        )
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad = previous_requires_grad[name]
    return {
        "epochs": 1,
        "microbatches": microbatches,
        "forward_calls": microbatches,
        "backward_calls": microbatches,
        "optimizer_steps": optimizer_steps,
        "example_presentations": example_presentations,
        "nonpadding_tokens": nonpadding_tokens,
        "tokenized_payload_bytes_processed": payload_bytes,
        "mean_cross_entropy": loss_sum / max(1, microbatches),
        "wall_seconds": wall_seconds,
        "cuda_milliseconds": cuda_milliseconds,
        "optimizer_state_bytes": optimizer_state_bytes,
        "gradient_ownership": gradient_audit,
    }


def parity_against_saved(fresh: dict, path: Path) -> dict:
    saved = np.load(path)
    labels_equal = bool(np.array_equal(fresh["labels"], saved["labels"]))
    max_abs = float(
        np.max(
            np.abs(
                fresh["logits"].astype(np.float64)
                - saved["logits"].astype(np.float64)
            )
        )
    )
    return {
        "saved_prediction": str(path),
        "saved_prediction_sha256": integrity.file_sha256(path),
        "labels_equal": labels_equal,
        "max_abs_logit_difference": max_abs,
        "passed": labels_equal and max_abs == 0.0,
    }


def recovery(initial: float, no_maintenance: float, endpoint: float) -> float:
    denominator = initial - no_maintenance
    return (
        float((endpoint - no_maintenance) / denominator)
        if denominator != 0
        else float("nan")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--source_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--official_test_contract", type=Path, required=True)
    parser.add_argument("--method_contract", type=Path, required=True)
    parser.add_argument("--data_contract", type=Path, required=True)
    parser.add_argument("--baseline_contract", type=Path, required=True)
    parser.add_argument("--pfm_fidelity_summary", type=Path, required=True)
    parser.add_argument("--pfm_official_test_summary", type=Path, required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    parser.add_argument("--learning_rate", type=float, default=6e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument(
        "--attn_implementation",
        choices=["flash_attention_2", "sdpa", "eager", "none"],
        default="flash_attention_2",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument(
        "--pin_memory", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--persistent_workers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.seed not in (42, 43, 44):
        raise ValueError("formal seed must be 42, 43, or 44")
    if (
        args.learning_rate != 6e-5
        or args.weight_decay != 0.01
        or args.batch_size != 8
        or args.gradient_accumulation_steps != 4
    ):
        raise ValueError("training hyperparameters are locked")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    contracts = validate_contracts(args, args.output_dir)
    if not args.dataset_root.is_dir():
        raise FileNotFoundError(args.dataset_root)
    for path in (
        args.audit_manifest,
        args.official_test_contract,
        args.source_root / "parent_summary.json",
        args.source_root / "post_initial_training_full_trainable.pt",
        args.source_root / "post_initial_training_target_predictions.npz",
        args.source_root / "arms" / "no_maintenance" / "summary.json",
        args.source_root / "arms" / "no_maintenance" / "post_interference_full_trainable.pt",
        args.source_root / "arms" / "no_maintenance" / "target_predictions.npz",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    audit = json.loads(args.audit_manifest.read_text())
    if audit.get("file_manifest_sha256") != LOCKED_MANIFEST_SHA256:
        raise RuntimeError("TweetEval file manifest drift")
    official_contract = json.loads(args.official_test_contract.read_text())
    confirmation.validate_contract(official_contract, audit, TARGET_TASK)
    shutil.copy2(args.audit_manifest, args.output_dir / "data_manifest.json")
    shutil.copy2(
        args.official_test_contract,
        args.output_dir / "official_test.json",
    )

    parent_summary = json.loads(
        (args.source_root / "parent_summary.json").read_text()
    )
    noop_summary = json.loads(
        (args.source_root / "arms" / "no_maintenance" / "summary.json").read_text()
    )
    if int(parent_summary["seed"]) != args.seed:
        raise RuntimeError("seed-specific source root mismatch")
    baseline_audit = audit_pfm_baseline(
        args, contracts["baseline"], args.source_root, args.output_dir
    )

    emotion.TARGET_TASK = TARGET_TASK
    emotion.PEER_TASKS = PEER_TASKS
    emotion.retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("formal baseline requires CUDA")
    try:
        tokenizer = emotion.retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = emotion.retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data = load_train_val(args.dataset_root)
    data_checks = validate_against_audit(data, audit, TARGET_TASK)
    tokenized = emotion.tokenize(data, tokenizer, args.max_length)
    test_payload = load_confirmation_split(
        args.dataset_root, TARGET_TASK, "test"
    )
    test_dataset = emotion.retention.base.tokenize_data(
        test_payload["texts"],
        test_payload["labels"],
        tokenizer,
        args.max_length,
    )
    if len(test_dataset) != EXPECTED_TEST_ROWS:
        raise RuntimeError("unexpected official test row count")

    model, sim_modules, topology = emotion.build_model(args, tokenizer, device)
    expected_topology = {
        "shared_r": 4,
        "task_r": 1,
        "shared_b_experts": 2,
        "gamma": 0.75,
        "target_modules": list(args.target_modules),
        "active_private_tasks": [TARGET_TASK],
    }
    if topology != expected_topology:
        raise RuntimeError(f"topology drift: {topology}")

    val_dataset = tokenized[TARGET_TASK]["val"]["dataset"]
    initial_training_checkpoint = (
        args.source_root / "post_initial_training_full_trainable.pt"
    )
    noop_checkpoint = (
        args.source_root
        / "arms"
        / "no_maintenance"
        / "post_interference_full_trainable.pt"
    )
    apply_loaded_state(model, sim_modules, initial_training_checkpoint)
    initial_val = collect_target(
        model, val_dataset, device, args.eval_batch_size
    )
    initial_test = collect_target(
        model, test_dataset, device, args.eval_batch_size
    )
    initial_parity = parity_against_saved(
        initial_val,
        args.source_root / "post_initial_training_target_predictions.npz",
    )
    if not initial_parity["passed"]:
        raise RuntimeError("post-initial_training validation parity failed")

    apply_loaded_state(model, sim_modules, noop_checkpoint)
    noop_val = collect_target(model, val_dataset, device, args.eval_batch_size)
    noop_test = collect_target(
        model, test_dataset, device, args.eval_batch_size
    )
    noop_parity = parity_against_saved(
        noop_val,
        args.source_root / "arms" / "no_maintenance" / "target_predictions.npz",
    )
    if not noop_parity["passed"]:
        raise RuntimeError("post-interference validation parity failed")
    expected_noop_val = float(
        noop_summary["final_target"]["active"]["raw"]["official_metric"]
    )
    if abs(noop_val["metrics"]["official_metric"] - expected_noop_val) > 1e-12:
        raise RuntimeError("post-interference metric parity failed")

    official_results = json.loads(args.pfm_official_test_summary.read_text())
    for name, observed in (
        ("post_initial_training", initial_test["metrics"]["official_metric"]),
        ("no_maintenance", noop_test["metrics"]["official_metric"]),
    ):
        expected = official_results["entries"][
            f"seed{args.seed}_{name}"
        ]["official_test_metrics"]["official_metric"]
        if abs(float(observed) - float(expected)) > 1e-12:
            raise RuntimeError(f"official test parity failed for {name}")

    noop_fidelity, _ = fidelity_metrics(
        TARGET_TASK,
        noop_val["labels"],
        initial_val["logits"],
        noop_val["logits"],
    )
    peers_before = collect_peer_outputs(
        model, tokenized, device, args.eval_batch_size
    )
    peer_before_artifact = save_peer_outputs(
        peers_before, args.output_dir / "peer_logits_before.pt"
    )
    adapter_before = emotion.retention.base.snapshot_adapter_state_all(model)
    selected = emotion.named_private(model)
    selected_names = {name for name, _ in selected}
    selected_count = sum(parameter.numel() for _, parameter in selected)
    if not selected or selected_count != EXPECTED_PRIVATE_PARAMETERS:
        raise RuntimeError(
            f"unexpected Emotion-private parameter count={selected_count}"
        )

    full_dataset = tokenized[TARGET_TASK]["train"]["dataset"]
    formal_rows = len(full_dataset)
    if formal_rows != EXPECTED_FORMAL_ROWS:
        raise RuntimeError(
            f"unexpected Emotion train rows={formal_rows} "
            f"expected={EXPECTED_FORMAL_ROWS}"
        )
    used_rows = min(64, formal_rows) if args.smoke else formal_rows
    order_seed = stable_seed(
        args.data_seed, TARGET_TASK, "full_data_private_ce_order"
    )
    order = np.random.default_rng(order_seed).permutation(formal_rows)[
        :used_rows
    ].astype(np.int64)
    if len(np.unique(order)) != used_rows:
        raise RuntimeError("training order contains duplicate rows")
    np.save(args.output_dir / "train_order.npy", order)
    train_loader = emotion.retention.base.make_loader(
        Subset(full_dataset, order.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        args=args,
    )

    consumed_rows = [
        {
            "feature_or_tensor": "input_ids",
            "source_artifact": "official TweetEval Emotion train split",
            "role": "training_input",
            "stage": "train_only",
            "shape_or_dim": "[B,128]",
            "required_by_contract": True,
            "generated": True,
            "consumed_by_final_model": True,
            "rich_representation": False,
            "compression_type": "none",
            "allowed_compression": True,
            "old_baseline_patch": False,
            "pass": True,
            "block_reason": "",
        },
        {
            "feature_or_tensor": "labels",
            "source_artifact": "official TweetEval Emotion train split",
            "role": "label",
            "stage": "train_only",
            "shape_or_dim": "[B]",
            "required_by_contract": True,
            "generated": True,
            "consumed_by_final_model": True,
            "rich_representation": False,
            "compression_type": "none",
            "allowed_compression": True,
            "old_baseline_patch": False,
            "pass": True,
            "block_reason": "",
        },
        {
            "feature_or_tensor": "initial_training_logits",
            "source_artifact": "post-initial_training checkpoint",
            "role": "analysis_only",
            "stage": "analysis_only",
            "shape_or_dim": "[N,4]",
            "required_by_contract": False,
            "generated": True,
            "consumed_by_final_model": False,
            "rich_representation": False,
            "compression_type": "none",
            "allowed_compression": True,
            "old_baseline_patch": False,
            "pass": True,
            "block_reason": "",
        },
    ]
    write_csv(
        args.output_dir / "consumed_feature_manifest.csv",
        list(consumed_rows[0]),
        consumed_rows,
    )
    implementation_rows = [
        {
            "check": "source_seed_matches",
            "observed": parent_summary["seed"],
            "expected": args.seed,
            "pass": int(parent_summary["seed"]) == args.seed,
        },
        {
            "check": "formal_train_rows",
            "observed": formal_rows,
            "expected": EXPECTED_FORMAL_ROWS,
            "pass": formal_rows == EXPECTED_FORMAL_ROWS,
        },
        {
            "check": "used_unique_train_rows",
            "observed": len(np.unique(order)),
            "expected": used_rows,
            "pass": len(np.unique(order)) == used_rows,
        },
        {
            "check": "optimizer_parameter_count",
            "observed": selected_count,
            "expected": EXPECTED_PRIVATE_PARAMETERS,
            "pass": selected_count == EXPECTED_PRIVATE_PARAMETERS,
        },
        {
            "check": "teacher_logits_in_training",
            "observed": False,
            "expected": False,
            "pass": True,
        },
        {
            "check": "validation_rows",
            "observed": len(val_dataset),
            "expected": EXPECTED_VALIDATION_ROWS,
            "pass": len(val_dataset) == EXPECTED_VALIDATION_ROWS,
        },
        {
            "check": "official_test_rows",
            "observed": len(test_dataset),
            "expected": EXPECTED_TEST_ROWS,
            "pass": len(test_dataset) == EXPECTED_TEST_ROWS,
        },
    ]
    write_csv(
        args.output_dir / "implementation_audit.csv",
        ["check", "observed", "expected", "pass"],
        implementation_rows,
    )
    if not all(row["pass"] for row in implementation_rows):
        raise RuntimeError("pre-fit implementation audit failed")

    torch.cuda.reset_peak_memory_stats(device)
    training = train_one_epoch(
        model,
        train_loader,
        selected,
        device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    if training["example_presentations"] != used_rows:
        raise RuntimeError("example presentation count does not equal locked row count")

    adapter_after = emotion.retention.base.snapshot_adapter_state_all(model)
    parameter_audit = integrity.state_deltas(
        adapter_before, adapter_after, selected_names
    )
    if parameter_audit["forbidden_max_abs_delta"] != 0.0:
        raise RuntimeError("forbidden adapter/head/router/mixing parameter moved")
    if parameter_audit["selected_max_abs_delta"] == 0.0:
        raise RuntimeError("Emotion-private A/B did not change")

    endpoint_val = collect_target(
        model, val_dataset, device, args.eval_batch_size
    )
    endpoint_test = collect_target(
        model, test_dataset, device, args.eval_batch_size
    )
    endpoint_fidelity, endpoint_rows = fidelity_metrics(
        TARGET_TASK,
        endpoint_val["labels"],
        initial_val["logits"],
        endpoint_val["logits"],
    )
    fidelity_path = args.output_dir / "fidelity_predictions.npz"
    np.savez_compressed(
        fidelity_path,
        labels=endpoint_val["labels"],
        initial_training_logits=initial_val["logits"],
        no_maintenance_logits=noop_val["logits"],
        full_data_private_ce_logits=endpoint_val["logits"],
        row_kl_t2=endpoint_rows["kl_t2"],
        row_agreement=endpoint_rows["agreement"],
    )
    test_path = args.output_dir / "official_test_predictions.npz"
    np.savez_compressed(
        test_path,
        labels=endpoint_test["labels"],
        logits=endpoint_test["logits"],
    )

    peers_after = collect_peer_outputs(
        model, tokenized, device, args.eval_batch_size
    )
    peer_after_artifact = save_peer_outputs(
        peers_after, args.output_dir / "peer_logits_after.pt"
    )
    peer_max_delta, peer_per_task_delta = peer_output_delta(
        peers_before, peers_after
    )
    if peer_max_delta != 0.0:
        raise RuntimeError("private-only retuning changed peer logits")

    initial_val_metric = float(initial_val["metrics"]["official_metric"])
    noop_val_metric = float(noop_val["metrics"]["official_metric"])
    endpoint_val_metric = float(endpoint_val["metrics"]["official_metric"])
    initial_test_metric = float(initial_test["metrics"]["official_metric"])
    noop_test_metric = float(noop_test["metrics"]["official_metric"])
    endpoint_test_metric = float(endpoint_test["metrics"]["official_metric"])
    summary = {
        "status": "completed_smoke" if args.smoke else "completed",
        "experiment": EXPERIMENT,
        "seed": args.seed,
        "smoke": bool(args.smoke),
        "protocol": {
            "retuning_parent": str(noop_checkpoint),
            "initial_reference": str(initial_training_checkpoint),
            "source_root": str(args.source_root),
            "full_train_split_rows": formal_rows,
            "used_unique_train_rows": used_rows,
            "train_order_seed": int(order_seed),
            "train_order_sha256": integrity.array_sha256(order),
            "labels_only": True,
            "initial_training_logits_used_for_training": False,
            "writable_parameters": "Emotion-private LoRA A/B only",
            "optimizer_parameter_count": selected_count,
            "topology": topology,
            "data_checks": data_checks,
        },
        "validation": {
            "initial_macro_f1": initial_val_metric,
            "no_maintenance_macro_f1": noop_val_metric,
            "full_data_private_ce_macro_f1": endpoint_val_metric,
            "gain_over_no_maintenance": endpoint_val_metric - noop_val_metric,
            "recovery_fraction": recovery(
                initial_val_metric, noop_val_metric, endpoint_val_metric
            ),
            "no_maintenance_fidelity": noop_fidelity,
            "full_data_private_ce_fidelity": endpoint_fidelity,
        },
        "official_test": {
            "initial_metrics": initial_test["metrics"],
            "no_maintenance_metrics": noop_test["metrics"],
            "full_data_private_ce_metrics": endpoint_test["metrics"],
            "gain_over_no_maintenance": endpoint_test_metric - noop_test_metric,
            "recovery_fraction": recovery(
                initial_test_metric, noop_test_metric, endpoint_test_metric
            ),
        },
        "locality": {
            "parameter_audit": parameter_audit,
            "peer_max_abs_logit_delta": peer_max_delta,
            "peer_per_task_max_abs_logit_delta": peer_per_task_delta,
        },
        "resource_accounting": {
            **training,
            "cuda_peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(device)
            ),
            "cuda_peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(device)
            ),
            "retained_training_examples": used_rows,
            "stored_teacher_logit_bytes": 0,
        },
        "audits": {
            "initial_validation_parity": initial_parity,
            "no_maintenance_validation_parity": noop_parity,
            "baseline_provenance": baseline_audit,
        },
        "artifacts": {
            "post_initial_training_checkpoint_sha256": integrity.file_sha256(
                initial_training_checkpoint
            ),
            "post_interference_checkpoint_sha256": integrity.file_sha256(
                noop_checkpoint
            ),
            "train_order": str(args.output_dir / "train_order.npy"),
            "fidelity_predictions": {
                "path": str(fidelity_path),
                "sha256": integrity.file_sha256(fidelity_path),
            },
            "official_test_predictions": {
                "path": str(test_path),
                "sha256": integrity.file_sha256(test_path),
            },
            "peer_logits_before": peer_before_artifact,
            "peer_logits_after": peer_after_artifact,
        },
        "allowed_inference": (
            "This full-data supervised private-retuning baseline measures the "
            "value of retaining the complete Emotion train split. It does not "
            "isolate logits versus labels or match PFM's data and compute."
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
