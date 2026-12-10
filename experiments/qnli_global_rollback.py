#!/usr/bin/env python3
"""Evaluate post-training rollback from shared LoRA state S1 to S0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_source_training as retention  # noqa: E402
from experiments import qnli_private_variants as factorial  # noqa: E402
from pfm.qnli_maintenance import qnli_fidelity_metrics  # noqa: E402


EXPERIMENT = "qnli_s1_to_s0_rollback"
TASKS = tuple(retention.TASKS)
TARGET = retention.TARGET_TASK
PEERS = tuple(retention.INTERFERENCE_TASKS)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def method_shared_name(name: str) -> bool:
    """Select exactly S={shared A factors, shared B experts} from Eq. 2."""

    is_shared_a = ".shared_lora." in name and name.endswith("lora_A")
    is_shared_b_expert = name.endswith("shared_B_experts")
    return is_shared_a or is_shared_b_expert


def load_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"invalid checkpoint state: {path}")
    if not all(isinstance(name, str) and torch.is_tensor(value) for name, value in state.items()):
        raise RuntimeError(f"non-tensor checkpoint entry: {path}")
    return state


def validate_states(initial_training, endpoint):
    if set(initial_training) != set(endpoint):
        raise RuntimeError("initial_training/endpoint checkpoint key mismatch")
    shape_mismatch = [
        name
        for name in initial_training
        if tuple(initial_training[name].shape) != tuple(endpoint[name].shape)
    ]
    if shape_mismatch:
        raise RuntimeError(f"checkpoint shape mismatch: {shape_mismatch[:8]}")
    selected = tuple(sorted(name for name in endpoint if method_shared_name(name)))
    if not selected:
        raise RuntimeError("Method-S selector is empty")
    forbidden_selected = [
        name
        for name in selected
        if ".task_lora." in name
        or ".heads." in name
        or ".mixing." in name
        or name.endswith("shared_B_logits")
    ]
    if forbidden_selected:
        raise RuntimeError(f"Method-S selector included task-specific tensors: {forbidden_selected[:8]}")
    changed = [
        name for name in selected if not torch.equal(initial_training[name], endpoint[name])
    ]
    if not changed:
        raise RuntimeError("S0 and S1 shared factors are identical")
    return selected, changed


def validate_contracts(args, output_dir: Path):
    payloads = {}
    for key, source in (
        ("method", Path(args.method_contract)),
        ("data", Path(args.data_contract)),
        ("baseline", Path(args.baseline_contract)),
    ):
        if not source.is_file():
            raise FileNotFoundError(source)
        payloads[key] = json.loads(source.read_text())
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


def collect_outputs(model, loaders, tasks, device):
    outputs = {}
    model.eval()
    with torch.no_grad():
        for task in tasks:
            logits = []
            labels = []
            for ids, masks, batch_labels in loaders[task]:
                logits.append(factorial.logits_for(model, ids, masks, task, device).cpu())
                labels.append(batch_labels.cpu())
            outputs[task] = {
                "logits": torch.cat(logits),
                "labels": torch.cat(labels),
            }
    return outputs


def paper_score(task: str, payload) -> float:
    labels = payload["labels"].numpy()
    logits = payload["logits"].float().numpy()
    if task == "stsb":
        value = pearsonr(logits[:, 0], labels.astype(np.float64))[0]
        return float(value)
    predictions = logits.argmax(axis=-1)
    if task == "cola":
        return float(matthews_corrcoef(labels, predictions))
    return float(accuracy_score(labels, predictions))


def task_scores(outputs):
    return {task: paper_score(task, outputs[task]) for task in outputs}


def classification_output_change(reference, current, temperature: float = 2.0):
    reference = reference.double() / temperature
    current = current.double() / temperature
    ref_log_probs = torch.log_softmax(reference, dim=-1)
    cur_log_probs = torch.log_softmax(current, dim=-1)
    ref_probs = ref_log_probs.exp()
    row_kl = torch.sum(ref_probs * (ref_log_probs - cur_log_probs), dim=-1)
    agreement = reference.argmax(dim=-1) == current.argmax(dim=-1)
    return {
        "kl_t2": float(row_kl.mean().item()),
        "prediction_agreement": float(agreement.double().mean().item()),
        "prediction_change": float((~agreement).double().mean().item()),
    }


def peer_output_changes(reference, current):
    result = {}
    for task in PEERS:
        if not torch.equal(reference[task]["labels"], current[task]["labels"]):
            raise RuntimeError(f"ordered label mismatch for task={task}")
        if task == "stsb":
            delta = (
                current[task]["logits"][:, 0].double()
                - reference[task]["logits"][:, 0].double()
            ).abs()
            result[task] = {
                "mean_absolute_output_change": float(delta.mean().item()),
                "max_absolute_output_change": float(delta.max().item()),
            }
        else:
            result[task] = classification_output_change(
                reference[task]["logits"], current[task]["logits"]
            )
    return result


def restore_shared_factors(model, initial_training, endpoint, selected):
    named = dict(model.named_parameters())
    missing = [name for name in endpoint if name not in named]
    if missing:
        raise RuntimeError(f"checkpoint names absent from model: {missing[:8]}")
    with torch.no_grad():
        for name in selected:
            parameter = named[name]
            parameter.copy_(initial_training[name].to(parameter.device, parameter.dtype))

    selected_set = set(selected)
    selected_mismatch = []
    preserved_mismatch = []
    for name, parameter in named.items():
        if name not in endpoint:
            continue
        current = parameter.detach().cpu()
        expected = initial_training[name] if name in selected_set else endpoint[name]
        if not torch.equal(current, expected.to(dtype=current.dtype)):
            if name in selected_set:
                selected_mismatch.append(name)
            else:
                preserved_mismatch.append(name)
    if selected_mismatch or preserved_mismatch:
        raise RuntimeError(
            "rollback tensor audit failed: "
            f"restored={selected_mismatch[:4]} preserved={preserved_mismatch[:4]}"
        )
    return {
        "restored_tensor_count": len(selected),
        "restored_parameter_count": int(sum(initial_training[name].numel() for name in selected)),
        "restored_state_bytes": int(
            sum(initial_training[name].numel() * initial_training[name].element_size() for name in selected)
        ),
        "selected_exact_to_S0": True,
        "nonselected_exact_to_S1": True,
    }


def audit_locked_endpoint(source_result, observed_scores, smoke: bool):
    expected_target = float(
        source_result["interference"][
            str(max(int(step) for step in source_result["interference"]))
        ]["active_accuracy"]
    )
    expected_peers = {
        task: float(value)
        for task, value in source_result["non_qnli_final"]["paper_scores"].items()
    }
    target_delta = abs(observed_scores[TARGET] - expected_target)
    peer_deltas = {
        task: abs(observed_scores[task] - expected_peers[task]) for task in PEERS
    }
    passed = bool(smoke or (target_delta <= 1e-12 and max(peer_deltas.values()) <= 1e-12))
    if not passed:
        raise RuntimeError(
            f"locked endpoint reproduction failed: target={target_delta} peers={peer_deltas}"
        )
    return {
        "expected_target": expected_target,
        "observed_target": observed_scores[TARGET],
        "target_abs_delta": target_delta,
        "expected_peer_scores": expected_peers,
        "peer_abs_deltas": peer_deltas,
        "passed": passed,
    }


def write_audits(output_dir: Path, args, selected, changed, tensor_audit, endpoint_audit):
    checks = [
        ("evaluation_only", True, "zero optimizer steps", "zero optimizer steps"),
        ("method_S_selector_nonempty", bool(selected), len(selected), ">0"),
        ("S0_to_S1_change_present", bool(changed), len(changed), ">0"),
        (
            "router_logits_not_restored",
            not any(name.endswith("shared_B_logits") for name in selected),
            "excluded",
            "excluded",
        ),
        (
            "mixing_not_restored",
            not any(".mixing." in name for name in selected),
            "excluded",
            "excluded",
        ),
        (
            "private_and_heads_not_restored",
            not any(".task_lora." in name or ".heads." in name for name in selected),
            "excluded",
            "excluded",
        ),
        (
            "selected_exact_to_S0",
            tensor_audit["selected_exact_to_S0"],
            tensor_audit["selected_exact_to_S0"],
            True,
        ),
        (
            "nonselected_exact_to_S1",
            tensor_audit["nonselected_exact_to_S1"],
            tensor_audit["nonselected_exact_to_S1"],
            True,
        ),
        (
            "locked_endpoint_reproduced",
            endpoint_audit["passed"],
            endpoint_audit["target_abs_delta"],
            "0 in formal",
        ),
    ]
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("implementation audit failed")
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["feature_or_tensor", "role", "stage", "consumed_by_final_model", "required"]
        )
        writer.writerow(["input_ids", "model_input", "evaluation", True, True])
        writer.writerow(["attention_mask", "model_input", "evaluation", True, True])
        writer.writerow(["task_id", "hard_route", "evaluation", True, True])
        writer.writerow(["official_label", "metric_only", "evaluation", False, True])
        writer.writerow(["S0_shared_A_and_B_experts", "checkpoint_intervention", "evaluation", True, True])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--source_run_dir", required=True)
    parser.add_argument("--source_result", default=None)
    parser.add_argument("--post_initial_training_checkpoint", required=True)
    parser.add_argument("--post_interference_checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_val_samples_per_task", type=int, default=2048)
    parser.add_argument(
        "--attn_implementation",
        choices=["flash_attention_2", "sdpa", "eager", "none"],
        default="flash_attention_2",
    )
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--method_contract",
        default="protocols/qnli_global_rollback/method.json",
    )
    parser.add_argument(
        "--data_contract",
        default="protocols/qnli_global_rollback/data.json",
    )
    parser.add_argument(
        "--baseline_contract",
        default="protocols/qnli_global_rollback/baseline.json",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.seed not in (42, 43, 44):
        raise ValueError("formal protocol uses seeds 42, 43, and 44")
    if args.smoke:
        args.max_val_samples_per_task = 64

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contracts = validate_contracts(args, output_dir)
    source_dir = Path(args.source_run_dir)
    source_result_path = (
        Path(args.source_result)
        if args.source_result is not None
        else source_dir / "retention_results.json"
    )
    if not source_result_path.is_file():
        raise FileNotFoundError(source_result_path)
    source_result = json.loads(source_result_path.read_text())
    recorded_seed = source_result.get(
        "seed", source_result.get("integrity", {}).get("source_seed")
    )
    if recorded_seed is not None and int(recorded_seed) != args.seed:
        raise RuntimeError("source seed mismatch")

    initial_training_path = Path(args.post_initial_training_checkpoint)
    endpoint_path = Path(args.post_interference_checkpoint)
    initial_training_state = load_state(initial_training_path)
    endpoint_state = load_state(endpoint_path)
    selected, changed = validate_states(initial_training_state, endpoint_state)

    retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("rollback evaluation requires CUDA")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    data_args = argparse.Namespace(
        data_seed=args.data_seed,
        max_val_samples_per_task=args.max_val_samples_per_task,
        batch_size=8,
        eval_batch_size=args.eval_batch_size,
        single_max_length=128,
        pair_max_length=256,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
    )
    _, _, val_loaders, _ = retention.prepare_data(data_args, tokenizer)
    model_args = argparse.Namespace(
        model=args.model,
        attn_implementation=args.attn_implementation,
        topology="residual",
        private_rank=1,
        shared_rank=4,
        shared_b_experts=2,
        gamma=0.75,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model, _, topology = retention.build_model(model_args, tokenizer, device)

    wall_start = time.perf_counter()
    retention.base.load_trainable_checkpoint(model, str(initial_training_path))
    initial_training_outputs = collect_outputs(model, val_loaders, (TARGET,), device)
    initial_training_scores = task_scores(initial_training_outputs)

    retention.base.load_trainable_checkpoint(model, str(endpoint_path))
    endpoint_outputs = collect_outputs(model, val_loaders, TASKS, device)
    endpoint_scores = task_scores(endpoint_outputs)
    endpoint_audit = audit_locked_endpoint(source_result, endpoint_scores, args.smoke)

    tensor_audit = restore_shared_factors(
        model, initial_training_state, endpoint_state, selected
    )
    rollback_outputs = collect_outputs(model, val_loaders, TASKS, device)
    rollback_scores = task_scores(rollback_outputs)
    wall_seconds = time.perf_counter() - wall_start

    target_labels = initial_training_outputs[TARGET]["labels"].numpy()
    endpoint_fidelity, _ = qnli_fidelity_metrics(
        target_labels,
        initial_training_outputs[TARGET]["logits"].numpy(),
        endpoint_outputs[TARGET]["logits"].numpy(),
    )
    rollback_fidelity, _ = qnli_fidelity_metrics(
        target_labels,
        initial_training_outputs[TARGET]["logits"].numpy(),
        rollback_outputs[TARGET]["logits"].numpy(),
    )
    peer_changes = peer_output_changes(endpoint_outputs, rollback_outputs)
    peer_score_deltas = {
        task: rollback_scores[task] - endpoint_scores[task] for task in PEERS
    }

    write_audits(
        output_dir, args, selected, changed, tensor_audit, endpoint_audit
    )
    torch.save(
        {
            "initial_training_target": initial_training_outputs[TARGET],
            "post_interference": endpoint_outputs,
            "S0_rollback": rollback_outputs,
        },
        output_dir / "evaluation_outputs.pt",
    )
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "baseline_id",
                "source_artifact",
                "row_universe",
                "metric",
                "recomputed_value",
                "expected_locked_value",
                "absolute_difference",
                "provenance_status",
                "allowed_claim",
            ]
        )
        writer.writerow(
            [
                f"no_maintenance_seed{args.seed}",
                str(source_result_path),
                contracts["baseline"]["row_universe"],
                "QNLI accuracy",
                endpoint_scores[TARGET],
                endpoint_audit["expected_target"],
                endpoint_audit["target_abs_delta"],
                "locked_reproduced" if endpoint_audit["passed"] else "wrong_baseline",
                contracts["baseline"]["allowed_claim"],
            ]
        )

    result = {
        "status": "completed",
        "experiment": EXPERIMENT,
        "smoke": bool(args.smoke),
        "seed": args.seed,
        "topology": topology,
        "source": {
            "run_dir": str(source_dir),
            "retention_results": str(source_result_path),
            "retention_results_sha256": sha_file(source_result_path),
            "post_initial_training_checkpoint": str(initial_training_path),
            "post_initial_training_sha256": sha_file(initial_training_path),
            "post_interference_checkpoint": str(endpoint_path),
            "post_interference_sha256": sha_file(endpoint_path),
        },
        "intervention": {
            "definition": "replace Method S={shared A factors, shared B experts} in S1 with S0",
            "selected_names": selected,
            "changed_selected_tensor_count": len(changed),
            **tensor_audit,
        },
        "target": {
            "initial_accuracy": initial_training_scores[TARGET],
            "post_interference_accuracy": endpoint_scores[TARGET],
            "S0_rollback_accuracy": rollback_scores[TARGET],
            "rollback_minus_post_interference": (
                rollback_scores[TARGET] - endpoint_scores[TARGET]
            ),
            "post_interference_fidelity": endpoint_fidelity,
            "S0_rollback_fidelity": rollback_fidelity,
        },
        "later_tasks": {
            "post_interference_scores": {
                task: endpoint_scores[task] for task in PEERS
            },
            "S0_rollback_scores": {
                task: rollback_scores[task] for task in PEERS
            },
            "score_deltas": peer_score_deltas,
            "post_interference_mean": float(
                np.mean([endpoint_scores[task] for task in PEERS])
            ),
            "S0_rollback_mean": float(
                np.mean([rollback_scores[task] for task in PEERS])
            ),
            "mean_delta": float(np.mean(list(peer_score_deltas.values()))),
            "worst_delta": float(min(peer_score_deltas.values())),
            "worst_task": min(peer_score_deltas, key=peer_score_deltas.get),
            "output_changes": peer_changes,
        },
        "audits": {
            "locked_endpoint": endpoint_audit,
            "ordered_labels_equal": all(
                torch.equal(endpoint_outputs[task]["labels"], rollback_outputs[task]["labels"])
                for task in TASKS
            ),
            "optimizer_steps": 0,
        },
        "resources": {
            "evaluation_wall_seconds": wall_seconds,
            "S0_shared_state_bytes": tensor_audit["restored_state_bytes"],
            "S0_shared_parameter_count": tensor_audit["restored_parameter_count"],
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
