#!/usr/bin/env python3
"""Evaluate O-LoRA retention against its seed-matched initial_training checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_olora as olora  # noqa: E402
from experiments import qnli_source_training as retention  # noqa: E402
from pfm.olora_continual import commit_olora_stage  # noqa: E402
from pfm.qnli_maintenance import qnli_fidelity_metrics  # noqa: E402


CHECKPOINT_TOKENS = (
    ".old_A",
    ".old_B",
    ".new_A",
    ".new_B",
    "score.heads.",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: Iterable[Sequence[object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(rows)


def checkpoint_parameters(model) -> Dict[str, torch.nn.Parameter]:
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if any(token in name for token in CHECKPOINT_TOKENS)
    }


def load_checkpoint_exact(model, checkpoint: Path) -> Mapping[str, object]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    parameters = checkpoint_parameters(model)
    missing = sorted(set(parameters) - set(state))
    unexpected = sorted(set(state) - set(parameters))
    shape_mismatch = sorted(
        name
        for name in set(parameters) & set(state)
        if tuple(parameters[name].shape) != tuple(state[name].shape)
    )
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "O-LoRA checkpoint mismatch: "
            f"missing={missing[:3]} unexpected={unexpected[:3]} "
            f"shape_mismatch={shape_mismatch[:3]}"
        )
    with torch.no_grad():
        for name, tensor in state.items():
            parameter = parameters[name]
            parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
    return {
        "path": str(checkpoint),
        "sha256": file_sha256(checkpoint),
        "tensor_count": len(state),
        "parameter_count": int(sum(tensor.numel() for tensor in state.values())),
    }


def collect_qnli_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    retention.base.set_model_task(model, retention.TARGET_TASK)
    logits = []
    labels = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask, batch_labels = [
                tensor.to(device) for tensor in batch
            ]
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits.append(output.logits[:, :2].float().cpu())
            labels.append(batch_labels.long().cpu())
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--reference_source_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=olora.ARMS, default="total_param_matched")
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--lora_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.1)
    parser.add_argument(
        "--attn_implementation",
        choices=["flash_attention_2", "sdpa", "eager", "none"],
        default="flash_attention_2",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--single_max_length", type=int, default=128)
    parser.add_argument("--pair_max_length", type=int, default=256)
    parser.add_argument("--max_val_samples_per_task", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--pin_memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--persistent_workers", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--temperature", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_seed != 42 or args.max_val_samples_per_task != 2048:
        raise RuntimeError("formal Table 2 fidelity is locked to data seed 42 and 2048 rows")
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (
        summary.get("status") != "completed"
        or int(summary.get("seed", -1)) != args.seed
        or summary.get("arm") != args.arm
        or summary.get("optimizer_protocol") != "local_calibrated"
        or not summary.get("integrity", {}).get("all_audits_passed", False)
    ):
        raise RuntimeError("source O-LoRA run failed identity or integrity gate")

    initial_training_checkpoint = run_dir / "post_initial_training_olora.pt"
    endpoint_checkpoint = run_dir / "post_overwrite_olora.pt"
    reference = json.loads(
        (Path(args.reference_source_dir) / "retention_results.json").read_text()
    )
    if int(reference["seed"]) != args.seed:
        raise RuntimeError("seed-matched reference violation")

    retention.base.set_deterministic(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("O-LoRA fidelity evaluation requires CUDA")
    device = torch.device("cuda")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    _, _, validation_loaders, _ = retention.prepare_data(args, tokenizer)
    model, wrappers, peer_head_parity = olora.build_model(
        args, tokenizer, device, reference
    )
    torch.cuda.reset_peak_memory_stats(device)
    wall_start = time.perf_counter()

    initial_training_manifest = load_checkpoint_exact(model, initial_training_checkpoint)
    initial_training_logits, labels = collect_qnli_logits(
        model, validation_loaders[retention.TARGET_TASK], device
    )

    commit_olora_stage(wrappers)
    endpoint_manifest = load_checkpoint_exact(model, endpoint_checkpoint)
    endpoint_logits, endpoint_labels = collect_qnli_logits(
        model, validation_loaders[retention.TARGET_TASK], device
    )
    if not np.array_equal(labels, endpoint_labels):
        raise RuntimeError("initial_training and endpoint validation rows differ")

    initial_training_accuracy = float(
        (initial_training_logits.argmax(axis=-1) == labels).mean()
    )
    fidelity, _ = qnli_fidelity_metrics(
        labels,
        initial_training_logits,
        endpoint_logits,
        temperature=args.temperature,
    )
    expected_initial_training = float(summary["post_initial_training"]["active_accuracy"])
    expected_endpoint = float(summary["endpoint_qnli"])
    checks = [
        ("source_summary_identity", True, f"seed={args.seed};arm={args.arm}", f"seed={args.seed};arm={args.arm}"),
        ("source_run_integrity", summary["integrity"]["all_audits_passed"], summary["integrity"]["all_audits_passed"], True),
        ("reference_seed_match", int(reference["seed"]) == args.seed, reference["seed"], args.seed),
        ("peer_head_initialization_parity", peer_head_parity["restored_tensor_count"] == len(retention.INTERFERENCE_TASKS), peer_head_parity["restored_tensor_count"], len(retention.INTERFERENCE_TASKS)),
        ("validation_row_count", int(len(labels)) == 2048, len(labels), 2048),
        ("initial_training_accuracy_reproduced", abs(initial_training_accuracy - expected_initial_training) <= 1e-12, initial_training_accuracy, expected_initial_training),
        ("endpoint_accuracy_reproduced", abs(float(fidelity["accuracy"]) - expected_endpoint) <= 1e-12, fidelity["accuracy"], expected_endpoint),
        ("matched_validation_labels", np.array_equal(labels, endpoint_labels), np.array_equal(labels, endpoint_labels), True),
    ]
    write_csv(output_dir / "implementation_audit.csv", checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("O-LoRA fidelity audit failed")

    peer_scores = {
        task: float(score)
        for task, score in summary["non_qnli_final"]["paper_scores"].items()
    }
    result = {
        "status": "completed",
        "seed": args.seed,
        "arm": args.arm,
        "source_run_dir": str(run_dir),
        "source_summary_sha256": file_sha256(summary_path),
        "temperature": args.temperature,
        "validation": {
            "rows": int(len(labels)),
            "initial_training_accuracy": initial_training_accuracy,
            "endpoint_accuracy": float(fidelity["accuracy"]),
            "initial_training_to_endpoint_kl_t2": float(
                fidelity["initial_training_to_arm_kl_t2"]
            ),
            "prediction_agreement": float(fidelity["prediction_agreement"]),
        },
        "non_target": {
            "paper_scores": peer_scores,
            "paper_average": float(np.mean(list(peer_scores.values()))),
            "worst_paper_score": float(min(peer_scores.values())),
        },
        "checkpoint_manifests": {
            "post_initial_training": initial_training_manifest,
            "post_overwrite": endpoint_manifest,
        },
        "peer_head_initialization_parity": peer_head_parity,
        "resource_accounting": {
            "wall_seconds": float(time.perf_counter() - wall_start),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        },
        "integrity": {"all_audits_passed": True},
        "claim_limit": (
            "Output fidelity is relative to this O-LoRA seed's own initial_training "
            "checkpoint; it is not a same-parent updated-parameter-set intervention."
        ),
    }
    torch.save(
        {
            "labels": torch.from_numpy(labels),
            "initial_training_logits": torch.from_numpy(initial_training_logits),
            "endpoint_logits": torch.from_numpy(endpoint_logits),
        },
        output_dir / "fidelity_logits.pt",
    )
    (output_dir / "table2_fidelity_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True)
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
