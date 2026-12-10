#!/usr/bin/env python3
"""Eval-only causal shared-component transplant for TweetEmotion."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import tweeteval_emotion_pfm as validated  # noqa: E402
from pfm.component_swap import (  # noqa: E402
    CATEGORIES,
    category_changed_count,
    category_equal,
    category_fingerprints,
    partition_state,
    seed_diagnostics,
    transplant_categories,
    validate_state_compatibility,
)
from pfm.tweeteval_protocol import (  # noqa: E402
    LOCKED_MANIFEST_SHA256,
    NUM_LABELS,
    TASKS,
    classification_metrics,
    peer_tasks,
)
from pfm.tweeteval_confirmation import (  # noqa: E402
    load_confirmation_split,
    sha256_file,
)


TARGET = "emotion"
VARIANTS = (
    "initial_training",
    "overwrite_noop",
    "initial_training_with_overwrite_shared",
    "overwrite_with_initial_training_shared",
    "overwrite_with_pfm_private",
    "pfm_full",
)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def load_checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or not state:
        raise RuntimeError(f"invalid checkpoint state: {path}")
    if not all(isinstance(name, str) and torch.is_tensor(value) for name, value in state.items()):
        raise RuntimeError(f"checkpoint is not a tensor state dictionary: {path}")
    return state


def checkpoint_paths(repository_root: Path, baseline: dict, seed: int) -> dict[str, Path]:
    source = repository_root / baseline["source_roots"][str(seed)]
    return {
        "initial_training": source / "post_initial_training_full_trainable.pt",
        "overwrite_noop": source / "arms" / "no_maintenance" / "post_interference_full_trainable.pt",
        "pfm_full": source / "arms" / "private_kd" / "post_interference_full_trainable.pt",
    }


def validate_contracts(method: dict, baseline: dict, audit: dict, seed: int) -> None:
    if method.get("status") != "method_locked" or method.get("training_authorized") is not False:
        raise RuntimeError("transplant method is not locked eval-only")
    if method.get("target") != TARGET or tuple(method.get("seeds", [])) != (42, 43, 44):
        raise RuntimeError("method target/seed drift")
    if baseline.get("status") != "locked_reproduced" or baseline.get("task") != TARGET:
        raise RuntimeError("baseline provenance is not locked")
    if str(seed) not in baseline["source_roots"]:
        raise RuntimeError(f"seed absent from contract: {seed}")
    if audit.get("file_manifest_sha256") != LOCKED_MANIFEST_SHA256:
        raise RuntimeError("TweetEval data manifest drift")
    if audit.get("readiness_failures") != []:
        raise RuntimeError(f"TweetEval readiness failures: {audit['readiness_failures']}")


def make_tokenizer(model_name: str):
    try:
        tokenizer = validated.retention.base.LlamaTokenizer.from_pretrained(model_name)
    except Exception:
        tokenizer = validated.retention.base.AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_model(args, tokenizer, device):
    validated.TARGET_TASK = TARGET
    validated.PEER_TASKS = peer_tasks(TARGET)
    model, sim_modules, topology = validated.build_model(args, tokenizer, device)
    expected = {
        "shared_r": 4,
        "task_r": 1,
        "shared_b_experts": 2,
        "gamma": 0.75,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "active_private_tasks": [TARGET],
    }
    if topology != expected:
        raise RuntimeError(f"topology drift: {topology} != {expected}")
    return model, sim_modules, topology


def evaluate_state(
    model,
    sim_modules,
    state: dict[str, torch.Tensor],
    dataset,
    device,
    eval_batch_size: int,
) -> tuple[dict, np.ndarray, np.ndarray]:
    validated.retention.base.restore_trainable_state(model, state)
    validated.retention._set_fixed_gamma(sim_modules, 0.75)
    validated.retention.base.apply_task_residual_forward_mask(sim_modules, [TARGET])
    logits, labels = validated.collect_logits(
        model, dataset, TARGET, device, eval_batch_size
    )
    return classification_metrics(TARGET, logits, labels), logits, labels


def write_audits(
    output_dir: Path,
    checks: list[tuple[str, bool, object, object]],
    paths: dict[str, Path],
    baseline: dict,
) -> None:
    with (output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    with (output_dir / "consumed_feature_manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "feature_or_tensor", "source_artifact", "role", "stage", "shape_or_dim",
            "required_by_contract", "generated", "consumed_by_final_model",
            "compression_type", "pass",
        ])
        writer.writerow(["emotion_validation_text", "TweetEval official val", "model input", "eval", "374 rows", True, False, True, "none", True])
        for category in CATEGORIES:
            writer.writerow([category, "locked adapter checkpoints", "causal component", "eval", "checkpoint-defined", True, False, True, "none", True])
        writer.writerow(["test_rows", "forbidden", "forbidden", "none", "0", True, False, False, "none", True])
    with (output_dir / "baseline_provenance_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "baseline_id", "display_name", "source_artifact", "row_universe",
            "split_policy", "metric", "provenance_status", "allowed_claim",
        ])
        for name, path in paths.items():
            writer.writerow([
                name, name, path, f"{baseline['row_universe']['rows']} emotion rows",
                "frozen validation; test forbidden", baseline["metric"],
                "locked_reproduced", "validation-local component transplant",
            ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository_root", type=Path, default=ROOT)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--method_contract", type=Path, required=True)
    parser.add_argument("--baseline_contract", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--smoke_rows", type=int, default=0)
    args = parser.parse_args()

    args.repository_root = args.repository_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    method = load_json(args.method_contract)
    baseline = load_json(args.baseline_contract)
    audit = load_json(args.audit_manifest)
    validate_contracts(method, baseline, audit, args.seed)

    paths = checkpoint_paths(args.repository_root, baseline, args.seed)
    expected = baseline["checkpoints"][str(args.seed)]
    file_checks = []
    for name, path in paths.items():
        digest = sha256_file(path)
        passed = digest == expected[name]["sha256"]
        file_checks.append((f"{name}_sha256", passed, digest, expected[name]["sha256"]))
    if not all(check[1] for check in file_checks):
        raise RuntimeError(f"checkpoint provenance failed: {file_checks}")

    initial_training = load_checkpoint_state(paths["initial_training"])
    no_maintenance = load_checkpoint_state(paths["overwrite_noop"])
    pfm = load_checkpoint_state(paths["pfm_full"])
    validate_state_compatibility(initial_training, no_maintenance, pfm)
    peers = peer_tasks(TARGET)
    partition = partition_state(initial_training, TARGET, peers)

    integrity = {
        "target_private_unchanged_initial_training_to_noop": category_equal(initial_training, no_maintenance, partition, "target_private"),
        "target_head_unchanged_initial_training_to_noop": category_equal(initial_training, no_maintenance, partition, "target_head"),
        "shared_changed_initial_training_to_noop": category_changed_count(initial_training, no_maintenance, partition, "shared_substrate") > 0,
        "pfm_target_private_changed_from_noop": category_changed_count(no_maintenance, pfm, partition, "target_private") > 0,
        "pfm_non_target_state_matches_noop": all(
            category_equal(no_maintenance, pfm, partition, category)
            for category in ("shared_substrate", "peer_private", "target_head", "peer_head")
        ),
    }
    changed_counts = {
        "initial_training_to_noop": {
            category: category_changed_count(initial_training, no_maintenance, partition, category)
            for category in CATEGORIES
        },
        "noop_to_pfm": {
            category: category_changed_count(no_maintenance, pfm, partition, category)
            for category in CATEGORIES
        },
    }

    states = {
        "initial_training": initial_training,
        "overwrite_noop": no_maintenance,
        "initial_training_with_overwrite_shared": transplant_categories(
            initial_training, no_maintenance, partition, ["shared_substrate"]
        ),
        "overwrite_with_initial_training_shared": transplant_categories(
            no_maintenance, initial_training, partition, ["shared_substrate"]
        ),
        "overwrite_with_pfm_private": transplant_categories(
            no_maintenance, pfm, partition, ["target_private"]
        ),
        "pfm_full": pfm,
    }

    split = load_confirmation_split(args.dataset_root, TARGET, "val")
    if split["row_ids_sha256"] != baseline["row_universe"]["row_ids_sha256"]:
        raise RuntimeError("TweetEmotion validation row universe drift")
    texts = split["texts"]
    labels = split["labels"]
    row_ids = split["row_ids"]
    if args.smoke_rows:
        if not 0 < args.smoke_rows < len(texts):
            raise ValueError("smoke_rows must be smaller than the validation set")
        texts = texts[: args.smoke_rows]
        labels = labels[: args.smoke_rows]
        row_ids = row_ids[: args.smoke_rows]

    if not torch.cuda.is_available():
        raise RuntimeError("shared-component transplant requires a CUDA evaluator")
    device = torch.device("cuda")
    validated.retention.base.set_deterministic(args.seed)
    tokenizer = make_tokenizer(args.model)
    dataset = validated.retention.base.tokenize_data(texts, labels, tokenizer, args.max_length)
    model, sim_modules, topology = build_model(args, tokenizer, device)

    metrics = {}
    logits_by_variant = {}
    observed_labels = None
    for variant in VARIANTS:
        point, logits, current_labels = evaluate_state(
            model, sim_modules, states[variant], dataset, device, args.eval_batch_size
        )
        metrics[variant] = point
        logits_by_variant[variant] = logits
        if observed_labels is None:
            observed_labels = current_labels
        elif not np.array_equal(observed_labels, current_labels):
            raise RuntimeError("label order changed between transplanted states")
        print(
            f"[transplant] seed={args.seed} variant={variant} "
            f"macro_f1={point['official_metric']:.9f}",
            flush=True,
        )

    formal = args.smoke_rows == 0
    fresh_parity = {}
    for variant in ("initial_training", "overwrite_noop", "pfm_full"):
        difference = abs(metrics[variant]["official_metric"] - float(expected[variant]["expected_metric"]))
        fresh_parity[variant] = {
            "expected": float(expected[variant]["expected_metric"]),
            "observed": float(metrics[variant]["official_metric"]),
            "absolute_difference": difference,
            "passed": (difference <= 1e-12 if formal else True),
        }
    pfm_logit_difference = float(
        np.max(np.abs(logits_by_variant["overwrite_with_pfm_private"] - logits_by_variant["pfm_full"]))
    )
    metric_values = {name: float(value["official_metric"]) for name, value in metrics.items()}
    diagnostics = seed_diagnostics(
        metric_values,
        integrity,
        pfm_logit_difference,
    ) if formal else None

    checks = list(file_checks)
    checks.extend([
        ("validation_split_only", True, "val", "val"),
        ("row_universe", split["row_ids_sha256"] == baseline["row_universe"]["row_ids_sha256"], split["row_ids_sha256"], baseline["row_universe"]["row_ids_sha256"]),
        ("state_keys_and_shapes_compatible", True, len(initial_training), len(initial_training)),
        ("five_way_partition", all(partition[category] for category in ("shared_substrate", "target_private", "target_head")), {key: len(value) for key, value in partition.items()}, "required groups nonempty"),
        ("target_private_unchanged", integrity["target_private_unchanged_initial_training_to_noop"], integrity["target_private_unchanged_initial_training_to_noop"], True),
        ("target_head_unchanged", integrity["target_head_unchanged_initial_training_to_noop"], integrity["target_head_unchanged_initial_training_to_noop"], True),
        ("shared_changed", integrity["shared_changed_initial_training_to_noop"], integrity["shared_changed_initial_training_to_noop"], True),
        ("pfm_non_target_state_matches_noop", integrity["pfm_non_target_state_matches_noop"], integrity["pfm_non_target_state_matches_noop"], True),
        ("fresh_checkpoint_metric_parity", all(item["passed"] for item in fresh_parity.values()), fresh_parity, "all <=1e-12 in formal"),
        ("optimizer_updates", True, 0, 0),
        ("test_rows_loaded", True, 0, 0),
    ])
    write_audits(args.output_dir, checks, paths, baseline)
    if not all(check[1] for check in checks):
        raise RuntimeError("transplant implementation/provenance audit failed")

    prediction_payload = {"labels": observed_labels, "row_ids": np.asarray(row_ids)}
    prediction_payload.update({f"logits__{name}": value for name, value in logits_by_variant.items()})
    np.savez_compressed(args.output_dir / "predictions.npz", **prediction_payload)
    payload = {
        "experiment": "tweetemotion_shared_component_transplant",
        "status": "smoke_complete" if not formal else "complete",
        "seed": args.seed,
        "formal": formal,
        "split": {
            "name": "validation",
            "rows": len(texts),
            "full_row_ids_sha256": split["row_ids_sha256"],
        },
        "topology": topology,
        "source_checkpoints": {
            name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()
        },
        "partition": {
            category: {
                "tensor_count": len(partition[category]),
                "parameter_count": int(sum(initial_training[name].numel() for name in partition[category])),
            }
            for category in CATEGORIES
        },
        "fingerprints": {
            "initial_training": category_fingerprints(initial_training, partition),
            "overwrite_noop": category_fingerprints(no_maintenance, partition),
            "pfm_full": category_fingerprints(pfm, partition),
        },
        "changed_tensor_counts": changed_counts,
        "integrity": integrity,
        "fresh_metric_parity": fresh_parity,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "prediction_artifact": str(args.output_dir / "predictions.npz"),
    }
    (args.output_dir / "result.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
