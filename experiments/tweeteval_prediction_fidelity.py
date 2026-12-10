#!/usr/bin/env python3
"""Eval-only anchor/non-anchor function-fidelity audit for completed TweetEval PFM arms."""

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

from experiments import tweeteval_emotion_test_evaluation as confirmation  # noqa: E402
from pfm.tweeteval_protocol import (  # noqa: E402
    load_train_val,
    sha_json,
    stable_seed,
    validate_against_audit,
)
from pfm.tweeteval_confirmation import source_entries  # noqa: E402
from tools.prediction_fidelity_metrics import (  # noqa: E402
    fidelity_metrics,
    sha256_file,
    stratified_holdout_indices,
)


ARMS = (
    "no_maintenance",
    "private_kd",
    "private_label",
    "shuffled_private_kd",
    "shared_kd",
    "matched_shared_kd",
)
SEEDS = (42, 43, 44)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def stable_u32(*parts: object) -> int:
    payload = "::".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=4).digest(), "little")


def collect(model, dataset, task: str, device, batch_size: int, indices=None):
    logits, labels = confirmation.validated.collect_logits(
        model, dataset, task, device, batch_size, indices
    )
    return np.asarray(logits), np.asarray(labels, dtype=np.int64)


def recovery_fraction(noop_kl: float, private_kl: float) -> float:
    return float((noop_kl - private_kl) / noop_kl) if noop_kl > 0 else 0.0


def run(args) -> dict:
    contract = load_json(args.contract)
    audit = load_json(args.audit_manifest)
    confirmation.validate_contract(contract, audit, args.target_task)
    data = load_train_val(args.dataset_root)
    validate_against_audit(data, audit, args.target_task)

    tokenizer = confirmation.make_tokenizer(args)
    target_train = data[args.target_task]["train"]
    target_val = data[args.target_task]["val"]
    train_dataset = confirmation.validated.retention.base.tokenize_data(
        target_train["texts"], target_train["labels"], tokenizer, args.max_length
    )
    val_dataset = confirmation.validated.retention.base.tokenize_data(
        target_val["texts"], target_val["labels"], tokenizer, args.max_length
    )
    device = confirmation.require_cuda()
    model, sim_modules, topology = confirmation.build_eval_model(
        args.target_task, args, tokenizer, device
    )
    all_entries = source_entries(contract, args.repository_root, args.target_task)
    output_rows = []
    per_seed = {}

    for seed in SEEDS:
        source_root = args.repository_root / contract["source_roots"][args.target_task][str(seed)]
        teacher_path = source_root / "teacher_cache.npz"
        manifest_path = source_root / "anchor_manifest.json"
        teacher_cache = np.load(teacher_path)
        anchor_indices = np.asarray(teacher_cache["indices"], dtype=np.int64)
        anchor_manifest = load_json(manifest_path)
        if sha_json(anchor_indices.tolist()) != anchor_manifest["indices_sha256"]:
            raise RuntimeError(f"anchor index hash mismatch task={args.target_task} seed={seed}")
        if sha_json([target_train["row_ids"][int(i)] for i in anchor_indices]) != anchor_manifest["row_ids_sha256"]:
            raise RuntimeError(f"anchor row hash mismatch task={args.target_task} seed={seed}")
        train_cal_indices = stratified_holdout_indices(
            np.asarray(target_train["labels"], dtype=np.int64),
            excluded=set(map(int, anchor_indices)),
            count=min(args.train_cal_rows, len(target_train["labels"]) - len(anchor_indices)),
            seed=stable_u32(args.data_seed, args.target_task, "function_fidelity_train_cal"),
        )
        if set(map(int, anchor_indices)) & set(map(int, train_cal_indices)):
            raise RuntimeError("anchor/train-cal overlap")
        val_hashes = set(target_val["normalized_hashes"])
        if any(target_train["normalized_hashes"][int(i)] in val_hashes for i in train_cal_indices):
            raise RuntimeError("train-cal/validation normalized-text overlap")
        universes = {
            "anchor": (train_dataset, anchor_indices.tolist()),
            "train_cal": (train_dataset, train_cal_indices.tolist()),
            "validation": (val_dataset, None),
        }

        entries = {
            str(entry["arm"]): entry
            for entry in all_entries
            if int(entry["seed"]) == seed
            and str(entry["arm"]) in {"post_initial_training", *ARMS}
        }
        if set(entries) != {"post_initial_training", *ARMS}:
            raise RuntimeError(f"source entry set mismatch: {sorted(entries)}")

        initial_training = {}
        confirmation.load_entry(model, sim_modules, entries["post_initial_training"])
        for universe, (dataset, indices) in universes.items():
            logits, labels = collect(
                model, dataset, args.target_task, device, args.eval_batch_size, indices
            )
            initial_training[universe] = {"logits": logits, "labels": labels}
        cached_teacher = np.asarray(teacher_cache["teacher"], dtype=np.float64)
        fresh_teacher = initial_training["anchor"]["logits"].astype(np.float64)
        teacher_max_abs = float(np.max(np.abs(cached_teacher - fresh_teacher)))
        teacher_prediction_equal = bool(
            np.array_equal(cached_teacher.argmax(axis=-1), fresh_teacher.argmax(axis=-1))
        )
        if not teacher_prediction_equal:
            raise RuntimeError(f"fresh initial_training teacher prediction mismatch seed={seed}")

        seed_payload = {
            "source_root": str(source_root),
            "source_root_contract": contract["source_roots"][args.target_task][str(seed)],
            "anchor_indices_sha256": anchor_manifest["indices_sha256"],
            "train_cal_indices_sha256": sha_json(train_cal_indices.tolist()),
            "teacher_cache_sha256": sha256_file(teacher_path),
            "teacher_fresh_reload_max_abs": teacher_max_abs,
            "teacher_predictions_equal": teacher_prediction_equal,
            "arms": {},
        }
        prediction_root = args.output_dir / "predictions" / f"seed{seed}"
        prediction_root.mkdir(parents=True, exist_ok=True)

        for arm in ARMS:
            entry = entries[arm]
            confirmation.load_entry(model, sim_modules, entry)
            seed_payload["arms"][arm] = {}
            for universe, (dataset, indices) in universes.items():
                logits, labels = collect(
                    model, dataset, args.target_task, device, args.eval_batch_size, indices
                )
                reference = initial_training[universe]
                if not np.array_equal(labels, reference["labels"]):
                    raise RuntimeError("labels changed across checkpoints")
                metrics, _ = fidelity_metrics(
                    args.target_task, labels, reference["logits"], logits
                )
                seed_payload["arms"][arm][universe] = metrics
                np.savez_compressed(
                    prediction_root / f"{arm}_{universe}.npz",
                    logits=logits,
                    initial_training_logits=reference["logits"],
                    labels=labels,
                )
                output_rows.append(
                    {
                        "task": args.target_task,
                        "seed": seed,
                        "arm": arm,
                        "universe": universe,
                        **{
                            key: value
                            for key, value in metrics.items()
                            if not isinstance(value, list)
                        },
                    }
                )

        gates = {}
        for universe in ("train_cal", "validation"):
            no_maintenance = seed_payload["arms"]["no_maintenance"][universe]
            private = seed_payload["arms"]["private_kd"][universe]
            shuffled = seed_payload["arms"]["shuffled_private_kd"][universe]
            fraction = recovery_fraction(
                no_maintenance["initial_training_to_arm_kl_t2"], private["initial_training_to_arm_kl_t2"]
            )
            gates[universe] = {
                "private_kl_lower_than_noop": private["initial_training_to_arm_kl_t2"] < no_maintenance["initial_training_to_arm_kl_t2"],
                "private_kl_lower_than_shuffled": private["initial_training_to_arm_kl_t2"] < shuffled["initial_training_to_arm_kl_t2"],
                "kl_recovery_fraction": fraction,
                "kl_recovery_fraction_at_least_0p50": fraction >= 0.50,
                "private_agreement_higher_than_noop": private["prediction_agreement"] > no_maintenance["prediction_agreement"],
            }
            gates[universe]["passed"] = all(
                value for key, value in gates[universe].items()
                if key != "kl_recovery_fraction"
            )
        seed_payload["gates"] = gates
        seed_payload["passed"] = all(item["passed"] for item in gates.values())
        per_seed[str(seed)] = seed_payload

    confirmatory = args.target_task == "emotion"
    passed = all(payload["passed"] for payload in per_seed.values())
    summary = {
        "experiment": "pfm_tweeteval_anchor_generalization",
        "status": "complete",
        "task": args.target_task,
        "analysis_tier": "validation_only_existing_checkpoint_eval",
        "confirmatory_task": confirmatory,
        "passed": passed if confirmatory else None,
        "decision": (
            "anchor_generalization_confirmed" if confirmatory and passed
            else "anchor_generalization_failed" if confirmatory
            else "diagnostic_only"
        ),
        "official_test_opened": False,
        "topology": topology,
        "row_universe": {
            "anchor_rows": 256,
            "train_cal_rows": args.train_cal_rows,
            "validation_rows": len(target_val["labels"]),
        },
        "per_seed": per_seed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    if output_rows:
        with (args.output_dir / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_task", choices=("emotion", "irony"), required=True)
    parser.add_argument("--repository_root", type=Path, default=ROOT)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--train_cal_rows", type=int, default=512)
    parser.add_argument("--data_seed", type=int, default=42)
    args = parser.parse_args()
    args.repository_root = args.repository_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    confirmation.validated.retention.base.set_deterministic(42)
    run(args)


if __name__ == "__main__":
    main()
