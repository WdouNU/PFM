#!/usr/bin/env python3
"""One-time eval-only TweetEval validation parity and official-test confirmation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import tweeteval_emotion_pfm as validated  # noqa: E402
from pfm.tweeteval_protocol import (  # noqa: E402
    NUM_LABELS,
    classification_metrics,
    peer_tasks,
)
from pfm.tweeteval_confirmation import (  # noqa: E402
    CONFIRMATION_ARMS,
    CONFIRMATION_SEEDS,
    expected_validation_metric,
    load_confirmation_split,
    sha256_file,
    source_entries,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def validate_contract(contract: dict, audit: dict, task: str) -> None:
    if contract.get("status") != "frozen_before_official_test_access":
        raise RuntimeError("test confirmation contract is not frozen")
    if task not in contract["dataset"]["tasks"]:
        raise RuntimeError(f"task not frozen in contract: {task}")
    if tuple(contract["seeds"]) != CONFIRMATION_SEEDS:
        raise RuntimeError("seed set drift")
    if tuple(contract["report_all_arms"]) != CONFIRMATION_ARMS:
        raise RuntimeError("arm set/order drift")
    if contract["primary_arm"] != "private_kd" or contract["locked_baseline"] != "no_maintenance":
        raise RuntimeError("primary comparison drift")
    if audit.get("file_manifest_sha256") != contract["dataset"]["file_manifest_sha256"]:
        raise RuntimeError("TweetEval file manifest drift")
    if audit.get("readiness_failures") != []:
        raise RuntimeError(f"TweetEval data readiness failed: {audit['readiness_failures']}")
    expected = contract["dataset"]["tasks"][task]
    observed = audit["tasks"][task]["splits"]["test"]
    if int(observed["usable_rows"]) != int(expected["test_rows"]):
        raise RuntimeError("test row-count drift")
    if observed["row_manifest_sha256"] != expected["test_row_manifest_sha256"]:
        raise RuntimeError("test row-manifest drift")
    if observed["labels"] != expected["labels"]:
        raise RuntimeError("test label-histogram drift")
    overlap = audit["tasks"][task]["cross_split_normalized_overlap"]
    if int(overlap["train_test"]) != 0 or int(overlap["val_test"]) != 0:
        raise RuntimeError(f"target-level split overlap detected: {overlap}")


def build_eval_model(task: str, args, tokenizer, device):
    validated.TARGET_TASK = task
    validated.PEER_TASKS = peer_tasks(task)
    model, sim_modules, topology = validated.build_model(args, tokenizer, device)
    expected_topology = {
        "shared_r": 4,
        "task_r": 1,
        "shared_b_experts": 2,
        "gamma": 0.75,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "active_private_tasks": [task],
    }
    if topology != expected_topology:
        raise RuntimeError(f"topology drift: {topology}")
    return model, sim_modules, topology


def tokenize_split(payload: dict, tokenizer, max_length: int):
    return validated.retention.base.tokenize_data(
        payload["texts"], payload["labels"], tokenizer, max_length
    )


def evaluate_loaded(model, dataset, task: str, device, batch_size: int) -> dict:
    logits, labels = validated.collect_logits(
        model, dataset, task, device, batch_size
    )
    return {
        "metrics": classification_metrics(task, logits, labels),
        "logits": logits,
        "labels": labels,
    }


def load_entry(model, sim_modules, entry: dict) -> None:
    checkpoint = Path(entry["checkpoint"])
    validated.retention.base.load_trainable_checkpoint(model, str(checkpoint))
    validated.retention._set_fixed_gamma(sim_modules, 0.75)
    validated.retention.base.apply_task_residual_forward_mask(
        sim_modules, [validated.TARGET_TASK]
    )


def entry_id(entry: dict) -> str:
    return f"seed{entry['seed']}_{entry['arm']}"


def run_validation_phase(args, contract: dict, audit: dict) -> None:
    if (args.output_dir / "TEST_ACCESS_STARTED").exists():
        raise RuntimeError("validation phase cannot run after test access")
    split = load_confirmation_split(args.dataset_root, args.target_task, "val")
    tokenizer = make_tokenizer(args)
    dataset = tokenize_split(split, tokenizer, args.max_length)
    device = require_cuda()
    model, sim_modules, topology = build_eval_model(
        args.target_task, args, tokenizer, device
    )

    tolerance = float(
        contract["validation_parity_requirement"]["fresh_metric_absolute_tolerance"]
    )
    results = {}
    for entry in source_entries(contract, args.repository_root, args.target_task):
        for key in ("checkpoint", "summary", "prediction"):
            if not Path(entry[key]).is_file():
                raise FileNotFoundError(entry[key])
        load_entry(model, sim_modules, entry)
        fresh = evaluate_loaded(
            model, dataset, args.target_task, device, args.eval_batch_size
        )
        source_summary = load_json(Path(entry["summary"]))
        expected_metric = expected_validation_metric(source_summary, str(entry["arm"]))
        saved = np.load(Path(entry["prediction"]))
        saved_labels = saved["labels"]
        saved_logits = saved["logits"]
        labels_equal = bool(np.array_equal(fresh["labels"], saved_labels))
        logits_shape_equal = fresh["logits"].shape == saved_logits.shape
        predictions_equal = bool(
            logits_shape_equal
            and np.array_equal(
                fresh["logits"].argmax(axis=-1), saved_logits.argmax(axis=-1)
            )
        )
        max_abs_logit_difference = (
            float(np.max(np.abs(fresh["logits"] - saved_logits)))
            if logits_shape_equal
            else float("inf")
        )
        fresh_metric = float(fresh["metrics"]["official_metric"])
        metric_difference = abs(fresh_metric - expected_metric)
        result = {
            "seed": int(entry["seed"]),
            "arm": str(entry["arm"]),
            "checkpoint": str(entry["checkpoint"]),
            "checkpoint_sha256": sha256_file(Path(entry["checkpoint"])),
            "source_summary": str(entry["summary"]),
            "source_summary_sha256": sha256_file(Path(entry["summary"])),
            "saved_prediction": str(entry["prediction"]),
            "saved_prediction_sha256": sha256_file(Path(entry["prediction"])),
            "expected_validation_metric": expected_metric,
            "fresh_validation_metric": fresh_metric,
            "metric_absolute_difference": metric_difference,
            "labels_equal": labels_equal,
            "predictions_equal": predictions_equal,
            "max_abs_logit_difference": max_abs_logit_difference,
            "passed": bool(
                labels_equal and predictions_equal and metric_difference <= tolerance
            ),
        }
        results[entry_id(entry)] = result
        print(
            f"[validation-parity] {entry_id(entry)} metric={fresh_metric:.9f} "
            f"diff={metric_difference:.3e} labels={labels_equal} "
            f"predictions={predictions_equal}",
            flush=True,
        )
    passed = all(item["passed"] for item in results.values())
    payload = {
        "experiment": "pfm_tweeteval_official_test_validation_parity",
        "task": args.target_task,
        "status": "complete",
        "passed": passed,
        "test_opened": False,
        "split": {
            "rows": len(split["rows"]),
            "row_ids_sha256": split["row_ids_sha256"],
            "label_histogram": split["label_histogram"],
        },
        "topology": topology,
        "entries": results,
    }
    path = args.output_dir / "validation_parity.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if not passed:
        raise RuntimeError("validation fresh-reload parity failed; test access forbidden")
    (args.output_dir / "VALIDATION_PARITY_PASS").write_text(utc_now() + "\n")


def run_test_phase(args, contract: dict, audit: dict) -> None:
    parity_path = args.output_dir / "validation_parity.json"
    parity = load_json(parity_path)
    if parity.get("passed") is not True or parity.get("test_opened") is not False:
        raise RuntimeError("valid validation-only parity artifact required")
    started = args.output_dir / "TEST_ACCESS_STARTED"
    if (args.output_dir / "TEST_CONSUMED").exists() or started.exists():
        raise RuntimeError("official test was already opened; rerun forbidden")
    started.write_text(utc_now() + "\n")

    # This is deliberately the first model-evaluation path that opens test.
    split = load_confirmation_split(args.dataset_root, args.target_task, "test")
    expected = contract["dataset"]["tasks"][args.target_task]
    if len(split["rows"]) != int(expected["test_rows"]):
        raise RuntimeError("test rows changed after authorization")
    if split["label_histogram"] != expected["labels"]:
        raise RuntimeError("test labels changed after authorization")

    tokenizer = make_tokenizer(args)
    dataset = tokenize_split(split, tokenizer, args.max_length)
    device = require_cuda()
    model, sim_modules, topology = build_eval_model(
        args.target_task, args, tokenizer, device
    )
    prediction_dir = args.output_dir / "test_predictions"
    prediction_dir.mkdir(exist_ok=True)
    results = {}
    for entry in source_entries(contract, args.repository_root, args.target_task):
        load_entry(model, sim_modules, entry)
        active = evaluate_loaded(
            model, dataset, args.target_task, device, args.eval_batch_size
        )
        knockout_metrics = None
        if entry["arm"] == "private_kd":
            with validated.zero_target_private_b(sim_modules):
                knockout = evaluate_loaded(
                    model, dataset, args.target_task, device, args.eval_batch_size
                )
            knockout_metrics = knockout["metrics"]
        name = entry_id(entry)
        prediction_path = prediction_dir / f"{name}.npz"
        np.savez_compressed(
            prediction_path,
            logits=active["logits"],
            labels=active["labels"],
            row_ids=np.asarray(split["row_ids"]),
        )
        results[name] = {
            "seed": int(entry["seed"]),
            "arm": str(entry["arm"]),
            "checkpoint": str(entry["checkpoint"]),
            "checkpoint_sha256": sha256_file(Path(entry["checkpoint"])),
            "official_test_metrics": active["metrics"],
            "private_b_knockout_metrics": knockout_metrics,
            "prediction_artifact": str(prediction_path),
            "prediction_sha256": sha256_file(prediction_path),
        }
        print(
            f"[official-test] {name} "
            f"metric={active['metrics']['official_metric']:.9f}",
            flush=True,
        )
    payload = {
        "experiment": "pfm_tweeteval_emotion_test_evaluation_task",
        "task": args.target_task,
        "status": "complete",
        "test_consumed": True,
        "test_access_started_at": started.read_text().strip(),
        "test_access_completed_at": utc_now(),
        "split": {
            "rows": len(split["rows"]),
            "row_ids_sha256": split["row_ids_sha256"],
            "label_histogram": split["label_histogram"],
            "official_metric": expected["official_metric"],
        },
        "topology": topology,
        "entries": results,
    }
    result_path = args.output_dir / "official_test_results.json"
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (args.output_dir / "TEST_CONSUMED").write_text(
        json.dumps(
            {
                "task": args.target_task,
                "completed_at": payload["test_access_completed_at"],
                "result": str(result_path),
                "result_sha256": sha256_file(result_path),
                "policy": "no rerun, retuning, or method reselection",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def require_cuda() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("official-test confirmation requires CUDA")
    return device


def make_tokenizer(args):
    try:
        tokenizer = validated.retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = validated.retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--target_task", choices=("emotion", "irony"), required=True)
    parser.add_argument("--repository_root", type=Path, default=ROOT)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--audit_manifest", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    args = parser.parse_args()

    args.repository_root = args.repository_root.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    contract = load_json(args.contract)
    audit = load_json(args.audit_manifest)
    validate_contract(contract, audit, args.target_task)
    validated.retention.base.set_deterministic(42)
    if args.phase == "validation":
        run_validation_phase(args, contract, audit)
    else:
        run_test_phase(args, contract, audit)


if __name__ == "__main__":
    main()
