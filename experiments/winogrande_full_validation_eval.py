#!/usr/bin/env python3
"""Re-evaluate WinoGrande PFM checkpoints on the complete validation set."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import winogrande_pfm as base  # noqa: E402
from pfm.winogrande_protocol import (  # noqa: E402
    PEERS,
    SOURCE_ARMS,
    TARGET,
    source_competence_gate,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-root", type=Path, required=True)
    parser.add_argument("--acquisition-source-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44, 45), required=True)
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--base-model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--target-limit", type=int, default=0)
    parser.add_argument("--peer-limit", type=int, default=250)
    parser.add_argument("--arms", nargs="+", default=list(SOURCE_ARMS))
    parser.add_argument("--method-contract", type=Path, required=True)
    parser.add_argument("--baseline-contract", type=Path, required=True)
    args = parser.parse_args()
    if args.target_limit != 0 or args.peer_limit != 250:
        raise RuntimeError("formal row-universe contract drift")
    if not set(args.arms).issubset(SOURCE_ARMS):
        raise RuntimeError("unknown source arm")
    for path in (args.method_contract, args.baseline_contract):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.acquisition_source_summary.is_file():
        raise FileNotFoundError(args.acquisition_source_summary)

    acquisition_source = json.loads(args.acquisition_source_summary.read_text())
    if int(acquisition_source.get("seed", -1)) != args.seed:
        raise RuntimeError("acquisition source seed mismatch")
    if acquisition_source.get("target") != TARGET:
        raise RuntimeError("acquisition source target mismatch")
    competence = source_competence_gate(acquisition_source)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.method_contract, args.output_dir / "method_contract.json")
    shutil.copy2(args.baseline_contract, args.output_dir / "baseline_contract.json")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_runtime, eval_runtime = base.import_runtime(args.runtime_repo)
    tokenizer = train_runtime.LlamaTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("full confirmation evaluation requires CUDA")
    build_args = argparse.Namespace(
        base_model=args.base_model,
        gradient_checkpointing=False,
    )
    model = base.build_model(build_args, train_runtime, tokenizer, device)

    summaries = {}
    expected_target_hash = None
    expected_peer_hashes = None
    for arm in args.arms:
        arm_root = args.seed_root / arm
        checkpoint = arm_root / "post_interference_adapter.pt"
        source_summary_path = arm_root / "summary.json"
        if not checkpoint.is_file() or not source_summary_path.is_file():
            raise FileNotFoundError(f"missing source artifact for {arm}: {arm_root}")
        metadata = base.load_adapter(model, checkpoint)
        base.configure_adapter_trainability(model)
        base.set_gamma(model, 0.75)
        source_summary = json.loads(source_summary_path.read_text())
        if (base.file_sha256(checkpoint) != source_summary["checkpoint_sha256"]
                or source_summary["integrity"]["parent_sha256"] != base.source_parent_sha256(acquisition_source)
                or metadata["model_seed"] != args.seed or metadata["arm"] != arm):
            raise RuntimeError("Full evaluation checkpoint or acquisition identity mismatch")
        if int(source_summary["seed"]) != args.seed or source_summary["arm"] != arm:
            raise RuntimeError("source summary seed/arm mismatch")
        active = base.eval_phrase(
            model,
            tokenizer,
            eval_runtime,
            args.eval_root,
            TARGET,
            args.target_limit,
            args.output_dir / arm / "target_predictions_full.jsonl",
        )
        target = {
            "active_phrase_accuracy": active["accuracy"],
            "rows": active["rows"],
            "row_sha256": active["row_sha256"],
        }
        if target["rows"] != 1267:
            raise RuntimeError(f"expected 1267 WinoGrande rows, got {target['rows']}")
        peer_scores = {}
        peer_hashes = {}
        for peer in PEERS:
            point = base.eval_phrase(
                model,
                tokenizer,
                eval_runtime,
                args.eval_root,
                peer,
                args.peer_limit,
                args.output_dir / arm / f"peer_predictions_{peer}.jsonl",
            )
            if point["rows"] != 250:
                raise RuntimeError(f"expected 250 peer rows for {peer}")
            peer_scores[peer] = float(point["accuracy"])
            peer_hashes[peer] = point["row_sha256"]
        if expected_target_hash is None:
            expected_target_hash = target["row_sha256"]
            expected_peer_hashes = peer_hashes
        if target["row_sha256"] != expected_target_hash or peer_hashes != expected_peer_hashes:
            raise RuntimeError("evaluation row universe changed across arms")
        summary = {
            "status": "completed",
            "experiment": "winogrande_formal_full_validation_eval",
            "provenance_tier": "same_parent_checkpoint_re_evaluation",
            "seed": args.seed,
            "arm": arm,
            "target": target,
            "peer_final": {
                "phrase_scores": peer_scores,
                "phrase_macro": float(np.mean(list(peer_scores.values()))),
                "row_sha256": peer_hashes,
            },
            "source": {
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": base.file_sha256(checkpoint),
                "summary": str(source_summary_path),
                "source_summary": str(source_summary_path),
                "acquisition_source_summary": str(args.acquisition_source_summary),
                "source_competence": competence,
                "parent_sha256": source_summary["integrity"]["parent_sha256"],
                "interference_stream_sha256": source_summary["integrity"][
                    "interference_stream_sha256"
                ],
                "non_target_adapter_sha256": source_summary["integrity"][
                    "adapter_partitions"
                ]["non_target_adapter_sha256"],
                "metadata": metadata,
            },
            "integrity": {
                "target_rows": target["rows"],
                "target_row_sha256": target["row_sha256"],
                "peer_rows_each": args.peer_limit,
                "peer_row_sha256": peer_hashes,
                "source_integrity_passed": bool(
                    source_summary["integrity"]["parent_hash_match"]
                    and source_summary["integrity"]["interference_stream_hash_match"]
                    and source_summary["integrity"]["maintenance_isolation_pass"]
                ),
                "source_competence_passed": competence["passed"],
            },
        }
        arm_out = args.output_dir / arm
        arm_out.mkdir(parents=True, exist_ok=True)
        (arm_out / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        summaries[arm] = summary
        print(
            f"[FullEval] seed={args.seed} arm={arm} "
            f"target={target['active_phrase_accuracy']:.6f} "
            f"peer={summary['peer_final']['phrase_macro']:.6f}",
            flush=True,
        )
    (args.output_dir / "evaluation_manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "seed": args.seed,
                "arms": list(summaries),
                "target_rows": 1267,
                "target_row_sha256": expected_target_hash,
                "peer_rows_each": 250,
                "peer_row_sha256": expected_peer_hashes,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
