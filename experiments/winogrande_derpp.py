#!/usr/bin/env python3
"""Same-parent, presentation-matched token KD + CE replay for WinoGrande."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import winogrande_pfm as base  # noqa: E402
from pfm.winogrande_protocol import PEERS, TARGET, derpp_token_loss  # noqa: E402
from tools.build_commonsense_streams import TASKS, TASK_TO_ID, stable_seed  # noqa: E402


OFFICIAL_MAMMOTH_COMMIT = "e75a491c69fd729edeb01431afb753d9157d9a81"


def run_derpp_event(
    model,
    optimizer,
    anchor_positions,
    anchor_indices,
    teacher_cache,
    token_cache,
    collator,
    device,
    temperature,
):
    optimizer.zero_grad(set_to_none=True)
    losses = []
    model.eval()
    for position in anchor_positions:
        source_index = anchor_indices[position]
        batch = base.collate_rows([source_index], token_cache, collator, device)
        base.set_model_task(model, TARGET)
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        ).logits[0]
        student = base.answer_token_logits(logits, batch["labels"][0])
        teacher = teacher_cache["teacher"][position].to(device)
        labels = teacher_cache["labels"][position].to(device)
        loss = derpp_token_loss(
            student, teacher, labels, temperature=temperature, alpha=0.5, beta=0.5
        )
        (loss / len(anchor_positions)).backward()
        losses.append(float(loss.detach().cpu()))
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    grad_norm = float(torch.sqrt(sum(g.float().pow(2).sum() for g in gradients)).item())
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.train()
    return float(np.mean(losses)), grad_norm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(42, 43, 44, 45), required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eligibility-manifest", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method-contract", type=Path, required=True)
    parser.add_argument("--baseline-contract", type=Path, required=True)
    parser.add_argument("--base-model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument("--main-lr", type=float, default=3e-4)
    parser.add_argument("--replay-lr", type=float, default=6e-5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--anchor-rows", type=int, default=256)
    parser.add_argument("--replay-rows", type=int, default=8)
    parser.add_argument("--replay-interval", type=int, default=64)
    parser.add_argument("--peer-limit", type=int, default=250)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.anchor_rows, args.replay_rows, args.replay_interval) != (256, 8, 64):
        raise RuntimeError("DER++ storage/compute contract drift")
    for path in (
        args.plan,
        args.data,
        args.eligibility_manifest,
        args.parent,
        args.source_summary,
        args.method_contract,
        args.baseline_contract,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.method_contract, args.output_dir / "method.json")
    shutil.copy2(args.baseline_contract, args.output_dir / "baseline.json")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_runtime, eval_runtime = base.import_runtime(args.runtime_repo)
    tokenizer = train_runtime.LlamaTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    rows = json.loads(args.data.read_text())
    if isinstance(rows, dict):
        rows = rows["train"]
    raw_plan = json.loads(args.plan.read_text())
    plan = base.normalize_action_plan(raw_plan, TARGET, args.anchor_rows)
    if int(plan["model_seed"]) != args.seed:
        raise RuntimeError("plan seed mismatch")
    if base.file_sha256(args.data) != plan["source_sha256"]:
        raise RuntimeError("training-data hash mismatch")
    if any(int(item["task_id"]) == TASK_TO_ID[TARGET] for item in plan["interference_batches"]):
        raise RuntimeError("target leaked into interference")
    if args.smoke:
        plan["interference_batches"] = plan["interference_batches"][:16]
        plan["interference_optimizer_steps"] = 16
        args.replay_interval = 16
        args.replay_rows = 2

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("DER++ true-backward control requires CUDA")
    build_args = argparse.Namespace(
        base_model=args.base_model,
        gradient_checkpointing=True,
    )
    model = base.build_model(build_args, train_runtime, tokenizer, device)
    metadata = base.load_adapter(model, args.parent)
    base.configure_adapter_trainability(model)
    base.set_gamma(model, 0.75)
    source_summary = json.loads(args.source_summary.read_text())
    if metadata.get("target") != TARGET or int(metadata.get("model_seed", -1)) != args.seed:
        raise RuntimeError("same-parent metadata mismatch")
    parent_hash = base.file_sha256(args.parent)
    if parent_hash != base.source_parent_sha256(source_summary):
        raise RuntimeError("same-parent SHA256 mismatch")

    token_cache = base.TokenCache(rows, tokenizer, train_runtime, 512)
    collator = train_runtime.TaskAwareDataCollator(tokenizer)
    teacher_cache = base.build_teacher_cache(
        model,
        plan["anchor_indices"],
        token_cache,
        collator,
        TARGET,
        device,
        stable_seed(plan["data_seed"], TARGET, "teacher_shuffle"),
    )
    named = base.adapter_named_parameters(model)
    main_optimizer, main_scheduler = base.optimizer_and_scheduler(
        (parameter for _, parameter in named),
        args.main_lr,
        len(plan["interference_batches"]),
    )
    replay_optimizer, _ = base.optimizer_and_scheduler(
        (parameter for _, parameter in named),
        args.replay_lr,
        max(1, len(plan["interference_batches"]) // args.replay_interval),
    )
    anchor_cycle = base.AnchorCycle(
        len(plan["anchor_indices"]),
        args.replay_rows,
        stable_seed(plan["data_seed"], TARGET, "derpp_anchor_cycle"),
    )
    target_hash_before = base.adapter_partition_hashes(model, TARGET)[
        "target_private_sha256"
    ]
    wall_start = time.perf_counter()
    replay_losses = []
    replay_norms = []
    main_losses = []
    model.train()
    for step, item in enumerate(plan["interference_batches"], start=1):
        task = TASKS[int(item["task_id"])]
        if task == TARGET:
            raise RuntimeError("target leaked into interference")
        base.set_model_task(model, task)
        batch = base.collate_rows(item["row_indices"], token_cache, collator, device)
        main_optimizer.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite main loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter for _, parameter in named], 0.3)
        main_optimizer.step()
        main_scheduler.step()
        main_losses.append(float(loss.detach().cpu()))
        if step % args.replay_interval == 0:
            replay_loss, replay_norm = run_derpp_event(
                model,
                replay_optimizer,
                anchor_cycle.next(),
                plan["anchor_indices"],
                teacher_cache,
                token_cache,
                collator,
                device,
                args.temperature,
            )
            replay_losses.append(replay_loss)
            replay_norms.append(replay_norm)
        if step == 1 or step % 100 == 0 or step == len(plan["interference_batches"]):
            print(
                f"[Wino DER++] step={step}/{len(plan['interference_batches'])} "
                f"main={main_losses[-1]:.6f} replay_events={len(replay_losses)}",
                flush=True,
            )

    active = base.eval_phrase(
        model,
        tokenizer,
        eval_runtime,
        args.eval_root,
        TARGET,
        4 if args.smoke else 0,
        args.output_dir / "target_predictions_full.jsonl",
    )
    target = {
        "active_phrase_accuracy": active["accuracy"],
        "rows": active["rows"],
        "row_sha256": active["row_sha256"],
    }
    if not args.smoke and target["rows"] != 1267:
        raise RuntimeError("formal WinoGrande row universe is not 1267")
    peer_scores = {}
    peer_hashes = {}
    for peer in PEERS:
        point = base.eval_phrase(
            model,
            tokenizer,
            eval_runtime,
            args.eval_root,
            peer,
            4 if args.smoke else args.peer_limit,
            args.output_dir / f"peer_predictions_{peer}.jsonl",
        )
        peer_scores[peer] = float(point["accuracy"])
        peer_hashes[peer] = point["row_sha256"]
    checkpoint = args.output_dir / "post_interference_adapter.pt"
    base.save_adapter(
        model,
        checkpoint,
        {
            "target": TARGET,
            "model_seed": args.seed,
            "arm": "derpp_budget_matched",
            "parent_sha256": parent_hash,
            "interference_stream_sha256": plan["interference_stream_sha256"],
        },
    )
    expected_events = len(plan["interference_batches"]) // args.replay_interval
    expected_rows = expected_events * args.replay_rows
    optimizer_ids = {
        id(parameter)
        for group in replay_optimizer.param_groups
        for parameter in group["params"]
    }
    checks = [
        ("parent_hash_match", parent_hash == base.source_parent_sha256(source_summary), parent_hash, base.source_parent_sha256(source_summary)),
        ("target_excluded", all(int(item["task_id"]) != TASK_TO_ID[TARGET] for item in plan["interference_batches"]), True, True),
        ("replay_event_count", len(replay_losses) == expected_events, len(replay_losses), expected_events),
        ("replay_row_count", len(replay_losses) * args.replay_rows == expected_rows, len(replay_losses) * args.replay_rows, expected_rows),
        ("optimizer_membership", optimizer_ids == {id(parameter) for _, parameter in named}, len(optimizer_ids), len(named)),
        ("target_private_changed", base.adapter_partition_hashes(model, TARGET)["target_private_sha256"] != target_hash_before, True, True),
        ("full_target_rows", args.smoke or target["rows"] == 1267, target["rows"], 1267),
    ]
    with (args.output_dir / "implementation_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "pass", "observed", "expected"])
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("WinoGrande DER++ implementation audit failed")
    teacher_bytes = int(
        sum(t.numel() * t.element_size() for t in teacher_cache["teacher"])
        + sum(t.numel() * t.element_size() for t in teacher_cache["labels"])
    )
    summary = {
        "status": "completed",
        "arm": "derpp_budget_matched",
        "provenance_tier": "same_parent_compute_matched_replay_control",
        "seed": args.seed,
        "target": target,
        "peer_final": {
            "phrase_scores": peer_scores,
            "phrase_macro": float(np.mean(list(peer_scores.values()))),
            "row_sha256": peer_hashes,
        },
        "parent": {
            "checkpoint": str(args.parent),
            "checkpoint_sha256": parent_hash,
        },
        "stream": {
            "interference_stream_sha256": plan["interference_stream_sha256"],
            "optimizer_steps": len(plan["interference_batches"]),
        },
        "replay": {
            "events": len(replay_losses),
            "rows_per_event": args.replay_rows,
            "total_rows": len(replay_losses) * args.replay_rows,
            "anchor_rows_stored": len(plan["anchor_indices"]),
            "mean_loss": float(np.mean(replay_losses)),
            "mean_gradient_norm": float(np.mean(replay_norms)),
            "alpha": 0.5,
            "beta": 0.5,
            "official_code_commit": OFFICIAL_MAMMOTH_COMMIT,
        },
        "resource_accounting": {
            "anchor_label_logit_tensor_bytes": teacher_bytes,
            "extra_backward_calls": len(replay_losses) * args.replay_rows,
            "wall_seconds": float(time.perf_counter() - wall_start),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
        "integrity": {
            "all_audits_passed": True,
            "same_parent": True,
            "same_stream": True,
            "full_target_rows": target["rows"],
        },
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": base.file_sha256(checkpoint),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
