#!/usr/bin/env python3
"""Faithful DER++ algorithmic port for the QNLI retention protocol.

This is an end-to-end arm: it starts from the pretrained initialization and
applies online DER++ during both QNLI initial_training and seven-peer overwrite.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_source_training as retention  # noqa: E402
from pfm.continual_replay import (  # noqa: E402
    ReplayEntry,
    ReservoirReplayBuffer,
    group_entries,
    replay_row_budget,
    should_replay,
    split_entries,
)
from pfm.replay_accounting import (  # noqa: E402
    DERPP_POINTS,
    LLAMA2_7B_ACTIVE_PARAMETERS,
    derpp_budget,
    derpp_smoke_budget,
    estimated_transformer_flops,
    locked_point,
)


ARMS = ("derpp_native", "derpp_budget_matched")
PFM_ANCHOR_TENSOR_BYTES = 1_052_672
OFFICIAL_MAMMOTH_COMMIT = "e75a491c69fd729edeb01431afb753d9157d9a81"


def optimizer_tensor_bytes(optimizer: torch.optim.Optimizer) -> int:
    return int(
        sum(
            value.numel() * value.element_size()
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
        )
    )


def task_num_labels(task: str) -> int:
    if task == "mnli":
        return 3
    if task == "stsb":
        return 1
    return 2


def forward_task(model, batch, task: str, device) -> Tuple[torch.Tensor, torch.Tensor]:
    ids, mask, labels = [item.to(device) for item in batch]
    retention.base.set_model_task(model, task)
    outputs = model(input_ids=ids, attention_mask=mask, use_cache=False)
    n_labels = task_num_labels(task)
    logits = outputs.logits[:, :n_labels].float()
    if task == "stsb":
        per_row = (logits.view(-1) - labels.view(-1).float()).pow(2)
    else:
        per_row = F.cross_entropy(
            logits.view(-1, n_labels), labels.view(-1).long(), reduction="none"
        )
    return logits, per_row.mean()


def entries_from_batch(batch, task: str, logits: torch.Tensor) -> List[ReplayEntry]:
    ids, masks, labels = batch
    rows = []
    for index in range(ids.shape[0]):
        rows.append(
            ReplayEntry(
                input_ids=ids[index],
                attention_mask=masks[index],
                label=labels[index],
                task=task,
                logits=logits[index],
            )
        )
    return rows


def replay_logits(model, rows: Sequence[ReplayEntry], task: str, device) -> torch.Tensor:
    ids = torch.stack([row.input_ids for row in rows]).to(device)
    masks = torch.stack([row.attention_mask for row in rows]).to(device)
    retention.base.set_model_task(model, task)
    outputs = model(input_ids=ids, attention_mask=masks, use_cache=False)
    return outputs.logits[:, : task_num_labels(task)].float()


def backward_mse_draw(
    model,
    rows: Sequence[ReplayEntry],
    device,
    alpha: float,
    microbatch_size: int,
) -> Dict[str, float]:
    total_rows = len(rows)
    weighted_loss = 0.0
    tokens = 0
    forwards = 0
    backwards = 0
    for task, task_rows in group_entries(rows).items():
        for chunk in split_entries(task_rows, microbatch_size):
            student = replay_logits(model, chunk, task, device)
            teacher = torch.stack([row.logits for row in chunk]).to(device).float()
            per_row = (student - teacher).pow(2).mean(dim=-1)
            loss = float(alpha) * per_row.sum() / total_rows
            loss.backward()
            weighted_loss += float(loss.detach().cpu())
            tokens += int(sum(int(row.attention_mask.sum().item()) for row in chunk))
            forwards += 1
            backwards += 1
    return {
        "loss": weighted_loss,
        "rows": total_rows,
        "tokens": tokens,
        "forwards": forwards,
        "backwards": backwards,
    }


def backward_label_draw(
    model,
    rows: Sequence[ReplayEntry],
    device,
    beta: float,
    task_weights: Mapping[str, float],
    microbatch_size: int,
) -> Dict[str, float]:
    total_rows = len(rows)
    weighted_loss = 0.0
    tokens = 0
    forwards = 0
    backwards = 0
    for task, task_rows in group_entries(rows).items():
        for chunk in split_entries(task_rows, microbatch_size):
            student = replay_logits(model, chunk, task, device)
            labels = torch.stack([row.label for row in chunk]).to(device)
            if task == "stsb":
                per_row = (student.view(-1) - labels.view(-1).float()).pow(2)
            else:
                per_row = F.cross_entropy(
                    student,
                    labels.view(-1).long(),
                    reduction="none",
                )
            loss = (
                float(beta)
                * float(task_weights[task])
                * per_row.sum()
                / total_rows
            )
            loss.backward()
            weighted_loss += float(loss.detach().cpu())
            tokens += int(sum(int(row.attention_mask.sum().item()) for row in chunk))
            forwards += 1
            backwards += 1
    return {
        "loss": weighted_loss,
        "rows": total_rows,
        "tokens": tokens,
        "forwards": forwards,
        "backwards": backwards,
    }


def smoke_replay_due(arm: str, global_step: int, buffer_nonempty: bool) -> bool:
    if not buffer_nonempty:
        return False
    if arm == "derpp_native":
        return True
    return global_step % 2 == 0


def replay_due(args, global_step: int, buffer_nonempty: bool) -> bool:
    if args.smoke:
        return smoke_replay_due(args.arm, global_step, buffer_nonempty)
    if getattr(args, "operating_point", "locked") != "locked":
        return bool(buffer_nonempty and global_step % int(args.replay_interval) == 0)
    return should_replay(args.arm, global_step, buffer_nonempty)


def train_stage(
    *,
    model,
    stream,
    stage: str,
    device,
    sim_modules,
    task_weights: Mapping[str, float],
    buffer: ReservoirReplayBuffer,
    args,
    global_step_offset: int,
    qnli_loader=None,
    checkpoints: Sequence[int] = (),
    partial_path: Path | None = None,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, float]], int]:
    if len(stream) % args.gradient_accumulation_steps != 0:
        raise ValueError(f"{stage} stream is not divisible by grad accumulation")
    optimizer_steps = len(stream) // args.gradient_accumulation_steps
    optimizer, scheduler = retention._optimizer_and_scheduler(model, args.lr, optimizer_steps)
    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    optimizer_ids = {
        id(param) for group in optimizer.param_groups for param in group["params"]
    }
    if trainable_ids != optimizer_ids:
        raise RuntimeError("DER++ optimizer does not contain exactly all trainable parameters")

    iterator = iter(stream)
    evaluations: Dict[str, Dict[str, float]] = {}
    task_losses: Dict[str, List[float]] = {}
    replay_events = 0
    replay_rows = 0
    replay_tokens = 0
    replay_forwards = 0
    replay_backwards = 0
    replay_cuda_events = []
    mse_loss_sum = 0.0
    label_loss_sum = 0.0
    main_rows = 0
    main_tokens = 0
    peak_buffer_bytes = buffer.tensor_bytes()
    preupdate_logits_verified = True

    model.train()
    for local_step in range(1, optimizer_steps + 1):
        global_step = global_step_offset + local_step
        optimizer.zero_grad(set_to_none=True)
        pending_entries: List[ReplayEntry] = []
        for _ in range(args.gradient_accumulation_steps):
            batch, task = next(iterator)
            if stage == "initial_training" and task != retention.TARGET_TASK:
                raise RuntimeError(f"initial_training task leak: {task}")
            if stage == "overwrite" and task not in retention.INTERFERENCE_TASKS:
                raise RuntimeError(f"overwrite task leak: {task}")
            logits, task_loss = forward_task(model, batch, task, device)
            weighted = float(task_weights[task]) * task_loss
            (weighted / args.gradient_accumulation_steps).backward()
            task_losses.setdefault(task, []).append(float(task_loss.detach().cpu()))
            pending_entries.extend(entries_from_batch(batch, task, logits.detach()))
            main_rows += int(batch[0].shape[0])
            main_tokens += int(batch[1].sum().item())

        due = replay_due(args, global_step, len(buffer) > 0)
        if due:
            replay_cuda_start = torch.cuda.Event(enable_timing=True)
            replay_cuda_end = torch.cuda.Event(enable_timing=True)
            replay_cuda_start.record()
            mse_rows = buffer.sample(args.replay_batch_size, "raw_logit_mse")
            label_rows = buffer.sample(args.replay_batch_size, "label_supervision")
            mse_record = backward_mse_draw(
                model,
                mse_rows,
                device,
                args.der_alpha,
                args.batch_size,
            )
            label_record = backward_label_draw(
                model,
                label_rows,
                device,
                args.derpp_beta,
                task_weights,
                args.batch_size,
            )
            replay_events += 1
            replay_rows += int(mse_record["rows"] + label_record["rows"])
            replay_tokens += int(mse_record["tokens"] + label_record["tokens"])
            replay_forwards += int(mse_record["forwards"] + label_record["forwards"])
            replay_backwards += int(mse_record["backwards"] + label_record["backwards"])
            mse_loss_sum += float(mse_record["loss"])
            label_loss_sum += float(label_record["loss"])
            replay_cuda_end.record()
            replay_cuda_events.append((replay_cuda_start, replay_cuda_end))

        immutable_logits = [entry.logits.clone() for entry in pending_entries]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        preupdate_logits_verified = preupdate_logits_verified and all(
            torch.equal(before, entry.logits)
            for before, entry in zip(immutable_logits, pending_entries)
        )
        buffer.add_entries(pending_entries)
        peak_buffer_bytes = max(peak_buffer_bytes, buffer.tensor_bytes())

        if local_step == 1 or local_step % 100 == 0:
            print(
                f"[DERPP] arm={args.arm} stage={stage} "
                f"step={local_step}/{optimizer_steps} replay_events={replay_events} "
                f"buffer={len(buffer)}",
                flush=True,
            )
        if stage == "overwrite" and local_step in checkpoints:
            evaluations[str(local_step)] = retention.qnli_scores(
                model, qnli_loader, device, sim_modules, "residual"
            )
            if partial_path is not None:
                partial_path.write_text(
                    json.dumps({"interference": evaluations}, indent=2, sort_keys=True)
                )
            model.train()

    torch.cuda.synchronize(device)
    replay_cuda_milliseconds = float(
        sum(start.elapsed_time(end) for start, end in replay_cuda_events)
    )
    stats = {
        "stage": stage,
        "optimizer_steps": optimizer_steps,
        "main_forward_calls": len(stream),
        "main_backward_calls": len(stream),
        "main_rows": main_rows,
        "main_tokens": main_tokens,
        "replay_events": replay_events,
        "replay_rows": replay_rows,
        "replay_tokens": replay_tokens,
        "replay_student_forwards": replay_forwards,
        "replay_backward_calls": replay_backwards,
        "replay_cuda_milliseconds": replay_cuda_milliseconds,
        "mean_weighted_mse_replay_loss": mse_loss_sum / max(1, replay_events),
        "mean_weighted_label_replay_loss": label_loss_sum / max(1, replay_events),
        "mean_task_loss": {
            task: float(np.mean(values)) for task, values in task_losses.items()
        },
        "optimizer_state_bytes": optimizer_tensor_bytes(optimizer),
        "optimizer_membership_exact": trainable_ids == optimizer_ids,
        "preupdate_logits_immutable": preupdate_logits_verified,
        "peak_buffer_tensor_bytes": peak_buffer_bytes,
    }
    return stats, evaluations, global_step_offset + optimizer_steps


def save_buffer_payload(buffer: ReservoirReplayBuffer, output_dir: Path) -> Dict[str, object]:
    payload = [
        {
            "input_ids": entry.input_ids,
            "attention_mask": entry.attention_mask,
            "label": entry.label,
            "task": entry.task,
            "logits": entry.logits,
        }
        for entry in buffer.entries
    ]
    path = output_dir / "buffer_payload.pt"
    torch.save(payload, path)
    manifest = buffer.manifest()
    manifest["serialized_payload_bytes"] = int(path.stat().st_size)
    (output_dir / "buffer_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    return manifest


def sha_trainable_names(model) -> str:
    names = [name for name, param in model.named_parameters() if param.requires_grad]
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_seed", type=int, default=42)
    parser.add_argument("--reference_source_dir", required=True)
    parser.add_argument("--model", default="meta-llama/Llama-2-7b-hf")
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--initial_training_microbatches", type=int, default=8192)
    parser.add_argument("--interference_microbatches", type=int, default=8192)
    parser.add_argument("--interference_checkpoints", default="256,512,1024,2048")
    parser.add_argument("--buffer_rows", type=int, default=256)
    parser.add_argument("--replay_batch_size", type=int, default=32)
    parser.add_argument("--der_alpha", type=float, default=0.5)
    parser.add_argument("--derpp_beta", type=float, default=0.5)
    parser.add_argument(
        "--operating_point",
        choices=("locked", *DERPP_POINTS),
        default="locked",
    )
    parser.add_argument("--replay_interval", type=int, default=256)
    parser.add_argument("--single_max_length", type=int, default=128)
    parser.add_argument("--pair_max_length", type=int, default=256)
    parser.add_argument("--max_val_samples_per_task", type=int, default=2048)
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
        "--persistent_workers", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--save_checkpoint", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--method_contract",
        default="protocols/qnli_derpp/method.json",
    )
    parser.add_argument(
        "--baseline_contract",
        default="protocols/qnli_derpp/baseline.json",
    )
    args = parser.parse_args()

    if args.operating_point != "locked":
        if args.arm != "derpp_budget_matched":
            raise ValueError("DER++ fairness points require derpp_budget_matched arm")
        point = locked_point(args.operating_point, "derpp")
        args.replay_interval = int(point["interval"])
        args.der_alpha = float(point["alpha"])
        args.derpp_beta = float(point["beta"])
    elif args.replay_interval != 256:
        raise ValueError("replay_interval is configurable only by a locked operating point")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for source in (Path(args.method_contract), Path(args.baseline_contract)):
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, output_dir / source.name)
    if args.operating_point != "locked":
        method_payload = json.loads(Path(args.method_contract).read_text())
        baseline_payload = json.loads(Path(args.baseline_contract).read_text())
        if method_payload.get("status") != "method_locked":
            raise RuntimeError("fairness method contract is not locked")
        if method_payload.get("experiment") != "qnli_pfm_derpp_operating_point_fairness":
            raise RuntimeError("wrong fairness method contract")
        if args.operating_point not in method_payload.get("families", {}).get("derpp", []):
            raise RuntimeError("DER++ operating point absent from method contract")
        if baseline_payload.get("status") != "baseline_locked":
            raise RuntimeError("fairness baseline contract is not locked")

    reference_dir = Path(args.reference_source_dir)
    reference_path = reference_dir / "retention_results.json"
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    reference = json.loads(reference_path.read_text())
    if int(reference["seed"]) != int(args.seed):
        raise RuntimeError("same-seed reference violation")

    checkpoints = sorted(
        {int(item) for item in args.interference_checkpoints.split(",") if item}
    )
    if args.smoke:
        args.initial_training_microbatches = 16
        args.interference_microbatches = 16
        checkpoints = [4]
        args.buffer_rows = 32
        args.replay_batch_size = 16
    expected_initial_training_steps = (
        args.initial_training_microbatches // args.gradient_accumulation_steps
    )
    expected_overwrite_steps = (
        args.interference_microbatches // args.gradient_accumulation_steps
    )
    if max(checkpoints) != expected_overwrite_steps:
        raise ValueError("final overwrite checkpoint mismatch")

    static_checks = [
        ("arm_valid", args.arm in ARMS, args.arm, str(ARMS)),
        ("seed_locked", args.seed in ((42, 43) if args.operating_point == "locked" else (42, 43, 44)), args.seed, "42/43 locked or 42/43/44 fairness"),
        ("data_seed_locked", args.data_seed == 42, args.data_seed, 42),
        ("buffer_rows_locked", args.buffer_rows == (32 if args.smoke else 256), args.buffer_rows, 32 if args.smoke else 256),
        ("replay_batch_locked", args.replay_batch_size == (16 if args.smoke else 32), args.replay_batch_size, 16 if args.smoke else 32),
        ("alpha_locked", args.der_alpha == (0.5 if args.operating_point == "locked" else float(locked_point(args.operating_point, "derpp")["alpha"])), args.der_alpha, "locked point"),
        ("beta_locked", args.derpp_beta == (0.5 if args.operating_point == "locked" else float(locked_point(args.operating_point, "derpp")["beta"])), args.derpp_beta, "locked point"),
        ("operating_point_locked", args.operating_point == "locked" or args.operating_point in DERPP_POINTS, args.operating_point, "locked or preregistered DER++ point"),
        ("official_commit_locked", True, OFFICIAL_MAMMOTH_COMMIT, OFFICIAL_MAMMOTH_COMMIT),
        ("target_excluded_from_overwrite", retention.TARGET_TASK not in retention.INTERFERENCE_TASKS, retention.TARGET_TASK, "excluded"),
    ]
    if not all(bool(row[1]) for row in static_checks):
        raise RuntimeError("static DER++ contract failed")

    retention.base.set_deterministic(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("the DER++ experiment requires CUDA")
    try:
        tokenizer = retention.base.LlamaTokenizer.from_pretrained(args.model)
    except Exception:
        tokenizer = retention.base.AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    work, train_loaders, val_loaders, task_weights = retention.prepare_data(
        args, tokenizer
    )
    build_args = argparse.Namespace(**{**vars(args), "topology": "residual"})
    model, sim_modules, topology = retention.build_model(build_args, tokenizer, device)
    trainable_count = int(
        sum(param.numel() for param in model.parameters() if param.requires_grad)
    )
    pretrained_initial = retention.qnli_scores(
        model,
        val_loaders[retention.TARGET_TASK],
        device,
        sim_modules,
        "residual",
    )
    reference_initial = float(reference["initial"]["active_accuracy"])
    initial_parity = abs(
        float(pretrained_initial["active_accuracy"]) - reference_initial
    )
    if not args.smoke and initial_parity > 1e-12:
        raise RuntimeError(
            f"pretrained initial parity failed: diff={initial_parity}"
        )

    buffer = ReservoirReplayBuffer(
        capacity=args.buffer_rows,
        seed=retention.base.stable_int_seed(args.seed, "faithful_derpp_reservoir"),
    )
    initial_training_stream = retention.FixedSingleTaskStream(
        train_loaders[retention.TARGET_TASK],
        retention.TARGET_TASK,
        args.initial_training_microbatches,
    )
    torch.cuda.reset_peak_memory_stats(device)
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    cuda_start.record()
    wall_start = time.perf_counter()

    initial_training_stats, _, global_step = train_stage(
        model=model,
        stream=initial_training_stream,
        stage="initial_training",
        device=device,
        sim_modules=sim_modules,
        task_weights=task_weights,
        buffer=buffer,
        args=args,
        global_step_offset=0,
    )
    post_initial_training = retention.qnli_scores(
        model,
        val_loaders[retention.TARGET_TASK],
        device,
        sim_modules,
        "residual",
    )
    initial_training_checkpoint = None
    if args.save_checkpoint and not args.smoke:
        initial_training_checkpoint = retention.base.save_full_adapter_checkpoint(
            model,
            str(output_dir),
            "post_initial_training_full_trainable.pt",
            {"arm": args.arm, "seed": args.seed, "stage": "post_initial_training"},
        )

    overwrite_stream, raw_overwrite_stream = retention.make_interference_stream(
        args, train_loaders
    )
    overwrite_stats, evaluations, global_step = train_stage(
        model=model,
        stream=overwrite_stream,
        stage="overwrite",
        device=device,
        sim_modules=sim_modules,
        task_weights=task_weights,
        buffer=buffer,
        args=args,
        global_step_offset=global_step,
        qnli_loader=val_loaders[retention.TARGET_TASK],
        checkpoints=checkpoints,
        partial_path=output_dir / "results_partial.json",
    )
    peer_final = retention.evaluate_tasks(
        model, val_loaders, device, retention.INTERFERENCE_TASKS
    )
    cuda_end.record()
    torch.cuda.synchronize(device)
    wall_seconds = float(time.perf_counter() - wall_start)
    cuda_milliseconds = float(cuda_start.elapsed_time(cuda_end))

    final_checkpoint = None
    if args.save_checkpoint and not args.smoke:
        final_checkpoint = retention.base.save_full_adapter_checkpoint(
            model,
            str(output_dir),
            "post_interference_full_trainable.pt",
            {"arm": args.arm, "seed": args.seed, "stage": "post_interference"},
        )
    buffer_manifest = save_buffer_payload(buffer, output_dir)

    stream_manifest = {
        "initial_training": {
            "stream_hash": initial_training_stream.stream_hash,
            "expected_stream_hash": reference["stream_manifest"]["initial_training"]["stream_hash"],
            "hash_match": bool(
                args.smoke
                or initial_training_stream.stream_hash
                == reference["stream_manifest"]["initial_training"]["stream_hash"]
            ),
            "draw_counts": dict(initial_training_stream.draw_counts),
        },
        "overwrite": {
            "stream_hash": overwrite_stream.stream_hash,
            "expected_stream_hash": reference["stream_manifest"]["interference"]["stream_hash"],
            "hash_match": bool(
                args.smoke
                or overwrite_stream.stream_hash
                == reference["stream_manifest"]["interference"]["stream_hash"]
            ),
            "task_identity_hash": getattr(raw_overwrite_stream, "sequence_hash", None),
            "draw_counts": dict(overwrite_stream.draw_counts),
        },
    }
    (output_dir / "stream_manifest.json").write_text(
        json.dumps(stream_manifest, indent=2, sort_keys=True)
    )

    if args.smoke:
        budget = derpp_smoke_budget(
            expected_initial_training_steps + expected_overwrite_steps,
            args.replay_batch_size,
        )
    elif args.operating_point == "locked":
        budget = replay_row_budget(
            initial_training_steps=expected_initial_training_steps,
            interference_steps=expected_overwrite_steps,
            replay_batch_size=args.replay_batch_size,
        )
    else:
        budget = derpp_budget(
            args.operating_point,
            expected_initial_training_steps + expected_overwrite_steps,
            args.replay_batch_size,
        )
    total_replay_events = int(
        initial_training_stats["replay_events"] + overwrite_stats["replay_events"]
    )
    total_replay_rows = int(
        initial_training_stats["replay_rows"] + overwrite_stats["replay_rows"]
    )
    peak_buffer_tensor_bytes = max(
        int(initial_training_stats["peak_buffer_tensor_bytes"]),
        int(overwrite_stats["peak_buffer_tensor_bytes"]),
    )
    dynamic_checks = [
        ("topology_exact", topology == {"task_r": 1, "shared_r": 4, "shared_b_experts": 2, "gamma": 0.75}, str(topology), "task1/shared4/B2/gamma0.75"),
        ("initial_parity", args.smoke or initial_parity <= 1e-12, initial_parity, "<=1e-12"),
        ("initial_training_stream_match", stream_manifest["initial_training"]["hash_match"], initial_training_stream.stream_hash, stream_manifest["initial_training"]["expected_stream_hash"]),
        ("overwrite_stream_match", stream_manifest["overwrite"]["hash_match"], overwrite_stream.stream_hash, stream_manifest["overwrite"]["expected_stream_hash"]),
        ("optimizer_membership_initial_training", initial_training_stats["optimizer_membership_exact"], initial_training_stats["optimizer_membership_exact"], True),
        ("optimizer_membership_overwrite", overwrite_stats["optimizer_membership_exact"], overwrite_stats["optimizer_membership_exact"], True),
        ("preupdate_logits_initial_training", initial_training_stats["preupdate_logits_immutable"], initial_training_stats["preupdate_logits_immutable"], True),
        ("preupdate_logits_overwrite", overwrite_stats["preupdate_logits_immutable"], overwrite_stats["preupdate_logits_immutable"], True),
        ("two_draws_per_event", buffer.draw_count == 2 * total_replay_events, buffer.draw_count, 2 * total_replay_events),
        ("reservoir_capacity", len(buffer) == args.buffer_rows, len(buffer), args.buffer_rows),
        ("reservoir_seen_count", buffer.num_seen_examples == args.batch_size * (args.initial_training_microbatches + args.interference_microbatches), buffer.num_seen_examples, args.batch_size * (args.initial_training_microbatches + args.interference_microbatches)),
        ("buffer_bytes_within_one_percent", args.smoke or peak_buffer_tensor_bytes <= int(PFM_ANCHOR_TENSOR_BYTES * 1.01), peak_buffer_tensor_bytes, f"<={int(PFM_ANCHOR_TENSOR_BYTES * 1.01)}"),
        ("budget_matched_replay_rows", args.arm != "derpp_budget_matched" or args.smoke or total_replay_rows == int(budget.get("replay_rows", budget.get("budget_matched_replay_row_forwards", 1024))), total_replay_rows, int(budget.get("replay_rows", budget.get("budget_matched_replay_row_forwards", 1024)))),
        ("budget_matched_replay_events", args.arm != "derpp_budget_matched" or args.smoke or total_replay_events == int(budget.get("events", budget.get("budget_matched_replay_events", 16))), total_replay_events, int(budget.get("events", budget.get("budget_matched_replay_events", 16)))),
    ]
    all_checks = static_checks + dynamic_checks
    write_csv(
        output_dir / "implementation_audit.csv",
        ["check", "pass", "observed", "expected"],
        all_checks,
    )
    if not all(bool(row[1]) for row in all_checks):
        raise RuntimeError("post-run faithful DER++ implementation audit failed")

    write_csv(
        output_dir / "consumed_feature_manifest.csv",
        [
            "feature_or_tensor",
            "source",
            "role",
            "stage",
            "consumed_by_deployed_model",
        ],
        [
            ("input_ids", "current stream", "main supervision", "train+inference", True),
            ("attention_mask", "current stream", "main supervision", "train+inference", True),
            ("labels", "online reservoir", "DER++ label replay", "train_only", False),
            ("pre_update_raw_logits", "online reservoir", "DER replay", "train_only", False),
            ("task_id", "online reservoir", "select task head", "train_only", False),
        ],
    )
    write_csv(
        output_dir / "baseline_provenance_audit.csv",
        [
            "baseline_id",
            "display_name",
            "source_artifact",
            "prediction_column",
            "target_column",
            "row_universe",
            "split_policy",
            "aggregation_policy",
            "metric",
            "recomputed_value",
            "expected_locked_value",
            "absolute_difference",
            "provenance_status",
            "allowed_claim",
            "block_reason",
        ],
        [
            (
                args.arm,
                "DER++ clean-room language/PEFT port",
                f"Mammoth {OFFICIAL_MAMMOTH_COMMIT} models/derpp.py + utils/buffer.py",
                "summary.interference.<final_step>.active_accuracy",
                "GLUE task label",
                "locked QNLI initial_training and seven-peer overwrite stream",
                "official GLUE train/validation splits; deterministic validation cap",
                "QNLI accuracy and seven-peer paper_average",
                "target retention and peer endpoint score",
                float(
                    evaluations[
                        str(max(int(key) for key in evaluations))
                    ]["active_accuracy"]
                ),
                "not applicable",
                "not applicable",
                "analysis_only",
                "clean-room DER++ semantic port under the locked shared-private LoRA language protocol; not an official benchmark reproduction",
                "official-code execution is not claimed",
            ),
            (
                "seed_reference",
                "No-maintenance seed reference",
                str(reference_dir),
                "retention_results.interference.<final_step>.active_accuracy",
                "GLUE task label",
                "same seed-specific QNLI initial_training and seven-peer overwrite rows",
                "official GLUE train/validation splits; deterministic validation cap",
                "QNLI accuracy and seven-peer paper_average",
                "stream and initialization parity",
                initial_parity,
                0.0,
                initial_parity,
                "locked_reproduced",
                "stream and initialization parity only",
                "",
            ),
        ],
    )
    training_contract = {
        "arm": args.arm,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "topology": topology,
        "trainable_parameter_count": trainable_count,
        "trainable_names_sha256": sha_trainable_names(model),
        "initial_training_optimizer_steps": expected_initial_training_steps,
        "overwrite_optimizer_steps": expected_overwrite_steps,
        "buffer_rows": args.buffer_rows,
        "replay_batch_size_per_draw": args.replay_batch_size,
        "der_alpha": args.der_alpha,
        "derpp_beta": args.derpp_beta,
        "operating_point": args.operating_point,
        "replay_interval": args.replay_interval,
        "budget_contract": budget,
    }
    (output_dir / "training.json").write_text(
        json.dumps(training_contract, indent=2, sort_keys=True)
    )

    result = {
        "status": "completed",
        "arm": args.arm,
        "seed": args.seed,
        "data_seed": args.data_seed,
        "smoke": bool(args.smoke),
        "operating_point": args.operating_point,
        "pretrained_initial": pretrained_initial,
        "initial": post_initial_training,
        "post_initial_training": post_initial_training,
        "interference": evaluations,
        "non_qnli_final": peer_final,
        "stage_stats": {
            "initial_training": initial_training_stats,
            "overwrite": overwrite_stats,
        },
        "resource_accounting": {
            "trainable_parameter_count": trainable_count,
            "buffer_tensor_bytes": buffer_manifest["tensor_bytes"],
            "peak_buffer_tensor_bytes": peak_buffer_tensor_bytes,
            "buffer_serialized_bytes": buffer_manifest["serialized_payload_bytes"],
            "total_main_rows": initial_training_stats["main_rows"] + overwrite_stats["main_rows"],
            "total_main_tokens": initial_training_stats["main_tokens"] + overwrite_stats["main_tokens"],
            "main_forward_tokens": initial_training_stats["main_tokens"] + overwrite_stats["main_tokens"],
            "main_backward_tokens": initial_training_stats["main_tokens"] + overwrite_stats["main_tokens"],
            "main_forward_calls": initial_training_stats["main_forward_calls"] + overwrite_stats["main_forward_calls"],
            "main_backward_calls": initial_training_stats["main_backward_calls"] + overwrite_stats["main_backward_calls"],
            "total_replay_events": total_replay_events,
            "total_replay_rows": total_replay_rows,
            "total_replay_tokens": initial_training_stats["replay_tokens"] + overwrite_stats["replay_tokens"],
            "auxiliary_forward_tokens": initial_training_stats["replay_tokens"] + overwrite_stats["replay_tokens"],
            "auxiliary_backward_tokens": initial_training_stats["replay_tokens"] + overwrite_stats["replay_tokens"],
            "total_forward_tokens": (
                initial_training_stats["main_tokens"]
                + overwrite_stats["main_tokens"]
                + initial_training_stats["replay_tokens"]
                + overwrite_stats["replay_tokens"]
            ),
            "total_backward_tokens": (
                initial_training_stats["main_tokens"]
                + overwrite_stats["main_tokens"]
                + initial_training_stats["replay_tokens"]
                + overwrite_stats["replay_tokens"]
            ),
            "total_replay_student_forwards": initial_training_stats["replay_student_forwards"] + overwrite_stats["replay_student_forwards"],
            "total_replay_backward_calls": initial_training_stats["replay_backward_calls"] + overwrite_stats["replay_backward_calls"],
            "total_forward_calls": (
                initial_training_stats["main_forward_calls"]
                + overwrite_stats["main_forward_calls"]
                + initial_training_stats["replay_student_forwards"]
                + overwrite_stats["replay_student_forwards"]
            ),
            "total_backward_calls": (
                initial_training_stats["main_backward_calls"]
                + overwrite_stats["main_backward_calls"]
                + initial_training_stats["replay_backward_calls"]
                + overwrite_stats["replay_backward_calls"]
            ),
            "additional_replay_optimizer_steps": 0,
            "main_optimizer_steps_with_replay": total_replay_events,
            "optimizer_state_bytes": max(
                int(initial_training_stats["optimizer_state_bytes"]),
                int(overwrite_stats["optimizer_state_bytes"]),
            ),
            "total_optimizer_state_bytes": max(
                int(initial_training_stats["optimizer_state_bytes"]),
                int(overwrite_stats["optimizer_state_bytes"]),
            ),
            "wall_seconds": wall_seconds,
            "cuda_milliseconds": cuda_milliseconds,
            "auxiliary_cuda_milliseconds": (
                float(initial_training_stats["replay_cuda_milliseconds"])
                + float(overwrite_stats["replay_cuda_milliseconds"])
            ),
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "active_backbone_parameter_count_for_flops": LLAMA2_7B_ACTIVE_PARAMETERS,
            "estimated_auxiliary_flops": estimated_transformer_flops(
                model_parameters=LLAMA2_7B_ACTIVE_PARAMETERS,
                forward_tokens=initial_training_stats["replay_tokens"] + overwrite_stats["replay_tokens"],
                backward_tokens=initial_training_stats["replay_tokens"] + overwrite_stats["replay_tokens"],
            ),
            "estimated_total_flops": estimated_transformer_flops(
                model_parameters=LLAMA2_7B_ACTIVE_PARAMETERS,
                forward_tokens=(
                    initial_training_stats["main_tokens"]
                    + overwrite_stats["main_tokens"]
                    + initial_training_stats["replay_tokens"]
                    + overwrite_stats["replay_tokens"]
                ),
                backward_tokens=(
                    initial_training_stats["main_tokens"]
                    + overwrite_stats["main_tokens"]
                    + initial_training_stats["replay_tokens"]
                    + overwrite_stats["replay_tokens"]
                ),
            ),
        },
        "integrity": {
            "reference_source_dir": str(reference_dir),
            "initial_parity_abs_diff": initial_parity,
            "stream_manifest": stream_manifest,
            "buffer_manifest": buffer_manifest,
            "all_audits_passed": True,
        },
        "post_initial_training_checkpoint": initial_training_checkpoint,
        "post_interference_checkpoint": final_checkpoint,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True)
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
