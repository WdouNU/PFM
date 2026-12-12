#!/usr/bin/env python3
"""Build deterministic initial-training and other-task stream plans."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pfm.commonsense_split import (
    VALID_OUTPUTS, normalized_label, stratified_global_four_way_split, stratified_probe,
)

TASKS = (
    "boolq",
    "piqa",
    "social_i_qa",
    "hellaswag",
    "winogrande",
    "ARC-Challenge",
    "ARC-Easy",
    "openbookqa",
)
TASK_TO_ID = {task: index for index, task in enumerate(TASKS)}


def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("::".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def sha_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if isinstance(rows, dict):
        rows = rows.get("train")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Commonsense source must be a non-empty JSON list")
    if any("task_id" not in row for row in rows):
        raise RuntimeError("Every Commonsense row must contain task_id")
    observed = sorted({int(row["task_id"]) for row in rows})
    if observed != list(range(len(TASKS))):
        raise RuntimeError(f"Expected task ids 0..7, observed {observed}")
    return rows


def cycle_draw(indices: list[int], draws: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    result: list[int] = []
    while len(result) < draws:
        epoch = list(indices)
        rng.shuffle(epoch)
        result.extend(epoch[: draws - len(result)])
    return result


def task_batches(indices: list[int], batch_size: int, rng: random.Random):
    order = list(indices)
    rng.shuffle(order)
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    return [batch for batch in batches if len(batch) == batch_size]


def build_interference_batches(
    by_task: dict[int, list[int]], target_id: int, optimizer_steps: int, batch_size: int, seed: int
) -> list[dict]:
    """Sample homogeneous batches proportionally to non-target row counts."""
    rng = random.Random(seed)
    tasks = [task for task in sorted(by_task) if task != target_id]
    weights = [len(by_task[task]) for task in tasks]
    pools: dict[int, list[list[int]]] = {}
    offsets = Counter()
    cycles = Counter()

    def refill(task: int) -> None:
        pools[task] = task_batches(
            by_task[task], batch_size, random.Random(stable_seed(seed, task, cycles[task]))
        )
        cycles[task] += 1
        offsets[task] = 0
        if not pools[task]:
            raise RuntimeError(f"Task {task} has no complete batch")

    for task in tasks:
        refill(task)

    stream = []
    for step in range(1, optimizer_steps + 1):
        task = rng.choices(tasks, weights=weights, k=1)[0]
        if offsets[task] >= len(pools[task]):
            refill(task)
        row_indices = pools[task][offsets[task]]
        offsets[task] += 1
        stream.append({"optimizer_step": step, "task_id": task, "row_indices": row_indices})
    return stream


def build_plan(
    rows: list[dict], target: str, model_seed: int, data_seed: int, batch_size: int,
    initial_training_steps: int, interference_steps: int, anchor_rows: int,
    eligible_indices: list[int] | None = None,
) -> dict:
    target_id = TASK_TO_ID[target]
    by_task: dict[int, list[int]] = defaultdict(list)
    selected_indices = range(len(rows)) if eligible_indices is None else eligible_indices
    census = target == "winogrande"
    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("Duplicate eligibility index")
    for index in selected_indices:
        if not 0 <= index < len(rows):
            raise RuntimeError(f"Eligibility index out of bounds: {index}")
        row = rows[index]
        if census and normalized_label(row["output"]) not in VALID_OUTPUTS[TASKS[int(row["task_id"])]]:
            continue
        by_task[int(row["task_id"])].append(index)
    target_indices = by_task[target_id]
    if census:
        split, manifest = stratified_global_four_way_split(rows, target_indices, data_seed)
        target_indices = split["acquisition_fit"]
        maintenance_pool = split["maintenance"]
    else:
        maintenance_pool = target_indices
    if not 0 < anchor_rows <= len(maintenance_pool):
        raise ValueError("Insufficient maintenance rows for requested memory")
    anchor_key = "pfm_action_anchor" if census else "anchor"
    anchor_rng = random.Random(stable_seed(data_seed, target, anchor_key))
    anchor_indices = sorted(anchor_rng.sample(maintenance_pool, anchor_rows))
    initial_training_draws = cycle_draw(
        target_indices,
        initial_training_steps * batch_size,
        stable_seed(data_seed, target, "census_acquisition" if census else "initial_training"),
    )
    initial_training_batches = [
        {
            "optimizer_step": step + 1,
            "task_id": target_id,
            "row_indices": initial_training_draws[step * batch_size : (step + 1) * batch_size],
        }
        for step in range(initial_training_steps)
    ]
    interference_batches = build_interference_batches(
        by_task,
        target_id,
        interference_steps,
        batch_size,
        stable_seed(data_seed, target, "census_interference" if census else "interference"),
    )
    if any(batch["task_id"] == target_id for batch in interference_batches):
        raise RuntimeError("Target task leaked into interference stream")

    task_counts = {TASKS[task]: len(indices) for task, indices in sorted(by_task.items())}
    interference_counts = Counter(batch["task_id"] for batch in interference_batches)
    plan = {
        "status": "built",
        "target": target,
        "target_task_id": target_id,
        "model_seed": model_seed,
        "data_seed": data_seed,
        "batch_size": batch_size,
        "initial_training_optimizer_steps": initial_training_steps,
        "interference_optimizer_steps": interference_steps,
        "maintenance_interval": 64,
        "anchor_rows": anchor_rows,
        "anchor_indices": anchor_indices,
        "initial_training_batches": initial_training_batches,
        "interference_batches": interference_batches,
        "task_train_rows": task_counts,
        "interference_batch_counts": {
            TASKS[task]: interference_counts[task] for task in sorted(interference_counts)
        },
    }
    if census:
        plan.update(
            target_split=split, target_split_manifest=manifest,
            anchor_source="census_target_split.maintenance",
            anchor_disjoint_required=True,
            gate_probes={
                fold: stratified_probe(rows, split[fold], 128, stable_seed(data_seed, target, fold, "probe"))
                for fold in ("gate_a", "gate_b")
            },
        )
    plan["anchor_indices_sha256"] = sha_json(anchor_indices)
    plan["initial_training_stream_sha256"] = sha_json(initial_training_batches)
    plan["interference_stream_sha256"] = sha_json(interference_batches)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", default=["ARC-Challenge", "openbookqa"])
    parser.add_argument("--model-seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--initial-training-steps",
        dest="initial_training_steps",
        type=int,
        default=2048,
    )
    parser.add_argument("--interference-steps", type=int, default=2048)
    parser.add_argument("--anchor-rows", type=int, default=256)
    parser.add_argument("--eligibility-manifest", type=Path, required=True)
    args = parser.parse_args()

    rows = load_rows(args.input)
    source_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()
    eligibility = json.loads(args.eligibility_manifest.read_text())
    if eligibility.get("source_sha256") != source_sha256:
        raise RuntimeError("Eligibility manifest source hash mismatch")
    eligible_indices = [int(index) for index in eligibility["eligible_indices"]]
    eligibility_sha256 = hashlib.sha256(args.eligibility_manifest.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plans = []
    for target in args.targets:
        if target not in TASK_TO_ID:
            raise ValueError(f"Unknown target {target}")
        for seed in args.model_seeds:
            plan = build_plan(
                rows, target, seed, args.data_seed, args.batch_size,
                args.initial_training_steps, args.interference_steps, args.anchor_rows,
                eligible_indices,
            )
            plan["source_sha256"] = source_sha256
            plan["eligibility_manifest_sha256"] = eligibility_sha256
            plan["eligible_indices_sha256"] = eligibility["eligible_indices_sha256"]
            plan["eligible_row_count"] = len(eligible_indices)
            path = args.output_dir / f"{target.lower().replace('-', '_')}_seed{seed}.json"
            path.write_text(json.dumps(plan, indent=2) + "\n")
            plans.append({"target": target, "seed": seed, "path": str(path)})
    summary = {
        "status": "completed",
        "source": str(args.input),
        "source_sha256": source_sha256,
        "eligibility_manifest": str(args.eligibility_manifest),
        "eligibility_manifest_sha256": eligibility_sha256,
        "eligible_row_count": len(eligible_indices),
        "row_count": len(rows),
        "plans": plans,
    }
    (args.output_dir / "stream_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
