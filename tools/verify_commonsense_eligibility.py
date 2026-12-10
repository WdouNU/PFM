#!/usr/bin/env python3
"""Build a deterministic train-row eligibility manifest for Commonsense PFM."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from collections import Counter
from pathlib import Path


TASKS = (
    "boolq", "piqa", "social_i_qa", "hellaswag", "winogrande",
    "ARC-Challenge", "ARC-Easy", "openbookqa",
)


def sha_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-repo", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--cutoff-len", type=int, default=512)
    args = parser.parse_args()

    sys.path.insert(0, str(args.runtime_repo))
    runtime = importlib.import_module("shared_private_finetune")
    tokenizer = runtime.LlamaTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    rows = json.loads(args.input.read_text())
    rows = rows["train"] if isinstance(rows, dict) else rows
    eligible: list[int] = []
    excluded: list[int] = []
    eligible_by_task: Counter[int] = Counter()
    excluded_by_task: Counter[int] = Counter()
    for index, row in enumerate(rows):
        tokenized = runtime.generate_and_tokenize_prompt(row, tokenizer, args.cutoff_len)
        supervised = sum(int(label != -100) for label in tokenized["labels"])
        task_id = int(row["task_id"])
        if supervised:
            eligible.append(index)
            eligible_by_task[task_id] += 1
        else:
            excluded.append(index)
            excluded_by_task[task_id] += 1
        if (index + 1) % 10000 == 0:
            print(f"[Eligibility] scanned={index + 1}/{len(rows)} excluded={len(excluded)}", flush=True)

    if not eligible or any(eligible_by_task[task] == 0 for task in range(len(TASKS))):
        raise RuntimeError("Eligibility audit removed all rows globally or for at least one task")
    result = {
        "status": "completed",
        "source": str(args.input),
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "runtime_repo": str(args.runtime_repo),
        "base_model": args.base_model,
        "tokenizer_class": type(tokenizer).__name__,
        "cutoff_len": args.cutoff_len,
        "criterion": "at_least_one_supervised_response_token_after_exact_formatter_and_truncation",
        "row_count": len(rows),
        "eligible_count": len(eligible),
        "excluded_count": len(excluded),
        "eligible_indices": eligible,
        "excluded_indices": excluded,
        "eligible_indices_sha256": sha_json(eligible),
        "excluded_indices_sha256": sha_json(excluded),
        "eligible_by_task": {TASKS[k]: eligible_by_task[k] for k in range(len(TASKS))},
        "excluded_by_task": {TASKS[k]: excluded_by_task[k] for k in range(len(TASKS))},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("indices")}, indent=2))


if __name__ == "__main__":
    main()
