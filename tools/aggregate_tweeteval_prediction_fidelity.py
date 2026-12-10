#!/usr/bin/env python3
"""Aggregate the two task-level TweetEval anchor-generalization audits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emotion", type=Path, required=True)
    parser.add_argument("--irony", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {"emotion": load(args.emotion), "irony": load(args.irony)}
    if any(payload.get("status") != "complete" for payload in summaries.values()):
        raise RuntimeError("task summary is incomplete")

    values = defaultdict(list)
    for task, payload in summaries.items():
        for seed, seed_payload in payload["per_seed"].items():
            for arm, universes in seed_payload["arms"].items():
                for universe, metrics in universes.items():
                    for metric in (
                        "initial_training_to_arm_kl_t2",
                        "prediction_agreement",
                        "centered_logit_correlation",
                        "official_metric",
                        "ece_15",
                    ):
                        values[(task, arm, universe, metric)].append(float(metrics[metric]))

    table = []
    for (task, arm, universe, metric), observed in sorted(values.items()):
        table.append(
            {
                "task": task,
                "arm": arm,
                "universe": universe,
                "metric": metric,
                "seed_count": len(observed),
                "mean": sum(observed) / len(observed),
                "values": "|".join(f"{value:.10g}" for value in observed),
            }
        )
    with (args.output_dir / "means.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    combined = {
        "experiment": "tweeteval_prediction_fidelity_aggregate",
        "status": "complete",
        "overall_decision": (
            "emotion_anchor_generalization_confirmed"
            if summaries["emotion"]["passed"] is True
            else "emotion_anchor_generalization_failed"
        ),
        "official_test_opened": False,
        "emotion_confirmatory": summaries["emotion"],
        "irony_diagnostic": summaries["irony"],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({
        "status": "complete",
        "overall_decision": combined["overall_decision"],
        "emotion_passed": summaries["emotion"]["passed"],
        "irony_decision": summaries["irony"]["decision"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
