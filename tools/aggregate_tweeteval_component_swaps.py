#!/usr/bin/env python3
"""Aggregate the locked three-seed TweetEmotion transplant audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pfm.component_swap import aggregate_seed_diagnostics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed42", type=Path, required=True)
    parser.add_argument("--seed43", type=Path, required=True)
    parser.add_argument("--seed44", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {"42": args.seed42, "43": args.seed43, "44": args.seed44}
    per_seed = {}
    source = {}
    for seed, path in paths.items():
        payload = json.loads(path.read_text())
        if payload.get("status") != "complete" or payload.get("formal") is not True:
            raise RuntimeError(f"seed{seed} is not a formal completed result")
        if int(payload.get("seed")) != int(seed):
            raise RuntimeError(f"seed identity mismatch: {path}")
        if payload.get("diagnostics") is None:
            raise RuntimeError(f"missing diagnostics: {path}")
        per_seed[seed] = payload["diagnostics"]
        source[seed] = str(path)

    aggregate = aggregate_seed_diagnostics(per_seed)
    result = {
        "experiment": "tweetemotion_shared_component_transplant_three_seed",
        "status": "complete",
        "source_results": source,
        "per_seed": per_seed,
        **aggregate,
        "claim_limit": "TweetEval emotion validation component transplant; official test was not reopened",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    markdown = args.output.with_suffix(".md")
    lines = [
        "# TweetEmotion Shared-Component Transplant",
        "",
        f"Decision: `{result['decision']}`",
        "",
        "| Seed | Target drop | Forward shared fraction | Reverse shared fraction | PFM recovery | Pass |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for seed in ("42", "43", "44"):
        item = per_seed[seed]
        lines.append(
            f"| {seed} | {item['total_target_drop']:.4f} | "
            f"{item['forward_shared_explained_fraction']:.3f} | "
            f"{item['reverse_shared_recovery_fraction']:.3f} | "
            f"{item['pfm_recovery_over_noop']:.4f} | {item['passed']} |"
        )
    lines.extend([
        "",
        "This is a validation-only causal component audit. It does not reopen the official test and does not compare against DER++.",
    ])
    markdown.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
