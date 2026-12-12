#!/usr/bin/env python3
"""Aggregate the prospective WinoGrande 42/43/45 confirmation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.aggregate_winogrande import aggregate, write_table  # noqa: E402


SEEDS = (42, 43, 45)


def main() -> None:
    parser = argparse.ArgumentParser()
    for seed in SEEDS:
        parser.add_argument(f"--seed{seed}", type=Path, required=True)
        parser.add_argument(f"--source{seed}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = aggregate(
        {seed: getattr(args, f"seed{seed}") for seed in SEEDS},
        {seed: getattr(args, f"source{seed}") for seed in SEEDS},
        seeds=SEEDS,
    )
    result["experiment"] = "winogrande_fresh_seed45_confirmation"
    result["provenance_note"] = (
        "Prospective completion using exactly one untouched seed45 after seed44 "
        "failed acquisition. Seed44 remains disclosed and this aggregate does "
        "not erase the observed 3/4 source-acquisition success rate."
    )
    result["forbidden_followup_seeds"] = [46, 47]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_table(result, args.output.with_suffix(".csv"), seeds=SEEDS)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
