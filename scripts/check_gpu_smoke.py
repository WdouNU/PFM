#!/usr/bin/env python3
"""Validate the output of the reviewer-facing QNLI PFM smoke test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.summary.read_text())
    maintenance = payload["maintenance"]
    integrity = payload["integrity"]

    checks = {
        "completed": payload.get("status") == "completed",
        "smoke_mode": payload.get("smoke") is True,
        "private_kd_arm": payload.get("arm") == "private_kd",
        "main_profile": payload.get("task_residual_routing_scope") == "target_only",
        "same_seed_parent": integrity.get("same_seed_parent") is True,
        "optimizer_membership": maintenance.get(
            "all_update_optimizer_membership_exact"
        )
        is True,
        "gradient_ownership": maintenance.get(
            "all_update_gradient_ownership_exact"
        )
        is True,
        "no_forbidden_parameter_change": maintenance.get(
            "forbidden_parameter_max_abs_delta"
        )
        == 0.0,
        "no_peer_logit_change": maintenance.get(
            "peer_probe_max_abs_logit_delta"
        )
        == 0.0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"GPU smoke validation failed: {failed}")

    print("GPU smoke validation passed")
    for name in checks:
        print(f"  {name}: OK")


if __name__ == "__main__":
    main()
