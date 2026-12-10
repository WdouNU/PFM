#!/usr/bin/env python3
"""Locked equal-total-budget maintenance timing study for QNLI PFM-KD."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qnli_pfm as validated
from pfm import replay_accounting as fairness


TIMING_POINTS = {
    "timing_e1_u32": {"interval": 2048, "steps_per_event": 32},
    "timing_e4_u8": {"interval": 512, "steps_per_event": 8},
    "timing_e8_u4": {"interval": 256, "steps_per_event": 4},
    "timing_e32_u1": {"interval": 64, "steps_per_event": 1},
}


def cli_value(flag: str) -> str | None:
    try:
        return sys.argv[sys.argv.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def validate_cli() -> None:
    if "-h" in sys.argv or "--help" in sys.argv:
        return
    arm = cli_value("--arm")
    point = cli_value("--operating_point")
    if arm != "private_kd":
        raise ValueError("timing study requires --arm private_kd")
    if point not in TIMING_POINTS:
        raise ValueError(
            f"timing study requires one of {tuple(TIMING_POINTS)}, got {point}"
        )
    if "--load_acquired_parent_for_operating_point" not in sys.argv:
        raise ValueError(
            "timing study requires the same acquired parent; pass "
            "--load_acquired_parent_for_operating_point"
        )
    if "--maintenance_interval" in sys.argv or "--maintenance_steps_per_event" in sys.argv:
        raise ValueError("timing schedule must come only from --operating_point")


def install_points() -> None:
    fairness.PFM_POINTS.update(TIMING_POINTS)
    validated.PFM_POINTS.update(TIMING_POINTS)


def main() -> None:
    install_points()
    validate_cli()
    validated.main()


if __name__ == "__main__":
    main()
