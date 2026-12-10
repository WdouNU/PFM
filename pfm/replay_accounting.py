"""Prespecified operating points for the PFM and DER++ comparison.

The primary comparison reports every point.  These definitions are deliberately
small and discrete so that neither method receives a larger post-hoc search
budget.
"""

from __future__ import annotations

from typing import Mapping, Sequence


PFM_POINTS = {
    "pfm_i128_s1": {"interval": 128, "steps_per_event": 1},
    "pfm_i64_s1": {"interval": 64, "steps_per_event": 1},
    "pfm_i32_s1": {"interval": 32, "steps_per_event": 1},
    "pfm_i64_s2": {"interval": 64, "steps_per_event": 2},
}

DERPP_POINTS = {
    "derpp_i512_c05": {"interval": 512, "alpha": 0.5, "beta": 0.5},
    "derpp_i256_c05": {"interval": 256, "alpha": 0.5, "beta": 0.5},
    "derpp_i128_c05": {"interval": 128, "alpha": 0.5, "beta": 0.5},
    "derpp_i256_c10": {"interval": 256, "alpha": 1.0, "beta": 1.0},
}

ROW_MATCHED_PAIRS = (
    ("pfm_i128_s1", "derpp_i512_c05", 512),
    ("pfm_i64_s1", "derpp_i256_c05", 1024),
    ("pfm_i32_s1", "derpp_i128_c05", 2048),
)

LLAMA2_7B_ACTIVE_PARAMETERS = 6_607_093_760


def locked_point(name: str, family: str) -> Mapping[str, float | int]:
    points = PFM_POINTS if family == "pfm" else DERPP_POINTS if family == "derpp" else None
    if points is None:
        raise ValueError(f"unknown family: {family}")
    if name not in points:
        raise ValueError(f"unknown {family} operating point: {name}")
    return dict(points[name])


def pfm_budget(name: str, overwrite_steps: int, rows_per_update: int) -> dict[str, int]:
    point = locked_point(name, "pfm")
    interval = int(point["interval"])
    steps_per_event = int(point["steps_per_event"])
    if overwrite_steps <= 0 or overwrite_steps % interval:
        raise ValueError("PFM interval must divide overwrite steps")
    events = overwrite_steps // interval
    updates = events * steps_per_event
    return {
        "events": events,
        "maintenance_optimizer_steps": updates,
        "replay_rows": updates * int(rows_per_update),
    }


def derpp_budget(name: str, total_main_steps: int, rows_per_draw: int) -> dict[str, int]:
    point = locked_point(name, "derpp")
    interval = int(point["interval"])
    if total_main_steps <= 0 or total_main_steps % interval:
        raise ValueError("DER++ interval must divide total main steps")
    events = total_main_steps // interval
    return {
        "events": events,
        "replay_optimizer_steps": events,
        # DER++ makes two independent buffer draws per replay event: one for
        # logit matching and one for label replay.  Count actual row-exposures,
        # not only the number of optimizer steps that contain replay.
        "replay_rows": events * 2 * int(rows_per_draw),
    }


def derpp_smoke_budget(total_main_steps: int, rows_per_draw: int) -> dict[str, int]:
    """Budget for the short smoke, which intentionally replays every 2 steps."""
    if total_main_steps <= 0:
        raise ValueError("smoke main steps must be positive")
    events = sum(int(step % 2 == 0) for step in range(1, total_main_steps + 1))
    return {
        "events": events,
        "replay_rows": events * 2 * int(rows_per_draw),
    }


def estimated_transformer_flops(
    *,
    model_parameters: int,
    forward_tokens: int,
    backward_tokens: int,
) -> int:
    """Return a declared first-order transformer FLOP estimate.

    We use 2*N per forward token and 4*N per backward token.  The estimate is
    supplementary; measured tokens, CUDA time, and wall time remain primary.
    """
    values = (model_parameters, forward_tokens, backward_tokens)
    if any(int(value) < 0 for value in values):
        raise ValueError("FLOP inputs must be non-negative")
    n_params = int(model_parameters)
    return 2 * n_params * int(forward_tokens) + 4 * n_params * int(backward_tokens)


def nondominated(points: list[dict[str, float]]) -> list[bool]:
    """Mark points not dominated in target retention and peer performance."""
    result = []
    for index, point in enumerate(points):
        dominated = False
        for other_index, other in enumerate(points):
            if other_index == index:
                continue
            no_worse = (
                float(other["target_retention"]) >= float(point["target_retention"])
                and float(other["peer_delta"]) >= float(point["peer_delta"])
            )
            strictly_better = (
                float(other["target_retention"]) > float(point["target_retention"])
                or float(other["peer_delta"]) > float(point["peer_delta"])
            )
            if no_worse and strictly_better:
                dominated = True
                break
        result.append(not dominated)
    return result


def worst_peer_delta(
    peer_scores: Mapping[str, float],
    reference_scores: Mapping[str, float],
) -> tuple[str, float]:
    """Return the task and signed delta of the most-regressed peer.

    Deltas are candidate minus the same-seed no-maintenance endpoint, so zero
    is exact no-harm and negative values are regressions.  Computing this per
    seed prevents improvements on one peer from cancelling harm to another.
    """
    if set(peer_scores) != set(reference_scores):
        raise ValueError("peer task universes must match exactly")
    if not peer_scores:
        raise ValueError("peer task universe must be non-empty")
    deltas = {
        str(task): float(peer_scores[task]) - float(reference_scores[task])
        for task in peer_scores
    }
    task = min(deltas, key=deltas.get)
    return task, float(deltas[task])


def no_harm_feasible(
    seed_rows: Sequence[Mapping[str, float]],
    *,
    epsilon: float,
) -> bool:
    """Require a point to satisfy the no-harm tolerance in every seed."""
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    if not seed_rows:
        raise ValueError("at least one seed row is required")
    return all(float(row["worst_peer_delta"]) >= -epsilon for row in seed_rows)
