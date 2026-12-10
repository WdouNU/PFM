"""Pure state-partition and causal-transplant helpers for PFM audits."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Mapping, Sequence

import torch


CATEGORIES = (
    "shared_substrate",
    "target_private",
    "peer_private",
    "target_head",
    "peer_head",
)


def classify_checkpoint_key(
    name: str,
    target_task: str,
    peer_tasks: Sequence[str],
) -> str:
    """Assign every adapter checkpoint tensor to one causal component."""
    target_private = f".task_lora.{target_task}."
    if target_private in name:
        return "target_private"
    if ".task_lora." in name:
        if any(f".task_lora.{task}." in name for task in peer_tasks):
            return "peer_private"
        raise ValueError(f"unknown task-private checkpoint key: {name}")

    target_head = f".heads.{target_task}."
    if target_head in name:
        return "target_head"
    if ".heads." in name:
        if any(f".heads.{task}." in name for task in peer_tasks):
            return "peer_head"
        raise ValueError(f"unknown task-head checkpoint key: {name}")
    if "score." in name or ".score" in name:
        raise ValueError(f"unclassified score/head checkpoint key: {name}")

    return "shared_substrate"


def partition_state(
    state: Mapping[str, torch.Tensor],
    target_task: str,
    peer_tasks: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            raise TypeError(f"checkpoint value is not a tensor: {name}")
        groups[classify_checkpoint_key(name, target_task, peer_tasks)].append(name)
    result = {category: tuple(sorted(groups.get(category, []))) for category in CATEGORIES}
    if not result["shared_substrate"]:
        raise ValueError("checkpoint has no shared-substrate tensors")
    if not result["target_private"]:
        raise ValueError("checkpoint has no target-private tensors")
    if not result["target_head"]:
        raise ValueError("checkpoint has no target-head tensors")
    return result


def validate_state_compatibility(*states: Mapping[str, torch.Tensor]) -> None:
    if len(states) < 2:
        raise ValueError("at least two checkpoint states are required")
    reference = states[0]
    reference_keys = set(reference)
    for index, state in enumerate(states[1:], start=1):
        if set(state) != reference_keys:
            missing = sorted(reference_keys - set(state))[:8]
            extra = sorted(set(state) - reference_keys)[:8]
            raise ValueError(f"state {index} key mismatch: missing={missing} extra={extra}")
        for name in reference_keys:
            if tuple(state[name].shape) != tuple(reference[name].shape):
                raise ValueError(
                    f"state {index} shape mismatch for {name}: "
                    f"{tuple(state[name].shape)} != {tuple(reference[name].shape)}"
                )


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    payload = value.view(torch.uint8).numpy().tobytes()
    prefix = f"{value.dtype}|{tuple(value.shape)}|".encode("ascii")
    return hashlib.sha256(prefix + payload).hexdigest()


def category_fingerprints(
    state: Mapping[str, torch.Tensor],
    partition: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    fingerprints = {}
    for category in CATEGORIES:
        digest = hashlib.sha256()
        for name in partition[category]:
            digest.update(name.encode("utf-8"))
            digest.update(tensor_sha256(state[name]).encode("ascii"))
        fingerprints[category] = digest.hexdigest()
    return fingerprints


def category_equal(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    partition: Mapping[str, Sequence[str]],
    category: str,
) -> bool:
    return all(torch.equal(left[name], right[name]) for name in partition[category])


def category_changed_count(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    partition: Mapping[str, Sequence[str]],
    category: str,
) -> int:
    return sum(not torch.equal(left[name], right[name]) for name in partition[category])


def transplant_categories(
    base: Mapping[str, torch.Tensor],
    donor: Mapping[str, torch.Tensor],
    partition: Mapping[str, Sequence[str]],
    categories: Sequence[str],
) -> dict[str, torch.Tensor]:
    validate_state_compatibility(base, donor)
    unknown = set(categories) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown transplant categories: {sorted(unknown)}")
    donor_keys = {name for category in categories for name in partition[category]}
    return {
        name: (donor[name].detach().clone() if name in donor_keys else tensor.detach().clone())
        for name, tensor in base.items()
    }


def seed_diagnostics(
    metrics: Mapping[str, float],
    integrity: Mapping[str, bool],
    pfm_reconstruction_logit_max_abs: float,
    metric_tolerance: float = 1e-12,
    logit_tolerance: float = 1e-5,
) -> dict[str, object]:
    required = {
        "initial_training",
        "overwrite_noop",
        "initial_training_with_overwrite_shared",
        "overwrite_with_initial_training_shared",
        "overwrite_with_pfm_private",
        "pfm_full",
    }
    missing = required - set(metrics)
    if missing:
        raise ValueError(f"missing transplant metrics: {sorted(missing)}")

    initial_training = float(metrics["initial_training"])
    no_maintenance = float(metrics["overwrite_noop"])
    total_drop = initial_training - no_maintenance
    if total_drop <= 0:
        forward_fraction = float("nan")
        reverse_fraction = float("nan")
    else:
        forward_fraction = (
            initial_training - float(metrics["initial_training_with_overwrite_shared"])
        ) / total_drop
        reverse_fraction = (
            float(metrics["overwrite_with_initial_training_shared"]) - no_maintenance
        ) / total_drop

    pfm_metric_difference = abs(
        float(metrics["overwrite_with_pfm_private"]) - float(metrics["pfm_full"])
    )
    gates = {
        "source_drop_at_least_0p03": total_drop >= 0.03,
        "forward_shared_fraction_at_least_0p80": forward_fraction >= 0.80,
        "reverse_shared_fraction_at_least_0p80": reverse_fraction >= 0.80,
        "target_private_unchanged_initial_training_to_noop": bool(
            integrity["target_private_unchanged_initial_training_to_noop"]
        ),
        "target_head_unchanged_initial_training_to_noop": bool(
            integrity["target_head_unchanged_initial_training_to_noop"]
        ),
        "shared_changed_initial_training_to_noop": bool(
            integrity["shared_changed_initial_training_to_noop"]
        ),
        "pfm_non_target_state_matches_noop": bool(
            integrity["pfm_non_target_state_matches_noop"]
        ),
        "pfm_private_reconstruction_metric_parity": pfm_metric_difference <= metric_tolerance,
        "pfm_private_reconstruction_logit_parity": (
            float(pfm_reconstruction_logit_max_abs) <= logit_tolerance
        ),
    }
    return {
        "total_target_drop": total_drop,
        "forward_shared_explained_fraction": forward_fraction,
        "reverse_shared_recovery_fraction": reverse_fraction,
        "pfm_recovery_over_noop": float(metrics["pfm_full"]) - no_maintenance,
        "pfm_private_reconstruction_metric_abs_difference": pfm_metric_difference,
        "pfm_private_reconstruction_logit_max_abs_difference": float(
            pfm_reconstruction_logit_max_abs
        ),
        "gates": gates,
        "passed": all(gates.values()),
    }


def aggregate_seed_diagnostics(per_seed: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    expected = {"42", "43", "44"}
    if set(per_seed) != expected:
        raise ValueError(f"formal aggregate requires seeds {sorted(expected)}")
    forward = [float(per_seed[seed]["forward_shared_explained_fraction"]) for seed in sorted(expected)]
    reverse = [float(per_seed[seed]["reverse_shared_recovery_fraction"]) for seed in sorted(expected)]
    drops = [float(per_seed[seed]["total_target_drop"]) for seed in sorted(expected)]
    repairs = [float(per_seed[seed]["pfm_recovery_over_noop"]) for seed in sorted(expected)]
    gates = {
        "all_three_seed_gates_pass": all(bool(per_seed[seed]["passed"]) for seed in expected),
        "forward_direction_consistent": all(value >= 0.80 for value in forward),
        "reverse_direction_consistent": all(value >= 0.80 for value in reverse),
    }
    return {
        "means": {
            "total_target_drop": sum(drops) / len(drops),
            "forward_shared_explained_fraction": sum(forward) / len(forward),
            "reverse_shared_recovery_fraction": sum(reverse) / len(reverse),
            "pfm_recovery_over_noop": sum(repairs) / len(repairs),
        },
        "gates": gates,
        "passed": all(gates.values()),
        "decision": (
            "shared_substrate_drift_cross_domain_supported"
            if all(gates.values())
            else "shared_component_transplant_gate_failed"
        ),
    }
