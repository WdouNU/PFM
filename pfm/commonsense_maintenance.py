"""Core invariants and losses for Commonsense private-memory transport."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F


ARMS = (
    "no_maintenance",
    "shared_kd",
    "matched_shared_kd",
    "shared_label",
    "private_label",
    "private_kd",
    "shuffled_private_kd",
)


def task_private_parameters(model, task: str):
    """Return the hard-routed private coordinates writable in Eq. `pfm`."""
    selected = []
    for name, parameter in model.named_parameters():
        if (
            (f"task_lora_A.{task}" in name or f"task_lora_B.{task}" in name)
            and parameter.numel() > 0
        ):
            selected.append((name, parameter))
    return sorted(selected, key=lambda item: item[0])


def shared_parameters(model):
    selected = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "task_lora_A." in name or "task_lora_B." in name:
            continue
        selected.append((name, parameter))
    return sorted(selected, key=lambda item: item[0])


def matched_shared_parameters(model, task: str):
    target_count = sum(parameter.numel() for _, parameter in task_private_parameters(model, task))
    candidates = [
        (name, parameter)
        for name, parameter in shared_parameters(model)
        if any(token in name for token in (
            "shared_lora_A", "shared_lora_B_experts", "shared_lora_B_logits", "mixing"
        ))
    ]
    if sum(parameter.numel() for _, parameter in candidates) < target_count:
        raise RuntimeError("Shared adapter has fewer scalar coordinates than target private memory")
    return candidates


def matched_shared_gradient_masks(model, task: str):
    """Select an exact deterministic scalar-coordinate budget in shared tensors."""
    remaining = sum(parameter.numel() for _, parameter in task_private_parameters(model, task))
    masks = {}
    for name, parameter in matched_shared_parameters(model, task):
        mask = torch.zeros_like(parameter, dtype=torch.bool)
        take = min(remaining, parameter.numel())
        if take:
            mask.view(-1)[:take] = True
            remaining -= take
        masks[name] = mask
    if remaining:
        raise RuntimeError(f"Failed to allocate {remaining} matched shared coordinates")
    return masks


def apply_gradient_masks(named_parameters, masks) -> int:
    active = 0
    for name, parameter in named_parameters:
        mask = masks[name].to(parameter.device)
        active += int(mask.sum().item())
        if parameter.grad is not None:
            parameter.grad.mul_(mask.to(parameter.grad.dtype))
    return active


def selected_parameters(model, task: str, arm: str):
    """Select the PFM or control writable set used by the paper."""
    if arm in ("shared_kd", "shared_label"):
        return shared_parameters(model)
    if arm == "matched_shared_kd":
        return matched_shared_parameters(model, task)
    if arm in ("no_maintenance", "private_label", "private_kd", "shuffled_private_kd"):
        return task_private_parameters(model, task)
    raise ValueError(f"Unknown arm {arm}")


def supervised_positions(labels: torch.Tensor) -> torch.Tensor:
    """Return the positions whose preceding logits predict supervised labels."""
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    return torch.nonzero(labels[1:].ne(-100), as_tuple=False).view(-1)


def answer_token_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2:
        raise ValueError("logits must have shape [sequence, vocabulary]")
    positions = supervised_positions(labels)
    if positions.numel() == 0:
        raise RuntimeError("anchor row has no supervised response tokens")
    return logits[positions]


def token_kd_loss(student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
    """Temperature-scaled output KL corresponding to Eq. `pfm`."""
    if student.shape != teacher.shape:
        raise ValueError(f"student/teacher shape mismatch: {student.shape} vs {teacher.shape}")
    temp = float(temperature)
    return F.kl_div(
        F.log_softmax(student.float() / temp, dim=-1),
        F.softmax(teacher.float() / temp, dim=-1),
        reduction="batchmean",
    ) * (temp**2)


def token_label_loss(student: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if student.ndim != 2 or labels.ndim != 1 or student.shape[0] != labels.shape[0]:
        raise ValueError("label loss expects [tokens,vocab] logits and [tokens] labels")
    return F.cross_entropy(student.float(), labels.long())


def length_matched_derangement(lengths: Iterable[int], seed: int) -> torch.Tensor:
    """Derange teacher rows within equal answer-token-count groups."""
    generator = torch.Generator().manual_seed(int(seed))
    lengths = list(map(int, lengths))
    groups: dict[int, list[int]] = defaultdict(list)
    for index, length in enumerate(lengths):
        groups[length].append(index)
    permutation = torch.arange(len(lengths))
    movable = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        order = torch.randperm(len(indices), generator=generator).tolist()
        # Rotate if the random order contains any fixed point.
        proposed = [indices[position] for position in order]
        if any(source == target for source, target in zip(indices, proposed)):
            proposed = indices[1:] + indices[:1]
        for source, target in zip(indices, proposed):
            permutation[source] = target
            movable += 1
    if movable < max(2, int(0.9 * len(lengths))):
        raise RuntimeError(
            f"Too few anchors can be length-matched and shuffled: movable={movable}/{len(lengths)}"
        )
    if any(
        lengths[index] != lengths[int(permutation[index])]
        for index in range(len(lengths))
    ):
        raise RuntimeError("length-matched permutation changed response-token count")
    return permutation


def check_upstream_gate(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Upstream PFM aggregate missing: {path}")
    payload = json.loads(path.read_text())
    required = {
        "status": "complete",
        "passed": True,
        "decision": "authorize_p2_mechanism_falsification",
    }
    mismatches = {
        key: {"observed": payload.get(key), "required": value}
        for key, value in required.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Upstream PFM gate did not authorize transfer: {mismatches}")
    return payload


def tensor_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()
