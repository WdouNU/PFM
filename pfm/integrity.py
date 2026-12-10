"""Reusable integrity checks for PFM training and evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def tensor_hashes(
    model: torch.nn.Module,
    selector: Callable[[str], bool],
) -> dict[str, str]:
    result = {}
    for name, parameter in model.named_parameters():
        if selector(name):
            raw = (
                parameter.detach()
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            result[name] = hashlib.sha256(raw).hexdigest()
    return result


def private_selector(task: str | None = None, exclude_task: str | None = None):
    def selected(name: str) -> bool:
        if ".task_lora." not in name or not name.endswith(("lora_A", "lora_B")):
            return False
        if task is not None:
            return f".task_lora.{task}." in name
        if exclude_task is not None:
            return f".task_lora.{exclude_task}." not in name
        return True

    return selected


def other_private_b_is_zero(
    model: torch.nn.Module,
    target_task: str = "qnli",
) -> tuple[int, float]:
    checked = 0
    max_abs = 0.0
    for name, parameter in model.named_parameters():
        if (
            ".task_lora." in name
            and f".task_lora.{target_task}." not in name
            and name.endswith("lora_B")
        ):
            checked += 1
            max_abs = max(max_abs, float(parameter.detach().abs().max().item()))
    return checked, max_abs


def state_deltas(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
    selected_names: Iterable[str],
) -> dict[str, object]:
    if set(before) != set(after):
        raise RuntimeError("adapter-state key mismatch")
    selected_name_set = set(selected_names)
    selected = {}
    forbidden = {}
    for name in before:
        delta = (before[name].float() - after[name].float()).abs()
        value = float(delta.max().item()) if delta.numel() else 0.0
        destination = selected if name in selected_name_set else forbidden
        destination[name] = value
    return {
        "selected_max_abs_delta": max(selected.values(), default=0.0),
        "forbidden_max_abs_delta": max(forbidden.values(), default=0.0),
        "selected_changed_tensor_count": sum(value > 0 for value in selected.values()),
        "selected_tensor_count": len(selected),
        "forbidden_tensor_count": len(forbidden),
        "selected_per_tensor": selected,
    }
