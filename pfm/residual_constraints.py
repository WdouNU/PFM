"""Projected training constraints for task-private LoRA residuals."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class _Bases:
    left: torch.Tensor
    right: torch.Tensor


def _orthonormal_columns(matrix: torch.Tensor) -> torch.Tensor:
    work = matrix.detach().float()
    if work.numel() == 0 or work.shape[1] == 0:
        return work.new_zeros((work.shape[0], 0))
    return torch.linalg.qr(work, mode="reduced").Q


def _random_basis(rows: int, rank: int, seed: int, device) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(rows, rank, generator=generator, dtype=torch.float32)
    return torch.linalg.qr(matrix, mode="reduced").Q.to(device=device)


class NormalResidualRetractor:
    """Retract task LoRA factors away from fixed shared row/column spaces.

    The shared branch must be frozen while this controller is active.  In
    ``normal`` mode the forbidden spaces are the actual task-conditioned shared
    update spaces.  ``random_normal`` uses deterministic random spaces with the
    same dimensions as a matched geometric control.
    """

    VALID_MODES = {"normal", "random_normal"}

    def __init__(self, modules: Iterable[torch.nn.Module], mode: str, seed: int = 731):
        if mode not in self.VALID_MODES:
            raise ValueError(f"unsupported residual constraint: {mode}")
        self.modules = list(modules)
        if not self.modules:
            raise ValueError(
                "normal residual training requires shared-private LoRA modules"
            )
        self.mode = mode
        self.seed = int(seed)
        self._bases: dict[tuple[int, str], _Bases] = {}
        self._build_fixed_bases()

    @staticmethod
    def _actual_factors(module, task: str) -> tuple[torch.Tensor, torch.Tensor]:
        previous = module.current_task
        module.set_task(task)
        try:
            left = module._current_shared_B().detach()
            if getattr(module, "mixing", None) is not None:
                left = left @ module.mixing[task].detach()
            right = module.shared_lora.lora_A.detach()
        finally:
            module.set_task(previous)
        return left, right

    def _random_seed(self, module_index: int, task: str, side: str) -> int:
        digest = hashlib.sha256(
            f"normal-train:{self.seed}:{module_index}:{task}:{side}".encode()
        ).digest()
        return int.from_bytes(digest[:8], "little") % (2**63 - 1)

    def _build_fixed_bases(self) -> None:
        for module_index, module in enumerate(self.modules):
            if not hasattr(module, "task_lora") or not hasattr(module, "_current_shared_B"):
                raise TypeError(
                    "normal residual training requires shared-private LoRA modules"
                )
            for task in module.tasks:
                left, right = self._actual_factors(module, task)
                left_rank = int(left.shape[1])
                right_rank = int(right.shape[0])
                if self.mode == "normal":
                    q_left = _orthonormal_columns(left)
                    q_right = _orthonormal_columns(right.transpose(0, 1))
                else:
                    q_left = _random_basis(
                        left.shape[0], left_rank,
                        self._random_seed(module_index, task, "left"), left.device,
                    )
                    q_right = _random_basis(
                        right.shape[1], right_rank,
                        self._random_seed(module_index, task, "right"), right.device,
                    )
                self._bases[(module_index, task)] = _Bases(q_left, q_right)

    @torch.no_grad()
    def retract_all(self) -> None:
        for module_index, module in enumerate(self.modules):
            for task in module.tasks:
                task_layer = module.task_lora[task]
                bases = self._bases[(module_index, task)]
                left = task_layer.lora_B.detach().float()
                right = task_layer.lora_A.detach().float()
                q_left = bases.left.to(device=left.device, dtype=torch.float32)
                q_right = bases.right.to(device=right.device, dtype=torch.float32)
                left = left - q_left @ (q_left.transpose(0, 1) @ left)
                right = right - (right @ q_right) @ q_right.transpose(0, 1)
                task_layer.lora_B.copy_(left.to(dtype=task_layer.lora_B.dtype))
                task_layer.lora_A.copy_(right.to(dtype=task_layer.lora_A.dtype))

    @torch.no_grad()
    def audit_rows(self) -> list[dict[str, object]]:
        rows = []
        for module_index, module in enumerate(self.modules):
            for task in module.tasks:
                task_layer = module.task_lora[task]
                bases = self._bases[(module_index, task)]
                left = task_layer.lora_B.detach().float()
                right = task_layer.lora_A.detach().float()
                q_left = bases.left.to(device=left.device, dtype=torch.float32)
                q_right = bases.right.to(device=right.device, dtype=torch.float32)
                left_ratio = float((q_left.transpose(0, 1) @ left).norm() / left.norm().clamp_min(1e-30))
                right_ratio = float((right @ q_right).norm() / right.norm().clamp_min(1e-30))
                rows.append({
                    "module_index": module_index,
                    "task": task,
                    "mode": self.mode,
                    "left_forbidden_ratio": left_ratio,
                    "right_forbidden_ratio": right_ratio,
                    "audit_pass": left_ratio <= 5e-3 and right_ratio <= 5e-3,
                })
        return rows
