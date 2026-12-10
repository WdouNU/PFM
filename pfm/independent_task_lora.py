"""Task-isolated LoRA layers for continual-learning controls.

Each task owns a complete low-rank update.  The frozen base weight is shared
for storage, but no trainable adapter tensor is shared across tasks.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class IndependentTaskLoRALinear(nn.Module):
    """Frozen linear layer plus one independently routed LoRA per task."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank_map: Mapping[str, int],
        *,
        effective_scaling: float = 12.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not rank_map or any(int(rank) <= 0 for rank in rank_map.values()):
            raise ValueError("rank_map must contain positive ranks")

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank_map = {str(task): int(rank) for task, rank in rank_map.items()}
        self.tasks = tuple(self.rank_map)
        self.current_task = self.tasks[0]
        self.effective_scaling = float(effective_scaling)
        self.dropout = nn.Dropout(float(dropout))

        # Reuse the pretrained tensor rather than copying it once per task.
        self.weight = base_layer.weight
        self.weight.requires_grad_(False)
        if base_layer.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = base_layer.bias
            self.bias.requires_grad_(False)

        device = self.weight.device
        dtype = self.weight.dtype
        self.task_A = nn.ParameterDict()
        self.task_B = nn.ParameterDict()
        for task, rank in self.rank_map.items():
            a = torch.empty(rank, self.in_features, device=device, dtype=dtype)
            b = torch.zeros(self.out_features, rank, device=device, dtype=dtype)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.task_A[task] = nn.Parameter(a)
            self.task_B[task] = nn.Parameter(b)

    def set_task(self, task: str) -> None:
        if task not in self.rank_map:
            raise KeyError(f"unknown independent LoRA task: {task}")
        self.current_task = task

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(self.weight.dtype)
        output = F.linear(inputs, self.weight, self.bias)
        task = self.current_task
        hidden = F.linear(self.dropout(inputs), self.task_A[task])
        delta = F.linear(hidden, self.task_B[task])
        return output + delta * self.effective_scaling

    def task_parameter_count(self, task: str) -> int:
        return int(self.task_A[task].numel() + self.task_B[task].numel())


def _set_child(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    if isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def inject_independent_task_lora(
    model: nn.Module,
    rank_map: Mapping[str, int],
    *,
    target_modules: Sequence[str],
    effective_scaling: float = 12.0,
    dropout: float = 0.05,
) -> Tuple[nn.Module, List[IndependentTaskLoRALinear]]:
    """Replace the requested linear projections with independent task LoRAs."""

    targets = set(target_modules)
    candidates: List[Tuple[str, nn.Linear]] = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError(f"no target linear modules found for {sorted(targets)}")

    wrappers: List[IndependentTaskLoRALinear] = []
    for name, original in candidates:
        parts = name.split(".")
        parent: nn.Module = model
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, part)
        current = parent[int(parts[-1])] if isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, parts[-1])
        if current is not original:
            raise RuntimeError(f"module changed during independent LoRA injection: {name}")
        wrapped = IndependentTaskLoRALinear(
            original,
            rank_map,
            effective_scaling=effective_scaling,
            dropout=dropout,
        )
        _set_child(parent, parts[-1], wrapped)
        wrappers.append(wrapped)
    return model, wrappers


def set_independent_task(model: nn.Module, task: str) -> None:
    for module in model.modules():
        if isinstance(module, IndependentTaskLoRALinear):
            module.set_task(task)
    score = getattr(model, "score", None)
    if score is not None and hasattr(score, "set_task"):
        score.set_task(task)


def configure_independent_trainable(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    found = 0
    for module in model.modules():
        if not isinstance(module, IndependentTaskLoRALinear):
            continue
        for parameter in module.task_A.values():
            parameter.requires_grad_(True)
            found += 1
        for parameter in module.task_B.values():
            parameter.requires_grad_(True)
            found += 1
    score = getattr(model, "score", None)
    if score is not None:
        for parameter in score.parameters():
            parameter.requires_grad_(True)
    if found == 0:
        raise RuntimeError("independent LoRA trainability configuration found no adapters")


def named_task_parameters(model: nn.Module, task: str) -> List[Tuple[str, nn.Parameter]]:
    tokens = (f".task_A.{task}", f".task_B.{task}", f"score.heads.{task}.")
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if any(token in name for token in tokens)
    ]


def parameter_accounting(model: nn.Module, tasks: Iterable[str]) -> Dict[str, object]:
    per_task = {
        task: int(sum(parameter.numel() for _, parameter in named_task_parameters(model, task)))
        for task in tasks
    }
    return {
        "trainable_total": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
        "per_task_trainable": per_task,
        "trainable_tensor_count": int(sum(1 for parameter in model.parameters() if parameter.requires_grad)),
    }
