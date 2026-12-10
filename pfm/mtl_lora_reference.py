"""Faithful MTL-LoRA layer for GLUE reproduction.

Implements the paper-style update

    y_t = W x + s * Bmix_t Lambda_t A x

with a shared down-projection A, per-task full Lambda_t, and a task-conditioned
soft mixture over multiple B experts. There is intentionally no task-private
residual branch and no gamma schedule in the forward path.
"""
import sys
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, 'LoRA-main')
import loralib as lora  # type: ignore


class FaithfulMTLLoRALinear(nn.Module):
    def __init__(self, original_lora_layer, device, gamma=0.0,
                 shared_rank=8, shared_alpha=16, shared_dropout=0.05,
                 enable_mixing=True, tasks=None, task_alpha: Optional[float] = None,
                 bmix_experts: int = 3, bmix_temperature: float = 0.1):
        super().__init__()
        self.device = device
        weight_dtype = original_lora_layer.weight.dtype
        self.weight_dtype = weight_dtype
        self.register_buffer('gamma', torch.tensor(float(gamma), dtype=weight_dtype))
        self.tasks = tasks or ['task_0']
        self.current_task: Optional[str] = self.tasks[0] if self.tasks else None
        self.task_to_idx: Dict[str, int] = {task: idx for idx, task in enumerate(self.tasks)}
        self.bmix_experts = int(bmix_experts)
        self.bmix_temperature = float(bmix_temperature)
        self.enable_mixing = bool(enable_mixing)

        self.weight = nn.Parameter(original_lora_layer.weight.detach().clone().to(weight_dtype), requires_grad=False)
        if original_lora_layer.bias is not None:
            self.bias = nn.Parameter(original_lora_layer.bias.detach().clone().to(weight_dtype), requires_grad=False)
        else:
            self.bias = None

        self.shared_lora = lora.Linear(
            in_features=original_lora_layer.in_features,
            out_features=original_lora_layer.out_features,
            r=int(shared_rank),
            lora_alpha=float(shared_alpha),
            lora_dropout=float(shared_dropout),
            merge_weights=False,
            bias=original_lora_layer.bias is not None,
        ).to(weight_dtype)
        self.shared_lora.weight.requires_grad = False
        if self.shared_lora.bias is not None:
            self.shared_lora.bias.requires_grad = False
        # MTL-LoRA uses expert B_i, so the loralib B matrix is disabled.
        self.shared_lora.lora_B.requires_grad = False

        out_features = original_lora_layer.out_features
        shared_r = int(shared_rank)
        self.shared_B_experts = nn.Parameter(torch.zeros(self.bmix_experts, out_features, shared_r, dtype=weight_dtype))
        self.shared_B_logits = nn.Parameter(torch.zeros(len(self.tasks), self.bmix_experts, dtype=weight_dtype))
        nn.init.kaiming_uniform_(self.shared_B_logits, a=5 ** 0.5)

        if self.enable_mixing:
            # Full Lambda_t. Identity init matches the paper's stable diagonal/identity spirit
            # while allowing full task-specific transforms during training.
            self.mixing = nn.ParameterDict({
                task: nn.Parameter(torch.eye(shared_r, dtype=weight_dtype))
                for task in self.tasks
            })
        else:
            self.mixing = None

    def set_gamma(self, gamma: float):
        self.gamma.fill_(float(gamma))

    def set_task(self, task: str):
        self.current_task = task if task in self.task_to_idx else self.tasks[0]

    def _task_index(self) -> int:
        if self.current_task is None:
            return 0
        return self.task_to_idx.get(self.current_task, 0)

    def _current_shared_B(self) -> torch.Tensor:
        logits = self.shared_B_logits[self._task_index()]
        weights = F.softmax(logits.float() / max(self.bmix_temperature, 1e-6), dim=-1).to(self.shared_B_experts.dtype)
        mixed = weights @ self.shared_B_experts.view(self.bmix_experts, -1)
        return mixed.view(self.shared_B_experts.shape[1], self.shared_B_experts.shape[2])

    def routing_entropy(self) -> torch.Tensor:
        probs = F.softmax(self.shared_B_logits.float() / max(self.bmix_temperature, 1e-6), dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
        return entropy.to(self.shared_B_logits.dtype)

    def ortho_penalty(self) -> torch.Tensor:
        return torch.tensor(0.0, device=self.weight.device, dtype=self.weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.weight.dtype)
        y = F.linear(x, self.weight, self.bias)

        z = self.shared_lora.lora_dropout(x) @ self.shared_lora.lora_A.t()
        if self.mixing is not None:
            z = z @ self.mixing[self.current_task].t()
        b = self._current_shared_B()
        y = y + (z @ b.t()) * self.shared_lora.scaling
        return y

    def extra_repr(self) -> str:
        mix = (
            f"full-{self.mixing[self.tasks[0]].shape[0]}x{self.mixing[self.tasks[0]].shape[1]}"
            if self.mixing is not None and self.tasks else "off"
        )
        shared_r = int(getattr(self.shared_lora, "r", 0))
        return (
            f"mode=faithful-mtlora, shared_r={shared_r}, mixing={mix}, "
            f"b_experts={self.bmix_experts}, bmix_temp={self.bmix_temperature:g}, "
            f"shared_alpha={float(self.shared_lora.lora_alpha):g}"
        )
