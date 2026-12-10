"""v34B-like lightweight shared-private LoRA for commonsense LLaMA runs.

Architecture locked from the best GLUE shared-private LoRA checkpoint:
q/k/v/o, shared_r=5, task_r=1, shared_B_experts=2, full Lambda_t,
bmix_temperature=0.5, no ortho. This class avoids historical frozen-base
weight duplication and stores only one frozen base weight per wrapped module.
"""
from __future__ import annotations

from typing import Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CommonsenseSharedPrivateLoRALinear(nn.Module):
    def __init__(
        self,
        original_lora_layer,
        device,
        gamma: float = 0.0,
        shared_rank: int = 5,
        shared_alpha: float = 16,
        shared_dropout: float = 0.05,
        enable_mixing: bool = True,
        tasks=None,
        task_alpha: Optional[float] = None,
        bmix_experts: int = 2,
        bmix_temperature: float = 0.5,
    ):
        super().__init__()
        self.tasks = list(tasks or ["task_0"])
        self.current_task = self.tasks[0]
        self.task_to_idx: Dict[str, int] = {task: idx for idx, task in enumerate(self.tasks)}
        self.in_features = int(original_lora_layer.in_features)
        self.out_features = int(original_lora_layer.out_features)
        self.task_rank = int(getattr(original_lora_layer, "r", 1))
        self.shared_rank = int(shared_rank)
        self.bmix_experts = int(bmix_experts)
        self.bmix_temperature = float(bmix_temperature)
        self.task_alpha = float(shared_alpha if task_alpha is None else task_alpha)
        self.shared_alpha = float(shared_alpha)
        self.task_scaling = self.task_alpha / max(1, self.task_rank)
        self.shared_scaling = self.shared_alpha / max(1, self.shared_rank)
        dtype = original_lora_layer.weight.dtype
        self.weight_dtype = dtype
        self.weight = nn.Parameter(original_lora_layer.weight.detach().clone().to(device).to(dtype), requires_grad=False)
        if original_lora_layer.bias is not None:
            self.bias = nn.Parameter(original_lora_layer.bias.detach().clone().to(device).to(dtype), requires_grad=False)
        else:
            self.bias = None
        self.register_buffer("gamma", torch.tensor(float(gamma), dtype=dtype, device=device))
        self.dropout = nn.Dropout(float(shared_dropout))

        # Shared branch: A is shared; B is a task-conditioned mixture of B experts.
        self.shared_lora_A = nn.Parameter(torch.empty(self.shared_rank, self.in_features, dtype=dtype, device=device))
        self.shared_lora_B_experts = nn.Parameter(torch.empty(self.bmix_experts, self.out_features, self.shared_rank, dtype=dtype, device=device))
        self.shared_lora_B_logits = nn.Parameter(torch.empty(len(self.tasks), self.bmix_experts, dtype=dtype, device=device))

        # Full per-task Lambda_t over the shared rank coordinates.
        self.mixing = nn.ParameterDict()
        if enable_mixing:
            for task in self.tasks:
                self.mixing[task] = nn.Parameter(torch.eye(self.shared_rank, dtype=torch.float32, device=device).to(dtype))
        else:
            for task in self.tasks:
                self.mixing[task] = nn.Parameter(torch.ones(self.shared_rank, dtype=dtype, device=device))

        # Task residual branch: one A/B pair per task, gamma-gated.
        self.task_lora_A = nn.ParameterDict()
        self.task_lora_B = nn.ParameterDict()
        for task in self.tasks:
            self.task_lora_A[task] = nn.Parameter(torch.empty(self.task_rank, self.in_features, dtype=dtype, device=device))
            self.task_lora_B[task] = nn.Parameter(torch.empty(self.out_features, self.task_rank, dtype=dtype, device=device))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.shared_lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.shared_lora_B_experts)
        nn.init.kaiming_uniform_(self.shared_lora_B_logits, a=math.sqrt(5))
        for task in self.tasks:
            nn.init.kaiming_uniform_(self.task_lora_A[task], a=math.sqrt(5))
            nn.init.zeros_(self.task_lora_B[task])

    def set_gamma(self, gamma: float):
        self.gamma.fill_(float(gamma))

    def set_task(self, task: str):
        self.current_task = task if task in self.task_to_idx else self.tasks[0]

    def _current_shared_B(self) -> torch.Tensor:
        task_idx = self.task_to_idx.get(self.current_task, 0)
        logits = self.shared_lora_B_logits[task_idx]
        weights = F.softmax(logits.float() / max(self.bmix_temperature, 1e-6), dim=-1).to(self.shared_lora_B_experts.dtype)
        flat = self.shared_lora_B_experts.view(self.bmix_experts, -1)
        return (weights @ flat).view(self.out_features, self.shared_rank)

    def ortho_penalty(self):
        task = self.current_task if self.current_task in self.task_lora_A else self.tasks[0]
        shared_B = self._current_shared_B()
        Lambda = self.mixing[task]
        if Lambda.dim() == 2:
            shared_B = shared_B @ Lambda
        mat_B = self.task_lora_B[task].t() @ shared_B
        mat_A = self.shared_lora_A @ self.task_lora_A[task].t()
        return torch.sum(mat_B * mat_A.t()).pow(2)

    def forward(self, x: torch.Tensor):
        x = x.to(self.weight.dtype)
        y = F.linear(x, self.weight, self.bias)
        task = self.current_task if self.current_task in self.task_lora_A else self.tasks[0]

        z_shared = self.dropout(x) @ self.shared_lora_A.t()
        Lambda = self.mixing[task]
        if Lambda.dim() == 2:
            z_shared = z_shared @ Lambda.t()
        else:
            z_shared = z_shared * Lambda
        y = y + (z_shared @ self._current_shared_B().t()) * self.shared_scaling

        if float(self.gamma.item()) != 0.0:
            z_task = self.dropout(x) @ self.task_lora_A[task].t()
            y = y + self.gamma * (z_task @ self.task_lora_B[task].t()) * self.task_scaling
        return y

    def extra_repr(self):
        mix = f"full-{self.shared_rank}x{self.shared_rank}" if self.mixing else "off"
        return (
            f"mode=v34B-like, shared_r={self.shared_rank}, task_r={self.task_rank}, "
            f"mixing={mix}, b_experts={self.bmix_experts}, bmix_temp={self.bmix_temperature:g}, "
            f"task_alpha={self.task_alpha:g}, shared_alpha={self.shared_alpha:g}, lightweight_base=1x"
        )


CommonsenseSharedPrivateLoRALinear = CommonsenseSharedPrivateLoRALinear
