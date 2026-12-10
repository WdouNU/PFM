"""Shared-private LoRA layer used by the paper's experimental substrate.

Paper mapping:
  - Method, "Shared and task-specific LoRA paths"
  - Eq. `main_substrate` in the main paper
  - Eq. `supp-substrate` in the supplement

The implementation has the following components:
  - shared A remains shared
  - shared B becomes a learned mixture of B experts selected per task
  - diagonal task mixing is upgraded to a full task matrix Lambda_t
  - gamma-gated task residual remains available
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import loralib as lora  # type: ignore

class SharedPrivateLoRALinear(nn.Module):
    def __init__(self, original_lora_layer, device, gamma=0.0,
                 shared_rank=8, shared_alpha=16, shared_dropout=0.05,
                 enable_mixing=False, tasks=None, task_alpha: Optional[float] = None,
                 bmix_experts: int = 3, bmix_temperature: float = 1.0):
        super().__init__()
        self.device = device
        weight_dtype = original_lora_layer.weight.dtype
        self.weight_dtype = weight_dtype
        
        self.register_buffer('gamma', torch.tensor(float(gamma), dtype=weight_dtype))
        self.enable_mixing = bool(enable_mixing)
        self.tasks = tasks or ['task_0']
        self.current_task: Optional[str] = self.tasks[0] if len(self.tasks) > 0 else None
        self.task_to_idx: Dict[str, int] = {task: idx for idx, task in enumerate(self.tasks)}
        self.task_residual_enabled_tasks = set(self.tasks)
        self.bmix_experts = int(bmix_experts)
        self.bmix_temperature = float(bmix_temperature)

        # 1. Store Frozen Base Weights
        self.weight = nn.Parameter(original_lora_layer.weight.detach().clone().to(weight_dtype), requires_grad=False)
        if original_lora_layer.bias is not None:
            self.bias = nn.Parameter(original_lora_layer.bias.detach().clone().to(weight_dtype), requires_grad=False)
        else:
            self.bias = None

        dropout_prob = float(shared_dropout)

        # 2. Task-specific LoRA modules
        self.task_lora = nn.ModuleDict()
        # IMPORTANT: task rank follows the injected LoRA layer rank (e.g., --lora_r),
        # instead of being hardcoded. This keeps hyperparameter tuning effective.
        task_r = int(getattr(original_lora_layer, "r", 4))
        self._task_alpha = float(shared_alpha) if task_alpha is None else float(task_alpha)

        for t in self.tasks:
            task_layer = lora.Linear(
                in_features=original_lora_layer.in_features,
                out_features=original_lora_layer.out_features,
                r=task_r,
                lora_alpha=self._task_alpha,
                lora_dropout=dropout_prob,
                merge_weights=False,
                bias=original_lora_layer.bias is not None
            ).to(weight_dtype)
            
            # CRITICAL: Freeze base weights in sub-layer
            task_layer.weight.requires_grad = False
            if task_layer.bias is not None:
                task_layer.bias.requires_grad = False
            
            self.task_lora[t] = task_layer

        # 3. Shared LoRA adapter
        self.shared_lora = lora.Linear(
            in_features=original_lora_layer.in_features,
            out_features=original_lora_layer.out_features,
            r=int(shared_rank),
            lora_alpha=float(shared_alpha),
            lora_dropout=dropout_prob,
            merge_weights=False,
            bias=original_lora_layer.bias is not None
        ).to(weight_dtype)
        
        self.shared_lora.weight.requires_grad = False
        if self.shared_lora.bias is not None:
            self.shared_lora.bias.requires_grad = False
        # The shared branch uses expert-B mixture instead of a single shared B.
        self.shared_lora.lora_B.requires_grad = False

        out_features = original_lora_layer.out_features
        shared_r = int(shared_rank)
        self.shared_B_experts = nn.Parameter(
            torch.zeros(self.bmix_experts, out_features, shared_r, dtype=weight_dtype)
        )
        self.shared_B_logits = nn.Parameter(
            torch.zeros(len(self.tasks), self.bmix_experts, dtype=weight_dtype)
        )
        nn.init.kaiming_uniform_(self.shared_B_logits, a=5 ** 0.5)

        # 4. Full per-task mixing matrices.
        # Identity init preserves the initial shared path while allowing each task
        # to rotate/recombine the shared rank-r coordinates during training.
        if enable_mixing:
            self.mixing = nn.ParameterDict({
                task: nn.Parameter(torch.eye(shared_r, dtype=weight_dtype))
                for task in self.tasks
            })
        else:
            self.mixing = None

    def set_gamma(self, gamma: float):
        """Set the task-private residual scale."""
        self.gamma.fill_(float(gamma))

    def set_task(self, task: str):
        """Set the active task."""
        if task in self.tasks:
            self.current_task = task
        else:
            self.current_task = self.tasks[0]

    def set_task_residual_enabled(self, task: str, enabled: bool = True):
        """Enable/disable the task-private residual branch for one task.

        This is a runtime routing mask rather than a trainability flag. Freezing
        a residual branch is not enough: a frozen random branch can still affect
        the forward pass when gamma > 0.
        """
        if task not in self.task_to_idx:
            return
        if not hasattr(self, "task_residual_enabled_tasks"):
            self.task_residual_enabled_tasks = set(self.tasks)
        if enabled:
            self.task_residual_enabled_tasks.add(task)
        else:
            self.task_residual_enabled_tasks.discard(task)

    def set_task_residual_enabled_tasks(self, tasks):
        """Replace the runtime task residual mask for this wrapped layer."""
        allowed = set(tasks or [])
        self.task_residual_enabled_tasks = {t for t in allowed if t in self.task_to_idx}

    def _current_shared_B(self) -> torch.Tensor:
        """Compose B_t^s from task-row weights and mutable shared experts.

        This is the second line of the paper's shared-private substrate
        equation. Other-task training can change the returned matrix by
        changing `shared_B_experts` even when the target router row is fixed.
        """
        if self.current_task is None:
            task_idx = 0
        else:
            task_idx = self.task_to_idx[self.current_task]
        logits = self.shared_B_logits[task_idx]
        weights = F.softmax(logits.float() / max(self.bmix_temperature, 1e-6), dim=-1)
        weights = weights.to(self.shared_B_experts.dtype)
        b_experts = self.shared_B_experts.view(self.bmix_experts, -1)
        mixed = weights @ b_experts
        return mixed.view(self.shared_B_experts.shape[1], self.shared_B_experts.shape[2])

    def ortho_penalty(self) -> torch.Tensor:
        """Memory-efficient Ortho Penalty (O(r^2) instead of O(dim^2))"""
        if self.current_task is None or self.current_task not in self.task_lora:
            return torch.tensor(0.0, device=self.weight.device, dtype=self.weight.dtype)
        t_layer = self.task_lora[self.current_task]
        s_layer = self.shared_lora
        shared_B = self._current_shared_B()
        
        # trace(A_t^T B_t^T B_s M_t A_s)
        if self.mixing is not None:
            shared_B = shared_B @ self.mixing[self.current_task]
        mat_B = t_layer.lora_B.t() @ shared_B  # [r_t, r_s]
        mat_A = s_layer.lora_A @ t_layer.lora_A.t() # [r_s, r_t]
        return torch.sum(mat_B * mat_A.t()).pow(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the shared-plus-private path from Eq. `main_substrate`.

        y_t = Wx + s_s (Bmix_t Lambda_t A_s) x + gamma * s_t (B_t A_t) x

        Hard routing selects one entry of `task_lora`; another task therefore
        never reads the active task's private A/B factors. This is the
        dependency used by the paper's locality equation.
        """
        x = x.to(self.weight.dtype)

        # Base linear
        y = F.linear(x, self.weight, self.bias)

        # Shared LoRA — ALWAYS ON (core of shared-private LoRA)
        s_layer = self.shared_lora
        z_shared = s_layer.lora_dropout(x) @ s_layer.lora_A.t()
        if self.mixing is not None:
            z_shared = z_shared @ self.mixing[self.current_task].t()
        task_B = self._current_shared_B()
        y_shared = (z_shared @ task_B.t()) * s_layer.scaling
        y = y + y_shared

        # Task LoRA — gated by gamma (progressive specialization)
        gamma_val = self.gamma.item()
        enabled_tasks = getattr(self, "task_residual_enabled_tasks", None)
        task_enabled = enabled_tasks is None or self.current_task in enabled_tasks
        if gamma_val > 0 and getattr(self, "task_residual_enabled", True) and task_enabled:
            t_layer = self.task_lora[self.current_task]
            y_task = (t_layer.lora_dropout(x) @ t_layer.lora_A.t() @ t_layer.lora_B.t()) * t_layer.scaling
            y = y + self.gamma * y_task

        return y

    def extra_repr(self) -> str:
        mix = (
            f"full-{self.mixing[self.tasks[0]].shape[0]}x{self.mixing[self.tasks[0]].shape[1]}"
            if self.mixing is not None and self.tasks else "off"
        )
        task_r = int(getattr(next(iter(self.task_lora.values())), "r", 0)) if len(self.task_lora) > 0 else 0
        shared_r = int(getattr(self.shared_lora, "r", 0))
        return (
            f"shared_r={shared_r}, task_r={task_r}, mixing={mix}, "
            f"b_experts={self.bmix_experts}, bmix_temp={self.bmix_temperature:g}, "
            f"task_alpha={self._task_alpha:g}, shared_alpha={float(self.shared_lora.lora_alpha):g}"
        )
