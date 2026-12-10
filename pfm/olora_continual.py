"""Faithful O-LoRA core adapted to the local classification protocol.

The implementation follows the author code at cmnfriend/O-LoRA commit
07117e1fc4a5f5ad9308a815a42cee8f46502dc8:

* previously learned LoRA factors are frozen;
* a fresh ``A_new/B_new`` pair is trained for the next stage;
* the code-level orthogonality loss is ``abs(A_old @ A_new.T).sum()``;
* committing a stage concatenates A by rows and B by columns.

Only the small algorithmic core is ported.  The official UIE runner and its
vendored PEFT fork are intentionally not imported because their data, model,
and evaluator contracts differ from the locked GLUE protocol.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


OFFICIAL_REPO = "https://github.com/cmnfriend/O-LoRA"
OFFICIAL_COMMIT = "07117e1fc4a5f5ad9308a815a42cee8f46502dc8"


class OLoRALinear(nn.Module):
    """Frozen linear layer plus cumulative old and trainable new LoRA factors."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        stage_rank: int,
        lora_alpha: float = 32.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if int(stage_rank) <= 0:
            raise ValueError("stage_rank must be positive")

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.stage_rank = int(stage_rank)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.stage_rank
        self.dropout = nn.Dropout(float(dropout))
        self.committed_stages = 0

        # Share the frozen pretrained tensors rather than duplicating them.
        self.weight = base_layer.weight
        self.weight.requires_grad_(False)
        if base_layer.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = base_layer.bias
            self.bias.requires_grad_(False)

        device = self.weight.device
        dtype = self.weight.dtype
        self.old_A = nn.Parameter(
            torch.empty(0, self.in_features, device=device, dtype=dtype),
            requires_grad=False,
        )
        self.old_B = nn.Parameter(
            torch.empty(self.out_features, 0, device=device, dtype=dtype),
            requires_grad=False,
        )
        self.new_A = nn.Parameter(
            torch.empty(self.stage_rank, self.in_features, device=device, dtype=dtype)
        )
        self.new_B = nn.Parameter(
            torch.zeros(self.out_features, self.stage_rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.new_A, a=math.sqrt(5))

    @property
    def old_rank(self) -> int:
        return int(self.old_A.shape[0])

    @property
    def cumulative_rank(self) -> int:
        return self.old_rank + self.stage_rank

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(self.weight.dtype)
        output = F.linear(inputs, self.weight, self.bias)
        dropped = self.dropout(inputs)
        if self.old_rank:
            # Evaluate committed stages in their original rank-sized blocks.
            # Concatenation is algebraically identical, but a wider BF16 GEMM
            # changes rounding and breaks function-preserving stage commits.
            for start in range(0, self.old_rank, self.stage_rank):
                stop = start + self.stage_rank
                old_delta = F.linear(
                    F.linear(dropped, self.old_A[start:stop]),
                    self.old_B[:, start:stop],
                )
                output = output + old_delta * self.scaling
        output = output + F.linear(F.linear(dropped, self.new_A), self.new_B) * self.scaling
        return output

    def orthogonality_loss(self) -> torch.Tensor:
        """Return the exact L1 A-space penalty used by the official code."""

        if not self.old_rank:
            return self.new_A.float().sum() * 0.0
        return torch.abs(self.old_A.float() @ self.new_A.float().T).sum()

    @torch.no_grad()
    def commit_stage(self) -> None:
        """Freeze the current factors into the cumulative adapter and fork a new stage."""

        combined_A = torch.cat((self.old_A.detach(), self.new_A.detach()), dim=0)
        combined_B = torch.cat((self.old_B.detach(), self.new_B.detach()), dim=1)
        self.old_A = nn.Parameter(combined_A.clone(), requires_grad=False)
        self.old_B = nn.Parameter(combined_B.clone(), requires_grad=False)

        next_A = torch.empty(
            self.stage_rank,
            self.in_features,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        nn.init.kaiming_uniform_(next_A, a=math.sqrt(5))
        self.new_A = nn.Parameter(next_A, requires_grad=True)
        self.new_B = nn.Parameter(
            torch.zeros(
                self.out_features,
                self.stage_rank,
                device=self.weight.device,
                dtype=self.weight.dtype,
            ),
            requires_grad=True,
        )
        self.committed_stages += 1

    def adapter_parameter_count(self) -> int:
        return int(
            self.old_A.numel()
            + self.old_B.numel()
            + self.new_A.numel()
            + self.new_B.numel()
        )


def _set_child(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    if isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def inject_olora(
    model: nn.Module,
    *,
    stage_rank: int,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
    lora_alpha: float = 32.0,
    dropout: float = 0.1,
) -> Tuple[nn.Module, List[OLoRALinear]]:
    """Replace requested linear projections with O-LoRA cumulative layers."""

    targets = set(target_modules)
    candidates: List[Tuple[str, nn.Linear]] = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError(f"no target linear modules found for {sorted(targets)}")

    wrappers: List[OLoRALinear] = []
    for name, original in candidates:
        parts = name.split(".")
        parent: nn.Module = model
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, part)
        current = parent[int(parts[-1])] if isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, parts[-1])
        if current is not original:
            raise RuntimeError(f"module changed during O-LoRA injection: {name}")
        wrapped = OLoRALinear(
            original,
            stage_rank=stage_rank,
            lora_alpha=lora_alpha,
            dropout=dropout,
        )
        _set_child(parent, parts[-1], wrapped)
        wrappers.append(wrapped)
    return model, wrappers


def olora_orthogonality_loss(wrappers: Iterable[OLoRALinear]) -> torch.Tensor:
    losses = [module.orthogonality_loss() for module in wrappers]
    if not losses:
        raise RuntimeError("O-LoRA orthogonality loss received no wrappers")
    return torch.stack(losses).sum()


def commit_olora_stage(wrappers: Iterable[OLoRALinear]) -> None:
    count = 0
    for module in wrappers:
        module.commit_stage()
        count += 1
    if count == 0:
        raise RuntimeError("O-LoRA stage commit received no wrappers")


def configure_olora_stage_trainable(model: nn.Module, active_head_tasks: Sequence[str]) -> None:
    """Train only fresh O-LoRA factors and heads belonging to the current stage."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    wrappers = 0
    for module in model.modules():
        if isinstance(module, OLoRALinear):
            module.new_A.requires_grad_(True)
            module.new_B.requires_grad_(True)
            module.old_A.requires_grad_(False)
            module.old_B.requires_grad_(False)
            wrappers += 1
    if wrappers == 0:
        raise RuntimeError("O-LoRA trainability configuration found no wrappers")

    score = getattr(model, "score", None)
    heads = getattr(score, "heads", None)
    if heads is None:
        raise RuntimeError("O-LoRA classification protocol requires task heads")
    for task in active_head_tasks:
        if task not in heads:
            raise KeyError(f"missing active task head: {task}")
        for parameter in heads[task].parameters():
            parameter.requires_grad_(True)


def named_old_adapter_parameters(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith(".old_A") or name.endswith(".old_B")
    ]


def named_new_adapter_parameters(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith(".new_A") or name.endswith(".new_B")
    ]


def tensor_sha256(named: Iterable[Tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(named, key=lambda pair: pair[0]):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def olora_parameter_accounting(
    model: nn.Module,
    wrappers: Sequence[OLoRALinear],
    tasks: Sequence[str],
) -> Dict[str, object]:
    adapter_stored = int(sum(module.adapter_parameter_count() for module in wrappers))
    head_total = int(
        sum(parameter.numel() for name, parameter in model.named_parameters() if "score.heads." in name)
    )
    active_heads: Mapping[str, int] = {
        task: int(
            sum(
                parameter.numel()
                for name, parameter in model.named_parameters()
                if f"score.heads.{task}." in name
            )
        )
        for task in tasks
    }
    return {
        "adapter_stored_parameters": adapter_stored,
        "all_head_parameters": head_total,
        "total_deployment_parameters": adapter_stored + head_total,
        "active_parameters_per_task": {
            task: adapter_stored + count for task, count in active_heads.items()
        },
        "trainable_stage_parameters": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
        "wrapper_count": len(wrappers),
        "old_rank": wrappers[0].old_rank if wrappers else 0,
        "new_stage_rank": wrappers[0].stage_rank if wrappers else 0,
        "cumulative_rank": wrappers[0].cumulative_rank if wrappers else 0,
    }
