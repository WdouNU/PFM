"""Inject the shared-private LoRA layer used in the paper.

Each wrapped projection computes:
  y_t = Wx + Bmix_t Lambda_t A_shared x + gamma * B_t A_t x

Only the requested attention projections are wrapped.
"""
from typing import List, Tuple, Optional, Sequence

import torch
import torch.nn as nn

import loralib as lora  # type: ignore

from .shared_private_lora import SharedPrivateLoRALinear


def _set_child(parent: nn.Module, child_name: str, new_module: nn.Module):
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        try:
            idx = int(child_name)
            parent[idx] = new_module
            return
        except (ValueError, IndexError):
            pass
    setattr(parent, child_name, new_module)


def _matches_target(name: str, target_modules: Sequence[str]) -> bool:
    name_lower = name.lower()
    return any(target.lower() in name_lower for target in target_modules)


def inject_shared_private_lora(
    model: nn.Module,
    device: torch.device,
    gamma: float = 0.0,
    shared_rank: int = 8,
    shared_alpha: float = 16.0,
    shared_dropout: float = 0.05,
    enable_mixing: bool = False,
    tasks: Optional[List[str]] = None,
    r_task: int = 4,
    alpha_task: Optional[float] = None,
    bmix_experts: int = 3,
    bmix_temperature: float = 1.0,
    target_modules: Optional[Sequence[str]] = None,
):
    """Wrap selected attention projections with shared-private LoRA."""
    if target_modules is None:
        target_modules = ("q_proj", "v_proj")

    modules_to_wrap: List[Tuple[str, nn.Linear]] = []
    all_linear_count = 0
    attention_linear_count = 0

    attention_keywords = ("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value")
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        all_linear_count += 1
        if _matches_target(name, attention_keywords):
            attention_linear_count += 1
        if _matches_target(name, target_modules) and "score" not in name:
            modules_to_wrap.append((name, module))

    print(f"[Shared-private LoRA] Found {all_linear_count} nn.Linear modules")
    print(f"[Shared-private LoRA] Attention-like modules: {attention_linear_count}")
    print(f"[Shared-private LoRA] Target modules: {list(target_modules)}")
    print(f"[Shared-private LoRA] Wrapping {len(modules_to_wrap)} modules")

    if alpha_task is None:
        alpha_task = shared_alpha

    adapter_modules: List[SharedPrivateLoRALinear] = []
    wrapped_count = 0

    for name, module in modules_to_wrap:
        parts = name.split('.')
        parent_names, child_name = parts[:-1], parts[-1]
        parent = model
        for pn in parent_names:
            if isinstance(parent, (nn.Sequential, nn.ModuleList)):
                parent = parent[int(pn)]
            else:
                parent = getattr(parent, pn)
        try:
            current_child = parent[int(child_name)] if isinstance(parent, (nn.Sequential, nn.ModuleList)) else getattr(parent, child_name)
        except Exception:
            current_child = getattr(parent, child_name, None)

        if not isinstance(current_child, nn.Linear):
            continue

        target_dtype = current_child.weight.dtype
        lora_layer = lora.Linear(
            in_features=current_child.in_features,
            out_features=current_child.out_features,
            r=int(r_task),
            lora_alpha=float(alpha_task),
            lora_dropout=float(shared_dropout),
            merge_weights=False,
            bias=current_child.bias is not None,
        ).to(device)
        # Some loralib versions do not expose `.r`; the wrapper reads it to
        # determine the task-private rank.
        lora_layer.r = int(r_task)

        with torch.no_grad():
            if lora_layer.weight.shape == current_child.weight.shape:
                lora_layer.weight.data = current_child.weight.detach().clone().to(device).to(target_dtype)
            else:
                print(f"[Shared-private LoRA] Weight shape mismatch at {name}")
            if current_child.bias is not None and lora_layer.bias is not None:
                if lora_layer.bias.shape == current_child.bias.shape:
                    lora_layer.bias.data = current_child.bias.detach().clone().to(device).to(target_dtype)
                else:
                    print(f"[Shared-private LoRA] Bias shape mismatch at {name}")

        lora_layer = lora_layer.to(target_dtype)
        wrapper = SharedPrivateLoRALinear(
            lora_layer,
            device,
            gamma=float(gamma),
            shared_rank=int(shared_rank),
            shared_alpha=float(shared_alpha),
            shared_dropout=float(shared_dropout),
            enable_mixing=bool(enable_mixing),
            tasks=tasks,
            task_alpha=float(alpha_task),
            bmix_experts=int(bmix_experts),
            bmix_temperature=float(bmix_temperature),
        ).to(device).to(target_dtype)

        if tasks and len(tasks) > 0:
            wrapper.set_task(tasks[0])

        _set_child(parent, child_name, wrapper)
        adapter_modules.append(wrapper)
        wrapped_count += 1

    print(f"[Shared-private LoRA] Wrapped {wrapped_count} linear modules")
    if adapter_modules:
        print(
            "[Shared-private LoRA] Example module: "
            f"{adapter_modules[0].extra_repr()}"
        )
    return model, adapter_modules


def set_active_task(model: nn.Module, task: str):
    for m in model.modules():
        if hasattr(m, "set_task"):
            m.set_task(task)
