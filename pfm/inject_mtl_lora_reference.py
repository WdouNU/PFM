"""Injection helper for faithful MTL-LoRA reproduction."""
from typing import List, Tuple, Optional, Sequence
import sys

import torch
import torch.nn as nn

sys.path.insert(0, 'LoRA-main')
import loralib as lora  # type: ignore

from .mtl_lora_reference import FaithfulMTLLoRALinear


def _set_child(parent: nn.Module, child_name: str, new_module: nn.Module):
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        try:
            parent[int(child_name)] = new_module
            return
        except (ValueError, IndexError):
            pass
    setattr(parent, child_name, new_module)


def _matches_target(name: str, target_modules: Sequence[str]) -> bool:
    name_lower = name.lower()
    return any(target.lower() in name_lower for target in target_modules)


def inject_mtl_lora(
    model: nn.Module,
    device: torch.device,
    gamma: float = 0.0,
    shared_rank: int = 8,
    shared_alpha: float = 16.0,
    shared_dropout: float = 0.05,
    enable_mixing: bool = True,
    tasks: Optional[List[str]] = None,
    r_task: int = 8,
    alpha_task: Optional[float] = None,
    bmix_experts: int = 3,
    bmix_temperature: float = 0.1,
    target_modules: Optional[Sequence[str]] = None,
):
    if target_modules is None:
        target_modules = ("q_proj", "k_proj", "v_proj", "o_proj")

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

    print(f"[MTL-LoRA Injection] Found {all_linear_count} nn.Linear modules total")
    print(f"[MTL-LoRA Injection] Attention-like linear modules: {attention_linear_count}")
    print(f"[MTL-LoRA Injection] Target modules={list(target_modules)}")
    print(f"[MTL-LoRA Injection] Filtered to {len(modules_to_wrap)} layers for faithful MTL-LoRA")
    print(f"[MTL-LoRA Injection] Skipping {all_linear_count - len(modules_to_wrap)} non-target linear layers")

    adapter_modules: List[FaithfulMTLLoRALinear] = []
    wrapped_count = 0

    for name, module in modules_to_wrap:
        parts = name.split('.')
        parent_names, child_name = parts[:-1], parts[-1]
        parent = model
        for pn in parent_names:
            parent = parent[int(pn)] if isinstance(parent, (nn.Sequential, nn.ModuleList)) else getattr(parent, pn)
        current_child = parent[int(child_name)] if isinstance(parent, (nn.Sequential, nn.ModuleList)) else getattr(parent, child_name)
        if not isinstance(current_child, nn.Linear):
            continue

        target_dtype = current_child.weight.dtype
        lora_layer = lora.Linear(
            in_features=current_child.in_features,
            out_features=current_child.out_features,
            r=int(shared_rank),
            lora_alpha=float(shared_alpha),
            lora_dropout=float(shared_dropout),
            merge_weights=False,
            bias=current_child.bias is not None,
        ).to(device)
        lora_layer.r = int(shared_rank)
        with torch.no_grad():
            lora_layer.weight.data = current_child.weight.detach().clone().to(device).to(target_dtype)
            if current_child.bias is not None and lora_layer.bias is not None:
                lora_layer.bias.data = current_child.bias.detach().clone().to(device).to(target_dtype)
        lora_layer = lora_layer.to(target_dtype)

        wrapper = FaithfulMTLLoRALinear(
            lora_layer,
            device,
            gamma=float(gamma),
            shared_rank=int(shared_rank),
            shared_alpha=float(shared_alpha),
            shared_dropout=float(shared_dropout),
            enable_mixing=bool(enable_mixing),
            tasks=tasks,
            bmix_experts=int(bmix_experts),
            bmix_temperature=float(bmix_temperature),
        ).to(device).to(target_dtype)
        if tasks:
            wrapper.set_task(tasks[0])
        _set_child(parent, child_name, wrapper)
        adapter_modules.append(wrapper)
        wrapped_count += 1

    print(f"Wrapped {wrapped_count} nn.Linear layers with faithful MTL-LoRA")
    if adapter_modules:
        print(f"[MTL-LoRA Injection] Example module config: {adapter_modules[0].extra_repr()}")
    return model, adapter_modules


def set_active_task(model: nn.Module, task: str):
    for m in model.modules():
        if hasattr(m, "set_task"):
            m.set_task(task)
