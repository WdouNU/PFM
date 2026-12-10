"""Audited utilities for cumulative TweetEval PFM experiments.

The paired no-maintenance and PFM branches must follow the same main-training
trajectory.  PFM may change only an acquired task's private LoRA A/B tensors.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import random
from contextlib import contextmanager
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from pfm.tweeteval_protocol import TASKS, softmax


CANONICAL_TASK_ORDER = tuple(TASKS)
ARMS = ("no_maintenance", "cumulative_pfm_kd")


def _deduplicate(
    named: Iterable[tuple[str, nn.Parameter]],
) -> list[tuple[str, nn.Parameter]]:
    result: list[tuple[str, nn.Parameter]] = []
    seen_names: set[str] = set()
    seen_ids: set[int] = set()
    for name, parameter in named:
        if name in seen_names:
            raise RuntimeError(f"duplicate parameter name: {name}")
        if id(parameter) in seen_ids:
            raise RuntimeError(f"parameter appears under multiple names: {name}")
        seen_names.add(name)
        seen_ids.add(id(parameter))
        result.append((name, parameter))
    return result


def named_shared_core(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Shared tensors that later tasks are allowed to update."""
    selected = []
    for name, parameter in model.named_parameters():
        if name.endswith(".shared_lora.lora_A") or name.endswith(
            ".shared_B_experts"
        ):
            selected.append((name, parameter))
    return _deduplicate(selected)


def named_router_tables(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Joint task-by-expert tables; only the routed task row may receive gradient."""
    return _deduplicate(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith(".shared_B_logits")
    )


def named_task_private(
    model: nn.Module, task: str
) -> list[tuple[str, nn.Parameter]]:
    marker = f".task_lora.{task}."
    return _deduplicate(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if marker in name and (name.endswith("lora_A") or name.endswith("lora_B"))
    )


def named_task_mixing(
    model: nn.Module, task: str
) -> list[tuple[str, nn.Parameter]]:
    marker = f".mixing.{task}"
    return _deduplicate(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith(marker)
    )


def named_task_head(model: nn.Module, task: str) -> list[tuple[str, nn.Parameter]]:
    marker = f"score.heads.{task}."
    return _deduplicate(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if marker in name
    )


def named_task_exclusive(
    model: nn.Module, task: str
) -> list[tuple[str, nn.Parameter]]:
    """All separately addressable tensors read only by one task."""
    return _deduplicate(
        [
            *named_task_private(model, task),
            *named_task_mixing(model, task),
            *named_task_head(model, task),
        ]
    )


def named_main_update(
    model: nn.Module, task: str
) -> list[tuple[str, nn.Parameter]]:
    """Shared tensors plus the current task's separately addressable tensors.

    The joint router table is included as a whole parameter.  Runtime audits
    require every row except the current task's row to have exactly zero
    gradient and to remain bitwise unchanged.
    """
    return _deduplicate(
        [
            *named_shared_core(model),
            *named_router_tables(model),
            *named_task_exclusive(model, task),
        ]
    )


def named_dynamic(
    model: nn.Module, tasks: Sequence[str] = CANONICAL_TASK_ORDER
) -> list[tuple[str, nn.Parameter]]:
    return _deduplicate(
        [
            *named_shared_core(model),
            *named_router_tables(model),
            *[
                item
                for task in tasks
                for item in named_task_exclusive(model, task)
            ],
        ]
    )


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().contiguous().cpu()
    payload = cpu.view(torch.uint8).numpy().tobytes()
    prefix = json.dumps(
        {"dtype": str(cpu.dtype), "shape": list(cpu.shape)},
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(prefix + b"\0" + payload).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    prefix = json.dumps(
        {"dtype": str(contiguous.dtype), "shape": list(contiguous.shape)},
        sort_keys=True,
    ).encode("ascii")
    return hashlib.sha256(prefix + b"\0" + contiguous.tobytes()).hexdigest()


def hash_named(
    named: Sequence[tuple[str, nn.Parameter]],
) -> dict[str, str]:
    return {name: tensor_sha256(parameter) for name, parameter in named}


def snapshot_named(
    named: Sequence[tuple[str, nn.Parameter]],
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in named
    }


def restore_named(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    parameters = dict(model.named_parameters())
    missing = sorted(set(state) - set(parameters))
    if missing:
        raise RuntimeError(f"cannot restore missing parameters: {missing[:8]}")
    with torch.no_grad():
        for name, value in state.items():
            parameter = parameters[name]
            parameter.copy_(value.to(parameter.device, dtype=parameter.dtype))


def set_trainable(
    model: nn.Module, named: Sequence[tuple[str, nn.Parameter]]
) -> None:
    selected = {name for name, _ in named}
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name in selected


def optimizer_parameter_ids(optimizer: torch.optim.Optimizer) -> set[int]:
    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


def assert_optimizer_membership(
    optimizer: torch.optim.Optimizer,
    selected: Sequence[tuple[str, nn.Parameter]],
) -> None:
    observed = optimizer_parameter_ids(optimizer)
    expected = {id(parameter) for _, parameter in selected}
    if observed != expected:
        raise RuntimeError(
            "optimizer membership mismatch: "
            f"observed={len(observed)} expected={len(expected)}"
        )
    nonzero_decay = [
        float(group.get("weight_decay", 0.0))
        for group in optimizer.param_groups
        if float(group.get("weight_decay", 0.0)) != 0.0
    ]
    if nonzero_decay:
        raise RuntimeError(f"optimizer weight decay must be zero: {nonzero_decay}")


def build_adamw(
    selected: Sequence[tuple[str, nn.Parameter]], lr: float
) -> torch.optim.AdamW:
    if not selected:
        raise RuntimeError("cannot build an optimizer with no selected parameters")
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in selected],
        lr=float(lr),
        weight_decay=0.0,
    )
    assert_optimizer_membership(optimizer, selected)
    return optimizer


def task_row_index(module: nn.Module, task: str) -> int:
    mapping = getattr(module, "task_to_idx", None)
    if not isinstance(mapping, Mapping) or task not in mapping:
        raise RuntimeError(f"module has no router row for task={task}")
    return int(mapping[task])


def router_row_hashes(
    modules: Sequence[nn.Module], task: str
) -> list[str]:
    result = []
    for module in modules:
        table = getattr(module, "shared_B_logits", None)
        if table is None:
            raise RuntimeError(
                "shared-private LoRA module is missing shared_B_logits"
            )
        result.append(tensor_sha256(table[task_row_index(module, task)]))
    return result


def assert_router_gradient_local(
    modules: Sequence[nn.Module], task: str
) -> None:
    for module_index, module in enumerate(modules):
        table = getattr(module, "shared_B_logits", None)
        if table is None or table.grad is None:
            raise RuntimeError(
                f"router table {module_index} has no gradient for task={task}"
            )
        row = task_row_index(module, task)
        mask = torch.ones(table.shape[0], dtype=torch.bool, device=table.device)
        mask[row] = False
        dormant = table.grad[mask]
        if dormant.numel() and torch.count_nonzero(dormant).item() != 0:
            maximum = float(dormant.detach().float().abs().max().cpu())
            raise RuntimeError(
                f"non-current router row received gradient: "
                f"module={module_index} task={task} max={maximum}"
            )


def assert_only_selected_gradients(
    model: nn.Module,
    selected: Sequence[tuple[str, nn.Parameter]],
) -> None:
    selected_ids = {id(parameter) for _, parameter in selected}
    unexpected = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and id(parameter) not in selected_ids
    ]
    if unexpected:
        raise RuntimeError(f"unexpected gradients: {unexpected[:8]}")
    missing = [
        name
        for name, parameter in selected
        if parameter.grad is None
    ]
    if missing:
        raise RuntimeError(f"selected parameters without gradients: {missing[:8]}")


def _rng_payload() -> bytes:
    payload = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state().cpu().numpy(),
        "torch_cuda": (
            [state.cpu().numpy() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
    }
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def rng_sha256() -> str:
    return hashlib.sha256(_rng_payload()).hexdigest()


@contextmanager
def preserve_global_rng():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    before = rng_sha256()
    try:
        yield before
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        after = rng_sha256()
        if after != before:
            raise RuntimeError("maintenance failed to restore the global RNG state")


def output_fidelity(
    initial_logits: np.ndarray,
    current_logits: np.ndarray,
    temperature: float = 2.0,
) -> dict[str, float]:
    if initial_logits.shape != current_logits.shape:
        raise ValueError(
            f"logit shape mismatch: {initial_logits.shape} != {current_logits.shape}"
        )
    initial = softmax(initial_logits, temperature)
    current = softmax(current_logits, temperature)
    kl = (
        initial
        * (
            np.log(np.clip(initial, 1e-12, None))
            - np.log(np.clip(current, 1e-12, None))
        )
    ).sum(axis=-1)
    return {
        "teacher_kl": float(kl.mean() * (temperature**2)),
        "prediction_agreement": float(
            (
                initial_logits.argmax(axis=-1)
                == current_logits.argmax(axis=-1)
            ).mean()
        ),
    }


def continual_matrix_metrics(
    matrix: Mapping[str, Mapping[str, Mapping[str, float]]],
    task_order: Sequence[str],
) -> dict:
    stages = list(task_order)
    if set(matrix) != set(stages):
        raise RuntimeError("continual matrix is missing a stage")
    for stage_index, stage in enumerate(stages):
        expected = set(stages[: stage_index + 1])
        if set(matrix[stage]) != expected:
            raise RuntimeError(
                f"incomplete matrix row stage={stage}: "
                f"{sorted(matrix[stage])} != {sorted(expected)}"
            )
    final_stage = stages[-1]
    initial = {
        task: float(matrix[task][task]["official_metric"])
        for task in stages
    }
    final = {
        task: float(matrix[final_stage][task]["official_metric"])
        for task in stages
    }
    forgetting = {}
    for task_index, task in enumerate(stages[:-1]):
        history = [
            float(matrix[stage][task]["official_metric"])
            for stage in stages[task_index:]
        ]
        forgetting[task] = max(history) - history[-1]
    normalized = {
        task: final[task] / max(initial[task], 1e-12)
        for task in stages
    }
    return {
        "final_average_task_performance": float(np.mean(list(final.values()))),
        "average_forgetting": float(np.mean(list(forgetting.values()))),
        "average_normalized_retention": float(np.mean(list(normalized.values()))),
        "backward_transfer": float(
            np.mean([final[task] - initial[task] for task in stages[:-1]])
        ),
        "initial_by_task": initial,
        "final_by_task": final,
        "forgetting_by_task": forgetting,
        "normalized_retention_by_task": normalized,
    }
