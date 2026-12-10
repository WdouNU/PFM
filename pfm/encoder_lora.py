"""AfriSenti encoder coordinates and audit helpers for the PMT P0.

This module intentionally does not import the AGPL MoCL implementation.  The
locked public protocol is reimplemented against Hugging Face Transformers and
the repository's own SimLoRA definition.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


LANGUAGES: tuple[str, ...] = ("am", "dz", "ha", "ig")
PEERS: tuple[str, ...] = ("dz", "ha", "ig")
TARGET = "am"
LABELS: tuple[str, ...] = ("positive", "neutral", "negative")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).strip().lower()
    return re.sub(r"\s+", " ", value)


def sha256_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stratified_sample_indices(
    labels: Sequence[int] | torch.Tensor,
    size: int,
    seed: int,
) -> list[int]:
    """Return a deterministic sample that preserves the observed label mix."""
    values = torch.as_tensor(labels, dtype=torch.long).cpu().numpy()
    if size <= 0:
        raise ValueError("size must be positive")
    if size >= len(values):
        return list(range(len(values)))
    generator = np.random.default_rng(seed)
    classes, counts = np.unique(values, return_counts=True)
    raw = counts.astype(np.float64) * (float(size) / float(len(values)))
    quotas = np.floor(raw).astype(int)
    remainder = int(size - quotas.sum())
    order = np.argsort(-(raw - quotas), kind="stable")
    for index in order[:remainder]:
        quotas[index] += 1
    selected: list[int] = []
    for label, quota in zip(classes.tolist(), quotas.tolist()):
        candidates = np.flatnonzero(values == label)
        selected.extend(generator.choice(candidates, size=quota, replace=False).tolist())
    generator.shuffle(selected)
    if len(selected) != size:
        raise RuntimeError(f"stratified sample size mismatch: {len(selected)} != {size}")
    return [int(index) for index in selected]


def stratified_fit_cal_indices(
    labels: Sequence[int] | torch.Tensor,
    cal_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Create deterministic disjoint train-fit and train-calibration folds."""
    if not 0.0 < cal_fraction < 1.0:
        raise ValueError("cal_fraction must be in (0, 1)")
    values = torch.as_tensor(labels, dtype=torch.long).cpu().numpy()
    generator = np.random.default_rng(seed)
    fit: list[int] = []
    calibration: list[int] = []
    for label in np.unique(values).tolist():
        candidates = np.flatnonzero(values == label)
        candidates = generator.permutation(candidates)
        count = max(1, int(round(len(candidates) * cal_fraction)))
        calibration.extend(candidates[:count].tolist())
        fit.extend(candidates[count:].tolist())
    generator.shuffle(fit)
    generator.shuffle(calibration)
    if set(fit) & set(calibration) or len(fit) + len(calibration) != len(values):
        raise RuntimeError("invalid fit/cal partition")
    return [int(index) for index in fit], [int(index) for index in calibration]


def tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().float().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


class EncoderSimLoRALinear(nn.Module):
    """Frozen linear map plus shared and language-private low-rank updates."""

    def __init__(
        self,
        source: nn.Linear,
        tasks: Sequence[str],
        shared_rank: int = 4,
        private_rank: int = 1,
        shared_alpha: float = 8.0,
        private_alpha: float = 2.0,
        gamma: float = 0.75,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if shared_rank <= 0 or private_rank <= 0:
            raise ValueError("LoRA ranks must be positive")
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
        self.bias = (
            nn.Parameter(source.bias.detach().clone(), requires_grad=False)
            if source.bias is not None
            else None
        )
        dtype = source.weight.dtype
        device = source.weight.device
        self.shared_A = nn.Parameter(torch.empty(shared_rank, self.in_features, device=device, dtype=dtype))
        self.shared_B = nn.Parameter(torch.zeros(self.out_features, shared_rank, device=device, dtype=dtype))
        self.private_A = nn.ParameterDict(
            {
                task: nn.Parameter(torch.empty(private_rank, self.in_features, device=device, dtype=dtype))
                for task in tasks
            }
        )
        self.private_B = nn.ParameterDict(
            {
                task: nn.Parameter(torch.zeros(self.out_features, private_rank, device=device, dtype=dtype))
                for task in tasks
            }
        )
        nn.init.kaiming_uniform_(self.shared_A, a=math.sqrt(5))
        for value in self.private_A.values():
            nn.init.kaiming_uniform_(value, a=math.sqrt(5))
        self.shared_scale = float(shared_alpha) / float(shared_rank)
        self.private_scale = float(private_alpha) / float(private_rank)
        self.register_buffer("gamma", torch.tensor(float(gamma), dtype=dtype, device=device))
        self.dropout = nn.Dropout(float(dropout))
        self.tasks = tuple(tasks)
        self.current_task = self.tasks[0]

    def set_task(self, task: str) -> None:
        if task not in self.private_A:
            raise KeyError(f"unknown task {task}")
        self.current_task = task

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.weight.dtype)
        dropped = self.dropout(x)
        output = F.linear(x, self.weight, self.bias)
        output = output + (dropped @ self.shared_A.t() @ self.shared_B.t()) * self.shared_scale
        task = self.current_task
        private = dropped @ self.private_A[task].t() @ self.private_B[task].t()
        return output + self.gamma * private * self.private_scale


class IndependentLoRALinear(nn.Module):
    """One complete, non-shared LoRA update per language (storage upper bound)."""

    def __init__(
        self,
        source: nn.Linear,
        tasks: Sequence[str],
        rank: int = 5,
        alpha: float = 10.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
        self.bias = (
            nn.Parameter(source.bias.detach().clone(), requires_grad=False)
            if source.bias is not None
            else None
        )
        dtype = source.weight.dtype
        device = source.weight.device
        self.adapter_A = nn.ParameterDict()
        self.adapter_B = nn.ParameterDict()
        for task in tasks:
            a = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=dtype))
            b = nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=dtype))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.adapter_A[task] = a
            self.adapter_B[task] = b
        self.scale = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout))
        self.tasks = tuple(tasks)
        self.current_task = self.tasks[0]

    def set_task(self, task: str) -> None:
        if task not in self.adapter_A:
            raise KeyError(task)
        self.current_task = task

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.weight.dtype)
        task = self.current_task
        delta = self.dropout(x) @ self.adapter_A[task].t() @ self.adapter_B[task].t()
        return F.linear(x, self.weight, self.bias) + delta * self.scale


def _set_child(root: nn.Module, name: str, value: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if isinstance(parent, nn.ModuleList) else getattr(parent, part)
    leaf = parts[-1]
    if isinstance(parent, nn.ModuleList):
        parent[int(leaf)] = value
    else:
        setattr(parent, leaf, value)


def inject_encoder_adapters(
    model: nn.Module,
    tasks: Sequence[str] = LANGUAGES,
    target_modules: Sequence[str] = ("query", "key", "value"),
    independent: bool = False,
    shared_rank: int = 4,
    private_rank: int = 1,
    gamma: float = 0.75,
    dropout: float = 0.1,
) -> list[nn.Module]:
    """Inject only exact attention projection leaves; fail closed otherwise."""
    targets = set(target_modules)

    def matches_target(name: str) -> bool:
        leaf = name.rsplit(".", 1)[-1]
        if leaf in targets:
            return True
        # Hugging Face XLM-R names the attention output projection
        # `attention.output.dense`; matching every `dense` would also wrap FFNs.
        return "output" in targets and (
            name == "attention.output.dense" or name.endswith(".attention.output.dense")
        )

    selected: list[tuple[str, nn.Linear]] = []
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and matches_target(name):
            selected.append((name, module))
    if not selected:
        raise RuntimeError("no XLM-R attention query/key/value projections found")
    wrapped: list[nn.Module] = []
    for name, source in selected:
        if independent:
            replacement: nn.Module = IndependentLoRALinear(
                source,
                tasks,
                rank=shared_rank + private_rank,
                alpha=2.0 * (shared_rank + private_rank),
                dropout=dropout,
            )
        else:
            replacement = EncoderSimLoRALinear(
                source,
                tasks,
                shared_rank=shared_rank,
                private_rank=private_rank,
                shared_alpha=2.0 * shared_rank,
                private_alpha=2.0 * private_rank,
                gamma=gamma,
                dropout=dropout,
            )
        replacement.to(device=source.weight.device, dtype=source.weight.dtype)
        _set_child(model, name, replacement)
        wrapped.append(replacement)
    return wrapped


def set_task(model: nn.Module, task: str) -> None:
    for module in model.modules():
        if isinstance(module, (EncoderSimLoRALinear, IndependentLoRALinear)):
            module.set_task(task)
    heads = getattr(model, "heads", None)
    if heads is not None and task not in heads:
        raise KeyError(task)
    setattr(model, "current_task", task)


def parameter_role(name: str, task: str, independent: bool = False) -> str | None:
    if independent:
        if f"adapter_A.{task}" in name or f"adapter_B.{task}" in name:
            return "task_adapter"
    else:
        if name.endswith("shared_A") or name.endswith("shared_B"):
            return "shared_adapter"
        if f"private_A.{task}" in name or f"private_B.{task}" in name:
            return "task_private"
    if f"heads.{task}." in name:
        return "task_head"
    return None


def named_main_parameters(model: nn.Module, task: str, independent: bool = False) -> list[tuple[str, nn.Parameter]]:
    roles = {"task_adapter", "task_head"} if independent else {"shared_adapter", "task_private", "task_head"}
    values = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter_role(name, task, independent) in roles
    ]
    if not values:
        raise RuntimeError(f"empty main parameter set for task={task}")
    return values


def named_target_private(model: nn.Module, task: str = TARGET) -> list[tuple[str, nn.Parameter]]:
    values = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter_role(name, task, independent=False) == "task_private"
    ]
    if not values:
        raise RuntimeError(f"no private coordinates for {task}")
    return values


def named_shared(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith("shared_A") or name.endswith("shared_B")
    ]


def hashes(named: Iterable[tuple[str, nn.Parameter]]) -> dict[str, str]:
    return {name: tensor_sha256(parameter) for name, parameter in named}


def changed_names(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


@contextmanager
def train_only(model: nn.Module, selected: Sequence[tuple[str, nn.Parameter]]):
    selected_ids = {id(parameter) for _, parameter in selected}
    previous = {id(parameter): parameter.requires_grad for parameter in model.parameters()}
    try:
        for parameter in model.parameters():
            parameter.requires_grad = id(parameter) in selected_ids
        yield
    finally:
        for parameter in model.parameters():
            parameter.requires_grad = previous[id(parameter)]


def deterministic_plan(length: int, steps: int, batch_size: int, seed: int) -> list[list[int]]:
    if length <= 0 or steps <= 0 or batch_size <= 0:
        raise ValueError("length, steps, and batch_size must be positive")
    generator = np.random.default_rng(seed)
    plan: list[list[int]] = []
    permutation = generator.permutation(length).tolist()
    cursor = 0
    for _ in range(steps):
        batch: list[int] = []
        while len(batch) < batch_size:
            if cursor == len(permutation):
                permutation = generator.permutation(length).tolist()
                cursor = 0
            take = min(batch_size - len(batch), len(permutation) - cursor)
            batch.extend(permutation[cursor : cursor + take])
            cursor += take
        plan.append(batch)
    return plan


def weighted_f1_from_confusion(confusion: np.ndarray) -> float:
    support = confusion.sum(axis=1)
    total = support.sum()
    if total == 0:
        return 0.0
    scores = []
    for index in range(confusion.shape[0]):
        tp = confusion[index, index]
        fp = confusion[:, index].sum() - tp
        fn = confusion[index, :].sum() - tp
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else float(2 * tp / denominator))
    return float(np.dot(np.asarray(scores), support) / total)


def classification_metrics(labels: Sequence[int], logits: np.ndarray) -> dict[str, float]:
    labels_np = np.asarray(labels, dtype=np.int64)
    logits_np = np.asarray(logits, dtype=np.float64)
    predictions = logits_np.argmax(axis=1)
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for truth, prediction in zip(labels_np, predictions):
        confusion[truth, prediction] += 1
    weighted = weighted_f1_from_confusion(confusion)
    per_class = []
    for index in range(len(LABELS)):
        tp = confusion[index, index]
        fp = confusion[:, index].sum() - tp
        fn = confusion[index, :].sum() - tp
        denominator = 2 * tp + fp + fn
        per_class.append(0.0 if denominator == 0 else float(2 * tp / denominator))
    shifted = logits_np - logits_np.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    nll = -np.log(np.clip(probabilities[np.arange(len(labels_np)), labels_np], 1e-12, 1.0)).mean()
    return {
        "accuracy": float((predictions == labels_np).mean()),
        "weighted_f1": weighted,
        "macro_f1": float(np.mean(per_class)),
        "nll": float(nll),
    }


def inventory(model: nn.Module) -> dict[str, object]:
    roles: dict[str, int] = {}
    tensors: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        role = "frozen_backbone"
        if name.endswith("shared_A") or name.endswith("shared_B"):
            role = "shared_adapter"
        elif "private_A." in name or "private_B." in name:
            role = "private_adapter"
        elif "adapter_A." in name or "adapter_B." in name:
            role = "independent_adapter"
        elif ".heads." in name or name.startswith("heads."):
            role = "task_head"
        roles[role] = roles.get(role, 0) + int(parameter.numel())
        tensors[role] = tensors.get(role, 0) + 1
    return {"parameter_counts": roles, "tensor_counts": tensors}


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
