"""MTL5-specific coordinates, metrics, and deterministic split helpers."""

from __future__ import annotations

import hashlib
import json
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from pfm.encoder_lora import (
    EncoderSimLoRALinear,
    changed_names,
    deterministic_plan,
    hashes,
    inject_encoder_adapters,
    named_main_parameters,
    named_shared,
    named_target_private,
    set_task,
    sha256_json,
    stratified_sample_indices,
    train_only,
)


TASKS = ("agnews", "yelp", "amazon", "yahoo", "dbpedia")
TARGET = TASKS[0]
PEERS = TASKS[1:]
NUM_LABELS = {"agnews": 4, "yelp": 5, "amazon": 5, "yahoo": 10, "dbpedia": 14}


class MTL5Encoder(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {task: nn.Linear(hidden_size, NUM_LABELS[task]) for task in TASKS}
        )
        self.current_task = TARGET

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        output = self.encoder(**kwargs)
        hidden = output.last_hidden_state[:, 0]
        head = self.heads[self.current_task]
        return head(self.dropout(hidden).to(head.weight.dtype))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    markers = ("shared_A", "shared_B", "private_A.", "private_B.", "heads.")
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if any(marker in name for marker in markers)
    }


def load_adapter_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    current = model.state_dict()
    missing = sorted(set(state) - set(current))
    if missing:
        raise RuntimeError(f"adapter state has unknown tensors: {missing[:5]}")
    current.update({name: value.to(current[name].dtype) for name, value in state.items()})
    model.load_state_dict(current, strict=True)


def all_optimizer_parameters(model: nn.Module) -> list[nn.Parameter]:
    markers = ("shared_A", "shared_B", "private_A.", "private_B.", "heads.")
    values = [parameter for name, parameter in model.named_parameters() if any(marker in name for marker in markers)]
    if not values:
        raise RuntimeError("empty MTL5 optimizer parameter set")
    return values


def stratified_fit_cal_indices(
    labels: Sequence[int] | torch.Tensor,
    cal_per_class: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    values = torch.as_tensor(labels, dtype=torch.long).cpu().numpy()
    generator = np.random.default_rng(seed)
    fit: list[int] = []
    calibration: list[int] = []
    for label in sorted(np.unique(values).tolist()):
        candidates = generator.permutation(np.flatnonzero(values == label))
        if len(candidates) <= cal_per_class:
            raise RuntimeError(f"label {label} has no fit rows after cal split")
        calibration.extend(candidates[:cal_per_class].tolist())
        fit.extend(candidates[cal_per_class:].tolist())
    generator.shuffle(fit)
    generator.shuffle(calibration)
    if set(fit) & set(calibration) or len(fit) + len(calibration) != len(values):
        raise RuntimeError("invalid MTL5 fit/cal split")
    return [int(value) for value in fit], [int(value) for value in calibration]


def classification_metrics(labels: Sequence[int], logits: np.ndarray, num_labels: int) -> dict[str, object]:
    labels_np = np.asarray(labels, dtype=np.int64)
    logits_np = np.asarray(logits, dtype=np.float64)
    predictions = logits_np.argmax(axis=1)
    confusion = np.zeros((num_labels, num_labels), dtype=np.int64)
    for truth, prediction in zip(labels_np.tolist(), predictions.tolist()):
        confusion[truth, prediction] += 1
    support = confusion.sum(axis=1)
    per_class_f1 = []
    for index in range(num_labels):
        true_positive = confusion[index, index]
        false_positive = confusion[:, index].sum() - true_positive
        false_negative = confusion[index, :].sum() - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        per_class_f1.append(0.0 if denominator == 0 else float(2 * true_positive / denominator))
    probabilities = np.exp(logits_np - logits_np.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return {
        "accuracy": float((predictions == labels_np).mean()),
        "macro_f1": float(np.mean(per_class_f1)),
        "weighted_f1": float(np.dot(per_class_f1, support) / max(1, support.sum())),
        "nll": float(-np.log(np.clip(probabilities[np.arange(len(labels_np)), labels_np], 1e-12, 1.0)).mean()),
        "confusion": confusion.tolist(),
    }


@contextmanager
def maintenance_rng(seed: int, device: torch.device):
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        seed_everything(seed)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def inventory(model: nn.Module) -> dict[str, object]:
    total = sum(parameter.numel() for parameter in model.parameters())
    shared = sum(parameter.numel() for name, parameter in model.named_parameters() if name.endswith(("shared_A", "shared_B")))
    private = {
        task: sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if f"private_A.{task}" in name or f"private_B.{task}" in name
        )
        for task in TASKS
    }
    heads = {
        task: sum(parameter.numel() for parameter in model.heads[task].parameters())
        for task in TASKS
    }
    return {
        "total_model_parameters": int(total),
        "shared_adapter_parameters": int(shared),
        "private_adapter_parameters": {task: int(value) for task, value in private.items()},
        "head_parameters": {task: int(value) for task, value in heads.items()},
        "deployment_trainable_parameters": int(shared + sum(private.values()) + sum(heads.values())),
    }


__all__ = [
    "EncoderSimLoRALinear",
    "MTL5Encoder",
    "NUM_LABELS",
    "PEERS",
    "TARGET",
    "TASKS",
    "adapter_state",
    "all_optimizer_parameters",
    "changed_names",
    "classification_metrics",
    "deterministic_plan",
    "file_sha256",
    "hashes",
    "inject_encoder_adapters",
    "inventory",
    "load_adapter_state",
    "maintenance_rng",
    "named_main_parameters",
    "named_shared",
    "named_target_private",
    "seed_everything",
    "set_task",
    "sha256_json",
    "stratified_fit_cal_indices",
    "stratified_sample_indices",
    "train_only",
]
