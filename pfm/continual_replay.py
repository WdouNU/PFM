"""Replay primitives used by the DER and DER++ controls.

The implementation follows Mammoth DER++'s information flow while remaining
independent of Mammoth's vision-specific training framework.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class ReplayEntry:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    label: torch.Tensor
    task: str
    logits: torch.Tensor

    def clone_cpu(self) -> "ReplayEntry":
        return ReplayEntry(
            input_ids=self.input_ids.detach().cpu().clone(),
            attention_mask=self.attention_mask.detach().cpu().clone(),
            label=self.label.detach().cpu().clone(),
            task=str(self.task),
            logits=self.logits.detach().float().cpu().clone(),
        )


class ReservoirReplayBuffer:
    """Online reservoir with a private RNG and independently sampled draws."""

    def __init__(self, capacity: int, seed: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.rng = np.random.default_rng(int(seed))
        self.entries: List[ReplayEntry] = []
        self.num_seen_examples = 0
        self.draw_count = 0
        self.draw_history: List[Dict[str, object]] = []

    def __len__(self) -> int:
        return len(self.entries)

    def add_entries(self, entries: Iterable[ReplayEntry]) -> None:
        """Apply Mammoth's per-example reservoir replacement rule in order."""
        for raw_entry in entries:
            entry = raw_entry.clone_cpu()
            if self.num_seen_examples < self.capacity:
                index = self.num_seen_examples
            else:
                draw = int(self.rng.integers(0, self.num_seen_examples + 1))
                index = draw if draw < self.capacity else -1
            self.num_seen_examples += 1
            if index < 0:
                continue
            if index == len(self.entries):
                self.entries.append(entry)
            else:
                self.entries[index] = entry

    def sample_indices(self, size: int, purpose: str) -> np.ndarray:
        """Sample without replacement; separate calls are independent draws."""
        if not self.entries:
            raise RuntimeError("cannot sample from an empty replay buffer")
        actual = min(int(size), len(self.entries))
        indices = self.rng.choice(len(self.entries), size=actual, replace=False)
        indices = np.asarray(indices, dtype=np.int64)
        self.draw_count += 1
        self.draw_history.append(
            {
                "draw_id": self.draw_count,
                "purpose": str(purpose),
                "size": actual,
                "indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
            }
        )
        return indices

    def sample(self, size: int, purpose: str) -> List[ReplayEntry]:
        return [self.entries[int(index)] for index in self.sample_indices(size, purpose)]

    def tensor_bytes(self) -> int:
        total = 0
        for entry in self.entries:
            for tensor in (
                entry.input_ids,
                entry.attention_mask,
                entry.label,
                entry.logits,
            ):
                total += int(tensor.numel() * tensor.element_size())
        return total

    def content_sha256(self) -> str:
        digest = hashlib.sha256()
        for entry in self.entries:
            digest.update(entry.task.encode("utf-8"))
            for tensor in (
                entry.input_ids,
                entry.attention_mask,
                entry.label,
                entry.logits,
            ):
                value = tensor.detach().cpu().contiguous()
                digest.update(str(value.dtype).encode("ascii"))
                digest.update(str(tuple(value.shape)).encode("ascii"))
                digest.update(value.numpy().tobytes())
        return digest.hexdigest()

    def manifest(self) -> Dict[str, object]:
        task_counts: Dict[str, int] = {}
        for entry in self.entries:
            task_counts[entry.task] = task_counts.get(entry.task, 0) + 1
        return {
            "capacity_rows": self.capacity,
            "stored_rows": len(self.entries),
            "num_seen_examples": self.num_seen_examples,
            "tensor_bytes": self.tensor_bytes(),
            "task_counts": task_counts,
            "content_sha256": self.content_sha256(),
            "draw_count": self.draw_count,
            "draw_history": list(self.draw_history),
        }


def should_replay(arm: str, global_optimizer_step: int, buffer_nonempty: bool) -> bool:
    """Locked replay schedule for native and PFM-compute-matched DER++."""
    if not buffer_nonempty:
        return False
    if arm == "derpp_native":
        return True
    if arm == "derpp_budget_matched":
        return int(global_optimizer_step) % 256 == 0
    raise ValueError(f"unknown DER++ arm: {arm}")


def group_entries(entries: Sequence[ReplayEntry]) -> Mapping[str, List[ReplayEntry]]:
    grouped: Dict[str, List[ReplayEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.task, []).append(entry)
    return grouped


def split_entries(entries: Sequence[ReplayEntry], size: int) -> List[List[ReplayEntry]]:
    if size <= 0:
        raise ValueError("split size must be positive")
    return [list(entries[start : start + size]) for start in range(0, len(entries), size)]


def replay_row_budget(
    *,
    initial_training_steps: int,
    interference_steps: int,
    replay_batch_size: int,
) -> Dict[str, int]:
    total_steps = int(initial_training_steps) + int(interference_steps)
    matched_events = total_steps // 256
    return {
        "total_main_optimizer_steps": total_steps,
        "budget_matched_replay_events": matched_events,
        "rows_per_derpp_event": 2 * int(replay_batch_size),
        "budget_matched_replay_row_forwards": matched_events
        * 2
        * int(replay_batch_size),
    }
