import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from experiments.tweeteval_cumulative_pfm import (
    compare_boundary,
    train_branch,
)
from pfm.tweeteval_protocol import NUM_LABELS
from pfm.tweeteval_cumulative import (
    ARMS,
    CANONICAL_TASK_ORDER,
    assert_optimizer_membership,
    assert_router_gradient_local,
    build_adamw,
    continual_matrix_metrics,
    hash_named,
    named_dynamic,
    named_main_update,
    named_router_tables,
    named_shared_core,
    named_task_exclusive,
    named_task_head,
    named_task_mixing,
    named_task_private,
    output_fidelity,
    preserve_global_rng,
    rng_sha256,
    router_row_hashes,
    snapshot_named,
    tensor_sha256,
)


ROOT = Path(__file__).resolve().parents[1]


class ToyLoRA(nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(rank, 5))
        self.lora_B = nn.Parameter(torch.randn(7, rank))


class ToyShared(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(2, 5))
        self.lora_B = nn.Parameter(torch.randn(7, 2), requires_grad=False)


class ToySharedPrivateLoRA(nn.Module):
    def __init__(self, tasks):
        super().__init__()
        self.tasks = list(tasks)
        self.task_to_idx = {task: index for index, task in enumerate(tasks)}
        self.shared_lora = ToyShared()
        self.shared_B_experts = nn.Parameter(torch.randn(2, 7, 2))
        self.shared_B_logits = nn.Parameter(torch.randn(len(tasks), 2))
        self.mixing = nn.ParameterDict(
            {
                task: nn.Parameter(torch.eye(2))
                for task in tasks
            }
        )
        self.task_lora = nn.ModuleDict(
            {task: ToyLoRA(1) for task in tasks}
        )
        self.current_task = tasks[0]
        self.gamma = 0.75

    def set_task(self, task):
        self.current_task = task

    def set_gamma(self, value):
        self.gamma = float(value)

    def set_task_residual_enabled_tasks(self, tasks):
        self.enabled_tasks = set(tasks)

    def forward(self, inputs):
        shared_hidden = inputs @ self.shared_lora.lora_A.t()
        shared_hidden = shared_hidden @ self.mixing[self.current_task].t()
        row = self.shared_B_logits[self.task_to_idx[self.current_task]]
        weights = torch.softmax(row, dim=-1)
        shared_b = torch.einsum("e,eor->or", weights, self.shared_B_experts)
        shared = shared_hidden @ shared_b.t()
        private = self.task_lora[self.current_task]
        private_output = inputs @ private.lora_A.t() @ private.lora_B.t()
        return shared + self.gamma * private_output


class ToyHead(nn.Module):
    def __init__(self, tasks):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                task: nn.Linear(7, NUM_LABELS[task], bias=False)
                for task in tasks
            }
        )
        self.current_task = tasks[0]

    def set_task(self, task):
        self.current_task = task

    def forward(self, hidden):
        return self.heads[self.current_task](hidden)


class ToyModel(nn.Module):
    def __init__(self, tasks=("emotion", "hate", "irony")):
        super().__init__()
        self.embedding = nn.Embedding(32, 5)
        self.embedding.weight.requires_grad = False
        self.block = ToySharedPrivateLoRA(tasks)
        self.score = ToyHead(tasks)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        hidden = self.embedding(input_ids).mean(dim=1)
        logits = self.score(self.block(hidden))
        return SimpleNamespace(logits=logits)


class CumulativeTweetEvalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.tasks = ("emotion", "hate", "irony")
        self.model = ToyModel(self.tasks)
        self.modules = [self.model.block]

    def test_contract_locks_order_arms_and_training_settings(self):
        contract = json.loads(
            (
                ROOT
                / "protocols/tweeteval_cumulative/method.json"
            ).read_text()
        )
        self.assertEqual(contract["status"], "method_locked")
        self.assertEqual(tuple(contract["task_order"]), CANONICAL_TASK_ORDER)
        self.assertEqual(tuple(contract["arms"]), ARMS)
        self.assertEqual(contract["formal_protocol"]["optimizer_steps_per_task"], 2048)

    def test_parameter_groups_match_the_scientific_contract(self):
        shared = named_shared_core(self.model)
        routers = named_router_tables(self.model)
        private = named_task_private(self.model, "hate")
        mixing = named_task_mixing(self.model, "hate")
        head = named_task_head(self.model, "hate")
        exclusive = named_task_exclusive(self.model, "hate")
        main = named_main_update(self.model, "hate")

        self.assertEqual(len(shared), 2)
        self.assertEqual(len(routers), 1)
        self.assertEqual(len(private), 2)
        self.assertEqual(len(mixing), 1)
        self.assertEqual(len(head), 1)
        self.assertEqual(len(exclusive), 4)
        self.assertEqual(len(main), 7)
        names = {name for name, _ in main}
        self.assertFalse(any(".task_lora.emotion." in name for name in names))
        self.assertTrue(any(".task_lora.hate." in name for name in names))
        self.assertTrue(any(name.endswith("shared_B_logits") for name in names))

    def test_dynamic_snapshot_contains_every_task_but_no_frozen_b(self):
        dynamic = named_dynamic(self.model, self.tasks)
        state = snapshot_named(dynamic)
        self.assertTrue(any(".task_lora.irony." in name for name in state))
        self.assertFalse(any(name.endswith("shared_lora.lora_B") for name in state))
        self.assertEqual(len(state), len(hash_named(dynamic)))

    def test_optimizer_membership_and_zero_weight_decay(self):
        selected = named_task_private(self.model, "emotion")
        optimizer = build_adamw(selected, 1e-3)
        assert_optimizer_membership(optimizer, selected)
        self.assertEqual(
            {float(group["weight_decay"]) for group in optimizer.param_groups},
            {0.0},
        )

    def test_router_gradient_must_be_current_row_only(self):
        table = self.model.block.shared_B_logits
        table.grad = torch.zeros_like(table)
        table.grad[self.model.block.task_to_idx["hate"]] = 1.0
        assert_router_gradient_local(self.modules, "hate")
        table.grad[self.model.block.task_to_idx["emotion"], 0] = 0.5
        with self.assertRaises(RuntimeError):
            assert_router_gradient_local(self.modules, "hate")

    def test_router_row_hash_detects_only_the_selected_row(self):
        before_emotion = router_row_hashes(self.modules, "emotion")
        before_hate = router_row_hashes(self.modules, "hate")
        with torch.no_grad():
            self.model.block.shared_B_logits[
                self.model.block.task_to_idx["hate"]
            ].add_(1.0)
        self.assertEqual(
            before_emotion, router_row_hashes(self.modules, "emotion")
        )
        self.assertNotEqual(
            before_hate, router_row_hashes(self.modules, "hate")
        )

    def test_rng_context_restores_python_numpy_and_torch(self):
        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)
        before = rng_sha256()
        with preserve_global_rng():
            random.random()
            np.random.rand(4)
            torch.rand(4)
        self.assertEqual(before, rng_sha256())

    def test_tensor_hash_preserves_dtype_and_value(self):
        value = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
        same = value.clone()
        changed = value.clone()
        changed[0, 1] = 3.0
        self.assertEqual(tensor_sha256(value), tensor_sha256(same))
        self.assertNotEqual(tensor_sha256(value), tensor_sha256(changed))

    def test_output_fidelity_is_zero_and_exact_for_identical_logits(self):
        logits = np.asarray([[2.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        result = output_fidelity(logits, logits, temperature=2.0)
        self.assertAlmostEqual(result["teacher_kl"], 0.0, places=10)
        self.assertEqual(result["prediction_agreement"], 1.0)

    def test_continual_matrix_metrics_use_triangular_rows(self):
        matrix = {
            "emotion": {
                "emotion": {"official_metric": 0.8},
            },
            "hate": {
                "emotion": {"official_metric": 0.7},
                "hate": {"official_metric": 0.6},
            },
            "irony": {
                "emotion": {"official_metric": 0.75},
                "hate": {"official_metric": 0.55},
                "irony": {"official_metric": 0.65},
            },
        }
        result = continual_matrix_metrics(matrix, self.tasks)
        self.assertAlmostEqual(
            result["final_average_task_performance"], 0.65
        )
        self.assertAlmostEqual(result["average_forgetting"], 0.05)
        self.assertAlmostEqual(result["backward_transfer"], -0.05)

    def test_boundary_comparison_is_fail_closed(self):
        reference = {
            "shared_core": {"a": "1"},
            "router_tables": {"b": "2"},
            "current_task_exclusive": {"c": "3"},
            "current_validation_logits_sha256": "4",
            "main_loss_sequence_sha256": "5",
            "anchor_teacher_logits_sha256": "6",
            "anchor_rows_sha256": "7",
        }
        self.assertTrue(all(compare_boundary("emotion", reference, reference).values()))
        changed = dict(reference)
        changed["main_loss_sequence_sha256"] = "different"
        with self.assertRaises(RuntimeError):
            compare_boundary("emotion", changed, reference)

    def test_tiny_paired_sequence_preserves_the_main_trajectory(self):
        tasks = self.tasks
        model = self.model
        modules = self.modules
        tokenized = {}
        data = {}
        plans = {}
        generator = torch.Generator().manual_seed(31)
        for task_index, task in enumerate(tasks):
            train_ids = torch.randint(0, 32, (16, 3), generator=generator)
            val_ids = torch.randint(0, 32, (8, 3), generator=generator)
            train_labels = torch.arange(16) % NUM_LABELS[task]
            val_labels = torch.arange(8) % NUM_LABELS[task]
            tokenized[task] = {
                "train": {
                    "dataset": TensorDataset(
                        train_ids,
                        torch.ones_like(train_ids),
                        train_labels,
                    )
                },
                "val": {
                    "dataset": TensorDataset(
                        val_ids,
                        torch.ones_like(val_ids),
                        val_labels,
                    )
                },
            }
            train_hashes = [f"{task}-train-{index}" for index in range(16)]
            val_hashes = [f"{task}-val-{index}" for index in range(8)]
            data[task] = {
                "train": {
                    "rows": [{} for _ in range(16)],
                    "row_ids": train_hashes,
                    "normalized_hashes": train_hashes,
                    "labels": train_labels.tolist(),
                },
                "val": {
                    "rows": [{} for _ in range(8)],
                    "row_ids": val_hashes,
                    "normalized_hashes": val_hashes,
                    "labels": val_labels.tolist(),
                },
            }
            plans[task] = [
                {
                    "task": task,
                    "indices": [
                        (2 * step) % 16,
                        (2 * step + 1) % 16,
                    ],
                }
                for step in range(4)
            ]

        args = SimpleNamespace(
            seed=42,
            smoke=True,
            data_seed=42,
            eval_batch_size=4,
            eval_row_cap=8,
            temperature=2.0,
            anchor_rows=4,
            maintenance_rows=2,
            maintenance_lr=2e-2,
            lr=2e-2,
            optimizer_steps_per_task=4,
            gradient_accumulation_steps=1,
            maintenance_interval=2,
        )
        initial = snapshot_named(named_dynamic(model, tasks))
        weights = {task: 1.0 for task in tasks}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            no_maintenance = train_branch(
                model,
                modules,
                "no_maintenance",
                initial,
                tokenized,
                data,
                plans,
                tasks,
                weights,
                torch.device("cpu"),
                args,
                root / "no_maintenance",
            )
            cumulative = train_branch(
                model,
                modules,
                "cumulative_pfm_kd",
                initial,
                tokenized,
                data,
                plans,
                tasks,
                weights,
                torch.device("cpu"),
                args,
                root / "cumulative_pfm_kd",
                paired_reference=no_maintenance,
            )
        self.assertTrue(
            cumulative["integrity"]["paired_boundary_parity_exact"]
        )
        self.assertTrue(
            cumulative["integrity"][
                "all_audited_maintenance_updates_local"
            ]
        )
        self.assertEqual(
            cumulative["resource_accounting"]["maintenance_backward_calls"],
            6,
        )


if __name__ == "__main__":
    unittest.main()
