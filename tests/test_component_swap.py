import unittest

import torch

from pfm.component_swap import (
    aggregate_seed_diagnostics,
    category_changed_count,
    category_equal,
    classify_checkpoint_key,
    partition_state,
    seed_diagnostics,
    transplant_categories,
    validate_state_compatibility,
)


class SharedTransplantTest(unittest.TestCase):
    def setUp(self):
        self.peers = ("hate", "irony")
        self.state = {
            "model.layer.shared_lora.lora_A": torch.tensor([1.0]),
            "model.layer.shared_B_experts": torch.tensor([2.0]),
            "model.layer.task_lora.emotion.lora_A": torch.tensor([3.0]),
            "model.layer.task_lora.emotion.lora_B": torch.tensor([4.0]),
            "model.layer.task_lora.hate.lora_A": torch.tensor([5.0]),
            "score.heads.emotion.weight": torch.tensor([[6.0]]),
            "score.heads.hate.weight": torch.tensor([[7.0]]),
        }

    def test_classification(self):
        expected = {
            "model.layer.shared_lora.lora_A": "shared_substrate",
            "model.layer.task_lora.emotion.lora_A": "target_private",
            "model.layer.task_lora.hate.lora_A": "peer_private",
            "score.heads.emotion.weight": "target_head",
            "score.heads.hate.weight": "peer_head",
        }
        for name, category in expected.items():
            self.assertEqual(classify_checkpoint_key(name, "emotion", self.peers), category)

    def test_unknown_head_fails(self):
        with self.assertRaises(ValueError):
            classify_checkpoint_key("score.heads.emoji.weight", "emotion", self.peers)

    def test_transplant_only_selected_category(self):
        donor = {name: value + 10 for name, value in self.state.items()}
        partition = partition_state(self.state, "emotion", self.peers)
        hybrid = transplant_categories(self.state, donor, partition, ["shared_substrate"])
        self.assertTrue(category_equal(hybrid, donor, partition, "shared_substrate"))
        for category in ("target_private", "peer_private", "target_head", "peer_head"):
            self.assertTrue(category_equal(hybrid, self.state, partition, category))

    def test_compatibility_and_change_count(self):
        other = {name: value.clone() for name, value in self.state.items()}
        other["model.layer.shared_lora.lora_A"] += 1
        validate_state_compatibility(self.state, other)
        partition = partition_state(self.state, "emotion", self.peers)
        self.assertEqual(category_changed_count(self.state, other, partition, "shared_substrate"), 1)
        del other["score.heads.hate.weight"]
        with self.assertRaises(ValueError):
            validate_state_compatibility(self.state, other)

    def test_seed_gate_passes(self):
        metrics = {
            "initial_training": 0.80,
            "overwrite_noop": 0.60,
            "initial_training_with_overwrite_shared": 0.62,
            "overwrite_with_initial_training_shared": 0.79,
            "overwrite_with_pfm_private": 0.77,
            "pfm_full": 0.77,
        }
        integrity = {
            "target_private_unchanged_initial_training_to_noop": True,
            "target_head_unchanged_initial_training_to_noop": True,
            "shared_changed_initial_training_to_noop": True,
            "pfm_non_target_state_matches_noop": True,
        }
        result = seed_diagnostics(metrics, integrity, 0.0)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["forward_shared_explained_fraction"], 0.9)
        self.assertAlmostEqual(result["reverse_shared_recovery_fraction"], 0.95)

    def test_seed_gate_rejects_head_drift(self):
        metrics = {
            "initial_training": 0.80,
            "overwrite_noop": 0.60,
            "initial_training_with_overwrite_shared": 0.62,
            "overwrite_with_initial_training_shared": 0.79,
            "overwrite_with_pfm_private": 0.77,
            "pfm_full": 0.77,
        }
        integrity = {
            "target_private_unchanged_initial_training_to_noop": True,
            "target_head_unchanged_initial_training_to_noop": False,
            "shared_changed_initial_training_to_noop": True,
            "pfm_non_target_state_matches_noop": True,
        }
        self.assertFalse(seed_diagnostics(metrics, integrity, 0.0)["passed"])

    def test_aggregate_requires_all_three(self):
        item = {
            "passed": True,
            "forward_shared_explained_fraction": 0.9,
            "reverse_shared_recovery_fraction": 0.9,
            "total_target_drop": 0.2,
            "pfm_recovery_over_noop": 0.15,
        }
        result = aggregate_seed_diagnostics({"42": item, "43": item, "44": item})
        self.assertTrue(result["passed"])
        with self.assertRaises(ValueError):
            aggregate_seed_diagnostics({"42": item, "43": item})


if __name__ == "__main__":
    unittest.main()
