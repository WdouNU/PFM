import unittest

import torch
import torch.nn as nn

from experiments import qnli_locality_controls as target


class _LoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Parameter(torch.ones(2, 2))
        self.lora_B = nn.Parameter(torch.ones(2, 2))


class _ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.task_lora = nn.ModuleDict({
            "qnli": _LoRA(),
            "rte": _LoRA(),
        })
        self.shared_lora = _LoRA()


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = _ToyLayer()
        self.frozen_backbone = nn.Parameter(
            torch.ones(2, 2), requires_grad=False
        )


class WritableScopeTest(unittest.TestCase):
    def test_all_peft_selects_every_trainable_tensor(self):
        model = _ToyModel()
        expected = {
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        for arm in ("all_peft_kd", "all_peft_kd_ce"):
            selected = dict(target.named_for_arm(model, arm))
            self.assertEqual(set(selected), expected)
            self.assertNotIn("frozen_backbone", selected)

    def test_private_reference_selector_is_unchanged(self):
        model = _ToyModel()
        for arm in ("private_kd", "private_kd_ce"):
            selected = {
                name for name, _ in target.named_for_arm(model, arm)
            }
            self.assertEqual(
                selected,
                {
                    "layer.task_lora.qnli.lora_A",
                    "layer.task_lora.qnli.lora_B",
                },
            )

    def test_kd_ce_scopes_use_post_step_kd_ce(self):
        self.assertIn("all_peft_kd_ce", target.POST_STEP_KD_CE_ARMS)
        self.assertNotIn(
            "all_peft_kd_ce", target.PEER_EXACT_MAINTENANCE_ARMS
        )

    def test_kd_scopes_use_post_step_kd(self):
        self.assertEqual(
            target.POST_STEP_KD_ARMS,
            ("private_kd", "all_peft_kd"),
        )
        self.assertNotIn(
            "all_peft_kd", target.PEER_EXACT_MAINTENANCE_ARMS
        )

    def test_objective_mapping_is_explicit(self):
        for arm in target.POST_STEP_KD_ARMS:
            self.assertEqual(
                target.maintenance_objective_for_arm(arm), "private_kd"
            )
        for arm in target.POST_STEP_KD_CE_ARMS:
            self.assertEqual(
                target.maintenance_objective_for_arm(arm), "private_kd_ce"
            )


if __name__ == "__main__":
    unittest.main()
