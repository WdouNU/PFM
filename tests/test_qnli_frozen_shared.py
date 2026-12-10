import unittest

import torch
from torch import nn

from experiments.qnli_frozen_shared import (
    freeze_global_shared_substrate,
    function_drift,
    named_global_shared_substrate,
    snapshot_named,
    state_hash,
    temporarily_restore,
)
from tools.aggregate_qnli_frozen_shared import ARMS, seed_verdict


class FakeSharedLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.Parameter(torch.ones(2, 3))
        self.lora_B = nn.Parameter(torch.zeros(3, 2), requires_grad=False)


class FakeWrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_lora = FakeSharedLoRA()
        self.shared_B_experts = nn.Parameter(torch.ones(2, 3, 2))
        self.shared_B_logits = nn.Parameter(torch.ones(8, 2))
        self.mixing = nn.ParameterDict({"qnli": nn.Parameter(torch.eye(2))})
        self.task_lora = nn.ModuleDict({"qnli": FakeSharedLoRA()})


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = FakeWrapped()
        self.head = nn.Parameter(torch.ones(2))


def payload(arm, qnli, shared_hash, drift_values, recovery_values):
    is_frozen = arm.startswith("frozen_")
    is_private = arm.endswith("private_kd")
    points = {}
    for step, drift, recovery in zip((256, 512, 1024, 2048), drift_values, recovery_values):
        active_kl = max(0.0, drift - (recovery if is_private and not is_frozen else 0.0))
        points[str(step)] = {
            "active_accuracy": qnli,
            "private_knockout_accuracy": 0.50,
            "function_drift": {
                "active": {"mean_kl": active_kl, "margin_rmse": drift},
                "uncompensated": {
                    "mean_kl": drift,
                    "margin_rmse": 0.05 * drift if is_frozen else drift,
                },
            },
        }
    return {
        "status": "completed",
        "arm": arm,
        "reference_logits_sha256": "reference",
        "interference": points,
        "non_qnli_final": {"paper_average": 0.74},
        "maintenance": {"isolation_audit": {
            "optimizer_membership_exact": True,
            "forbidden_parameter_max_abs_delta": 0.0,
            "rte_probe_max_abs_logit_delta": 0.0,
            "selected_parameter_count": 1_048_576,
        }},
        "integrity": {
            "same_seed_parent": True,
            "source_run_dir": "same-parent",
            "main_stream_hash_match": True,
            "main_stream_hash": "same-stream",
            "peer_private_unchanged": True,
            "frozen_shared_tensor_count": 3 if is_frozen else 0,
            "shared_substrate_unchanged": is_frozen,
            "shared_substrate_hash_after": shared_hash,
            "qnli_private_changed": is_private and not is_frozen,
        },
    }


def passing_summaries():
    drift = [0.1, 0.2, 0.3, 0.4]
    recovery = [0.02, 0.04, 0.06, 0.08]
    return {
        "ordinary_noop": payload("ordinary_noop", 0.78, "ordinary", drift, recovery),
        "ordinary_private_kd": payload("ordinary_private_kd", 0.90, "ordinary", drift, recovery),
        "frozen_noop": payload("frozen_noop", 0.93, "frozen", drift, recovery),
        "frozen_private_kd": payload("frozen_private_kd", 0.93, "frozen", drift, recovery),
    }


class FrozenSharedProtocolTest(unittest.TestCase):
    def test_freeze_selector_is_global_shared_only(self):
        model = FakeModel()
        names = {name for name, _ in named_global_shared_substrate(model)}
        self.assertEqual(len(names), 3)
        frozen = freeze_global_shared_substrate(model)
        self.assertEqual(frozen, names)
        params = dict(model.named_parameters())
        self.assertTrue(all(not params[name].requires_grad for name in frozen))
        self.assertTrue(params["layer.mixing.qnli"].requires_grad)
        self.assertTrue(params["layer.task_lora.qnli.lora_A"].requires_grad)
        self.assertTrue(params["head"].requires_grad)

    def test_snapshot_restore_is_function_preserving(self):
        model = FakeModel()
        named = [("head", model.head)]
        snapshot = snapshot_named(named)
        before_hash = state_hash(named)
        with torch.no_grad():
            model.head.add_(2.0)
        changed_hash = state_hash(named)
        with temporarily_restore(model, snapshot):
            self.assertEqual(state_hash(named), before_hash)
        self.assertEqual(state_hash(named), changed_hash)

    def test_state_hash_supports_bfloat16(self):
        tensor = nn.Parameter(torch.ones(3, 4, dtype=torch.bfloat16))
        before = state_hash([("bf16", tensor)])
        with torch.no_grad():
            tensor[0, 0] = 2.0
        self.assertNotEqual(state_hash([("bf16", tensor)]), before)

    def test_function_drift_zero_for_identical_logits(self):
        logits = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
        metrics = function_drift(logits, logits.clone())
        self.assertAlmostEqual(metrics["margin_rmse"], 0.0)
        self.assertAlmostEqual(metrics["mean_kl"], 0.0, places=6)
        self.assertAlmostEqual(metrics["prediction_flip_fraction"], 0.0)

    def test_passing_causal_signature(self):
        verdict = seed_verdict(passing_summaries())
        self.assertTrue(verdict["passed"])
        self.assertTrue(all(verdict["gates"].values()))
        self.assertAlmostEqual(verdict["diagnostics"]["ordinary_gain"], 0.12)
        self.assertAlmostEqual(verdict["diagnostics"]["frozen_gain"], 0.0)

    def test_frozen_gain_blocks_claim(self):
        summaries = passing_summaries()
        for point in summaries["frozen_private_kd"]["interference"].values():
            point["active_accuracy"] = 0.96
        verdict = seed_verdict(summaries)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["gates"]["frozen_absolute_gain_at_most_0p01"])

    def test_pair_trajectory_mismatch_blocks_claim(self):
        summaries = passing_summaries()
        summaries["ordinary_private_kd"]["integrity"]["shared_substrate_hash_after"] = "different"
        verdict = seed_verdict(summaries)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["gates"]["integrity"])

    def test_ordinary_private_no_update_blocks_integrity(self):
        summaries = passing_summaries()
        summaries["ordinary_private_kd"]["integrity"]["qnli_private_changed"] = False
        verdict = seed_verdict(summaries)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["gates"]["integrity"])

    def test_frozen_private_no_update_is_valid_causal_collapse(self):
        summaries = passing_summaries()
        summaries["frozen_private_kd"]["integrity"]["qnli_private_changed"] = False
        verdict = seed_verdict(summaries)
        self.assertTrue(verdict["passed"])

    def test_all_required_arms_are_present(self):
        self.assertEqual(set(passing_summaries()), set(ARMS))


if __name__ == "__main__":
    unittest.main()
