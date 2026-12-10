import sys
import unittest
from unittest import mock

from experiments import qnli_pfm as validated
from experiments import qnli_equal_budget_timing as timing
from pfm import replay_accounting as fairness


class EqualBudgetTimingTest(unittest.TestCase):
    def setUp(self):
        self.original_points = dict(fairness.PFM_POINTS)
        timing.install_points()

    def tearDown(self):
        fairness.PFM_POINTS.clear()
        fairness.PFM_POINTS.update(self.original_points)

    def test_all_schedules_have_equal_total_budget(self):
        expected_events = {
            "timing_e1_u32": 1,
            "timing_e4_u8": 4,
            "timing_e8_u4": 8,
            "timing_e32_u1": 32,
        }
        for point, events in expected_events.items():
            budget = fairness.pfm_budget(point, 2048, 32)
            self.assertEqual(budget["events"], events)
            self.assertEqual(budget["maintenance_optimizer_steps"], 32)
            self.assertEqual(budget["replay_rows"], 1024)

    def test_same_parent_switch_is_explicit_and_default_preserving(self):
        self.assertTrue(validated.should_reproduce_initial_training("timing_e1_u32", False))
        self.assertFalse(validated.should_reproduce_initial_training("timing_e1_u32", True))
        self.assertFalse(validated.should_reproduce_initial_training("locked", False))

    def test_cli_rejects_non_private_arm(self):
        argv = [
            "runner",
            "--arm",
            "shared_kd",
            "--operating_point",
            "timing_e1_u32",
            "--load_acquired_parent_for_operating_point",
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(ValueError):
                timing.validate_cli()

    def test_cli_accepts_locked_timing_identity(self):
        argv = [
            "runner",
            "--arm",
            "private_kd",
            "--operating_point",
            "timing_e8_u4",
            "--load_acquired_parent_for_operating_point",
        ]
        with mock.patch.object(sys, "argv", argv):
            timing.validate_cli()


if __name__ == "__main__":
    unittest.main()
