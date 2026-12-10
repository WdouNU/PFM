import unittest

import numpy as np

from tools.prediction_fidelity_metrics import (
    confusion_matrix,
    fidelity_metrics,
    paired_bootstrap_delta,
    row_kl,
    softmax,
    stratified_holdout_indices,
)


class FunctionFidelityMetricsTest(unittest.TestCase):
    def test_identical_logits_have_exact_fidelity(self):
        logits = np.array([[2.0, -1.0], [-2.0, 3.0]])
        labels = np.array([0, 1])
        metrics, rows = fidelity_metrics("irony", labels, logits, logits.copy())
        self.assertAlmostEqual(metrics["initial_training_to_arm_kl_t2"], 0.0)
        self.assertEqual(metrics["prediction_agreement"], 1.0)
        self.assertAlmostEqual(metrics["centered_logit_correlation"], 1.0)
        np.testing.assert_allclose(rows["kl_t1"], np.zeros(2), atol=1e-12)

    def test_additive_logit_shift_is_function_invariant(self):
        reference = np.array([[2.0, -1.0], [-2.0, 3.0]])
        shifted = reference + np.array([[100.0], [-50.0]])
        np.testing.assert_allclose(softmax(reference), softmax(shifted), atol=1e-12)
        np.testing.assert_allclose(row_kl(reference, shifted, 2.0), np.zeros(2), atol=1e-12)

    def test_confusion_and_positive_rate(self):
        labels = np.array([0, 0, 1, 1])
        initial_training = np.array([[2, 0], [2, 0], [0, 2], [0, 2]], dtype=float)
        candidate = np.array([[2, 0], [0, 2], [0, 2], [2, 0]], dtype=float)
        metrics, _ = fidelity_metrics("irony", labels, initial_training, candidate)
        self.assertEqual(confusion_matrix(labels, np.array([0, 1, 1, 0]), 2), [[1, 1], [1, 1]])
        self.assertEqual(metrics["predicted_positive_rate"], 0.5)

    def test_paired_bootstrap_is_deterministic(self):
        first = np.ones(32)
        second = np.zeros(32)
        one = paired_bootstrap_delta(first, second, replicates=1000, seed=17)
        two = paired_bootstrap_delta(first, second, replicates=1000, seed=17)
        self.assertEqual(one, two)
        self.assertEqual(one["point"], 1.0)
        self.assertEqual(one["ci95_low"], 1.0)

    def test_stratified_holdout_is_deterministic_and_exclusive(self):
        labels = np.asarray([0] * 60 + [1] * 30 + [2] * 10)
        excluded = {0, 1, 61, 91}
        first = stratified_holdout_indices(
            labels, excluded=excluded, count=20, seed=13
        )
        second = stratified_holdout_indices(
            labels, excluded=excluded, count=20, seed=13
        )
        np.testing.assert_array_equal(first, second)
        self.assertTrue(set(first.tolist()).isdisjoint(excluded))
        self.assertEqual(len(first), 20)
        self.assertEqual(np.bincount(labels[first], minlength=3).tolist(), [12, 6, 2])


if __name__ == "__main__":
    unittest.main()
