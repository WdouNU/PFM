import unittest

import numpy as np

from pfm.drift_census import (
    build_peer_mixture_plan,
    decontaminate_train_against_validation,
    function_fidelity_summary,
    numpy_compatible_seed,
    paired_metric_delta,
    resolve_source_data_seed,
    source_competence,
    stratified_cap_indices,
    summarize_census_cell,
    summarize_prevalence,
)
from pfm.tweeteval_protocol import ALL_TASKS, TASKS


class PFMDriftCensusTest(unittest.TestCase):
    def setUp(self) -> None:
        self.row_ids = {
            task: [f"{task}:{index}" for index in range(40 + 10 * offset)]
            for offset, task in enumerate(TASKS)
        }

    def test_numpy_seed_is_uint32_and_deterministic(self) -> None:
        first = numpy_compatible_seed(42, "hate", "uniform", "paired_arm_rng")
        second = numpy_compatible_seed(42, "hate", "uniform", "paired_arm_rng")
        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0)
        self.assertLess(first, 2**32)

    def test_comparison_inherits_each_source_data_seed(self) -> None:
        self.assertEqual(resolve_source_data_seed({"data_seed": 42}, None), 42)
        self.assertEqual(resolve_source_data_seed({"data_seed": 43}, None), 43)
        with self.assertRaises(ValueError):
            resolve_source_data_seed({"data_seed": 43}, 42)

    def test_peer_plans_are_exact_deterministic_and_target_excluded(self) -> None:
        first, manifest = build_peer_mixture_plan(
            self.row_ids,
            100,
            4,
            42,
            target_task="emotion",
            mixture="proportional",
            order_id=42,
        )
        second, repeated = build_peer_mixture_plan(
            self.row_ids,
            100,
            4,
            42,
            target_task="emotion",
            mixture="proportional",
            order_id=42,
        )
        self.assertEqual(first, second)
        self.assertEqual(manifest, repeated)
        self.assertEqual(len(first), 100)
        self.assertTrue(manifest["target_absent"])
        self.assertTrue(manifest["all_peers_present"])
        self.assertNotIn("emotion", {entry["task"] for entry in first})

    def test_mixture_and_order_are_independently_visible(self) -> None:
        _, proportional = build_peer_mixture_plan(
            self.row_ids, 100, 4, 42,
            target_task="irony", mixture="proportional", order_id=42,
        )
        _, uniform = build_peer_mixture_plan(
            self.row_ids, 100, 4, 42,
            target_task="irony", mixture="uniform", order_id=42,
        )
        _, fresh_order = build_peer_mixture_plan(
            self.row_ids, 100, 4, 42,
            target_task="irony", mixture="uniform", order_id=43,
        )
        self.assertNotEqual(
            proportional["task_draw_counts"], uniform["task_draw_counts"]
        )
        self.assertNotEqual(
            uniform["task_sequence_sha256"], fresh_order["task_sequence_sha256"]
        )

    def test_explicit_seven_task_universe_supports_emoji_target(self) -> None:
        rows = {
            task: [f"{task}:{index}" for index in range(40)]
            for task in ALL_TASKS
        }
        plan, manifest = build_peer_mixture_plan(
            rows,
            120,
            4,
            42,
            target_task="emoji",
            mixture="uniform",
            order_id=42,
            task_universe=ALL_TASKS,
        )
        self.assertNotIn("emoji", {entry["task"] for entry in plan})
        self.assertEqual(set(manifest["peer_tasks"]), set(TASKS))

    def test_stratified_cap_preserves_classes_and_allowed_rows(self) -> None:
        labels = [index % 4 for index in range(200)]
        allowed = list(range(20, 180))
        selected = stratified_cap_indices(labels, allowed, 64, 42)
        self.assertEqual(len(selected), 64)
        self.assertTrue(set(selected) <= set(allowed))
        self.assertEqual({labels[index] for index in selected}, {0, 1, 2, 3})

    def test_decontamination_is_task_complete_and_keeps_validation(self) -> None:
        data, audit = {}, {"tasks": {}}
        for task in TASKS:
            train_rows = [
                {
                    "task": task, "subtask": task, "split": "train",
                    "local_index": index, "text": f"train {index}",
                    "label": index % 2, "normalized_hash": f"{task}:h{index}",
                    "row_id": f"{task}:train:{index}",
                }
                for index in range(4)
            ]
            validation_rows = [
                {
                    "task": task, "subtask": task, "split": "val",
                    "local_index": 0, "text": "validation", "label": 0,
                    "normalized_hash": f"{task}:h0", "row_id": f"{task}:val:0",
                }
            ]
            data[task] = {
                "train": self._payload(task, "train", train_rows),
                "val": self._payload(task, "val", validation_rows),
            }
            audit["tasks"][task] = {
                "cross_split_normalized_overlap": {"train_val": 1}
            }
        clean, manifest = decontaminate_train_against_validation(data, audit)
        self.assertEqual(set(clean), set(TASKS))
        self.assertFalse(manifest["test_opened"])
        for task in TASKS:
            self.assertEqual(len(clean[task]["train"]["rows"]), 3)
            self.assertEqual(len(clean[task]["val"]["rows"]), 1)
            self.assertEqual(
                manifest["tasks"][task]["post_filter_train_validation_overlap"], 0
            )

    @staticmethod
    def _payload(task, split, rows):
        return {
            "task": task,
            "split": split,
            "rows": rows,
            "texts": [row["text"] for row in rows],
            "labels": [row["label"] for row in rows],
            "row_ids": [row["row_id"] for row in rows],
            "normalized_hashes": [row["normalized_hash"] for row in rows],
            "row_manifest_sha256": "fixture",
        }

    def test_source_competence_is_a_stratum_not_an_exclusion(self) -> None:
        initial = {
            fold: {"official_metric": 0.40, "nll": 1.0}
            for fold in ("gate_a", "gate_b")
        }
        post = {
            fold: {"official_metric": 0.60, "nll": 0.8}
            for fold in ("gate_a", "gate_b")
        }
        result = source_competence(initial, post)
        self.assertTrue(result["passed"])
        self.assertEqual(
            result["contract"]["exclusion_policy"],
            "never_exclude_from_unconditional_denominator",
        )

    def test_function_fidelity_is_shift_invariant_and_detects_flips(self) -> None:
        reference = np.array([[4.0, 1.0], [0.5, 3.5]], dtype=np.float64)
        shifted = reference + np.array([[10.0], [-7.0]])
        exact = function_fidelity_summary(reference, shifted)
        self.assertAlmostEqual(exact["initial_training_to_candidate_kl"], 0.0)
        self.assertEqual(exact["prediction_agreement"], 1.0)
        self.assertAlmostEqual(exact["centered_logit_correlation"], 1.0)

        flipped = reference[:, ::-1]
        changed = function_fidelity_summary(reference, flipped)
        self.assertGreater(changed["initial_training_to_candidate_kl"], 0.0)
        self.assertEqual(changed["prediction_agreement"], 0.0)

    def test_paired_bootstrap_uses_official_metric_rows(self) -> None:
        labels = np.array([0, 1, 2, 3] * 20)
        good = np.eye(4)[labels] * 4.0
        bad = np.zeros_like(good)
        result = paired_metric_delta(
            labels, good, bad, "emotion", seed=42, draws=200
        )
        self.assertGreater(result["delta"], 0.0)
        self.assertEqual(result["draws"], 200)

    def test_cell_gate_separates_descriptive_and_confirmed_harm(self) -> None:
        result = summarize_census_cell(
            source_competent=True,
            post_initial_training=0.80,
            noop_endpoint=0.70,
            pfm_endpoint=0.77,
            noop_checkpoint_metrics={"1024": 0.75, "2048": 0.70},
            drift_ci_low=0.04,
            peer_delta_mean=0.0,
        )
        self.assertTrue(result["descriptive_harm"])
        self.assertTrue(result["confirmed_persistent_harm"])
        self.assertAlmostEqual(result["recovery_fraction"], 0.7)

    def test_prevalence_keeps_weak_sources_in_denominator(self) -> None:
        cells = []
        for target in TASKS:
            for seed in (42, 43, 44):
                for mixture in ("proportional", "uniform"):
                    cells.append({
                        "target": target,
                        "seed": seed,
                        "mixture": mixture,
                        "source_competent": target != "stance",
                        "descriptive_harm": target == "emotion",
                        "confirmed_persistent_harm": target == "emotion",
                    })
        summary = summarize_prevalence(cells)
        self.assertEqual(summary["unconditional"]["denominator"], 36)
        self.assertEqual(summary["source_competent"]["denominator"], 30)
        self.assertEqual(summary["unconditional"]["descriptive_harm_count"], 6)


if __name__ == "__main__":
    unittest.main()
