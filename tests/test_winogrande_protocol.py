import torch

from pfm.winogrande_protocol import (
    SEEDS,
    derpp_token_loss,
    formal_gate,
    parameter_ratio,
    source_competence_gate,
    total_matched_uniform_rank_map,
)


def source_summary(post=0.80, initial=0.47, gate_a=0.88, gate_b=0.87):
    return {
        "initial": {"active_phrase_accuracy": initial},
        "post_initial_training": {"active_phrase_accuracy": post},
        "train_only_source_gate": {
            "gate_a": {"accuracy": gate_a, "rows": 128},
            "gate_b": {"accuracy": gate_b, "rows": 128},
        },
    }


def test_uniform_rank_map_matches_commonsense_budget():
    tasks = [str(index) for index in range(8)]
    ranks = total_matched_uniform_rank_map(tasks, 16_280_576, 1_048_576)
    assert set(ranks.values()) == {2}
    assert abs(parameter_ratio(ranks, 1_048_576, 16_280_576) - 1.0) < 0.05


def test_derpp_loss_uses_both_teacher_and_label():
    student = torch.tensor([[0.2, 0.8], [0.7, 0.3]], requires_grad=True)
    teacher = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    labels = torch.tensor([1, 0])
    full = derpp_token_loss(student, teacher, labels, temperature=2.0)
    kd = derpp_token_loss(student, teacher, labels, temperature=2.0, beta=0.0)
    label = derpp_token_loss(student, teacher, labels, temperature=2.0, alpha=0.0)
    torch.testing.assert_close(full, kd + label)
    full.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0


def test_formal_gate_passes_locked_contract():
    rows = {
        seed: {
            "noop_target": 0.70,
            "pfm_target": 0.76,
            "shuffled_target": 0.72,
            "derpp_target": 0.763,
            "pfm_peer": 0.74,
            "derpp_peer": 0.72,
            "pfm_structural_peer_no_harm": True,
        }
        for seed in SEEDS
    }
    result = formal_gate(rows)
    assert result["passed"]


def test_formal_gate_fails_one_seed_sign():
    rows = {
        seed: {
            "noop_target": 0.70,
            "pfm_target": 0.76,
            "shuffled_target": 0.72,
            "derpp_target": 0.763,
            "pfm_peer": 0.74,
            "derpp_peer": 0.72,
            "pfm_structural_peer_no_harm": True,
        }
        for seed in SEEDS
    }
    rows[44]["pfm_target"] = 0.69
    assert not formal_gate(rows)["passed"]


def test_source_competence_gate_passes_learned_parent():
    result = source_competence_gate(source_summary())
    assert result["passed"]
    assert result["status"] == "source_competence_passed"


def test_source_competence_gate_blocks_unlearned_parent():
    result = source_competence_gate(
        source_summary(post=0.476, initial=0.472, gate_a=0.50, gate_b=0.50)
    )
    assert not result["passed"]
    assert result["status"] == "initial_training_gate_blocked"
    assert not result["gates"]["post_initial_training_accuracy_at_least_0p65"]
    assert not result["gates"]["initial_training_gain_at_least_0p05"]
