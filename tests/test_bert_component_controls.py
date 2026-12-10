import json
from pathlib import Path

import torch
from torch import nn

from experiments.bert_component_controls import (
    is_pfm_arm,
    peer_only_parameters,
    role_names,
    state_hashes,
    topology_audit,
    transplant_state,
)
from pfm.bert_replication import TASKS, inject_encoder_adapters
from tools.aggregate_bert_replication import aggregate


class TinyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(8, 8)
        self.key = nn.Linear(8, 8)
        self.value = nn.Linear(8, 8)
        self.output = nn.Linear(8, 8)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = TinyAttention()
        self.heads = nn.ModuleDict({task: nn.Linear(8, index + 2) for index, task in enumerate(TASKS)})
        self.current_task = TASKS[0]


def make_model():
    model = TinyModel()
    inject_encoder_adapters(model, TASKS, ("query", "key", "value", "output"), dropout=0.0)
    return model


def test_simple_parent_has_no_experts_or_mixing():
    audit = topology_audit(make_model())
    assert audit["has_single_shared_lora"]
    assert audit["has_hard_routed_private_lora"]
    assert not audit["has_expert_bank"]
    assert not audit["has_lambda_mixing"]


def test_pfm_arm_dispatch_is_exact():
    assert is_pfm_arm("normal_pfm_kd")
    assert is_pfm_arm("frozen_pfm_kd")
    assert not is_pfm_arm("normal_noop")
    assert not is_pfm_arm("frozen_noop")


def test_frozen_peer_selection_keeps_peer_private_and_head_only():
    selected = {name for name, _ in peer_only_parameters(make_model(), "yelp")}
    assert any("private_A.yelp" in name for name in selected)
    assert any("heads.yelp." in name for name in selected)
    assert not any(name.endswith(("shared_A", "shared_B")) for name in selected)
    assert not any("private_A.agnews" in name or "heads.agnews." in name for name in selected)


def test_transplants_change_only_selected_role():
    state = {name: value.detach().clone() for name, value in make_model().state_dict().items() if any(marker in name for marker in ("shared_A", "shared_B", "private_A.", "private_B.", "heads."))}
    roles = role_names(state)
    donor = {name: value.detach().clone() for name, value in state.items()}
    donor[roles["shared"][0]].add_(1.0)
    result = transplant_state(state, donor, roles["shared"])
    assert state_hashes(result, roles["shared"]) == state_hashes(donor, roles["shared"])
    assert state_hashes(result, roles["target_private"]) == state_hashes(state, roles["target_private"])
    assert state_hashes(result, roles["target_head"]) == state_hashes(state, roles["target_head"])


def arm_summary(target, shared_hash="shared"):
    return {
        "status": "arm_complete",
        "target_endpoint_accuracy": target,
        "shared_endpoint_hash": {"x": shared_hash},
        "shared_parent_hash": {"x": "parent"},
    }


def old_arm_summary(target, shared_hash="shared"):
    return {
        "status": "arm_complete",
        "endpoint": {"agnews": {"accuracy": target}},
        "shared_endpoint_hash": {"x": shared_hash},
    }


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def passing_transplant():
    return {
        "status": "transplant_complete",
        "shared_only_drop_fraction": 1.0,
        "reverse_shared_restore_fraction": 1.0,
        "max_logit_errors": {
            "forward_vs_noop": 0.0,
            "reverse_vs_acquisition": 0.0,
            "private_repair_vs_pfm": 0.0,
        },
    }


def populate_seed(batch: Path, source: Path, seed: int):
    acq_root = source if seed in (42, 43) else batch
    write_json(acq_root / f"seed{seed}" / "acquisition_summary.json", {"status": "acquisition_passed", "gate": {"fit": True, "cal": True}})
    if seed == 42:
        normal_noop, normal_pfm = 0.7890625, 0.8544921875
    elif seed == 43:
        normal_noop, normal_pfm = 0.7197265625, 0.8564453125
    else:
        normal_noop, normal_pfm = 0.72, 0.84
    if seed in (42, 43):
        write_json(source / f"seed{seed}" / "arms" / "seq_simlora" / "summary.json", old_arm_summary(normal_noop))
        write_json(source / f"seed{seed}" / "arms" / "pmt_kd" / "summary.json", old_arm_summary(normal_pfm))
    else:
        write_json(batch / f"seed{seed}" / "arms" / "normal_noop" / "summary.json", arm_summary(normal_noop))
        write_json(batch / f"seed{seed}" / "arms" / "normal_pfm_kd" / "summary.json", arm_summary(normal_pfm))
    frozen_noop = arm_summary(0.91, "parent")
    frozen_pfm = arm_summary(0.912, "parent")
    write_json(batch / f"seed{seed}" / "arms" / "frozen_noop" / "summary.json", frozen_noop)
    write_json(batch / f"seed{seed}" / "arms" / "frozen_pfm_kd" / "summary.json", frozen_pfm)
    write_json(batch / f"seed{seed}" / "transplant" / "summary.json", passing_transplant())


def test_aggregate_passes_locked_three_seed_gate(tmp_path: Path):
    batch = tmp_path / "batch"
    source = tmp_path / "source"
    for seed in (42, 43, 44):
        populate_seed(batch, source, seed)
    result = aggregate(batch, source)
    assert result["status"] == "complete"
    assert result["passed"] is True
    assert result["decision"] == "second_topology_causal_replication_supported"


def test_aggregate_blocks_source_incompetence(tmp_path: Path):
    batch = tmp_path / "batch"
    source = tmp_path / "source"
    for seed in (42, 43):
        populate_seed(batch, source, seed)
    write_json(batch / "seed44" / "acquisition_summary.json", {"status": "acquisition_failed", "gate": {"fit": False}})
    result = aggregate(batch, source)
    assert result["passed"] is False
    assert result["decision"] == "blocked_source_competence"


def test_contract_is_locked():
    root = Path(__file__).resolve().parents[1] / "docs" / "pfm_mtl5_second_parent_causal"
    method = json.loads((root / "method_contract.json").read_text())
    assert method["status"] == "method_locked"
    assert method["parent_topology"].startswith("frozen W0")
    assert method["seeds"] == [42, 43, 44]


def test_public_cli_arm_names():
    from experiments.bert_component_controls import ARMS
    assert ARMS == ('normal_noop', 'normal_pfm_kd', 'frozen_noop', 'frozen_pfm_kd')
