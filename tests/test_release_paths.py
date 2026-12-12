"""Offline checks of the packaged interfaces, not a GPU score reproduction."""
import ast
import inspect
import json
from pathlib import Path

import loralib
import pytest
import torch

from experiments import qnli_pfm, qnli_training_core, winogrande_pfm
from pfm.commonsense_split import VALID_OUTPUTS
from pfm.replay_accounting import ROW_MATCHED_PAIRS
from pfm.shared_private_lora import SharedPrivateLoRALinear
from tools.build_commonsense_streams import TASKS, build_plan
from tools.aggregate_winogrande_seed45_confirmation import SEEDS

ROOT = Path(__file__).resolve().parents[1]


def test_training_keyword_interfaces():
    fn = qnli_training_core.configure_shared_private_trainable_params
    for module in ("qnli_source_training", "qnli_published_mtl_lora", "tweeteval_emotion_pfm"):
        tree = ast.parse((ROOT / "experiments" / (module + ".py")).read_text())
        calls = [x for x in ast.walk(tree) if isinstance(x, ast.Call)
                 and getattr(x.func, "attr", None) == fn.__name__]
        assert calls
        for x in calls:
            inspect.signature(fn).bind(*x.args, **{k.arg: k.value for k in x.keywords})


def test_routing_profiles_and_contracts():
    layer = SharedPrivateLoRALinear(
        loralib.Linear(4, 4, r=1), "cpu", gamma=0.75, shared_rank=4,
        tasks=qnli_pfm.retention.TASKS, enable_mixing=True, bmix_experts=2,
    )
    qnli_training_core.configure_shared_private_trainable_params(layer, [layer])
    layer.eval()
    layer.current_task = "rte"
    with torch.no_grad():
        for name in ("lora_A", "lora_B"):
            getattr(layer.task_lora["rte"], name).fill_(1.0)
        x = torch.ones(1, 4)
        qnli_pfm.apply_and_audit_task_residual_routing([layer], "target_only")
        assert layer.task_residual_enabled_tasks == {"qnli"}
        inactive = layer(x)
        qnli_pfm.apply_and_audit_task_residual_routing([layer], "all_tasks")
        assert not torch.equal(inactive, layer(x))
    root = ROOT / "protocols/qnli_replay_comparison"
    qnli_pfm.validate_routing_correction_contract(root / "protocol.json", "all_tasks")
    methods = json.loads((root / "method.json").read_text())["families"]
    for pfm, derpp, _ in ROW_MATCHED_PAIRS:
        assert pfm in methods["pfm"] and derpp in methods["derpp"]


def test_probe_scope():
    for arm in qnli_pfm.ARMS:
        qnli_pfm.check_peer_delta(arm, 0.0)
        with pytest.raises(ValueError):
            qnli_pfm.check_peer_delta(arm, float("nan"))
        if arm in {"shared_kd", "shared_label", "matched_shared_kd"}:
            qnli_pfm.check_peer_delta(arm, 0.25)
        else:
            with pytest.raises(RuntimeError):
                qnli_pfm.check_peer_delta(arm, 0.25)


def test_wino_split_and_seed_profiles():
    rows = [{"task_id": task_id, "output": label}
            for task_id, task in enumerate(TASKS)
            for label in sorted(VALID_OUTPUTS[task])
            for _ in range(1500 if task == "winogrande" else 12)]
    def make(seed):
        plan = build_plan(rows, "winogrande", seed, 42, 4, 2048, 2048, 256)
        return winogrande_pfm.normalize_action_plan(plan, "winogrande")
    assert SEEDS == (42, 43, 45)
    p = make(42)
    assert p["target_split_manifest"]["counts"] == {
        "acquisition_fit": 2100, "gate_a": 300, "gate_b": 300, "maintenance": 300,
    }
    assert all(len(x) == 128 for x in p["gate_probes"].values())
    assert len(set(p["anchor_indices"])) == 256
    for seed in (43, 44, 45):
        other = make(seed)
        for name in ("anchor_indices", "gate_probes", "initial_training_batches", "interference_batches"):
            assert p[name] == other[name]
    p["anchor_indices"][0] = p["gate_probes"]["gate_a"][0]
    with pytest.raises(ValueError, match="outside reserved"):
        winogrande_pfm.normalize_action_plan(p, "winogrande")
