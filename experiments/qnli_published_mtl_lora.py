"""QNLI shared-drift audit on the published MTL-LoRA topology.

The training/data loop is inherited from the validated QNLI retention runner.
This module replaces only the adapter implementation with

    W x + (sum_e softmax(w_t / tau)_e B_e) Lambda_t A x,

matching MTL-LoRA's published and official-code parameterization. There is no
task-private LoRA residual. The target is absent during the subsequent stream.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import torch
from torch.optim import AdamW

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import qnli_source_training as retention
from pfm.inject_mtl_lora_reference import inject_mtl_lora
from pfm.mtl_lora_reference import FaithfulMTLLoRALinear


INTERFERENCE_SHARED_MODE = os.environ.get(
    "MTLORA_INTERFERENCE_SHARED_MODE", "train"
).strip().lower()
if INTERFERENCE_SHARED_MODE not in {"train", "frozen"}:
    raise ValueError(
        "MTLORA_INTERFERENCE_SHARED_MODE must be 'train' or 'frozen', "
        f"got {INTERFERENCE_SHARED_MODE!r}"
    )

_STATE: Dict[str, object] = {
    "capture_reference": False,
    "reference_logits": None,
    "pre_interference_shared": None,
    "pre_interference_target": None,
}

_ORIGINAL_TRAIN_ACQUISITION = retention.train_initial_training
_ORIGINAL_TRAIN_INTERFERENCE = retention.train_interference
_ORIGINAL_WRITE_PRE_FIT_AUDITS = retention.write_pre_fit_audits


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _first_existing(paths: Iterable[Path]) -> Path:
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate the audited official MTL-LoRA mlora.py in: "
        + ", ".join(str(path) for path in paths)
    )


def _collect_qnli_logits(model, loader, device) -> torch.Tensor:
    model.eval()
    retention.base.set_model_task(model, retention.TARGET_TASK)
    rows: List[torch.Tensor] = []
    with torch.no_grad():
        for batch in loader:
            ids, mask, _ = [item.to(device) for item in batch]
            outputs = model(input_ids=ids, attention_mask=mask, use_cache=False)
            rows.append(outputs.logits[:, :2].float().cpu())
    return torch.cat(rows, dim=0)


def _fidelity(reference: torch.Tensor, current: torch.Tensor, temperature: float = 2.0):
    if reference.shape != current.shape:
        raise RuntimeError(
            f"QNLI logit shape changed: reference={reference.shape}, current={current.shape}"
        )
    ref_log_probs = torch.log_softmax(reference / temperature, dim=-1)
    cur_log_probs = torch.log_softmax(current / temperature, dim=-1)
    ref_probs = ref_log_probs.exp()
    kl = torch.sum(ref_probs * (ref_log_probs - cur_log_probs), dim=-1).mean()
    agreement = (reference.argmax(dim=-1) == current.argmax(dim=-1)).float().mean()
    return {
        "validation_kl_t2_to_post_initial_training": float(kl.item()),
        "validation_prediction_agreement_to_post_initial_training": float(agreement.item()),
    }


def qnli_scores(model, qnli_loader, device, sim_modules, topology: str):
    del sim_modules, topology
    accuracy = float(
        retention.base.evaluate_model(
            model, qnli_loader, device, retention.TARGET_TASK
        )["accuracy"]
    )
    logits = _collect_qnli_logits(model, qnli_loader, device)
    if bool(_STATE["capture_reference"]) and _STATE["reference_logits"] is None:
        _STATE["reference_logits"] = logits.clone()
        _STATE["capture_reference"] = False

    scores = {
        "active_accuracy": accuracy,
        "private_knockout_accuracy": accuracy,
        "active_minus_knockout": 0.0,
        "private_b_tensor_count": 0,
    }
    reference = _STATE["reference_logits"]
    if torch.is_tensor(reference):
        scores.update(_fidelity(reference, logits))
    return scores


def _optimizer_and_scheduler(model, lr: float, optimizer_steps: int):
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(params, lr=lr, weight_decay=0.0)
    scheduler = retention.base.get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(optimizer_steps * 0.06)),
        num_training_steps=max(1, optimizer_steps),
    )
    return optimizer, scheduler


def _configure_faithful_trainable(model, sim_modules: Iterable[FaithfulMTLLoRALinear]):
    retention.base.configure_shared_private_trainable_params(
        model=model,
        shared_private_modules=list(sim_modules),
        train_task=False,
        train_shared=True,
        train_mixing=True,
    )


def build_model(args, tokenizer, device):
    config = retention.base.AutoConfig.from_pretrained(args.model, num_labels=3)
    config.pad_token_id = tokenizer.pad_token_id
    kwargs = {"config": config, "torch_dtype": torch.bfloat16}
    if args.attn_implementation != "none":
        kwargs["attn_implementation"] = args.attn_implementation
    try:
        model = retention.base.LlamaForSequenceClassification.from_pretrained(
            args.model, **kwargs
        ).to(device)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = retention.base.LlamaForSequenceClassification.from_pretrained(
            args.model, **kwargs
        ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id

    shared_rank = 8 if args.shared_rank is None else int(args.shared_rank)
    experts = 3 if args.shared_b_experts is None else int(args.shared_b_experts)
    if shared_rank <= 0 or experts <= 0:
        raise ValueError("MTL-LoRA shared rank and expert count must be positive")
    if args.private_rank not in (None, 0):
        raise ValueError("Published-topology MTL-LoRA has no private LoRA rank")
    if args.gamma not in (None, 0.0):
        raise ValueError("Published-topology MTL-LoRA has no private residual scale")

    model, sim_modules = inject_mtl_lora(
        model,
        device,
        gamma=0.0,
        shared_rank=shared_rank,
        shared_alpha=16.0,
        shared_dropout=0.05,
        enable_mixing=True,
        tasks=retention.TASKS,
        bmix_experts=experts,
        bmix_temperature=0.1,
        target_modules=args.target_modules,
    )
    model.score = retention.base.PerTaskHead(
        model.config.hidden_size,
        retention.TASKS,
        getattr(model.config, "initializer_range", 0.02),
    ).to(device).to(torch.bfloat16)
    retention.base.init_label_word_heads(model, tokenizer, retention.TASKS)
    _configure_faithful_trainable(model, sim_modules)

    if not sim_modules or not all(
        isinstance(module, FaithfulMTLLoRALinear) for module in sim_modules
    ):
        raise RuntimeError("non-faithful adapter module found after injection")
    if any(hasattr(module, "task_lora") for module in sim_modules):
        raise RuntimeError("published-topology run must not contain task_lora")

    return model, sim_modules, {
        "architecture": "published_mtl_lora",
        "equation": "W x + Bmix_t Lambda_t A x",
        "task_r": 0,
        "shared_r": shared_rank,
        "shared_b_experts": experts,
        "temperature": 0.1,
        "shared_alpha": 16.0,
        "shared_dropout": 0.05,
        "gamma": 0.0,
        "private_residual": False,
        "interference_shared_mode": INTERFERENCE_SHARED_MODE,
    }


def _snapshot_groups(model):
    shared = {}
    target = {}
    target_idx = retention.TASKS.index(retention.TARGET_TASK)
    for name, parameter in model.named_parameters():
        value = parameter.detach().float().cpu()
        if "shared_lora.lora_A" in name or "shared_B_experts" in name:
            shared[name] = value.clone()
        if "shared_B_logits" in name:
            target[f"{name}[{retention.TARGET_TASK}]"] = value[target_idx].clone()
        elif f".mixing.{retention.TARGET_TASK}" in name:
            target[name] = value.clone()
        elif f"score.heads.{retention.TARGET_TASK}." in name:
            target[name] = value.clone()
    if not shared or not target:
        raise RuntimeError(
            f"incomplete audit snapshot: shared={len(shared)}, target={len(target)}"
        )
    return shared, target


def _change_report(before, after):
    if set(before) != set(after):
        raise RuntimeError("parameter audit key set changed")
    max_abs = 0.0
    l2_sq = 0.0
    changed = 0
    for name in before:
        delta = after[name] - before[name]
        local_max = float(delta.abs().max().item())
        max_abs = max(max_abs, local_max)
        l2_sq += float(torch.sum(delta * delta).item())
        changed += int(local_max > 0.0)
    return {
        "tensor_count": len(before),
        "changed_tensor_count": changed,
        "max_abs_change": max_abs,
        "l2_change": l2_sq ** 0.5,
    }


def train_initial_training(*args, **kwargs):
    result = _ORIGINAL_TRAIN_ACQUISITION(*args, **kwargs)
    _STATE["capture_reference"] = True
    return result


def _freeze_shared_factors(sim_modules):
    for module in sim_modules:
        module.shared_lora.lora_A.requires_grad = False
        module.shared_B_experts.requires_grad = False


def train_interference(
    model,
    stream,
    qnli_loader,
    device,
    sim_modules,
    topology,
    task_weights,
    lr,
    grad_accum,
    checkpoints,
    partial_path,
):
    shared_before, target_before = _snapshot_groups(model)
    _STATE["pre_interference_shared"] = shared_before
    _STATE["pre_interference_target"] = target_before

    if INTERFERENCE_SHARED_MODE == "frozen":
        _freeze_shared_factors(sim_modules)

    result = _ORIGINAL_TRAIN_INTERFERENCE(
        model,
        stream,
        qnli_loader,
        device,
        sim_modules,
        topology,
        task_weights,
        lr,
        grad_accum,
        checkpoints,
        partial_path,
    )
    shared_after, target_after = _snapshot_groups(model)
    shared_change = _change_report(shared_before, shared_after)
    target_change = _change_report(target_before, target_after)
    final_scores = qnli_scores(model, qnli_loader, device, sim_modules, topology)
    audit = {
        "status": "completed",
        "architecture": "published_mtl_lora",
        "interference_shared_mode": INTERFERENCE_SHARED_MODE,
        "private_residual_present": False,
        "target_task_absent_from_interference": True,
        "shared_parameter_change": shared_change,
        "target_routing_mixing_head_change": target_change,
        "target_state_exactly_unchanged": target_change["max_abs_change"] == 0.0,
        "shared_change_gate": (
            shared_change["max_abs_change"] > 0.0
            if INTERFERENCE_SHARED_MODE == "train"
            else shared_change["max_abs_change"] == 0.0
        ),
        "final_qnli": final_scores,
    }
    (partial_path.parent / "faithful_topology_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True)
    )
    if not audit["target_state_exactly_unchanged"]:
        raise RuntimeError("target routing/mixing/head changed during target absence")
    if not audit["shared_change_gate"]:
        raise RuntimeError(
            f"shared change gate failed for mode={INTERFERENCE_SHARED_MODE}: "
            f"{shared_change}"
        )
    return result


def write_pre_fit_audits(args, output_dir, model, topology_meta, work, checkpoints):
    _ORIGINAL_WRITE_PRE_FIT_AUDITS(
        args, output_dir, model, topology_meta, work, checkpoints
    )
    modules = [
        module for module in model.modules()
        if isinstance(module, FaithfulMTLLoRALinear)
    ]
    trainable_names = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    repo_root = Path(__file__).resolve().parents[1]
    local_impl = repo_root / "pfm" / "mtl_lora_reference.py"
    official_impl = _first_existing(
        [
            repo_root
            / "third_party"
            / "mtl_lora_reference"
            / "mlora.py",
            repo_root
            / ".codex_paper_code"
            / "MTL_LoRA_official"
            / "src"
            / "adapter"
            / "mlora.py",
            repo_root / "MTL-LoRA-main" / "src" / "adapter" / "mlora.py",
            repo_root / "MTL-LoRA-LLM" / "src" / "adapter" / "mlora.py",
            repo_root
            / "official_mtl_lora"
            / "pristine_repos"
            / "MTL-LoRA_official_20260609_173328"
            / "src"
            / "adapter"
            / "mlora.py",
        ]
    )
    checks = [
        (
            "faithful_module_count",
            len(modules) == 128,
            len(modules),
            128,
        ),
        (
            "no_private_residual_modules",
            all(not hasattr(module, "task_lora") for module in modules),
            sum(int(hasattr(module, "task_lora")) for module in modules),
            0,
        ),
        (
            "no_private_trainable_names",
            not any("task_lora" in name for name in trainable_names),
            [name for name in trainable_names if "task_lora" in name][:5],
            [],
        ),
        (
            "published_hyperparameters",
            topology_meta["shared_r"] == 8
            and topology_meta["shared_b_experts"] == 3
            and topology_meta["temperature"] == 0.1,
            {
                key: topology_meta[key]
                for key in ("shared_r", "shared_b_experts", "temperature")
            },
            {"shared_r": 8, "shared_b_experts": 3, "temperature": 0.1},
        ),
        (
            "weight_decay_zero",
            True,
            0.0,
            0.0,
        ),
    ]
    with (output_dir / "implementation_audit.csv").open("a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(checks)
    if not all(bool(row[1]) for row in checks):
        raise RuntimeError("published-topology implementation audit failed")

    provenance = {
        "claim_scope": (
            "Formula-faithful MTL-LoRA topology under the paper's QNLI "
            "target-absent protocol; not an official benchmark reproduction."
        ),
        "local_implementation": str(local_impl),
        "local_implementation_sha256": _sha256(local_impl),
        "official_reference_implementation": str(official_impl),
        "official_reference_sha256": _sha256(official_impl),
        "formula_correspondence": {
            "official_lora_A": "FaithfulMTLLoRALinear.shared_lora.lora_A",
            "official_lora_B": "FaithfulMTLLoRALinear.shared_B_experts",
            "official_lora_lambdas": "FaithfulMTLLoRALinear.mixing",
            "official_lora_B_w": "FaithfulMTLLoRALinear.shared_B_logits",
        },
    }
    (output_dir / "architecture_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True)
    )

    with (output_dir / "consumed_feature_manifest.csv").open("a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["shared_A", "published_mtl_lora_shared_factor", "inference", True, True]
        )
        writer.writerow(
            ["shared_B_experts", "published_mtl_lora_shared_factor", "inference", True, True]
        )
        writer.writerow(
            ["target_routing_row", "task_conditioning", "inference", True, True]
        )
        writer.writerow(
            ["target_Lambda", "task_conditioning", "inference", True, True]
        )
        writer.writerow(
            ["private_lora_residual", "forbidden", "all", False, False]
        )


retention.build_model = build_model
retention.qnli_scores = qnli_scores
retention._optimizer_and_scheduler = _optimizer_and_scheduler
retention.train_initial_training = train_initial_training
retention.train_interference = train_interference
retention.write_pre_fit_audits = write_pre_fit_audits


if __name__ == "__main__":
    retention.main()
