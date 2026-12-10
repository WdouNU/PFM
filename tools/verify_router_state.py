"""Verify which shared-routing components change between two checkpoints."""

import argparse
import json
import math

import torch


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint.get("state_dict", checkpoint)


def flat_cat(tensors):
    return torch.cat([tensor.detach().to(torch.float64).reshape(-1) for tensor in tensors])


def delta_summary(before, after):
    before_flat = flat_cat(before)
    after_flat = flat_cat(after)
    delta = after_flat - before_flat
    denom = torch.linalg.vector_norm(before_flat).item()
    return {
        "elements": int(delta.numel()),
        "changed_elements": int(torch.count_nonzero(delta).item()),
        "max_abs_delta": float(delta.abs().max().item()),
        "mean_abs_delta": float(delta.abs().mean().item()),
        "l2_delta": float(torch.linalg.vector_norm(delta).item()),
        "relative_l2_delta": float(
            torch.linalg.vector_norm(delta).item() / denom if denom else math.nan
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--later-checkpoint", required=True)
    parser.add_argument("--target-index", required=True, type=int)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--target-task", default="qnli")
    args = parser.parse_args()

    before_state = load(args.initial_checkpoint)
    after_state = load(args.later_checkpoint)
    if before_state.keys() != after_state.keys():
        raise RuntimeError("checkpoint keys differ")

    router_keys = sorted(
        key
        for key in before_state
        if key.endswith(("shared_B_logits", "shared_lora_B_logits"))
    )
    expert_keys = sorted(
        key
        for key in before_state
        if key.endswith(("shared_B_experts", "shared_lora_B_experts"))
    )
    if len(router_keys) != len(expert_keys):
        raise RuntimeError("router/expert module counts differ")

    target_before = [before_state[key][args.target_index] for key in router_keys]
    target_after = [after_state[key][args.target_index] for key in router_keys]
    peer_before = [
        before_state[key][row]
        for key in router_keys
        for row in range(before_state[key].shape[0])
        if row != args.target_index
    ]
    peer_after = [
        after_state[key][row]
        for key in router_keys
        for row in range(after_state[key].shape[0])
        if row != args.target_index
    ]

    pi_before = [
        torch.softmax(tensor.to(torch.float64) / args.temperature, dim=-1)
        for tensor in target_before
    ]
    pi_after = [
        torch.softmax(tensor.to(torch.float64) / args.temperature, dim=-1)
        for tensor in target_after
    ]

    effective_before = []
    effective_after = []
    effective_expert_only = []
    effective_router_component = []
    for router_key, weights_before, weights_after in zip(
        router_keys, pi_before, pi_after
    ):
        if router_key.endswith("shared_lora_B_logits"):
            expert_key = router_key.replace(
                "shared_lora_B_logits", "shared_lora_B_experts"
            )
        else:
            expert_key = router_key.replace("shared_B_logits", "shared_B_experts")
        if expert_key not in before_state:
            raise RuntimeError(f"missing paired expert tensor for {router_key}")
        experts0 = before_state[expert_key].to(torch.float64)
        experts1 = after_state[expert_key].to(torch.float64)
        b0 = torch.einsum("e,eor->or", weights_before, experts0)
        b1 = torch.einsum("e,eor->or", weights_after, experts1)
        b_expert_only = torch.einsum("e,eor->or", weights_before, experts1)
        effective_before.append(b0)
        effective_after.append(b1)
        effective_expert_only.append(b_expert_only)
        effective_router_component.append(b1 - b_expert_only)

    total_effective_delta = flat_cat(effective_after) - flat_cat(effective_before)
    expert_component = flat_cat(effective_expert_only) - flat_cat(effective_before)
    router_component = flat_cat(effective_router_component)
    decomposition_error = total_effective_delta - expert_component - router_component

    target_name = args.target_task
    mixing_keys = sorted(
        key for key in before_state if key.endswith(f"mixing.{target_name}")
    )
    private_keys = sorted(
        key
        for key in before_state
        if (
            f".task_lora.{target_name}." in key
            or key.endswith(f".task_lora_A.{target_name}")
            or key.endswith(f".task_lora_B.{target_name}")
        )
    )
    head_keys = sorted(
        key
        for key in before_state
        if key in {
            f"score.heads.{target_name}.weight",
            f"score.heads.{target_name}.bias",
        }
    )

    target_router_ratios = []
    for tensor0, tensor1 in zip(target_before, target_after):
        flat0 = tensor0.to(torch.float64).reshape(-1)
        flat1 = tensor1.to(torch.float64).reshape(-1)
        nonzero = flat0 != 0
        target_router_ratios.extend((flat1[nonzero] / flat0[nonzero]).tolist())

    report = {
        "provenance": {
            "initial_checkpoint": args.initial_checkpoint,
            "later_checkpoint": args.later_checkpoint,
            "target_task": target_name,
            "target_index": args.target_index,
            "temperature": args.temperature,
        },
        "module_counts": {
            "routers": len(router_keys),
            "experts": len(expert_keys),
            "target_mixing_matrices": len(mixing_keys),
            "target_private_tensors": len(private_keys),
            "target_head_tensors": len(head_keys),
        },
        "target_router_logits": delta_summary(target_before, target_after),
        "target_router_probabilities": delta_summary(pi_before, pi_after),
        "peer_router_logits": delta_summary(peer_before, peer_after),
        "target_lambda": delta_summary(
            [before_state[key] for key in mixing_keys],
            [after_state[key] for key in mixing_keys],
        ),
        "target_private": delta_summary(
            [before_state[key] for key in private_keys],
            [after_state[key] for key in private_keys],
        ),
        "target_head": (
            delta_summary(
                [before_state[key] for key in head_keys],
                [after_state[key] for key in head_keys],
            )
            if head_keys
            else None
        ),
        "effective_shared_B": {
            "total_l2_delta": float(
                torch.linalg.vector_norm(total_effective_delta).item()
            ),
            "expert_component_l2": float(
                torch.linalg.vector_norm(expert_component).item()
            ),
            "router_component_l2": float(
                torch.linalg.vector_norm(router_component).item()
            ),
            "router_to_total_l2_ratio": float(
                torch.linalg.vector_norm(router_component).item()
                / torch.linalg.vector_norm(total_effective_delta).item()
            ),
            "expert_to_total_l2_ratio": float(
                torch.linalg.vector_norm(expert_component).item()
                / torch.linalg.vector_norm(total_effective_delta).item()
            ),
            "decomposition_max_abs_error": float(
                decomposition_error.abs().max().item()
            ),
        },
        "target_router_elementwise_ratio": {
            "min": float(min(target_router_ratios)),
            "max": float(max(target_router_ratios)),
            "mean": float(sum(target_router_ratios) / len(target_router_ratios)),
        },
    }

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
