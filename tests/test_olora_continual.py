import torch
import torch.nn as nn
import pytest

from pfm.olora_continual import (
    OLoRALinear,
    commit_olora_stage,
    configure_olora_stage_trainable,
    inject_olora,
    olora_orthogonality_loss,
    olora_parameter_accounting,
    tensor_sha256,
)


def _layer(rank=2):
    torch.manual_seed(7)
    return OLoRALinear(nn.Linear(5, 4, bias=False), stage_rank=rank, dropout=0.0)


def test_initial_zero_b_preserves_base_function():
    layer = _layer()
    x = torch.randn(3, 5)
    expected = torch.nn.functional.linear(x, layer.weight)
    assert torch.equal(layer(x), expected)


def test_official_l1_orthogonality_formula():
    layer = _layer()
    with torch.no_grad():
        layer.new_B.normal_()
    layer.commit_stage()
    with torch.no_grad():
        layer.new_A.copy_(torch.arange(10, dtype=layer.new_A.dtype).reshape(2, 5) / 10)
    expected = torch.abs(layer.old_A.float() @ layer.new_A.float().T).sum()
    assert torch.equal(layer.orthogonality_loss(), expected)


def test_commit_is_function_preserving_and_freezes_old_factors():
    layer = _layer()
    with torch.no_grad():
        layer.new_B.normal_()
    layer.eval()
    x = torch.randn(4, 5)
    before = layer(x)
    layer.commit_stage()
    after = layer(x)
    assert torch.equal(before, after)
    assert layer.old_rank == 2
    assert layer.cumulative_rank == 4
    assert not layer.old_A.requires_grad
    assert not layer.old_B.requires_grad
    assert layer.new_A.requires_grad
    assert layer.new_B.requires_grad
    assert torch.count_nonzero(layer.new_B) == 0


def test_second_bfloat16_commit_is_function_preserving():
    torch.manual_seed(19)
    base = nn.Linear(17, 13, bias=False, dtype=torch.bfloat16)
    layer = OLoRALinear(base, stage_rank=3, dropout=0.0).eval()
    with torch.no_grad():
        layer.new_B.normal_(0.0, 0.05)
    layer.commit_stage()
    with torch.no_grad():
        layer.new_B.normal_(0.0, 0.05)
    inputs = torch.randn(2, 4, 17, dtype=torch.bfloat16)
    before = layer(inputs)
    layer.commit_stage()
    after = layer(inputs)
    assert torch.equal(before, after)


def test_concatenation_matches_sum_of_old_and_new_updates():
    layer = _layer()
    with torch.no_grad():
        layer.new_B.normal_()
    layer.commit_stage()
    with torch.no_grad():
        layer.new_B.normal_()
    x = torch.randn(3, 5)
    dropped = x
    old = torch.nn.functional.linear(torch.nn.functional.linear(dropped, layer.old_A), layer.old_B)
    new = torch.nn.functional.linear(torch.nn.functional.linear(dropped, layer.new_A), layer.new_B)
    expected = torch.nn.functional.linear(x, layer.weight) + (old + new) * layer.scaling
    assert torch.allclose(layer(x), expected, atol=1e-6, rtol=1e-6)


def test_first_stage_orthogonality_is_zero_and_differentiable():
    layer = _layer()
    loss = layer.orthogonality_loss()
    assert loss.item() == 0.0
    loss.backward()
    assert layer.new_A.grad is not None
    assert torch.count_nonzero(layer.new_A.grad) == 0


def test_orthogonality_gradient_reaches_only_new_a():
    layer = _layer()
    with torch.no_grad():
        layer.new_A.fill_(0.25)
        layer.new_B.normal_()
    layer.commit_stage()
    with torch.no_grad():
        layer.new_A.fill_(0.5)

    loss = layer.orthogonality_loss()
    loss.backward()

    assert layer.new_A.grad is not None
    assert torch.count_nonzero(layer.new_A.grad) > 0
    assert layer.new_B.grad is None
    assert layer.old_A.grad is None
    assert layer.old_B.grad is None


def test_optimizer_step_changes_new_factors_but_not_old_or_base():
    layer = _layer()
    with torch.no_grad():
        layer.new_B.normal_(0.0, 0.1)
    layer.commit_stage()
    old_before = tensor_sha256(
        [("old_A", layer.old_A), ("old_B", layer.old_B), ("weight", layer.weight)]
    )
    new_a_before = layer.new_A.detach().clone()
    new_b_before = layer.new_B.detach().clone()
    optimizer = torch.optim.AdamW(
        [layer.new_A, layer.new_B], lr=1e-2, weight_decay=0.0
    )
    inputs = torch.randn(8, 5)
    targets = torch.randn(8, 4)

    loss = torch.nn.functional.mse_loss(layer(inputs), targets)
    loss = loss + 0.5 * layer.orthogonality_loss()
    loss.backward()
    optimizer.step()

    old_after = tensor_sha256(
        [("old_A", layer.old_A), ("old_B", layer.old_B), ("weight", layer.weight)]
    )
    assert old_after == old_before
    assert not torch.equal(layer.new_A, new_a_before)
    assert not torch.equal(layer.new_B, new_b_before)


class _ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(5, 5, bias=False)
        self.k_proj = nn.Linear(5, 5, bias=False)
        self.v_proj = nn.Linear(5, 5, bias=False)


class _ToyScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleDict(
            {
                "target": nn.Linear(5, 2),
                "peer": nn.Linear(5, 2),
            }
        )


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_ToyBlock(), _ToyBlock()])
        self.score = _ToyScore()


def test_injection_targets_only_q_and_v():
    model = _ToyModel()
    original_k = [block.k_proj for block in model.layers]
    model, wrappers = inject_olora(model, stage_rank=2, dropout=0.0)

    assert len(wrappers) == 4
    for index, block in enumerate(model.layers):
        assert isinstance(block.q_proj, OLoRALinear)
        assert isinstance(block.v_proj, OLoRALinear)
        assert block.k_proj is original_k[index]


def test_stage_trainability_is_exact():
    model, wrappers = inject_olora(_ToyModel(), stage_rank=2, dropout=0.0)
    wrappers[0].commit_stage()
    configure_olora_stage_trainable(model, ["peer"])

    trainable = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    expected = {
        name
        for name, _ in model.named_parameters()
        if name.endswith((".new_A", ".new_B"))
        or "score.heads.peer." in name
    }
    assert trainable == expected
    assert all(not wrapper.old_A.requires_grad for wrapper in wrappers)
    assert all(not wrapper.old_B.requires_grad for wrapper in wrappers)
    assert all(not wrapper.weight.requires_grad for wrapper in wrappers)


def test_stage_trainability_rejects_unknown_head():
    model, _ = inject_olora(_ToyModel(), stage_rank=2, dropout=0.0)
    with pytest.raises(KeyError, match="missing active task head"):
        configure_olora_stage_trainable(model, ["missing"])


def test_stage_helpers_reject_empty_wrapper_collection():
    with pytest.raises(RuntimeError, match="received no wrappers"):
        olora_orthogonality_loss([])
    with pytest.raises(RuntimeError, match="received no wrappers"):
        commit_olora_stage([])


def test_multiwrapper_orthogonality_is_a_sum():
    first = _layer()
    second = _layer()
    for layer in (first, second):
        with torch.no_grad():
            layer.new_B.normal_()
        layer.commit_stage()
        with torch.no_grad():
            layer.new_A.fill_(0.2)
    expected = first.orthogonality_loss() + second.orthogonality_loss()
    assert torch.equal(olora_orthogonality_loss([first, second]), expected)


def test_parameter_accounting_matches_tensor_counts():
    model, wrappers = inject_olora(_ToyModel(), stage_rank=2, dropout=0.0)
    configure_olora_stage_trainable(model, ["target"])
    accounting = olora_parameter_accounting(
        model, wrappers, tasks=["target", "peer"]
    )
    adapter_count = sum(wrapper.adapter_parameter_count() for wrapper in wrappers)
    head_count = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if "score.heads." in name
    )

    assert accounting["adapter_stored_parameters"] == adapter_count
    assert accounting["all_head_parameters"] == head_count
    assert accounting["total_deployment_parameters"] == adapter_count + head_count
    assert accounting["wrapper_count"] == 4
    assert accounting["old_rank"] == 0
    assert accounting["new_stage_rank"] == 2
    assert accounting["cumulative_rank"] == 2


def test_tensor_sha256_is_order_invariant_and_value_sensitive():
    left = torch.tensor([1.0, 2.0])
    right = torch.tensor([3.0])
    forward = tensor_sha256([("left", left), ("right", right)])
    reverse = tensor_sha256([("right", right), ("left", left)])
    changed = tensor_sha256([("left", left + 1), ("right", right)])

    assert forward == reverse
    assert forward != changed
