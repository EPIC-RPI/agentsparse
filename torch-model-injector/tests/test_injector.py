"""CPU-only tests for the torch_model_injector core."""

import pytest
import torch
from torch import nn

from torch_model_injector import (
    Identity,
    InjectedModule,
    collect_stats,
    inject,
    select_modules,
    summarize,
    uninject,
)
from torch_model_injector.policies import MagnitudePrune, TopKActivation, get_policy


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.mlp = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32))
        self.head = nn.Linear(32, 8)

    def forward(self, x):
        return self.head(self.mlp(torch.relu(self.fc1(x))))


@pytest.fixture
def toy():
    torch.manual_seed(0)
    return Toy()


def test_select_all_linears(toy):
    names = [n for n, _ in select_modules(toy)]
    assert names == ["fc1", "mlp.0", "mlp.2", "head"]


def test_select_filters(toy):
    assert [n for n, _ in select_modules(toy, include=["mlp*"])] == ["mlp.0", "mlp.2"]
    assert [n for n, _ in select_modules(toy, exclude=["head", "fc1"])] == ["mlp.0", "mlp.2"]
    big = [n for n, _ in select_modules(toy, predicate=lambda n, m: m.in_features > 16)]
    assert big == ["mlp.0", "mlp.2", "head"]


def test_identity_injection_preserves_output_and_restores(toy):
    x = torch.randn(4, 16)
    baseline = toy(x)
    report = inject(toy, Identity)
    assert sorted(report.targets) == ["fc1", "head", "mlp.0", "mlp.2"]
    assert isinstance(toy.fc1, InjectedModule)
    torch.testing.assert_close(toy(x), baseline)
    restored = uninject(toy)
    assert sorted(restored) == sorted(report.targets)
    assert isinstance(toy.fc1, nn.Linear)
    torch.testing.assert_close(toy(x), baseline)


def test_double_injection_is_idempotent(toy):
    inject(toy, Identity)
    second = inject(toy, Identity)
    assert second.targets == []


def test_magnitude_prune_unstructured(toy):
    original = toy.fc1.weight.detach().clone()
    report = inject(toy, MagnitudePrune, {"sparsity": 0.5}, include=["fc1"])
    assert report.targets == ["fc1"]
    weight = toy.fc1.wrapped.weight
    achieved = (weight == 0).float().mean().item()
    assert achieved == pytest.approx(0.5, abs=0.01)
    # Surviving weights are the largest-magnitude ones, untouched.
    assert weight.abs().max() == original.abs().max()
    stats = collect_stats(toy)["fc1"]["stats"]
    assert stats["achieved_weight_sparsity"] == pytest.approx(achieved)
    uninject(toy)
    torch.testing.assert_close(toy.fc1.weight, original)


@pytest.mark.parametrize("granularity,dim", [("row", 0), ("column", 1)])
def test_magnitude_prune_structured(toy, granularity, dim):
    inject(toy, MagnitudePrune, {"sparsity": 0.25, "granularity": granularity}, include=["fc1"])
    weight = toy.fc1.wrapped.weight
    other = 1 - dim
    zero_slices = (weight == 0).all(dim=other).sum().item()
    assert zero_slices == round(0.25 * weight.shape[dim])


def test_magnitude_prune_rejects_bad_config():
    with pytest.raises(ValueError):
        MagnitudePrune(sparsity=1.0)
    with pytest.raises(ValueError):
        MagnitudePrune(granularity="diagonal")


def test_topk_activation(toy):
    inject(toy, TopKActivation, {"keep": 0.25}, include=["head"])
    x = torch.randn(3, 16)
    out = toy(x)
    # Manual reference: densify what reaches head, keep top 8 of 32 per token.
    pre = toy.mlp(torch.relu(toy.fc1(x)))
    kept = pre.abs().topk(8, dim=-1).indices
    mask = torch.zeros_like(pre, dtype=torch.bool).scatter_(-1, kept, True)
    torch.testing.assert_close(out, toy.head.wrapped(pre * mask))
    stats = collect_stats(toy)["head"]["stats"]
    assert stats["achieved_activation_density"] <= 0.25 + 1e-6
    assert stats["calls"] >= 1


def test_summarize(toy):
    inject(toy, MagnitudePrune, {"sparsity": 0.5}, include=["mlp*"])
    agg = summarize(collect_stats(toy))
    assert agg["targets"] == 2
    assert agg["mean_achieved_weight_sparsity"] == pytest.approx(0.5, abs=0.01)


def test_registry():
    assert get_policy("magnitude_prune") is MagnitudePrune
    with pytest.raises(KeyError):
        get_policy("nonexistent")


def test_policy_json_roundtrip(toy):
    report = inject(toy, TopKActivation, {"keep": 0.5}, include=["fc1"])
    spec = report.to_json()["fc1"]
    assert spec == {"policy": "topk_activation", "kind": "module", "config": {"keep": 0.5}}
    rebuilt = get_policy(spec["policy"])(**spec["config"])
    assert rebuilt.keep == 0.5
