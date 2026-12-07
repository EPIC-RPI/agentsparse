"""Spec parsing/validation, composite injection, policy description, weighted summaries."""

import pytest
import torch
from tmi_studies.sparq import SparQ
from torch import nn

from torch_model_injector import collect_stats, summarize, uninject
from torch_model_injector.policies import (
    MagnitudePrune,
    all_policies,
    get_policy,
    register_policy,
)
from torch_model_injector.policy import Policy
from torch_model_injector.spec import SpecError, describe_policy, inject_spec, parse_spec


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.mlp = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8))

    def forward(self, x):
        return self.mlp(torch.relu(self.fc1(x)))


def test_single_clause_parses_and_roundtrips():
    spec = parse_spec(
        {"policy": "magnitude_prune", "config": {"sparsity": 0.5}, "include": "*mlp*"}
    )
    assert not spec.composite and spec.kinds == {"module"}
    assert spec.to_json() == {
        "policy": "magnitude_prune",
        "config": {"sparsity": 0.5},
        "include": ["*mlp*"],
    }


def test_composite_forms_are_equivalent():
    clauses = [{"policy": "identity", "include": ["fc1"]}, {"policy": "magnitude_prune"}]
    a = parse_spec(clauses)
    b = parse_spec({"clauses": clauses})
    assert a.to_json() == b.to_json() and a.composite


@pytest.mark.parametrize(
    "raw, needle",
    [
        ({"policy": "nope"}, "unknown policy"),
        ({"policy": "sparq", "config": {"rr": 1}}, "does not accept config"),
        ({"policy": "sparq", "config": {"r": 0}}, "invalid config"),
        ({"policy": "sparq", "includes": ["x"]}, "unknown keys"),
        ({"policy": "sparq", "include": 3}, "glob"),
        ([], "empty"),
        ("sparq", "must be an object"),
        ({"clauses": [], "policy": "sparq"}, "cannot be combined"),
    ],
)
def test_bad_specs_fail_offline_with_a_named_fix(raw, needle):
    with pytest.raises(SpecError, match=needle):
        parse_spec(raw)


def test_composite_first_match_wins_and_restores():
    torch.manual_seed(0)
    toy = Toy()
    x = torch.randn(2, 16)
    before = toy(x)
    report = inject_spec(
        toy,
        [
            {"policy": "magnitude_prune", "config": {"sparsity": 0.5}, "include": ["mlp.0"]},
            {"policy": "identity"},
        ],
    )
    assert report.targets == ["mlp.0", "fc1", "mlp.2"]
    stats = collect_stats(toy)
    assert stats["mlp.0"]["policy"] == "magnitude_prune" and stats["fc1"]["policy"] == "identity"
    assert stats["mlp.0"]["parameters"] == 32 * 32 + 32
    uninject(toy)
    torch.testing.assert_close(toy(x), before)


def test_zero_match_clause_is_an_error_unless_allowed():
    toy = Toy()
    with pytest.raises(SpecError, match="matched no modules"):
        inject_spec(toy, {"policy": "identity", "include": ["model.layers.*"]})
    report = inject_spec(toy, {"policy": "identity", "include": ["nothing*"]}, require_match=False)
    assert report.targets == []


def test_describe_policy_from_signature():
    d = describe_policy(SparQ)
    assert d["name"] == "sparq" and d["kind"] == "attention"
    names = {p["name"]: p for p in d["params"]}
    assert names["r"]["default"] == 32 and names["r"]["type"] == "int"
    assert names["prefill"]["default"] == "sparse"
    assert "SparQ" in d["summary"]
    assert describe_policy(MagnitudePrune)["kind"] == "module"


def test_register_policy_and_listing():
    class Custom(Policy):
        name = "custom_test_policy"

    register_policy(Custom)
    assert get_policy("custom_test_policy") is Custom
    assert "custom_test_policy" in all_policies()
    with pytest.raises(ValueError):
        register_policy(type("Other", (Policy,), {"name": "custom_test_policy"}))


def test_summarize_weights_by_kind():
    per_target = {
        "a": {"policy": "p", "kind": "module", "parameters": 100, "stats": {"s": 0.0}},
        "b": {"policy": "p", "kind": "module", "parameters": 300, "stats": {"s": 1.0}},
    }
    agg = summarize(per_target)
    assert agg["mean_s"] == pytest.approx(0.75)  # parameter-weighted, not 0.5
    assert agg["weighting"] == {"module": "parameters"}
    attn = {
        "x": {
            "kind": "attention",
            "stats": {
                "kv_bytes_dense": 10,
                "transfer_ratio": 0.1,
                "mean_alpha": 0.0,
                "hw_bytes_per_row": 5.0,
            },
            "summable": ["kv_bytes_dense"],
        },
        "y": {
            "kind": "attention",
            "stats": {
                "kv_bytes_dense": 30,
                "transfer_ratio": 0.5,
                "mean_alpha": 1.0,
                "hw_bytes_per_row": 7.0,
            },
            "summable": ["kv_bytes_dense"],
        },
    }
    agg = summarize(attn)
    assert agg["mean_transfer_ratio"] == pytest.approx(0.4)
    assert agg["mean_alpha"] == pytest.approx(0.75) and "mean_mean_alpha" not in agg
    assert agg["total_kv_bytes_dense"] == 40
    # Only declared-summable stats get totals: a per-row byte rate does not.
    assert "total_hw_bytes_per_row" not in agg and "mean_hw_bytes_per_row" in agg
    # No weights available (e.g. before any forward): unweighted fallback.
    agg = summarize(
        {
            "x": {"kind": "attention", "stats": {"q": 1.0}},
            "y": {"kind": "attention", "stats": {"q": 3.0}},
        }
    )
    assert agg["mean_q"] == 2.0
