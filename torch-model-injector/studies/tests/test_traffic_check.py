"""The traffic self-check: both attention policies pass it at several settings, and
it catches the two accounting bugs that reached result documents in the scaled-page
study (value scales missing, requests priced for another layout)."""

from __future__ import annotations

import pytest
from tmi_studies.scaled_page import ScaledPageAttention

from torch_model_injector.selfcheck import LENGTH, _run, check_traffic

BLOCK_TOPK = [{}, {"gqa": "shared"}, {"mode": "token"},
              {"mode": "cluster", "cluster_fit": "split", "sink_block": True},
              {"mode": "cluster", "cluster_fit": "packed", "block": 32, "segment": 128},
              {"mode": "page", "backend": "golden", "blocks": 3}]
SCALED = [{"tiers": "8:2,4:2,2:2"}, {"tiers": "8:2,4:2", "gqa": "per_head"},
          {"tiers": "8:2,2:4", "kv": "v"}, {"mode": "cluster", "tiers": "8:2,4:4"},
          {"tiers": "8:1,4:2", "block": 32}, {"tiers": "8:2,4:2", "softmax": "two_pass"}]


@pytest.mark.parametrize("cfg", BLOCK_TOPK)
def test_block_topk_attention_passes_its_traffic_check(cfg) -> None:
    r = check_traffic("block_topk_attention", cfg)
    assert r["checked"] and r["problems"] == []
    assert sum("dense" in p["point"] for p in r["points"]) == 2


@pytest.mark.parametrize("cfg", SCALED)
def test_scaled_page_attention_passes_its_traffic_check(cfg) -> None:
    r = check_traffic("scaled_page_attention", cfg)
    assert r["checked"] and r["problems"] == []


def test_a_policy_without_invariants_is_not_checked() -> None:
    r = check_traffic("sparq", {})
    assert not r["checked"] and "no traffic invariants" in r["note"]


def test_a_runtime_backend_is_checked_as_its_golden_model() -> None:
    r = check_traffic("block_topk_attention", {"backend": "card", "blocks": 3,
                                                "backend_options": {"units": {}}})
    assert r["checked"] and r["problems"] == [] and "golden" in r["note"]


def _dense_stats(**cfg):
    p, st = _run(ScaledPageAttention, ScaledPageAttention.dense_config(cfg, LENGTH), (8, 2, 64), 0)
    return p, st


def test_missing_value_scales_are_caught() -> None:
    """The first bug: the 8-bit pages' value scales left out, the dense point read 0.992
    of the reference."""
    p, st = _dense_stats(tiers="8:2,4:2")
    assert p.traffic_invariants(st, dense=True) == []
    bad = dict(st)
    scale = bad["scale_bytes_per_fetch"]
    bad["scale_bytes_per_fetch"] = 0.0
    bad["bytes_per_fetch"] -= scale
    bad["bytes_read"] = bad["bytes_per_fetch"]
    bad["bytes_per_token_kv_head"] *= bad["bytes_per_fetch"] / st["bytes_per_fetch"]
    bad["ratio_vs_shared_dense"] *= bad["bytes_per_fetch"] / st["bytes_per_fetch"]
    problems = p.traffic_invariants(bad, dense=True)
    assert any("scale bytes" in x for x in problems)
    assert any("ratio_vs_shared_dense" in x for x in problems)


def test_requests_of_another_layout_are_caught() -> None:
    """The second bug: keys-only bytes with the requests of interleaved pages."""
    p, st = _run(ScaledPageAttention, {"tiers": "8:2,2:4", "kv": "k"}, (8, 2, 64), 0)
    assert p.traffic_invariants(st, dense=False) == []
    bad = dict(st, requests_per_fetch=st["requests_per_fetch"] / 4)
    bad["bytes_per_request"] = bad["bytes_per_fetch"] / bad["requests_per_fetch"]
    problems = p.traffic_invariants(bad, dense=False)
    assert any("request" in x for x in problems)


def test_validate_run_reports_a_policy_whose_bytes_do_not_add_up(monkeypatch, capsys) -> None:
    from tmi_studies.block_topk import BlockTopKAttention

    from torch_model_injector import cli
    from torch_model_injector.policies import POLICIES

    class Leaky(BlockTopKAttention):
        """Forgets the metadata in its per-operand bytes."""

        name = "leaky_block_topk_test"

        def stats(self):
            st = super().stats()
            st["meta_bytes_read"] = 0.0
            return st

    monkeypatch.setitem(POLICIES, Leaky.name, Leaky)
    with pytest.raises(SystemExit) as e:
        cli.main(["validate", '{"policy": "leaky_block_topk_test", "config": {"blocks": 2}}',
                  "--run"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "NOT ok" in out and "error: given config" in out and "k + v + meta" in out
    cli.main(["validate", '{"policy": "block_topk_attention", "config": {"blocks": 2}}', "--run"])
    assert "traffic self-check on 4 point(s): ok" in capsys.readouterr().out
