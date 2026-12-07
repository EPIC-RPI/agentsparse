"""``asp results table --group-by seed --agg mean,min,max``: one row per design point over
its seeds, each metric's aggregates and the count n. Numbers are made up."""

from __future__ import annotations

import json

import pytest

from agentsparse import cli, results
from agentsparse.results import table_groups


def _rows(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "unit"\n')
    out = []
    for tiers, vals in (("8:16", (10.30, 10.40, 10.35)), ("4:32", (10.20, 10.26))):
        for seed, ppl in enumerate(vals):
            r = results.record(root, link="accuracy", tier="eval", metrics={
                "ppl": ppl, "bytes_per_token_kv_head": (1000.0, "B")},
                params={"tiers": tiers, "seed": seed},
                variant=f"policy-seed{seed}-tiers{tiers.replace(':', '_')}",
                tools={"t": "1"})
            results.append(root, r)
            out.append(r)
    return root, out


def test_group_over_seeds(tmp_path):
    _, rows = _rows(tmp_path)
    groups = table_groups.group(rows, ["seed"])
    assert [g["n"] for g in groups] == [3, 2]
    g = groups[0]
    assert g["params"] == {"tiers": "8:16"} and g["seed"] == [0, 1, 2]
    assert g["variant"] == "policy-tiers8_16"
    assert g["metrics"]["ppl"]["min"] == 10.30 and g["metrics"]["ppl"]["max"] == 10.40
    assert g["metrics"]["ppl"]["mean"] == pytest.approx(10.35)
    assert g["metrics"]["ppl"]["n"] == 3 and len(g["ids"]) == 3
    with pytest.raises(ValueError, match="--agg takes"):
        table_groups.group(rows, ["seed"], ["median"])


def test_cli_group_by_seed(tmp_path, capsys, monkeypatch):
    root, _ = _rows(tmp_path)
    monkeypatch.chdir(root)
    assert cli.main(["results", "table", "--group-by", "seed", "--agg", "mean,min,max",
                     "--columns", "tiers,n,seed,ppl"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "| tiers | n | seed | ppl mean | ppl min | ppl max |"
    assert out[2].startswith("| 8:16 | 3 | 0, 1, 2 | 10.35")
    assert out[3].startswith("| 4:32 | 2 | 0, 1 | 10.23")
    assert cli.main(["results", "table", "--group-by", "seed", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[1]["n"] == 2
