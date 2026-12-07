"""The seeded-case helper for testbenches."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsparse.flow import tb
from agentsparse.verify.cases import SEED_ENV, Cases


def test_index_sets_shapes_and_determinism() -> None:
    a = Cases(5, record=False).index_sets(n=64, k=8)
    b = Cases(5, record=False).index_sets(n=64, k=8)
    assert a == b and set(a) == {"contiguous", "strided", "scattered"}
    for idx in a.values():
        assert len(idx) == 8 == len(set(idx)) and all(0 <= i < 64 for i in idx)
        assert idx == sorted(idx)
    c = a["contiguous"]
    assert c == list(range(c[0], c[0] + 8))
    s = a["strided"]
    steps = {y - x for x, y in zip(s, s[1:], strict=False)}
    assert len(steps) == 1 and steps.pop() >= 2


def test_scattered_is_not_contiguous_over_seeds() -> None:
    gaps = [len({y - x for x, y in zip(s, s[1:], strict=False)})
            for s in (Cases(seed, record=False).index_sets(256, 16)["scattered"]
                      for seed in range(10))]
    assert max(gaps) > 1


@pytest.mark.parametrize("n,k", [(1, 1), (4, 4), (10, 0), (10, 1), (10, 9)])
def test_index_sets_edges(n: int, k: int) -> None:
    for idx in Cases(1, record=False).index_sets(n, k).values():
        assert len(idx) == k and all(0 <= i < n for i in idx)


def test_index_sets_reject_k_over_n() -> None:
    with pytest.raises(ValueError):
        Cases(1, record=False).index_sets(4, 5)


@pytest.mark.parametrize("signed", [False, True])
def test_values_reach_the_top_bit(signed: bool) -> None:
    c = Cases(3, record=False)
    edges = c.edge_values(8, signed=signed)
    if signed:
        assert {-128, 127, -1, 0, 1} <= set(edges)
    else:
        assert {0, 1, 128, 255, 127} <= set(edges)
    vals = c.values(8, 200, signed=signed)
    assert len(vals) == 200
    lo, hi = (-128, 127) if signed else (0, 255)
    assert all(lo <= v <= hi for v in vals)
    top = sum(1 for v in vals if (v < 0 if signed else v >= 128))
    assert 50 < top < 150


def test_seed_from_env_and_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = tmp_path / "tb_report.jsonl"
    monkeypatch.setenv(tb.ENV, str(report))
    monkeypatch.setenv(SEED_ENV, "42")
    c = Cases()
    assert c.seed == 42
    lines = [json.loads(x) for x in report.read_text().splitlines()]
    assert lines == [{"note": "seed 42 (ASP_SEED=42 reproduces)"}]


def test_outside_the_flow_nothing_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(tb.ENV, raising=False)
    monkeypatch.delenv(SEED_ENV, raising=False)
    assert Cases().seed == 1
