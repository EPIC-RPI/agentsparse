"""Contracts 1.0, producer side: the records new runs write need no legacy reading.

- FPGA cost records of the flow carry their target clock in ``params.clk_mhz``;
- the flow's fmax search is marked ``tools.clock_search`` (a clock search, no clock);
- post-route power is its own record with ``workload: "default-activity"``, so the area
  and timing record keeps an empty workload (tier fidelity pairs) and nothing warns;
- the replay harness writes lower-case ``clk_mhz`` and the same split power record;
- ``spec.json`` ``arithmetic.params`` is accepted (bridge.md), as the injector reads it.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import test_flow

from agentsparse import results
from agentsparse.bridge import BridgeError
from agentsparse.flow import regress, rtl
from agentsparse.results import conventions

# the module (``agentsparse.bridge.spec`` the attribute is the ``spec()`` function)
bspec = importlib.import_module("agentsparse.bridge.spec")

IMPL = {"wns_ns": 0.4, "timed": True, "route_ok": True, "dynamic_power_w": 0.031,
        "utilization": {"lut": 120, "ff": 64, "dsp": 0, "bram_tiles": 0, "uram": 0}}
SYNTH = {"wns_ns": 0.9, "timed": True,
         "utilization": {"lut": 118, "ff": 64, "dsp": 0, "bram_tiles": 0, "uram": 0}}


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The flow tests' minimal rtl study."""
    return test_flow.study.__wrapped__(tmp_path, monkeypatch)


def _fake_tools(monkeypatch: pytest.MonkeyPatch, clk: float | None = None) -> None:
    y = {"ok": True, "utilization": {"lut": 90, "ff": 60, "dsp": 0, "carry": 2},
         "tools": {"yosys": "Yosys 0.x"}}
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: y)
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)

    def run(srcs, top, incdirs, clk_mhz, workdir, *, impl=False, fmax=False, part=None,
            io=None, timeout=None):
        Path(workdir).mkdir(parents=True, exist_ok=True)
        one = {"ok": True, "synth": dict(SYNTH), "impl": dict(IMPL) if impl else None,
               "part": "xcfake", "clk_mhz": clk or clk_mhz, "timing": "met", "timing_met": True,
               "vivado_version": "2023.2"}
        if not fmax:
            return one
        return {"ok": True, "fmax_mhz": 412.5, "bracket_mhz": [400.0, 425.0],
                "bracketed": True, "converged": True, "runs": [{}, {}, {}], "best": one}

    monkeypatch.setattr(rtl, "vivado_run", run)


def _validate_quiet(rows: list[dict]) -> list[str]:
    return [p for r in rows for p in conventions.problems(r)]


def test_flow_cost_records_carry_the_clock_and_split_power(study, monkeypatch):
    _fake_tools(monkeypatch)
    out = regress.Run(study, echo=None, through="route_fpga",
                      only=["mirror", "synth_fpga"]).run()
    assert out["ok"], out["steps"]
    rows = results.load(study)
    by_tier: dict[str, list[dict]] = {}
    for r in rows:
        by_tier.setdefault(r["tier"], []).append(r)
    assert set(by_tier) == {"est_fpga", "synth_fpga", "route_fpga"}
    # the target clock is in params on every cost record (the study's [target] clk_mhz)
    for r in rows:
        assert r["params"]["clk_mhz"] == 300.0, r
        assert results.clock_of(r) == 300.0 and results.kind_of(r) == "measurement"
    area, power = by_tier["route_fpga"]
    assert "power_dyn_w" not in area["metrics"] and "workload" not in area
    assert area["metrics"]["lut"]["value"] == 120
    assert power["workload"] == "default-activity"
    assert power["metrics"] == {"power_dyn_w": {"value": 0.031, "unit": "W"}}
    assert power["params"] == area["params"] and power["ok"] is True
    assert any(a.endswith("impl_power.rpt") for a in power["artifacts"])
    assert _validate_quiet(rows) == []  # no convention finding, not even a warning
    # tier fidelity of the area pairs synth -> route and the yosys estimate -> synth
    pairs = results.fidelity(rows, "lut", "synth_fpga", "route_fpga")
    assert [(p["low_value"], p["high_value"]) for p in pairs] == [(118, 120)]
    assert len(results.fidelity(rows, "lut", "est_fpga", "synth_fpga")) == 1


def test_flow_fmax_search_is_marked_a_clock_search(study, monkeypatch):
    _fake_tools(monkeypatch, clk=400.0)
    out = regress.Run(study, echo=None, fmax=True, only=["mirror", "synth_fpga"]).run()
    assert out["ok"], out["steps"]
    rows = [r for r in results.load(study) if r["tier"] == "synth_fpga"]
    search = [r for r in rows if "fmax_mhz" in r["metrics"]]
    assert len(search) == 1
    s = search[0]
    assert s["tools"]["clock_search"] == "binary"
    assert "clk_mhz" not in s["params"]  # a bracket, not one clock
    # recognised structurally, whatever its note says
    s2 = {**s, "note": "renamed"}
    assert results.kind_of(s2) == "clock_search" and results.clock_of(s2) is None
    best = [r for r in rows if r is not s]
    assert best and all(r["params"]["clk_mhz"] == 400.0 for r in best)


def test_cost_metrics_power_is_opt_in():
    assert "power_dyn_w" not in rtl.cost_metrics(IMPL)
    assert "power_dyn_w" in rtl.cost_metrics(IMPL, power=True)
    assert rtl.power_metrics(IMPL) == {"power_dyn_w": (0.031, "W")}
    assert rtl.power_metrics(SYNTH) == {}


# -- replay harness ---------------------------------------------------------------------------


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_replay_cost_writes_lowercase_clock_and_split_power(tmp_path, monkeypatch):
    from agentsparse.harness import cells
    from agentsparse.harness.replay import run as rr

    monkeypatch.setattr(rr, "fpga_cost", lambda *a, **k: {
        "ok": True, "synth": dict(SYNTH), "impl": dict(IMPL), "vivado_version": "2023.2",
        "workdir": str(tmp_path / "wd"), "params": {}})
    c = cells.load("mul_exact")
    calls: list[tuple[dict, dict]] = []
    out = {"cells": {c.label: {}}}
    rr._cost([c], tmp_path / "b", 300.0, None, out, {}, lambda c, p, **kw: calls.append((p, kw)),
             None, None, depth=rr.THROUGH.index("impl"), asic=False, scopes=("cell",))
    assert all(p["clk_mhz"] == 300.0 and "CLK_MHZ" not in p for p, _ in calls)
    tiers = [(kw["tier"], kw.get("workload")) for _, kw in calls]
    assert tiers == [("synth_fpga", None), ("route_fpga", None),
                     ("route_fpga", "default-activity")]
    routed = [kw for _, kw in calls if kw["tier"] == "route_fpga"]
    assert "power_dyn_w" not in routed[0]["metrics"]
    assert routed[1]["metrics"] == {"power_dyn_w": (0.031, "W")}


def test_catalogue_reads_canonical_clk_mhz():
    from agentsparse.harness.cells import catalogue

    base = {"link": "cost", "tier": catalogue.COST_TIER, "ok": True, "unit": "mul_exact",
            "ts": "2026-11-20T00:00:00-0500", "metrics": {"lut": {"value": 9, "unit": "count"}}}
    new = {**base, "params": {"SCOPE": "cell", "OP": "mul", "W": 8, "clk_mhz": 300}}
    old = {**base, "params": {"SCOPE": "cell", "OP": "mul", "W": 8, "CLK_MHZ": 250}}
    assert [v["clk_mhz"] for v in catalogue.costs([new]).values()] == [300]
    assert [v["clk_mhz"] for v in catalogue.costs([old]).values()] == [None]


# -- bridge spec --------------------------------------------------------------------------------


def _spec(arith: dict) -> dict:
    q = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
    return {"format": 1, "quant": {"input": q, "weight": q}, "arithmetic": arith}


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_spec_accepts_arithmetic_params():
    s = bspec.parse(_spec({"cell": "model.mul_or_sm:mul", "params": {"K": 6, "CORR": True}}))
    assert s.cell == "model.mul_or_sm:mul" and s.cell_params == {"K": 6, "CORR": True}
    assert bspec.parse(_spec({"cell": "exact"})).cell_params == {}


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
@pytest.mark.parametrize("arith, why", [
    ({"cell": "exact", "params": {"K": 2}}, "needs a module:function cell"),
    ({"cell": "m:f", "params": [1]}, "object of keyword arguments"),
    ({"cell": "m:f", "params": {"a": 1}}, "not a keyword argument name"),
    ({"cell": "m:f", "params": {"K": [1, 2]}}, "JSON scalar"),
    ({"cell": "m:f", "params": {"K": float("nan")}}, "JSON scalar"),
    ({"cell": "m:f", "lanes": 4}, "takes 'cell' and 'params' only"),
])
def test_spec_refuses_bad_arithmetic_params(arith, why):
    with pytest.raises(BridgeError, match=why):
        bspec.parse(_spec(arith))


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_replay_accuracy_spec_parses(tmp_path):
    """The spec the replay harness writes for a parameterised cell (the defect: refused)."""
    from agentsparse.harness.replay import accuracy

    path = tmp_path / "spec.json"
    path.write_text(json.dumps(_spec({"cell": "model.mul_or_sm:mul", "params": {"K": 4}})))
    assert bspec.load_spec(path).cell_params == {"K": 4}
    assert callable(accuracy.spec_for)


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_check_spec_compares_cell_params(tmp_path):
    cap_spec = tmp_path / "cap_spec.json"
    cap_spec.write_text(json.dumps(_spec({"cell": "m:f", "params": {"K": 4}})))
    theirs = bspec.load_spec(cap_spec)

    class Cap:
        # a capture names its linear law since 2026-11-24 (none: one of before, law div)
        manifest = {"spec": {"path": str(cap_spec), "sha256": theirs.sha256,
                             "law": theirs.law}}

    same = bspec.parse(_spec({"cell": "m:f", "params": {"K": 4}}))
    other = bspec.parse(_spec({"cell": "m:f", "params": {"K": 6}}))
    assert bspec.check_spec(Cap(), same) == []
    assert any(p.startswith("arithmetic.params") for p in bspec.check_spec(Cap(), other))


# -- 1.0 runtime, slot, flow and source cleanups ----------------------------------------------


def test_source_package_stamps_git_sha():
    from agentsparse import __version__

    pkg = results.source()["package"]
    assert pkg == __version__ or pkg.startswith(f"{__version__}+")


def test_slot_error_hierarchy_and_flow_check_tier_label():
    from agentsparse.flow import check as flow_check
    from agentsparse.hwtools import slots

    assert issubclass(slots.SlotForbiddenError, slots.SlotError)
    assert issubclass(slots.SlotBusyError, slots.SlotError)
    assert "est_fpga (yosys estimate)" in flow_check.FLOW_TOOLS
    assert "synth_fpga (yosys estimate)" not in flow_check.FLOW_TOOLS


def test_default_card_lock_path_resolution(tmp_path, monkeypatch):
    from agentsparse.hwtools import site as hw_site
    from agentsparse.runtime import card

    monkeypatch.setenv("ASP_CARD_LOCK", str(tmp_path / "env.lock"))
    assert card.default_lock_path() == str(tmp_path / "env.lock")
    monkeypatch.delenv("ASP_CARD_LOCK")
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"card_lock": str(tmp_path / "site.lock")}))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(site))
    hw_site.load_site.cache_clear()
    try:
        assert card.default_lock_path() == str(tmp_path / "site.lock")
        # Nothing configured and no workspace .card.lock above the package: refused,
        # never a made-up private lock.
        site.write_text("{}")
        hw_site.load_site.cache_clear()
        real_exists = Path.exists
        monkeypatch.setattr(Path, "exists", lambda self: False if self.name == ".card.lock"
                            else real_exists(self))
        with pytest.raises(card.CardLockError, match="ASP_CARD_LOCK"):
            card.default_lock_path()
        monkeypatch.setattr(Path, "exists", real_exists)
    finally:
        hw_site.load_site.cache_clear()
