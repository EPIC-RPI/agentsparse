"""Replay harness cost records say what they are: the FPGA records' ``ok`` follows the
timing verdict (as ``flow/regress``), the ASAP7 pre-layout records name their corner and
libraries (one corner) and are estimated, and a cell's fixed constants are in ``params``. The tools
are stood in for; nothing here needs Vivado, yosys or OpenSTA."""

from __future__ import annotations

import json

import pytest

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.replay import accuracy
from agentsparse.harness.replay import capture as cap
from agentsparse.harness.replay import run as rr


@pytest.fixture
def capture(tmp_path):
    return cap.write_synthetic(tmp_path / "cap", "lin", samples=3, n_in=64, n_out=8, seed=2)


def _stage(wns_ns, *, whs_ns=0.05, route_ok=True, ff=20):
    return {"utilization": {"lut": 10, "ff": ff, "dsp": 0, "bram_tiles": 0, "uram": 0},
            "wns_ns": wns_ns, "whs_ns": whs_ns, "route_ok": route_ok, "timed": True,
            "critical_path": {"logic_levels": 3}}


def _run(capture, tmp_path, monkeypatch, *, fpga=None, asic=None, through="asic"):
    monkeypatch.setattr(rtlcheck, "sim_available", lambda: (False, "verilator not found"))
    monkeypatch.setattr(rr, "fpga_cost", fpga or (lambda *a, **k: {"ok": None}))
    monkeypatch.setattr(rr, "asic_synth_cost", asic or (lambda *a, **k: {"ok": None}))
    recs = tmp_path / "records.jsonl"
    out = rr.run("mul_trunc6", capture, build_dir=tmp_path / "b", records_file=recs,
                 n=64, m=8, samples=3, through=through, scopes=("cell",))
    return out, results.load(recs)


def _cost(rows, tier, variant):
    return [r for r in rows if r["tier"] == tier and r["variant"] == variant]


# ── item 2: FPGA ok follows timing ──────────────────────────────────────────────────────


def test_fpga_records_are_not_ok_when_timing_is_missed(capture, tmp_path, monkeypatch):
    def fpga(c, sc, build, clk, over, *, impl):
        bad = c.name == "mul_trunc6"
        return {"ok": True, "vivado_version": "v2023.2", "workdir": str(build),
                "synth": _stage(-0.3 if bad else 0.4),
                "impl": _stage(0.1 if bad else 0.5, route_ok=not bad) if impl else None}

    _, rows = _run(capture, tmp_path, monkeypatch, fpga=fpga, through="impl")
    (syn,) = _cost(rows, "synth_fpga", "mul_trunc6")
    assert syn["ok"] is False and syn["metrics"]["wns_ns"]["value"] == -0.3
    assert "TIMING MISSED at 300 MHz: WNS -0.3 ns" in syn["note"]
    (rte,) = [r for r in _cost(rows, "route_fpga", "mul_trunc6") if "lut" in r["metrics"]]
    assert rte["ok"] is False and "routing incomplete" in rte["note"]
    for tier in ("synth_fpga", "route_fpga"):
        (base,) = _cost(rows, tier, "mul_exact")
        assert base["ok"] is True and "TIMING" not in base["note"]
    # Only ok records pair: the missed candidate is no ratio.
    assert not results.vs_baseline(rows, "lut", tier="synth_fpga")


def test_fpga_timing_rule_is_the_regress_rule():
    assert rr.fpga_timing(_stage(0.2), 300) == (True, "")
    met, note = rr.fpga_timing(_stage(0.2, whs_ns=-0.01), 300)
    assert not met and "WHS -0.01 ns" in note and note.count("WHS") == 1
    # No register-to-register path in a stateless design: n/a, which is met.
    na = {"utilization": {"lut": 5, "ff": 0, "bram_tiles": 0}, "wns_ns": None, "timed": False}
    met, note = rr.fpga_timing(na, 300)
    assert met and "n/a" in note
    met, note = rr.fpga_timing({**na, "utilization": {"lut": 5, "ff": 3}}, 300)
    assert not met and "TIMING FAILED" in note
    assert rr.fpga_timing(_stage(0.2, route_ok=False), 300, routed=True)[0] is False
    assert rr.fpga_timing({}, 300) == (False, "")


def test_post_route_power_is_not_ok_when_timing_is_missed(capture, tmp_path, monkeypatch):
    def fpga(c, sc, build, clk, over, *, impl):
        st = {**_stage(-0.2 if c.name == "mul_trunc6" else 0.3), "dynamic_power_w": 0.01}
        return {"ok": True, "vivado_version": "v", "workdir": "", "synth": st, "impl": st}

    _, rows = _run(capture, tmp_path, monkeypatch, fpga=fpga, through="impl")
    (pw,) = [r for r in _cost(rows, "route_fpga", "mul_trunc6") if "power_dyn_w" in r["metrics"]]
    assert pw["ok"] is False and "TIMING MISSED" in pw["note"]


# ── item 1: synth_asic records name corner and libraries ────────────────────────────────


PLAT = "/host/orfs/flow/platforms/asap7/lib"
FILES = [f"asap7sc7p5t_{c}_RVT_TT_nldm_201020.lib" for c in ("AO", "INVBUF", "OA", "SEQ",
                                                             "SIMPLE")]
LIB = {"corner": "tt", "vt": "RVT", "lib_tag": "TT", "name": "asap7_RVT_TT_merged",
       "voltage_v": 0.7, "temperature_c": 25.0, "files": FILES,
       "sta": [f"/host/b/asap7_lib/corrected_tt/{f}" if "INVBUF" in f else f"{PLAT}/{f}"
               for f in FILES],
       "map": "/host/b/asap7_lib/asap7_RVT_TT_merged_0123456789.lib",
       "corrected": "liberty areas corrected for synthesis and placement: INVBUF ...",
       "dont_use": ["*x1_ASAP7*"], "dont_use_from": "platforms/asap7/config.mk",
       "dont_use_marked": 121}


def test_synth_asic_records_carry_one_corner_and_their_libraries(capture, tmp_path,
                                                                 monkeypatch):
    seen = []

    def asic(c, sc, build, clk, over, *, corner=None):
        seen.append(corner)
        slack = -5.0 if c.name == "mul_trunc6" else 2000.0
        return {"ok": True, "area_um2": 40.0, "cells": 300, "worst_slack_ps": slack,
                "timing_met": slack >= 0, "tools": {"yosys": "0.65", "sta": "2.3.1"},
                "workdir": "", "params": {}, "liberty": LIB}

    _, rows = _run(capture, tmp_path, monkeypatch, asic=asic)
    assert seen and set(seen) == {None}  # the default corner is asap7_sta's
    (cand,) = _cost(rows, "synth_asic", "mul_trunc6")
    (base,) = _cost(rows, "synth_asic", "mul_exact")
    for r in (cand, base):
        assert r["params"]["corner"] == "tt" and r["estimated"] is True
        assert "/host" not in json.dumps(r)
        lib = r["tools"]["liberty"]
        assert lib.startswith("asap7_RVT_TT_merged_0123456789.lib (merge of asap7sc7p5t_AO")
        assert "in flow/platforms/asap7/lib" in lib
        assert "asap7sc7p5t_INVBUF_RVT_TT_nldm_201020.lib with corrected cell areas" in lib
        assert "sta_liberty" not in r["tools"]
        assert ("mapped, area taken and timed at one corner: ASAP7 RVT TT (0.7 V, 25 C)"
                in r["note"])
        assert "differ" not in r["note"] and "FF" not in r["note"]
    assert base["ok"] is True
    assert cand["ok"] is False and "SETUP VIOLATED at 300 MHz: WNS -5.0 ps" in cand["note"]


def test_synth_asic_without_libraries_states_none():
    assert rr.liberty_fields(None) == ({}, {}, "")
    assert rr.liberty_fields({}) == ({}, {}, "")
    assert rr._site_relative("/a/b/merged.lib") == "merged.lib"


def test_one_cost_step_alone_and_the_corner_reach_the_asap7_steps(capture, tmp_path,
                                                                    monkeypatch):
    calls = []
    monkeypatch.setattr(rtlcheck, "sim_available", lambda: (False, "verilator not found"))
    monkeypatch.setattr(rr, "fpga_cost", lambda *a, **k: calls.append("fpga") or {"ok": None})
    monkeypatch.setattr(rr, "asic_synth_cost",
                        lambda *a, corner=None, **k: calls.append(("asic", corner))
                        or {"ok": None})
    monkeypatch.setattr(rr, "asic_route_cost",
                        lambda *a, corner=None, **k: calls.append(("route", corner))
                        or {"ok": None})
    recs = tmp_path / "r.jsonl"
    common = {"build_dir": tmp_path / "b", "records_file": recs, "n": 64, "m": 8,
              "samples": 3, "scopes": ("cell",)}
    rr.run("mul_trunc6", capture, only="asic", asic_corner="ss", **common)
    assert calls == [("asic", "ss"), ("asic", "ss")]  # candidate and baseline, nothing else
    assert not recs.exists() or results.load(recs) == []  # no function records
    calls.clear()
    rr.run("mul_trunc6", capture, only="asic-route", **common)
    assert calls == [("route", None)] * 2
    calls.clear()
    rr.run("mul_trunc6", capture, through="asic", **common)
    assert calls.count("fpga") == 2 and ("asic", None) in calls  # through=asic runs Vivado
    with pytest.raises(ValueError, match="only must be one of"):
        rr.run("mul_trunc6", capture, only="sim", **common)
    with pytest.raises(ValueError, match="unknown ASAP7 corner"):
        rr.run("mul_trunc6", capture, through="asic", asic_corner="bc", **common)


# ── item 3: a cell's fixed constants are in params ──────────────────────────────────────


def test_fixed_constants_are_recorded_and_the_baseline_pairs(capture, tmp_path, monkeypatch):
    c = cells.load("mul_trunc6")  # T = 6 is a localparam: fixed, never passed
    assert c.point == {} and rr.recorded_point(c) == {"T": 6}

    def fpga(c, sc, build, clk, over, *, impl):
        return {"ok": True, "vivado_version": "v", "workdir": "",
                "synth": _stage(0.4), "impl": None}

    _, rows = _run(capture, tmp_path, monkeypatch, fpga=fpga, through="synth")
    for r in rows:
        if r["variant"] in ("mul_trunc6", "mul_exact") and r["params"].get("SCOPE") != "capture":
            assert r["params"]["T"] == 6, r
    pairs = results.vs_baseline(rows, "lut", tier="synth_fpga")
    assert [(p["variant"], p["ratio"]) for p in pairs] == [("mul_trunc6", 1.0)]


def test_settable_and_fixed_parameters_together(tmp_path):
    side = tmp_path / "mul_fk.toml"
    lib = cells.RTL_DIR
    (tmp_path / "mul_fk.sv").write_text(
        (lib / "mul_cmp42.sv").read_text().replace("module mul_cmp42", "module mul_fk"))
    text = (lib / "mul_cmp42.toml").read_text().replace('name = "mul_cmp42"',
                                                        'name = "mul_fk"')
    side.write_text(text.replace("[params]", '[params]\nFORM = "x"\nTABLE = [1, 2]'))
    c = cells.load(side, {"K": 4})
    assert rr.recorded_point(c) == {"FORM": "x", "K": 4}  # a list is no scalar: left out


def test_eval_record_carries_the_fixed_constants(tmp_path):
    doc = tmp_path / "res.json"
    doc.write_text(json.dumps({"results": {"wikitext": {"word_perplexity,none": 12.5}},
                               "_run_meta": {"model": "m", "limit": 2, "max_length": 64,
                                             "softmax_dtype": "float32"}}))
    rec = rr.Recorder()
    r = accuracy.record_eval(rec, doc, "mul_trunc6", spec_path=tmp_path / "s.json",
                             layers="all", workload="m:wikitext:limit2:max_length64")
    assert r["params"]["T"] == 6 and r["params"]["SCOPE"] == "model"
