"""How a testbench's report() calls fold into one sim_rtl record (flow/tb.py ``fold``):
counts add, ``cycles_per_elem`` is recomputed from the summed counts, ``latency_cycles`` is
the largest, every other metric must agree: calls that disagree are refused (contract
harness.md, adopted 2026-11-27; before, the last value was kept with a note).

2026-11-27 (found by a lane-group study): one test reported ``elems`` without
``cycles`` and another both; the record's ``cycles_per_elem`` was the summed cycles over
the elements of both tests (0.2291 instead of about 1), and nothing warned."""

from __future__ import annotations

import json
import math

import pytest

from agentsparse.flow import regress, rtl, tb


def test_the_lane_bench_shape_is_refused_not_diluted():
    lines = [{"vectors": 40, "elems": 400}, {"cycles": 120, "elems": 100,
                                             "latency_cycles": 11}]
    with pytest.raises(tb.ReportError, match=r"call\(s\) 1 of 2 give cycles or elems"):
        tb.fold(lines)
    lines = [{"cycles": 120}, {"cycles": 50, "elems": 10}]  # cycles alone beside a pair
    with pytest.raises(tb.ReportError, match=r"call\(s\) 1 of 2"):
        tb.fold(lines)


def test_counts_add_and_the_ratio_comes_from_the_sums():
    out, notes = tb.fold([{"cycles": 100, "elems": 50, "vectors": 50, "latency_cycles": 3},
                          {"cycles": 60, "elems": 50, "vectors": 50, "latency_cycles": 4},
                          {"vectors": 7}, {"mark": "x", "cycle": 1}])
    assert out == {"cycles": 160, "vectors": 107, "cycles_per_elem": 1.6,
                   "latency_cycles": 4} and notes == []
    # cycles alone, with no elems anywhere: a cycle count, no ratio
    assert tb.fold([{"cycles": 10}, {"cycles": 5}])[0] == {"cycles": 15}


def test_a_ratio_the_bench_computes_itself_beside_the_counts_is_refused():
    with pytest.raises(tb.ReportError, match="computes it from their sums"):
        tb.fold([{"cycles": 10, "elems": 5, "cycles_per_elem": 2.0}])
    # alone it is an ordinary metric
    assert tb.fold([{"cycles_per_elem": 2.0}])[0] == {"cycles_per_elem": 2.0}


def test_other_metrics_must_agree_across_the_calls():
    """A metric that is neither a count nor latency_cycles and whose calls disagree is
    refused, naming it and its values (an error-like metric such as max_err included):
    no record is written with one call's figure as the testbench's."""
    with pytest.raises(tb.ReportError, match=r"disagree on port_efficiency \(port_efficiency"
                       r" = 0.9, 0.5\)"):
        tb.fold([{"port_efficiency": 0.9, "bursts": [7, "count"]},
                 {"port_efficiency": 0.5, "bursts": [7, "count"]}])
    with pytest.raises(tb.ReportError, match="max_err, bursts"):
        tb.fold([{"max_err": 0, "bursts": [7, "count"]}, {"max_err": 3, "bursts": [8, "count"]}])
    with pytest.raises(tb.ReportError):  # a metric's unit is part of its value
        tb.summarize([{"a": [1, "count"]}, {"a": [1, "bytes"]}])
    # calls that agree keep the value; a metric reported once stays
    out, notes = tb.fold([{"port_efficiency": 0.5, "bursts": [7, "count"], "cycles": 10},
                          {"port_efficiency": 0.5, "bursts": [7, "count"], "once": 2}])
    assert out == {"port_efficiency": 0.5, "bursts": (7, "count"), "once": 2, "cycles": 10}
    assert notes == []


def test_regress_writes_no_record_for_a_refused_fold(tmp_path, monkeypatch):
    """The sim_rtl step fails naming the bench and the rule; no record carries a ratio."""

    class Rec:
        def __init__(self):
            self.added = []

        def add(self, **kw):
            self.added.append(kw)

    def fake(root, mod, *a, **kw):
        return {"ok": False, "report_error": True, "throughput": {},
                "error": f"tb/{mod}: report() call(s) 1 of 2 give cycles or elems ..."}

    run = regress.Run.__new__(regress.Run)
    run.root, run.top, run.unit, run.keep_going = tmp_path, "u", None, False
    run.flavor = "rtl"
    run.incdirs, run.build, run.values, run.coverage = [], tmp_path / "b", {}, False
    run.echo, run.rec = (lambda *a, **k: None), Rec()
    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True})
    monkeypatch.setattr(rtl, "testbenches", lambda root, top: ["u"])
    monkeypatch.setattr(regress.Run, "sources", lambda self: [])
    monkeypatch.setattr(rtl, "run_cocotb", fake)
    step = regress.Step("sim_rtl")
    run.step_sim_rtl(step)
    assert step.status == "fail" and "tb/u: report()" in step.detail
    assert run.rec.added == []


HAVE_SIM = rtl.sim_tools()["ok"]  # site config or PATH, as the flow finds them


LANE_SHAPE = ("report(vectors=4, elems=400)", "report(cycles=120, elems=100)",
              "tb/reg1: report() call(s) 1 of 2")
DISAGREE = ("report(vectors=4, max_err=0)", "report(vectors=4, max_err=3)",
            "tb/reg1: report() calls disagree on max_err (max_err = 0, 3)")


@pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb not available")
@pytest.mark.parametrize("calls", [LANE_SHAPE, DISAGREE], ids=["lane_shape", "disagree"])
def test_run_cocotb_refuses_the_lane_bench_shape(tmp_path, calls):
    """A real cocotb run of a bench shaped as that study's, and of one whose two tests report
    different values of one metric: two tests pass, the run is not ok, and the error names
    the bench and the rule (no throughput to record)."""
    first, second, error = calls
    root = tmp_path / "s"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "tb" / "reg1").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text("PARAMS = {}\n")
    (root / "hw" / "rtl" / "gen" / "params.svh").write_text("// GENERATED\n")
    (root / "hw" / "rtl" / "reg1.sv").write_text(
        "module reg1 (input logic clk, input logic rst_n, input logic d, output logic q);\n"
        "  always_ff @(posedge clk) q <= rst_n ? d : 1'b0;\nendmodule\n")
    (root / "tb" / "reg1" / "test_reg1.py").write_text(
        "import cocotb\nfrom agentsparse.flow.tb import report\n\n\n"
        f"@cocotb.test()\nasync def test_a(dut):\n    {first}\n\n\n"
        f"@cocotb.test()\nasync def test_b(dut):\n    {second}\n")
    srcs = [root / "hw" / "rtl" / "reg1.sv"]
    r = rtl.run_cocotb(root, "reg1", srcs, [root / "hw" / "rtl" / "gen"], tmp_path / "b", {})
    assert r.get("passed") == 2 and r["ok"] is False and r["report_error"] is True
    assert r["error"].startswith(error) and r["throughput"] == {}


def test_the_operator_unit_bench_writes_no_record_for_a_refused_fold(tmp_path, monkeypatch,
                                                                     capsys):
    """``asp harness sim --level unit`` recorded a refused fold as
    ``ok: false``, NOT bit-exact: a design failure the design did not have."""
    import argparse

    from agentsparse import results
    from agentsparse.harness.operator import cli as op_cli
    from agentsparse.harness.operator import units

    root = tmp_path / "s"
    (root / "tb" / "u").mkdir(parents=True)
    (root / "tb" / "u" / "test_u.py").write_text("def test_x():\n    pass\n")
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n\n'
                                     '[harness]\nname = "operator"\n')
    monkeypatch.setattr(units, "study_units", lambda st: ["u"])
    monkeypatch.setattr(op_cli, "_run_tb", lambda *a, **k: (
        {"ok": False, "report_error": True, "throughput": {},
         "error": "tb/u: report() call(s) 1 of 2 give cycles or elems ..."},
        [{"memory": "hbm_u280", "metrics": {"cycles": 100, "elems": 4}}], {"W": 8}))
    args = argparse.Namespace(unit=None, set=None, build_dir=None, no_baseline=True)
    assert op_cli.sim_units(args, root, (None, None), root) == 2
    assert "no record: a bench error" in capsys.readouterr().out
    assert not results.records_path(root).exists() or results.load(root) == []


# ── review of 2026-11-27: what agrees, what a refusal says, declared folds ───────────────


def test_nan_agrees_with_nan_and_a_bare_value_with_the_same_value_and_a_unit():
    nan = float("nan")
    out, _ = tb.fold([{"err": nan, "a": 3}, {"err": nan, "a": [3, "count"]}])
    assert math.isnan(out["err"]) and out["a"] == (3, "count")
    with pytest.raises(tb.ReportError):  # nan against a number is a difference
        tb.fold([{"err": nan}, {"err": 0.0}])


def test_floats_compare_exactly_and_the_refusal_says_how_to_fix_the_bench():
    with pytest.raises(tb.ReportError, match="values are compared exactly") as exc:
        tb.fold([{"x": 0.1 + 0.2}, {"x": 0.3}])
    assert "report the metric from one test only" in str(exc.value)
    assert "fold={'<name>': 'sum'}" in str(exc.value)


def test_a_lone_element_count_is_refused_and_the_refusal_names_vectors():
    """The first real study after the adoption: three lane benches reported elems=n with no
    cycles (a count, not a rate). The refusal stays; it names the fix."""
    with pytest.raises(tb.ReportError, match=r"goes in vectors=, e.g. report\(vectors=n\)"):
        tb.fold([{"elems": 40}, {"cycles": 100, "elems": 10}])


def test_a_declared_fold_adds_a_count_and_weights_a_ratio_by_its_denominator(tmp_path,
                                                                           monkeypatch):
    rep = tmp_path / "tb.jsonl"
    monkeypatch.setenv(tb.ENV, str(rep))
    # call 1: 64 beats in 100 cycles over 8 requests; call 2: 32 beats in 300 cycles, 8 req
    tb.report(cycles=100, elems=2, requests=(8, "count"), port_efficiency=(0.64, "fraction"),
              fold={"requests": "sum", "port_efficiency": ("mean", 100)})
    tb.report(cycles=300, elems=2, requests=(8, "count"),
              port_efficiency=(32 / 300, "fraction"),
              fold={"requests": "sum", "port_efficiency": ("mean", 300)})
    lines = tb.read(rep)
    assert lines[0]["fold"] == {"requests": "sum", "port_efficiency": ["mean", 100]}
    out, _ = tb.fold(lines)
    assert out["requests"] == (16, "count") and out["cycles"] == 400
    assert out["port_efficiency"][0] == pytest.approx(96 / 400)  # summed beats / cycles
    # a declaration some calls make and others do not, or two kinds: refused
    with pytest.raises(tb.ReportError, match="different fold declarations"):
        tb.fold([{"r": 1, "fold": {"r": "sum"}}, {"r": 2}])
    with pytest.raises(tb.ReportError, match="different fold declarations"):
        tb.fold([{"r": 1, "fold": {"r": "sum"}}, {"r": 2, "fold": {"r": ["mean", 1]}}])
    with pytest.raises(tb.ReportError, match="different units"):
        tb.fold([{"r": [1, "bytes"], "fold": {"r": "sum"}},
                 {"r": [2, "count"], "fold": {"r": "sum"}}])


def test_two_operator_calls_fold_their_traffic_from_the_summed_counts(tmp_path, monkeypatch):
    """Review of 2026-11-27 (d): an operator bench whose two tests each call report_traffic
    was refused (their per-call ratios differ). report_traffic now declares the folds: the
    counts add (or, per item, are weighted by the items) and each ratio is the summed beats
    over its summed denominator, in the flow's record and the unit-level record alike."""
    pytest.importorskip("cocotb")
    from types import SimpleNamespace

    from agentsparse.harness.operator import cli as op_cli
    from agentsparse.harness.operator.tb import common

    calls = [(64, 8, 80, 100, 2), (32, 4, 200, 300, 4)]  # beats, requests, active, cycles, n
    rep, traffic_file = tmp_path / "tb.jsonl", tmp_path / "traffic.jsonl"
    monkeypatch.setenv(tb.ENV, str(rep))
    monkeypatch.setenv(op_cli.TRAFFIC_ENV, str(traffic_file))
    for per_elem in (False, True):
        rep.unlink(missing_ok=True)
        traffic_file.unlink(missing_ok=True)
        for beats, reqs, act, cycles, n in calls:
            env = SimpleNamespace(memory=SimpleNamespace(
                name="hbm_u280", stats=lambda b=beats, r=reqs: {"beats": b, "requests": r}),
                active_cycles=act)
            common.report_traffic(env, cycles, elems=n, beat_bytes=32, per_elem=per_elem)
        flow, _ = tb.fold(tb.read(rep))
        unit = op_cli._traffic_metrics([json.loads(x) for x in
                                        traffic_file.read_text().splitlines()])
        for m in (flow, unit):
            assert m["port_efficiency"][0] == pytest.approx(96 / 400)
            assert m["beats_per_request"][0] == pytest.approx(96 / 12)
            assert m["active_port_efficiency"][0] == pytest.approx(96 / 280)
            if per_elem:  # per item over all six items
                assert m["bytes_read"][0] == pytest.approx(96 * 32 / 6)
                assert m["requests"][0] == pytest.approx(12 / 6)
            else:
                assert m["bytes_read"] == (96 * 32, "bytes")
                assert m["requests"] == (12, "count")
                assert m["res_active_cycles"] == (280, "cycles")
                assert m["preamble_cycles"] == (120, "cycles")
        assert unit["cycles"] == 400 and unit["elems"] == (6, "count")


@pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb not available")
def test_gls_names_a_refused_fold_as_the_benchs_error_not_the_capture_wrappers(tmp_path,
                                                                                monkeypatch):
    """Review of 2026-11-27 (e): asp gls runs the bench under its capture wrapper first; a
    refused report fold there is the bench's error, said so, never "the RTL testbench fails
    under the capture wrapper"."""
    import shutil
    import subprocess

    from agentsparse.flow import params
    from agentsparse.verify import gls

    if shutil.which("yosys") is None and not rtl.tool_path("yosys"):
        pytest.skip("yosys not available")
    root = tmp_path / "g"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "tb" / "reg1").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "study.toml").write_text('[study]\nname = "g"\ntop = "reg1"\n')
    (root / "model" / "config.py").write_text("PARAMS = {}\n")
    (root / "hw" / "rtl" / "reg1.sv").write_text(
        "module reg1 (input logic clk, input logic rst_n, input logic d, output logic q);\n"
        "  always_ff @(posedge clk) q <= rst_n ? d : 1'b0;\nendmodule\n")
    (root / "tb" / "reg1" / "test_reg1.py").write_text(
        "import cocotb\nfrom agentsparse.flow.tb import report\n\n\n"
        "@cocotb.test()\nasync def test_a(dut):\n    report(vectors=4, max_err=0)\n\n\n"
        "@cocotb.test()\nasync def test_b(dut):\n    report(vectors=4, max_err=3)\n")
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    out = gls.run(root, record=False, echo=None, synth="yosys")
    assert out["ok"] is False
    assert out["error"].startswith("tb/reg1: report() calls disagree on max_err")
    assert "a bench error" in out["error"] and "capture wrapper" not in out["error"]


def test_a_declared_fold_folds_an_error_by_its_worst_and_refuses_what_it_can_tell_is_wrong():
    """Re-review of 2026-11-27 (N1): ("mean", 1) on max_err averaged the worst test away,
    "sum" on a fraction added ratios, a NaN weight gave a NaN result."""
    out, _ = tb.fold([{"max_err": 0.001, "fold": {"max_err": "max"}},
                      {"max_err": 0.5, "fold": {"max_err": "max"}}])
    assert out["max_err"] == 0.5
    out, _ = tb.fold([{"slack": [0.3, "ns"], "fold": {"slack": "min"}},
                      {"slack": [-0.1, "ns"], "fold": {"slack": "min"}}])
    assert out["slack"] == (-0.1, "ns")
    for unit in ("fraction", "ratio", "beats/cycle"):
        with pytest.raises(tb.ReportError, match="a ratio's unit"):
            tb.fold([{"eff": [0.9, unit], "fold": {"eff": "sum"}},
                     {"eff": [0.8, unit], "fold": {"eff": "sum"}}])
    for bad in (float("nan"), float("inf"), -1):
        with pytest.raises(tb.ReportError, match="finite weight >= 0"):
            tb.fold([{"e": 0.5, "fold": {"e": ["mean", 1]}},
                     {"e": 0.4, "fold": {"e": ["mean", bad]}}])
