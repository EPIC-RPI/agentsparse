"""``asp sim`` (one bench, a test filter that survives the makefile's shell, a VCD of
a failing test) and ``asp trace`` (a waveform around one cycle, as a table)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.flow import params, rtl, sim, trace

HAVE_SIM = rtl.sim_tools()["ok"]
needs_sim = pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb simulator absent")

VCD = """$timescale 1ns $end
$scope module TOP $end
$scope module dut $end
$var wire 1 ! clk $end
$var wire 4 " count [3:0] $end
$var wire 1 # valid $end
$scope module u_sub $end
$var wire 2 $ st_q [1:0] $end
$upscope $end
$upscope $end
$upscope $end
$enddefinitions $end
#0
0!
b0 "
0#
b0 $
#5
1!
#7
b1 "
1#
#10
0!
#15
1!
#17
b10 "
b11 $
#20
0!
#25
1!
#27
bx "
0#
#30
0!
"""


def _vcd(tmp_path: Path) -> Path:
    p = tmp_path / "t.vcd"
    p.write_text(VCD)
    return p


def test_trace_table_around_a_cycle(tmp_path):
    t = trace.read(_vcd(tmp_path), around="end")
    assert t["scope"] == "TOP.dut" and t["cycles"] == [0, 1, 2] and t["focus"] == 2
    rows = {r["name"]: r["values"] for r in t["signals"]}
    # cycle k: the period after rising edge k (edges at 5, 15, 25 ns)
    assert rows == {"count": ["1", "2", "x"], "valid": ["1", "1", "0"]}  # no u_sub by default
    sub = trace.read(_vcd(tmp_path), around=0, window=1, signals="u_sub.*")
    assert [r["name"] for r in sub["signals"]] == ["u_sub.st_q"]
    assert sub["signals"][0]["values"] == ["0", "3"] and sub["cycles"] == [0, 1]
    at_time = trace.read(_vcd(tmp_path), around="18ns")  # inside the period after edge 1
    assert at_time["focus"] == 1
    text = "\n".join(trace.render(t))
    assert "2*" in text and "| x" in text  # the focus and a change marked


def test_trace_errors_name_what_is_missing(tmp_path):
    with pytest.raises(trace.TraceError, match="holds a signal named 'ck'"):
        trace.read(_vcd(tmp_path), clock="ck")
    fst = tmp_path / "w.fst"
    fst.write_bytes(b"\0")
    with pytest.raises(trace.TraceError, match="fst2vcd"):
        trace.read(fst)


def test_asp_trace_cli_json(tmp_path, capsys):
    assert cli.main(["trace", str(_vcd(tmp_path)), "--around", "-1", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["focus"] == 2 and doc["last_cycle"] == 2


def test_the_makefile_quotes_the_test_filter():
    mk = rtl.COCOTB_MK.read_text()
    assert "override COCOTB_TEST_FILTER := '" in mk and "$(value COCOTB_TEST_FILTER)" in mk


BENCH = '''import cocotb
from cocotb.triggers import ClockCycles

from agentsparse.flow.tb import Bench


async def _run(dut, n):
    bench = Bench(dut)
    await bench.start(idle={"d": 0})
    dut.d.value = 1
    await ClockCycles(bench.clk, n)
    return bench


@cocotb.test()
async def c11_first(dut):
    await _run(dut, 3)


@cocotb.test()
async def c12_second(dut):
    await _run(dut, 4)


@cocotb.test()
async def c2_fails(dut):
    await _run(dut, 6)
    assert int(dut.q.value) == 0, "q follows d"
'''


def _study(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "tb" / "reg1").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "reg1"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        'baseline = "none"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"W": 1}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    (root / "hw" / "rtl" / "reg1.sv").write_text(
        "module reg1 (input logic clk, input logic rst_n, input logic d, output logic q);\n"
        "  always_ff @(posedge clk) q <= rst_n ? d : 1'b0;\nendmodule\n")
    (root / "tb" / "reg1" / "test_reg1.py").write_text(BENCH)
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    return root


@needs_sim
def test_asp_sim_runs_one_bench_with_a_filter_holding_a_pipe(tmp_path, monkeypatch):
    """'c11_|c12_' used to reach bash unquoted ("c12_: command not found", no
    results.xml). Two tests run; nothing else does, and no record is written."""
    root = _study(tmp_path)
    monkeypatch.chdir(root)
    r = sim.run("reg1", test="c11_|c12_", echo=None)
    assert r["ok"] and r["tests"] == 2, r.get("log_tail") or r.get("error")
    assert "golden tests" in r["not_run"] and "matching 'c11_|c12_'" in r["ran"]
    assert not (root / "results" / "records.jsonl").exists()
    none = sim.run("reg1", test="^nothing$", echo=None)
    assert not none["ok"] and "no test of tb/reg1 matches" in none["error"]


@needs_sim
def test_asp_sim_trace_on_fail_writes_a_vcd_and_the_trace_command(tmp_path, monkeypatch):
    root = _study(tmp_path)
    monkeypatch.chdir(root)
    r = sim.run("reg1", trace_on_fail=True, echo=None)
    assert not r["ok"] and r["failed"] == 1 and r["failures"][0]["test"].endswith("c2_fails")
    assert r.get("trace") and Path(r["trace"]).is_file(), r.get("trace_error")
    assert r["trace_cmd"].startswith(f"asp trace {r['trace']} --around ")
    t = trace.read(r["trace"], around=r["trace_cmd"].rsplit(" ", 1)[1])
    rows = {x["name"]: x["values"] for x in t["signals"]}
    assert rows["q"][-1] == "1"  # what the failing assertion saw
    lines = sim.render(r)
    assert lines[0].startswith("SIM FAILED") and any("show it: asp trace" in ln for ln in lines)
