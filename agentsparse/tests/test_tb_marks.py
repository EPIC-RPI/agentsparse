"""Transaction markers: `Bench.mark()` writes named cycles to the testbench report, which
are not metrics and come back from `run_cocotb` as `marks` (for windowing a waveform)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentsparse.flow import rtl, tb


def _bench() -> tb.Bench:
    return tb.Bench(SimpleNamespace(clk=object(), rst_n=object()), period_ns=10)


def test_mark_with_a_stamp_writes_the_report(tmp_path, monkeypatch):
    report = tmp_path / "tb_report.jsonl"
    monkeypatch.setenv(tb.ENV, str(report))
    bench = _bench()
    assert bench.mark("first transfer", cycle=12) == 12
    tb.report(cycles=40, elems=10)
    bench.mark("first output", cycle=13)
    got = tb.marks(report)
    assert got == [{"mark": "first transfer", "cycle": 12, "time_ns": 125.0, "period_ns": 10},
                   {"mark": "first output", "cycle": 13, "time_ns": 135.0, "period_ns": 10}]
    assert bench.marks == got
    # markers are not metrics: the record sees only the report() line
    assert tb.summarize(tb.read(report)) == {"cycles": 40, "cycles_per_elem": 4.0}


def test_mark_outside_the_flow_is_a_noop_on_disk(tmp_path, monkeypatch):
    monkeypatch.delenv(tb.ENV, raising=False)
    bench = _bench()
    bench.mark("x", cycle=3)
    assert bench.marks[0]["cycle"] == 3 and not list(tmp_path.iterdir())


HAVE_SIM = rtl.sim_tools()["ok"]  # site config or PATH, as the flow finds them


@pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb not available")
def test_run_cocotb_returns_marks(tmp_path):
    """A real cocotb run: a mark taken live and one from a stamp reach run_cocotb."""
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
        "import cocotb\nfrom cocotb.triggers import ClockCycles\n"
        "from agentsparse.flow.tb import Bench\n\n\n@cocotb.test()\nasync def test_a(dut):\n"
        "    bench = Bench(dut)\n    await bench.start(idle={'d': 0})\n"
        "    await ClockCycles(bench.clk, 5)\n    bench.mark('live')\n"
        "    bench.mark('stamped', cycle=2)\n")
    srcs = [root / "hw" / "rtl" / "reg1.sv"]
    r = rtl.run_cocotb(root, "reg1", srcs, [root / "hw" / "rtl" / "gen"], tmp_path / "b", {})
    assert r["ok"], r.get("log_tail") or r.get("error")
    names = [m["mark"] for m in r["marks"]]
    assert names == ["live", "stamped"]
    live = r["marks"][0]
    assert live["cycle"] >= 5 and live["time_ns"] // 10 == live["cycle"]
    assert "mark" not in r["throughput"]
