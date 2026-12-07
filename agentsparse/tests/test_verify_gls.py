"""asp gls: netlist port parsing, capture and replay plumbing, and the planted mismatch."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentsparse.hwtools.site import tool_path
from agentsparse.verify import gls, replay
from agentsparse.verify import netlist as nl

FIXTURE = Path(__file__).parent / "fixtures" / "verify" / "sim_synth_mismatch"

VIVADO_STYLE = """`timescale 1 ps / 1 ps
(* NotValidForBitStream *)
module top
   (clk,
    rst_n,
    in_data,
    out_acc);
  input clk;
  input rst_n;
  input [7:0]in_data;
  output [19:0]out_acc;
  wire \\a[0]_i_1_n_0 ;
  FDRE \\acc_reg[0]  (.C(clk), .CE(1'b1), .D(in_data[0]), .Q(out_acc[0]), .R(1'b0));
  LUT2 #(.INIT(4'h8)) g (.I0(clk), .I1(rst_n), .O(x));
endmodule
"""

YOSYS_STYLE = """module top(clk, rst_n, in_data, out_acc);
  input clk;
  wire clk;
  input rst_n;
  input [7:0] in_data;
  output [19:0] out_acc;
  reg [19:0] out_acc;
endmodule
"""


@pytest.mark.parametrize("text", [VIVADO_STYLE, YOSYS_STYLE])
def test_ports_from_netlists(text: str) -> None:
    ports = nl.ports(text, "top")
    assert [(p.name, p.direction, p.width) for p in ports] == [
        ("clk", "input", 1), ("rst_n", "input", 1), ("in_data", "input", 8),
        ("out_acc", "output", 20)]


def test_primitive_counts() -> None:
    assert nl.primitive_counts(VIVADO_STYLE) == {"FDRE": 1, "LUT2": 1}


def test_capture_wrapper_renames_the_top(tmp_path: Path) -> None:
    src = tmp_path / "top.sv"
    src.write_text("module top (input logic clk, input logic rst_n, input logic [7:0] in_data,"
                   " output logic [19:0] out_acc);\nendmodule\n")
    ports = nl.ports(VIVADO_STYLE, "top")
    files = replay.capture_sources([src], "top", ports, tmp_path / "cap")
    names = [f.name for f in files]
    assert names == ["top__rtl.sv", "top.sv"]
    assert "module top__rtl" in files[0].read_text()
    wrapper = files[1].read_text()
    assert "top__rtl u_rtl (.*);" in wrapper and "always @(posedge clk)" in wrapper
    assert "{rst_n, in_data}, {out_acc}" in wrapper


def test_first_compared_and_verdict() -> None:
    ports = nl.ports(VIVADO_STYLE, "top")
    ins, outs = replay.split(ports, "clk")
    # inputs {rst_n, in_data}: 9 bits -> 3 hex digits; rst_n is the top bit
    rows = [("1ff", "00000"), ("0ff", "00000"), ("1aa", "00000"), ("1aa", "000aa")]
    assert replay.first_compared(rows, ins, "rst_n") == 2
    assert replay.first_compared(rows, ins, None) == 0
    out = ("ASP_GLS_MISMATCH cycle=3 got=000ab want=000aa\n"
           "ASP_GLS_DONE cycles=2 mismatches=1\n")
    v = replay.verdict(out, outs)
    assert not v["ok"] and v["mismatched_cycles"] == 1
    assert v["mismatches"][0] == {"cycle": 3, "ports": [
        {"port": "out_acc", "got": "0xab", "want": "0xaa"}]}
    assert replay.verdict("ASP_GLS_DONE cycles=5 mismatches=0", outs)["ok"]
    assert "error" in replay.verdict("nothing", outs)


def test_combinational_top_is_refused() -> None:
    ports = [nl.Port("a", "input", 4), nl.Port("y", "output", 4)]
    with pytest.raises(ValueError, match="clock port"):
        replay.split(ports, "clk")


needs_sim = pytest.mark.skipif(
    any(tool_path(t) is None for t in ("verilator", "cocotb-config", "make", "yosys")),
    reason="Verilator/cocotb/yosys not installed")


def _study(tmp_path: Path, fixed: bool) -> Path:
    study = tmp_path / "study"
    shutil.copytree(FIXTURE, study)
    if fixed:
        sv = study / "hw" / "rtl" / "code_select.sv"
        sv.write_text(sv.read_text().replace("default: y_d = 'x;", "default: y_d = '0;"))
    return study


@needs_sim
def test_gls_yosys_catches_the_planted_mismatch(tmp_path: Path, monkeypatch) -> None:
    # The planted 'x now fails RTL simulation itself under the default random initial
    # state (tests/test_sim_init.py); gls is shown on the two-state zero start that hid it.
    monkeypatch.setenv("ASP_X_INIT", "zero")
    study = _study(tmp_path, fixed=False)
    result = gls.run(study, synth="yosys", echo=None)
    assert result["ok"] is False and result["synth"] == "yosys"
    assert result["metrics"]["mismatched_cycles"][0] > 0
    assert all(d["port"] == "y_q" for m in result["mismatches"] for d in m["ports"])
    from agentsparse import results

    rec = results.load(study)[-1]
    assert rec["tier"] == "sim_gate" and rec["metrics"]["bit_exact"]["value"] is False
    assert rec["metrics"]["vectors"]["value"] == 200
    assert "seed 1" in rec["note"]
    _the_trace_shows_the_mismatch(result)


def _the_trace_shows_the_mismatch(result) -> None:
    """A mismatch leaves a VCD and the asp trace command that shows its first cycle: the
    netlist's out_v and the RTL's want_v differ there."""
    from agentsparse.flow import trace

    t = result["trace"]
    assert Path(t["vcd"]).is_file() and t["command"].startswith("asp trace ")
    tab = trace.read(t["vcd"], around=f"{t['time_ns']}ns", window=2,
                     scope=replay.TB_TOP, signals="out_v,want_v")
    vals = {s["name"].split(".")[-1]: s["values"] for s in tab["signals"]}
    focus = tab["cycles"].index(tab["focus"])
    assert vals["out_v"][focus] != vals["want_v"][focus]


@needs_sim
def test_gls_yosys_passes_once_fixed(tmp_path: Path) -> None:
    study = _study(tmp_path, fixed=True)
    result = gls.run(study, synth="yosys", record=False, echo=None)
    assert result["ok"] is True, result.get("mismatches") or result.get("error")
    assert result["metrics"]["cycles_replayed"][0] == 400


@pytest.mark.skipif(tool_path("vivado") is None or tool_path("verilator") is None,
                    reason="Vivado (xsim) or Verilator not installed")
def test_gls_vivado_catches_the_planted_mismatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ASP_X_INIT", "zero")  # as above: RTL simulation alone now fails it
    study = _study(tmp_path, fixed=False)
    result = gls.run(study, synth="vivado", record=False, echo=None)
    assert result["ok"] is False and result["sim"] == "xsim"
    assert result["metrics"]["mismatched_cycles"][0] > 0
    _the_trace_shows_the_mismatch(result)
