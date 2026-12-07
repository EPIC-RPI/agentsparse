"""Stream checkers on the ports of the module a bench drives (``verify/portchk``), in every
``flow.rtl.run_cocotb`` run, and the assertion switch that waits for the first reset edge.

Before, the live checkers sat only behind library cells with a property file, so a
hand-written bench that dropped valid before ready passed whenever no library FIFO was
behind the port (found in a sparse-attention study, 2026-11-24: three of four such
benches passed). The planted violations below pass with ``port_checks=False`` and fail with it."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.flow import params, rtl
from agentsparse.verify import portchk

HAVE_SIM = rtl.sim_tools()["ok"]
needs_sim = pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb simulator absent")

GRAMMAR = """// Module:     pt
// Function:   One register stage on a stream.
// Golden:     none
// Latency:    1 cycle
// Interfaces: in [stream]: in_valid, in_ready, in_data;
//             out [stream]: out_valid, out_ready, out_data
// Parameters: W
"""
PROSE = """// Module:     pt
// Function:   One register stage on a stream.
// Interfaces: in (in_valid / in_ready / in_data) and out (out_valid / out_ready / out_data)
"""
STAGE = """
module pt (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [7:0] in_data,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [7:0] out_data
);
  logic [7:0] data_q;
  logic [2:0] cnt_q;  // transfers taken, saturating at 3
  assign in_ready = !out_valid || out_ready;
  assign out_data = BUG ? (out_ready ? data_q : 8'd0) : data_q;
  always_ff @(posedge clk) begin
    if (!rst_n) out_valid <= 1'b0;
    else if (in_ready) out_valid <= in_valid;
    if (in_ready && in_valid) data_q <= in_data;
    if (!rst_n) cnt_q <= '0;
    else if (in_ready && in_valid && cnt_q != 3'd3) cnt_q <= cnt_q + 1'b1;
  end
  always_comb a_cnt_small : assert (cnt_q <= 3'd3);  // false only on random start values
endmodule
"""

BENCH = '''
import os
import random

import cocotb
from cocotb.triggers import FallingEdge

from agentsparse.flow.tb import Bench

IDLE = {"in_valid": 0, "in_data": 0, "out_ready": 0}


@cocotb.test()
async def t1_stream(dut):
    if os.environ.get("PT_NO_RESET") == "1":
        return
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = random.Random(3)
    items = [rng.randrange(256) for _ in range(12)]
    sink = cocotb.start_soon(bench.receive("out", len(items), stall_p=0.4, rng=rng))
    await bench.send("in", items, idle_p=0.3, rng=rng)
    got, _ = await sink
    assert [g["data"] for g in got] == items


@cocotb.test()
async def t2_withdraw(dut):
    """A hand-written source that drops valid before ready (the bench's own bug)."""
    if os.environ.get("PT_WITHDRAW") != "1":
        return
    bench = Bench(dut, protocol=False)
    await bench.start(idle=IDLE)
    dut.in_valid.value = 1
    dut.in_data.value = 5
    await FallingEdge(dut.clk)  # taken: the stage fills, out_ready stays low
    dut.in_data.value = 6
    await FallingEdge(dut.clk)  # offered, not taken
    dut.in_valid.value = 0  # withdrawn before ready
    for _ in range(3):
        await FallingEdge(dut.clk)


@cocotb.test()
async def t3_no_reset(dut):
    if os.environ.get("PT_NO_RESET") != "1":
        return
    from cocotb.clock import Clock
    dut.rst_n.value = 1
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for _ in range(3):
        await FallingEdge(dut.clk)
'''


def _study(tmp_path: Path, *, header: str = GRAMMAR, bug: int = 0,
           extra_toml: str = "") -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "tb" / "pt").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "pt"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        'baseline = "none"\n' + extra_toml)
    (root / "model" / "config.py").write_text(
        'PARAMS = {"W": 8}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    (root / "hw" / "rtl" / "pt.sv").write_text(
        header + STAGE.replace("BUG ?", f"{bug} ?"))
    (root / "tb" / "pt" / "test_pt.py").write_text(BENCH)
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    return root


def _run(root: Path, *, env: dict[str, str] | None = None, port_checks: bool = True,
         build: str = "build") -> dict:
    return rtl.run_cocotb(root, "pt", rtl.sources(root), [root / "hw" / "rtl" / "gen"],
                          root / build, {}, extra_env=env or {}, port_checks=port_checks)


# ── what is bound (no simulator) ────────────────────────────────────────────────────────


def test_streams_from_the_interfaces_tag(tmp_path):
    root = _study(tmp_path)
    pl = portchk.plan(root, "pt", rtl.sources(root))
    assert pl.source == "interfaces" and pl.assert_ctl and not pl.missing
    assert [(s.name, s.direction, s.valid, s.ready, s.fields) for s in pl.streams] == [
        ("in", "in", "in_valid", "in_ready", ["in_data"]),
        ("out", "out", "out_valid", "out_ready", ["out_data"])]
    text = portchk.bind_text(pl)
    assert ("bind pt asp_stream_in_chk #(.W($bits({in_data}))) u_asp_port_in (.clk(clk), "
            ".rst_n(rst_n), .valid(in_valid), .ready(in_ready), .data({in_data}));") in text
    assert ".RESET_LOW(1'b1)) u_asp_port_out" in text
    assert "bind pt asp_sim_assert_ctl u_asp_sim_ctl (.clk(clk), .rst_n(rst_n));" in text


def test_streams_from_port_names_for_a_free_prose_header():
    ports = [("clk", "input"), ("rst_n", "input"), ("in_valid", "input"),
             ("in_ready", "output"), ("in_data", "input"), ("in_hdr_valid", "input"),
             ("in_hdr_ready", "output"), ("in_hdr_len", "input"), ("m_arvalid", "output"),
             ("m_arready", "input"), ("m_araddr", "output"), ("m_arlen", "output"),
             ("list_push_valid", "input"), ("list_ready", "output"), ("x_valid", "output"),
             ("x_ready", "output")]
    got = {s.name: (s.direction, s.fields) for s in portchk.from_ports(ports)}
    # in_hdr_* belong to the longer stem; list_* is no pair; x_ready has x_valid's direction
    assert got == {"in": ("in", ["in_data"]), "in_hdr": ("in", ["in_hdr_len"]),
                   "m_ar": ("out", ["m_araddr", "m_arlen"])}


def test_free_prose_header_falls_back_to_the_port_names(tmp_path):
    pl = portchk.plan(_study(tmp_path, header=PROSE), "pt", [])
    assert pl.source == "ports" and [s.name for s in pl.streams] == ["in", "out"]


def test_interfaces_none_binds_no_stream_but_keeps_the_switch(tmp_path):
    root = _study(tmp_path, header="// Module: pt\n// Interfaces: none\n")
    pl = portchk.plan(root, "pt", [])
    assert pl.streams == [] and pl.assert_ctl
    assert "u_asp_port_" not in portchk.bind_text(pl)


def test_waivers_need_a_reason_and_an_existing_stream(tmp_path):
    toml = ('\n[sim]\nstream_waivers = [\n'
            '  { module = "pt", stream = "in", reason = "the bench probes a withdrawn offer" },\n'
            '  { module = "pt", stream = "out", check = "reset_low", reason = "a wire" },\n'
            '  { module = "pt", stream = "nope", reason = "x" },\n'
            '  { module = "pt", stream = "out" },\n'
            '  { module = "other", stream = "in", reason = "not this module" },\n]\n')
    pl = portchk.plan(_study(tmp_path, extra_toml=toml), "pt", [])
    assert [s.name for s in pl.streams] == ["out"]
    assert pl.no_reset_low == {"out"}
    assert ".RESET_LOW(1'b0)) u_asp_port_out" in portchk.bind_text(pl)
    note = pl.note()
    assert "WAIVED in: the bench probes a withdrawn offer" in note
    assert "WAIVED out reset_low: a wire" in note
    assert "waiver not in force: pt.nope: pt has no stream 'nope'" in note
    assert "waiver not in force: pt.out has no reason" in note


def test_a_stream_the_property_file_checks_is_left_to_it(tmp_path):
    root = _study(tmp_path)
    (root / "hw" / "fv").mkdir(parents=True)
    (root / "hw" / "fv" / "pt_props.sv").write_text(
        "// asp_stream_out_chk #(.RESET_LOW(1'b0)) u (.valid(in_valid))  is a comment\n"
        "module pt_props (input logic clk);\n  asp_stream_out_chk #(.W(8), .RESET_LOW(1'b0))"
        " u_out (.clk, .rst_n, .valid(out_valid), .ready(out_ready), .data(out_data));\n"
        "endmodule\n")
    pl = portchk.plan(root, "pt", [])
    assert [s.name for s in pl.streams] == ["in"] and pl.by_props == ["out"]


def test_no_clock_or_reset_port_binds_nothing(tmp_path):
    root = _study(tmp_path)
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + '\n[prove]\nreset = "rst_q"\n')
    pl = portchk.plan(root, "pt", [])
    assert pl.missing == "no reset port rst_q" and portchk.bind_text(pl) == ""
    assert "none on pt (no reset port rst_q)" in pl.note()


def test_active_high_reset_from_the_prove_table(tmp_path):
    root = _study(tmp_path, header=GRAMMAR)
    sv = root / "hw" / "rtl" / "pt.sv"
    sv.write_text(sv.read_text().replace("rst_n", "rst"))
    (root / "study.toml").write_text((root / "study.toml").read_text()
                                     + '\n[prove]\nreset = "!rst"\n')
    text = portchk.bind_text(portchk.plan(root, "pt", []))
    assert ".rst_n(!rst)" in text


def test_explain_names_the_stream_and_the_rule():
    log = ("[45000] %Error: asp_stream_in_chk.sv:58: Assertion failed in "
           "pt.u_asp_port_in.m_valid_held: 'assert' failed.")
    why = portchk.explain(log, "pt")
    assert "port stream 'in' of pt at 45 ns: m_valid_held" in why
    assert "dropped valid before ready" in why and "stream_waivers" in why
    assert portchk.explain("%Error: something else", "pt") is None


# ── in simulation ───────────────────────────────────────────────────────────────────────


@needs_sim
def test_a_correct_bench_passes_and_the_note_names_the_checkers(tmp_path):
    root = _study(tmp_path)
    r = _run(root)
    assert r["ok"], r.get("log_tail") or r.get("error")
    note = "; ".join(r["notes"])
    assert "port stream checkers on in (in), out (out)" in note
    assert "assertions on from the first reset edge" in note


@needs_sim
def test_a_bench_that_withdraws_valid_fails_on_the_port_checker(tmp_path):
    root = _study(tmp_path)
    old = _run(root, env={"PT_WITHDRAW": "1"}, port_checks=False, build="b_off")
    assert old["ok"], "without the port checkers the planted bench bug passes"
    r = _run(root, env={"PT_WITHDRAW": "1"})
    assert not r["ok"]
    assert "port stream 'in' of pt" in r["error"] and "m_valid_held" in r["error"]


@needs_sim
def test_the_waiver_lets_the_deliberate_violation_pass_and_says_so(tmp_path):
    toml = ('\n[sim]\nstream_waivers = [{ module = "pt", stream = "in", '
            'reason = "t2 offers and withdraws on purpose" }]\n')
    root = _study(tmp_path, extra_toml=toml)
    r = _run(root, env={"PT_WITHDRAW": "1"})
    assert r["ok"], r.get("log_tail") or r.get("error")
    assert any("WAIVED in: t2 offers and withdraws on purpose" in n for n in r["notes"])


@needs_sim
def test_a_module_that_changes_its_payload_while_stalled_fails(tmp_path):
    """The module's own half: out_data = out_ready ? data_q : 0 (S6); the bench stalls."""
    root = _study(tmp_path, bug=1)
    r = _run(root, env={"ASP_SEED": "1"}, port_checks=True)
    assert not r["ok"]
    # Bench's own monitor or the bound checker: either way the run fails at the stall
    assert "payload" in (r.get("error") or "") + str(r.get("failures"))


@needs_sim
def test_assertions_wait_for_the_first_reset_edge(tmp_path):
    """a_cnt_small is false only for random start values of cnt_q (it saturates at 3 and
    resets to 0). Without the switch some seed fails before the reset; with it none."""
    root = _study(tmp_path)
    failed_without = []
    for seed in ("1", "2", "3", "4"):  # the seed is a run-time argument: one build each
        r = _run(root, env={"ASP_SEED": seed}, build="b_on")
        assert r["ok"], f"seed {seed}: " + str(r.get("log_tail") or r.get("error"))
        off = _run(root, env={"ASP_SEED": seed}, port_checks=False, build="b_off")
        if not off["ok"]:
            failed_without.append(seed)
    assert failed_without, "no seed started cnt_q above 3: the test shows nothing"


@needs_sim
def test_a_run_whose_reset_never_comes_says_nothing_was_checked(tmp_path):
    root = _study(tmp_path)
    r = _run(root, env={"PT_NO_RESET": "1"})
    assert any(n.startswith("NO ASSERTION CHECKED") for n in r["notes"]), r["notes"]
