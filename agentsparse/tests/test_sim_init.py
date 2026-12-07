"""Random initial state in every simulation: a register without reset, a never-written
memory word and an 'x assignment must not read as zero (agentsparse.hwtools.sim_init)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentsparse.hwtools import sim_init
from agentsparse.hwtools.site import tool_path

needs_sim = pytest.mark.skipif(
    any(tool_path(t) is None for t in ("verilator", "cocotb-config", "make")),
    reason="Verilator/cocotb not installed")

NORESET_SV = """\
module noreset (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [ 1:0] sel,
    output logic [31:0] reg_q_out,
    output logic [31:0] mem_out,
    output logic [31:0] x_out
);
  logic [31:0] reg_q;
  logic [31:0] mem[4];
  always_ff @(posedge clk) reg_q <= reg_q;
  always_comb begin
    case (sel)
      2'd0:    x_out = 32'd0;
      default: x_out = 'x;
    endcase
  end
  assign reg_q_out = reg_q;
  assign mem_out   = mem[sel];
  /* verilator lint_off UNUSEDSIGNAL */
  wire unused = rst_n;
  /* verilator lint_on UNUSEDSIGNAL */
endmodule
"""

NORESET_TB = """\
import json
import os

import cocotb
from cocotb.triggers import Timer


@cocotb.test()
async def test_peek(dut):
    dut.sel.value = 1
    dut.rst_n.value = 1
    dut.clk.value = 0
    await Timer(1, unit="ns")
    out = {k: int(getattr(dut, k).value) for k in ("reg_q_out", "mem_out", "x_out")}
    with open(os.environ["PEEK_OUT"], "w") as fh:
        json.dump(out, fh)
"""


def test_initial_state_defaults_and_seed() -> None:
    s = sim_init.initial_state({})
    assert s["mode"] == "random" and s["seed"] == 1
    assert "--x-initial" in s["compile_args"] and "unique" in s["compile_args"]
    assert s["plusargs"] == ["+verilator+rand+reset+2", "+verilator+seed+1"]
    assert "ASP_SEED=1 reproduces" in s["note"]
    s = sim_init.initial_state({"ASP_SEED": "17"})
    assert s["plusargs"][-1] == "+verilator+seed+17" and "ASP_RAND_SEED=17" in s["make_vars"]
    z = sim_init.initial_state({"ASP_X_INIT": "zero"})
    assert z["plusargs"] == [] and "invisible" in z["note"]


@pytest.mark.parametrize("env", [{"ASP_SEED": "0"}, {"ASP_SEED": "-3"}, {"ASP_SEED": "x"},
                                 {"ASP_X_INIT": "ones"}])
def test_initial_state_refuses(env: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        sim_init.initial_state(env)


def test_stale_build_is_removed_when_flags_change(tmp_path: Path) -> None:
    mk = tmp_path / "x.mk"
    mk.write_text("A = 1\n")
    build = tmp_path / "sim_build"
    rnd, zero = sim_init.initial_state({}), sim_init.initial_state({"ASP_X_INIT": "zero"})
    assert sim_init.invalidate_stale_build(build, mk, rnd) is False
    (build / "Vtop").write_text("compiled")
    assert sim_init.invalidate_stale_build(build, mk, rnd) is False
    assert (build / "Vtop").exists()
    assert sim_init.invalidate_stale_build(build, mk, zero) is True
    assert not (build / "Vtop").exists()
    (tmp_path / "old_build").mkdir()  # compiled before stamps existed
    assert sim_init.invalidate_stale_build(tmp_path / "old_build", mk, rnd) is True


def _peek(tmp_path: Path, env: dict[str, str]) -> dict[str, int]:
    import json

    from agentsparse.harness.lib import cocotb_run

    src = tmp_path / "noreset.sv"
    src.write_text(NORESET_SV)
    (tmp_path / "test_noreset.py").write_text(NORESET_TB)
    out = tmp_path / f"peek_{len(list(tmp_path.glob('peek_*')))}.json"
    v = cocotb_run.run(top="noreset", sources=[src], test_module="test_noreset",
                       test_dir=tmp_path, build_dir=tmp_path / "build",
                       env={**env, "PEEK_OUT": str(out)})
    assert v["ok"], v.get("log_tail") or v.get("error")
    assert v["note"] == sim_init.initial_state(env)["note"]
    return json.loads(out.read_text())


@needs_sim
def test_harness_runner_randomises_registers_memories_and_x(tmp_path: Path) -> None:
    one = _peek(tmp_path, {"ASP_SEED": "1"})
    again = _peek(tmp_path, {"ASP_SEED": "1"})
    other = _peek(tmp_path, {"ASP_SEED": "2"})
    zero = _peek(tmp_path, {"ASP_X_INIT": "zero"})
    assert all(v != 0 for v in one.values()), one  # 2**-32 chance each of a false alarm
    assert one == again, "the same seed must reproduce the same initial state"
    assert one["reg_q_out"] != other["reg_q_out"] and one["mem_out"] != other["mem_out"]
    assert zero == {"reg_q_out": 0, "mem_out": 0, "x_out": 0}


@needs_sim
def test_flow_runner_randomises_and_notes_the_seed(tmp_path: Path, monkeypatch) -> None:
    import json

    from agentsparse.flow import rtl

    root = tmp_path / "study"
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "tb" / "noreset").mkdir(parents=True)
    (root / "model").mkdir()
    src = root / "hw" / "rtl" / "noreset.sv"
    src.write_text(NORESET_SV)
    (root / "tb" / "noreset" / "test_noreset.py").write_text(NORESET_TB)
    out = tmp_path / "peek.json"
    monkeypatch.setenv("PEEK_OUT", str(out))
    monkeypatch.setenv("ASP_SEED", "5")
    r = rtl.run_cocotb(root, "noreset", [src], [], root / "build", {})
    assert r["ok"], r.get("log_tail") or r.get("error")
    assert any("sim seed 5 (ASP_SEED=5 reproduces)" in n for n in r["notes"])
    assert all(v != 0 for v in json.loads(out.read_text()).values())
    monkeypatch.setenv("ASP_X_INIT", "zero")  # same build dir: must recompile, not reuse
    r = rtl.run_cocotb(root, "noreset", [src], [], root / "build", {})
    assert r["ok"] and json.loads(out.read_text()) == {"reg_q_out": 0, "mem_out": 0,
                                                         "x_out": 0}


@needs_sim
def test_random_x_fails_the_planted_gls_fixture_in_rtl_simulation(tmp_path: Path,
                                                                  monkeypatch) -> None:
    """The gls fixture's default arm assigns 'x: two-state zero start hid it from RTL
    simulation; with random X values the module's own testbench fails on it."""
    import shutil

    from agentsparse.flow import params, rtl

    fixture = Path(__file__).parent / "fixtures" / "verify" / "sim_synth_mismatch"
    root = tmp_path / "study"
    shutil.copytree(fixture, root)
    srcs = rtl.sources(root)
    gen = root / "hw" / "rtl" / "gen"
    values = params.base(root)
    monkeypatch.setenv("ASP_X_INIT", "zero")
    assert rtl.run_cocotb(root, "code_select", srcs, [gen], root / "build", values)["ok"]
    monkeypatch.setenv("ASP_X_INIT", "random")
    r = rtl.run_cocotb(root, "code_select", srcs, [gen], root / "build", values)
    assert r["ok"] is False and "sel 3" in r.get("log_tail", "")


def test_build_stamp_follows_the_source_list_and_content(tmp_path: Path) -> None:
    mk = tmp_path / "x.mk"
    mk.write_text("A = 1\n")
    init = sim_init.initial_state({})
    a, b = tmp_path / "a.sv", tmp_path / "b.sv"
    a.write_text("module a; endmodule\n")
    b.write_text("module b; endmodule\n")
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "params.svh").write_text("localparam int K = 4;\n")

    def stamp(srcs: list[Path]) -> str:
        return sim_init.build_stamp(mk, init, srcs, [gen])

    base = stamp([a, b])
    assert stamp([a, b]) == base  # nothing changed: the model is reused
    assert stamp([a]) != base  # a source left the list
    assert stamp([a, b, tmp_path / "c.sv"]) != base  # one added (missing on disk, too)
    b.write_text("module b; wire w; endmodule\n")
    changed = stamp([a, b])
    assert changed != base  # content, whatever the mtime says
    os.utime(b, (0, 0))
    assert stamp([a, b]) == changed  # mtime alone does not matter
    (gen / "params.svh").write_text("localparam int K = 8;\n")
    assert stamp([a, b]) != changed  # an included header, which make does not track
    (gen / "notes.txt").write_text("not a header\n")
    assert stamp([a, b]) == sim_init.build_stamp(mk, init, [a, b], [gen])


def test_stale_build_is_removed_when_a_source_leaves_the_list(tmp_path: Path) -> None:
    mk = tmp_path / "x.mk"
    mk.write_text("A = 1\n")
    init = sim_init.initial_state({})
    a, b = tmp_path / "a.sv", tmp_path / "b.sv"
    a.write_text("module a; endmodule\n")
    b.write_text("module b; endmodule\n")
    build = tmp_path / "sim_build"
    assert sim_init.invalidate_stale_build(build, mk, init, [a, b]) is False
    (build / "Vtop").write_text("compiled from a and b")
    assert sim_init.invalidate_stale_build(build, mk, init, [a, b]) is False
    assert sim_init.invalidate_stale_build(build, mk, init, [a]) is True
    assert not (build / "Vtop").exists()


HDR_SV = """\
`include "val.svh"
module hdr (
    input  logic        clk,
    output logic [31:0] val_out
);
  assign val_out = VAL;
  /* verilator lint_off UNUSEDSIGNAL */
  wire unused = clk;
  /* verilator lint_on UNUSEDSIGNAL */
endmodule
"""

HDR_TB = """\
import os

import cocotb
from cocotb.triggers import Timer


@cocotb.test()
async def test_val(dut):
    dut.clk.value = 0
    await Timer(1, unit="ns")
    assert int(dut.val_out.value) == int(os.environ["EXPECT_VAL"])
"""


@needs_sim
def test_flow_rebuilds_when_an_included_header_changes(tmp_path: Path, monkeypatch) -> None:
    """cocotb's make only tracks the listed sources: a regenerated header in the include
    directory left the old model running until the stamp covered it."""
    from agentsparse.flow import rtl

    root = tmp_path / "study"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "tb" / "hdr").mkdir(parents=True)
    src = root / "hw" / "rtl" / "hdr.sv"
    src.write_text(HDR_SV)
    gen = root / "hw" / "rtl" / "gen"
    (gen / "val.svh").write_text("localparam logic [31:0] VAL = 32'd7;\n")
    (root / "tb" / "hdr" / "test_hdr.py").write_text(HDR_TB)
    monkeypatch.setenv("EXPECT_VAL", "7")
    r = rtl.run_cocotb(root, "hdr", [src], [gen], root / "build", {})
    assert r["ok"], r.get("log_tail") or r.get("error")
    (gen / "val.svh").write_text("localparam logic [31:0] VAL = 32'd9;\n")
    monkeypatch.setenv("EXPECT_VAL", "9")
    r = rtl.run_cocotb(root, "hdr", [src], [gen], root / "build", {})
    assert r["ok"], r.get("log_tail") or r.get("error")
    assert rtl.run_cocotb(root, "hdr", [], [gen], root / "build", {})["ok"] is False


WARN_SV = """\
module warn1 (input logic clk, input logic rst_n, input logic [3:0] a, output logic y);
  assign y = a;  // 4 bits into 1: Verilator WIDTHTRUNC, fatal (S11)
endmodule
"""
WARN_TB = """\
import cocotb


@cocotb.test()
async def t(dut):
    pass
"""


@needs_sim
def test_a_build_that_failed_lint_is_not_reused_by_the_next_run(tmp_path: Path) -> None:
    """A Verilator warning stops Verilator after it wrote part of the build directory; the
    stamp was already in place, so the next run with the same sources used to find the
    directory current, skip Verilator and pass with the warning unseen."""
    from agentsparse.flow import rtl

    root = tmp_path / "study"
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "tb" / "warn1").mkdir(parents=True)
    src = root / "hw" / "rtl" / "warn1.sv"
    src.write_text(WARN_SV)
    (root / "tb" / "warn1" / "test_warn1.py").write_text(WARN_TB)
    for attempt in (1, 2):
        r = rtl.run_cocotb(root, "warn1", [src], [], root / "build", {})
        assert r["ok"] is False and "no results.xml" in r.get("error", ""), \
            f"run {attempt}: {r.get('error') or 'passed'}"


def test_parse_seeds() -> None:
    assert sim_init.parse_seeds("3") == [1, 2, 3]
    assert sim_init.parse_seeds("2-4") == [2, 3, 4]
    assert sim_init.parse_seeds("5, 1,1-2") == [5, 1, 2]
    assert sim_init.parse_seeds(None) == [] and sim_init.parse_seeds("") == []
    for bad in ("0", "1,0", "x", "3-a", "-2"):
        with pytest.raises(ValueError):
            sim_init.parse_seeds(bad)


def test_run_seeds_runs_every_seed_and_names_the_failing_ones() -> None:
    seen: list[str] = []

    def one(env: dict[str, str]) -> dict:
        seed = env["ASP_SEED"]
        seen.append(seed)
        note = f"random initial state (registers, memories, 'x), sim seed {seed} (x)"
        if seed in ("2", "4"):
            return {"ok": False, "tests": 3, "passed": 2, "failed": 1,
                    "failures": [{"test": "t.a", "message": "boom"}], "notes": [note],
                    "log_tail": f"log {seed}"}
        return {"ok": True, "tests": 3, "passed": 3, "failed": 0, "failures": [],
                "throughput": {"cycles": 10 * int(seed)}, "notes": [note, "other"]}

    r = sim_init.run_seeds(one, [1, 2, 3, 4])
    assert seen == ["1", "2", "3", "4"]
    assert r["ok"] is False and r["failed_seeds"] == [2, 4] and r["seeds"] == [1, 2, 3, 4]
    assert r["throughput"] == {"cycles": 10}  # the first seed's metrics
    assert r["failures"] == [{"test": "t.a [ASP_SEED=2]", "message": "boom"}]
    assert r["log_tail"] == "log 2"
    assert any("FAILED on seed(s) 2, 4" in n for n in r["notes"]) and "other" in r["notes"]
    assert not any("sim seed 1 (" in n for n in r["notes"])
    ok = sim_init.run_seeds(lambda env: one({"ASP_SEED": "3"}), [1, 3])
    assert ok["ok"] and any("every seed passed" in n for n in ok["notes"])
