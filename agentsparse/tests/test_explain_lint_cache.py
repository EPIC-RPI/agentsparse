"""``asp synth explain`` (paths by instance and endpoint, logic vs route, shares; a link's
reports), the lint result cache, ``--set`` on the operator kernel-level points, the
yosys estimate's memory metrics and the 256-bin k-th scan under its properties."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsparse.flow import explain
from agentsparse.hwtools import vivado
from agentsparse.lint import tools as lint_tools


def _path(slack: float, src: str, dst: str, logic: float, route: float, levels: int) -> str:
    kind = "VIOLATED" if slack < 0 else "MET"
    return (f"Slack ({kind}) :        {slack:.3f}ns  (required time - arrival time)\n"
            f"  Source:                 {src}\n"
            "                            (rising edge-triggered cell FDRE clocked by clk)\n"
            f"  Destination:            {dst}\n"
            "                            (rising edge-triggered cell FDRE clocked by clk)\n"
            "  Path Group:             clk\n"
            "  Requirement:            3.333ns  (clk rise@3.333ns - clk rise@0.000ns)\n"
            f"  Data Path Delay:        {logic + route:.3f}ns  (logic {logic:.3f}ns (50%)  "
            f"route {route:.3f}ns (50%))\n"
            f"  Logic Levels:           {levels}  (LUT6={levels})\n\n")


REPORT = (_path(-0.4, "u_a/x_q_reg[1]/C", "u_b/gen_l[3].acc_q_reg[7]/D", 1.8, 1.9, 11)
          + _path(-0.3, "u_a/x_q_reg[2]/C", "u_b/gen_l[4].acc_q_reg[2]/D", 1.7, 1.9, 10)
          + _path(0.2, "u_c/s_q_reg/C", "u_c/t_q_reg[0]/D", 1.0, 1.0, 4))


def test_paths_parse_and_group(tmp_path):
    ps = vivado.parse_paths(REPORT)
    assert [p["slack_ns"] for p in ps] == [-0.4, -0.3, 0.2]
    assert ps[0]["requirement_ns"] == 3.333 and ps[0]["logic_levels"] == 11
    (tmp_path / "synth_paths.rpt").write_text(REPORT)
    e = explain.explain(tmp_path)
    inst = {g["name"]: g for g in e["groups"]["instance"]}
    assert inst["u_b"]["paths"] == 2 and inst["u_b"]["failing"] == 2
    assert inst["u_b"]["worst_slack_ns"] == -0.4 and inst["u_c"]["failing"] == 0
    ends = [g["name"] for g in e["groups"]["endpoint"]]
    assert ends[0] == "u_b/gen_l[*].acc_q_reg"  # two lanes, one row
    text = "\n".join(explain.render(e))
    assert "Out-of-context slack is not a bound" in text and "u_b/gen_l[3].acc_q_reg[7]" in text


def test_a_run_before_explain_existed_is_said(tmp_path):
    (tmp_path / "synth_critical_paths.rpt").write_text(REPORT)
    e = explain.explain(tmp_path)
    assert "is missing" in e["note"] and len(e["paths"]) == 3
    with pytest.raises(FileNotFoundError, match="run asp synth"):
        explain.explain(tmp_path / "nothing")


def test_from_link_groups_below_the_platform(tmp_path):
    deep = REPORT.replace("u_a/", "level0_i/ulp/k/inst/u_a/").replace(
        "u_b/", "level0_i/ulp/k/inst/u_b/").replace("u_c/", "level0_i/ulp/k/inst/u_c/")
    run = tmp_path / "prj.runs" / "impl_1"
    run.mkdir(parents=True)
    (run / "level0_wrapper_timing_summary_routed.rpt").write_text(deep)
    e = explain.from_link(tmp_path, tmp_path / "out")
    assert e["prefix"] == "level0_i/ulp/k/inst" and e["context"] == "link"
    assert {g["name"] for g in e["groups"]["instance"]} == {"u_b", "u_c"}
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no timing summary"):
        explain.from_link(tmp_path / "empty", tmp_path / "o2")


def test_the_ooc_tcl_writes_the_explain_reports():
    tcl = vivado.TCL.read_text()
    assert "-max_paths 50 -nworst 1 -unique_pins" in tcl
    assert "asp_paths $outdir synth" in tcl and "asp_paths $outdir impl" in tcl


def test_lint_cache_hits_and_invalidates(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv(lint_tools.CACHE_ENV, str(tmp_path / "cache"))
    lint_tools.use_cache(None)
    src = tmp_path / "a.sv"
    src.write_text("module a; endmodule\n")

    def run() -> object:
        key = lint_tools.cache_key("t", files=[src], dirs=[tmp_path / "inc"], tool=None)
        return lint_tools.cached("t", key, lambda: calls.append(1) or {"n": len(calls)})

    assert run() == {"n": 1} and run() == {"n": 1} and len(calls) == 1
    src.write_text("module a; wire w; endmodule\n")
    assert run() == {"n": 2}  # the file's bytes are in the key
    (tmp_path / "inc").mkdir()
    (tmp_path / "inc" / "p.svh").write_text("`define X 1\n")
    lint_tools._dir_digests.clear()
    assert run() == {"n": 3}  # so are the include directory's
    monkeypatch.setenv(lint_tools.CACHE_ENV, "0")
    lint_tools.use_cache(tmp_path / "cache")
    assert run() == {"n": 4} and run() == {"n": 5}  # ASP_LINT_CACHE=0: no cache
    lint_tools.use_cache(None)


def test_a_tool_that_did_not_run_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv(lint_tools.CACHE_ENV, str(tmp_path / "cache"))
    lint_tools.use_cache(None)
    n = []

    def broken() -> object:
        n.append(1)
        raise lint_tools._NoCache(("not run", len(n)))

    assert lint_tools.cached("t", "k", broken) == ("not run", 1)
    assert lint_tools.cached("t", "k", broken) == ("not run", 2)
    lint_tools.use_cache(None)


def test_set_reaches_the_kernel_level_points(monkeypatch, capsys):
    """``asp harness sim --backend fastsim --set LANES=64`` ran the points at their own
    parameters (the kernel-level path never read --set), so the build was the default's."""
    from agentsparse.harness.operator import cli as op_cli

    seen = {}
    monkeypatch.setattr(op_cli, "_points", lambda path, root: [
        {"unit": "op_dense_small", "params": {"N_IN": 256}, "frames": 8},
        {"unit": "op_passthrough", "params": {"N": 256}, "frames": 16}])
    monkeypatch.setattr(op_cli, "run_points",
                        lambda pts, backend, root, opts, **kw: seen.setdefault("pts", pts) and [])
    args = SimpleNamespace(level=None, points=None, unit=None, build_dir=None,
                           backend="fastsim", json=True, set=["N_IN=512"])
    assert op_cli.sim(args, None, (None, None), None) == 0
    assert seen["pts"][0]["params"] == {"N_IN": 512} and seen["pts"][1]["params"] == {"N": 256}
    args.set = ["NO_SUCH=1"]
    assert op_cli.sim(args, None, (None, None), None) == 2
    assert "no unit of the points" in capsys.readouterr().out


def test_the_yosys_estimate_record_carries_memory(tmp_path, monkeypatch):
    from agentsparse.flow import regress, rtl
    from agentsparse.flow.records import Recorder

    root = tmp_path
    (root / "results").mkdir()
    rec = Recorder(root, {"N": 1}, enabled=False)
    added = {}
    monkeypatch.setattr(rec, "add", lambda **k: added.update(k) or None)
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {
        "ok": True, "utilization": {"lut": 10, "ff": 2, "dsp": 0, "carry": 1,
                                    "bram_tiles": 1.5, "lut_as_memory": 4}})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    monkeypatch.setattr(rtl, "uses_dsp_attribute", lambda s: False)
    run = SimpleNamespace(flavor="rtl", through="synth_fpga", sources=lambda: [],
                          design_incdirs=lambda s: [], top="t", study=SimpleNamespace(top="t"),
                          rec=rec, clk_mhz=300.0, ctx={})
    step = regress.Step("synth_fpga")
    regress.Run.step_synth_fpga(run, step)
    assert added["metrics"]["bram_tiles"] == (1.5, "count")
    assert added["metrics"]["lut_as_memory"] == (4, "count")


@pytest.mark.skipif(not __import__("agentsparse.harness.lib.cocotb_run",
                                   fromlist=["available"]).available()[0],
                    reason="cocotb simulator absent")
def test_a_256_bin_kth_scan_runs_under_its_properties(tmp_path):
    """The property file's 8-bit age counter wrapped 258 to 2, so every simulation of
    a 256-bin scan stopped on a false a_bounded."""
    from agentsparse.harness import lib
    from agentsparse.harness.lib import cocotb_run

    p = {"N_BINS": 256, "CNT_W": 9}
    r = cocotb_run.run(top="asp_kth_scan", sources=lib.with_library(
        [lib.RTL_DIR / "asp_kth_scan.sv"]), test_module="test_asp_kth_scan",
        test_dir=lib.TB_DIR / "asp_kth_scan", build_dir=tmp_path, parameters=p,
        env={"ASP_TB_PARAMS": json.dumps(p)})
    assert r["ok"], r.get("error") or r.get("log_tail")
    assert "N_BINS + 4" in (lib.RTL_DIR.parent / "fv" / "asp_kth_scan_props.sv").read_text()


# ── a platform link: the clock it was routed at, the clock it got, setup paths only ─────

LINK_RPT = Path(__file__).parent / "fixtures" / "vivado" / "link_timing_summary_routed.rpt"
XCLBIN_INFO = """System Clocks
------
   Name:           ulp_ucs_aclk_kernel_00 
   Type:           SCALABLE 
   Default Freq:   300 MHz
   Requested Freq: 300 MHz
   Achieved Freq:  143 MHz

   Name:           ulp_ucs_aclk_kernel_01 
   Type:           SCALABLE 
   Default Freq:   500 MHz
   Requested Freq: 500 MHz
   Achieved Freq:  500 MHz

   Name:           _bd_top_blp_s_aclk_freerun_ref_00 
   Type:           FIXED 
   Default Freq:   100 MHz
"""
SCALING_LOG = ("WARNING: [AUTO-FREQ-SCALING-04] One or more timing paths failed timing "
               "requirements. The kernel clock ulp_ucs/aclk_kernel_00 has an original "
               "frequency equal to 300.000000 MHz. The frequency has been automatically "
               "changed to 143.0 MHz to enable proper functionality. The clock Id is 0.\n")


# report_route_status of a fully routed design (Vivado's "Design Route Status" table)
ROUTED = """Design Route Status
                                               :      # nets :
   ------------------------------------------- : ----------- :
   # of logical nets.......................... :     1205372 :
       # of nets not needing routing.......... :      402114 :
           # of internally routed nets........ :      381511 :
           # of implicitly routed ports....... :       20603 :
       # of routable nets..................... :      803258 :
           # of fully routed nets............. :      803258 :
       # of nets with routing errors.......... :           0 :
   ------------------------------------------- : ----------- :
"""


def _link_dir(tmp_path, info=True):
    """A link build directory shaped like v++'s, holding the trimmed routed summary of the
    calibration link L2 (setup and hold paths of two clocks, 300 MHz kernel clock)."""
    run = tmp_path / "_x" / "link" / "vivado" / "vpl" / "prj" / "prj.runs" / "impl_1"
    run.mkdir(parents=True)
    (run / "hw_bb_locked_timing_summary_routed.rpt").write_text(LINK_RPT.read_text())
    if info:
        (tmp_path / "op_krnl.xclbin.info").write_text(XCLBIN_INFO)
    (tmp_path / "link.log").write_text(SCALING_LOG)
    return tmp_path


def test_link_paths_carry_type_clock_fanout_and_slr():
    ps = vivado.parse_paths(LINK_RPT.read_text())
    assert [p["path_type"] for p in ps] == ["setup", "hold", "setup", "setup"]
    k = ps[2]
    assert k["slack_ns"] == -3.657 and k["clock"] == "clk_kernel_00_unbuffered_net"
    assert k["requirement_ns"] == 3.333
    # the data path's widest net (the clock tree's fo=78935 is not on the data path)
    assert k["max_fanout"] == 774 and k["slr_crossings"] == 0
    clocks = vivado.parse_clock_summary(LINK_RPT.read_text())
    assert clocks["clk_kernel_00_unbuffered_net"] == {"period_ns": 3.333, "mhz": 300.0}
    assert clocks["io_clk_freerun_00_clk_p"]["period_ns"] == 10.0


def test_link_clocks_requested_and_achieved(tmp_path):
    cs = vivado.parse_xclbin_clocks(XCLBIN_INFO)
    assert vivado.kernel_clock(cs) == {"name": "ulp_ucs_aclk_kernel_00", "type": "scalable",
                                       "requested_mhz": 300.0, "achieved_mhz": 143.0}
    assert vivado.kernel_clock(cs, "clk_kernel_01_unbuffered_net")["achieved_mhz"] == 500.0
    assert vivado.parse_link_scaling(SCALING_LOG)[0]["achieved_mhz"] == 143.0
    d = _link_dir(tmp_path, info=False)  # the log alone, found from deep inside the link
    dcp = d / "_x" / "link" / "vivado" / "vpl" / "prj" / "prj.runs" / "impl_1" / "x.dcp"
    lc = vivado.link_clocks(dcp)
    assert lc["clocks"][0]["requested_mhz"] == 300.0 and lc["source"].endswith("link.log")


def test_from_link_prints_both_clocks_and_only_failing_worst_paths(tmp_path):
    e = explain.from_link(_link_dir(tmp_path), tmp_path / "out")
    # the worst path is the kernel clock's (3.333 ns), not the free-running clock's 10 ns
    assert e["period_ns"] == 3.333 and e["clock"] == "clk_kernel_00_unbuffered_net"
    assert e["requested_mhz"] == 300.0 and e["achieved_mhz"] == 143.0
    assert [p["slack_ns"] for p in e["paths"]] == [-3.657, -3.654, 5.755]  # hold left out
    assert e["hold_paths_skipped"] == 1 and e["prefix"] == "level0_i/ulp/op_krnl_1/inst"
    mods = {g["name"]: g for g in e["groups"]["module"]}
    assert mods["u_unit2/u_kplanes/gen_buf[*].u_plane"]["failing"] == 2  # two lanes, one row
    assert mods["u_unit2/u_kplanes/gen_buf[*].u_plane"]["max_fanout"] == 774
    text = "\n".join(explain.render(e))
    assert "10.0 ns" not in text and "timed at 3.333 ns, 300 MHz" in text
    assert "requested 300 MHz, achieved 143 MHz" in text and "scaled it down" in text
    worst = text.split("Worst paths", 1)[1]
    assert "(failing only)" in worst and "+5.755" not in worst and "-3.657" in worst
    assert "max fo  SLR-crossing" in text


def test_from_link_reads_a_checkpoint_once(tmp_path, monkeypatch):
    from agentsparse.hwtools import launch, site, slots

    d = _link_dir(tmp_path)
    dcp = d / "_x" / "link" / "vivado" / "vpl" / "prj" / "prj.runs" / "impl_1" / "r.dcp"
    dcp.write_bytes(b"dcp")
    hier = ("+-----+\n| Instance | Module | Total LUTs | FFs |\n+---+\n"
            "| level0_wrapper | (top) | 100 | 10 |\n"
            "|   level0_i | level0 | 100 | 10 |\n"
            "|     ulp | ulp | 90 | 9 |\n"
            "|       op_krnl_1 | op_krnl | 80 | 8 |\n"
            "|         inst | op_krnl_top | 80 | 8 |\n"
            "|           u_unit2 | unit_a | 70 | 7 |\n"
            "|             u_kplanes | planes_a | 30 | 3 |\n"
            "|               gen_buf[1].u_plane | "
            "ulp_op_krnl_1_0_asp_ram_sdp__parameterized0_4 | 10 | 1 |\n"
            "+---+\n")
    calls = []

    def fake_vivado(tcl, args, **kw):
        calls.append([str(a) for a in args])
        out = Path(args[1])
        rpt = LINK_RPT.read_text()
        (out / "link_paths.rpt").write_text(rpt)
        (out / "link_timing_summary.rpt").write_text(rpt)
        (out / "link_utilization_hier.rpt").write_text(hier)
        (out / "link_route_status.rpt").write_text(ROUTED)  # DCP_TCL's route status
        return SimpleNamespace(output="AGENTSPARSE_EXPLAIN_DONE", why=lambda: "",
                               tail=lambda n: "")

    monkeypatch.setattr(launch, "vivado", fake_vivado)
    monkeypatch.setattr(site, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(slots, "vendor_slot", lambda tool, **kw: contextlib.nullcontext())
    e = explain.from_link(dcp, tmp_path / "out")
    assert calls and calls[0][2] == "200"  # 200 unique setup paths
    assert "-max_paths $n" in (tmp_path / "out" / "explain_dcp.tcl").read_text()
    mods = {g["name"]: g for g in e["groups"]["module"]}
    assert mods["u_unit2/u_kplanes/gen_buf[*].u_plane"]["module"] == "asp_ram_sdp"
    assert e["top"] == "level0_i/ulp/op_krnl_1/inst" and e["total"]["lut"] == 80
    assert {r["path"] for r in e["hierarchy"]} == {"u_unit2", "u_unit2/u_kplanes"}
    assert e["achieved_mhz"] == 143.0
    explain.from_link(dcp, tmp_path / "out")
    assert len(calls) == 1  # the second read reuses the reports


def test_deploy_status_states_the_achieved_clock(tmp_path):
    from agentsparse.harness.memory_path.fpga import build

    (tmp_path / "build.json").write_text(json.dumps(
        {"xclbin": str(tmp_path / "op_krnl.xclbin"), "params": {"CLK_MHZ": 300}}))
    (tmp_path / "op_krnl.xclbin").write_bytes(b"x")
    (tmp_path / "op_krnl.xclbin.info").write_text(XCLBIN_INFO)
    (tmp_path / "link_exit.txt").write_text("0\n")
    st = build.status(tmp_path)
    assert st["achieved_mhz"] == 143.0 and st["requested_mhz"] == 300.0
    assert "143 MHz achieved of 300 MHz requested" in st["clock"]
