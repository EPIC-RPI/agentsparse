"""agentsparse.asic: parsers on committed reports, the activity reader on real dumps, the
flow's generated inputs, memory mapping, records and the CLI. Tool runs skip when the
tools are absent; the end-to-end route runs only with ASP_ASIC_FLOW=1."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.asic import activity, design, memory, orfs, platform, records, reports, run
from agentsparse.asic import cli as asic_cli

FIX = Path(__file__).parent / "fixtures" / "asic"


@pytest.fixture(autouse=True)
def _no_label_env(monkeypatch):
    """--role/--variant travel through the environment (flow.records); keep tests apart."""
    monkeypatch.delenv("ASP_ROLE", raising=False)
    monkeypatch.delenv("ASP_VARIANT", raising=False)


# ── report parsers ───────────────────────────────────────────────────────────────────


def test_parse_post_route_log():
    text = (FIX / "post_route_activity.log").read_text()
    vals = reports.parse_asp(text)
    assert vals["cells"] == 602 and vals["seq_cells"] == 50 and vals["macros"] == 0
    assert vals["area_logic_um2"] == pytest.approx(87.08634)
    assert vals["wns_ps"] == pytest.approx(2292.70, abs=0.01)
    assert vals["whs_ps"] == pytest.approx(92.59, abs=0.01)
    assert vals["activity_matched"] == 83 and vals["activity_unmatched"] == 18
    total = vals["power_internal_w"] + vals["power_switching_w"] + vals["power_leak_w"]
    assert total == pytest.approx(vals["power_total_w"], rel=1e-6)
    path = reports.critical_path(reports.reports_block(text))
    assert path["startpoint"] == "_946_" and path["endpoint"]


def test_route_checks_parsers():
    assert reports.antenna((FIX / "antenna.log").read_text()) == {"antenna_nets": 0,
                                                                   "antenna_pins": 0}
    assert reports.drc_violations(FIX / "route_drc_two.rpt") == 2
    assert reports.drc_violations(FIX / "does_not_exist.rpt") is None
    log = "Completing 100% with 3 violations.\n[INFO DRT-0199]   Number of violations = 3.\n" \
          "[INFO DRT-0199]   Number of violations = 0.\n"
    assert reports.route_violations(log) == 0
    cts = "Repair hold violations...\n[INFO RSZ-0046] Inserted 12 hold buffers.\n"
    assert reports.hold_repair(cts) == {"hold_repair_ran": True, "hold_buffers": 12}
    assert reports.hold_repair("Repair hold violations...\nNo hold violations found.\n") == \
        {"hold_repair_ran": True, "hold_buffers": 0}


def test_fmax_from_slack():
    assert reports.fmax_mhz(1000.0, 0.0) == 1000.0
    assert reports.fmax_mhz(3333.3, 2292.7) == pytest.approx(961.0, abs=0.1)
    assert reports.fmax_mhz(1000.0, -250.0) == 800.0


# ── activity ─────────────────────────────────────────────────────────────────────────


def test_vcd_matches_verilator_saif_of_the_same_run():
    vcd = activity.parse_vcd(FIX / "sparsify_unit.vcd", "sparsify_unit")
    saif = activity.parse_saif(FIX / "sparsify_unit.saif", "sparsify_unit")
    assert vcd.cycles == 304 and len(vcd.toggles) == len(saif.toggles) == 102
    assert vcd.duration == saif.duration == 3040003
    # SAIF also counts the value assigned at time 0; the VCD reader does not.
    differ = {k for k in vcd.toggles if vcd.toggles[k] != saif.toggles[k]}
    assert differ == {"clk", "keep"}
    assert all(saif.toggles[k] - vcd.toggles[k] == 1 for k in differ)
    assert all(abs(vcd.duty(k) - saif.duty(k)) < 1e-3 for k in vcd.toggles)
    assert vcd.toggles["in_data[0]"] == 109 and vcd.rate("in_data[0]") == pytest.approx(109 / 304)


def test_vcd_scope_and_clock_errors(tmp_path):
    with pytest.raises(ValueError, match="no signals under scope"):
        activity.parse_vcd(FIX / "sparsify_unit.vcd", "nope")
    with pytest.raises(ValueError, match="no clock signal"):
        activity.parse_vcd(FIX / "sparsify_unit.vcd", "sparsify_unit", clock="clock")
    fst = tmp_path / "dump.fst"
    fst.write_bytes(b"\0")
    with pytest.raises(ValueError, match="FST"):
        activity.load(fst, "x")


def test_small_vcd_counts(tmp_path):
    vcd = tmp_path / "t.vcd"
    vcd.write_text(
        "$timescale 1ns $end\n$scope module top $end\n$scope module dut $end\n"
        "$var wire 1 ! clk $end\n$var wire 2 \" v [1:0] $end\n"
        "$scope module u $end\n$var reg 1 # q $end\n$upscope $end\n"
        "$upscope $end\n$upscope $end\n$enddefinitions $end\n"
        "#0\n$dumpvars\n0!\nbx \"\n0#\n$end\n#5\n1!\n#10\n0!\nb10 \"\n1#\n#15\n1!\n#20\n0!\n"
        "b1 \"\n#25\n1!\n#30\n0!\n#40\n"
    )
    act = activity.parse_vcd(vcd, "top.dut")
    assert act.cycles == 3 and act.duration == 40
    assert act.toggles["v[1]"] == 1 and act.toggles["v[0]"] == 1  # x -> 1 is not a toggle
    assert act.toggles["u.q"] == 1 and act.duty("u.q") == pytest.approx(30 / 40)
    assert act.duty("v[1]") == pytest.approx(10 / 40)


def test_activity_tcl(tmp_path):
    act = activity.parse_vcd(FIX / "sparsify_unit.vcd", "sparsify_unit")
    tcl = activity.activity_tcl(act, tmp_path / "act.tcl").read_text()
    assert "proc asp_annotate_rtl" in tcl and "asp_report activity_matched" in tcl
    data = (tmp_path / "act.dat").read_text()
    assert f"{109 / 304:.6g} " in data and " clk\n" not in data
    assert data.count("\n") == 101


# ── design, flow inputs, platform ────────────────────────────────────────────────────


def _study(tmp_path: Path) -> Path:
    (tmp_path / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n')
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.py").write_text("PARAMS = {'K': 8, 'N_IN': 64}\n")
    gen = tmp_path / "hw" / "rtl" / "gen"
    gen.mkdir(parents=True)
    (gen / "params.svh").write_text("`define K 8\n`define N_IN 64\n`define RESET_STYLE_SYNC\n")
    (tmp_path / "hw" / "rtl" / "demo_top.sv").write_text("module demo_top; endmodule\n")
    return tmp_path


def test_design_from_study_with_override(tmp_path):
    root = _study(tmp_path)
    base = design.from_study(root)
    assert base.point == "default" and base.include_dirs == [(root / "hw/rtl/gen").resolve()]
    d = design.from_study(root, {"K": 32})
    assert d.point == "K-32" and d.params == {"K": 32, "N_IN": 64}
    assert d.include_dirs == [(root / "build" / "K-32" / "gen").resolve(),
                              (root / "hw/rtl/gen").resolve()]  # other headers stay visible
    header = (d.include_dirs[0] / "params.svh").read_text()
    assert "`define K 32" in header
    assert "`define K 8" in (root / "hw/rtl/gen/params.svh").read_text()  # untouched
    with pytest.raises(Exception, match="does not define"):
        design.from_study(root, {"NOPE": 1})


def test_explicit_design_reads_header_params(tmp_path):
    (tmp_path / "params.svh").write_text("`define N_IN 1024\n`define K 32\n`define FLAG\n")
    d = design.explicit([tmp_path / "a.sv"], "a", include_dirs=[tmp_path])
    assert d.params == {"N_IN": 1024, "K": 32} and d.missing() and d.unit == "a"


def test_sdc_and_config(tmp_path):
    sdc = orfs.sdc_text("clk", 3333.3, 0.2)
    assert "create_clock -name clk -period $clk_period [get_ports clk]" in sdc
    assert "set clk_period 3333.3" in sdc
    d = design.explicit([FIX / "ram_user.sv"], "ram_user", include_dirs=[FIX])
    cfg = orfs.FlowConfig(clk_mhz=300, corner=platform.CORNERS["ss"], utilization=40)
    assert cfg.period_ps == 3333.3 and cfg.density == 0.6
    text = orfs.config_text(d, cfg, tmp_path / "c.sdc", macro_lefs=[Path("/m.lef")],
                            macro_libs=[Path("/m.lib")])
    assert "export DESIGN_NAME = ram_user\n" in text and "CORE_UTILIZATION = 40" in text
    assert "ADDITIONAL_LEFS = /m.lef" in text and "VERILOG_INCLUDE_DIRS" in text


def test_flow_refuses_workdir_inside_orfs(tmp_path):
    flow = tmp_path / "orfs" / "flow"
    flow.mkdir(parents=True)
    plat = platform.Platform(flow, "openroad", "yosys", None, None)
    d = design.explicit([FIX / "ram_user.sv"], "ram_user")
    cfg = orfs.FlowConfig(clk_mhz=300, corner=platform.CORNERS["tt"])
    with pytest.raises(ValueError, match="inside the ORFS tree"):
        orfs.run(plat, d, cfg, flow / "work")


def test_corners():
    assert [c.orfs for c in platform.corners("both")] == ["TC", "WC"]
    assert platform.corners("ss")[0].voltage_v == 0.63
    with pytest.raises(ValueError, match="unknown corner"):
        platform.corners("hot")


def test_stage_seconds(tmp_path):
    (tmp_path / "1_1_yosys.log").write_text("Elapsed time: 0:01.24[h:]min:sec. CPU\n")
    (tmp_path / "5_2_TritonRoute.log").write_text("Elapsed time: 1:02:03.5[h:]min:sec.\n")
    assert orfs.stage_seconds(tmp_path) == {"synth": 1.24, "detail_route": 3723.5}
    assert orfs.last_stage(tmp_path) == "detail_route"


# ── memories ─────────────────────────────────────────────────────────────────────────


RAM = design.HARNESS_LIB / "asp_ram_sdp.sv"
FIFO = design.HARNESS_LIB / "asp_fifo.sv"


def test_wrapper_and_shapes():
    rams = [{"path": "u0", "aw": 6, "dw": 32}, {"path": "u1", "aw": 6, "dw": 32},
            {"path": "u2", "aw": 7, "dw": 16}]
    sh = memory.shapes(rams)
    assert [s.macro for s in sh] == ["asp_sram_64x32", "asp_sram_128x16"]
    assert sh[1].depth == 128
    text = memory.wrapper_text(sh)
    assert "if (AW == 6 && DW == 32) begin : g_asp_sram_64x32" in text
    assert "else if (AW == 7 && DW == 16)" in text and "module asp_ram_sdp" in text
    assert "rd_en" not in text
    memory.check_ports(list(memory.RAM_PORTS))
    with pytest.raises(ValueError, match="differ from the fixed interface"):
        memory.check_ports([*memory.RAM_PORTS, "rd_en"])


def test_macro_size_guard(tmp_path):
    with pytest.raises(ValueError, match="beyond the macro generator"):
        memory.generate_macros(tmp_path, [memory.RamShape(32, 64)], tmp_path / "m")


def test_shape_top():
    shape = {"kind": "asp_fifo", "params": {"WIDTH": 8, "DEPTH": 4},
             "ports": {"clk": ("input", 1), "pop_data": ("output", 8)}}
    name, text = memory.shape_top("x", shape)
    assert name == "asp_fifo_alone_DEPTH4_WIDTH8"
    assert "input logic [0:0] clk, output logic [7:0] pop_data" in text
    assert "asp_fifo #(.DEPTH(4), .WIDTH(8)) u_mem (.*);" in text


def _yosys() -> str | None:
    from agentsparse.hwtools.site import tool_path

    return tool_path("yosys_asic") or tool_path("yosys")


@pytest.mark.skipif(_yosys() is None, reason="yosys not available")
def test_find_memories_on_the_library_ram():
    d = design.with_library(design.explicit([FIX / "ram_user.sv"], "ram_user"))
    assert {RAM, FIFO} <= set(d.sources)  # added from the harness library
    found = memory.find_memories(d, _yosys())
    memory.check_ports(found.ram_ports)
    got = sorted((r["path"], r["aw"], r["dw"]) for r in found.rams)
    assert got == [("u_ram0", 6, 32), ("u_ram1", 6, 32), ("u_ram2", 7, 16)]
    assert [(f["path"], f["params"]) for f in found.fifos] == \
        [("u_fifo", {"WIDTH": 8, "DEPTH": 4})]
    macro_mode = memory.flop_shapes(found, "macro")
    assert [v["kind"] for v in macro_mode.values()] == ["asp_fifo"]
    assert len(memory.flop_shapes(found, "flops")) == 3


def test_generate_macros(tmp_path):
    plat, _ = platform.find()
    if plat is None or plat.fakeram is None:
        pytest.skip("FakeRAM2.0 not available")
    gen = memory.generate_macros(plat.fakeram, [memory.RamShape(6, 32)], tmp_path)
    lib = gen["libs"][0].read_text()
    assert "cell(asp_sram_64x32)" in lib.replace(" ", "") and gen["lefs"][0].is_file()


def test_timing_verdict():
    assert run.timing_verdict(5.0, 1.0) == (True, "")
    ok, msg = run.timing_verdict(5.0, -3.52)
    assert not ok and "HOLD VIOLATED after routing: WHS -3.52 ps" in msg
    ok, msg = run.timing_verdict(-1.0, None)
    assert not ok and "SETUP VIOLATED" in msg


# ── records and CLI ──────────────────────────────────────────────────────────────────


REQUIRED = ("schema", "id", "ts", "study", "visibility", "unit", "role", "params", "harness",
            "link", "tier", "estimated", "ok", "metrics", "tools", "source")


def test_record_form(tmp_path):
    d = design.explicit([FIX / "ram_user.sv"], "ram_user", variant="v1")
    rec = records.make(d, tier="route_asic", metrics={"area_um2": 1.5, "wns_ps": None},
                       tools={"openroad": "x"}, params={"clk_mhz": 300}, estimated=False)
    assert all(k in rec for k in REQUIRED) and rec["variant"] == "v1"
    assert rec["metrics"] == {"area_um2": {"value": 1.5, "unit": "um2"}}
    out = records.append([rec], d, tmp_path / "r.jsonl")
    assert json.loads(out.read_text())["tier"] == "route_asic"
    assert records.append([rec], d, None) is None


def test_cli_registers_asic():
    args = cli.build_parser().parse_args(
        ["asic", "--route", "--corner", "both", "--fmax", "--activity", "d.vcd", "--set", "K=4"])
    assert args.func is asic_cli.handler and args.route and args.fmax and args.set == ["K=4"]


def test_route_skips_without_platform(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(platform, "find", lambda: (None, "site config has no orfs_root"))
    code = cli.main(["asic", "--route", "--sources", str(FIX / "ram_user.sv"), "--top",
                     "ram_user", "--records", str(tmp_path / "r.jsonl")])
    # nothing ran for a missing tool: exit 3 (agentsparse/exits.py), not 0
    assert code == 3 and "SKIPPED" in capsys.readouterr().out
    assert not (tmp_path / "r.jsonl").exists()


def test_cli_rejects_set_with_sources(capsys):
    code = cli.main(["asic", "--sources", "a.sv", "--top", "a", "--set", "K=1"])
    out = capsys.readouterr().out
    assert code == 2 and "--set is refused with --sources" in out and "derived" in out


def test_study_override_recomputes_derived_parameters(tmp_path):
    root = _study(tmp_path)
    (root / "model" / "config.py").write_text(
        "PARAMS = {'K': 8, 'N_IN': 64, 'IDX_W': 6}\n"
        "def derive(p):\n    return {'IDX_W': (p['N_IN'] - 1).bit_length()}\n")
    (root / "hw/rtl/gen/params.svh").write_text("`define K 8\n`define N_IN 64\n`define IDX_W 6\n")
    d = design.from_study(root, {"N_IN": 5632})
    assert d.params["IDX_W"] == 13  # the textual edit of phase 1 left 6 here
    assert "`define IDX_W 13" in (d.include_dirs[0] / "params.svh").read_text()


def test_variant_and_role_reach_study_designs(tmp_path):
    root = _study(tmp_path)
    d = run.resolve(root, variant="insertion", role="baseline")
    assert (d.variant, d.role) == ("insertion", "baseline")
    rec = records.make(d, tier="synth_asic", metrics={}, tools={}, params={}, estimated=True)
    assert rec["variant"] == "insertion" and rec["role"] == "baseline"


def test_sources_inside_a_study_record_into_it(tmp_path, monkeypatch):
    root = _study(tmp_path)
    monkeypatch.chdir(root)
    args = cli.build_parser().parse_args(
        ["asic", "--sources", str(FIX / "ram_user.sv"), "--top", "ram_user", "--variant", "v",
         "--role", "baseline"])
    _, kw = asic_cli._target(args)
    assert kw["root"] == root.resolve() and kw["study_name"] == "demo"
    assert (kw["variant"], kw["role"]) == ("v", "baseline")


def test_summary_says_when_no_records_were_written():
    d = design.explicit([FIX / "ram_user.sv"], "ram_user")
    rec = records.make(d, tier="synth_asic", metrics={"area_um2": 1.0}, tools={},
                       params={"corner": "tt", "clk_mhz": 300.0}, estimated=True)
    text = asic_cli.summary({"ok": True, "records": [rec], "corners": {}})
    assert "no records written (not in a study; pass --records FILE)" in text
    failed = {"ok": False, "records": [], "corners": {"tt": {
        "ok": False, "error": "ORFS synthesis failed",
        "log_tail": "noise\nERROR: Module `\\x' is not part of the design.\n",
        "flow": {"workdir": "/w"}}}}
    text = asic_cli.summary(failed)
    assert "ORFS synthesis failed" in text and "is not part of the design" in text


@pytest.mark.skipif(platform.find()[0] is None, reason="ORFS/OpenROAD not available")
def test_relative_workdir_from_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = cli.main(["asic", "--sources", str(FIX / "ram_user.sv"), "--top", "ram_user",
                     "--workdir", "rel/build", "--records", "r.jsonl", "--variant", "v1"])
    out = capsys.readouterr().out
    assert code == 0, out
    rows = [json.loads(line) for line in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert rows[0]["tier"] == "synth_asic" and rows[0]["variant"] == "v1"
    assert (tmp_path / "rel" / "build" / "tt").is_dir()


def test_best_fmax_prefers_routed_search():
    def point(mhz, wns):
        return {"ok": True, "clk_mhz": mhz, "period_ps": round(1e6 / mhz, 1),
                "analysis": {"wns_ps": wns, "whs_ps": 1.0}}

    entry = {"target": point(300, 2000.0), "search": [point(700, 10.0), point(760, -5.0)]}
    assert run.best_fmax(entry)[0] == 700
    assert run.best_fmax({"target": point(300, 2333.3), "search": []})[0] == 1000.0


# ── end to end (slow; opt in) ────────────────────────────────────────────────────────


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("ASP_ASIC_FLOW") != "1", reason="set ASP_ASIC_FLOW=1")
def test_route_end_to_end(tmp_path):
    if platform.find()[0] is None:
        pytest.skip("ORFS/OpenROAD not available")
    res = run.route([FIX / "ram_user.sv"], top="ram_user", clk_mhz=500, corner="tt",
                    workdir=tmp_path, record_to=tmp_path / "r.jsonl")
    assert res["ok"], res
    assert res["memory"]["mode"] == "macro" and len(res["memory"]["macros"]) == 2
    m = {k: v["value"] for k, v in res["records"][0]["metrics"].items()}
    assert m["area_macro_um2"] > 0 and m["drc_violations"] == 0
    assert m["area_flop_mem_um2"] > 0  # the FIFO, synthesized alone
    pre = run.synth([FIX / "ram_user.sv"], top="ram_user", clk_mhz=500, corner="tt",
                    workdir=tmp_path / "pre", record_to=tmp_path / "r.jsonl")
    assert pre["ok"], pre
    p = {k: v["value"] for k, v in pre["records"][0]["metrics"].items()}
    assert p["area_macro_um2"] == m["area_macro_um2"]  # same macros at both tiers
    assert pre["records"][0]["params"] == res["records"][0]["params"]


def test_rerun_resumes_only_on_identical_inputs(tmp_path):
    inc = tmp_path / "gen"
    inc.mkdir()
    (inc / "params.svh").write_text("`define K 8\n")
    src = tmp_path / "u.sv"
    src.write_text("module u; endmodule\n")
    d = design.explicit([src], "u", include_dirs=[inc])
    cfg = orfs.FlowConfig(clk_mhz=300, corner=platform.CORNERS["tt"])
    wd = tmp_path / "wd"
    (wd / "results").mkdir(parents=True)
    orfs._invalidate_if_inputs_changed(wd, d, cfg, [], [])  # no stamp yet: start clean
    assert not (wd / "results").exists()
    (wd / "results").mkdir()
    orfs._invalidate_if_inputs_changed(wd, d, cfg, [], [])  # same inputs: keep
    assert (wd / "results").exists()
    (inc / "params.svh").write_text("`define K 16\n")  # header-only change
    orfs._invalidate_if_inputs_changed(wd, d, cfg, [], [])
    assert not (wd / "results").exists()
    other = orfs.FlowConfig(clk_mhz=400, corner=platform.CORNERS["tt"])
    assert orfs.inputs_digest(d, cfg, [], []) != orfs.inputs_digest(d, other, [], [])


def test_macro_floorplan_and_placement():
    macros = [("u_a.u_macro", 4.18, 21.0), ("u_b.u_macro", 2.09, 42.0)]
    die, core, placed = orfs.macro_floorplan(260.0, macros, 40.0, 2.0)
    side = float(core.split()[2]) - 2.0
    assert side >= 42.0 + 2 * orfs.MACRO_HALO_UM
    for _name, _orient, x, y in placed:  # on the track/placement grid
        assert abs(x / orfs.MACRO_GRID_X_UM - round(x / orfs.MACRO_GRID_X_UM)) < 1e-6
        assert abs(y / orfs.MACRO_GRID_Y_UM - round(y / orfs.MACRO_GRID_Y_UM)) < 1e-6
    # the tallest goes right (pins facing left, into the core), the next left, mirrored
    assert [(n, o) for n, o, _, _ in placed] == [("u_b.u_macro", "R0"), ("u_a.u_macro", "MY")]
    lines = orfs.placement_text(placed, {"u_a.u_macro": 4.18}).splitlines()
    mirrored = next(ln for ln in lines if ln.startswith("u_a"))
    left_x = next(x for n, _, x, _ in placed if n == "u_a.u_macro")
    assert float(mirrored.split()[2]) == pytest.approx(left_x + 4.18)  # origin = lower right
    netlist = "  asp_sram_64x32 \\u_a.u_macro  (\n  BUFx2_ASAP7_75t_R _1_ (\n"
    assert orfs.macro_instances(netlist, {"asp_sram_64x32"}) == [("u_a.u_macro", "asp_sram_64x32")]


def test_route_records_split_and_hold_rule():
    a = {"area_logic_um2": 10.0, "area_macro_um2": 0.0, "macros": 0, "cells": 5,
         "seq_cells": 1, "core_area_um2": 40.0, "wns_ps": 100.0, "tns_ps": 0.0,
         "whs_ps": -2.0, "ths_ps": -3.0, "power_internal_w": 1e-5, "power_switching_w": 2e-5,
         "power_leak_w": 1e-8, "power_total_w": 3.001e-5, "paths_file": "p.json",
         "path_groups": {}}
    target = {"ok": True, "clk_mhz": 300.0, "period_ps": 3333.3, "analysis": a,
              "checks": {"drc_violations": 0, "antenna_nets": 0, "hold_buffers": 0},
              "flow": {"workdir": "w", "stage_seconds": {"synth": 1.0}},
              "utilization_target": 40.0, "io_delay_pct": 0.2, "hold_margin_ps": 10.0}
    d = design.explicit([FIX / "ram_user.sv"], "ram_user")
    mem = {"mode": "none", "fifos": [], "rams": []}
    recs = run._route_records(d, {"target": target, "search": []}, platform.CORNERS["ss"],
                              300.0, {}, mem, None, None)
    cost, power = recs
    assert "area_um2" in cost["metrics"] and "power_dyn_w" in power["metrics"]
    assert "workload" not in cost and power["workload"] == "default-activity"
    assert not cost["ok"] and not power["ok"] and "HOLD VIOLATED" in cost["note"]
    assert cost["params"] == {"clk_mhz": 300.0, "corner": "ss"} and power["estimated"]


def test_fit_pins_grows_size_and_obstructions(tmp_path):
    lef = tmp_path / "m.lef"
    lef.write_text("MACRO m\n  SIZE 16.7200 BY 99.4000 ;\n  PIN a\n    PORT\n      LAYER M4 ;\n"
                   "      RECT 0.00000 122.30400 0.02400 122.32800 ;\n    END\n  END a\n"
                   "  OBS\n    LAYER M1 ;\n    RECT 0 0 16.72000 99.40000 ;\n  END\nEND m\n")
    assert memory.fit_pins(lef) == 123.2
    text = lef.read_text()
    assert "SIZE 16.7200 BY 123.2000 ;" in text and "RECT 0 0 16.72000 123.20000 ;" in text
    assert memory.fit_pins(lef) is None  # idempotent


def test_path_groups_name_what_limits_the_clock():
    groups = reports.path_groups((FIX / "signoff_groups.log").read_text())
    assert set(groups) == {"reg2reg", "in2reg", "reg2out", "in2out"}
    r2r = groups["reg2reg"]
    assert r2r["slack_ps"] == 2374.91 and r2r["cells"] == 65
    assert r2r["cell_types"]["HA"] == 31  # a ripple-carry chain shows as half adders
    assert r2r["next_endpoints"][0] == {"endpoint": "_963_/D", "slack_ps": 2374.91}
    text = reports.path_summary(groups)
    assert text.startswith("worst paths: reg2reg 2374.91 ps") and "in2out" in text


def test_source_info_ignores_untracked_and_records(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.sv").write_text("module a; endmodule\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.sv"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-qm", "x"], check=True)
    (tmp_path / "build").mkdir()
    (tmp_path / "build" / "junk").write_text("x")
    info = design.source_info(tmp_path / "a.sv")
    assert info["commit"] and info["dirty"] is False


def test_macro_hold_free_sdc_and_slicing():
    assert "set_false_path -hold" not in orfs.sdc_text("clk", 1000, 0.2)
    sdc = orfs.sdc_text("clk", 1000, 0.2, macro_hold=False)
    assert "set_false_path -hold -to [get_pins -of_objects $asp_macros" in sdc
    assert memory.slices(memory.RamShape(7, 256)) == [(0, 128), (128, 128)]
    assert memory.slices(memory.RamShape(7, 300)) == [(0, 100), (100, 100), (200, 100)]
    assert [s.macro for s in memory.macro_shapes([memory.RamShape(7, 256)])] == \
        ["asp_sram_128x128"]
    text = memory.wrapper_text([memory.RamShape(7, 256)])
    assert ".din_a(wr_data[255:128])" in text and "u_macro_1" in text
    assert orfs.odb_name("u.gen_buf[0].u_ram") == "u.gen_buf\\\\[0\\\\].u_ram"


def test_sub_top_in_a_study(tmp_path):
    root = _study(tmp_path)
    d = run.resolve(root, sub_top="demo_child")
    assert d.top == d.unit == "demo_child" and d.study_name == "demo"


def test_stub_mode_and_macro_abstract_area(tmp_path):
    d = design.with_library(design.explicit([FIX / "ram_user.sv"], "ram_user"))
    stub = memory.apply_stub(d, tmp_path)
    assert Path(stub) in d.sources and RAM not in d.sources
    assert "rd_data <= wr_data ^" in Path(stub).read_text()
    lef = tmp_path / "asp_sram_128x128.lef"
    lef.write_text("MACRO asp_sram_128x128\n  SIZE 10.0000 BY 20.0000 ;\nEND asp_sram_128x128\n")
    mem = {"lefs": [lef], "rams": [{"aw": 7, "dw": 256}, {"aw": 7, "dw": 256}]}
    assert run.macro_abstract_area(mem) == 800.0  # two RAMs, two 128-bit slices each


def test_pin_excludes_follow_macro_columns():
    placed = [("a", "R0", 100.0, 8.64), ("b", "R0", 100.0, 95.04), ("c", "MY", 7.0, 8.64)]
    sizes = {"a": (16.0, 85.0), "b": (16.0, 85.0), "c": (16.0, 85.0)}
    assert orfs.pin_excludes(placed, sizes) == (
        "-exclude left:0.00-103.64 -exclude right:0.00-190.04 "
        "-exclude bottom:0.00-53.00 -exclude bottom:70.00-126.00")
