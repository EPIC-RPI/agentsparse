"""agentsparse.asic power and timing explanation: activity mapping onto the netlist, port
stimulus from a dump, gate-level replay, power records and their pairing, the critical-path
explainer and black-boxing. Tool runs skip when the tools are absent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.asic import activity, blackbox, compare, design, explain, gatesim, platform, run
from agentsparse.hwtools.site import tool_path

FIX = Path(__file__).parent / "fixtures" / "asic"


@pytest.fixture(autouse=True)
def _no_label_env(monkeypatch):
    monkeypatch.delenv("ASP_ROLE", raising=False)
    monkeypatch.delenv("ASP_VARIANT", raising=False)


def _yosys() -> str | None:
    return tool_path("yosys_asic") or tool_path("yosys")


SMALL_VCD = (
    "$timescale 1ns $end\n$scope module top $end\n"
    "$var wire 1 ! clk $end\n$var wire 1 # rst_n $end\n$var wire 2 \" a [1:0] $end\n"
    "$var wire 1 $ y $end\n$scope module u $end\n$var wire 2 % r_q [1:0] $end\n"
    "$var wire 4 & mem_q[3] [3:0] $end\n$upscope $end\n"
    "$upscope $end\n$enddefinitions $end\n"
    "#0\n$dumpvars\n0!\n0#\nb00 \"\n0$\nb00 %\nb0000 &\n$end\n"
    # edge 1 at t=5: a changes to 01 in the same time step (written after the edge)
    "#5\n1!\nb01 \"\n#10\n0!\n1#\n"
    # edge 2 at t=15: y changes in the same step (a flip-flop output)
    "#15\nb11 \"\n1!\n1$\nb01 %\n#20\n0!\n#25\n1!\nb1010 &\n#30\n0!\n#40\n"
)


def test_sample_ports_takes_values_just_before_each_edge(tmp_path):
    vcd = tmp_path / "t.vcd"
    vcd.write_text(SMALL_VCD)
    rows = activity.sample_ports(vcd, "top", [("rst_n", 1), ("a", 2)], [("y", 1)])
    # edges at 5, 15, 25: inputs {rst_n, a}, output y, each as before the edge
    assert rows == [("0", "0"), ("5", "0"), ("7", "1")]
    assert activity.stimulus_digest(rows) == activity.stimulus_digest(list(rows))
    assert activity.stimulus_digest(rows) != activity.stimulus_digest(rows[:2])
    with pytest.raises(ValueError, match="lacks"):
        activity.sample_ports(vcd, "top", [("nope", 1)], [])


def test_unpacked_array_bits_are_named_like_the_netlist(tmp_path):
    vcd = tmp_path / "t.vcd"
    vcd.write_text(SMALL_VCD)
    act = activity.parse_vcd(vcd, "top")
    # Verilator dumps an array word as "mem_q[3] [3:0]"; yosys names its flops mem_q[3][1]
    assert act.toggles["u.mem_q[3][1]"] == 1 and act.toggles["u.mem_q[3][0]"] == 0
    assert act.toggles["u.r_q[0]"] == 1


def test_activity_tcl_rtl_and_gate(tmp_path):
    act = activity.parse_vcd(FIX / "sparsify_unit.vcd", "sparsify_unit")
    tcl = activity.activity_tcl(act, tmp_path / "rtl.tcl", source="rtl",
                                macro_map=[("u.g_m.u_macro", "dout_b[0]", "u.rd_data[0]")])
    text = tcl.read_text()
    assert "proc asp_annotate_rtl" in text and "sta::set_power_pin_activity" in text
    assert "set_power_activity -pins" not in text.split("proc asp_norm")[1]  # the dropped API
    data = (tmp_path / "rtl.dat").read_text().splitlines()
    assert len(data) == 101 and not any(line.endswith(" clk") for line in data)
    assert f"{109 / 304:.6g} " in next(ln for ln in data if ln.endswith(" in_data[0]"))
    assert (tmp_path / "rtl.macros").read_text() == "u.g_m.u_macro dout_b[0] u.rd_data[0]\n"
    gate = activity.activity_tcl(act, tmp_path / "gate.tcl", source="gate").read_text()
    assert gate.rstrip().splitlines()[-2].startswith("asp_annotate_nets")
    with pytest.raises(ValueError):
        activity.activity_tcl(act, tmp_path / "x.tcl", source="sim")


def test_macro_pin_map_follows_the_slices():
    rams = [{"path": "gen_b[0].u_ram", "aw": 7, "dw": 256}, {"path": "u_t", "aw": 6, "dw": 2}]
    mp = activity.macro_pin_map(rams)
    assert ("gen_b[0].u_ram.g_asp_sram_128x256.u_macro_1", "dout_b[0]",
            "gen_b[0].u_ram.rd_data[128]") in mp
    assert ("u_t.g_asp_sram_64x2.u_macro", "dout_b[1]", "u_t.rd_data[1]") in mp
    assert len(mp) == 258


def test_saif_depth_keeps_the_netlist_nets_only():
    deep = activity.parse_saif(FIX / "sparsify_unit.saif", "sparsify_unit")
    flat = activity.parse_saif(FIX / "sparsify_unit.saif", "sparsify_unit", max_depth=0)
    assert set(flat.toggles) <= set(deep.toggles)
    assert all("." not in k for k in flat.toggles)


def test_activity_plan():
    assert run.activity_plan(None, False) == (None, [])
    assert run.activity_plan(None, True) == (None, ["rtl"])
    assert run.activity_plan("gate", False) == (None, ["gate"])
    assert run.activity_plan("rtl,gate", False) == (None, ["rtl", "gate"])
    assert run.activity_plan("build/dump.vcd", False) == ("build/dump.vcd", ["rtl"])


# ── gate-level replay ───────────────────────────────────────────────────────────────


def test_gatesim_pieces(tmp_path):
    tb = gatesim.testbench("u", "clk", [("rst_n", 1), ("a", 4)], [("y", 2)], 10, 1, "g.saif")
    assert "$dumpvars(1, dut);" in tb and "{rst_n, a}" in tb and "localparam int START = 1" in tb
    assert gatesim.first_compared([("1", "0"), ("0", "0"), ("1", "0")],
                                  [("rst_n", 1)], "rst_n") == 2
    assert gatesim.first_compared([("01", "0")], [("rst_n", 1), ("a", 4)], "rst_n") == 1
    net = tmp_path / "n.v"
    net.write_text("module u (a);\n input a;\n FILLERxp5_ASAP7_75t_R FILLER_0 ();\n"
                   " TAPCELL_ASAP7_75t_R TAP_1 ();\n INVx1_ASAP7_75t_R _1_ (.A(a), .Y());\n"
                   "endmodule\n")
    out = gatesim.logical_netlist(net, tmp_path / "l.v").read_text()
    assert "FILLER" not in out and "TAP_1" not in out and "INVx1" in out


DFF_NETLIST = """module tiny (clk, rst_n, a, y);
 input clk;
 input rst_n;
 input a;
 output y;
 wire clkn;
 wire d;
 wire qn;
 INVx1_ASAP7_75t_R _1_ (.A(clk), .Y(clkn));
 AND2x2_ASAP7_75t_R _2_ (.A(a), .B(rst_n), .Y(d));
 DFFLQNx1_ASAP7_75t_R \\y_q_reg  (.CLK(clkn), .D(d), .QN(qn));
 INVx1_ASAP7_75t_R _3_ (.A(qn), .Y(y));
 FILLERxp5_ASAP7_75t_R FILLER_0 ();
endmodule
"""


def _tiny_vcd(path: Path, n: int = 40) -> None:
    """A dump of the RTL ``y <= rst_n & a`` with a pseudo-random a."""
    lines = ["$timescale 1ns $end", "$scope module tiny $end", "$var wire 1 ! clk $end",
             "$var wire 1 # rst_n $end", "$var wire 1 $ a $end", "$var wire 1 % y $end",
             "$var wire 1 & y_q $end", "$upscope $end", "$enddefinitions $end",
             "#0", "0!", "0#", "0$", "0%", "0&"]
    a, y, t, seq = 0, 0, 0, 0x5A5A
    for k in range(n):
        t += 5
        rst = 0 if k < 2 else 1
        ny = rst & a
        lines += [f"#{t}", "1!", f"{ny}%", f"{ny}&"]
        y = ny
        seq = ((seq << 1) | (((seq >> 15) ^ (seq >> 13)) & 1)) & 0xFFFF
        a = seq & 1
        lines += [f"{a}$", f"{rst}#"]
        t += 5
        lines += [f"#{t}", "0!"]
    assert y in (0, 1)
    path.write_text("\n".join(lines) + "\n")


def test_gate_replay_end_to_end(tmp_path):
    plat = platform.find()[0]
    if plat is None or tool_path("verilator") is None:
        pytest.skip("ASAP7 platform or Verilator not available")
    net = tmp_path / "tiny.v"
    net.write_text(DFF_NETLIST)
    vcd = tmp_path / "rtl.vcd"
    _tiny_vcd(vcd)
    res = gatesim.run(net, "tiny", vcd, "tiny", plat.libs(platform.CORNERS["tt"]),
                      tmp_path / "gs", yosys=plat.yosys)
    assert res["ok"], res
    assert res["bit_exact"] and res["mismatched_cycles"] == 0 and res["cycles"] == 40
    act = res["activity"]
    assert act.cycles >= 40 and {"qn", "d", "clkn", "y", "a"} <= set(act.toggles)
    assert abs(act.toggles["qn"] - act.toggles["y"]) <= 1  # QN and its inverter (SAIF: +1 at t0)
    rtl = activity.parse_vcd(vcd, "tiny")
    assert abs(act.toggles["y"] - rtl.toggles["y"]) <= 1


# ── power records ───────────────────────────────────────────────────────────────────


def _analysis(dyn: float = 3e-5, **extra) -> dict:
    return {"ok": True, "area_logic_um2": 10.0, "area_macro_um2": 0.0, "macros": 0,
            "cells": 5, "seq_cells": 1, "core_area_um2": 40.0, "wns_ps": 100.0,
            "tns_ps": 0.0, "whs_ps": 2.0, "ths_ps": 0.0, "power_internal_w": dyn / 3,
            "power_switching_w": 2 * dyn / 3, "power_leak_w": 1e-8,
            "power_total_w": dyn + 1e-8, "paths_file": "p.json", "path_groups": {},
            "log": "l.log", **extra}


def _entry(power: dict) -> dict:
    target = {"ok": True, "clk_mhz": 300.0, "period_ps": 3333.3, "analysis": _analysis(),
              "checks": {"drc_violations": 0, "antenna_nets": 0, "hold_buffers": 0},
              "flow": {"workdir": "w", "stage_seconds": {"synth": 1.0}},
              "utilization_target": 40.0, "io_delay_pct": 0.2, "hold_margin_ps": 10.0}
    return {"target": target, "search": [], "power": power}


ACT_INFO = {"file": "d.vcd", "scope": "u", "cycles": 100.0, "name": "tb/u",
            "sources": ["rtl", "gate"]}


def test_power_records_name_source_and_vectors_and_refuse_low_coverage(tmp_path):
    rtl = _analysis(6e-5, activity_coverage=0.97, activity_regs_annotated=97,
                    activity_regs_total=100, activity_inputs_annotated=3,
                    activity_inputs_total=3, activity_matched=100, activity_unmatched=7)
    low = _analysis(5e-5, activity_coverage=0.36)
    gate = _analysis(4e-5, activity_coverage=1.0, activity_nets_annotated=50,
                     activity_nets_total=50,
                     sim={"bit_exact": False, "mismatched_cycles": 2, "compared_cycles": 99,
                          "cycles": 100, "digest": "abcdef012345",
                          "mismatches": [{"cycle": 7, "ports": [{"port": "y"}]}]})
    d = design.explicit([FIX / "ram_user.sv"], "ram_user")
    mem = {"mode": "none", "fifos": [], "rams": []}
    recs = run._route_records(d, _entry({"rtl": rtl, "gate": gate}), platform.CORNERS["tt"],
                              300.0, {}, mem, ACT_INFO)
    by = {r.get("workload", "cost"): r for r in recs}
    assert set(by) == {"cost", "default-activity", "rtl:tb/u", "gate:tb/u"}
    assert by["default-activity"]["estimated"]
    r = by["rtl:tb/u"]
    assert not r["estimated"] and r["metrics"]["activity_coverage"]["value"] == 0.97
    assert r["metrics"]["power_dyn_default_w"]["value"] == pytest.approx(3e-5)
    assert "97/100 flip-flops" in r["note"]
    g = by["gate:tb/u"]  # 2 of 99 cycles differ: above the replay tolerance
    assert g["estimated"] and not g["ok"] and "NOT a measurement" in g["note"]
    assert "stimulus digest abcdef012345" in g["note"]
    recs = run._route_records(d, _entry({"rtl": low}), platform.CORNERS["tt"], 300.0, {}, mem,
                              ACT_INFO)
    r = next(x for x in recs if x.get("workload") == "rtl:tb/u")
    assert r["estimated"] and "PARTIALLY annotated" in r["note"]
    for rec in recs:
        results.append(tmp_path / "r.jsonl", rec)  # validates against the contract


def _rec(role: str, workload: str, corner: str = "tt", clk: float = 300.0, value: float = 1.0,
         note: str = "", variant: str = "v") -> dict:
    d = design.explicit([FIX / "ram_user.sv"], "ram_user")
    d.role, d.variant = role, variant if role == "candidate" else "base"
    from agentsparse.asic import records

    return records.make(d, tier="route_asic", metrics={"power_dyn_w": value}, tools={},
                        params={"K": 6, "corner": corner, "clk_mhz": clk}, estimated=False,
                        workload=workload, note=note)


def test_power_pairs_form_only_like_with_like():
    rows = [_rec("candidate", "rtl:cap", value=2.0), _rec("baseline", "rtl:cap", value=4.0),
            _rec("candidate", "gate:cap", value=1.0), _rec("baseline", "rtl:cap", "ss"),
            _rec("candidate", "rtl:other", corner="ss", clk=500.0)]
    pairs = compare.power_pairs(rows)
    by = {(p["workload"], p["corner"]): p for p in pairs}
    assert by[("rtl:cap", "tt")]["ratio"] == pytest.approx(0.5)
    why = by[("gate:cap", "tt")]["why_not"]
    assert "activity source gate vs rtl" in why
    why = by[("rtl:other", "ss")]["why_not"]
    assert "clk_mhz 500.0 vs 300.0" in why and "vector set other vs cap" in why
    assert compare.differences(rows[0], rows[1]) == []


def test_power_pairs_warn_on_different_stimulus():
    rows = [_rec("candidate", "gate:cap", note="stimulus digest 111111111111"),
            _rec("baseline", "gate:cap", note="stimulus digest 222222222222")]
    (p,) = compare.power_pairs(rows)
    assert p["baseline"] is not None and "different port stimulus" in p["warning"]


def test_pairs_cli(tmp_path, capsys):
    from agentsparse import cli

    f = tmp_path / "r.jsonl"
    for r in (_rec("candidate", "rtl:cap", value=2.0), _rec("baseline", "rtl:cap", value=4.0),
              _rec("candidate", "gate:cap")):
        results.append(f, r)
    assert cli.main(["asic", "pairs", "--records", str(f)]) == 0
    out = capsys.readouterr().out
    assert "x0.500" in out and "NOT PAIRED" in out


# ── explain ─────────────────────────────────────────────────────────────────────────

EXPLAIN_SV = """module adder_sub (
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [15:0] s
);
  assign s = a + b;
endmodule

module path_demo (
    input  logic        clk,
    input  logic [15:0] in_x,
    input  logic        sel,
    output logic        hit
);
  logic [15:0] x_q, acc_q, sum;
  logic hit_q;
  adder_sub u_add (.a(x_q), .b(acc_q), .s(sum));
  always_ff @(posedge clk) begin
    x_q <= in_x;
    acc_q <= sel ? sum : acc_q;
    hit_q <= sum > 16'd1000;
  end
  assign hit = hit_q;
endmodule
"""


def test_explain_maps_a_path_to_operators_and_lines(tmp_path):
    y = _yosys()
    if y is None:
        pytest.skip("yosys not available")
    src = tmp_path / "path_demo.sv"
    src.write_text(EXPLAIN_SV)
    d = design.explicit([src], "path_demo")
    paths = {"reg2reg": {"startpoint": "x_q[0]_reg", "endpoint": "hit_q_reg/D",
                         "slack_ps": -42.5, "cells": 40,
                         "cell_types": {"FA": 15, "INV": 15, "HA": 2}},
             "in2reg": {"startpoint": "in_x[3]", "endpoint": "x_q[3]_reg/D", "slack_ps": 10.0,
                        "cells": 2, "cell_types": {"BUF": 2}}}
    pf = tmp_path / "paths_tt_post.json"
    pf.write_text(json.dumps(paths))
    res = explain.explain(d, pf, yosys=y)
    r2r, i2r = res["groups"]
    assert r2r["start"]["src"] == "path_demo.sv:15" and r2r["start"]["module"] == "path_demo"
    kinds = [(o["kind"], o["width"], o["src"]) for o in r2r["operators"]
             if o["type"] in explain.ARITH]
    assert ("add", 16, "path_demo.sv:6") in kinds and ("compare >", 16, "path_demo.sv:21") in kinds
    assert r2r["modules_crossed"][:2] == ["path_demo", "adder_sub"]
    assert "misses by 42.5 ps" in r2r["text"] and "ripple-carry chain" in r2r["text"]
    assert "16-bit add in `path_demo.sv:6`" in r2r["text"]
    assert i2r["start"]["port"] and "No RTL operator" in i2r["text"]
    assert explain.latest_paths(tmp_path) == pf


# ── black-boxing ────────────────────────────────────────────────────────────────────


def test_blackbox_text_pieces():
    parent = "module p;\n  foo #(\n      .W(8), .D((2))\n  ) u_foo (.a(x), .y(y));\n" \
             "  foo u_other (.a(x), .y(z));\nendmodule\n"
    out = blackbox.retarget(parent, "foo", "u_foo", "foo__asp_bb0")
    assert "foo__asp_bb0 u_foo (.a(x)" in out and "foo u_other" in out and ".W(8)" not in out
    with pytest.raises(blackbox.BlackboxError):
        blackbox.retarget(parent, "foo", "u_nope", "x")
    stub = blackbox.stub_text("s", {"clk": ("input", 1), "a": ("input", 4),
                                    "y": ("output", 2)})
    assert "always_ff @(posedge clk) y <= 2'(a);" in stub
    comb = blackbox.stub_text("s", {"a": ("input", 4), "y": ("output", 2)})
    assert "assign y = 2'(a);" in comb


def test_blackbox_apply_on_a_hierarchy(tmp_path):
    y = _yosys()
    if y is None:
        pytest.skip("yosys not available")
    src = tmp_path / "path_demo.sv"
    src.write_text(EXPLAIN_SV)
    d = design.explicit([src], "path_demo")
    info = blackbox.apply(d, ["u_add"], tmp_path / "bb", y)
    (inst,) = info["instances"]
    assert inst["module"] == "adder_sub" and inst["outputs"] == 16
    texts = {p.name: p.read_text() for p in d.sources}
    assert "adder_sub__asp_bb0 u_add" in texts["path_demo.sv"]
    assert "module adder_sub__asp_bb0" in texts["adder_sub__asp_bb0.sv"]
    assert blackbox.label(info) == "u_add" and "BLACK-BOXED: u_add" in blackbox.note(info)
    with pytest.raises(blackbox.BlackboxError, match="no instance"):
        blackbox.apply(design.explicit([src], "path_demo"), ["u_missing"], tmp_path / "x", y)
    # the stubbed design still elaborates
    from agentsparse.asic import memory

    mods = memory.elaborate(d, y)
    assert any("adder_sub__asp_bb0" in m for m in mods)


def test_cli_explain_needs_paths(tmp_path, capsys):
    from agentsparse import cli

    if platform.find()[0] is None:
        pytest.skip("ASAP7 platform not available")
    src = tmp_path / "path_demo.sv"
    src.write_text(EXPLAIN_SV)
    rc = cli.main(["asic", "explain", "--sources", str(src), "--top", "path_demo",
                   "--workdir", str(tmp_path / "none")])
    assert rc == 2 and "no paths_" in capsys.readouterr().out


def test_route_flag_checks(capsys):
    from agentsparse import cli

    assert cli.main(["asic", "--sources", "x.sv", "--top", "x", "--workload", "w"]) == 2
    assert "need(s) --route" in capsys.readouterr().out


def test_fallback_end_to_end(tmp_path):
    """The estimated fallback record path, with a real ORFS failure of the macro run."""
    import os

    if os.environ.get("ASP_ASIC_FLOW") != "1" or platform.find()[0] is None:
        pytest.skip("set ASP_ASIC_FLOW=1 to run the ORFS flow")
    res = run.route([FIX / "ram_user.sv"], top="ram_user", clk_mhz=500, corner="tt",
                    workdir=tmp_path, record_to=tmp_path / "r.jsonl", force_macro_failure=True)
    entry = res["corners"]["tt"]
    assert entry["fallback_from"]["failed_stage"] and res["records"]
    cost = res["records"][0]
    assert cost["estimated"] and cost["note"].startswith("FALLBACK")
    assert cost["metrics"]["area_macro_um2"]["value"] > 0



def test_live_masks_skip_uninitialised_bits_until_they_change():
    rows = [("0", "5"), ("0", "1"), ("0", "1"), ("0", "3"), ("0", "2")]
    # start 1: bit 2 changed with the reset (5 -> 1): compared at once; bit 1 from row 3
    assert gatesim.live_masks(rows, 3, 1) == ["0", "4", "4", "6", "7"]
