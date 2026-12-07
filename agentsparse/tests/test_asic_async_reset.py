"""ASAP7 with asynchronous-reset flops (the vendored PULP cells): one library setup for
ORFS synthesis and the pre-layout step (``asic.platform.corner_libraries``), the flop
liberty that keeps the platform's async flop usable, slang pre-elaboration for the ASIC
yosys, and reset recovery/removal reported on their own."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentsparse.asic import design, orfs, platform, run
from agentsparse.hwtools import synth
from agentsparse.hwtools.site import tool_path

SEQ = """library (seq) {
  cell (ASYNC_DFFHx1_ASAP7_75t_R) {
    area : 0.37908;
    ff (IQN,IQNN) {
      clear : "RESET";
      clear_preset_var1 : H;
      clocked_on : "CLK";
      next_state : "!D";
      preset : "SET";
    }
  }
  cell (DFFHQNx1_ASAP7_75t_R) {
    area : 0.2916;
    ff (IQN,IQNN) {
      clocked_on : "CLK";
      next_state : "!D";
    }
  }
  cell (DFFLQNx2_ASAP7_75t_R) {
    area : 0.30618;
    ff (IQN,IQNN) {
      clocked_on : "!CLK";
      next_state : "!D";
    }
  }
}
"""


def _platform(tmp_path: Path) -> platform.Platform:
    asap7 = tmp_path / "flow" / "platforms" / "asap7"
    (asap7 / "lib").mkdir(parents=True)
    (asap7 / "lef").mkdir()
    (asap7 / "config.mk").write_text(
        "export DONT_USE_CELLS          = *x1_ASAP7* *x1p*_ASAP7* *xp*_ASAP7*\n"
        "export DONT_USE_CELLS          += SDF* ICG* DFFH*\n")
    (asap7 / "lef" / "asap7sc7p5t_27_R_1x_201211.lef").write_text("")
    plat = platform.Platform(tmp_path / "flow", "openroad", "yosys", None, None)
    for corner in platform.CORNERS.values():
        for lib in plat.libs(corner):
            lib.write_text(SEQ if "_SEQ_" in lib.name else "library (y) {\n}\n")
    return plat


def test_async_flops_are_found_in_the_liberty_not_by_name():
    assert platform.async_flops(SEQ) == ["ASYNC_DFFHx1_ASAP7_75t_R"]
    assert platform.async_flops(SEQ.replace('clear : "RESET";', "")
                                .replace('preset : "SET";', "")) == []


def test_flop_liberty_keeps_the_async_flop_and_marks_the_rest(tmp_path):
    plat = _platform(tmp_path)
    cl = platform.corner_libraries(plat, platform.CORNERS["tt"], tmp_path / "out")
    assert cl.async_flops == ["ASYNC_DFFHx1_ASAP7_75t_R"]
    assert cl.dont_use_from == "platforms/asap7/config.mk"
    text = cl.flops.read_text()
    assert cl.flops.parent == tmp_path / "out" and "_SEQ_RVT_TT_flops.lib" in cl.flops.name
    assert "cell (ASYNC_DFFHx1_ASAP7_75t_R) {\n    area" in text  # usable
    assert "cell (DFFHQNx1_ASAP7_75t_R) {\n    dont_use : true;" in text  # DFFH*, *x1_*
    assert "cell (DFFLQNx2_ASAP7_75t_R) {\n    area" in text
    assert "ASYNC_DFFHx1_ASAP7_75t_R" in cl.flops_note
    stamp = cl.flops.stat().st_mtime_ns
    assert platform.corner_libraries(plat, platform.CORNERS["tt"], tmp_path / "out").flops \
        .stat().st_mtime_ns == stamp  # unchanged content is not rewritten


def test_mark_dont_use_keep():
    text = "  cell (A_x1_ASAP7) {\n  }\n  cell (B_x1_ASAP7) {\n  }\n"
    out, n = synth.mark_dont_use(text, ["*x1_ASAP7*"], keep=["A_x1_ASAP7"])
    assert n == 1 and "cell (A_x1_ASAP7) {\n  }" in out
    assert "cell (B_x1_ASAP7) {\n    dont_use : true;" in out


def test_both_paths_read_one_setup(tmp_path, monkeypatch):
    plat = _platform(tmp_path)
    monkeypatch.setattr(synth, "load_site", lambda: {"orfs_root": str(tmp_path)})
    lib = synth.asap7_libraries("tt", lib_dir=tmp_path / "pre")
    assert lib["async_flops"] == ["ASYNC_DFFHx1_ASAP7_75t_R"]
    assert Path(lib["flops"]).name == "asap7sc7p5t_SEQ_RVT_TT_flops.lib"
    # ORFS: the same flop liberty as DFF_LIB_FILE, in config.mk and in the inputs digest
    (plat.orfs_flow / "Makefile").write_text("")
    monkeypatch.setattr(orfs, "_make", lambda *a, **k: 1)
    src = tmp_path / "t.sv"
    src.write_text("module t; endmodule\n")
    d = design.explicit([src], "t")
    cfg = orfs.FlowConfig(clk_mhz=300, corner=platform.CORNERS["tt"])
    orfs.run(plat, d, cfg, tmp_path / "wd", stop="synth")
    mk = (tmp_path / "wd" / "config.mk").read_text()
    flops = tmp_path / "wd" / "lib_corrected" / "asap7sc7p5t_SEQ_RVT_TT_flops.lib"
    assert f"export DFF_LIB_FILE = {flops}\n" in mk
    assert Path(lib["flops"]).read_text() == flops.read_text()
    a = orfs.inputs_digest(d, cfg, [], [], flops)
    flops.write_text(flops.read_text() + "\n")
    assert orfs.inputs_digest(d, cfg, [], [], flops) != a


def test_reset_checks_are_parsed_and_recorded_on_their_own():
    log = ("ASYNC async_flops 5\nASYNC recovery_ps 3.289831e+03\nASYNC removal_ps -2.5\n"
           "worst slack 3100.73\ntns 0.00\n")
    p = synth.parse_sta_log(log)
    assert p["async_flops"] == 5 and p["recovery_ps"] == 3289.83 and p["removal_ps"] == -2.5
    assert "async_flops" not in synth.parse_sta_log("ASYNC async_flops 0\nworst slack 1\n")
    m, note = run.async_metrics({"async_flops": 3.0, "recovery_ps": 12.0, "removal_ps": -1.0})
    assert m == {"async_flops": 3, "recovery_ps": 12.0, "removal_ps": -1.0}
    assert "removal -1 ps VIOLATED" in note and "recovery 12 ps" in note
    assert run.async_metrics({"async_flops": 0.0}) == ({}, "")
    assert "ASYNC_DFF" in run.TCL.read_text() and "**async_default**" in run.TCL.read_text()


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not on PATH or in site config")
def test_slang_keeps_the_memories_the_asic_flow_swaps(tmp_path):
    from agentsparse.harness import lib

    top = tmp_path / "top.sv"
    top.write_text(
        "module top (input logic clk, input logic rst_n, input logic [7:0] d,\n"
        "            input logic v, output logic r, output logic [7:0] q, output logic qv,\n"
        "            input logic qr, output logic [7:0] m);\n"
        "  spill_register #(.T(logic [7:0])) u_s (.clk_i(clk), .rst_ni(rst_n),\n"
        "    .valid_i(v), .ready_o(r), .data_i(d), .valid_o(qv), .ready_i(qr), .data_o(q));\n"
        "  asp_ram_sdp #(.AW(3), .DW(8)) u_ram (.clk(clk), .wr_en(v), .wr_addr(d[2:0]),\n"
        "    .wr_data(d), .rd_addr(d[5:3]), .rd_data(m));\n"
        "endmodule\n")
    d = design.explicit(lib.with_library([top]), "top")
    note = design.elaborate_vendored(d, tmp_path / "slang")
    assert "slang" in note
    names = [p.name for p in d.sources]
    assert names == ["top_elaborated.v", "asp_ram_sdp.sv"]
    text = d.sources[0].read_text()
    assert "module top" in text and "asp_ram_sdp #(" in text and "module spill" not in text
    assert "$bwmux" not in text
    plain = design.explicit([top], "top")
    assert design.elaborate_vendored(plain, tmp_path / "none") == ""  # no vendored cell


@pytest.mark.skipif(tool_path("sta") is None or not os.environ.get("AGENTSPARSE_RUN_ASAP7"),
                    reason="real ASAP7 run; set AGENTSPARSE_RUN_ASAP7=1")
def test_pulp_counter_maps_on_asap7_with_reset_checks(tmp_path):
    from agentsparse.harness import lib

    fixture = lib.TB_DIR / "third_party" / "rtl" / "tbw_counter.sv"
    r = synth.asap7_sta(lib.with_library([fixture]), "tbw_counter", "clk", 1000,
                        include_dirs=[fixture.parent], workdir=tmp_path / "wd")
    assert r["ok"], r.get("log_tail")
    assert r["async_flops"] > 0 and r["recovery_ps"] is not None and "removal_ps" in r
