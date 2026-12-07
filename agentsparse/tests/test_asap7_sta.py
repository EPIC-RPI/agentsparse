import os
from pathlib import Path

import pytest

from agentsparse.hwtools import synth
from agentsparse.hwtools.site import tool_path

STA_LOG = """
Startpoint: _23398_ (falling edge-triggered flip-flop clocked by clk')
Endpoint: _23458_ (falling edge-triggered flip-flop clocked by clk')
        1286.18   data arrival time
        -1286.18   data arrival time
        -299.90   slack (VIOLATED)
worst slack -299.90
tns -1911.19
"""
YOSYS_LOG = """
    12026 1.47E+03 cells
   Chip area for module '\\picorv32': 1467.404100
"""


def test_asap7_parsers():
    t = synth.parse_sta_log(STA_LOG)
    assert t["worst_slack_ps"] == -299.9 and t["tns_ps"] == -1911.19
    assert t["critical_path_ps"] == 1286.18 and t["startpoint"] == "_23398_"
    a = synth.parse_yosys_area(YOSYS_LOG)
    assert a["area_um2"] == 1467.4041 and a["cells"] == 12026


def test_asap7_sta_preconditions(tmp_path, monkeypatch):
    src = tmp_path / "c.sv"
    src.write_text("module c(input logic clk); endmodule\n")
    monkeypatch.setattr(synth, "load_site", lambda: {})
    monkeypatch.setattr(synth, "tool_path", lambda name: "/bin/true")
    assert "orfs_root" in synth.asap7_sta([src], "c", "clk", 300,
                                          workdir=tmp_path / "w")["error"]
    assert "missing sources" in synth.asap7_sta(["/nope.sv"], "c", "clk", 300)["error"]


# ── one corner's libraries, merged as ORFS merges them ─────────────────────────────────


def _liberty(name, cells, v="0.7", t="25"):
    body = "".join(f"  cell ({c}) {{\n    area : {a};\n    pin (A) {{\n      direction : input;"
                   f"\n    }}\n  }}\n" for c, a in cells)
    return (f"library ({name}) {{\n  nom_temperature : {t};\n  nom_voltage : {v};\n"
            f"  lu_table_template (t) {{\n    variable_1 : x;\n  }}\n{body}}}\n")


@pytest.fixture
def platform_dir(tmp_path, monkeypatch):
    flow = tmp_path / "orfs" / "flow"
    lib = flow / "platforms" / "asap7" / "lib"
    lef = flow / "platforms" / "asap7" / "lef"
    lib.mkdir(parents=True)
    lef.mkdir()
    (flow / "platforms" / "asap7" / "config.mk").write_text(
        "export DONT_USE_CELLS          = *x1_ASAP7*\n"
        "export DONT_USE_CELLS          += SDF*\n"
        "   export DONT_USE_CELLS = NOT_TOP_LEVEL\n")
    cells = {"AO": [("AO21x1_ASAP7_75t_R", 0.1), ("AO21x2_ASAP7_75t_R", 0.1)],
             "INVBUF": [("INVx2_ASAP7_75t_R", 0.0)],  # zero area: corrected from the LEF
             "OA": [("OA21x2_ASAP7_75t_R", 0.1)],
             "SEQ": [("SDFHx1_ASAP7_75t_R", 0.3), ("DFFHQNx1_ASAP7_75t_R", 0.3)],
             "SIMPLE": [("AND2x2_ASAP7_75t_R", 0.08)]}
    for corner, (v, t) in {"TT": ("0.7", "25"), "SS": ("0.63", "100"),
                           "FF": ("0.77", "0")}.items():
        for cat, cs in cells.items():
            (lib / f"asap7sc7p5t_{cat}_RVT_{corner}_nldm_201020.lib").write_text(
                _liberty(f"asap7sc7p5t_{cat}_RVT_{corner}", cs, v, t))
    (lef / "asap7_tech_1x_201209.lef").write_text("")
    (lef / "asap7sc7p5t_27_R_1x_201211.lef").write_text(
        "".join(f"MACRO {c}\n  SIZE 0.5 BY 0.2 ;\nEND {c}\n"
                for cs in cells.values() for c, _ in cs))
    monkeypatch.setattr(synth, "load_site", lambda: {"orfs_root": str(flow.parent)})
    return flow


def test_asap7_libraries_merge_one_corner_with_dont_use_and_area_fixes(platform_dir,
                                                                       tmp_path):
    out = tmp_path / "build" / "asap7_lib"
    lib = synth.asap7_libraries(None, lib_dir=out)  # asic.platform.DEFAULT_CORNER
    assert (lib["corner"], lib["lib_tag"], lib["voltage_v"], lib["temperature_c"]) == (
        "tt", "TT", 0.7, 25.0)
    assert lib["files"] == [f"asap7sc7p5t_{c}_RVT_TT_nldm_201020.lib"
                            for c in ("AO", "INVBUF", "OA", "SEQ", "SIMPLE")]
    assert lib["dont_use"] == ["*x1_ASAP7*", "SDF*"] and lib["dont_use_marked"] == 3
    text = Path(lib["map"]).read_text()
    assert text.startswith("library (asap7_RVT_TT_merged) {") and text.count("library (") == 1
    assert text.count("lu_table_template") == 1  # the first file's header only
    for c in ("AO21x2", "INVx2", "OA21x2", "SDFHx1", "DFFHQNx1", "AND2x2"):
        assert f"cell ({c}_ASAP7_75t_R)" in text
    assert "cell (AO21x1_ASAP7_75t_R) {\n    dont_use : true;" in text
    assert "cell (AO21x2_ASAP7_75t_R) {\n    area" in text
    inv = text.split("cell (INVx2_ASAP7_75t_R)")[1].split("cell (")[0]
    assert "area : 0.1;" in inv  # the LEF footprint 0.5 x 0.2, not the liberty's 0
    assert any("corrected_tt" in p for p in lib["sta"]) and "INVBUF" in lib["corrected"]
    assert str(platform_dir) not in lib["map"]
    stamp = os.stat(lib["map"]).st_mtime_ns
    assert synth.asap7_libraries("TT", lib_dir=out)["map"] == lib["map"]  # built once
    assert os.stat(lib["map"]).st_mtime_ns == stamp
    ss = synth.asap7_libraries("ss", lib_dir=out)
    assert ss["map"] != lib["map"] and (ss["voltage_v"], ss["temperature_c"]) == (0.63, 100)
    assert all("_SS_" in f for f in ss["files"])
    with pytest.raises(ValueError, match="unknown ASAP7 corner"):
        synth.asap7_libraries("bc", lib_dir=out)
    inside = synth.asap7_libraries("tt", lib_dir=platform_dir / "platforms" / "asap7" / "x")
    assert "inside the ORFS tree" in inside["error"]


def test_mark_and_merge_follow_the_orfs_scripts():
    a = _liberty("a", [("X_ASAP7", 1)]) + "    original_pin : A;\n    function : ! A ;\n"
    text, n = synth.mark_dont_use(a, ["X*"])
    assert n == 1 and "/*     original_pin : A; */;" in text and ': "! A" ;' in text
    merged = synth.merge_liberties([_liberty("a", [("P", 1)]), _liberty("b", [("Q", 2)])], "m")
    assert merged.startswith("library (m) {") and merged.endswith("\n}\n")
    assert merged.count("cell (") == 2 and merged.count("nom_voltage") == 1


@pytest.mark.hardware
@pytest.mark.skipif(
    tool_path("sta") is None or not os.environ.get("AGENTSPARSE_RUN_ASAP7"),
    reason="real ASAP7 run; set AGENTSPARSE_RUN_ASAP7=1",
)
def test_asap7_sta_real_counter(tmp_path):
    src = tmp_path / "counter.sv"
    src.write_text(
        "module counter(input logic clk, input logic rst, output logic [7:0] q);\n"
        "  always_ff @(posedge clk) if (rst) q <= '0; else q <= q + 1'b1;\nendmodule\n"
    )
    r = synth.asap7_sta([src], "counter", "clk", 1000, workdir=tmp_path / "wd")
    assert r["ok"] and r["timing_met"] and r["cells"] > 0 and r["area_um2"] > 0
