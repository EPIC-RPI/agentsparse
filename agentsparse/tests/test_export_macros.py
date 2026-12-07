"""Two studies' inlined exports in one compilation unit: no macro of one reaches the other.

2026-11-27 (the kernel's first build with two studies' RTL units in one TAPA kernel): both
exports inlined their generated ``params.svh`` under the one guard ``PARAMS_SVH``; a
project that reads every file as one compilation unit (Vivado, ``tapa pack``) then never
defined the second study's macros, its files did not parse and fell out of the ``.xo``.
The two also defined ``ACC_W`` with different values, so with distinct guards the last file
read would have set the other study's widths silently. Now a study's macros take
unit-prefixed names in its exported files, and ``asp export pack`` refuses exports whose
macros or guards still collide."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agentsparse.export import rtl as export_rtl
from agentsparse.export import tapapack
from agentsparse.flow import params
from agentsparse.hwtools.site import tool_path

VERILATOR = tool_path("verilator")
needs_verilator = pytest.mark.skipif(VERILATOR is None, reason="verilator not found")

UNIT = """// Module:     {m}
// Function:   A register of ACC_W bits.
// Golden:     none (structural)
// Latency:    1 cycle
// Interfaces: in [level]: d; out [level]: q
// Parameters: ACC_W

`include "params.svh"

module {m} (
    input  logic              clk,
    input  logic              rst_n,
    input  logic [`ACC_W-1:0] d,
    output logic [`ACC_W-1:0] q
);
  always_ff @(posedge clk) begin
    if (!rst_n) q <= '0;
    else q <= d;
  end
endmodule
"""


LANE = """// Module:     lane
// Function:   ACC_W bits through.
// Golden:     none (structural)
// Latency:    0 (combinational)
// Interfaces: in [level]: d; out [level]: q
// Parameters: ACC_W

`include "params.svh"

module lane (
    input  logic [`ACC_W-1:0] d,
    output logic [`ACC_W-1:0] q
);
  assign q = d;
endmodule
"""


def _study(tmp_path: Path, name: str, top: str, acc_w: int) -> Path:
    root = tmp_path / name
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "study.toml").write_text(
        f'[study]\nname = "{name}"\nvisibility = "open"\nflavor = "rtl"\ntop = "{top}"\n'
        'package = "0"\n\n[harness]\nname = "none"\nbaseline = "none"\n')
    (root / "model" / "config.py").write_text(
        f'PARAMS = {{"ACC_W": {acc_w}}}\n\nfrom agentsparse.flow.params import finalize'
        "  # noqa\n\nfinalize(globals())\n")
    (root / "hw" / "rtl" / f"{top}.sv").write_text(UNIT.format(m=top))
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    return root


def _pair(tmp_path: Path) -> list[Path]:
    """Two studies, one guard name and one macro name, ACC_W 64 and 48, each exported
    with ``--inline``; study sa's unit has two files (``lane.sv``, then ``ua.sv``)."""
    out = []
    for name, top, w in (("sa", "ua", 64), ("sb", "ub", 48)):
        root = _study(tmp_path, name, top, w)
        if name == "sa":
            (root / "hw" / "rtl" / "ua.sv").write_text(UNIT.format(m="ua").replace(
                "  always_ff", "  lane u_l (.d, .q());\n  always_ff"))
            (root / "hw" / "rtl" / "lane.sv").write_text(LANE)
        exp = tmp_path / f"exp_{top}"
        m = export_rtl.export_rtl(top, exp, root=root, inline_includes=True)
        assert m["check"]["ok"], m["check"]
        out.append(exp)
    return out


TOP = """module both (input logic clk, input logic rst_n);
  logic [63:0] a;
  logic [47:0] b;
  ua u_a (.clk, .rst_n, .d(a), .q());
  ub u_b (.clk, .rst_n, .d(b), .q());
  if ($bits(u_a.q) != 64) begin : g_a
    $error("ua.q is %0d bits, not 64", $bits(u_a.q));
  end
  if ($bits(u_b.q) != 48) begin : g_b
    $error("ub.q is %0d bits, not 48", $bits(u_b.q));
  end
endmodule
"""


@pytest.mark.eda
@needs_verilator
def test_two_studies_exports_elaborate_together_with_their_own_widths(tmp_path):
    exps = _pair(tmp_path)
    for exp in exps:
        m = json.loads((exp / "manifest.json").read_text())
        pfx = m["macro_prefix"].upper()  # the study's name
        assert m["macros_renamed"] == {"ACC_W": f"{pfx}__ACC_W",
                                       "PARAMS_SVH": f"{pfx}__PARAMS_SVH"}
        text = (exp / "rtl" / f"{m['top']}.sv").read_text()
        assert "`PARAMS_SVH" not in text and f"`{pfx}__ACC_W-1:0" in text
        assert m["guards"] == {f"{pfx}__PARAMS_SVH": m["guards"][f"{pfx}__PARAMS_SVH"]}
    assert _together(tmp_path, exps) == ""


def _together(tmp_path: Path, exps: list[Path]) -> str:
    """Both exports and a top that checks each unit's width, read as one compilation unit:
    "" when it elaborates with both widths right, else the errors (an elaboration
    ``$error`` is Verilator's USERERROR, a warning under -Wno-fatal: looked for by name)."""
    (tmp_path / "both.sv").write_text(TOP)
    order = [[str(e / f) for f in json.loads((e / "manifest.json").read_text())
              ["compile_order"]] for e in exps]
    # sa's first file, all of sb's, then sa's last: sa's second file is read after sb's
    # header, behind sa's own guard (defined by its first file)
    files = [*order[0][:-1], *order[1], order[0][-1]]
    r = subprocess.run([VERILATOR, "--lint-only", "-Wno-fatal", "--top-module", "both",
                        *files, str(tmp_path / "both.sv")], capture_output=True, text=True,
                       timeout=300)
    bad = [ln for ln in r.stderr.splitlines() if "USERERROR" in ln or "%Error" in ln
           or "WIDTH" in ln]
    return "\n".join(bad) if bad or r.returncode else ""


@pytest.mark.eda
@needs_verilator
def test_the_width_check_sees_a_macro_of_the_other_unit(tmp_path, monkeypatch):
    """The negative control of the test above: with only the guards made unique (the
    macros keep their names), the file read last sets ACC_W for both, and the check says
    so (2026-11-27, a review: the check ran with -Wno-fatal and an elaboration $error was
    a warning, so it could not fail)."""
    real = export_rtl.unit_macros

    def guards_only(prefix, own, hdrs, others):
        renamed, kept = real(prefix, own, hdrs, others)
        return {k: v for k, v in renamed.items() if k.endswith("_SVH")}, kept

    monkeypatch.setattr(export_rtl, "unit_macros", guards_only)
    bad = _together(tmp_path, _pair(tmp_path))
    assert "is 48 bits, not 64" in bad or "is 64 bits, not 48" in bad, bad


def _manifest(macros: dict, guards: dict) -> dict:
    return {"complete": True, "wrap": {"kind": "tapa", "top": "t"}, "inline": True,
            "check": {"ok": True}, "macros": macros, "guards": guards}


def test_pack_refuses_exports_whose_macros_or_guards_collide(tmp_path):
    a = (tmp_path / "a", _manifest({"ACC_W": "64", "PARAMS_SVH": ""}, {"PARAMS_SVH": "x"}))
    b = (tmp_path / "b", _manifest({"ACC_W": "48", "PARAMS_SVH": ""}, {"PARAMS_SVH": "y"}))
    msgs = tapapack.macro_clashes([a, b])
    assert any("macro `ACC_W is `64`" in m and "`48`" in m for m in msgs), msgs
    assert any("include guard PARAMS_SVH is around different text" in m for m in msgs)
    same = (tmp_path / "c", _manifest({"ACC_W": "64"}, {"COMMON_SVH": "x"}))
    also = (tmp_path / "d", _manifest({"ACC_W": "64"}, {"COMMON_SVH": "x"}))
    assert tapapack.macro_clashes([same, also]) == []  # one shared header, twice: fine
    old = tmp_path / "old"
    old.mkdir()
    m = _manifest({}, {})
    del m["macros"]
    (old / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(export_rtl.ExportUsage, match="without its macro table"):
        tapapack._export(old)


@pytest.mark.eda
@needs_verilator
def test_a_study_module_exports_at_another_point(tmp_path):
    """``--set`` on a study module (2026-11-27: refused, so the kernel exported the
    linear engine from a clone with config.py edited): the point's params.svh is rendered
    into the export's build directory and recorded in the manifest."""
    root = _study(tmp_path, "sa", "ua", 64)
    exp = tmp_path / "exp"
    m = export_rtl.export_rtl("ua", exp, root=root, inline_includes=True,
                              params={"ACC_W": 32})
    assert m["check"]["ok"] and m["params"]["ACC_W"] == 32
    assert any("headers rendered at {'ACC_W': 32}" in n for n in m["notes"]), m["notes"]
    assert "`define SA__ACC_W 32" in (exp / "rtl" / "ua.sv").read_text()
    hdr = next(f for f in m["files"] if f.get("role") == "generated header")
    assert hdr["origin"] == "study" and hdr["from"] == "hw/rtl/gen/params.svh rendered at " \
        "{'ACC_W': 32}", hdr
    with pytest.raises(export_rtl.ExportUsage, match="NOPE"):
        export_rtl.export_rtl("ua", tmp_path / "bad", root=root, inline_includes=True,
                              params={"NOPE": 1})


# ── review of 2026-11-27 ────────────────────────────────────────────────────────────────



@pytest.mark.eda
@needs_verilator
def test_two_units_of_one_study_share_their_files_byte_for_byte(tmp_path):
    """Two units of one study carry the module they share identically (the prefix is the
    study's name, not the top's: before, l4_eng and l4_unit's 14 shared files differed and
    could not be packed together)."""
    root = _study(tmp_path, "sx", "ua", 64)
    for top in ("ua", "ub"):
        (root / "hw" / "rtl" / f"{top}.sv").write_text(
            UNIT.format(m=top).replace("  always_ff", "  lane u_l (.d, .q());\n  always_ff"))
    (root / "hw" / "rtl" / "lane.sv").write_text(LANE)
    texts = []
    for top in ("ua", "ub"):
        exp = tmp_path / f"exp_{top}"
        m = export_rtl.export_rtl(top, exp, root=root, inline_includes=True)
        assert m["check"]["ok"] and m["macro_prefix"] == "sx"
        texts.append((exp / "rtl" / "lane.sv").read_bytes())
    assert texts[0] == texts[1]


def test_pack_refuses_two_studies_of_one_name(tmp_path):
    a = _manifest({}, {})
    a.update(macro_prefix="sa", study_commit="1" * 40)
    b = _manifest({}, {})
    b.update(macro_prefix="sa", study_commit="2" * 40)
    msgs = tapapack.macro_clashes([(tmp_path / "a", a), (tmp_path / "b", b)])
    assert any("export under the macro prefix sa" in m for m in msgs), msgs
    c = {**a}
    assert tapapack.macro_clashes([(tmp_path / "a", a), (tmp_path / "c", c)]) == []


def test_a_macro_an_untouched_file_reads_keeps_its_name(tmp_path):
    own, lib, hdr = tmp_path / "own.sv", tmp_path / "lib.sv", tmp_path / "params.svh"
    hdr.write_text("`ifndef PARAMS_SVH\n`define PARAMS_SVH\n`define W 8\n"
                   "`define COMMON_CELLS_ASSERTS_OFF\n`ifndef DEPTH\n`define DEPTH 4\n"
                   "`endif\n`endif\n")
    own.write_text("module own; logic [`W-1:0] x; endmodule\n")
    lib.write_text("module lib;\n`ifndef COMMON_CELLS_ASSERTS_OFF\n  initial;\n`endif\n"
                   "endmodule\n")
    renamed, kept = export_rtl.unit_macros("s", [own], [hdr], [lib])
    assert renamed == {"PARAMS_SVH": "S__PARAMS_SVH", "W": "S__W"}
    assert kept["COMMON_CELLS_ASSERTS_OFF"].startswith("read by lib.sv")
    assert kept["DEPTH"].startswith("an overridable default")


def test_the_macro_table_sees_every_branch_and_a_guard_after_timescale():
    assert export_rtl.defines("`ifdef X\n`define W 1\n`else\n`define W 2\n`endif\n") == {
        "W": "1 | 2"}
    g = export_rtl._GUARD.match("// c\n`timescale 1ns/1ps\n`ifndef G_SVH\n`define G_SVH\n")
    assert g is not None and g.group(1) == "G_SVH"
