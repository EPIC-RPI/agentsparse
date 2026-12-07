"""S17 (hardware-style 1.4): a module that uses a
package names its items as ``pkg::name``; a package import in a module (``import pkg::*``,
and ``import pkg::name`` too) is a finding, because the design browser draws state
machines from yosys's reading and yosys's SystemVerilog reader rejects an import. Revisit
when the browser draws state machines under slang."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

PKG = """// Lint probe: a package.

package p_pkg;
  typedef enum logic [1:0] {
    IDLE,
    RUN,
    DONE
  } st_t;
endpackage
"""

HEAD = """// Module:     {name}
// Function:   S17 probe.
// Golden:     model/demo.py::{name}
// Latency:    1 cycle
// Interfaces: go [pulse]: go;
//             busy [level]: busy
// Parameters: none

"""

BODY = """{pre}module {name}{hdr} (
    input  logic clk,
    input  logic rst_n,
    input  logic go,
    output logic busy
);
{inner}  {T} state_q, state_d;
  always_comb begin
    state_d = state_q;
    unique case (state_q)
      {P}IDLE: if (go) state_d = {P}RUN;
      default: state_d = {P}IDLE;
    endcase
  end
  always_ff @(posedge clk) begin
    if (!rst_n) state_q <= {P}IDLE;
    else state_q <= state_d;
  end
  assign busy = (state_q != {P}IDLE);
endmodule
"""


def _s17(tmp_path: Path, name: str, pre="", hdr="", inner="", explicit=False):
    (tmp_path / "p_pkg.sv").write_text(PKG)
    p = "p_pkg::" if explicit else ""
    path = tmp_path / f"{name}.sv"
    path.write_text(HEAD.format(name=name) + pre + BODY.format(
        pre="", name=name, hdr=hdr, inner=inner, T=f"{p}st_t", P=p))
    report = lint.lint_files([path, tmp_path / "p_pkg.sv"], run_tools=False)
    return [v for v in report.violations if v.rule == "S17"]


@needs_verilator
def test_explicit_names_are_accepted(tmp_path):
    assert _s17(tmp_path, "expl", explicit=True) == []


@needs_verilator
def test_a_wildcard_import_in_the_header_is_s17_with_the_reason(tmp_path):
    (v,) = _s17(tmp_path, "wild", hdr="\n  import p_pkg::*;\n")
    assert "`import p_pkg::*`" in v.message and "`p_pkg::<name>`" in v.message
    assert "state machines from yosys's reading" in v.message and "slang" in v.message


@needs_verilator
def test_an_import_in_the_body_is_s17(tmp_path):
    (v,) = _s17(tmp_path, "body", inner="  import p_pkg::*;\n")
    assert "`import p_pkg::*`" in v.message


@needs_verilator
def test_a_named_import_is_s17_too(tmp_path):
    found = _s17(tmp_path, "named",
                 inner="  import p_pkg::st_t;\n  import p_pkg::IDLE;\n  import p_pkg::RUN;\n")
    assert len(found) == 3 and "`import p_pkg::st_t`" in found[0].message


@needs_verilator
def test_a_file_level_import_is_a_note_not_a_finding(tmp_path):
    """yosys reads an import outside every module and resolves values through it, not a
    type (measured 2026-11-26): a note naming the type form."""
    from agentsparse.lint import sv

    assert _s17(tmp_path, "filelvl", pre="import p_pkg::*;\n\n", explicit=True) == []
    f = sv.load(tmp_path / "filelvl.sv", "filelvl.sv")
    notes: list[str] = []
    sv._check_imports(f, lambda line, rule, msg: None, notes)
    assert len(notes) == 1 and "S17 note" in notes[0] and "p_pkg::<type>" in notes[0]


def test_imports_inside_a_package_and_dpi_imports_are_not_judged(tmp_path):
    from agentsparse.lint import sv

    (tmp_path / "q_pkg.sv").write_text(
        "// a package importing another\npackage q_pkg;\n  import p_pkg::*;\n"
        "  localparam int W = 2;  // width\nendpackage\n")
    f = sv.load(tmp_path / "q_pkg.sv", "q_pkg.sv")
    out = []
    sv._check_imports(f, lambda line, rule, msg: out.append((line, rule)))
    assert out == []
    (tmp_path / "dpi.sv").write_text(
        'module dpi;\n  import "DPI-C" function int c_add(int a, int b);\nendmodule\n')
    f = sv.load(tmp_path / "dpi.sv", "dpi.sv")
    sv._check_imports(f, lambda line, rule, msg: out.append((line, rule)))
    assert out == []
