"""S9 under hardware-style v1.3: a memory written in house two-process style (an addressed
array registered whole, ``mem_q <= mem_d``, after always_comb writes ``mem_d`` at an
address) is a finding at any size and says to write the word by index (and, over 1,024
bits, to use a memory module), while lanes of a pipeline copied whole are not storage;
intent attributes (``ram_style``, ``use_dsp``) are allowed anywhere with a reason; and
the library's one exemption: inside harness/lib/rtl/ a steering attribute (``mark_debug``)
or an xpm_* instance carrying an ``// asp-vendor: <reason>`` comment is a waived finding,
and the same comment does nothing in a study's RTL."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.hwtools.site import tool_path
from agentsparse.lint import core, sv

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

HEAD = """// Module:     {name}
// Function:   Lint probe.
// Golden:     model/x.py::f
// Latency:    1 cycle
// Interfaces: wr [valid-only]: we_valid, waddr, wdata;
//             rd [level]: raddr, rdata
// Parameters: none (module parameters W and DEPTH)

"""

MEM = HEAD + """module {name} #(
    parameter int unsigned W     = 32,  // word bits
    parameter int unsigned DEPTH = {depth}  // words
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     we_valid,
    input  logic [$clog2(DEPTH)-1:0] waddr,
    input  logic [            W-1:0] wdata,
    input  logic [$clog2(DEPTH)-1:0] raddr,
    output logic [            W-1:0] rdata
);
  {attr}logic [W-1:0] mem_d[DEPTH];  // next contents
  logic [W-1:0] mem_q[DEPTH];  // contents

  always_comb begin
    mem_d = mem_q;
    if (we_valid) mem_d[waddr] = wdata;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      mem_q <= '{{default: '0}};
    end else begin
      mem_q <= mem_d;
    end
  end

  assign rdata = mem_q[raddr];
endmodule
"""

LANES = HEAD.replace("wr [valid-only]: we_valid, waddr, wdata;\n//             rd [level]: "
                     "raddr, rdata", "in [level]: a; out [level]: y") + """module {name} #(
    parameter int unsigned W     = 8,  // lane bits
    parameter int unsigned LANES = 32  // lanes
) (
    input  logic                   clk,
    input  logic                   rst_n,
    input  logic [LANES*W-1:0]     a,
    output logic [LANES*W-1:0]     y
);
  logic [W-1:0] lane_d[LANES];  // next lane values
  logic [W-1:0] lane_q[LANES];  // lane values

  always_comb begin
    for (int unsigned i = 0; i < LANES; i++) begin
      lane_d[i] = a[W*i+:W];
      y[W*i+:W] = lane_q[i];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) lane_q <= '{{default: '0}};
    else lane_q <= lane_d;
  end
endmodule
"""


def _lint(path: Path) -> list:
    return core.lint_files([str(path)], run_tools=False).violations


def _s9(path: Path) -> list:
    return [x for x in _lint(path) if x.rule == "S9"]


def _write(d: Path, name: str, text: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.sv"
    path.write_text(text)
    return path


@needs_verilator
def test_whole_array_copy_is_a_finding_at_any_size(tmp_path):
    big = _s9(_write(tmp_path, "mem_big", MEM.format(name="mem_big", depth=256, attr="")))
    assert len(big) == 1 and "8192 bits" in big[0].message and "memory module" in \
        big[0].message and not big[0].waived
    small = _s9(_write(tmp_path, "mem_small", MEM.format(name="mem_small", depth=16,
                                                         attr="")))
    assert len(small) == 1 and "512 bits" in small[0].message and "by index" in \
        small[0].message and "memory module" not in small[0].message


@needs_verilator
def test_size_from_a_header_macro(tmp_path):
    (tmp_path / "gen").mkdir()
    (tmp_path / "gen" / "params.svh").write_text("// GENERATED\n`define DEPTH 1024\n")
    text = MEM.format(name="mem_macro", depth="`DEPTH", attr="").replace(
        "module mem_macro", '`include "params.svh"\n\nmodule mem_macro')
    got = _s9(_write(tmp_path, "mem_macro", text))
    assert len(got) == 1 and "32768 bits" in got[0].message


@needs_verilator
def test_pipeline_lanes_copied_whole_are_registers(tmp_path):
    assert not _s9(_write(tmp_path, "lanes", LANES.format(name="lanes")))


@pytest.fixture
def lib(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "pkg" / "harness" / "lib" / "rtl"
    d.mkdir(parents=True)
    monkeypatch.setattr(sv, "HARNESS_LIB_RTL", d.resolve())
    return d


ATTRS = HEAD.replace("wr [valid-only]: we_valid, waddr, wdata;\n//             rd [level]: "
                     "raddr, rdata", "in [level]: a; out [level]: y") + """module {name} (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    output logic y
);
  {comment}
  ({attr}) logic probe;
  assign probe = a;
  assign y = probe;
endmodule
"""


def _attrs(d: Path, name: str, attr: str, comment: str) -> list:
    return _s9(_write(d, name, ATTRS.format(name=name, attr=f"* {attr} *",
                                            comment=comment)))


@needs_verilator
def test_intent_attribute_with_a_reason_is_allowed_in_a_study(tmp_path):
    study = tmp_path / "study" / "hw" / "rtl"
    assert _attrs(study, "st_why", 'ram_style = "ultra"', "// why: URAM for the table") == []
    assert _attrs(study, "st_vendor", 'use_dsp = "yes"',
                  "// asp-vendor: a DSP closes timing") == []
    bare = _attrs(study, "st_bare", 'ram_style = "ultra"', "// a probe")
    assert len(bare) == 1 and "without a reason" in bare[0].message


@needs_verilator
def test_library_exemption_is_for_steering_attributes_with_a_reason(lib, tmp_path):
    waived = _attrs(lib, "lib_debug", 'mark_debug = "true"', "// asp-vendor: probe on card")
    assert len(waived) == 1 and waived[0].waived and "probe on card" in \
        waived[0].waiver_reason
    no_reason = _attrs(lib, "lib_bare", 'mark_debug = "true"', "// asp-vendor:")
    assert len(no_reason) == 1 and not no_reason[0].waived and "no reason" in \
        no_reason[0].message
    study = _attrs(tmp_path / "study" / "hw" / "rtl", "st_debug", 'mark_debug = "true"',
                   "// asp-vendor: probe on card")
    assert len(study) == 1 and not study[0].waived and "harness library" in study[0].message


XPM = HEAD.replace("wr [valid-only]: we_valid, waddr, wdata;\n//             rd [level]: "
                   "raddr, rdata", "in [level]: a; out [level]: y") + """module {name} (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    output logic y
);
  // asp-vendor: {reason}
  {prim} u_prim (
      .clk(clk),
      .a  (a),
      .y  (y)
  );
endmodule
"""


@needs_verilator
def test_library_xpm_exempt_but_other_primitives_never(lib):
    xpm = _s9(_write(lib, "lib_xpm", XPM.format(name="lib_xpm", prim="xpm_memory_sdpram",
                                                reason="URAM cascade the inference misses")))
    assert len(xpm) == 1 and xpm[0].waived
    lut = _s9(_write(lib, "lib_lut", XPM.format(name="lib_lut", prim="LUT6", reason="speed")))
    assert len(lut) == 1 and not lut[0].waived
