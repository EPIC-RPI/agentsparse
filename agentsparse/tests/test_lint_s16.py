"""S16 (advisory): one responsibility per module. The measures (lint/responsibility.py)
and the advisory finding, which is reported, may be waived, and never fails the lint."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import core, responsibility, sv, tools, vtree

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

LONG = " ".join(["word"] * 85)

# Three pipeline stages in packed structs and one always_comb, beside four independent
# pieces of state (a toggle, a counter, a running maximum, a flag) and a long Function
# text whose second line starts like a tag (`Key side:`).
FOLDED = """// Module:     folded
// Function:   Several jobs in one block. {long}
//             Key side: more words follow here.
// Golden:     model/demo.py::folded
// Latency:    3 cycles from a_valid to y_valid
// Interfaces: a [stream]: a_valid, a_ready, a_data;
//             y [stream]: y_valid, y_ready, y_data;
//             side [level]: tick, par, cnt, top
// Parameters: none
module folded (
    input  logic clk,
    input  logic rst_n,
    input  logic a_valid,
    output logic a_ready,
    input  logic [7:0] a_data,
    output logic y_valid,
    input  logic y_ready,
    output logic [7:0] y_data,
    input  logic tick,
    output logic par,
    output logic [7:0] cnt,
    output logic [7:0] top
);
  typedef struct packed {{
    logic v;  // a token is here
    logic [7:0] d;  // its value
  }} st_t;
  typedef struct packed {{
    logic par;  // toggles on every tick
    logic [7:0] cnt;  // counts accepted tokens
    logic [7:0] top;  // the largest value seen
    logic seen;  // a token was accepted
  }} sm_t;
  st_t s1_q, s1_d, s2_q, s2_d, s3_q, s3_d;
  sm_t sm_q, sm_d;
  logic e1, e2, e3, take;
  assign e3 = !s3_q.v || y_ready;
  assign e2 = !s2_q.v || e3;
  assign e1 = !s1_q.v || e2;
  assign a_ready = e1;
  assign take = a_valid && a_ready;
  always_comb begin
    sm_d = sm_q;
    s1_d = s1_q;
    s2_d = s2_q;
    s3_d = s3_q;
    if (tick) sm_d.par = !sm_q.par;
    if (take) sm_d.cnt = sm_q.cnt + 8'd1;
    if (take && a_data > sm_q.top) sm_d.top = a_data;
    if (take) sm_d.seen = 1'b1;
    if (e1) s1_d = '{{v: take, d: a_data}};
    if (e2) s2_d = '{{v: s1_q.v, d: s1_q.d ^ 8'h0f}};
    if (e3) s3_d = '{{v: s2_q.v, d: s2_q.d + 8'd3}};
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      sm_q <= '0;
      s1_q <= '0;
      s2_q <= '0;
      s3_q <= '0;
    end else begin
      sm_q <= sm_d;
      s1_q <= s1_d;
      s2_q <= s2_d;
      s3_q <= s3_d;
    end
  end
  assign y_valid = s3_q.v;
  assign y_data = s3_q.d;
  assign {{par, cnt, top}} = {{sm_q.par, sm_q.cnt, sm_q.top}};
endmodule
"""

SMALL = """// Module:     one_reg
// Function:   Registers its input.
// Golden:     model/demo.py::one_reg
// Latency:    1 cycle
// Interfaces: in [level]: a; out [level]: y
// Parameters: none
module one_reg (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    output logic y
);
  logic y_q;
  always_ff @(posedge clk) begin
    if (!rst_n) y_q <= 1'b0;
    else y_q <= a;
  end
  assign y = y_q;
endmodule
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / f"{name}.sv"
    p.write_text(text)
    return p


def _measures(path: Path) -> responsibility.Measures:
    exe = tools.find("verilator", "verilator")
    t = vtree.run(path, [path.parent], [path.parent], exe)
    f = sv.load(path, path.name)
    mod = vtree.modules(t.link, path, t.meta)[0]
    return sv.measures(f, mod)


@needs_verilator
def test_measures_of_a_folded_module(tmp_path):
    m = _measures(_write(tmp_path, "folded", FOLDED.format(long=LONG)))
    # the `Key side:` continuation line is part of the Function text
    assert m.function_words == 5 + 85 + 6
    assert m.streams == 2
    assert m.folded_stages == 3 and m.stages == ["s1_q.v", "s2_q.v", "s3_q.v"]
    # par, cnt, top are recurrences (seen is set, never read back); the stage valid bits
    # hold on a stall, so they form one group; the data fields only move forward
    assert ["sm_q.par"] in m.groups and ["sm_q.cnt"] in m.groups and ["sm_q.top"] in m.groups
    assert not any("sm_q.seen" in g for g in m.groups)
    assert not any(x.endswith(".d") for g in m.groups for x in g)
    assert m.state_groups == 4
    assert m.top_blocks == 2 + 4  # always_comb, always_ff, four assigns with an operator


@needs_verilator
def test_advisory_is_reported_and_never_fails(tmp_path):
    path = _write(tmp_path, "folded", FOLDED.format(long=LONG))
    report = lint.lint_files([path], run_tools=False)
    s16 = [v for v in report.violations if v.rule == "S16"]
    assert len(s16) == 1 and s16[0].advisory
    assert "3 signs of more than one responsibility" in s16[0].message
    assert "named sub-units" in s16[0].message
    assert s16[0].format().endswith("[advisory]")
    assert s16 not in [report.unwaived] and all(v.rule != "S16" for v in report.unwaived)
    assert "S16" not in report.counts()
    assert report.summary().endswith("1 advisory") or "1 advisory" in report.summary()
    assert report.to_dict()["summary"]["advisory"] == 1


@needs_verilator
def test_small_module_has_no_advisory(tmp_path):
    report = lint.lint_files([_write(tmp_path, "one_reg", SMALL)], run_tools=False)
    assert not [v for v in report.violations if v.rule == "S16"]
    m = _measures(tmp_path / "one_reg.sv")
    assert (m.state_groups, m.folded_stages, m.function_words) == (0, 0, 3)


@needs_verilator
def test_short_function_and_one_state_group_is_one_sign_only(tmp_path):
    # the same module with a short Function text: three signs remain (state groups,
    # folded stages); lowering to one sign by raising the stage threshold stays silent
    path = _write(tmp_path, "folded", FOLDED.format(long="short"))
    ctx_thresholds = dict(responsibility.THRESHOLDS, folded_stages=9)
    m = _measures(path)
    assert m.signs(ctx_thresholds) == ["state_groups"]


@needs_verilator
def test_s16_can_be_waived(tmp_path):
    path = _write(tmp_path, "folded", FOLDED.format(long=LONG))
    report = lint.lint_files([path], run_tools=False)
    rel = next(v.file for v in report.violations if v.rule == "S16")
    core._apply_waivers(report, [{"file": rel, "rule": "S16", "reason": "one job"}])
    s16 = next(v for v in report.violations if v.rule == "S16")
    assert s16.waived and not report.advisories
    assert "S16" in lint.rules.BY_ID
