"""``asp regress --coverage``: Verilator's coverage, merged and reported by
verilator_coverage; the per-module numbers are the tool's design-unit summary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_flow import study  # noqa: F401  (fixture)

from agentsparse.flow import regress, rtl
from agentsparse.hwtools.site import tool_path
from agentsparse.verify import coverage

FIX = Path(__file__).parent / "fixtures" / "prove"

REPORT = """Coverage Summary:
  line      : 100.0% ( 19/ 19)
Hierarchy Coverage Summary:
  keep_filter
    line      : 100.0% ( 19/ 19)
Design Unit Coverage Summary:
  abs_mag
    line      : 100.0% (  1/  1)
    toggle    : 98.0% ( 98/100)
  asp_stream_in_chk__W10_WB3
    line      : 100.0% ( 5/ 5)
    user      : 100.0% ( 2/ 2)
  asp_stream_in_chk__W11_WB3
    line      :  80.0% ( 4/ 5)
    user      :  50.0% ( 1/ 2)
"""


def test_design_unit_summary_is_read_and_specialisations_merged():
    units = coverage.parse_units(REPORT)
    assert units == {"abs_mag": {"line": [1, 1], "toggle": [98, 100]},
                     "asp_stream_in_chk": {"line": [9, 10], "user": [3, 4]}}


UNIT = """module unit (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       push_valid,
    output logic       push_ready,
    input  logic [7:0] push_data,
    output logic       pop_valid,
    input  logic       pop_ready,
    output logic [7:0] pop_data
);
  logic [2:0] count;
  logic unused;
  assign unused = ^count;
  asp_fifo #(.WIDTH(8), .DEPTH(4)) u_fifo (.clk, .rst_n, .push_valid, .push_ready,
      .push_data, .pop_valid, .pop_ready, .pop_data, .count);
endmodule
"""


@pytest.mark.skipif(not rtl.sim_tools()["ok"] or tool_path("verilator_coverage") is None,
                    reason="simulator absent: Verilator, cocotb or verilator_coverage")
def test_regress_coverage_per_module(study):  # noqa: F811
    (study / "hw" / "rtl" / "unit.sv").write_text(UNIT)
    (study / "tb" / "unit").mkdir(parents=True)
    (study / "tb" / "unit" / "test_unit.py").write_text((FIX / "test_fifo_fill.py").read_text())
    out = regress.Run(study, through="sim_rtl", record=False, echo=None, coverage=True,
                      only=["mirror", "sim_rtl"]).run()
    step = next(s for s in out["steps"] if s["name"] == "sim_rtl")
    assert step["status"] == "pass", step
    doc = json.loads(Path(step["data"]["coverage"]).read_text())
    assert set(doc["modules"]) == {"unit", "asp_fifo"}
    assert doc["modules"]["asp_fifo"]["line"][1] > 0 and doc["modules"]["asp_fifo"]["toggle"]
    # the library FIFO's property file is bound in: its cover statements were counted
    assert doc["checkers"]["asp_stream_out_chk"]["user"] == [2, 2]
    assert Path(doc["artifacts"]["annotated"]).is_dir()
