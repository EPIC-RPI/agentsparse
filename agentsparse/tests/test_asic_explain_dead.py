"""asp asic explain at a baseline point cited the candidate's lines, logic dead at the
baseline (2026-11-29, a fresh-user study): paths of the baseline point are explained at
that point, and the flat RTL has constant selects pruned (a guard: an operator of a
disabled branch is never a path's source)."""

from __future__ import annotations

import pytest

from agentsparse.asic import explain
from agentsparse.asic.design import Design
from agentsparse.hwtools.site import tool_path

RTL = """module pick (input logic clk, input logic [7:0] a, input logic [7:0] b,
             output logic [15:0] y);
  localparam int APPROX = 0;
  logic [15:0] d;
  always_comb begin
    if (APPROX != 0) d = a * b;   // dead at APPROX = 0
    else d = {8'd0, a} + {8'd0, b};
  end
  always_ff @(posedge clk) y <= d;
endmodule
"""


@pytest.mark.skipif(not tool_path("yosys"), reason="yosys not found")
def test_dead_operators_are_not_in_the_flat_rtl(tmp_path):
    src = tmp_path / "pick.sv"
    src.write_text(RTL)
    d = Design(top="pick", sources=[src], include_dirs=[])
    mod = explain.flat_rtl(d, tool_path("yosys"))
    types = {c["type"] for c in mod["cells"].values()}
    assert "$add" in types and "$mul" not in types, types


def test_paths_of_the_baseline_point_explain_the_baseline(tmp_path, monkeypatch, capsys):
    """2026-11-29 (a fresh-user study): paths written by asp asic --role baseline,
    explained without --role baseline, were matched to the candidate's RTL and named its
    lines, dead at the baseline. The baseline point is explained, and said; paths of any
    other point are warned of."""
    from agentsparse.asic import design as design_mod
    from agentsparse.asic import run

    cand = Design(top="pick", sources=[tmp_path / "pick.sv"], root=tmp_path)
    base = Design(top="pick", sources=[tmp_path / "pick.sv"], root=tmp_path,
                  params={"APPROX": 0})
    dirs = {id(cand): tmp_path / "build" / "default" / "asic" / "pick",
            id(base): tmp_path / "build" / "APPROX-0_baseline" / "asic" / "pick"}
    monkeypatch.setattr(run, "_default_workdir", lambda d: dirs[id(d)])
    monkeypatch.setattr(design_mod, "baseline_point", lambda *a, **k: base)
    monkeypatch.setattr(design_mod, "with_library", lambda d: d)
    paths = dirs[id(base)] / "tt" / "synth_clk300" / "paths_tt_pre.json"
    got = explain._design_of_paths(cand, paths, None, {"overrides": {}})
    assert got is base and "the [baseline] point's" in capsys.readouterr().out
    own = dirs[id(cand)] / "tt" / "paths_tt_pre.json"
    assert explain._design_of_paths(cand, own, None, {}) is cand
    assert capsys.readouterr().out == ""
    other = tmp_path / "build" / "K-4" / "asic" / "pick" / "paths_tt_pre.json"
    monkeypatch.setattr(design_mod, "baseline_point", lambda *a, **k: None)
    assert explain._design_of_paths(cand, other, None, {}) is cand
    assert "WARNING" in capsys.readouterr().out
