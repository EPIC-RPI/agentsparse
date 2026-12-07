"""``asp equiv --against REV [--seq]`` (a module against itself at a git revision) and
``asp prove --init [--update]`` (property files regenerated after a port change)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.flow import params
from agentsparse.hwtools.site import tool_path
from agentsparse.verify import propgen, prove, seqequiv

TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found")

PIPE = """module pipe (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [3:0] in_data,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [3:0] out_data
);
  logic       full_q;
  logic [3:0] data_q;
  assign in_ready  = !full_q || out_ready;
  assign out_valid = full_q;
  assign out_data  = data_q;
  always_ff @(posedge clk) begin
    if (!rst_n) full_q <= 1'b0;
    else if (in_valid && in_ready) full_q <= 1'b1;
    else if (out_ready) full_q <= 1'b0;
    if (in_valid && in_ready) data_q <= in_data;
  end
endmodule
"""
# the same behaviour written another way (the load as a hold multiplexer)
SAME = PIPE.replace("    if (in_valid && in_ready) data_q <= in_data;",
                    "    if (in_ready) data_q <= in_valid ? in_data : data_q;")
WRONG = PIPE.replace("data_q <= in_data;", "data_q <= in_data + 4'd1;")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          cwd=root, check=True, capture_output=True, text=True).stdout


def _study(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nvisibility = "open"\nflavor = "rtl"\ntop = "pipe"\n'
        'package = "0"\n\n[target]\nclk_mhz = 300\n\n[harness]\nname = "none"\n'
        'baseline = "none"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"W": 4}\n\nfrom agentsparse.flow.params import finalize  # noqa\n\n'
        "finalize(globals())\n")
    (root / "hw" / "rtl" / "pipe.sv").write_text(PIPE)
    params.mirror_check(root, "rtl", {}, root / "hw" / "rtl" / "gen", regen=True)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "pipe")
    return root


@needs_sby
@pytest.mark.parametrize("text,verdict", [(SAME, "equal"), (WRONG, "differ")])
def test_seq_equiv_against_the_last_commit(tmp_path, text, verdict):
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "pipe.sv").write_text(text)
    out = seqequiv.run(root, "pipe", against="HEAD", seq=True, record=False, timeout=60,
                       echo=None)
    assert out["verdict"] == verdict, out
    if verdict == "differ":
        assert any("a_equal_out_data" in f for f in out["proof"]["failed"])
        assert out["proof"]["trace_cmd"].startswith("asp trace ")


@needs_sby
def test_seq_equiv_every_cycle_sees_the_idle_payload(tmp_path):
    """data_q has no reset, so the two copies' idle payloads start apart: equal where a
    sink may read them (out_valid high), not in every cycle."""
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "pipe.sv").write_text(SAME)
    out = seqequiv.run(root, "pipe", against="HEAD", every_cycle=True, record=False,
                       timeout=60, echo=None)
    assert out["verdict"] == "differ", out


def test_seq_equiv_refuses_a_missing_revision_and_names_payloads(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git absent")
    outs = [{"name": n, "direction": "output", "width": 1}
            for n in ("o_valid", "o_data", "o_last", "in_ready", "done")]
    assert seqequiv.payload_of(outs) == {"o_data": "o_valid", "o_last": "o_valid"}
    root = _study(tmp_path)
    if not TOOLS["ok"]:
        pytest.skip("sby absent")
    out = seqequiv.run(root, "pipe", against="nosuchrev", record=False, echo=None)
    assert not out["ok"] and "nosuchrev" in out["error"]


MOD = """module m (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       a_valid,
    output logic       a_ready,
    input  logic [7:0] a_data,
    output logic       b_valid,
    input  logic       b_ready,
    output logic [7:0] b_data,
    input  logic [3:0] mode
);
  assign a_ready = b_ready;
  assign b_valid = a_valid;
  assign b_data  = a_data ^ {4'd0, mode};
endmodule
"""


@needs_verilator
def test_prove_init_writes_stream_checkers_and_update_follows_a_port_change(tmp_path):
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "m.sv").write_text(MOD)
    out = propgen.write("m", root=root)
    path = Path(out["path"])
    text = path.read_text()
    assert out["streams"] == 2
    assert "asp_stream_in_chk #(.W($bits({a_data})))" in text
    assert "asp_stream_out_chk #(.W($bits({b_data})))" in text
    assert ".MODE_W($bits(mode))" in text and prove.parse(path).points == [{}]
    # the author's own property, naming a port that will be removed
    path.write_text(text.replace("endmodule", "  always_comb a_mode : assert (mode != 4'hf);\n"
                                 "endmodule", 1))
    (root / "hw" / "rtl" / "m.sv").write_text(
        MOD.replace(",\n    input  logic [3:0] mode", "").replace(" ^ {4'd0, mode}", "")
        .replace("    input  logic [7:0] a_data,", "    input  logic [7:0] a_data,\n"
                 "    input  logic       c_valid,\n    output logic       c_ready,")
        .replace("  assign a_ready = b_ready;", "  assign a_ready = b_ready;\n"
                 "  assign c_ready = 1'b1;"))
    up = propgen.write("m", root=root, update=True)
    new = path.read_text()
    assert up["removed"] == ["mode"] and "MODE_W" not in new.split(");", 2)[0]
    assert "mode" in up["still_named"]  # the author's assertion still names it
    assert up["added"] == ["c_ready", "c_valid"] and "input logic [C_VALID_W-1:0] c_valid" in new
    assert any("u_c_chk" in c for c in up["checkers_to_add"])
    assert "a_mode : assert" in new  # the body is kept
    with pytest.raises(ValueError, match="exists"):
        propgen.write("m", root=root)


MUL = """module pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [15:0] a,
    input  logic [15:0] b,
    output logic [31:0] y
);
  logic [31:0] y_q;
  assign y = y_q;
  always_ff @(posedge clk) y_q <= !rst_n ? '0 : a * b;
endmodule
"""
# the same product by shift and add: equal, and far beyond a 1 s budget for either engine
SHIFT_ADD = MUL.replace("y_q <= !rst_n ? '0 : a * b;", "y_q <= !rst_n ? '0 : prod(a, b);").replace(
    "  logic [31:0] y_q;", """  logic [31:0] y_q;
  function automatic logic [31:0] prod(input logic [15:0] x, input logic [15:0] z);
    prod = '0;
    for (int i = 0; i < 16; i++) if (z[i]) prod = prod + (32'(x) << i);
  endfunction""")


@needs_sby
def test_a_bounded_check_that_timed_out_says_how_far_it_got(tmp_path):
    """asp equiv on a module too large for its budget: the proof and the bounded check
    both run out of time. The verdict is unknown and names the depth the bounded check
    completed (here none), never "no counterexample within <the depth asked> cycles"."""
    root = _study(tmp_path)
    (root / "hw" / "rtl" / "pipe.sv").write_text(MUL)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "mul")
    (root / "hw" / "rtl" / "pipe.sv").write_text(SHIFT_ADD)
    out = seqequiv.run(root, "pipe", against="HEAD", seq=True, record=True, timeout=1,
                       depth=40, echo=None)
    assert out["verdict"] == "unknown", out
    detail = out["proof"]["detail"]
    assert "no counterexample within 40 cycles" not in detail, detail
    reached = out["proof"]["depth_reached"]
    assert reached is not None and reached < 40, out["proof"]
    assert (f"after {reached} of the 40 cycles asked" in detail if reached
            else "no depth completed (of 40 asked)" in detail), detail
    from agentsparse import results

    rec = next(r for r in results.load(root) if r["tier"] == "formal")
    assert rec["metrics"]["depth_reached"]["value"] == reached and rec["ok"] is False


# A property file written for a narrow point (its `// prove:` line) whose
# labelled assertion sits in a procedural loop over a study parameter: asp prove runs it at
# W=1, asp equiv read it at the study's W=4, and four assertions of one label stopped the
# yosys-slang front end ("Assert `count_id(cell->name) == 0' failed").
LOOP_PROPS = """// prove: W=1
`include "params.svh"
module pipe_props #(parameter int unsigned N = 1) (
    input logic clk, input logic rst_n, input logic [3:0] out_data
);
  always @(posedge clk) begin
    if (rst_n) begin
      for (int unsigned q = 0; q < N; q++) begin
        a_bit_defined : assert (out_data[q] == out_data[q]);
      end
    end
  end
endmodule

bind pipe pipe_props #(.N(`W)) u_props (.clk, .rst_n, .out_data);
"""


@needs_sby
def test_seq_equiv_keeps_a_property_file_to_the_points_it_names(tmp_path):
    root = _study(tmp_path)
    (root / "hw" / "fv").mkdir()
    (root / "hw" / "fv" / "pipe_props.sv").write_text(LOOP_PROPS)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "props")
    (root / "hw" / "rtl" / "pipe.sv").write_text(SAME)
    out = seqequiv.run(root, "pipe", against="HEAD~1", record=False, timeout=60,
                       echo=None)
    assert not out["ok"] and "count_id" not in str(out), out
    err = out["error"]
    assert "pipe_props.sv is written for W=1" in err and "W=4" in err, err
    assert "--set W=1" in err and "--no-props" in err, err
    out = seqequiv.run(root, "pipe", against="HEAD~1", overrides={"W": 1}, record=False,
                       timeout=60, echo=None)
    assert out["verdict"] == "equal" and out["props"], out
    out = seqequiv.run(root, "pipe", against="HEAD~1", props=False, record=False,
                       timeout=60, echo=None)
    assert out["verdict"] == "equal" and not out["props"], out


@needs_sby
def test_seq_equiv_refuses_a_defaults_only_property_file_off_the_defaults(tmp_path):
    """A file whose only '// prove:' line is empty names the defaults' point;
    read under --set at another point it could stop the front end."""
    root = _study(tmp_path)
    (root / "hw" / "fv").mkdir()
    (root / "hw" / "fv" / "pipe_props.sv").write_text(
        LOOP_PROPS.replace("// prove: W=1", "// prove:"))
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "props")
    out = seqequiv.run(root, "pipe", against="HEAD~1", overrides={"W": 2}, record=False,
                       timeout=60, echo=None)
    assert not out["ok"] and "count_id" not in str(out), out
    assert "written for the defaults" in out["error"] and "--no-props" in out["error"]
