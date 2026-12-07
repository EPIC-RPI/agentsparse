"""S9 under hardware-style 1.4: an array that is
read whole (every word at once: a register bank, a capture buffer) is exempt from the
whole-array-copy finding, and a declared register bank read whole may be unreset. Lint
decides "read whole" from the code, never from a comment, and on the safe side:
exempt only the whole array, or words at fixed indices, assigned as they are
to an output port, plus the default copy into a next-state array read by nothing but its
registering. A read at an index holding a signal, or a word picked by comparing its loop
index with a signal (an if decoder, an AND-OR decoder), is a read at an address; anything
else (another name, an expression, a condition, an instance port, a function, a read of the
next-state array) is a case lint cannot tell: the finding stays and says how to get out."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path

pytestmark = pytest.mark.skipif(tool_path("verilator") is None,
                                reason="verilator not found (lint reads its tree)")

HEADER = """// Module:     {name}
// Function:   S9 read-whole probe.
// Golden:     model/x.py::{name}
// Latency:    1 cycle
// Interfaces: see the port list
// Parameters: none

"""


def _lint(tmp_path: Path, name: str, body: str):
    path = tmp_path / f"{name}.sv"
    path.write_text(HEADER.format(name=name) + body)
    report = lint.lint_files([path], run_tools=False)
    s9 = [v for v in report.violations if v.rule == "S9"]
    notes = [n for n in report.notes if "S9" in n or "register bank" in n]
    return s9, notes


# A capture buffer: 8 words loaded one at a time through a next-state copy written at an
# address, then registered whole (the op_seq_fetch shape). {read} says how it is read.
CAPTURE = """module {name} (
    input  logic        clk,
    input  logic        we,
    input  logic [2:0]  waddr,
    input  logic [31:0] wdata,
    input  logic [2:0]  idx,
    input  logic        sel,
    output logic [31:0] word,
    output logic [7:0][31:0] all_words
);
  logic [7:0][31:0] buf_q, buf_d;
  always_comb begin
    buf_d = buf_q;
    if (we) buf_d[waddr] = wdata;
  end
  always_ff @(posedge clk) begin
    buf_q <= buf_d;
  end
{read}
endmodule
"""


def _capture(tmp_path, name, read):
    return _lint(tmp_path, name, CAPTURE.format(name=name, read=read))


# -- accepted -----------------------------------------------------------------------------------


def test_a_copy_read_whole_is_exempt_with_a_note(tmp_path):
    s9, notes = _capture(tmp_path, "cap_whole", "  assign all_words = buf_q;\n"
                                                "  assign word = all_words[0];\n")
    assert s9 == [], [v.format() for v in s9]
    (note,) = [n for n in notes if "exempt" in n]
    assert "`buf_q` (256 bits) is copied whole from `buf_d`" in note and "read whole" in note


def test_words_read_one_by_one_are_not_taken_as_read_whole(tmp_path):
    read = ("  for (genvar g = 0; g < 8; g++) begin : g_out\n"
            "    assign all_words[g] = buf_q[g];\n  end\n  assign word = '0;\n")
    (v,) = _capture(tmp_path, "cap_gen", read)[0]
    assert "lint cannot tell whether it is read whole" in v.message
    assert "reads one word" in v.message


def test_a_declared_register_bank_read_whole_may_be_unreset(tmp_path):
    body = """module bank_whole (
    input  logic          clk,
    input  logic          we,
    input  logic [5:0]    waddr,
    input  logic [31:0]   wdata,
    output logic [63:0][31:0] regs
);
  // register bank: 64 captured words, read all at once by the host
  logic [63:0][31:0] bank_q;
  always_ff @(posedge clk) begin
    if (we) bank_q[waddr] <= wdata;
  end
  assign regs = bank_q;
endmodule
"""
    s9, notes = _lint(tmp_path, "bank_whole", body)
    assert s9 == [], [v.format() for v in s9]
    assert any("register bank `bank_q`: 2048 flip-flops, not reset, read whole" in n
               for n in notes)


# -- rejected -----------------------------------------------------------------------------------


def test_a_copy_read_at_an_address_keeps_the_finding(tmp_path):
    s9, _ = _capture(tmp_path, "cap_addr", "  assign word = buf_q[idx];\n"
                                           "  assign all_words = '0;\n")
    (v,) = s9
    assert "whole after always_comb writes `buf_d` at an address" in v.message
    assert "it is read at an address (line" in v.message and "`buf_q[idx]`" in v.message


def test_a_word_picked_by_comparing_the_loop_index_is_a_read_at_an_address(tmp_path):
    read = ("  always_comb begin\n    word = '0;\n    for (int i = 0; i < 8; i++)\n"
            "      if (idx == 3'(i)) word = buf_q[i];\n  end\n  assign all_words = '0;\n")
    (v,) = _capture(tmp_path, "cap_decoder", read)[0]
    assert "it is read at an address" in v.message and "chosen by" in v.message


def test_a_word_chosen_by_another_condition_is_not_taken_as_read_whole(tmp_path):
    read = "  assign word = sel ? buf_q[0] : buf_q[1];\n  assign all_words = '0;\n"
    (v,) = _capture(tmp_path, "cap_mux", read)[0]
    assert "lint cannot tell whether it is read whole" in v.message
    assert "goes into an expression or a selection" in v.message
    assert "declare a register bank: `// register bank: <what the words are>`" in v.message


def test_an_array_reaching_an_instance_cannot_be_told(tmp_path):
    (tmp_path / "sink.sv").write_text(HEADER.format(name="sink") + """module sink (
    input  logic [7:0][31:0] d,
    input  logic [2:0]       i,
    output logic [31:0]      y
);
  assign y = d[i];
endmodule
""")
    read = "  sink u_sink (.d(buf_q), .i(idx), .y(word));\n  assign all_words = '0;\n"
    (v,) = _capture(tmp_path, "cap_inst", read)[0]
    assert "lint cannot tell whether it is read whole" in v.message
    assert "instance's port" in v.message


def test_the_comment_does_not_decide_a_bank_read_at_an_address(tmp_path):
    body = """module bank_addr (
    input  logic        clk,
    input  logic        we,
    input  logic [5:0]  waddr,
    input  logic [5:0]  raddr,
    input  logic [31:0] wdata,
    output logic [31:0] rdata
);
  // register bank: 64 words
  logic [63:0][31:0] bank_q;
  always_ff @(posedge clk) begin
    if (we) bank_q[waddr] <= wdata;
  end
  assign rdata = bank_q[raddr];
endmodule
"""
    (v,) = _lint(tmp_path, "bank_addr", body)[0]
    assert "declared a register bank" in v.message and "not reset" in v.message
    assert "a register bank that is not reset must be read whole" in v.message


def test_an_undeclared_array_read_whole_is_told_it_may_be_a_bank(tmp_path):
    body = """module big_whole (
    input  logic          clk,
    input  logic          we,
    input  logic [5:0]    waddr,
    input  logic [31:0]   wdata,
    output logic [63:0][31:0] regs
);
  logic [63:0][31:0] big_q;
  always_ff @(posedge clk) begin
    if (we) big_q[waddr] <= wdata;
  end
  assign regs = big_q;
endmodule
"""
    (v,) = _lint(tmp_path, "big_whole", body)[0]
    assert "more than 1,024" in v.message
    assert "it is read whole, so it may instead be declared a register bank" in v.message


# -- adversarial forms: a 16 x 8 array written at an address through
# a next-state copy, read in one form each. Only `whole` is exempt: words at generate
# indices (`genfor`) and one word at a constant are not (one word of an unpacked array
# synthesises differently in the two forms, yosys).

READS = {
    "whole": ("output logic [127:0] out", "assign out = rec_q;"),
    "genfor": ("output logic [127:0] out", "for (genvar i = 0; i < 16; i++) begin : g\n"
               "    assign out[i*8 +: 8] = rec_q[i];\n  end"),
    "addr": ("output logic [7:0] out", "assign out = rec_q[raddr];"),
    "alias": ("output logic [7:0] out", "logic [15:0][7:0] alias_w;\n  assign alias_w = rec_q;"
              "\n  assign out = alias_w[raddr];"),
    "partsel": ("output logic [7:0] out", "logic [127:0] flat_w;\n  assign flat_w = rec_q;\n"
                "  assign out = flat_w[raddr*8 +: 8];"),
    "partdirect": ("output logic [7:0] out", "assign out = rec_q[raddr[3:2]*4 + 0];"),
    "nextstate": ("output logic [7:0] out", "assign out = rec_d[raddr];"),
    "wiremux": ("output logic [7:0] out", "logic [7:0] w0, w1, w2, w3;\n  assign w0 = rec_q[0];"
                "\n  assign w1 = rec_q[1];\n  assign w2 = rec_q[2];\n  assign w3 = rec_q[3];\n"
                "  assign out = raddr[1] ? (raddr[0] ? w3 : w2) : (raddr[0] ? w1 : w0);"),
    "ternmux": ("output logic [7:0] out", "assign out = raddr[1] ? (raddr[0] ? rec_q[3] : "
                "rec_q[2]) : (raddr[0] ? rec_q[1] : rec_q[0]);"),
    "funcarg": ("output logic [7:0] out", "function automatic logic [7:0] pick(input logic "
                "[3:0] a);\n    return rec_q[a];\n  endfunction\n  assign out = pick(raddr);"),
    "loopdec": ("output logic [7:0] out", "always_comb begin\n    out = '0;\n    for (int i = 0;"
                " i < 16; i++) if (raddr == 4'(i)) out = rec_q[i];\n  end"),
    "orreduce": ("output logic [7:0] out", "always_comb begin\n    out = '0;\n    for (int i = 0;"
                 " i < 16; i++) out = out | (rec_q[i] & {8{raddr == 4'(i)}});\n  end"),
}
ADDRESS = {"addr", "partdirect", "loopdec", "orreduce", "funcarg"}


def _probe(tmp_path: Path, read: str):
    port, body = READS[read]
    name = f"p_{read}"
    return _lint(tmp_path, name, f"""module {name} (
    input  logic       clk,
    input  logic       we,
    input  logic [3:0] waddr,
    input  logic [7:0] wdata,
    input  logic [3:0] raddr,
    {port}
);
  logic [15:0][7:0] rec_q, rec_d;
  always_comb begin
    rec_d = rec_q;
    if (we) rec_d[waddr] = wdata;
  end
  always_ff @(posedge clk) rec_q <= rec_d;
  {body}
endmodule
""")


@pytest.mark.parametrize("read", ["whole"])
def test_the_exempt_forms(tmp_path, read):
    s9, notes = _probe(tmp_path, read)
    assert s9 == [] and any("exempt" in n for n in notes), [v.format() for v in s9]


@pytest.mark.parametrize("read", sorted(set(READS) - {"whole"}))
def test_every_disguised_read_keeps_the_finding(tmp_path, read):
    s9, notes = _probe(tmp_path, read)
    (v,) = s9
    assert "whole after always_comb writes `rec_d` at an address" in v.message
    if read in ADDRESS:
        assert "it is read at an address" in v.message, v.message
    else:
        assert "lint cannot tell whether it is read whole" in v.message, v.message
        assert "declare a register bank" in v.message
    assert not any("exempt" in n for n in notes)


def test_an_unreset_bank_read_through_an_and_or_decoder_is_a_finding(tmp_path):
    body = """module bankc_orr (
    input  logic        clk,
    input  logic        we,
    input  logic [5:0]  waddr,
    input  logic [31:0] wdata,
    input  logic [5:0]  raddr,
    output logic [31:0] out,
    output logic [7:0]  cnt
);
  // register bank: 64 words of a probe
  logic [31:0] bank_q [64];
  logic [7:0] cnt_q, cnt_d;
  assign cnt_d = cnt_q + 8'd1;
  assign cnt = cnt_q;
  always_ff @(posedge clk) begin
    if (we) bank_q[waddr] <= wdata;
    cnt_q <= cnt_d;
  end
  always_comb begin
    out = '0;
    for (int i = 0; i < 64; i++) out = out | (bank_q[i] & {32{raddr == 6'(i)}});
  end
endmodule
"""
    s9, notes = _lint(tmp_path, "bankc_orr", body)
    (v,) = s9
    assert "a register bank that is not reset must be read whole" in v.message
    assert "is read at an address" in v.message and "chosen by" in v.message
    assert not any("not reset, read whole" in n for n in notes)
