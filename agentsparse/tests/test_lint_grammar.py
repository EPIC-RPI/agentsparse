"""The hardware-style contract: the `Interfaces:` group grammar and the machine-readable
`Latency:` expression (parsers, lint findings, the per-file readers other tools call), and
the package's own headers written in the grammar."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.harness.memory_path import kernel
from agentsparse.harness.memory_path.model import config as mp_config
from agentsparse.hwtools.site import tool_path
from agentsparse.lint.headers import (
    KINDS,
    LatencyError,
    PortInfo,
    eval_latency,
    interface_problems,
    parse_interfaces,
    parse_latency,
    split_entries,
)

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

PKG = Path(lint.__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "lint"


def sv(tmp_path: Path, name: str, interfaces: str, ports: str, latency: str = "1 cycle",
       params: str = "none", body: str = "") -> Path:
    lines = interfaces.split("\n")
    head = "\n".join([f"// Interfaces: {lines[0]}"] + [f"//             {x}" for x in lines[1:]])
    path = tmp_path / f"{name}.sv"
    path.write_text(f"""// Module:     {name}
// Function:   Test module.
// Golden:     none (structural)
// Latency:    {latency}
{head}
// Parameters: {params}

module {name} #(
    parameter int unsigned W = 2  // data width
) (
{ports}
);
{body}
endmodule
""")
    return path


FIFO_PORTS = """    input  logic       clk,
    input  logic       rst_n,
    input  logic       push_valid,
    output logic       push_ready,
    input  logic [W-1:0] push_data,
    output logic       pop_valid,
    input  logic       pop_ready,
    output logic [W-1:0] pop_data,
    output logic [W-1:0] count"""
FIFO_BODY = """  assign push_ready = pop_ready;
  assign pop_valid = push_valid;
  assign pop_data = push_data;
  assign count = '0;"""
FIFO_IF = ("push [stream]: push_valid, push_ready, push_data (in);\n"
           "pop [stream]: pop_* (out);\ncount [level]: count")


def s2(report) -> list[str]:
    return [v.message for v in report.unwaived if v.rule == "S2"]


# -- the parsers --------------------------------------------------------------------------------


def test_split_at_depth_zero_semicolons_only():
    assert split_entries("a (x; y); b") == ["a (x; y)", "b"]
    assert split_entries(" ; a;;b ;") == ["a", "b"]


def test_grammar_free_and_none():
    tag = parse_interfaces("in [stream]: in_valid, in_ready, in_data (one per cycle; held); "
                           "cfg [static]: cfg_* ; rd port [memory]: rd_addr -> rd_data.")
    assert tag.style == "grammar" and not tag.problems
    assert [(g.label, g.kind, g.names) for g in tag.groups] == [
        ("in", "stream", ["in_valid", "in_ready", "in_data"]), ("cfg", "static", ["cfg_*"]),
        ("rd port", "memory", ["rd_addr", "rd_data"])]
    assert tag.groups[0].note == "one per cycle; held"
    assert parse_interfaces("a, b (operands, no handshake); y (sum)").style == "free"
    # brackets inside a note of a 0.4 tag do not make it look like the grammar
    assert parse_interfaces("counters (counter k at [CNT_W*k +: CNT_W])").style == "free"
    assert parse_interfaces("none").style == "none"


def test_grammar_syntax_problems():
    tag = parse_interfaces("x [bogus]: a b; c; x [level]: d")
    msgs = " | ".join(tag.problems)
    assert "kind `[bogus]`" in msgs and "`a b` is not a port name" in msgs
    assert "entry `c` is not" in msgs and "label `x` is used by two groups" in msgs
    assert set(KINDS) == {"stream", "valid-only", "req/resp", "pulse", "static", "memory",
                          "level"}


def _ports(*spec: str) -> list[PortInfo]:
    out = []
    for s in spec:
        d, name = s.split()
        out.append(PortInfo(name, {"i": "input", "o": "output"}[d]))
    return out


def test_every_port_in_exactly_one_group():
    ports = _ports("i clk", "i rst_n", "i a_valid", "o a_ready", "i a_data", "o y")
    tag = parse_interfaces("a [stream]: a_*; extra [level]: bogus_sig, q_*")
    msgs = " | ".join(interface_problems(tag, ports))
    assert "names `bogus_sig`, which is not a port" in msgs
    assert "`q_*` matches no port" in msgs
    assert "does not name port(s) y (" in msgs
    tag = parse_interfaces("a [stream]: a_*; dup [level]: a_data, y")
    assert any("`a_data` is in two groups" in m for m in interface_problems(tag, ports))


@pytest.mark.parametrize("text, ports, needle", [
    ("s [stream]: a_valid, a_data", ("i a_valid", "i a_data"), "exactly one `<s>_valid`"),
    ("s [stream]: a_valid, a_ready, b_data", ("i a_valid", "o a_ready", "i b_data"),
     "does not start with the stream's name `a_`"),
    ("s [level]: a_valid, a_ready", ("i a_valid", "o a_ready"), "a ready belongs"),
    ("s [static]: a_valid", ("i a_valid",), "a valid belongs"),
    ("s [valid-only]: a_valid, b_en, x", ("i a_valid", "i b_en", "i x"),
     "exactly one qualifier"),
    ("s [req/resp]: start, go", ("i start", "i go"), "opposite directions"),
])
def test_kinds_must_agree_with_their_ports(text, ports, needle):
    msgs = interface_problems(parse_interfaces(text), _ports(*ports))
    assert any(needle in m for m in msgs), msgs


def test_kinds_that_agree_are_clean():
    ports = _ports("i m_arvalid", "o m_arready", "i m_araddr", "i in_valid", "i a", "i b",
                   "i start", "o done", "i cfg_len")
    tag = parse_interfaces("AXI AR [stream]: m_ar*; operands [valid-only]: in_valid, a, b; "
                           "job [req/resp]: start, done; cfg [static]: cfg_len")
    assert interface_problems(tag, ports) == []


def test_latency_forms():
    lat = parse_latency("2*N_IN + (MAX_MAG - T) + 4 cycles from start to done")
    assert lat.expr == "2*N_IN + (MAX_MAG - T) + 4" and lat.names == ["N_IN", "MAX_MAG", "T"]
    assert lat.rest == "from start to done"
    assert eval_latency(lat, {"N_IN": 64, "MAX_MAG": 128, "T": 100}) == 160
    assert parse_latency("0 (combinational)").expr == "0"
    assert parse_latency("combinational").expr == "0"
    assert parse_latency("combinational (ready follows in the same cycle)").expr == "0"
    assert parse_latency("1 cycle: count includes a transfer").expr == "1"
    assert eval_latency(parse_latency("clog2(N) + N/3 cycles"), {"N": 8}) == 5
    for prose in ("combinational keep; the tie count ...", "(MAX_MAG - T + 1) scan cycles + 1",
                  "first request 1 cycle after start", "as its children", "about n cycles",
                  "packing: 1 cycle from the word", "2**N cycles", "f(N) cycles"):
        assert parse_latency(prose) is None, prose
    with pytest.raises(LatencyError, match="needs a value for T"):
        eval_latency(lat, {"N_IN": 1, "MAX_MAG": 1})


# -- lint over files ----------------------------------------------------------------------------


@needs_verilator
def test_grammar_header_lints_clean(tmp_path):
    path = sv(tmp_path, "gfifo", FIFO_IF, FIFO_PORTS, body=FIFO_BODY)
    report = lint.lint_files([path], run_tools=False)
    assert report.ok, [v.format() for v in report.violations]
    assert not any("deprecated" in n for n in report.notes)
    groups = report.headers["gfifo"]["interface_groups"]
    assert [g["ports"] for g in groups] == [["push_valid", "push_ready", "push_data"],
                                           ["pop_valid", "pop_ready", "pop_data"], ["count"]]


@needs_verilator
def test_grammar_findings_are_s2(tmp_path):
    bad = FIFO_IF.replace("count [level]: count", "count [pulse]: count, pop_ready")
    path = sv(tmp_path, "gfifo", bad, FIFO_PORTS, body=FIFO_BODY)
    msgs = s2(lint.lint_files([path], run_tools=False))
    assert any("`pop_ready` is in two groups" in m for m in msgs)
    assert any("a ready belongs to a `[stream]` group" in m for m in msgs)


@needs_verilator
def test_free_form_header_is_a_deprecation_note_not_a_violation(tmp_path):
    path = sv(tmp_path, "ofifo", "push_valid/push_ready/push_data (in); pop_* (out); count",
              FIFO_PORTS, body=FIFO_BODY)
    report = lint.lint_files([path], run_tools=False)
    assert report.ok
    assert any(n.startswith("deprecated: 1 file(s)") and "ofifo.sv" in n for n in report.notes)
    assert report.headers["ofifo"]["interface_groups"] is None


@needs_verilator
def test_latency_names_must_be_parameters(tmp_path):
    ports = "    input logic clk,\n    input logic [W-1:0] n_items,\n    output logic y"
    body = "  assign y = n_items[0];"
    good = sv(tmp_path, "lat_ok", "n [static]: n_items; y [level]: y", ports,
              latency="2*DEPTH + n_items cycles; then one per cycle", params="DEPTH", body=body)
    assert lint.lint_files([good], run_tools=False).ok
    bad = sv(tmp_path, "lat_bad", "n [static]: n_items; y [level]: y", ports,
             latency="2*DEPTH + WIDTH cycles", params="DEPTH", body=body)
    msgs = s2(lint.lint_files([bad], run_tools=False))
    assert msgs and "uses WIDTH, not a parameter" in msgs[0]
    # In a legacy header (free-form Interfaces:) the same finding is a note, not a violation.
    old = sv(tmp_path, "lat_old", "n_items (static); y", ports, latency="2*DEPTH + WIDTH cycles",
             params="DEPTH", body=body)
    report = lint.lint_files([old], run_tools=False)
    assert report.ok and any("uses WIDTH" in n and "free-form" in n for n in report.notes)


def test_hls_stage_grammar_checks_parameters(tmp_path):
    good = (FIX / "good_hls" / "sparsify_core.h").read_text()
    head = good.split("// Interfaces:")[0]
    tail = good.split("// Parameters:")[1]
    hls = tmp_path / "hls"
    hls.mkdir()
    for f in ("directives.tcl", "sparsify_hls.cpp", "sparsify_hls.h"):
        (hls / f).write_text((FIX / "good_hls" / f).read_text())
    (hls / "sparsify_core.h").write_text(
        head + "// Interfaces: data [memory]: x, y; nothing [level]: no_such_arg\n"
        "// Parameters:" + tail)
    msgs = [v.message for v in lint.lint_files([hls], run_tools=False).unwaived
            if v.rule == "H2"]
    assert any("`no_such_arg`, which is not a port" in m for m in msgs), msgs
    assert any("does not name port(s)" in m for m in msgs), msgs


# -- the per-file readers -----------------------------------------------------------------------


def test_lint_headers_interfaces_and_latency_on_a_file():
    ram = PKG / "harness" / "lib" / "rtl" / "asp_ram_sdp.sv"
    groups = lint.headers.interfaces(ram)
    assert groups == lint.interfaces(ram)
    assert [(g["label"], g["kind"], g["ports"]) for g in groups] == [
        ("write port", "memory", ["wr_en", "wr_addr", "wr_data"]),
        ("read port", "memory", ["rd_addr", "rd_data"])]
    assert lint.headers.latency(ram, {}) == 1
    core = PKG / "harness" / "replay" / "rtl" / "replay_core.sv"
    point = {"cfg_rows": 4, "cfg_chunks": 8, "RP_PIPE_FIXED": 3, "RP_CELL_LATENCY": 2}
    assert lint.headers.latency(core, point) == 4 * 8 + 3 + 2 + 1
    with pytest.raises(LatencyError):
        lint.headers.latency(core, {})
    json.dumps(groups)


def test_free_form_file_gives_none(tmp_path):
    path = sv(tmp_path, "ofifo", "push_* (in); pop_* (out); count", FIFO_PORTS, body=FIFO_BODY,
              latency="as its children")
    assert lint.headers.interfaces(path) is None
    assert lint.headers.latency(path, {}) is None


# -- the package's own headers ------------------------------------------------------------------


HARNESS_RTL = [PKG / "harness" / d / "rtl" for d in ("lib", "cells", "memory_path", "stream",
                                                      "replay")]


# The package's own RTL is not bound to hardware-style v1.3 yet (a later round
# binds the shell and the library); its v1.3 findings are pinned, so a new finding
# fails and a fixed one is noticed: (file, line, rule).
HARNESS_V13_PENDING = {
    ("mp_csr.sv", 166, "S9"),
    ("mp_dup.sv", 119, "S7"), ("mp_dup.sv", 123, "S7"),
    ("mp_index_gather.sv", 127, "S7"), ("mp_index_gather.sv", 147, "S7"),
    ("mp_passthrough.sv", 118, "S7"), ("mp_passthrough.sv", 122, "S7"),
    ("mp_zip2.sv", 146, "S7"), ("mp_zip2.sv", 155, "S7"),
}


@needs_verilator
def test_package_rtl_headers_use_the_grammar_and_lint_clean():
    report = lint.lint_files(HARNESS_RTL, run_tools=False)
    got = {(Path(v.file).name, v.line, v.rule) for v in report.unwaived}
    assert got == HARNESS_V13_PENDING, [v.format() for v in report.unwaived]
    heads = report.headers
    free = sorted(n for n, h in heads.items() if h["interface_groups"] is None)
    # Converted when 0.5 landed; files added later may still be 0.4 (a deprecation note).
    # Left in 0.4 form on purpose: asp_fifo (hwdoc's diagram pins its prose-derived
    # labels), st_mp_feed and replay_reduce (headers under change on other branches).
    converted = {"asp_ram_sdp", "asp_width", "mul_exact", "mul_exact_p2", "add_exact",
                 "mp_control", "mp_csr", "mp_datapath", "mp_drain", "mp_unit_select",
                 "mp_zip2", "mp_counters", "mp_index_prefetch", "st_passthrough", "st_rle",
                 "st_wrap", "st_counters", "st_checksum", "replay_core", "replay_ctrl",
                 "replay_datapath", "replay_lanes"}
    assert not converted & set(free), sorted(converted & set(free))


@needs_verilator
def test_generated_kernel_top_names_its_real_ports(tmp_path):
    top = tmp_path / "mp_krnl.sv"
    top.write_text(kernel.generate_top("mp_krnl", ["mp_passthrough"], mp_config.params()))
    report = lint.lint_files([top], run_tools=False)
    assert not s2(report), s2(report)
    groups = lint.headers.interfaces(top)
    named = {p for g in groups for p in g["ports"]}
    assert "m_axi_gmem_arvalid" in named and "s_axi_control_rresp" in named
    assert not {g["label"] for g in groups if not g["ports"]}


def test_an_indented_word_colon_line_is_the_tags_text_not_a_new_tag():
    import importlib

    headers = importlib.import_module("agentsparse.lint.headers")  # lint.headers is a function

    raw = ["Module:     m",
           "Function:   The online softmax between the key side and the value side.",
           "            Key side: every logit is written to a buffer and its maximum kept.",
           "            Value side: every token gets its weight.",
           "Golden:     model/m.py::f",
           "See also:   the walkthrough",  # an unknown tag at the tags' column ends one
           "            more text",
           "Latency:    1 cycle"]
    hdr = headers.parse([(k + 1, " " + t) for k, t in enumerate(raw)])
    fn = " ".join(hdr.tags["Function"])
    assert "Key side: every logit" in fn and "Value side: every token" in fn
    assert len(fn.split()) == 31
    assert hdr.tags["Golden"] == ["model/m.py::f"]  # "See also:" ended it
    # the package's own replay datapath says "Behaviour: ..." inside its Function text
    rtl = PKG / "harness" / "replay" / "rtl" / "replay_datapath.sv"
    hdr, _ = headers._file_header(rtl)
    assert "Behaviour: model/replay.py::lane_products" in " ".join(hdr.tags["Function"])
