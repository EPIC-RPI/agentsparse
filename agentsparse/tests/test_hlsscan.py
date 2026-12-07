"""``asp lint --hls-build``: the two co-simulation-only hang classes of HLS dataflow
tasks, read from a build's reports (``agentsparse.lint.hlsscan``), on text fixtures:
``tests/data/hlsscan/work`` in the layout of a TAPA work directory (a task's outer loop
pipelined in stall style, a frame loop of the same shape inside its task's loop, a task
whose schedule reads an answer before sending the request, one whose request goes out
through a sub-call), ``tests/data/hlsscan/solution/sol`` in that of a Vitis HLS solution
(its schedule reports in ``.autopilot/db``).

2026-11-28: three loops over commands and two request/answer tasks of a decode kernel hung
in RTL co-simulation after software simulation, C simulation and the stall harness had
passed. On that kernel's TAPA builds the scan reports the three loops and the
request/answer task before their fixes and nothing after, and the same task in the plain
Vitis HLS solution of the task; the fixtures reproduce each shape in small."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from agentsparse.lint import hlsscan

DATA = Path(__file__).parent / "data" / "hlsscan"
WORK, SOL = DATA / "work", DATA / "solution" / "sol"


def _found(path, waivers=None):
    return [(f.rule, f.module, f.where) for f in hlsscan.scan(path, waivers).findings]


def test_the_scan_finds_each_class_and_nothing_else():
    assert _found(WORK) == [("HS1", "Demux", "dmx_loop"),
                            ("HS2a", "Ask", "state 2: read rsp; state 4: write req"),
                            ("HS2b", "Ask", "state 4: write req, read ack"),
                            ("HS2a", "Tok", "state 1: read late; state 2: write tok")]
    # not reported: Framer's frame loop (inside its task's loop, it drains at its frame's
    # end); in Ask the forward in state 3 (the write is of the word that state reads, and
    # the read comes first in the source) and the done write on another branch; in Tok
    # the read of ack (its predicate excludes the sub-call's, taken from the call's first
    # cycle) and the call to a pipelined loop (a region of its own)


def test_a_vitis_hls_solution_is_read_from_its_autopilot_db(tmp_path):
    res = hlsscan.scan(SOL)
    assert res.kind == "solution" and res.schedules == 1
    assert [(f.rule, f.module) for f in res.findings] == [("HS2a", "Ask"), ("HS2b", "Ask")]
    assert hlsscan.scan(SOL / "syn").schedules == 1  # its syn/ directory names it too
    bare = tmp_path / "sol"
    shutil.copytree(SOL, bare)
    shutil.rmtree(bare / ".autopilot")
    with pytest.raises(ValueError, match="no schedule report.*refuses"):
        hlsscan.scan(bare)  # a scan that could not look must not report nothing


def test_the_names_and_the_copy_filter():
    assert hlsscan.short_name("build_job_tapa_stream_ap_uint_513_tapa_stream_ap_uint_257_s") \
        == "build_job"
    assert hlsscan.short_name("build_job_stream_stream_ap_uint_0_Pipeline_1") \
        == "build_job_Pipeline_1"
    assert hlsscan.short_name("SrcCmdLock") == "SrcCmdLock"
    assert hlsscan._copy("x", "x_c") and hlsscan._copy("x", "x_c12")
    assert not hlsscan._copy("kv", "kv_cmd") and not hlsscan._copy("req", "req_cnt")


def test_exclusive_predicates_are_not_a_pair_and_nothing_is_evaluated():
    assert hlsscan.satisfiable("(a & !b)", "(b)") is False
    assert hlsscan.satisfiable("(x == 1)", "(x == 2)") is False
    assert hlsscan.satisfiable("(x != 1)", "(x == 2)") is True
    assert hlsscan.satisfiable("true", "(a | b)") is True
    assert hlsscan.satisfiable("false") is False
    # text that is not a predicate is not run: assumed satisfiable
    assert hlsscan.satisfiable("().__class__.__bases__", "a") is True
    assert hlsscan.satisfiable("__import__('os').system('false')") is True


def test_waivers_need_a_module_and_a_reason_match_exactly_and_report_unused(tmp_path):
    w = tmp_path / "w.toml"
    w.write_text('[[waiver]]\nrule = "HS2b"\nmodule = "Ask"\nwhere = "read ack"\n'
                 'reason = "ack answers an earlier token, not this request"\n'
                 '[[waiver]]\nrule = "HS1"\nmodule = "Dem"\nreason = "a prefix: no match"\n')
    res = hlsscan.scan(WORK, hlsscan.load_waivers(w))
    assert [f.rule for f in res.findings if f.waived] == ["HS2b"]
    assert [u["module"] for u in res.unused_waivers] == ["Dem"]
    for bad in ('rule = "HS2b"\nmodule = "Ask"\n', 'rule = "HS2b"\nreason = "r"\n',
                'rule = "HS9"\nmodule = "Ask"\nreason = "r"\n'):
        w.write_text("[[waiver]]\n" + bad)
        with pytest.raises(ValueError, match="module and a reason"):
            hlsscan.load_waivers(w)


def test_the_command_exits_on_open_findings(tmp_path, capsys):
    from agentsparse import cli

    assert cli.main(["lint", "--hls-build", str(WORK)]) == 1
    out = capsys.readouterr().out
    assert "HS1 Demux: dmx_loop" in out and "pipeline off" in out
    assert "read 3 RTL modules (2 pipelined loops), 2 schedule reports" in out
    w = tmp_path / "w.toml"
    w.write_text("".join(f'[[waiver]]\nrule = "{r}"\nmodule = "{m}"\nreason = "known"\n'
                         for r, m in (("HS1", "Demux"), ("HS2a", "Ask"), ("HS2b", "Ask"),
                                      ("HS2a", "Tok"))))
    assert cli.main(["lint", "--hls-build", str(WORK), "--waivers", str(w), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] and all(f["waived"] for f in rep["findings"]) and rep["schedules"] == 2
    assert cli.main(["lint", "--hls-build", str(tmp_path)]) == 2  # not a build
    assert cli.main(["lint", "--waivers", str(w)]) == 2  # waivers without a build
