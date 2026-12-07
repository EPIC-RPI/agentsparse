"""`asp export rtl|cmodel`: a unit's RTL closure for a third-party packer and
its C++ model for a foreign simulator, on the library cells, the framework units and the
lint fixture study (the case study op_spa was checked on a scratch clone at
`linked-opspa4`: docs/export.md)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

from agentsparse import cli, export
from agentsparse.export import cmodel
from agentsparse.hwtools.site import tool_path

GOOD = Path(__file__).parent / "fixtures" / "lint" / "good_study"
needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not installed")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@needs_verilator
def test_a_library_cell_exports_with_ports_and_hashes(tmp_path):
    out = tmp_path / "fifo"
    m = export.export_rtl("asp_fifo", out)
    assert m["kind"] == "library cell" and m["top"] == "asp_fifo" and m["complete"]
    assert m["compile_order"] == ["rtl/asp_fifo.sv"]
    assert (out / "files.txt").read_text().split() == m["compile_order"]
    for f in m["files"]:
        assert _sha(out / f["path"]) == f["sha256"]
        assert f["origin"] == "agentsparse" and f["licence"] == "Apache-2.0"
    ports = {p["name"]: p for p in json.loads((out / "ports.json").read_text())["ports"]}
    assert ports["push_data"]["width"] == 32 and ports["push_data"]["direction"] == "input"
    streams = json.loads((out / "ports.json").read_text())["streams"]
    assert {(s["valid"], s["direction"]) for s in streams} >= {("push_valid", "in"),
                                                              ("pop_valid", "out")}
    assert m["check"]["ok"], m["check"]


@needs_verilator
def test_a_vendored_cell_carries_its_licence_and_header_path(tmp_path):
    out = tmp_path / "sf"
    m = export.export_rtl("stream_fifo", out)
    # fifo_v3 (instantiated) before stream_fifo (the top), header at its include path
    assert m["compile_order"] == ["rtl/fifo_v3.sv", "rtl/stream_fifo.sv"]
    assert (out / "include" / "common_cells" / "assertions.svh").is_file()
    assert (out / "filelist.f").read_text().splitlines()[0] == "+incdir+include"
    vend = [f for f in m["files"] if f["origin"] == "vendored"]
    assert vend and all(f["licence"] == "SHL-0.51" and f["repository"] == "common_cells"
                        and f["commit"] for f in vend)
    assert (out / "LICENSES" / "common_cells.LICENSE").is_file()
    assert m["licences"] == {"common_cells": "LICENSES/common_cells.LICENSE"}
    assert m["check"]["ok"], m["check"]


@needs_verilator
def test_inline_leaves_no_include_path(tmp_path):
    out = tmp_path / "inl"
    m = export.export_rtl("stream_fifo", out, inline_includes=True)
    assert not (out / "include").exists() and m["include_dirs"] == []
    text = (out / "rtl" / "fifo_v3.sv").read_text()
    assert '`include "common_cells/assertions.svh" inlined by asp export rtl' in text
    src = next(f for f in m["files"] if f["path"] == "rtl/fifo_v3.sv")
    assert src["source_sha256"] != src["sha256"] == _sha(out / "rtl" / "fifo_v3.sv")
    assert any(f.get("inlined") for f in m["files"])
    assert m["check"]["ok"], m["check"]


@needs_verilator
def test_a_framework_unit_brings_its_library_cells_and_generated_headers(tmp_path):
    m = export.export_rtl("op_dense_small", tmp_path / "ds")
    assert m["kind"] == "framework unit"
    order = m["compile_order"]
    assert order[-1] == "rtl/op_dense_small.sv"
    assert order.index("rtl/asp_mac_lanes.sv") < order.index("rtl/op_ds_mac.sv")
    gen = {f["path"] for f in m["files"] if f["role"] == "generated header"}
    assert {"include/mp_params.svh", "include/op_params.svh"} <= gen
    assert m["check"]["ok"], m["check"]


def _good_copy(tmp_path: Path) -> Path:
    """The lint fixture study with its params.svh rendered from its config.py (the fixture
    keeps an older header text, which lint does not mind and an export refuses)."""
    from agentsparse.flow import params as fp

    root = tmp_path / "good"
    shutil.copytree(GOOD, root)
    (root / fp.HEADER["rtl"]).write_text(fp.render("rtl", fp.base(root)))
    return root


@needs_verilator
def test_a_study_module_and_its_data_read(tmp_path):
    m = export.export_rtl("sparsify_top", tmp_path / "st", root=_good_copy(tmp_path))
    assert m["kind"] == "study module" and m["compile_order"][-1] == "rtl/sparsify_top.sv"
    assert {f["origin"] for f in m["files"]} == {"study"}
    assert m["params"] == {"DATA_W": 16, "COUNT_W": 32}  # read from the packaged header
    rom = export.export_rtl("fx_recip", tmp_path / "rom")
    assert [d["path"] for d in rom["data_reads"]] == ["data/recip_rom.hex"]
    assert (tmp_path / "rom" / "data" / "recip_rom.hex").is_file()
    assert rom["licences"] == {"fable5_llm": "LICENSES/fable5_llm.LICENSE"}


def test_unknown_units_and_foreign_directories_are_refused(tmp_path, capsys):
    with pytest.raises(export.ExportUsage, match="unknown unit"):
        export.resolve("no_such_unit")
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "mine.txt").write_text("keep\n")
    assert cli.main(["export", "rtl", "asp_fifo", "--out", str(tmp_path / "busy")]) == 2
    assert "holds no earlier export" in capsys.readouterr().err
    assert (tmp_path / "busy" / "mine.txt").is_file()


@needs_verilator
def test_an_export_is_written_again_in_place(tmp_path, capsys):
    out = tmp_path / "again"
    assert cli.main(["export", "rtl", "asp_fifo", "--out", str(out)]) == 0
    capsys.readouterr()
    assert cli.main(["export", "rtl", "stream_fifo", "--out", str(out), "--json"]) == 0
    m = json.loads(capsys.readouterr().out)
    assert m == json.loads((out / "manifest.json").read_text())
    assert m["top"] == "stream_fifo" and not (out / "rtl" / "asp_fifo.sv").exists()


def test_the_port_table_binds_names_clock_and_reset():
    ports = [{"name": "ap_clk", "direction": "input", "width": 1},
             {"name": "ap_rst", "direction": "input", "width": 1},
             {"name": "d", "direction": "input", "width": 300},
             {"name": "q", "direction": "output", "width": 9}]
    text, clock, reset, level = cmodel.ports_header("x", ports)
    assert (clock, reset, level) == ("ap_clk", "ap_rst", 1)
    assert 'asp::port("d", asp::In, 300, t.d)' in text and "using Top = Vx;" in text
    with pytest.raises(export.ExportError, match="unknown width"):
        cmodel.ports_header("x", [{"name": "s", "direction": "input", "width": None}])


@needs_verilator
@pytest.mark.sim
@pytest.mark.parametrize("unit", ["op_dense_small", "op_passthrough"])
def test_cmodel_runs_one_golden_frame(tmp_path, unit):
    """The built model runs one golden call of two frames (one frame left a unit's
    frames-in-flight path out) through the operator-slot example harness (stream
    in, resident reads served by asp::MemoryPort, stream out) equal to the golden model's
    output; an expected.bin one byte off is reported as different, exit 1 (a planted mutant)."""
    out = tmp_path / unit
    m = export.export_cmodel(unit, out, example=True, jobs=4)
    cm = m["cmodel"]
    assert cm["build"]["ok"], cm["build"].get("error")
    run = cm["example_run"]
    assert run["equal"], run
    assert run["out_bytes"] == run["expected_bytes"]
    if unit == "op_dense_small":
        assert run["requests"] > 0  # the weights came through the memory port
    assert any(x.endswith(f"V{m['top']}__ALL.a") for x in cm["build"]["link"])
    assert json.loads((out / "manifest.json").read_text())["cmodel"]["example_run"]["equal"]
    assert run["frames"] == 2 and "cfg_frames 2" in (out / "example" / "call.txt").read_text()
    exp = out / "example" / "expected.bin"
    data = bytearray(exp.read_bytes())
    data[5] ^= 0x01
    exp.write_bytes(bytes(data))
    bad = cmodel.run_example(out, m["top"], out / "example")
    assert not bad["equal"] and bad["exit"] == 1, bad
    assert f"differs from expected.bin at byte 5 of {len(data)}" in bad["output"]


def test_a_cmodel_whose_example_differs_exits_1(monkeypatch, capsys):
    """cmd_cmodel's verdict: an example run that is not equal is exit 1, a skipped one 0."""
    def fake(name, out, **kw):
        return {"top": "u", "kind": "operator unit", "cmodel": {
            "class": "c", "clock": "clk", "reset": "rst_n", "example_kind": "operator call",
            "build": {"ok": True, "seconds": 1, "link": []},
            "example_run": {"ok": False, "exit": 1, "equal": False,
                            "output": "differs from expected.bin at byte 5 of 64"}}}

    monkeypatch.setattr(cmodel, "export_cmodel", fake)
    assert cli.main(["export", "cmodel", "u", "--out", "x", "--run-example"]) == 1
    assert "differs from expected.bin" in capsys.readouterr().out


@needs_verilator
@pytest.mark.sim
def test_cmodel_of_a_cell_builds_the_plain_example(tmp_path):
    m = export.export_cmodel("asp_fifo", tmp_path / "f", example=True, jobs=4)
    cm = m["cmodel"]
    assert cm["build"]["ok"] and cm["example_kind"] == "reset and step"
    assert cm["example_run"]["skipped"].startswith("not an operator unit")
    assert (cm["clock"], cm["reset"], cm["reset_active"]) == ("clk", "rst_n", 0)


def test_cmodel_uses_only_public_names_of_the_harness():
    """export.cmodel draws a unit's golden frame through the operator harness's public
    ``call_of`` (it imported the private ``_call_of``, as a KV-writer study found)."""
    import ast

    from agentsparse.export import cmodel
    from agentsparse.harness.operator import cli

    tree = ast.parse(Path(cmodel.__file__).read_text())
    private = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
               for a in n.names if n.module and n.module.startswith("agentsparse")
               and a.name.startswith("_")]
    assert private == [] and callable(cli.call_of)


# ── `--wrap tapa`, the unit as a TAPA task's custom RTL ─────────────

def _slot_ports() -> list[dict]:
    """The operator slot's ports as ports.json lists them (op_passthrough's)."""
    rows = [("clk", "input", 1), ("rst_n", "input", 1), ("start", "input", 1),
            ("done", "output", 1), ("cfg_user", "input", 32), ("cfg_frames", "input", 32),
            ("cfg_opnd_base", "input", 256), ("cfg_opnd_bytes", "input", 128),
            ("in_valid", "input", 1), ("in_ready", "output", 1), ("in_data", "input", 256),
            ("in_last", "input", 1), ("req_valid", "output", 1), ("req_ready", "input", 1),
            ("req_addr", "output", 64), ("req_beats", "output", 5), ("req_tag", "output", 2),
            ("rsp_valid", "input", 1), ("rsp_ready", "output", 1), ("rsp_data", "input", 256),
            ("rsp_tag", "input", 2), ("rsp_last", "input", 1), ("out_valid", "output", 1),
            ("out_ready", "input", 1), ("out_data", "output", 256), ("out_last", "output", 1)]
    return [{"name": n, "direction": d, "width": w} for n, d, w in rows]


def test_the_tapa_plan_lays_out_the_words_of_the_design_note():
    from agentsparse.export import tapa

    p = tapa.plan(_slot_ports(), "op_x", task="attn_task", names={"in": "frames"})
    f = {x["label"]: x for x in p["fifos"]}
    assert (f["in"]["fifo"], f["in"]["kind"], f["in"]["width"]) == ("frames", "istream", 257)
    assert [(x["field"], x["lo"], x["width"]) for x in f["req"]["fields"]] == [
        ("addr", 0, 64), ("beats", 64, 5), ("tag", 69, 2)]
    assert f["req"]["eoc"] == 71 and f["req"]["width"] == 72  # 72 bits at 64/5/2
    assert [(x["field"], x["lo"]) for x in f["rsp"]["fields"]] == [
        ("data", 0), ("tag", 256), ("last", 258)]  # 259 bits at 256/2
    names = [s["name"] for s in p["scalars"]]
    assert names[:2] == ["cfg_opnd_base_0", "cfg_opnd_base_1"] and "cfg_frames" in names
    ports = {q["name"]: q for q in tapa.wrapper_ports(p)}
    assert ports["frames_s_dout"]["width"] == 258  # TAPA's end-of-transfer bit on top
    assert ports["req_s_din"]["width"] == 73 and ports["out_peek"]["direction"] == "input"
    hdr = tapa.words_header(p)
    assert "constexpr int REQ_EOC_LO = 71;" in hdr
    assert "tapa::ostream<ap_uint<72>>& req" in hdr


def test_a_unit_without_a_call_or_with_a_loose_input_is_refused():
    from agentsparse.export import tapa
    from agentsparse.export.rtl import ExportUsage

    ports = [p for p in _slot_ports() if p["name"] != "start"]
    with pytest.raises(ExportUsage, match="no input 'start'"):
        tapa.plan(ports, "op_x")
    ports = _slot_ports() + [{"name": "dbg_sel", "direction": "input", "width": 3}]
    with pytest.raises(ExportUsage, match="cannot drive: \\['dbg_sel'\\]"):
        tapa.plan(ports, "op_x")
    with pytest.raises(ExportUsage, match="--stream names \\['nope'\\]"):
        tapa.plan(_slot_ports(), "op_x", names={"nope": "x"})


@needs_verilator
def test_the_wrapper_elaborates_with_the_unit(tmp_path, capsys):
    out = tmp_path / "pt"
    assert cli.main(["export", "rtl", "op_passthrough", "--out", str(out), "--wrap", "tapa",
                     "--task", "pt_task", "--stream", "in=frames"]) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["check"]["ok"] and "--top-module pt_task" in m["check"]["command"]
    # 2026-11-27: the task's module is a Verilog-2001 shell named <task>.v (TAPA's pack
    # replaces its template by that name and checks .v ports only) around the core
    assert m["compile_order"][-2:] == ["rtl/pt_task_core.sv", "rtl/pt_task.v"]
    text = (out / "rtl" / "pt_task_core.sv").read_text()
    assert "frames_s_dout" in text and "op_passthrough u_unit" in text
    shell = (out / "rtl" / "pt_task.v").read_text()
    assert "module pt_task (" in shell and "input [257:0] frames_s_dout;" in shell
    assert "logic" not in shell and "pt_task_core u_core (" in shell
    assert (out / "tapa" / "pt_task_words.h").is_file()
    assert "wrapped: pt_task (tapa)" in capsys.readouterr().out


@needs_verilator
@pytest.mark.sim
def test_the_wrapped_unit_runs_a_golden_frame_through_fifo_models(tmp_path):
    """op_dense_small reads its weights through the req/rsp FIFOs and a memory task model
    (random latency, random full and empty spells, FIFO protocol checked), the end-of-call
    word last; the output equals the golden model's."""
    out = tmp_path / "ds"
    m = export.export_cmodel("op_dense_small", out, example=True, jobs=4, wrap="tapa")
    cm = m["cmodel"]
    assert cm["build"]["ok"], cm["build"].get("error")
    assert cm["top"] == "op_dense_small_tapa"
    run = cm["example_run"]
    assert run["equal"], run
    assert run["requests"] > 0 and "end-of-call word last" in run["output"]
    assert run["frames"] == 2  # a call of more than one frame


@needs_verilator
@pytest.mark.sim
def test_the_wrapper_keeps_its_contract_over_calls_full_fifos_and_a_closing_producer(
        tmp_path):
    """Four calls back to back (0 to 3 idle cycles between them, the next
    call's words queued meanwhile), req held full when a call's end-of-call word is due
    (mutants T2: written into the full FIFO; T5: FIN left without it), the scalars changed
    once a call is accepted (T6), and a producer that closes its stream after each call:
    TAPA's end-of-transfer token is dropped, never a data beat of the next call (the
    review's 64 bytes for 32). The expected output is the golden's, once per call."""
    out = tmp_path / "ds"
    m = export.export_cmodel("op_dense_small", out, example=True, jobs=4, wrap="tapa")
    cm = m["cmodel"]
    assert cm["build"]["ok"], cm["build"].get("error")
    one = cm["example_run"]["expected_bytes"]
    dest = out / "example"
    base = (dest / "call.txt").read_text()
    for seed in (1, 2, 3):
        (dest / "call.txt").write_text(base + f"calls 4\neot 1\nseed {seed}\n"
                                       "max_cycles 200000\n")
        run = cmodel.run_example(out, cm["top"], dest)
        assert run["equal"] and run["exit"] == 0, run
        assert run["out_bytes"] == 4 * one and "in 4 calls" in run["output"], run
    text = (out / "rtl" / f"{cm['top']}_core.sv").read_text()
    assert "is read and dropped while the task runs" in text  # the contract, in the wrapper


# ── what an export vouches for: the checks a regression holds its run to ──

UNIT_RTL = """\
// u_x: a unit of the export tests (an output of D bits, a byte from the study's table).
`include "params.svh"
`include "tbl.svh"
module u_x (input logic clk, output logic [`D-1:0] q, output logic [7:0] t);
  assign q = '0;
  assign t = `TBL;
endmodule
"""
UNIT_DESC = '''\
import numpy as np
SIGNATURE = {"unit": "u_x", "golden": "u_x:golden",
             "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                           "shape": ["frames", "D"], "layout": "row"}],
             "out": {"name": "y", "role": "out", "dtype": "int8", "shape": ["frames", "D"],
                     "layout": "row"}}
def cfg_user(p):
    return p["B"]
def golden(x, **p):
    return x
'''
UNIT_CONFIG = '''\
PARAMS = {"D": 8, "T": 3, "B": 4, "DB": 1}
PER_CALL = ("B",)

def derive(p):
    return {"DB": p["D"] // 8}

from agentsparse.flow.params import finalize

finalize(globals())
'''
TBL = ("// GENERATED by model/gen_tbl.py from model/config.py (T). Do not edit by hand.\n"
       "`ifndef TBL_SVH\n`define TBL_SVH\n`define TBL 8'd3\n`endif\n")


GEN_DEPENDS = '[gen]\ndepends = { "tbl.svh" = ["T"] }\n'


def _unit_study(tmp_path: Path, toml_extra: str = "", git: bool = False,
                gen: str = GEN_DEPENDS) -> Path:
    """A study with one operator unit u_x: model/config.py (D, T, B per call, DB derived),
    its rendered params.svh, and tbl.svh, a header the study's own script generates from
    T (the case study's exp_rom.svh from EXP_F), declared so in study.toml (``gen``)."""
    from agentsparse.flow import params as fp

    root = tmp_path / "s"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "hw" / "rtl" / "u_x.sv").write_text(UNIT_RTL)
    (root / "hw" / "rtl" / "gen" / "tbl.svh").write_text(TBL)
    (root / "model" / "u_x.py").write_text(UNIT_DESC)
    (root / "model" / "config.py").write_text(UNIT_CONFIG)
    (root / "study.toml").write_text(textwrap.dedent('''
        [study]
        name = "s"
        top = "u_x"
        ''') + toml_extra + textwrap.dedent('''
        [harness]
        name = "operator"
        baseline = "op_passthrough"
        ''') + gen)
    (root / fp.HEADER["rtl"]).write_text(fp.render("rtl", fp.base(root)))
    if git:
        # as a study from the template has it: an import of model/config.py may write bytecode
        (root / ".gitignore").write_text("__pycache__/\n")
        for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c",
                                                    "user.email=t@t", "commit", "-qm", "s"]):
            subprocess.run(["git", *cmd], cwd=root, check=True, capture_output=True)
    return root


@needs_verilator
def test_an_export_refuses_a_stale_committed_header(tmp_path, capsys):
    """config.py changed, params.svh not regenerated: asp regress refuses the study
    (flow.params.mirror_check); the export did too little and packaged the old D."""
    root = _unit_study(tmp_path)
    (root / "model" / "config.py").write_text(UNIT_CONFIG.replace('"D": 8', '"D": 16'))
    assert cli.main(["export", "rtl", f"{root}::u_x", "--out", str(tmp_path / "o")]) == 1
    assert "params.svh is stale against model/config.py" in capsys.readouterr().err
    assert not (tmp_path / "o" / "include").exists()  # nothing packaged


@needs_verilator
def test_an_export_off_the_framework_pin_is_refused_or_marked(tmp_path, capsys):
    root = _unit_study(tmp_path, 'framework = "deadbee"\n')
    assert cli.main(["export", "rtl", f"{root}::u_x", "--out", str(tmp_path / "o")]) == 1
    assert "framework = 'deadbee' pins" in capsys.readouterr().err
    root = _unit_study(tmp_path / "w", 'framework = "deadbee"\nframework_pin = "warn"\n')
    m = export.export_rtl(f"{root}::u_x", tmp_path / "o2")
    assert m["framework_pin"] == "deadbee" and m["framework_off_pin"]
    m = export.export_rtl(f"{_unit_study(tmp_path / 'n')}::u_x", tmp_path / "o3")
    assert m["framework_pin"] is None and "framework_off_pin" not in m


@needs_verilator
def test_set_reaches_the_packaged_header_and_the_manifest_reads_it_back(tmp_path):
    """The headers are rendered at --set (a mutant that skipped it packaged D 8 while the
    manifest said D 16). The expected values are the request and config.py's derive (DB = D / 8)."""
    root = _unit_study(tmp_path)
    m = export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"D": 16, "B": 2})
    text = (tmp_path / "o" / "include" / "params.svh").read_text()
    assert "`define D 16\n" in text and "`define DB 2\n" in text
    assert m["params"]["D"] == 16 and m["params"]["DB"] == 2 and m["params"]["T"] == 3
    assert m["requested"] == {"D": 16, "B": 2} and m["per_call"] == {"B": 2}
    ports = {p["name"]: p for p in json.loads((tmp_path / "o" / "ports.json").read_text())[
        "ports"]}
    assert ports["q"]["width"] == 16  # what Verilator elaborated from the packaged header
    gen = {g["from"]: g["checked"] for g in m["generated"]}
    assert "none changed at this point" in gen["hw/rtl/gen/tbl.svh"]


@needs_verilator
def test_a_requested_parameter_the_packaged_header_does_not_hold_is_an_error(
        tmp_path, monkeypatch):
    """The defect class of deploy build --set D=64: a unit whose header rendering stops
    applying the request. The export reads the header back and refuses."""
    from agentsparse.harness.operator import units

    root = _unit_study(tmp_path)
    real = units.from_study

    def broken(r, name):
        u = real(r, name)
        u.headers = lambda build_dir, up: [Path(r) / "hw" / "rtl" / "gen"]  # the defaults
        return u

    monkeypatch.setattr(units, "from_study", broken)
    with pytest.raises(export.ExportError, match="reads the committed hw/rtl/gen/params.svh "
                       r"\(the defaults\), not one rendered at \{'D': 16\}"):
        export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"D": 16})


def test_the_packaged_parameters_are_read_from_the_header(tmp_path):
    """vouch.packaged_params alone (no study): the request against the `define lines."""
    from types import SimpleNamespace

    from agentsparse.export import vouch

    h = tmp_path / "params.svh"
    h.write_text("`ifndef PARAMS_SVH\n`define PARAMS_SVH\n`define D 128\n`define NAME \"x\"\n"
                 "`endif\n")
    unit = SimpleNamespace(per_call=("K",))
    got = vouch.packaged_params([h], unit, {"D": 128, "K": 5}, None)
    assert got == {"params": {"D": 128, "NAME": "x"}, "requested": {"D": 128, "K": 5},
                   "per_call": {"K": 5}}
    with pytest.raises(export.ExportError, match="D requested 64, params.svh holds 128"):
        vouch.packaged_params([h], unit, {"D": 64}, None)
    with pytest.raises(export.ExportError, match="Q requested 1, params.svh holds no Q"):
        vouch.packaged_params([h], unit, {"Q": 1}, None)
    with pytest.raises(export.ExportError, match="includes no params.svh"):
        vouch.packaged_params([], unit, {"D": 64}, None)
    assert vouch.packaged_params([], unit, {"K": 1}, None)["params"] == {}  # per call only


@needs_verilator
def test_a_framework_unit_at_a_build_parameter(tmp_path):
    """topk_matvec (a unit package with its own config.py): N_IN is a build key; the
    packaged params.svh holds it and the widths its derive gives (IDX_W = bits(N_IN-1))."""
    m = export.export_rtl("topk_matvec", tmp_path / "t", params={"N_IN": 1024})
    text = (tmp_path / "t" / "include" / "params.svh").read_text()
    assert "`define N_IN 1024\n" in text and m["params"]["N_IN"] == 1024
    assert m["params"]["IDX_W"] == (1024 - 1).bit_length()
    assert m["check"]["ok"], m["check"]


@needs_verilator
def test_a_study_generated_header_is_refused_at_a_point_that_changes_it(tmp_path, capsys):
    """--set EXP_F=7 packaged an exp_rom.svh generated at EXP_F 6. asp cannot
    render a header the study's own script writes. Declared in study.toml as made of T,
    it refuses a point that changes T and allows one that changes only D; undeclared, it
    refuses every point but the base one (the rule shared with asp deploy build)."""
    root = _unit_study(tmp_path)
    assert cli.main(["export", "rtl", f"{root}::u_x", "--out", str(tmp_path / "o"),
                     "--set", "T=4"]) == 1
    err = capsys.readouterr().err
    assert "hw/rtl/gen/tbl.svh depends on T, which this point changes" in err
    assert export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"D": 16})["check"]["ok"]
    bare = _unit_study(tmp_path / "bare", gen="")
    with pytest.raises(export.ExportError, match="hw/rtl/gen/tbl.svh is generated by the "
                       "study, not rendered by asp at this point.*declare the parameters"):
        export.export_rtl(f"{bare}::u_x", tmp_path / "o", params={"D": 16})
    m = export.export_rtl(f"{bare}::u_x", tmp_path / "o")  # the base point
    assert any(g["from"] == "hw/rtl/gen/tbl.svh" for g in m["generated"])


@needs_verilator
def test_the_manifest_states_a_dirty_tree_untracked_sources_included(tmp_path):
    root = _unit_study(tmp_path, git=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                          text=True).stdout.strip()
    m = export.export_rtl(f"{root}::u_x", tmp_path / "o")
    assert m["study_commit"] == head and m["study_dirty"] is False
    (root / "hw" / "rtl" / "leaf.sv").write_text("module leaf; endmodule\n")  # untracked
    m = export.export_rtl(f"{root}::u_x", tmp_path / "o")
    assert m["study_commit"] == f"{head}-dirty" and m["study_dirty"] is True
    assert m["study_changed"] == ["hw/rtl/leaf.sv"]


@needs_verilator
def test_a_slot_header_off_the_framework_in_a_used_macro_is_refused(tmp_path):
    """The study's copy of op_params.svh is what the export packages (the simulation lets
    the shell's copy win and refuses a copy that differs in a macro the unit uses,
    harness/operator/headers.py): the export holds it to the same rule."""
    from agentsparse.harness.operator.model import config as op_config

    root = _unit_study(tmp_path)
    rtl = root / "hw" / "rtl" / "u_x.sv"
    rtl.write_text(UNIT_RTL.replace('`include "tbl.svh"', '`include "tbl.svh"\n'
                                    '`include "op_params.svh"').replace(
        "output logic [7:0] t);", "output logic [7:0] t, output logic [`OP_N_OPND-1:0] n);\n"
        "  assign n = '0;"))
    good = op_config.header_text(op_config.params())
    assert "`define OP_EV_W 6\n" in good and "`define OP_N_OPND 4\n" in good
    hdr = root / "hw" / "rtl" / "gen" / "op_params.svh"
    hdr.write_text(good.replace("`define OP_EV_W 6", "`define OP_EV_W 7"))  # not used
    m = export.export_rtl(f"{root}::u_x", tmp_path / "o")
    assert {g["from"]: g["checked"] for g in m["generated"]}[
        "hw/rtl/gen/op_params.svh"] == "the slot's header in every macro used"
    hdr.write_text(good.replace("`define OP_N_OPND 4", "`define OP_N_OPND 5"))
    with pytest.raises(export.ExportError, match=r"op_params.svh differs from the operator "
                       r"slot's op_params.svh in macros the closure uses \(OP_N_OPND\)"):
        export.export_rtl(f"{root}::u_x", tmp_path / "o")


@needs_verilator
def test_a_rendered_header_with_a_stale_derived_value_is_an_error(tmp_path, monkeypatch):
    """The point's params.svh holds the requested D but DB (config.py's derive: D / 8) at
    the default: every parameter is read back against config.py at the point."""
    from agentsparse.flow import params as fp
    from agentsparse.harness.operator import units

    root = _unit_study(tmp_path)
    real = units.from_study

    def stale(r, name):
        u = real(r, name)

        def headers(build_dir, up):
            out = Path(build_dir) / "study_gen"
            out.mkdir(parents=True, exist_ok=True)
            (out / "params.svh").write_text(fp.render("rtl", {**fp.base(r), "D": up["D"]}))
            return [out, Path(r) / "hw" / "rtl" / "gen"]

        u.headers = headers
        return u

    monkeypatch.setattr(units, "from_study", stale)
    with pytest.raises(export.ExportError, match="DB wants 2, holds 1"):
        export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"D": 16})


@needs_verilator
def test_a_config_that_ignores_the_overrides_is_refused_at_a_point(tmp_path):
    """mirror_check's last rule: at a --set point config.py must apply the overrides
    itself (without its finalize tail a golden test would run the defaults)."""
    root = _unit_study(tmp_path)
    cfg = root / "model" / "config.py"
    cfg.write_text(UNIT_CONFIG.split("from agentsparse.flow.params")[0])
    with pytest.raises(export.ExportError, match="does not apply one-run overrides"):
        export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"D": 16})
    assert export.export_rtl(f"{root}::u_x", tmp_path / "o")["check"]["ok"]  # defaults


@needs_verilator
def test_the_self_check_reports_a_closure_that_does_not_elaborate(tmp_path):
    """check_export on a directory whose files do not elaborate alone: ok False, the
    first error named (a planted mutant: always ok)."""
    from agentsparse.export.rtl import check_export

    (tmp_path / "rtl").mkdir()
    (tmp_path / "rtl" / "top.sv").write_text("module top; missing_cell u (); endmodule\n")
    (tmp_path / "filelist.f").write_text("rtl/top.sv\n")
    chk = check_export(tmp_path, "top")
    assert chk["ran"] and not chk["ok"] and "missing_cell" in chk["error"]


# ── [gen] depends validated, markers, harness header, ASP_PARAMS ──────

@pytest.mark.parametrize("gen, message", [
    ('[gen]\ndepends = { "tbl.svh" = "T" }\n', 'depends."tbl.svh" must be a list of '
     "parameter names ([] when the header depends on none), got 'T'"),
    ('[gen]\ndepends = ["tbl.svh"]\n', "[gen] depends must be a table of header -> list of "
     "parameter names"),
    ('[gen]\ndepends = { "tbl.svh" = ["TT"] }\n', "[gen] depends names parameters "
     "model/config.py does not define: ['TT']"),
    ('[gen]\ndepends = { "tbl.svh" = [1] }\n', 'depends."tbl.svh" must be a list of '
     "parameter names ([] when the header depends on none), got [1]"),
])
@needs_verilator
def test_gen_depends_is_validated(tmp_path, capsys, gen, message):
    """A string value was read as its characters ("T" -> {"T"} by luck, "EXP_F" -> a set
    of letters that let EXP_F=7 through); a list gave a traceback; an unknown or non-string
    name was allowed. Each is a plain refusal, at the base point too."""
    root = _unit_study(tmp_path, gen=gen)
    assert cli.main(["export", "rtl", f"{root}::u_x", "--out", str(tmp_path / "o"),
                     "--set", "T=4"]) == 1
    assert message in capsys.readouterr().err
    with pytest.raises(export.ExportError, match=re.escape(message)):
        export.export_rtl(f"{root}::u_x", tmp_path / "o")


@needs_verilator
def test_an_empty_depends_list_means_independent_of_every_parameter(tmp_path):
    root = _unit_study(tmp_path, gen='[gen]\ndepends = { "tbl.svh" = [] }\n')
    assert export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"T": 4})["check"]["ok"]


@needs_verilator
def test_generated_headers_are_known_by_place_or_by_marker(tmp_path):
    """Mutants V11/V12: a header under gen/ without a marker, and one outside gen/ whose
    marker is "Do not edit" (any case), are the study's generated files: refused at a point
    that changes T when undeclared."""
    root = _unit_study(tmp_path, gen="")
    (root / "hw" / "rtl" / "gen" / "tbl.svh").write_text(TBL.split("\n", 1)[1])  # unmarked
    with pytest.raises(export.ExportError, match="gen/tbl.svh is generated by the study"):
        export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"T": 4})
    root = _unit_study(tmp_path / "m", gen="")
    (root / "hw" / "rtl" / "gen" / "tbl.svh").unlink()
    (root / "hw" / "rtl" / "tbl.svh").write_text(
        "// tbl.svh: written by model/gen_tbl.py; do NOT edit.\n" + TBL.split("\n", 1)[1])
    with pytest.raises(export.ExportError, match="hw/rtl/tbl.svh is generated by the study"):
        export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"T": 4})
    (root / "hw" / "rtl" / "tbl.svh").write_text("// tbl.svh: the table by hand.\n"
                                                 + TBL.split("\n", 1)[1])
    assert export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"T": 4})["check"]["ok"]


@needs_verilator
def test_a_stale_stream_harness_header_is_refused(tmp_path):
    """Mutant V14: the stream harness's st_params.svh follows the study's parameters
    (flow.params.HARNESS_FOLLOWS); a stale one is refused as asp regress refuses it."""
    from agentsparse.flow import params as fp

    root = _good_copy(tmp_path)
    toml = root / "study.toml"
    toml.write_text(toml.read_text().replace('name     = "none"', 'name     = "stream"'))
    hdr = root / "hw" / "rtl" / "gen" / "st_params.svh"
    hdr.write_text(fp.harness_header_text("stream", fp.base(root)))
    assert export.export_rtl("sparsify_top", tmp_path / "o", root=root)["check"]["ok"]
    hdr.write_text(hdr.read_text() + "`define STALE 1\n")
    with pytest.raises(export.ExportError, match="st_params.svh \\(the stream harness "
                       "header\\) is stale"):
        export.export_rtl("sparsify_top", tmp_path / "o", root=root)


def test_two_params_headers_in_one_closure_are_an_error(tmp_path):
    """Mutant V16: one design point has one params.svh."""
    from types import SimpleNamespace

    from agentsparse.export import vouch

    a, b = tmp_path / "a" / "params.svh", tmp_path / "b" / "params.svh"
    for h in (a, b):
        h.parent.mkdir()
        h.write_text("`define D 1\n")
    with pytest.raises(export.ExportError, match="reads 2 files named params.svh"):
        vouch.packaged_params([a, b], SimpleNamespace(per_call=()), {}, None)


@needs_verilator
def test_asp_params_in_the_environment_is_refused(tmp_path, monkeypatch, capsys):
    """ASP_PARAMS={"T": 4} with --set D=16 packaged T 4 while `requested` named D only."""
    root = _unit_study(tmp_path)
    monkeypatch.setenv("ASP_PARAMS", '{"T": 4}')
    assert cli.main(["export", "rtl", f"{root}::u_x", "--out", str(tmp_path / "o"),
                     "--set", "D=16"]) == 1
    assert "ASP_PARAMS is set" in capsys.readouterr().err
    monkeypatch.setenv("ASP_PARAMS", "{}")
    assert export.export_rtl(f"{root}::u_x", tmp_path / "o", params={"D": 16})["check"]["ok"]
