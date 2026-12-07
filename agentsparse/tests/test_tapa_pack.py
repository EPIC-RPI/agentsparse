"""The TAPA wrap's forms and ``asp export pack``'s checks, without TAPA (a stand-in packer).

2026-11-27 (a probe ran our RTL units as custom-RTL tasks of TAPA graphs by hand): the wrap
wrote the task as ``<task>.sv`` beside TAPA's template ``<task>.v`` (two modules of one
name, no port check), refused units with no start/done, gave no software-simulation body
and no pack step; TAPA's pack keeps an earlier pack's files and its ignore stub fails in a
graph with ``async_mmap`` tasks; one top scalar to two ports of one task breaks its top.
The real tool runs in ``tests/test_tapa_flow.py``."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from agentsparse.export import rtl as export_rtl
from agentsparse.export import tapa, tapapack
from agentsparse.hwtools.site import tool_path

# an export reads the closure with Verilator (the ci and hosted phases hide it)
needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found: the export needs it")
eda = pytest.mark.eda  # each test below that exports starts Verilator


def _stream_ports(start_done: bool = False, last: bool = True) -> list[dict]:
    ports = [{"name": "clk", "direction": "input", "width": 1},
             {"name": "rst_n", "direction": "input", "width": 1}]
    if start_done:
        ports += [{"name": "start", "direction": "input", "width": 1},
                  {"name": "done", "direction": "output", "width": 1}]
    for d, lbl in (("input", "in"), ("output", "out")):
        o = "output" if d == "input" else "input"
        ports += [{"name": f"{lbl}_valid", "direction": d, "width": 1},
                  {"name": f"{lbl}_ready", "direction": o, "width": 1},
                  {"name": f"{lbl}_data", "direction": d, "width": 32}]
        if last:
            ports.append({"name": f"{lbl}_last", "direction": d, "width": 1})
    return ports + [{"name": "cfg_k", "direction": "input", "width": 16}]


def test_a_free_running_unit_is_wrapped_detached_or_called_for_frames():
    with pytest.raises(export_rtl.ExportUsage, match="--detached or --call frames"):
        tapa.plan(_stream_ports(), "u")
    d = tapa.plan(_stream_ports(), "u", task="t", mode="detached")
    assert d["mode"] == "detached" and [s["name"] for s in d["scalars"]] == ["cfg_k"]
    core = tapa.render(d)
    assert "assign ap_ready = ap_start;" in core and "assign ap_done  = 1'b0;" in core
    assert ".cfg_k" in core and "cfg_k_q" not in core  # not latched: TAPA holds no call
    f = tapa.plan(_stream_ports(), "u", task="t", mode="frames")
    assert [s["name"] for s in f["scalars"]] == ["cfg_k", "cfg_frames"]
    core = tapa.render(f)
    assert "assign frame_end = out_s_write && u_out_last;" in core
    assert "if (count_q == cfg_frames_q && all_in) st_q <= FIN;" in core
    assert "assign out_s_write = u_out_valid && out_s_full_n && out_open;" in core
    assert "assign u_in_valid = in_s_empty_n && !in_s_dout[33] && in_open_in;" in core
    with pytest.raises(export_rtl.ExportUsage, match="has no last field"):
        tapa.plan(_stream_ports(last=False), "u", mode="frames")
    with pytest.raises(export_rtl.ExportUsage, match="has start/done of its own"):
        tapa.plan(_stream_ports(start_done=True), "u", mode="detached")


def test_the_shell_is_verilog_2001_with_the_wrappers_ports():
    p = tapa.plan(_stream_ports(start_done=True), "u", task="t")
    sh = tapa.shell(p)
    assert sh.count("module t (") == 1 and "t_core u_core (" in sh
    assert not any(w in sh for w in ("logic", "always_ff", "typedef"))
    ours = [(q["name"], q["direction"], q["width"]) for q in tapa.wrapper_ports(p)]
    assert tapapack.ports_of(sh) == ours  # what pack compares with TAPA's template


def test_the_task_headers_and_the_simulation_body():
    p = tapa.plan(_stream_ports(), "u", task="t", mode="frames")
    task = tapa.task_header(p)
    assert '[[tapa::target("ignore")]] void t(tapa::istream<ap_uint<33>>& in, ' \
        "tapa::ostream<ap_uint<33>>& out, ap_uint<16> cfg_k, ap_uint<32> cfg_frames) {" in task
    assert "t_sim(in, out, cfg_k, cfg_frames);" in task
    ph = tapa.placeholder_header(p)
    assert "[[tapa::target" not in ph and "acc ^= ap_uint<64>(in.read());" in ph
    assert "out.write(ap_uint<33>(acc));" in ph
    body = tapa.sim_body(p)
    assert "#define asp_gen asp_gen_t" in body and '"../cmodel/asp_ports.h"' in body
    assert "if (done) break;" in body and "in.open();" in body
    assert "#ifdef ASP_SIM_KEEP_STATE" in body and "static asp::Model" in body
    detached = tapa.sim_body(tapa.plan(_stream_ports(), "u", task="t", mode="detached"))
    assert "if (done) break;" not in detached and "ASP_SIM_KEEP_STATE" not in detached


def test_one_parent_scalar_to_two_ports_of_a_task_is_found():
    graph = {"top": "Top", "tasks": {"Top": {"tasks": {"t": [{"args": {
        "a": {"arg": "n", "cat": "scalar"}, "b": {"arg": "n", "cat": "scalar"},
        "in": {"arg": "s", "cat": "istream"}}}]}}}}
    (msg,) = tapapack.shared_scalars(graph)
    assert "'n' to both 'a' and 'b' of t" in msg
    graph["tasks"]["Top"]["tasks"]["t"][0]["args"]["b"]["arg"] = "m"
    assert tapapack.shared_scalars(graph) == []


# ── the pack, with a stand-in for tapa pack ──────────────────────────────────────────────


def _fake_tapa(tmp_path: Path, *, replace: bool = True) -> Path:
    """A stand-in ``tapa``: ``-w WORK pack -o XO --custom-rtl DIR`` zips WORK/hdl with
    DIR's files over it (``replace=False``: an old pack that kept the template)."""
    script = tmp_path / "fake_tapa.py"
    script.write_text(f'''#!/usr/bin/env python3
import sys, zipfile, pathlib
a = sys.argv[1:]
work = pathlib.Path(a[a.index("-w") + 1]); xo = a[a.index("-o") + 1]
custom = pathlib.Path(a[a.index("--custom-rtl") + 1])
files = {{f.name: f.read_bytes() for f in (work / "hdl").iterdir()}}
for f in custom.iterdir():
    if {replace!r} or f.name not in files:
        files[f.name] = f.read_bytes()
with zipfile.ZipFile(xo, "w") as z:
    for n, d in files.items():
        z.writestr("ip_repo/x/src/" + n, d)
''')
    script.chmod(0o755)
    return script


TEMPLATE = ["input ap_clk;", "input ap_rst_n;"]


def _work(tmp_path: Path, export: Path, *, template: bool, hls_ports: str = "") -> Path:
    """A compile's work directory for one task ``t``: a port template (custom-RTL form) or a
    placeholder's generated ``t.v`` and ``t_body.v`` (placeholder form)."""
    wrap = json.loads((export / "wrap.json").read_text())
    work = tmp_path / "work"
    (work / "hdl").mkdir(parents=True)
    (work / "hdl" / "Top.v").write_text("module Top; endmodule\n")
    (work / "graph.json").write_text(json.dumps({"top": "Top", "tasks": {
        "Top": {"tasks": {"t": [{"args": {}}]}}, "t": {}}}))
    decl = [f"{q['direction']} " + (f"[{q['width'] - 1}:0] " if q["width"] > 1 else "")
            + f"{q['name']};" for q in wrap["ports"]]
    if template:
        (work / "templates_info.json").write_text(json.dumps({"t": decl}))
        (work / "hdl" / "t.v").write_text("module t(); // template\nendmodule\n")
    else:
        (work / "hdl" / "t.v").write_text("module t (\n);\n" + (hls_ports or "\n".join(decl))
                                          + "\nendmodule\n")
        (work / "hdl" / "t_body.v").write_text("module t_body; endmodule\n")
    return work


@pytest.fixture
def export(tmp_path, isolated_slots):
    if tool_path("verilator") is None:
        pytest.skip("verilator not found: the export needs it")
    out = tmp_path / "exp"
    m = export_rtl.export_rtl("asp_fifo", out, inline_includes=True, wrap="tapa", task="t",
                              wrap_mode="detached", check=False)
    m["check"] = {"ran": True, "ok": True}  # the stand-in test does not run Verilator
    (out / "manifest.json").write_text(json.dumps(m))
    return out


@eda
def test_pack_puts_the_shell_over_the_template_and_checks_the_xo(tmp_path, export):
    work = _work(tmp_path, export, template=True)
    rep = tapapack.pack(work, [export], tmp_path / "k.xo", tapa=str(_fake_tapa(tmp_path)))
    assert rep["check"]["ok"] and rep["tasks"][0]["form"].startswith("custom-RTL")
    with zipfile.ZipFile(tmp_path / "k.xo") as z:
        assert z.read("ip_repo/x/src/t.v") == (export / "rtl" / "t.v").read_bytes()
    assert (work / "hdl" / "t.v").read_text().endswith("// template\nendmodule\n")  # untouched
    assert json.loads((tmp_path / "k.pack.json").read_text())["xo_sha256"]


@eda
def test_a_pack_that_kept_the_template_fails_loudly(tmp_path, export):
    work = _work(tmp_path, export, template=True)
    with pytest.raises(export_rtl.ExportError, match="t.v in the xo differs from the export"):
        tapapack.pack(work, [export], tmp_path / "k.xo",
                      tapa=str(_fake_tapa(tmp_path, replace=False)))


@eda
def test_the_placeholder_form_removes_its_rtl_and_compares_its_ports(tmp_path, export):
    work = _work(tmp_path, export, template=False)
    rep = tapapack.pack(work, [export], tmp_path / "k.xo", tapa=str(_fake_tapa(tmp_path)))
    t = rep["tasks"][0]
    assert t["form"].startswith("placeholder") and t["removed"] == ["t.v", "t_body.v"]
    with zipfile.ZipFile(tmp_path / "k.xo") as z:
        names = {Path(n).name for n in z.namelist()}
    assert "t.sv" in names and "t.v" not in names and "t_body.v" not in names
    shutil.rmtree(work)
    work = _work(tmp_path, export, template=False, hls_ports="input ap_clk;\noutput x;")
    with pytest.raises(export_rtl.ExportError, match="ports are not TAPA's"):
        tapapack.pack(work, [export], tmp_path / "k2.xo", tapa=str(_fake_tapa(tmp_path)))


@eda
def test_a_shared_scalar_is_refused_before_pack(tmp_path, export):
    work = _work(tmp_path, export, template=True)
    g = json.loads((work / "graph.json").read_text())
    g["tasks"]["Top"]["tasks"]["t"][0]["args"] = {"a": {"arg": "n", "cat": "scalar"},
                                                 "b": {"arg": "n", "cat": "scalar"}}
    (work / "graph.json").write_text(json.dumps(g))
    with pytest.raises(export_rtl.ExportUsage, match="one wire twice"):
        tapapack.pack(work, [export], tmp_path / "k.xo", tapa=str(_fake_tapa(tmp_path)))


# ── asp -C <study> export --out <relative path> ──────────────────────────────────────────


@eda
@needs_verilator
def test_a_relative_out_is_the_callers_and_never_inside_the_study(tmp_path, monkeypatch,
                                                                   capsys):
    """2026-11-27: ``asp -C <study> export rtl ... --out x`` wrote ``<study>/x``."""
    from agentsparse import cli

    study = tmp_path / "s"
    (study / "hw" / "rtl").mkdir(parents=True)
    (study / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    assert cli.main(["-C", str(study), "export", "rtl", "asp_fifo", "--out", "exp",
                     "--no-check"]) == 0
    assert (caller / "exp" / "manifest.json").is_file() and not (study / "exp").exists()
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(study), "export", "rtl", "asp_fifo", "--out",
                     str(study / "inside"), "--no-check"]) == 2
    assert "inside the study" in capsys.readouterr().err and not (study / "inside").exists()


@eda
def test_an_export_edited_after_it_was_written_is_refused(tmp_path, export):
    work = _work(tmp_path, export, template=True)
    core = export / "rtl" / "t_core.sv"
    core.write_text(core.read_text() + "// edited\n")
    with pytest.raises(export_rtl.ExportUsage, match="changed after the export"):
        tapapack.pack(work, [export], tmp_path / "k.xo", tapa=str(_fake_tapa(tmp_path)))


# ── the xo holds the export and nothing that could stand in for it (review, 2026-11-27) ──


def _zip(path: Path, files: dict[str, bytes], d: str = "ip_repo/x/src/") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for n, data in files.items():
            z.writestr(n if "/" in n else d + n, data)
    return path


def test_check_xo_wants_every_module_of_the_export_once_and_in_its_file(tmp_path):
    ours = {"t.v": b"module t (a);\ninput a;\nendmodule\n",
            "t_core.sv": b"module t_core (input logic a);\nendmodule\n",
            "u.sv": b"module u;\nendmodule\nmodule u_sub;\nendmodule\n"}
    owners = {"t": "t.v", "t_core": "t_core.sv", "u": "u.sv", "u_sub": "u.sv"}
    hls = {"Top.v": b"module Top;\nendmodule\n"}
    given = set(ours) | set(hls)
    ok = tapapack.check_xo(_zip(tmp_path / "ok.xo", {**ours, **hls}), ours, ["t"],
                           owners=owners, given=given)
    assert ok["ok"], ok["problems"]
    for extra, why in (({"u_v0.sv": b"module u;\nendmodule\n"}, "module u is defined 2"),
                       ({"old_core.sv": b"module t_core;\nendmodule\n"}, "module t_core"),
                       ({"Top_t_0.v": b"module t_hls;\nendmodule\n"}, "neither the compile")):
        r = tapapack.check_xo(_zip(tmp_path / "x.xo", {**ours, **hls, **extra}), ours, ["t"],
                              owners=owners, given=given | ({"u_v0.sv", "old_core.sv"}
                                                            & set(extra)))
        assert not r["ok"] and any(why in q for q in r["problems"]), (extra, r["problems"])
    nested = {**{f"ip_repo/x/src/{n}": b for n, b in ours.items()},
              "ip_repo/x/src/old/u.sv": ours["u.sv"], **hls}
    r = tapapack.check_xo(_zip(tmp_path / "n.xo", nested), ours, ["t"], owners=owners,
                          given=given)
    assert any("not one flat src/" in q for q in r["problems"]), r["problems"]
    assert any("two files named u.sv" in q for q in r["problems"]), r["problems"]


@eda
def test_a_work_directory_with_rtl_from_an_earlier_pack_is_refused(tmp_path, export):
    for name, text in (("asp_fifo.sv", "module asp_fifo;\nendmodule\n"),
                       ("old.v", "module t_core;\nendmodule\n")):
        work = _work(tmp_path, export, template=True)
        (work / "hdl" / name).write_text(text)
        with pytest.raises(export_rtl.ExportUsage, match="already holds RTL"):
            tapapack.pack(work, [export], tmp_path / "k.xo", tapa=str(_fake_tapa(tmp_path)))
        shutil.rmtree(work)


@eda
def test_an_export_whose_manifest_lacks_a_digest_is_refused(tmp_path, export):
    work = _work(tmp_path, export, template=True)
    m = json.loads((export / "manifest.json").read_text())
    for f in m["files"]:
        if f.get("path") == "rtl/t_core.sv":
            f.pop("sha256")
    (export / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(export_rtl.ExportUsage, match="no sha256 for rtl/t_core.sv"):
        tapapack.pack(work, [export], tmp_path / "k.xo", tapa=str(_fake_tapa(tmp_path)))


@eda
def test_a_pack_never_writes_into_a_study(tmp_path, export):
    work = _work(tmp_path, export, template=True)
    study = tmp_path / "s"
    (study / "out").mkdir(parents=True)
    (study / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    with pytest.raises(export_rtl.ExportUsage, match="inside the study"):
        tapapack.pack(work, [export], study / "out" / "k.xo", tapa=str(_fake_tapa(tmp_path)))
    assert not list((study / "out").iterdir())


# ── every module the kernel instantiates is defined in it (2026-11-27) ──────────────────


def test_the_instantiation_scan_reads_generated_verilog():
    text = '''
    (* use_dsp = "yes" *) module m_mul (input clk);
      always @(*) begin : g_comb
        if (clk) x = 1;
      end
    endmodule
    module top (input clk);
      m_mul #(.W(8), .D((4))) u_mul (.clk(clk));
      mem_bkb u_mem [3:0] (.clk(clk));   // an array of instances
      `ASSERT(foo, clk)
      for (genvar i = 0; i < 2; i++) begin : g_lane
        lane u_l (.clk);
      end
      function void f(input int a); endfunction
      initial $display("other u_o (");
    endmodule
    '''
    assert tapapack.instantiated(text) == {"m_mul", "mem_bkb", "lane"}
    assert tapapack.undefined_modules({"t.v": text}) == ["lane", "mem_bkb"]
    assert tapapack.undefined_modules({"t.v": text}, {"lane", "mem_bkb"}) == []


@eda
def test_a_kernel_missing_a_module_is_refused_before_the_pack(tmp_path, export):
    """Vitis HLS wrote no file for two memories whose module names came to 259 characters
    (TAPA's stream types in a template stage's static locals); tapa compile and tapa pack
    succeeded and only a co-simulation's elaboration found it."""
    work = _work(tmp_path, export, template=True)
    long = "build_job_" + "tapa_stream_ap_uint_257_" * 11 + "bkb"  # 277 characters
    (work / "hdl" / "Top.v").write_text(f"module Top (input ap_clk);\n  {long} u_ram "
                                        "(.clk(ap_clk));\n  t u_t ();\nendmodule\n")
    fake = str(_fake_tapa(tmp_path))
    with pytest.raises(export_rtl.ExportError, match="defined nowhere in it") as e:
        tapapack.pack(work, [export], tmp_path / "k.xo", tapa=fake)
    assert long in str(e.value) and f"the longest here is {len(long)}" in str(e.value)
    assert not (tmp_path / "k.xo").exists()  # refused before tapa pack ran
    rep = tapapack.pack(work, [export], tmp_path / "k.xo", tapa=fake, extern=[long])
    assert rep["check"]["ok"]
    rep = tapapack.pack(work, [export], tmp_path / "c.xo", tapa=fake, extern=[long],
                        check_only=True)
    assert "check" not in rep and not (tmp_path / "c.xo").exists()


# ── a work directory asp floorplan apply wrote (2026-11-27) ─────────────────────────────


def _applied(work: Path) -> Path:
    """``work`` as asp floorplan apply leaves it: its helper modules in hdl/, the top
    instantiating them, and asp_floorplan/report.json listing what it wrote."""
    from agentsparse.floorplan import apply as fp_apply

    hdl = work / "hdl"
    for name, src in fp_apply.SOURCES.items():
        shutil.copyfile(src, hdl / f"{name}.sv")
    (hdl / "Top.v").write_text("module Top (input ap_clk);\n  wire q;\n  asp_fp_reg_stage "
                               "#(.WIDTH(1)) asp_fp_s1 (.clk(ap_clk), .d(1'b0), .q(q));\n"
                               "  t u_t ();\nendmodule\n")
    written = {f"hdl/{f.name}": tapapack._sha(f.read_bytes())
               for f in [hdl / "Top.v", *(hdl / f"{n}.sv" for n in fp_apply.SOURCES)]}
    (work / "asp_floorplan").mkdir()
    (work / "asp_floorplan" / "report.json").write_text(json.dumps({"top": "Top",
                                                                    "written": written}))
    return work


@eda
def test_a_work_directory_floorplan_apply_wrote_packs(tmp_path, export):
    """apply, then pack: apply's helper modules are known by its own record, by digest,
    and still counted as the modules they define (before: refused as RTL the compile does
    not write, so a floorplanned kernel with an exported unit could not be packed)."""
    work = _applied(_work(tmp_path, export, template=True))
    fake = str(_fake_tapa(tmp_path))
    rep = tapapack.pack(work, [export], tmp_path / "k.xo", tapa=fake)
    assert rep["check"]["ok"] and len(rep["floorplan_apply"]) == 4
    with zipfile.ZipFile(tmp_path / "k.xo") as z:
        names = {Path(n).name for n in z.namelist()}
    assert {"asp_fp_reg_stage.sv", "asp_fp_rst_stage.sv", "asp_fp_ctrl_local.sv"} <= names
    # --check-only needs no --out
    assert "check" not in tapapack.pack(work, [export], None, tapa=fake, check_only=True)
    with pytest.raises(export_rtl.ExportUsage, match="only --check-only needs none"):
        tapapack.pack(work, [export], None, tapa=fake)
    # a helper edited after apply, an apply that records no list, a .sv apply did not write
    stage = work / "hdl" / "asp_fp_reg_stage.sv"
    good = stage.read_text()
    stage.write_text(good + "// edited\n")
    with pytest.raises(export_rtl.ExportUsage, match="not as asp floorplan apply wrote it"):
        tapapack.pack(work, [export], tmp_path / "k2.xo", tapa=fake)
    stage.write_text(good)
    (work / "hdl" / "stray.sv").write_text("module stray; endmodule\n")
    with pytest.raises(export_rtl.ExportUsage, match="stray.sv"):
        tapapack.pack(work, [export], tmp_path / "k3.xo", tapa=fake)
    (work / "hdl" / "stray.sv").unlink()
    (work / "asp_floorplan" / "report.json").write_text(json.dumps({"top": "Top"}))
    with pytest.raises(export_rtl.ExportUsage, match="apply again with this version"):
        tapapack.pack(work, [export], tmp_path / "k4.xo", tapa=fake)
