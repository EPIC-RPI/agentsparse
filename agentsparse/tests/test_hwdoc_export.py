"""``asp doc`` exports to standard viewers: GTKWave save files (groups, radices, enum
filters, named markers), Surfer command and state files, standalone yosys JSON per module,
and the optional site-configured ``netlistsvg`` (absent: nothing happens; present: called
without a shell, its drawing linked from the page, never inlined)."""

from __future__ import annotations

import json
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsparse import hwdoc
from agentsparse.browser import tour, wave
from agentsparse.hwdoc import elab, export, vcd
from agentsparse.hwtools import site as site_mod

HERE = Path(__file__).parent / "fixtures" / "hwdoc"
YOSYS = elab.yosys_binary()
needs_yosys = pytest.mark.skipif(not YOSYS, reason="yosys not installed")


@pytest.fixture(autouse=True)
def _site(tmp_path, monkeypatch):
    """No site file unless a test writes one (and no netlistsvg from the host's)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "no-site.json"))
    site_mod.load_site.cache_clear()
    yield
    site_mod.load_site.cache_clear()


def _traced_site(tmp_path: Path):
    import test_hwdoc as th  # the hand-checkable two-test trace of fx_par

    md = th._traced_module()
    (tmp_path / "dump.vcd").write_text(th.TRACE)
    (tmp_path / "results.xml").write_text(th.RESULTS)
    tr = vcd.read(tmp_path / "dump.vcd", "fx_par", wave.wanted(md))
    st = tour.Step(0, "burst", "t", "fx_par", "waveform", at={"test": "test_burst",
                                                             "event": "in_valid == 1"})
    s = SimpleNamespace(order=["fx_par"], modules={"fx_par": md}, point={}, problems=[],
                        tour=tour.Tour(tmp_path / "tour.toml", steps=[st]), netlists={})
    mw = wave.extract(md, tr, wave.read_results(tmp_path / "results.xml"), th.TB, [],
                      seed="1", point={}, pins=tour.pins(s, md))
    mw.vcd, mw.scope, mw.raw, mw.unit_ns = tmp_path / "dump.vcd", tr.scope_prefix, tr.raw, \
        tr.unit_ns
    md.wave, md.wave_note = mw, ""
    return s, md, mw


def _vcd_paths(path: Path) -> set[str]:
    out, stack = set(), []
    for line in path.read_text().splitlines():
        w = line.split()
        if line.startswith("$scope"):
            stack.append(w[2])
        elif line.startswith("$upscope"):
            stack.pop()
        elif line.startswith("$var"):
            out.add(".".join(stack + [w[4]]))
    return out


def test_gtkwave_save_file(tmp_path):
    s, md, mw = _traced_site(tmp_path)
    ex = export.write(s, tmp_path / "export")
    me = ex.modules["fx_par"]
    assert [t["name"] for t in me.tests] == ["test_idle", "test_burst"]
    g = (tmp_path / "export" / me.tests[1]["gtkw"]).read_text().splitlines()
    assert g[1] == f'[dumpfile] "{(tmp_path / "dump.vcd").resolve()}"'
    star = next(x for x in g if x.startswith("*"))
    vals = star.split()[1:]
    assert len(vals) == 1 + 26  # the cursor, then markers A..Z
    names = [x for x in g if x.startswith("[markername]")]
    assert names[0] == "[markername] A Tour_S1_burst"
    burst = mw.tests[1]
    assert int(vals[0]) == round(burst.t0_ns / mw.unit_ns)  # cursor on the tour anchor (0)
    assert int(vals[1]) == int(vals[0])  # marker A: the same cycle
    lat = [x for x in names if "lat_" in x]
    assert lat == ["[markername] B lat_from_in_valid", "[markername] C lat_to_done"]
    assert int(vals[3]) == round((burst.t0_ns + 3 * burst.period_ns) / mw.unit_ns)
    opens = [x for x in g if x in ("@800200", "@c00200")]
    closes = [x for x in g if x in ("@1000200", "@1401200")]
    assert len(opens) == len(closes) == len({s.group for s in mw.signals.sigs})
    i = g.index("@2028")  # the state register through its enum filter
    flt = Path(g[i + 1].removeprefix("^1 "))
    assert g[i + 2] == "fx_par.state_q[1:0]" and flt.is_file()
    assert flt.read_text() == "00 S_IDLE\n01 S_RUN\n10 S_DONE\n"
    assert "@28" in g and "fx_par.in_valid" in g and "@22" in g  # 1-bit, hex bus
    vars_ = _vcd_paths(tmp_path / "dump.vcd")
    for x in g:
        if x.startswith("fx_par."):
            assert re.sub(r"\[\d+:0\]$", "", x) in vars_, x


def test_surfer_command_and_state_files(tmp_path):
    s, md, mw = _traced_site(tmp_path)
    ex = export.write(s, tmp_path / "export")
    t = ex.modules["fx_par"].tests[1]
    cmds = (tmp_path / "export" / t["sucl"]).read_text().splitlines()
    vars_ = _vcd_paths(tmp_path / "dump.vcd")
    added = [c.split(" ", 1)[1] for c in cmds if c.startswith("variable_add ")]
    assert added and all(v in vars_ for v in added)
    assert cmds[-1].startswith("cursor_set ")
    assert all(c.split()[0] in ("divider_add", "variable_add", "item_set_format", "cursor_set")
               for c in cmds)
    ron = (tmp_path / "export" / t["ron"]).read_text()
    body = ron.split("\n", 1)[1]  # after the comment line
    for a, b in ("()", "[]", "{}"):
        assert body.count(a) == body.count(b), (a, b)
    assert 'source: File("' in ron and 'name: "state_q"' in ron and "cursor: Some(" in ron


def test_yosys_json_reloads_alone(tmp_path):
    data = json.loads((HERE / "netlist.json").read_text())
    key = next(k for k, m in data["modules"].items() if elab._base_name(k, m) == "fx_top")
    out = export.module_json(data, key)
    assert "fx_top" in out["modules"]
    types = {c["type"] for c in out["modules"]["fx_top"]["cells"].values()}
    assert "fx_lane" in types and not any(t.startswith("$paramod") for t in types)
    d = elab.from_json(json.loads(json.dumps(out)), "fx_top")
    assert {i.module for i in d.modules[d.top].instances} >= {"fx_lane", "asp_fifo"}


def test_paths_stay_inside_the_export_directory(tmp_path):
    with pytest.raises(export.ExportError):
        export._inside(tmp_path, "../outside.gtkw")
    assert export.slug("../g_lane[0].u/x y") == ".._g_lane_0_.u_x_y"


def _mock_netlistsvg(tmp_path: Path, monkeypatch) -> Path:
    log = tmp_path / "argv.json"
    tool = tmp_path / "bin" / "netlistsvg"
    tool.parent.mkdir()
    tool.write_text(f"#!{sys.executable}\nimport json, sys\n"
                    f"json.dump(sys.argv[1:], open({str(log)!r}, 'w'))\n"
                    "out = sys.argv[sys.argv.index('-o') + 1]\n"
                    "open(out, 'w').write('<svg xmlns=\"http://www.w3.org/2000/svg\" "
                    "id=\"mock-schematic\"/>')\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    # on top of the site in effect: a site file with netlistsvg alone would hide yosys from
    # a host that finds it through its site file rather than PATH
    site = dict(site_mod.load_site())
    site["tools"] = {**site.get("tools", {}), "netlistsvg": str(tool)}
    (tmp_path / "site.json").write_text(json.dumps(site))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()
    return log


def test_netlistsvg_absent_is_silent_and_present_is_called_without_a_shell(tmp_path,
                                                                            monkeypatch):
    ex = export.Export(tmp_path / "export")
    (tmp_path / "export" / "netlist").mkdir(parents=True)
    (tmp_path / "export" / "netlist" / "m.yosys.json").write_text("{}")
    ex.modules["m"] = export.ModuleExport("m", netlist="netlist/m.yosys.json")
    export.render_schematics(ex)
    assert ex.netlistsvg == "" and ex.modules["m"].schematic == "" and not ex.notes
    log = _mock_netlistsvg(tmp_path, monkeypatch)
    export.render_schematics(ex)
    argv = json.loads(log.read_text())
    assert argv == [str((tmp_path / "export" / "netlist" / "m.yosys.json").resolve()), "-o",
                    str((tmp_path / "export" / "schematics" / "m.netlistsvg.svg").resolve())]
    assert ex.modules["m"].schematic == "schematics/m.netlistsvg.svg"


@needs_yosys
def test_page_links_the_exports_and_is_the_same_with_or_without_netlistsvg(tmp_path,
                                                                           monkeypatch):
    import shutil
    import subprocess

    root = tmp_path / "study"
    shutil.copytree(HERE / "study", root, ignore=shutil.ignore_patterns("__pycache__"))
    run = {"cwd": root, "check": True, "capture_output": True}
    subprocess.run(["git", "init", "-q"], **run)
    subprocess.run(["git", "add", "-A"], **run)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "f"],
                   **run)
    page = hwdoc.write_study(root)
    plain = page.read_text()
    exp = root / "build" / "hwdoc" / "export"
    assert (exp / "netlist" / "fx_top.yosys.json").is_file()
    assert not (exp / "schematics").exists()
    data = json.loads(plain.split('id="export-data">')[1].split("</script>")[0])
    assert data["dir"] == "build/hwdoc/export"
    assert data["mods"]["fx_lane"]["json"] == "build/hwdoc/export/netlist/fx_lane.yosys.json"
    assert 'data-export="fx_top"' in plain
    _mock_netlistsvg(tmp_path, monkeypatch)
    page = hwdoc.write_study(root)
    assert (exp / "schematics" / "fx_top.netlistsvg.svg").is_file()
    assert page.read_text() == plain and "mock-schematic" not in plain
