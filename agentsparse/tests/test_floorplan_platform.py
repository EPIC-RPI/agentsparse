"""asp floorplan calibrate's readings and the platform model it shares with asp fit: the
synthetic calibration files of tests/data/floorplan (gen.py, whose constants give the
expected values), the readers on broken input, a calibration never reading files it did
not write, the model keyed on part and shell (merges from another shell refused, by
calibrate --platform and by asp fit link --write-region), and both checkpoint readings
sizing their host slot from the checkpoint. No Vivado runs here (it is stubbed)."""

import argparse
import contextlib
import importlib.util
import json
from pathlib import Path

import pytest

from agentsparse.floorplan import FloorplanError
from agentsparse.floorplan import calibrate as cal
from agentsparse.floorplan import platform as pm
from agentsparse.flow import fit, fitcli

DATA = Path(__file__).parent / "data" / "floorplan"
_spec = importlib.util.spec_from_file_location("floorplan_gen", DATA / "gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
U280 = "xilinx_u280_gen3x16_xdma_1_202211_1"


def test_the_committed_fixtures_are_gen_py_output():
    for rel, text in gen.files().items():
        assert (DATA / rel).read_text() == text, f"{rel}: run python tests/data/floorplan/gen.py"


def _copy_cal(tmp_path: Path) -> Path:
    out = tmp_path / "cal"
    out.mkdir()
    for f in (DATA / "cal").iterdir():
        (out / f.name).write_text(f.read_text())
    return out


def test_calibration_files_give_the_platform_model():
    res = cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY))
    model = res["platform"]
    assert (model["part"], model["shell"]) == (gen.PART, gen.SHELL)
    assert res["scope"] == gen.KERNEL_CELL
    assert model["clock_regions_from"] == gen.CAL_DCP  # the checkpoint the Tcl recorded
    assert sorted(model["regions"]) == ["SLR0", "SLR1", "SLR2"]
    per = gen.ROWS // gen.SLRS
    assert model["regions"]["SLR2"]["ranges"] == [
        f"CLOCKREGION_X0Y{2 * per}:CLOCKREGION_X1Y{3 * per - 1}"]
    assert model["regions"]["SLR2"]["from"] == gen.CAL_DCP
    assert model["default_region"] == "SLR0"
    assert pm.grid(model) == {"cols": gen.COLS, "rows": gen.ROWS, "slrs": gen.SLRS,
                              "rows_per_slr": per}
    crs_per_slr = gen.COLS * per
    free = pm.slr_free(model)
    for s, (lut, ff, b36, b18, ur, dsp) in gen.PLATFORM.items():
        assert free[s] == {"LUT": crs_per_slr * (8 * gen.SLICES - lut),
                           "FF": crs_per_slr * (16 * gen.SLICES - ff),
                           "BRAM": crs_per_slr * (gen.RAMB18 - 2 * b36 - b18),
                           "URAM": crs_per_slr * (gen.URAM - ur),
                           "DSP": crs_per_slr * (gen.DSP - dsp)}, s
    assert pm.memory_slr(model, "DDR", 1) == 1 and pm.memory_slr(model, "HBM", 7) == 0
    with pytest.raises(FloorplanError, match="PLRAM"):
        pm.memory_slr(model, "PLRAM", 0)
    assert res["kernel_placed"]["LUT"] == gen.COLS * gen.ROWS  # one kernel LUT per region
    # capacity in LUT positions; the cell count (fractured LUTs twice) kept beside it
    cr = model["clock_regions"]["X0Y0"]
    assert cr["platform"]["LUT"] == gen.PLATFORM[0][0]
    assert cr["platform_lut_cells"] == gen.PLATFORM[0][0] + gen.LUT_PAIRS


def test_a_bank_entry_wins_over_its_memory_kind():
    model = {"memory": {"DDR": 0, "DDR[1]": 1}}
    assert pm.memory_slr(model, "DDR", 1) == 1 and pm.memory_slr(model, "DDR", 0) == 0


def test_the_task_report_parser_reads_task_rows_only():
    areas = pm.parse_tasks((DATA / "cal" / "floorplan_tasks.rpt").read_text())
    assert set(areas) == {*gen.TASKS, "a"}  # the reported cell, its wrapper, (inst): out
    for inst, (_m, lut, ff, b18, ur, dsp) in gen.TASKS.items():
        assert areas[inst] == {"LUT": lut, "FF": ff, "BRAM": b18, "URAM": ur, "DSP": dsp}


def test_the_readers_refuse_broken_files(tmp_path):
    """A non-number, a truncated row, a missing DSP column: errors, never a smaller model or
    a zero."""
    rpt = (DATA / "cal" / "floorplan_tasks.rpt").read_text()
    with pytest.raises(FloorplanError, match="no column DSP Blocks"):
        pm.parse_tasks(rpt.replace("DSP Blocks", "DSPs"))
    with pytest.raises(FloorplanError, match="utilization row load_0"):
        pm.parse_tasks(rpt.replace("| 4000 |", "| n/a |", 1))
    cr = (DATA / "cal" / "floorplan_cr.tsv").read_text().splitlines()
    bad = tmp_path / "cr.tsv"
    bad.write_text("\n".join(cr[:3] + ["X9Y9\tSLR0"]) + "\n")
    with pytest.raises(FloorplanError, match="row 3 has 2 fields"):
        pm.parse_cr(bad)
    bad.write_text("\n".join(cr[:2] + [cr[2].replace("\t1000\t", "\tlots\t", 1)]) + "\n")
    with pytest.raises(FloorplanError, match="row 2"):
        pm.parse_cr(bad)


def test_no_kernel_cell_means_no_task_areas_even_with_an_old_report(tmp_path):
    """A reading without a kernel cell beside an earlier run's task report: the report is
    not this reading's."""
    out = _copy_cal(tmp_path)
    meta = out / "floorplan_meta.tsv"
    meta.write_text(meta.read_text().replace(f"scope\t{gen.KERNEL_CELL}", "scope\t"))
    assert cal.read(out)["tasks"] == {}
    meta.write_text((DATA / "cal" / "floorplan_meta.tsv").read_text())
    (out / "floorplan_tasks.rpt").write_text("no table\n")
    with pytest.raises(FloorplanError, match="0 task areas read below"):
        cal.read(out)


def test_memory_map_syntax():
    assert pm.parse_memory("HBM=0, DDR[0]=0,DDR[1]=1") == {"HBM": 0, "DDR[0]": 0, "DDR[1]": 1}
    with pytest.raises(FloorplanError, match="MEM=SLR"):
        pm.parse_memory("HBM:0")


# ── calibrate's Vivado run, stubbed ──────────────────────────────────────────────────────


class _Run:
    def __init__(self, output: str):
        self.output, self.returncode = output, 0

    def why(self):
        return ""

    def tail(self, n):
        return self.output


def _stub_vivado(monkeypatch, write, output="AGENTSPARSE_FLOORPLAN_CAL_DONE\n", seen=None):
    """Vivado replaced: ``write(outdir)`` writes what the Tcl would; ``seen`` collects the
    files present when it started and the slot it was given."""
    from agentsparse.hwtools import launch, site, slots

    @contextlib.contextmanager
    def slot(tool, **kw):
        if seen is not None:
            seen.setdefault("slots", []).append((kw.get("kind"), kw.get("mem_gb")))
        yield None

    def vivado(tcl, tclargs, **kw):
        out = Path(tclargs[1])
        if seen is not None:
            seen.setdefault("present", []).append(sorted(p.name for p in out.iterdir()))
            seen.setdefault("args", []).append(list(tclargs))
        write(out, tclargs)
        return _Run(output)
    monkeypatch.setattr(slots, "vendor_slot", slot)
    monkeypatch.setattr(site, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(launch, "vivado", vivado)


def _dcp(tmp_path: Path, shell: str | None = gen.SHELL) -> Path:
    dcp = tmp_path / "link" / "_x" / "link" / "vivado" / "impl_1" / "routed.dcp"
    dcp.parent.mkdir(parents=True)
    dcp.write_bytes(b"x")
    if shell:
        (tmp_path / "link" / "k.xclbin.info").write_text(
            f"Hardware Platform (Shell) Information\n   Platform VBNV:          {shell}\n")
    return dcp


def _write_cal(out: Path, args) -> None:
    for f in (DATA / "cal").iterdir():
        (out / f.name).write_text(f.read_text().replace(gen.SHELL, args[4]))


def test_calibrate_removes_an_earlier_runs_files_first(tmp_path, monkeypatch):
    seen: dict = {}
    _stub_vivado(monkeypatch, _write_cal, seen=seen)
    out = _copy_cal(tmp_path)  # an earlier reading in the same directory
    res = cal.run(_dcp(tmp_path), out, scope="level0_i/ulp/k/inst")
    assert seen["present"] == [[]]  # Vivado started on an empty directory
    assert seen["args"][0][4] == gen.SHELL  # the shell read beside the link
    assert res["platform"]["shell"] == gen.SHELL


def test_calibrate_reads_the_tcls_failure_and_scope_markers(tmp_path, monkeypatch):
    dcp = _dcp(tmp_path)
    _stub_vivado(monkeypatch, _write_cal, output="AGENTSPARSE_FLOORPLAN_FAILED tasks: boom\n"
                 "AGENTSPARSE_FLOORPLAN_CAL_DONE\n")
    with pytest.raises(FloorplanError, match="could not write: tasks: boom"):
        cal.run(dcp, tmp_path / "o1", scope="level0_i/ulp/k/inst")
    _stub_vivado(monkeypatch, lambda out, a: None, output="AGENTSPARSE_FLOORPLAN_NOSCOPE x\n")
    with pytest.raises(FloorplanError, match="no kernel cell for scope"):
        cal.run(dcp, tmp_path / "o2", scope="level0_i/ulp/k/inst")
    _stub_vivado(monkeypatch, _write_cal, output="ERROR: something\n")
    with pytest.raises(FloorplanError, match="Vivado could not read"):
        cal.run(dcp, tmp_path / "o3", scope="level0_i/ulp/k/inst")


def test_calibrate_needs_the_shell(tmp_path, monkeypatch):
    _stub_vivado(monkeypatch, _write_cal)
    with pytest.raises(FloorplanError, match="give --shell"):
        cal.run(_dcp(tmp_path, shell=None), tmp_path / "o", scope="level0_i/ulp/k/inst")
    res = cal.run(_dcp(tmp_path / "b", shell=None), tmp_path / "o2",
                  scope="level0_i/ulp/k/inst", shell="given_shell_1")
    assert res["platform"]["shell"] == "given_shell_1"


def test_the_shell_is_read_from_the_links_command_line(tmp_path):
    dcp = _dcp(tmp_path, shell=None)
    f = tmp_path / "link" / "_x" / "link" / "int" / "systemDiagramModel.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"cmd": "v++ -l -t hw --platform /opt/p/' + U280 + '.xpfm --config x"}')
    assert cal.shell_of_link(dcp) == U280


def test_calibrate_stores_the_memory_map(tmp_path, capsys):
    """--read-only needs no checkpoint (it reads the one the Tcl recorded) and the summary
    names it (two items of the first outside use of solve)."""
    from agentsparse.cli import main

    out = _copy_cal(tmp_path)
    assert main(["floorplan", "calibrate", "--out", str(out), "--read-only",
                 "--memory", gen.MEMORY]) == 0
    model = pm.load(out / "platform.json")
    assert model["memory"] == pm.parse_memory(gen.MEMORY) and model["shell"] == gen.SHELL
    text = capsys.readouterr().out
    assert f"calibrate: {gen.CAL_DCP} ({gen.PART}, shell {gen.SHELL})" in text
    assert main(["floorplan", "calibrate", "--out", str(tmp_path / "x")]) == 2


def test_both_checkpoint_readings_size_their_slot_from_the_checkpoint(tmp_path, monkeypatch):
    """A routed checkpoint of a large link peaked at 16.9 GB in Vivado, killed under the
    impl kind's 16 GB: asp fit link declares the memory its checkpoint needs
    (fit.checkpoint_mem_gb) and asp floorplan calibrate the same, as a link-kind
    job."""
    seen: dict = {}

    def write(out, args):
        if len(args) == 4:  # fit_link.tcl
            (out / "phys_scope.txt").write_text(args[2] + "\n")
        else:
            _write_cal(out, args)
    _stub_vivado(monkeypatch, write, output="AGENTSPARSE_FIT_LINK_DONE\n"
                 "AGENTSPARSE_FLOORPLAN_CAL_DONE\n", seen=seen)
    dcp = _dcp(tmp_path)
    fit.calibrate(dcp, tmp_path / "fit", scope="level0_i/ulp/k/inst")
    cal.run(dcp, tmp_path / "cal", scope="level0_i/ulp/k/inst")
    mem = fit.checkpoint_mem_gb(dcp)
    assert seen["slots"] == [("impl", mem), ("link", mem)]


# ── the model: one (part, shell) per file ────────────────────────────────────────────────


def _phys(shift: int = 0, per: int = 1) -> dict:
    """A link's physical picture (fit.read_phys's shape) of a three-SLR platform: SLR s
    the clock-region rows s*per .. s*per+per-1 of column ``shift`` (and of column 1 with
    per = 2, gen.py's layout), the platform holding one slice and one RAMB in its first
    clock region. ``shift`` moves the ranges (another shell's layout)."""
    pblocks = [{"name": "pblock_dynamic_region", "parent": "ROOT", "cells": 0,
                "ranges": ["CLOCKREGION_X0Y0:CLOCKREGION_X0Y2"]}]
    regions, other = {}, {}
    x1 = shift + (1 if per == 2 else 0)
    for s in range(3):
        y0, y1 = s * per, s * per + per - 1
        pblocks.append({"name": f"pblock_dynamic_SLR{s}", "parent": "pblock_dynamic_region",
                        "cells": 0,
                        "ranges": [f"CLOCKREGION_X{shift}Y{y0}:CLOCKREGION_X{x1}Y{y1}"]})
        cr = f"X{shift}Y{y0}"
        regions[cr] = {"slr": f"SLR{s}", "scope": {}, "other": {},
                       "sites": {"dynamic_slices": 100}}
        other[f"SLICE_X{s}Y0"] = {"region": cr, "lut": 4}
        other[f"RAMB36_X{s}Y0"] = {"region": cr, "bram": 1}
        other[f"SLICE_X{s}Y1"] = {"region": cr, "ff": 1}  # a stray flop
    return {"pblocks": pblocks, "regions": regions, "other_sites": other,
            "part": gen.PART, "dcp": "link.dcp", "clock_uncertainty_ns": 0.06}


def test_a_fit_link_gives_every_dynamic_region():
    """asp fit link --write-region read pblock_dynamic_SLR0 alone (fit.region_from_link's
    default); the platform model it writes holds every SLR's region, each with the
    platform's sites in its own clock regions only, and names its shell."""
    model = fit.platform_from_link(_phys(), gen.SHELL)
    assert sorted(model["regions"]) == ["SLR0", "SLR1", "SLR2"]
    for s in range(3):
        r = model["regions"][f"SLR{s}"]
        assert r["slr"] == s and r["pblock"] == f"pblock_dynamic_SLR{s}"
        assert r["prohibit"] == [f"RAMB36_X{s}Y0", f"SLICE_X{s}Y0"]
        assert r["free_lut"] == 8 * (100 - 1) and r["from"] == "link.dcp"
    assert model["default_region"] == "SLR0" and model["shell"] == gen.SHELL
    assert fit.platform_from_link(_phys())["shell"] is None  # written without one


def _write_region(tmp_path, monkeypatch, target, phys, shell=gen.SHELL, dcp=None,
                  read=None):
    """asp fit link <dcp> --write-region target, Vivado's reading stubbed: ``read`` (a
    list) collects one entry per reading, so a test sees whether a refusal came first."""
    def calibrate(*a, **k):
        if read is not None:
            read.append(1)
        return phys
    monkeypatch.setattr(fit, "calibrate", calibrate)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    args = argparse.Namespace(action="link", dcp=str(dcp or tmp_path / "x.dcp"), out=str(out),
                              scope="auto", xclbin=None, depth=4, write_region=str(target),
                              json=True, shell=shell)
    return fitcli.cmd_fit(args)


def test_write_region_settles_the_shell_before_the_read(tmp_path, monkeypatch, capsys):
    """The shell was resolved after Vivado's reading (minutes, a 28 GB slot) and
    its absence refused then. Now: a file that names a shell takes only a reading of it, and
    that is refused before the read; with no shell anywhere the model is written without one,
    with a warning, as before shells were recorded."""
    named = tmp_path / "named.json"
    pm.save(cal.read(DATA / "cal")["platform"], named, merge_into=False)
    read: list = []
    assert _write_region(tmp_path, monkeypatch, named, _phys(per=2), shell=None,
                         read=read) == 2
    assert read == [] and "give --shell " + gen.SHELL in capsys.readouterr().out
    assert _write_region(tmp_path, monkeypatch, named, _phys(per=2), shell="other_1",
                         read=read) == 2
    assert read == []
    # nothing names a shell: written as on next, with a warning, the picture printed
    fresh = tmp_path / "fresh.json"
    assert _write_region(tmp_path, monkeypatch, fresh, _phys(), shell=None, read=read) == 0
    err = capsys.readouterr()
    assert read == [1] and "WARNING: no shell named" in err.err and '"pblocks"' in err.out
    assert pm.load(fresh)["shell"] is None and fit.load_region(f"{fresh}:SLR1")["ranges"]
    # a file written before shells were recorded (the earlier flat format) still takes one
    flat = tmp_path / "flat.json"
    r0 = fit.platform_from_link(_phys())["regions"]["SLR0"]
    flat.write_text(json.dumps({**{k: v for k, v in r0.items() if k != "slr"},
                                "part": gen.PART}))
    assert _write_region(tmp_path, monkeypatch, flat, _phys(), shell=None) == 0
    assert sorted(pm.load(flat)["regions"]) == ["SLR0", "SLR1", "SLR2"]


def test_write_region_reads_the_shell_from_the_links_files(tmp_path, monkeypatch):
    """With no --shell, the shell comes from the link's *.xclbin.info beside the
    checkpoint, and a file written before shells were recorded takes it."""
    dcp = _dcp(tmp_path, shell=gen.SHELL)
    target = tmp_path / "p.json"
    assert _write_region(tmp_path, monkeypatch, target, _phys(), shell=None, dcp=dcp) == 0
    assert pm.load(target)["shell"] == gen.SHELL


def test_shell_is_an_option_of_fit_link_only():
    args = argparse.Namespace(action="run", shell="x")
    assert fitcli.cmd_fit(args) == 2


def test_write_region_writes_every_region_and_keeps_a_calibration(tmp_path, monkeypatch):
    target = tmp_path / "platform.json"
    calib = cal.read(DATA / "cal")["platform"]
    pm.save(calib, target, merge_into=False)
    assert _write_region(tmp_path, monkeypatch, target, _phys()) == 2  # another layout
    assert _write_region(tmp_path, monkeypatch, target, _phys(per=2)) == 0  # gen.py's
    model = pm.load(target)
    assert sorted(model["regions"]) == ["SLR0", "SLR1", "SLR2"]
    assert model["regions"]["SLR1"]["prohibit"] == ["RAMB36_X1Y0", "SLICE_X1Y0"]
    assert model["regions"]["SLR1"]["from"] == "link.dcp"
    assert model["clock_regions"] == calib["clock_regions"]
    assert model["clock_regions_from"] == gen.CAL_DCP
    assert fit.load_region(f"{target}:SLR2")["prohibit"] == ["RAMB36_X2Y0", "SLICE_X2Y0"]
    assert fit.load_region(target)["pblock"] == "pblock_dynamic_SLR0"
    with pytest.raises(fit.FitError, match="no region 'SLR9'"):
        fit.load_region(f"{target}:SLR9")


def test_a_merge_from_another_shell_or_layout_is_refused(tmp_path, monkeypatch):
    """The review's case: a reading of another shell of the same part merged into a
    calibration kept the old SLR2 and the old capacities under the new name."""
    target = tmp_path / "p.json"
    pm.save(cal.read(DATA / "cal")["platform"], target, merge_into=False)
    before = target.read_text()
    assert _write_region(tmp_path, monkeypatch, target, _phys(), shell="other_shell_1") == 2
    assert target.read_text() == before
    with pytest.raises(FloorplanError, match="one file per part and shell"):
        pm.save({"part": gen.PART, "shell": "other_shell_1", "regions": {}}, target)
    with pytest.raises(FloorplanError, match="the part on both sides"):
        pm.save({"part": None, "shell": gen.SHELL, "regions": {}}, target)
    with pytest.raises(FloorplanError, match="another shell's layout"):
        pm.save({"part": gen.PART, "shell": gen.SHELL, "regions": {"SLR1": {
            "pblock": "pblock_dynamic_SLR1", "ranges": ["CLOCKREGION_X5Y5:CLOCKREGION_X5Y5"]}}},
            target)
    # the calibrate command refuses it too, and leaves the file as it was
    from agentsparse.cli import main

    out = _copy_cal(tmp_path)
    assert main(["floorplan", "calibrate", "--out", str(out), "--read-only",
                 "--shell", "other_shell_1", "--platform", str(target)]) == 2
    assert target.read_text() == before


def test_a_merge_keeps_the_files_other_regions(tmp_path):
    target = tmp_path / "p.json"
    pm.save({"part": "p", "shell": "s", "regions": {"SLR0": {"pblock": "a", "ranges": ["r0"]},
                                                     "SLR1": {"pblock": "b", "ranges": ["r1"]}}},
            target, merge_into=False)
    pm.save({"part": "p", "shell": "s", "regions": {"SLR1": {"pblock": "b", "prohibit": ["x"]}}},
            target)
    model = pm.load(target)
    assert sorted(model["regions"]) == ["SLR0", "SLR1"]
    assert model["regions"]["SLR1"] == {"pblock": "b", "ranges": ["r1"], "prohibit": ["x"]}


def test_the_earlier_flat_region_file_is_still_read(tmp_path):
    flat = {"pblock": "pblock_dynamic_SLR0", "ranges": ["CLOCKREGION_X0Y0:CLOCKREGION_X1Y1"],
            "prohibit": ["SLICE_X0Y0"], "clock_uncertainty_ns": 0.05, "part": gen.PART,
            "free_lut": 100}
    p = tmp_path / "old.json"
    p.write_text(json.dumps(flat))
    r = fit.load_region(p)
    assert (r["ranges"], r["prohibit"], r["free_lut"], r["part"]) == (
        flat["ranges"], flat["prohibit"], 100, gen.PART)


def test_the_packaged_u280_model_keeps_its_region_and_names_its_shell():
    """The U280 region file became a platform model: the region asp fit confines to is
    unchanged (25 ranges of pblock_dynamic_SLR0, 2,773 sites, 311,432 free LUT)."""
    r = fit.load_region()
    assert (r["pblock"], len(r["ranges"]), len(r["prohibit"]), r["free_lut"]) == (
        "pblock_dynamic_SLR0", 25, 2773, 311432)
    model = pm.load(fit.REGION_FILE)
    assert model["shell"] == U280 and model["memory_from"]
    assert pm.memory_slr(model, "HBM", 31) == 0 and pm.memory_slr(model, "DDR", 1) == 1


def test_the_packaged_u280_model_holds_the_calibration():
    """The clock regions measured by asp floorplan calibrate on a routed U280 link
    (docs/floorplan.md, the calibration table: these numbers), every region of the shell,
    with their source; no design's names in it (task areas are per design, not shipped)."""
    model = pm.load(fit.REGION_FILE)
    free = pm.slr_free(model)
    assert [free[s]["LUT"] for s in range(3)] == [345382, 350955, 365974]
    assert [pm.slr_sites(model)[s]["LUT"] for s in range(3)] == [379920, 351360, 374880]
    assert sorted(model["regions"]) == ["SLR0", "SLR1", "SLR2"]
    assert "asp floorplan calibrate" in model["clock_regions_from"]
    assert pm.grid(model) == {"cols": 8, "rows": 12, "slrs": 3, "rows_per_slr": 4}
    text = fit.REGION_FILE.read_text()
    assert "/data/" not in text and "/home/" not in text
    import re

    names = set(re.findall(r'"([A-Za-z]\w*_\d+)"', text)) - {U280}
    assert names == set(), names


def test_calibrate_writes_the_model_and_the_areas(tmp_path):
    res = cal.read(DATA / "cal")
    files = cal.write(res, tmp_path)
    assert pm.load(files["platform"])["clock_regions"]["X1Y5"]["slr"] == 2
    assert json.loads(files["tasks"].read_text())["mix_0"]["URAM"] == 1
    text = "\n".join(cal.render(res))
    assert "no memory map" in text  # solve will need it
