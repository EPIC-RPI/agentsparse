"""Our RTL as a task of a TAPA graph, end to end with the TAPA on this host (site key
``tools.tapa``; skipped where it is absent: the ci and hosted phases hide it).

The graph (``tests/data/tapa_flow``): HLS producer, the library cell ``asp_fifo`` as a
detached custom-RTL task (``asp export rtl --wrap tapa --detached``), an HLS framer, a small
stream unit with no start/done called for ``cfg_frames`` frames (``--call frames``), an HLS
consumer. TAPA's
software simulation runs the Verilated RTL through the generated task body (``asp export
cmodel --wrap tapa``); its RTL co-simulation runs the packed ``.xo`` (``asp export pack``).
A planted fault (one input bit flipped after the expected output was taken) must fail in
both. 2026-11-27: before, a probe did all of this by hand (a hand-written shell, task
body, placeholder and pack); the framework now writes each piece.

The software-simulation test also runs three kernel calls with each joined RTL task's
model kept across them (``-DASP_SIM_KEEP_STATE``: reset once, as on the card).

Wall time on this host: the software-simulation test about 20 s (export, model build, two
``tapa g++`` builds); the co-simulation test about 2.5 minutes (``tapa compile`` about 40 s, pack
about 22 s, two co-simulations about 30 s each), so it is a vendor test (nightly tier)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.hwtools.site import tool_path

DATA = Path(__file__).parent / "data" / "tapa_flow"
TAPA = tool_path("tapa")
HLS = os.environ.get("XILINX_HLS", "")
GXX = shutil.which("g++", path="/usr/bin") or ""

needs_tapa = pytest.mark.skipif(
    TAPA is None or tool_path("verilator") is None or not GXX
    or not Path(HLS, "include", "ap_int.h").is_file(),
    reason="TAPA (site tools.tapa), Verilator, the system g++ and the HLS headers "
           "(XILINX_HLS) are needed")


def _study(tmp_path: Path) -> Path:
    """A study holding the frames-mode unit ``tst_inc`` (a module with no start/done)."""
    from agentsparse.flow import params as fp

    root = tmp_path / "s"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "model").mkdir()
    shutil.copyfile(DATA / "tst_inc.sv", root / "hw" / "rtl" / "tst_inc.sv")
    (root / "model" / "config.py").write_text(
        "PARAMS = {}\n\nfrom agentsparse.flow.params import finalize\n\nfinalize(globals())\n")
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "tst_inc"\n')
    (root / fp.HEADER["rtl"]).write_text(fp.render("rtl", fp.base(root)))
    return root


def _graph(tmp_path: Path) -> tuple[list[Path], list[Path], Path]:
    """The two RTL tasks exported (inline RTL for the pack, built models for the software
    simulation) and the graph's files: ``fifo_task`` (asp_fifo, detached) and
    ``inc_task`` (tst_inc, called for cfg_frames frames)."""
    from agentsparse.export import cmodel, rtl

    study = _study(tmp_path)
    exps, cms = [], []
    for unit, task, mode, root in (("asp_fifo", "fifo_task", "detached", None),
                                   ("tst_inc", "inc_task", "frames", study)):
        exp, cm = tmp_path / f"exp_{task}", tmp_path / f"cm_{task}"
        m = rtl.export_rtl(unit, exp, root=root, inline_includes=True, wrap="tapa",
                           task=task, wrap_mode=mode)
        assert m["check"]["ok"] and m["wrap"]["mode"] == mode
        c = cmodel.export_cmodel(unit, cm, root=root, wrap="tapa", task=task,
                                 wrap_mode=mode, cxx=GXX, jobs=4)
        assert c["cmodel"]["build"]["ok"], c["cmodel"]["build"].get("error")
        exps.append(exp)
        cms.append(cm)
    g = tmp_path / "g"
    g.mkdir()
    for f in ("kernel.cpp", "host.cpp"):
        shutil.copyfile(DATA / f, g / f)
    return exps, cms, g


def _sim(g: Path, cms: list[Path], keep_state: bool = False) -> Path:
    from agentsparse.export import tapapack

    r = tapapack.sim_build(cms, [g / "kernel.cpp", g / "host.cpp"], g / "sim", tapa=TAPA,
                           cwd=g, keep_state=keep_state)
    assert r.ok, r.output[-2000:]
    return g / "sim"


def _run(g: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PATH": f"{Path(TAPA).parent}:{os.environ.get('PATH', '')}"}
    return subprocess.run([str(g / "sim"), *args], cwd=g, env=env, capture_output=True,
                          text=True, timeout=900)


@needs_tapa
@pytest.mark.sim
def test_tapa_software_simulation_runs_the_rtl_task(tmp_path):
    _, cms, g = _graph(tmp_path)
    _sim(g, cms)  # two Verilated RTL tasks in one software simulation
    good = _run(g)
    assert good.returncode == 0 and "0 differ: PASS" in good.stdout, good.stdout + good.stderr
    bad = _run(g, "--fault")
    assert bad.returncode == 1 and "1 differ: FAIL" in bad.stdout, bad.stdout + bad.stderr
    # three kernel calls back to back, each joined RTL task keeping its model (reset once,
    # as on the card; TAPA's simulations otherwise start every call from reset)
    _sim(g, cms, keep_state=True)
    calls = _run(g, "--calls", "3")
    assert calls.returncode == 0 and "600 words, 0 differ: PASS" in calls.stdout, \
        calls.stdout + calls.stderr
    bad = _run(g, "--calls", "3", "--fault")
    assert bad.returncode == 1 and "1 differ: FAIL" in bad.stdout, bad.stdout + bad.stderr


@needs_tapa
@pytest.mark.vendor
def test_tapa_compile_pack_and_cosimulation_run_the_rtl_task(tmp_path):
    from agentsparse.export import rtl, tapapack
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.slots import vendor_slot

    exps, cms, g = _graph(tmp_path)
    _sim(g, cms)
    work = g / "work"
    with vendor_slot("tapa", kind="hls", procs=4):
        r = launch.run("tapa", ["-w", str(work), "compile", "--top", "FlowTop", "--part-num",
                                "xcu280-fsvh2892-2L-e", "--clock-period", "3.33", "-j", "4",
                                "-f", str(g / "kernel.cpp"), "-o", str(work / "template.xo"),
                                *(x for e in exps for x in ("--cflags", f"-I{e / 'tapa'}"))],
                       exe=TAPA, cwd=g,
                       timeout=1800)
    assert r.ok, r.output[-2000:]
    rep = tapapack.pack(work, exps, g / "kernel.xo", tapa=TAPA)
    assert rep["check"]["ok"] and all(t["form"].startswith("custom-RTL") for t in rep["tasks"])
    with vendor_slot("vivado", kind="synth"):
        good = _run(g, "--bitstream", str(g / "kernel.xo"))
        bad = _run(g, "--bitstream", str(g / "kernel.xo"), "--fault")
    assert good.returncode == 0 and "0 differ: PASS" in good.stdout, good.stdout[-2000:]
    assert bad.returncode == 1 and "1 differ: FAIL" in bad.stdout, bad.stdout[-2000:]
    # a pack from an export of another declaration (another stream name) is refused
    other = tmp_path / "other"
    rtl.export_rtl("asp_fifo", other, inline_includes=True, wrap="tapa", task="fifo_task",
                   wrap_mode="detached", stream_names={"pop": "drain"})
    with pytest.raises(rtl.ExportError, match="ports are not TAPA's"):
        tapapack.pack(work, [other, exps[1]], g / "other.xo", tapa=TAPA)


@needs_tapa
@pytest.mark.sim
def test_a_bundle_runs_as_one_fifo_per_lane_in_software_simulation(tmp_path):
    """A ``[stream x N]`` bundle each way (the study unit ``tst_lanes``, N = 2) exported
    detached: TAPA sees lanes_task with the FIFOs l_0, l_1, m_0, m_1, one source and one
    sink task per lane, and its software simulation steps the Verilated RTL (2026-11-27:
    before, the bundle was one FIFO with a 2-bit valid)."""
    from agentsparse.export import cmodel, rtl

    study = _study(tmp_path)
    shutil.copyfile(DATA / "tst_lanes.sv", study / "hw" / "rtl" / "tst_lanes.sv")
    m = rtl.export_rtl("tst_lanes", tmp_path / "exp", root=study, inline_includes=True,
                       wrap="tapa", task="lanes_task", wrap_mode="detached")
    import json

    wrap = json.loads((tmp_path / "exp" / "wrap.json").read_text())
    assert m["check"]["ok"] and [f["fifo"] for f in wrap["fifos"]] == ["l_0", "l_1", "m_0",
                                                                         "m_1"]
    c = cmodel.export_cmodel("tst_lanes", tmp_path / "cm", root=study, wrap="tapa",
                             task="lanes_task", wrap_mode="detached", cxx=GXX, jobs=4)
    assert c["cmodel"]["build"]["ok"], c["cmodel"]["build"].get("error")
    g = tmp_path / "g"
    g.mkdir()
    shutil.copyfile(DATA / "lanes_kernel.cpp", g / "kernel.cpp")
    shutil.copyfile(DATA / "lanes_host.cpp", g / "host.cpp")
    _sim(g, [tmp_path / "cm"])
    good = _run(g)
    assert good.returncode == 0 and "128 words, 0 differ: PASS" in good.stdout, \
        good.stdout + good.stderr
    bad = _run(g, "--fault")
    assert bad.returncode == 1 and "1 differ: FAIL" in bad.stdout, bad.stdout + bad.stderr


@needs_tapa
@pytest.mark.vendor
def test_a_floorplanned_kernel_with_rtl_tasks_packs_and_cosimulates(tmp_path):
    """tapa compile, asp floorplan apply (a hand-written floorplan over two SLRs: the
    memory tasks in SLR0, the detached library cell, the framer and the frames-call unit
    in SLR1), asp export pack with the two exports, asp floorplan check, co-simulation:
    the documented order is apply, then pack (2026-11-27: pack refused apply's helper
    modules, so a floorplanned kernel with exported units could not be packed)."""
    from agentsparse.export import tapapack
    from agentsparse.floorplan import apply as fp_apply
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.slots import vendor_slot

    exps, cms, g = _graph(tmp_path)
    _sim(g, cms)
    work = g / "work"
    with vendor_slot("tapa", kind="hls", procs=4):
        r = launch.run("tapa", ["-w", str(work), "compile", "--top", "FlowTop", "--part-num",
                                "xcu280-fsvh2892-2L-e", "--clock-period", "3.33", "-j", "4",
                                "-f", str(g / "kernel.cpp"), "-o", str(work / "template.xo"),
                                *(x for e in exps for x in ("--cflags", f"-I{e / 'tapa'}"))],
                       exe=TAPA, cwd=g, timeout=1800)
    assert r.ok, r.output[-2000:]
    fp = {"format": fp_apply.FORMAT_FP, "top": "FlowTop", "hand_written": True,
          "slr": {"Producer_0": 0, "Consumer_0": 0, "fifo_task_0": 1, "Framer_0": 1,
                  "inc_task_0": 1}}
    applied = g / "work_fp"
    rep = fp_apply.apply(work, fp, applied, cell="level0_i/ulp/FlowTop_1/inst", n_slrs=2,
                         ctrl_hs=("inc_task",))
    assert rep["detached_pipelined"] == ["fifo_task_0"]
    assert "inc_task_0" in rep["ctrl_pipelined"] and rep["relays"]
    pk = tapapack.pack(applied, exps, g / "kernel.xo", tapa=TAPA)
    assert pk["check"]["ok"] and pk["floorplan_apply"]
    assert fp_apply.check_xo(applied, g / "kernel.xo") == []
    with vendor_slot("vivado", kind="synth"):
        good = _run(g, "--bitstream", str(g / "kernel.xo"))
        bad = _run(g, "--bitstream", str(g / "kernel.xo"), "--fault")
    assert good.returncode == 0 and "0 differ: PASS" in good.stdout, good.stdout[-2000:]
    assert bad.returncode == 1 and "1 differ: FAIL" in bad.stdout, bad.stdout[-2000:]
