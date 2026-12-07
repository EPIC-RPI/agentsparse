"""``asp harness sim`` builds in the study's build directory, never in a new directory
under the system's temporary directory per run (834 MB per mem-ctrl
run was left in /tmp), and two runs at once never share their files (``asp regress`` runs
steps in parallel): each run has its own directory
(``sim/harness-<name>/runs/<id>``), compiles its own model there, and when it passed keeps
only the small files its records cite."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse.harness import cli as hcli
from agentsparse.harness.lib import cocotb_run
from agentsparse.results import records as rec_mod
from agentsparse.study import build_root

STUDY = '[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n\n[build]\ndir = "{d}"\n'


def _study(tmp_path, harness=None):
    root = tmp_path / "st"
    root.mkdir()
    text = STUDY.format(d=tmp_path / "builds")
    if harness:
        text += f'\n[harness]\nname = "{harness}"\n'
    (root / "study.toml").write_text(text)
    return root


def test_each_run_has_its_own_directory(tmp_path):
    root = _study(tmp_path)
    args = argparse.Namespace(build_dir=None)
    a = hcli.sim_build_dir(args, root, "mem-ctrl")
    b = hcli.sim_build_dir(args, root, "mem-ctrl")
    base = (tmp_path / "builds" / "sim" / "harness-mem-ctrl").resolve()
    assert not a.temp and a.run != b.run and a.run.parent == b.run.parent == base / "runs"
    assert a.run.is_dir() and base.is_relative_to(build_root(root).resolve())
    # never regress's build/sim/<module>: a harness directory is named harness-<name>
    assert base.name.startswith(hcli.SIM_PREFIX)
    given = hcli.sim_build_dir(argparse.Namespace(build_dir=str(tmp_path / "x")), root,
                               "mem-ctrl")
    assert given.run == (tmp_path / "x").resolve() and not given.temp


def test_a_temporary_build_is_removed_only_when_it_passed(tmp_path):
    sb = hcli.sim_build_dir(argparse.Namespace(build_dir=None), None, "memory-path")
    assert sb.temp and sb.run.is_dir()
    hcli.finish_sim_build(sb, ok=False)
    assert sb.run.is_dir()  # a failing run keeps its build to look at
    hcli.finish_sim_build(sb, ok=True)
    assert not sb.run.exists()


def _fake_run(sb):
    model = sb.run / "u_rd" / "sim_build_mc_sim_top_0123456789ab"
    model.mkdir(parents=True)
    (model / "Vtop").write_bytes(b"x" * 1024)
    (sb.run / "u_rd" / "results.json").write_text("{}")
    (sb.run / "u_rd" / "spec.json").write_text("{}")
    return model


def test_a_passed_run_leaves_no_compiled_model_and_a_failed_run_keeps_it(tmp_path):
    root = _study(tmp_path)
    args = argparse.Namespace(build_dir=None)
    passed, failed = hcli.sim_build_dir(args, root, "mem-ctrl"), hcli.sim_build_dir(
        args, root, "mem-ctrl")
    m_pass, m_fail = _fake_run(passed), _fake_run(failed)
    hcli.finish_sim_build(passed, ok=True)
    hcli.finish_sim_build(failed, ok=False)
    assert not m_pass.exists() and m_fail.is_dir()
    for sb in (passed, failed):  # what the records cite stays either way
        assert (sb.run / "u_rd" / "results.json").is_file()
        assert (sb.run / "u_rd" / "spec.json").is_file()
    given = hcli.sim_build_dir(argparse.Namespace(build_dir=str(tmp_path / "mine")), root,
                               "mem-ctrl")
    m_given = _fake_run(given)
    hcli.finish_sim_build(given, ok=True)
    assert m_given.is_dir()  # a --build-dir the caller gave is left as it is


def test_mem_ctrl_sim_builds_under_the_study(tmp_path, monkeypatch):
    root = _study(tmp_path, "mem-ctrl")
    seen = []

    def fake(jobs, *, overrides=None, build_dir=None, extra_sources=()):
        seen.append(Path(build_dir))
        return {"ok": True, "results": [], "params": {}, "verdict": {}}

    monkeypatch.setattr("agentsparse.harness.mem_ctrl.cli.simulate", fake)
    assert cli.main(["-C", str(root), "harness", "sim", "--no-record"]) == 0
    base = (tmp_path / "builds" / "sim" / "harness-mem-ctrl").resolve()
    assert seen and all(b.is_relative_to(base / "runs") for b in seen)


def test_memory_path_sim_builds_under_the_study(tmp_path, monkeypatch):
    root = _study(tmp_path, "memory-path")
    pts = tmp_path / "pts.json"
    pts.write_text(json.dumps([{"unit": "mp_passthrough", "point": {"beats": 16}}]))
    seen = []

    def fake(jobs, **kw):
        seen.append(Path(kw["build_dir"]))
        return {"ok": True, "results": [], "params": {}, "verdict": {},
                "build_dir": str(kw["build_dir"])}

    monkeypatch.setattr("agentsparse.harness.memory_path.sim.run.simulate", fake)
    assert cli.main(["-C", str(root), "harness", "sim", "--no-record", "--points",
                     str(pts)]) == 0
    base = (tmp_path / "builds" / "sim" / "harness-memory-path").resolve()
    (run,) = seen
    assert run.parent == base / "runs"


AVAILABLE, WHY = cocotb_run.available()


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_two_runs_at_once_each_cite_their_own_results(tmp_path):
    """Two real processes simulate different points of one stream study at once: each
    record cites its own run's directory, whose results hold that record's point and not
    the other's, and neither passed run leaves a compiled model behind."""
    root = _study(tmp_path, "stream")
    procs = []
    for n in (64, 96):
        p = tmp_path / f"pts{n}.json"
        p.write_text(json.dumps([{"unit": "st_passthrough", "point": {"n": n}}]))
        code = ("import sys; from agentsparse import cli; "
                f"sys.exit(cli.main(['-C', {str(root)!r}, 'harness', 'sim', '--points', "
                f"{str(p)!r}]))")
        procs.append(subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True))
        time.sleep(0.5)  # both compiling and simulating at once
    outs = [p.communicate(timeout=1800)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), [o[-2000:] for o in outs]
    rows = [r for r in results.load(root) if r["tier"] == "sim_rtl"]
    assert sorted(r["params"]["n"] for r in rows) == [64, 96]
    runs = {rec_mod.local_path(r["artifacts"][0], root) for r in rows}
    assert len(runs) == 2  # two run directories
    for r in rows:
        run = rec_mod.local_path(r["artifacts"][0], root)
        got = json.loads((run / "st_passthrough" / "results.json").read_text())["results"]
        assert [x["point"]["n"] for x in got] == [r["params"]["n"]]
        assert not list(run.rglob("sim_build_*"))  # passed: its compiled model is gone
