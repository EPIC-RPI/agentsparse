"""asp synth --rev (an older revision synthesized from a checkout, the working tree left
alone, the records in the study's own file with that commit as their source) and the
congestion reading of asp synth --impl (Vivado's levels, first-pass overlaps and
windows, recorded). Vivado is a stand-in; the log and report texts are excerpts of the
U280 runs in docs/fit.md."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import test_flow

from agentsparse import cli, results
from agentsparse.flow import fitparse, regress, rev, rtl

DATA = Path(__file__).parent / "data" / "fit"


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = test_flow.study.__wrapped__(tmp_path, monkeypatch)
    (root / ".gitignore").write_text("build/\n")
    regress.Run(root, echo=None, only=["mirror"]).run()  # the committed header
    _git(root, "init", "-q")
    _commit(root, "first")
    return root


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()


def _commit(root: Path, msg: str) -> str:
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)
    return _git(root, "rev-parse", "--short", "HEAD")


def _fake_vivado(monkeypatch, seen: list) -> None:
    """A place and route that leaves the log and congestion report of a congested run."""
    stage = {"wns_ns": -0.2, "timed": True, "route_ok": True,
             "utilization": {"lut": 9, "ff": 2, "dsp": 0, "bram_tiles": 0, "uram": 0}}
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"skipped": True})

    def run(srcs, top, incdirs, clk_mhz, workdir, impl=False, **kw):
        w = Path(workdir)
        w.mkdir(parents=True, exist_ok=True)
        seen.append([Path(s).read_text() for s in srcs if Path(s).name == "unit.sv"][0])
        if impl:
            (w / "vivado.log").write_text((DATA / "router_log.txt").read_text())
            (w / "impl_congestion.rpt").write_text((DATA / "congestion.rpt").read_text())
        return {"ok": True, "synth": stage, "impl": stage if impl else None, "part": "xcfake",
                "clk_mhz": 300.0, "timing": "failed", "timing_met": False}

    monkeypatch.setattr(rtl, "vivado_run", run)


def test_checkout_of_an_older_revision_leaves_the_tree_alone(study):
    old = _git(study, "rev-parse", "--short", "HEAD")
    unit = study / "hw" / "rtl" / "unit.sv"
    unit.write_text(unit.read_text().replace("'0", "'1"))
    new = _commit(study, "second")
    unit.write_text(unit.read_text() + "// an edit not committed\n")
    where, short = rev.checkout(study, "HEAD~1")
    assert short == old and where == study / "build" / "rev" / old
    assert "'0" in (where / "hw" / "rtl" / "unit.sv").read_text()
    assert "not committed" in unit.read_text() and _git(study, "rev-parse", "--short",
                                                         "HEAD") == new
    assert rev.checkout(study, old) == (where, old)  # reused
    (where / "hw" / "rtl" / "unit.sv").write_text("// changed in the checkout\n")
    with pytest.raises(rev.RevError, match="was modified"):
        rev.checkout(study, old)
    with pytest.raises(rev.RevError, match="no-such-rev"):
        rev.checkout(study, "no-such-rev")


def test_asp_synth_rev_records_the_old_commit_into_the_study(study, monkeypatch, capsys):
    old = _git(study, "rev-parse", "--short", "HEAD")
    unit = study / "hw" / "rtl" / "unit.sv"
    unit.write_text(unit.read_text().replace("'0", "'1"))
    _commit(study, "second")
    unit.write_text(unit.read_text() + "// dirty\n")  # the working tree is dirty
    seen: list[str] = []
    _fake_vivado(monkeypatch, seen)
    monkeypatch.chdir(study)
    assert cli.main(["synth", "--impl", "--rev", old]) == 1  # WNS -0.2: timing failed
    assert "'0" in seen[-1] and "// dirty" not in seen[-1]  # the old revision's RTL
    assert f"commit {old}" in capsys.readouterr().out
    recs = results.load(study)
    assert [r["tier"] for r in recs] == ["synth_fpga", "route_fpga"]
    for r in recs:
        assert r["source"]["commit"] == old and r["source"]["dirty"] is False
        assert f"revision {old}, implemented from its checkout build/rev/{old}" in r["note"]
        assert all(a.startswith(f"build/rev/{old}/build/") for a in r["artifacts"])
    route = recs[-1]
    m = {k: v["value"] for k, v in route["metrics"].items()}
    assert m["router_congestion_level"] == 6 and m["router_congested_tiles_pct"] == 2.62
    assert m["route_overlaps_first"] == 202503 and m["placer_congestion_level"] == 6
    assert "router congestion level 6 on 2.62 % of tiles" in route["note"]
    assert "window south" in route["note"] and "k/u_dot 31 %" in route["note"]
    assert any(a.endswith("impl_congestion.rpt") for a in route["artifacts"])
    # nothing was written into the checkout's own records file, nor the tree's sources
    assert not results.load(study / "build" / "rev" / old)
    assert "// dirty" in unit.read_text()


def test_the_working_tree_run_reads_congestion_too(study, monkeypatch):
    seen: list[str] = []
    _fake_vivado(monkeypatch, seen)
    out = regress.Run(study, echo=None, through="route_fpga",
                      only=["mirror", "synth_fpga", "route_fpga"]).run()
    step = out["steps"][-1]
    assert step["data"]["congestion"]["router_level"] == 6
    assert "congestion: router congestion level 6" in step["detail"]


def test_a_quiet_router_says_it_printed_no_table(tmp_path):
    (tmp_path / "vivado.log").write_text((DATA / "calib" / "L4" / "run_log.txt")
                                         .read_text())
    c = fitparse.impl_reading(tmp_path)
    assert c["router_level"] is None and c["placer_level"] == 3
    assert c["overlaps_first"] == 26595 and c["windows"] is None
    assert "router_congestion_level" not in fitparse.impl_metrics(c)
    assert fitparse.impl_metrics(c)["route_overlaps_first"] == (26595, "count")
    assert "printed no initial-congestion table" in fitparse.impl_note(c)
    assert fitparse.impl_reading(tmp_path / "absent") is None


def test_explain_reads_the_reports_of_the_revision(study, monkeypatch, capsys):
    old = _git(study, "rev-parse", "--short", "HEAD")
    where, _ = rev.checkout(study, old)
    monkeypatch.chdir(study)
    assert cli.main(["synth", "explain", "--rev", old]) == 2  # nothing synthesized there yet
    assert str(where / "build") in capsys.readouterr().out
