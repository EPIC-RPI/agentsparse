"""``--role`` / ``--variant`` on ``asp harness sim`` and ``asp deploy run``: they relabel
the unit's runs and leave the pass-through baseline alone. The simulator and the card are
mocked (the real kernel simulation is ``tests/test_harness_sim.py``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentsparse import cli, results
from agentsparse.flow import records as flow_records
from agentsparse.harness.memory_path import records
from agentsparse.harness.memory_path.model import config
from agentsparse.harness.memory_path.sim.memory import MEMORY_ENV

P = config.params()
POINTS = [{"unit": "mp_passthrough", "point": {"beats": 64}, "mode": "sink"},
          {"unit": "mp_index_gather", "point": {"pattern": "runs", "n": 32}, "mode": "drain",
           "with_baseline": True}]


def _run(unit: str, role: str, point: dict[str, Any], paired: bool = False,
         preset: str = "hbm_u280") -> dict[str, Any]:
    return {"unit": unit, "role": role, "mode": "sink", "point": point, "paired": paired,
            "bit_exact": True, "mismatches": [], "port_efficiency": 0.5,
            "beats_per_request": 4.0, "gbps": 1.0, "occ_mean": 2.0, "time_us": 1.0,
            "memory_model": {"preset": preset},
            "counters": {"requests": 8, "busy_cycles": 64, "beats_delivered": 32,
                         "occ_max": 4, "out_beats": 32}}


def _runs(preset: str = "hbm_u280") -> list[dict[str, Any]]:
    gather = {"pattern": "runs", "n": 32}
    return [_run("mp_passthrough", "baseline", {"beats": 64}, preset=preset),
            _run("mp_index_gather", "candidate", gather, preset=preset),
            _run("mp_passthrough", "baseline", gather, paired=True, preset=preset)]


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "mp"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "mp"\nflavor = "rtl"\ntop = "u"\n')
    (root / "points.json").write_text(json.dumps(POINTS))
    for name in (flow_records.ENV_ROLE, flow_records.ENV_VARIANT, MEMORY_ENV):
        # set first so the teardown restores it: `--role` exports ASP_ROLE, which would
        # otherwise leak into later tests (and their `asp` subprocesses)
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return root


def _fake_sim(preset: str = "hbm_u280"):
    def simulate(pts, **kw):
        return {"ok": True, "results": _runs(preset), "params": P, "build_dir": "/nowhere",
                "verdict": {"tools": {"verilator": "5"}}}
    return simulate


def _labels(root: Path) -> list[tuple[str, str, str | None]]:
    return [(r["unit"], r["role"], r.get("variant")) for r in results.load(root)]


def test_harness_sim_unlabelled_keeps_harness_roles(study, monkeypatch):
    monkeypatch.setattr("agentsparse.harness.memory_path.sim.run.simulate", _fake_sim())
    assert cli.main(["-C", str(study), "harness", "sim", "--points",
                     str(study / "points.json")]) == 0
    assert _labels(study) == [("mp_passthrough", "baseline", None),
                              ("mp_index_gather", "candidate", None),
                              ("mp_passthrough", "baseline", None)]


def test_harness_sim_labels_only_the_units_runs(study, monkeypatch):
    monkeypatch.setattr("agentsparse.harness.memory_path.sim.run.simulate",
                        _fake_sim("hbm_u280_banks"))
    assert cli.main(["-C", str(study), "harness", "sim", "--points",
                     str(study / "points.json"), "--role", "baseline", "--variant", "dense",
                     "--estimate"]) == 0
    got = _labels(study)
    runs = [g for g in got if g[0] == "mp_index_gather"]
    assert runs and all(g[1:] == ("baseline", "dense") for g in runs)
    assert all(g[1:] == ("baseline", None) for g in got if g[0] == "mp_passthrough")
    # the preset is in every record's point (results.md), sim_rtl and model alike
    recs = results.load(study)
    assert {r["tier"] for r in recs} == {"sim_rtl", "model"}
    assert all(r["params"]["memory"] == "hbm_u280_banks" for r in recs)
    assert {r["tools"]["estimator"] for r in recs if r["tier"] == "model"} == {
        "hbm_pricing:axi3_hbm_pc_256_banks"}


def test_labels_for_rules():
    unit, base = _run("u", "candidate", {}), _run("mp_passthrough", "baseline", {})
    assert records.labels_for(unit, None, None, None) == ("candidate", None)
    assert records.labels_for(unit, "baseline", "v", None) == ("baseline", "v")
    assert records.labels_for(unit, None, "v", "banks") == ("candidate", "v+banks")
    assert records.labels_for(base, "candidate", "v", None) == ("baseline", None)


def test_deploy_run_carries_labels(study, monkeypatch, tmp_path):
    from agentsparse.harness import cli as hcli
    from agentsparse.harness.memory_path.fpga import build
    from agentsparse.hwtools import xrt

    bdir = tmp_path / "deploy"
    bdir.mkdir()
    xclbin = bdir / "mp_krnl.xclbin"
    xclbin.write_bytes(b"\0")
    (bdir / "build.json").write_text(json.dumps(
        {"units": ["mp_passthrough", "mp_index_gather"], "params": P, "clk_mhz": 300}))
    monkeypatch.setattr(build, "status", lambda d: {"xclbin": str(xclbin), "state": "done",
                                                     "achieved_mhz": 300})
    monkeypatch.setattr(hcli, "_xrt_setup", lambda: "/dev/null")
    monkeypatch.setattr(xrt, "check", lambda: {"version": "test"})
    from agentsparse.hwtools import launch
    from agentsparse.hwtools import xclbin as xb

    # the record now reads the bitstream's identity (results.card_identity): the stand-in
    # has no .xclbin.info, so keep xclbinutil from being started on it
    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    runs = _runs()

    def fake_shell(script, **kw):  # the card host command of each point (launch.shell)
        unit = script.split("--unit ")[1].split()[0]
        mine = [r for r in runs if r["unit"] == unit and not r["paired"]][:1]
        if "--with-baseline" in script:
            mine.append(runs[2])
        line = json.dumps({"ok": True, "clk_mhz": 300, "runs": mine})
        return launch.Run(tool="bash", cmd=["bash", "-c", script], returncode=0,
                          stdout=f"RESULT {line}\n")

    monkeypatch.setattr(hcli.launch, "shell", fake_shell)
    assert cli.main(["-C", str(study), "deploy", "run", "--points", str(study / "points.json"),
                     "--build-dir", str(bdir), "--variant", "v7"]) == 0
    assert _labels(study) == [("mp_passthrough", "baseline", None),
                              ("mp_index_gather", "candidate", "v7"),
                              ("mp_passthrough", "baseline", None)]
    assert {r["tier"] for r in results.load(study)} == {"fpga"}
