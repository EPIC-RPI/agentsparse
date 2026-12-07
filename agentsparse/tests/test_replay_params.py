"""Replay harness: parameterised cells, the starter, several cells per run, cost scopes,
the twin-import convention and ``asp replay eval`` (with a stand-in injector)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.replay import accuracy, cli, report, starter
from agentsparse.harness.replay import capture as cap
from agentsparse.harness.replay import run as rr
from agentsparse.harness.replay.model import config

SIM_OK, SIM_WHY = rtlcheck.sim_available()
needs_sim = pytest.mark.skipif(not SIM_OK, reason=SIM_WHY or "simulator absent")

STUDY_TOML = """[study]
name = "rp-test"
visibility = "open"
flavor = "rtl"
top = "x"
package = "0"

[target]
clk_mhz = 300

[harness]
name     = "replay"   # set by asp new
baseline = "none"
"""


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "st"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY_TOML)
    (root / "walkthrough.md").write_text("# Walkthrough\n")
    out = starter.init(root, "mul_lsb")
    assert not out["kept"]
    return root


@pytest.fixture
def capture(tmp_path):
    return cap.write_synthetic(tmp_path / "cap", "lin", samples=3, n_in=64, n_out=8, seed=2)


def test_starter_writes_a_study_cell(study):
    toml = (study / "study.toml").read_text()
    assert 'name     = "replay"' in toml and 'baseline = "mul_exact"' in toml
    assert 'cell     = "hw/rtl/mul_lsb.toml"' in toml and 'top = "mul_lsb"' in toml
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    c = cells.load(side)
    assert c.tunable == ("T",) and c.point == {"T": 2}
    assert cells.check(c) == []
    assert "## mul_lsb" in (study / "walkthrough.md").read_text()
    assert (study / "captures" / "synthetic.capture.json").is_file()
    # its golden tests pass as written
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(study / "model"), str(Path(cells.__file__).parents[3])])}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(study / "model")], cwd=study, env=env, capture_output=True,
                          text=True)
    assert proc.returncode == 0, proc.stdout[-2000:]


def test_bind_takes_values_from_a_parameter_set(study):
    c = cells.load(study / "hw" / "rtl" / "mul_lsb.toml")
    d = c.bind({"T": 4, "W": 8, "OTHER": 1})
    assert d.point == {"T": 4} and d.label == "mul_lsb[T=4]" and d.slug == "mul_lsb_T4"
    a, b = cells.all_pairs(d)
    assert (d.numerical(a, b) == c.twin(a, b, T=4)).all()
    assert c.point == {"T": 2}  # binding returns a new cell
    with pytest.raises(cells.CellError, match="integer"):
        c.bind({"T": "x"})


def test_params_from_reads_another_name(study, tmp_path):
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    text = side.read_text().replace("[params]", 'params_from = { T = "CUT" }\n\n[params]')
    alt = study / "hw" / "rtl" / "mul_lsb_alt.toml"
    alt.write_text(text)
    c = cells.load(alt)
    assert c.bind({"CUT": 5, "T": 1}).point == {"T": 5}


def test_drift_check_wants_module_parameters_in_the_sidecar(study):
    rtl = study / "hw" / "rtl"
    side = (rtl / "mul_lsb.toml").read_text()
    (rtl / "mul_lsb.toml").write_text(side.replace("T = 2\n", ""))
    cells._load.cache_clear()
    problems = " | ".join(cells.check(rtl / "mul_lsb.toml"))
    assert "module parameter T is not in the sidecar [params]" in problems
    (rtl / "mul_lsb.toml").write_text(side)
    twin = (study / "model" / "mul_lsb.py").read_text()
    renamed = twin.replace("T: int = 2", "t_: int = 2").replace("> T)", "> t_)")
    (study / "model" / "mul_lsb.py").write_text(renamed.replace("<< T", "<< t_"))
    cells._load.cache_clear()
    sys.modules.pop("mul_lsb", None)
    problems = " | ".join(cells.check(rtl / "mul_lsb.toml"))
    assert "does not take the cell parameters ['T']" in problems
    (study / "model" / "mul_lsb.py").write_text(twin)
    cells._load.cache_clear()
    sys.modules.pop("mul_lsb", None)


def test_twin_import_is_module_function_with_search_dirs(study):
    ref, search = cells.twin_import(study / "hw" / "rtl" / "mul_lsb.toml")
    assert ref == "mul_lsb:numerical"
    assert search[0] == study / "model"
    # the older file form becomes the same convention
    fix = Path(__file__).parent / "fixtures" / "replay" / "cells" / "wide_mul.toml"
    ref, search = cells.twin_import(fix)
    assert ref == "wide_mul:numerical" and search[0] == fix.parent
    assert cells.twin_import("mul_trunc6") == (
        "agentsparse.harness.cells.model.mul_trunc6:numerical", [])


def test_wrapper_passes_cell_parameters():
    text = config.cell_wrapper_sv("mul_lsb", 0, {"T": 4, "C": 3})
    assert ".W(W),\n      .T(4),\n      .C(3)\n" in text and "at T = 4, C = 3" in text
    assert ".W(W)\n" in config.cell_wrapper_sv("mul_exact", 0)


def test_cli_through_is_the_run_tuple():
    assert cli.THROUGH == rr.THROUGH


def test_points_one_run_per_grid_point_baseline_once(study, capture, tmp_path):
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    out = rr.run([side, "mul_udm"], capture, build_dir=tmp_path / "b", study_dir=study,
                 n=64, m=8, samples=3, through="model",
                 points=[{"T": 0}, {"T": 2}, {"T": 4}])
    assert set(out["cells"]) == {"mul_lsb[T=0]", "mul_lsb[T=2]", "mul_lsb[T=4]", "mul_udm",
                                 "mul_exact"}
    rows = results.load(study)
    exact = [r for r in rows if r["variant"] == "mul_exact" and r["params"]["SCOPE"] == "cell"]
    # recorded once per candidate point it stands for: T=0, T=2, T=4 and the point of mul_udm
    assert sorted(json.dumps(r["params"].get("T")) for r in exact) == ["0", "2", "4", "null"]
    assert all(r["role"] == "baseline" for r in exact)
    pairs = results.vs_baseline(rows, "wce", tier="model")
    got = {(r["variant"], r["params"].get("T")): (r["candidate"], r["baseline"]) for r in pairs}
    assert got[("mul_lsb", 4)] == (15, 0) and got[("mul_lsb", 0)] == (0, 0)
    assert ("mul_udm", None) in got
    tab = report.table(rows)
    assert "| mul_lsb | T=4 | candidate |" in tab
    assert tab.count("| mul_exact |") == 1


def test_cli_run_takes_several_cells_and_a_grid(study, monkeypatch, capsys):
    monkeypatch.chdir(study)
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["replay", "run", "--cell", "hw/rtl/mul_lsb.toml", "mul_trunc6",
                              "--grid", "T=1,3", "--through", "model", "--n", "64",
                              "--m", "8", "--samples", "3", "--build", "build/rp"])
    assert args.func(args) == 0
    tab = capsys.readouterr().out
    assert "| mul_lsb | T=1 |" in tab and "| mul_lsb | T=3 |" in tab and "mul_trunc6" in tab
    rows = results.load(study)
    assert {r["params"].get("T") for r in rows if r["variant"] == "mul_lsb"} == {1, 3}


def test_set_reaches_the_cell_through_the_study_params(study, monkeypatch):
    monkeypatch.chdir(study)
    ns = argparse.Namespace(set=["T=5"], grid=None)
    pts = cli.points(ns, cli._study())
    assert pts == [{"W": 8, "T": 5}]
    ns = argparse.Namespace(set=None, grid=["T=0,6"])
    assert [p["T"] for p in cli.points(ns, cli._study())] == [0, 6]


def test_cost_scopes_and_absent_tools(study, capture, tmp_path, monkeypatch):
    monkeypatch.setattr(rtlcheck, "sim_available", lambda: (False, "verilator not found"))
    monkeypatch.setattr(rr, "tool_path", lambda name: None)
    from agentsparse import asic

    monkeypatch.setattr(asic, "route", lambda *a, **k: {"ok": False, "skipped": True,
                                                        "error": "no platform"})
    out = rr.run(study / "hw" / "rtl" / "mul_lsb.toml", capture, build_dir=tmp_path,
                 n=64, m=8, through="asic-route")
    steps = out["cells"]["mul_lsb[T=2]"]
    for sc in ("cell", "datapath", "core"):
        assert steps[f"fpga_{sc}"]["skipped"] and steps[f"asic_{sc}"]["skipped"]
        assert steps[f"route_{sc}"]["skipped"] == "no platform"
    assert out["ok"]
    with pytest.raises(ValueError, match="cost scopes"):
        rr.run("mul_udm", capture, build_dir=tmp_path, scopes=("lanes",))


def test_scope_design_datapath_has_no_rams(study, tmp_path):
    c = cells.load(study / "hw" / "rtl" / "mul_lsb.toml", {"T": 3})
    srcs, top, incs, p = rr.scope_design(c, "datapath", tmp_path / "w", None)
    assert top == "replay_datapath" and not any("asp_ram" in s.name for s in srcs)
    assert ".T(3)" in (incs[0] / "replay_cell.sv").read_text()
    assert incs[1] == study / "hw" / "rtl" / "gen"
    srcs, top, _, p = rr.scope_design(c, "core", tmp_path / "w", None, asic=True)
    assert top == "replay_core" and p["WT_AW"] == rr.ASIC_CORE_OVERRIDES["WT_AW"]
    wrap = rr.scope_design(c, "cell", tmp_path / "w", None)[0][1].read_text()
    assert "mul_lsb #(.W(8), .T(3)) u_cell" in wrap


FAKE_TMI = '''import json, os, sys
args = sys.argv[1:]
label = args[args.index("--label") + 1]
out = args[args.index("--output-dir") + 1]
specs = [args[i + 1] for i, a in enumerate(args) if a == "--spec"]
spec = json.load(open(specs[-1]))
cell = spec["arithmetic"]["cell"]
ppl = 10.0
if cell != "exact":
    import importlib
    mod, fn = cell.split(":")
    f = getattr(importlib.import_module(mod), fn)
    ppl += float(f(7, 3, **spec["arithmetic"].get("params", {}))) / 100
doc = {"results": {"wikitext": {"word_perplexity,none": ppl}},
       "_run_meta": {"model": "m", "limit": 2, "max_length": 64, "torch_model_injector": "x"},
       "argv": args}
os.makedirs(out, exist_ok=True)
json.dump(doc, open(os.path.join(out, label + ".json"), "w"))
'''


def _fake_rtl_check(c, build_dir, **kw):
    """A passing twin-against-RTL verdict without a simulator: these tests are about what
    the eval runs and records; the check itself is tested in test_replay_exact_label.py
    (the accuracy link requires one)."""
    from agentsparse.harness.cells import rtlcheck

    return {"ok": True, "digest": rtlcheck.check_digest(c), "tools": {},
            "summary": {"vectors": 65536, "mismatches": 0}}


def test_eval_runs_the_injector_with_the_twin_on_its_path(study, tmp_path, monkeypatch):
    monkeypatch.setattr(cells, "rtl_check", _fake_rtl_check)
    fake = tmp_path / "fake_tmi.py"
    fake.write_text(FAKE_TMI)
    monkeypatch.setenv("ASP_TMI", f"{sys.executable} {fake}")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    rec = rr.Recorder(study)
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    out = accuracy.evaluate(rec, [side], [{"T": 0}, {"T": 2}], model="m", include=["*lin"],
                            layers=["3"], out_dir=tmp_path / "ev", echo=None)
    assert out["ok"], out["runs"]
    rows = [r for r in results.load(study) if r["link"] == "accuracy"]
    by = {(r["variant"], r["role"], r["params"]["T"]): r for r in rows}
    assert set(by) == {("mul_lsb", "candidate", 0), ("mul_lsb", "candidate", 2),
                       ("mul_exact", "baseline", 0), ("mul_exact", "baseline", 2)}
    assert by[("mul_lsb", "candidate", 2)]["metrics"]["ppl"]["value"] == pytest.approx(10.2)
    assert all(r["params"]["LAYERS"] == "3" for r in rows)
    spec = json.loads(Path(out["runs"][1]["spec"]).read_text())
    assert spec["arithmetic"] == {"cell": "mul_lsb:numerical", "params": {"T": 2}}
    base = next(r for r in out["runs"] if r["baseline"])
    assert "--cell-target" not in base["cmd"]
    cand = next(r for r in out["runs"] if not r["baseline"])
    assert cand["cmd"][cand["cmd"].index("--cell-target") + 1] == "*layers.3.*"
    pairs = results.vs_baseline(rows, "ppl", tier="eval")
    assert {r["params"]["T"]: r["ratio"] for r in pairs} == {0: pytest.approx(1.021),
                                                            2: pytest.approx(1.02)}


def test_eval_dry_run_records_and_writes_nothing(study, tmp_path):
    rec = rr.Recorder(study)
    lines: list[str] = []
    before = (study / "results" / "records.jsonl").read_text() if (
        study / "results" / "records.jsonl").exists() else ""
    out = accuracy.evaluate(rec, ["mul_trunc6"], [{}], model="m", include=["*lin"],
                            out_dir=tmp_path / "ev", dry_run=True, echo=lines.append)
    assert out["ok"] and not out["records"] and len(lines) == 4  # command + spec, twice
    assert not (tmp_path / "ev").exists()  # no specification file, no directory
    assert not Path(out["runs"][0]["spec"]).exists()
    assert "agentsparse.harness.cells.model.mul_trunc6:numerical" in json.dumps(
        out["runs"][0]["spec_content"])
    assert "(dry run: not written)" in lines[1]
    after = (study / "results" / "records.jsonl").read_text() if (
        study / "results" / "records.jsonl").exists() else ""
    assert after == before


def test_eval_documents_never_collide_and_state_the_scoring_dtype(study, tmp_path,
                                                                  monkeypatch):
    monkeypatch.setattr(cells, "rtl_check", _fake_rtl_check)
    fake = tmp_path / "fake_tmi.py"
    fake.write_text(FAKE_TMI.replace('"torch_model_injector": "x"',
                                     '"torch_model_injector": "x", "softmax_dtype": "float32"'))
    monkeypatch.setenv("ASP_TMI", f"{sys.executable} {fake}")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    lines: list[str] = []

    def run(limit):
        return accuracy.evaluate(rr.Recorder(study), [side], [{"T": 2}], model="m",
                                 include=["*lin"], layers=["3"], limit=limit,
                                 out_dir=tmp_path / "ev", echo=lines.append)

    a, b, c = run(2), run(4), run(2)
    base = [next(r for r in o["runs"] if r["baseline"])["label"] for o in (a, b, c)]
    assert base[0].startswith("mul_exact-exact-") and base[0] != base[1]  # other settings
    assert base[2] == base[0] + "-2"  # same settings again: the first document is kept
    assert any("exists (an earlier run with this configuration)" in x for x in lines)
    docs = sorted(p.name for p in (tmp_path / "ev").glob("*.json"))
    assert len(docs) == 6
    rows = [r for r in results.load(study) if r["link"] == "accuracy"]
    assert all(r["workload"].endswith(":logprob=float32") for r in rows)
    assert all(r["tools"]["logprob"] == "float32" and r["tools"]["torch_model_injector"]
               == "x" for r in rows)
    pairs = results.vs_baseline(rows, "ppl", tier="eval")
    assert pairs and all(p["baseline_id"] for p in pairs)


@needs_sim
def test_parameterised_cell_rtl_matches_its_twin_at_two_points(study, tmp_path):
    side = study / "hw" / "rtl" / "mul_lsb.toml"
    for t in (0, 5):
        v = cells.rtl_check(cells.load(side, {"T": t}), tmp_path)
        assert v["ok"], v.get("log_tail")
        assert v["summary"]["params"] == {"T": t} and v["summary"]["mismatches"] == 0


@needs_sim
def test_core_and_datapath_with_a_parameterised_cell(study, capture, tmp_path):
    c = cells.load(study / "hw" / "rtl" / "mul_lsb.toml", {"T": 3})
    arrays, _ = cap.load(capture)
    p = config.params()
    job = cap.cut(cap.quantize(arrays), samples=2, n=64, m=8, lanes=int(p["LANES"]),
                  limits=rr.golden.limits(p))
    v = rr.simulate_core(c, job, tmp_path)
    assert v["ok"], v.get("log_tail")
    want = rr.golden.replay(c.numerical, job["xs"], job["w"], p)
    assert not np.array_equal(want, rr.golden.replay(cells.load("mul_exact").numerical,
                                                     job["xs"], job["w"], p))


def test_harness_init_dispatches_on_the_study_harness(tmp_path, monkeypatch, capsys):
    from agentsparse.harness import cli as hcli

    root = tmp_path / "st2"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY_TOML)
    monkeypatch.chdir(root)
    parser = argparse.ArgumentParser()
    hcli.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["harness", "init", "mul_x"])
    assert args.func(args) == 0
    assert (root / "hw" / "rtl" / "mul_x.toml").is_file()
    assert "asp replay run" in capsys.readouterr().out


def test_cost_step_pools_follow_the_host_limits(study, tmp_path, monkeypatch):
    """The replay cost step sizes its Vivado and ASIC thread pools from the host-wide
    limits (ASP_VENDOR_JOBS, ASP_ASIC_JOBS). It takes no asic slot around asic.route:
    route takes one itself once the platform is found, so a host without ASAP7 (or a
    mocked route) never queues on the slot locks."""
    from agentsparse.hwtools import site as site_mod
    from agentsparse.hwtools import slots

    site = tmp_path / "site.json"
    site.write_text(json.dumps({"job_slots_dir": str(tmp_path / "slots")}))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(site))
    site_mod.load_site.cache_clear()
    monkeypatch.setenv("ASP_VENDOR_JOBS", "1")
    monkeypatch.setenv("ASP_ASIC_JOBS", "3")
    widths = []

    class Pool(rr.ThreadPoolExecutor):
        def __init__(self, n):
            widths.append(n)
            super().__init__(n)

    monkeypatch.setattr(rr, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(rr, "fpga_cost", lambda *a, **k: {"ok": None})
    monkeypatch.setattr(rr, "asic_synth_cost", lambda *a, **k: {"ok": None})
    held = []

    def fake_route(*a, **k):
        held.append(slots.in_use("asic"))
        return {"ok": None, "skipped": True}

    import agentsparse.asic as asic_pkg

    monkeypatch.setattr(asic_pkg, "route", fake_route)
    c = cells.load(study / "hw" / "rtl" / "mul_lsb.toml", {"T": 3})
    out = {"cells": {c.label: {}}}
    rr._cost([c], tmp_path / "b", 300.0, None, out, {}, None, rr.Recorder(study), None,
             depth=rr.THROUGH.index("asic-route"), asic=True, scopes=("cell", "datapath"))
    assert widths == [1, 2]  # vendor limit 1; asic limit 3 but only two jobs
    assert held == [0, 0]  # no slot held outside asic.route
    site_mod.load_site.cache_clear()
