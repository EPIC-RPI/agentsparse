"""The HLS flavour's evidence path as the first real HLS study (a KV writer) found it: one
meaning for synth_fpga (csynth at est_hls), the dossier's tables, the fit record's scope,
the hls "same design" rule, asp doc --check and asp next on an hls study, light vendor
slots, the build directory, the framework under a study, keep-going, the Vivado limit,
the burst table, starter hygiene. No vendor tool is run."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import time
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse import study as study_mod
from agentsparse.dossier import boundary, declared, tradeoff
from agentsparse.flow import hls, params, regress
from agentsparse.hwtools import site as site_mod
from agentsparse.hwtools import slots, vivado
from agentsparse.results import records as rec_mod
from agentsparse.results import table_groups

TEMPLATE = Path(__file__).resolve().parents[2] / "agentsparse-hw-template"


def _rec(tier: str, estimated: bool, metrics: dict, tools: dict, **kw) -> dict:
    r = {"schema": 1, "id": kw.pop("id", "20261124T000000-aaaaaa"),
         "ts": kw.pop("ts", "2026-11-24T00:00:00-0500"), "study": "s", "visibility": "open",
         "unit": kw.pop("unit", "kvw"), "role": kw.pop("role", "candidate"),
         "params": kw.pop("params", {"CODE_LANES": 8}), "harness": "operator", "link": "cost",
         "tier": tier, "estimated": estimated, "ok": True,
         "metrics": {k: {"value": v, "unit": "count"} for k, v in metrics.items()},
         "tools": tools, "source": {"commit": "abc1234", "dirty": False,
                                    "package": kw.pop("package", "0.2.0.dev0+1111111")}}
    r.update(kw)
    return r


# ── 1. csynth's own tier; old records read so ────────────────────────────────────────────


def test_an_old_csynth_record_reads_as_est_hls_and_a_vivado_one_is_untouched(tmp_path):
    old = _rec("synth_fpga", True, {"lut": 31249, "latency_cycles": 72453, "wns_ns": 0.897,
                                    "fmax_mhz": 411}, {"vitis_hls": "v2023.2"})
    viv = _rec("synth_fpga", False, {"lut": 16521, "wns_ns": 1.263}, {"vivado": "2023.2"},
               id="20261124T000001-bbbbbb")
    yosys = _rec("synth_fpga", True, {"lut": 9}, {"yosys": "0.x"}, id="20261124T000002-cccccc")
    path = tmp_path / "results" / "records.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in (old, viv, yosys)))
    a, b, c = results.load(path)
    assert a["tier"] == "est_hls" and a["tools"]["recorded_tier"] == "synth_fpga"
    assert "latency_cycles" not in a["metrics"] and a["metrics"]["latency_max_cycles"]
    assert a["metrics"]["est_fmax_mhz"]["value"] == 411 and "wns_ns" not in a["metrics"]
    assert b["tier"] == "synth_fpga" and b["metrics"]["wns_ns"]["value"] == 1.263
    assert c["tier"] == "synth_fpga"  # a pre-1.0 yosys estimate is the migration's (M3)
    assert path.read_text().count('"synth_fpga"') == 3  # the file is never rewritten


def test_est_hls_is_always_an_estimate():
    from agentsparse.results.validate import problems

    r = _rec("est_hls", False, {"lut": 1}, {"vitis_hls": "x"})

    assert any("estimated must be true" in p for p in problems(r))


class _FakeRec:
    def __init__(self) -> None:
        self.added: list[dict] = []
        self.tools: dict = {}

    def add(self, **kw):
        self.added.append(kw)
        return kw


def test_the_csynth_step_records_est_hls_without_a_measured_latency(tmp_path):
    run = object.__new__(regress.Run)
    run.ctx = {"vitis": {"tools": {"vitis_hls": "v"}, "csynth": {
        "ok": True, "resources": {"LUT": 10, "FF": 20, "DSP": 0, "BRAM_18K": 2, "URAM": 0},
        "estimated_clock_ns": 2.5, "target_clock_ns": 3.333,
        "latency_cycles": {"worst": 404}, "interval_cycles": {"max": 405}, "loops": []}}}
    run.clk_mhz = 300.0
    run.rec = _FakeRec()
    run.build = tmp_path
    run.study = argparse.Namespace(top="kvw")
    step = regress.Step("hls")
    run._hls_synth(step)
    (r,) = run.rec.added
    assert r["tier"] == "est_hls" and r["estimated"] is True
    assert "latency_cycles" not in r["metrics"] and "wns_ns" not in r["metrics"]
    assert "trip-count maximum" in step.detail


def test_asp_synth_on_hls_runs_vivado_on_the_generated_rtl(monkeypatch):
    from agentsparse.flow import cli as flow_cli

    seen: dict = {}
    monkeypatch.setattr(flow_cli, "_run", lambda args, **kw: seen.update(kw) or 0)
    monkeypatch.setattr(study_mod, "load", lambda *a: argparse.Namespace(flavor="hls"))
    args = argparse.Namespace(action="run", from_link=None, impl=True, fmax=True,
                              shell_io=True)
    assert flow_cli.cmd_synth(args) == 0  # refused before (exit 2)
    assert seen["through"] == "route_fpga" and seen["fmax"] and seen["shell_io"]
    assert {"sim_c", "hls", "synth_fpga"} <= set(seen["only"])


# ── 2. dossier ───────────────────────────────────────────────────────────────────────────


def test_a_declared_table_never_averages_an_estimate_with_a_measurement():
    # two estimates of the row (two seeds: replicates; a re-run of one point would be
    # the latest record only) beside a measurement and a fit
    rows = [_rec("est_hls", True, {"lut": 31249}, {"vitis_hls": "v"}, id="a-1",
                 params={"CODE_LANES": 8, "seed": 0}),
            _rec("est_hls", True, {"lut": 31263}, {"vitis_hls": "v"}, id="a-2",
                 params={"CODE_LANES": 8, "seed": 1}),
            _rec("synth_fpga", False, {"lut": 16521}, {"vivado": "v"}, id="a-3"),
            _rec("route_fpga", False, {"lut": 25979}, {"vivado": "v", "fit": "region"},
                 id="a-4")]
    spec = declared.TableSpec("cost", ["lut"], ["CODE_LANES"], link="cost",
                              replicates=["seed"])
    t = declared.build_table(spec, rows)
    by = {r.label: r for r in t.rows}
    assert len(t.rows) == 3
    viv = next(r for k, r in by.items() if "`synth_fpga`" in k)
    assert viv.values["lut"] == 16521 and viv.n == 1
    est = next(r for k, r in by.items() if "est_hls" in k and "(estimated)" in k)
    assert est.n == 2
    assert any("asp fit" in k for k in by)


def test_grouped_tables_keep_estimates_apart():
    rows = [_rec("synth_fpga", True, {"lut": 30000}, {"x": "1"}, id="b-1"),
            _rec("synth_fpga", False, {"lut": 16000}, {"x": "1"}, id="b-2")]
    assert len(table_groups.group(rows, [])) == 2


def test_the_fit_record_is_no_cost_of_the_unit():
    fit = _rec("route_fpga", False, {"lut": 25979, "ff": 25273},
               {"vivado": "v", "fit": "region", "fit_scope": "kernel"})
    assert tradeoff.is_kernel_fit(fit)
    assert boundary._latest_cost([fit], lambda r: True) == []


def test_the_unit_share_of_a_fit_from_the_hierarchy(tmp_path):
    from agentsparse.flow import fitcli

    head = ("| Instance | Module | Total LUTs | Logic LUTs | LUTRAMs | SRLs | FFs | RAMB36 |"
            " RAMB18 | URAM | DSP Blocks |\n")
    rows = ["| op_krnl | (top) | 24267 | 21997 | 1776 | 494 | 25257 | 24 | 0 | 0 | 0 |",
            "|   u_unit2 | op_krnl_eng | 15640 | 1 | 0 | 0 | 16700 | 24 | 0 | 0 | 0 |",
            "|     u_e0 | kvw | 15377 | 13860 | 1024 | 493 | 16512 | 24 | 0 | 0 | 0 |",
            "|       u_core | kvw_gen_kvw | 15377 | 13860 | 1024 | 493 | 16499 | 24 | 0 | 0 |"
            " 0 |"]
    (tmp_path / "route_utilization_hier.rpt").write_text(head + "\n".join(rows) + "\n")
    share = fitcli.unit_share(tmp_path, "kvw")
    assert share["unit_lut"] == (15377, "count") and share["unit_ff"] == (16512, "count")
    assert share["unit_instances"] == (1, "count")
    assert fitcli.unit_share(tmp_path, "nothing") == {}


def test_an_hls_baseline_point_is_the_same_design_when_source_and_directives_are():
    t = {"vivado": "v", "hls_directives_sha256": "d1", "hls_design_sha256": "s1"}
    cand = _rec("synth_fpga", False, {"lut": 1},
                {**t, "hls_rtl_sha256": "r1", "hls_sources_sha256": "p1"})
    base = _rec("synth_fpga", False, {"lut": 1},
                {**t, "hls_rtl_sha256": "r2", "hls_sources_sha256": "p2"}, role="baseline",
                params={"CODE_LANES": 1})
    assert tradeoff.unlike(cand, base, {"CODE_LANES"}) == []
    other = {**base, "tools": {**base["tools"], "hls_design_sha256": "s2"}}
    assert tradeoff.unlike(cand, other, {"CODE_LANES"}) == ["hls_design_sha256 s1 against s2"]


def test_the_design_digest_leaves_out_the_points_header(tmp_path):
    root = tmp_path
    (root / "hw" / "hls" / "gen").mkdir(parents=True)
    (root / "hw" / "hls" / "k.cpp").write_text("int k() { return 0; }\n")
    (root / "hw" / "hls" / "directives.tcl").write_text("# none\n")
    a, b = tmp_path / "a", tmp_path / "b"
    for d, n in ((a, 1), (b, 8)):
        d.mkdir()
        (d / "params.h").write_text(f"#define CODE_LANES {n}\n")
    ia, ib = hls.input_files(root, a), hls.input_files(root, b)
    assert hls._files_digest(ia["sources"]) != hls._files_digest(ib["sources"])
    assert hls._files_digest(ia["own"] + ia["directives"]) == \
        hls._files_digest(ib["own"] + ib["directives"])


# ── 3. asp doc --check on an hls study ─────────────────────────────────────────────────


@pytest.mark.skipif(not (TEMPLATE / "template.toml").is_file(), reason="no template checkout")
def test_the_hls_check_resolves_study_files_stage_names_and_the_wrapper(tmp_path):
    from agentsparse import hwdoc
    from agentsparse.flow import new

    root = tmp_path / "h"
    new.create(root, flavor="hls", template=TEMPLATE, git=False)
    walk = root / "walkthrough.md"
    walk.write_text(walk.read_text() + "\n\nSee `model/config.py`, `contract.md`, "
                    "`hw/rtl/sparsify_hls.sv` and `agentsparse/docs/hwdoc.md`.\n")
    rep = hwdoc.check_study(root)
    texts = [f"{p.where}: {p.text} {p.reason}" for p in rep.problems]
    assert not [t for t in texts if "no file" in t], texts
    assert "sparsify_hls" in rep.modules  # the slot wrapper has a page of its own


# ── 4. asp next on an hls study ─────────────────────────────────────────────────────────


def test_the_hls_top_and_its_wrapper_count_as_the_plans_modules(tmp_path):
    from agentsparse.guide import state

    (tmp_path / "hw" / "hls").mkdir(parents=True)
    (tmp_path / "hw" / "rtl").mkdir(parents=True)
    (tmp_path / "hw" / "hls" / "kvw.cpp").write_text(
        '#include "kvw.h"\nvoid kvw(int a,\n         int b) {\n  pages(a, b);\n}\n')
    (tmp_path / "hw" / "rtl" / "kvw.sv").write_text("module kvw (input logic clk);\n"
                                                    "endmodule\n")
    assert state.hls_parts(tmp_path, "kvw") == ["kvw"]
    s = argparse.Namespace(modules=["pages"], hls_parts=["kvw"])
    assert state.present_modules(s) == {"pages", "kvw"}


def test_an_estimate_shadowed_by_a_measurement_is_no_lost_metric(tmp_path):
    from test_guide import add, make_study

    from agentsparse import guide

    root = make_study(tmp_path)
    rec = results.record(root, link="cost", tier="synth_fpga", estimated=True,
                         metrics={"lut": 9, "wns_ns": 0.9}, tools={"t": "1"},
                         params={"W": 8, "N": 4}, unit="tiny_top")
    results.append(root, rec)
    add(root, "cost", "synth_fpga", {"lut": (7, "count")})
    st = guide.read(root, lint=False)
    assert not st.shadowed


# ── 5. light slots ───────────────────────────────────────────────────────────────────────


@pytest.fixture
def site(tmp_path, monkeypatch):
    path = tmp_path / "site.json"

    def write(**keys):
        path.write_text(json.dumps({"job_slots_dir": str(tmp_path / "slots"), **keys}))
        site_mod.load_site.cache_clear()

    monkeypatch.setenv("AGENTSPARSE_SITE", str(path))
    for env in ("ASP_VENDOR_JOBS", "ASP_LIGHT_JOBS", "ASP_SLOTS_DIR"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("ASP_SLOT_POLICY", "wait")
    monkeypatch.setenv("ASP_SLOT_MEM_GB", "0")  # these tests are about pools, not host memory
    write()
    yield write
    site_mod.load_site.cache_clear()


def _hold_vendor(ready, release) -> None:
    site_mod.load_site.cache_clear()
    with slots.vendor_slot("vivado place and route", stream=io.StringIO()):
        Path(ready).write_text("held")
        deadline = time.monotonic() + 30
        while not Path(release).exists() and time.monotonic() < deadline:
            time.sleep(0.02)


def test_a_csim_does_not_queue_behind_a_place_and_route(site, tmp_path):
    import multiprocessing as mp

    site(vendor_jobs=1, light_jobs=1)
    ready, release = tmp_path / "ready", tmp_path / "release"
    p = mp.get_context("fork").Process(target=_hold_vendor, args=(str(ready), str(release)))
    p.start()
    try:
        deadline = time.monotonic() + 20
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists()
        job = "vitis_hls csim+csynth"
        assert slots.job_pool(job) == "light"
        t0 = time.monotonic()
        with slots.vendor_slot(job, pool=slots.job_pool(job), timeout_s=2, poll_s=0.02):
            pass
        assert time.monotonic() - t0 < 1.5  # took a light slot at once
        heavy = "vitis_hls csim+csynth+cosim"
        with pytest.raises(slots.SlotBusyError), slots.vendor_slot(  # the vendor pool is held
                heavy, pool=slots.job_pool(heavy), timeout_s=0.2, poll_s=0.02,
                stream=io.StringIO()):
            pass
    finally:
        release.write_text("go")
        p.join(30)


def test_the_site_can_reclassify_light_jobs(site):
    site(light_tools=[])
    assert slots.job_pool("vitis_hls csim") == "vendor"
    site(light_tools=["vivado"])
    assert slots.job_pool("vivado") == "light"


# ── 6. build directory ───────────────────────────────────────────────────────────────────


def _toml(root: Path, extra: str = "") -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "study.toml").write_text('[study]\nname = "b"\ntop = "t"\n' + extra)


def test_build_dir_from_study_toml_and_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv(study_mod.BUILD_ENV, raising=False)
    root = tmp_path / "s"
    _toml(root)
    assert study_mod.build_root(root) == root / "build"
    monkeypatch.setenv(study_mod.BUILD_ENV, str(tmp_path / "far"))
    b = study_mod.build_root(root)
    assert b.parent == tmp_path / "far" and b.name.startswith("s-")
    _toml(root, '[build]\ndir = "$HOME_X/b1"\n')
    monkeypatch.setenv("HOME_X", str(tmp_path / "x"))
    assert study_mod.build_root(root) == tmp_path / "x" / "b1"
    assert study_mod.load(root).build_dir == tmp_path / "x" / "b1"


def test_the_site_file_gives_a_build_root_for_every_study(tmp_path, monkeypatch):
    """Found in use (2026-11-27): builds went to <study>/build on a nearly full root disk
    unless a tracked study.toml named a host path or every shell exported ASP_BUILD_DIR.
    The site file's build_root is the host's default: each study gets its own directory
    under it; [build] dir and ASP_BUILD_DIR still win."""
    import json

    from agentsparse.hwtools import site

    monkeypatch.delenv(study_mod.BUILD_ENV, raising=False)
    monkeypatch.delenv(study_mod.NO_SITE_BUILD_ENV, raising=False)
    root = tmp_path / "s"
    _toml(root)
    conf = tmp_path / "site.json"
    conf.write_text(json.dumps({study_mod.SITE_BUILD_KEY: str(tmp_path / "builds")}))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(conf))
    site.load_site.cache_clear()
    try:
        b = study_mod.build_root(root)
        assert b.parent == tmp_path / "builds" and b.name.startswith("s-")
        other = tmp_path / "t"
        _toml(other)
        assert study_mod.build_root(other).parent == b.parent and \
            study_mod.build_root(other) != b  # one directory per study checkout
        monkeypatch.setenv(study_mod.BUILD_ENV, str(tmp_path / "far"))
        assert study_mod.build_root(root).parent == tmp_path / "far"  # the variable wins
        monkeypatch.delenv(study_mod.BUILD_ENV)
        _toml(root, '[build]\ndir = "b1"\n')
        assert study_mod.build_root(root) == root / "b1"  # and study.toml over both
        monkeypatch.setenv(study_mod.NO_SITE_BUILD_ENV, "1")
        assert study_mod.build_root(other) == other / "build"
        monkeypatch.delenv(study_mod.NO_SITE_BUILD_ENV)
        # a relative value or a variable the environment lacks is a
        # site-configuration error, never a directory beside wherever a command runs
        monkeypatch.delenv("NOPE_VAR_UFR", raising=False)
        for bad in ("relbuilds", "$NOPE_VAR_UFR/x"):
            conf.write_text(json.dumps({study_mod.SITE_BUILD_KEY: bad}))
            site.load_site.cache_clear()
            with pytest.raises(study_mod.StudyError, match="is not an absolute path"):
                study_mod.build_root(other)
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        conf.write_text(json.dumps({study_mod.SITE_BUILD_KEY: "~/b"}))
        site.load_site.cache_clear()
        assert study_mod.build_root(other).parent == tmp_path / "home" / "b"
    finally:
        site.load_site.cache_clear()


def test_an_artifact_in_the_outside_build_dir_is_named_build(tmp_path, monkeypatch):
    from agentsparse.flow import records as flow_records

    root = tmp_path / "s"
    _toml(root, f'[build]\ndir = "{tmp_path / "far"}"\n')
    f = tmp_path / "far" / "default" / "sim" / "results.xml"
    f.parent.mkdir(parents=True)
    f.write_text("x")
    assert flow_records._rel(root, f) == "build/default/sim/results.xml"


def test_the_template_ignores_a_build_link():
    if not (TEMPLATE / ".gitignore").is_file():
        pytest.skip("no template checkout")
    lines = (TEMPLATE / ".gitignore").read_text().splitlines()
    assert "build/" in lines and "/build" in lines


# ── 7. the framework under a study ──────────────────────────────────────────────────────


def test_a_pinned_study_refuses_records_of_another_framework(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "b"\ntop = "t"\nframework = "1111111"\n')
    st = study_mod.load(root)
    assert rec_mod.framework_pin(st, "0.2.0.dev0+1111111") == ""
    assert "pins" in rec_mod.framework_pin(st, "0.2.0.dev0+2222222")
    assert "pins" in rec_mod.framework_pin(st, "0.2.0.dev0+1111111.dirty")
    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 1})
    rec["source"]["package"] = "0.2.0.dev0+2222222"
    with pytest.raises(results.RecordError, match="pins"):
        results.append(root, rec)
    rec["source"]["package"] = "0.2.0.dev0+1111111"
    results.append(root, rec)


def test_records_across_framework_commits_are_named():
    from agentsparse.flow import framework

    rows = [_rec("sim_rtl", False, {}, {}, id="c-1", package="0.2.0.dev0+9b8c7d6"),
            _rec("sim_rtl", False, {}, {}, id="c-2", package="0.2.0.dev0+5e6f7a8"),
            _rec("sim_rtl", False, {}, {}, id="c-3", package="0.2.0.dev0")]
    text = framework.spread_text(framework.spread(rows))
    assert "2 framework commits" in text and "9b8c7d6" in text and "5e6f7a8" in text
    assert "without the framework commit" in text
    assert framework.spread_text(framework.spread(rows[:1])) == ""


def test_a_framework_newer_than_the_last_passing_regression_is_flagged(tmp_path,
                                                                       monkeypatch):
    from agentsparse.flow import framework

    root = tmp_path / "s"
    _toml(root)
    framework.write_passed(root, "sim_rtl", "default", "0.2.0.dev0+1111111", "abc", True)
    monkeypatch.setattr(framework, "installed", lambda: "0.2.0.dev0+2222222")
    monkeypatch.setattr(framework, "since", lambda a, b: ["2222222 Merge topic-x: live checks"])
    d = framework.drift(root)
    assert d and d["last"]["package"].endswith("1111111")
    text = " ".join(framework.drift_lines(d))
    assert "2222222 Merge topic-x" in text and "installed now" in text
    monkeypatch.setattr(framework, "installed", lambda: "0.2.0.dev0+1111111.dirty")
    assert framework.drift(root) is None
    # no file: the newest passing sim_rtl record stands in, and an old one names no commit
    os.unlink(framework.passed_path(root))
    monkeypatch.setattr(framework, "installed", lambda: "0.2.0.dev0+2222222")
    d = framework.drift(root, [_rec("sim_rtl", False, {}, {}, package="0.2.0.dev0")])
    assert d["no_commit"] and "no framework commit recorded" in framework.drift_lines(d)[0]


def test_a_move_of_the_framework_during_a_run_is_reported(monkeypatch):
    from agentsparse.flow import framework

    monkeypatch.setattr(framework, "installed", lambda: "0.2.0.dev0+2222222")
    assert "moved during this run" in framework.moved_during("0.2.0.dev0+1111111")
    assert framework.moved_during("0.2.0.dev0+2222222.dirty") == ""


# ── (a) keep-going ───────────────────────────────────────────────────────────────────────


def _sim_run(tmp_path, monkeypatch, keep_going: bool):
    from agentsparse.flow import rtl

    run = object.__new__(regress.Run)
    run.flavor, run.top, run.unit, run.root = "rtl", "top", None, tmp_path
    run.build, run.values, run.incdirs, run.coverage = tmp_path, {}, [], False
    run.keep_going, run.echo, run.rec = keep_going, lambda s: None, _FakeRec()
    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True})
    monkeypatch.setattr(rtl, "testbenches", lambda root, top: ["a", "b", "c"])
    monkeypatch.setattr(run.__class__, "sources", lambda self: [])
    from agentsparse.verify import prove

    monkeypatch.setattr(prove, "sim_sources", lambda srcs, root: [])
    ran: list[str] = []

    def fake(root, mod, *a, **kw):
        ran.append(mod)
        ok = mod == "b"
        return {"ok": ok, "tests": 1, "passed": int(ok),
                "failures": [] if ok else [{"test": "t", "message": f"{mod} broke"}]}

    monkeypatch.setattr(rtl, "run_cocotb", fake)
    step = regress.Step("sim_rtl")
    run.step_sim_rtl(step)
    return step, ran


def test_keep_going_runs_every_bench_and_names_every_failure(tmp_path, monkeypatch):
    step, ran = _sim_run(tmp_path, monkeypatch, keep_going=False)
    assert ran == ["a"] and step.status == "fail"
    step, ran = _sim_run(tmp_path, monkeypatch, keep_going=True)
    assert ran == ["a", "b", "c"] and step.status == "fail"
    assert "2 of 3" in step.detail and "a broke" in step.detail and "c broke" in step.detail


# ── (d) the Vivado limit ─────────────────────────────────────────────────────────────────


def test_the_vivado_limit_is_configurable_and_never_counts_the_slot_wait(tmp_path,
                                                                         monkeypatch, site):
    monkeypatch.delenv(vivado.TIMEOUT_ENV, raising=False)
    assert vivado.ooc_timeout() == 3600 and vivado.ooc_timeout(impl=True) == 3 * 3600
    site(vivado_timeout_s=5000)
    assert vivado.ooc_timeout(impl=True) == 5000
    monkeypatch.setenv(vivado.TIMEOUT_ENV, "7000")
    assert vivado.ooc_timeout() == 7000 and vivado.ooc_timeout(override=60) == 60

    @contextlib.contextmanager
    def slow_slot(*a, **kw):
        time.sleep(0.3)  # a wait for a host slot
        yield None

    seen: dict = {}

    def fake_launch(tcl, args, **kw):
        seen["timeout"] = kw["timeout"]
        return argparse.Namespace(timed_out=True)

    src = tmp_path / "t.sv"
    src.write_text("module t; endmodule\n")
    monkeypatch.setattr(vivado, "vendor_slot", slow_slot)
    monkeypatch.setattr(vivado, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(vivado.launch, "vivado", fake_launch)
    r = vivado.ooc([src], "t", "clk", 300.0, part="xcfake", workdir=tmp_path / "w",
                   timeout=120)
    assert seen["timeout"] == 120  # the whole limit, after the slot wait
    assert "slot wait not counted" in r["error"]


# ── 9. the burst table ───────────────────────────────────────────────────────────────────

def _row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |\n"


_H = "/x/hw/hls/k_stages.h"
BURSTS = ("== M_AXI Burst Information\n* All M_AXI Variable Accesses\n+----+\n"
          + _row("HW Interface", "Variable", "Access Location", "Direction", "Burst Status",
                 "Length", "Loop", "Loop Location", "Resolution", "Problem") + "+----+\n"
          + _row("m_axi_img", "img", f"{_H}:245:18", "write", "Widen Fail", "", "raw_loop",
                 f"{_H}:243:5", "214-353", "Could not widen")
          + _row("m_axi_img", "img", f"{_H}:245:18", "write", "Fail", "", "frame_loop",
                 f"{_H}:342:3", "214-232", "Access call is in the conditional branch")
          + _row("m_axi_img", "img", f"{_H}:245:18", "write", "Inferred", "129", "raw_loop",
                 f"{_H}:243:5", "", "")
          + _row("m_axi_img", "img", f"{_H}:300:9", "read", "Fail", "", "scan_loop",
                 f"{_H}:298:3", "214-229", "Stride is incompatible") + "+----+\n")


def test_the_missed_bursts_are_named_from_the_synthesis_summary(tmp_path):
    rpt = tmp_path / "csynth.rpt"
    rpt.write_text(BURSTS)
    b = hls.parse_bursts(rpt)
    assert [a["where"] for a in b["missed"]] == ["k_stages.h:300"]
    assert b["covered"][0]["bursts_in"] == "raw_loop" and len(b["widen"]) == 1
    note = hls.burst_note(b)
    assert "k_stages.h:300" in note and "scan_loop" in note and "214-229" in note
    rpt.write_text("".join(ln + "\n" for ln in BURSTS.splitlines() if "scan_loop" not in ln))
    assert "none of them a lost burst" in hls.burst_note(hls.parse_bursts(rpt))
    assert "no M_AXI burst table" in hls.burst_note(None)


# ── 8. starter hygiene ──────────────────────────────────────────────────────────────────


def test_the_hls_frame_templates_keep_no_name_of_the_starter():
    from agentsparse.harness.operator import hls as op_hls

    text = ("#ifndef FDOT_HLS_STAGES_H\n#define FDOT_LANES 32\nstruct fdot_bits {};\n"
            "void fdot_hls(int x);\n// FDOT_G_W\n")
    out = op_hls.renamed(text, "kvx")
    assert "fdot" not in out.lower()
    assert "KVX_STAGES_H" in out and "KVX_LANES" in out and "kvx_bits" in out


def test_per_call_parameters_stay_out_of_the_hls_header(tmp_path):
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "model" / "config.py").write_text(
        'PARAMS = {"LANES": 8, "VERIFY": 1, "OUT_BYTES": 0}\nPER_CALL = ("VERIFY",)\n\n'
        'def derive(p):\n    return {"OUT_BYTES": 4384 if p["VERIFY"] else 32}\n\n'
        "from agentsparse.flow.params import finalize\nfinalize(globals())\n")
    values = params.base(root)
    hidden = params.per_call(root, values)
    assert hidden == ["VERIFY", "OUT_BYTES"]
    h = params.render("hls", values, hidden=hidden)
    assert "#define LANES 8" in h and "#define VERIFY" not in h and "#define OUT_BYTES" not in h
    assert "not in this header: VERIFY, OUT_BYTES" in h
    # a header written before keeps passing the mirror, and says so
    (root / "hw" / "hls" / "gen").mkdir(parents=True)
    (root / params.HEADER["hls"]).write_text(params.render("hls", values))
    assert params.still_per_call(root, "hls") == ["VERIFY", "OUT_BYTES"]
    params.mirror_check(root, "hls", {}, root / "hw" / "hls" / "gen")



def test_a_folded_estimate_keeps_its_word():
    t = tradeoff.TradeOff([], {}, "single point")
    t.rows = [tradeoff.TableRow((), "base", "baseline"), tradeoff.TableRow((), "c", "candidate")]
    t.columns = [tradeoff.Column("fmax_mhz", "est_hls")]
    for i in (0, 1):
        t.cells[(i, 0)] = tradeoff.Cell(411.0, "411", marks=["estimated"])
    tradeoff._fold(t)
    assert t.folded and "estimated" in t.folded[0] and "est_hls" in t.folded[0]


def test_a_bad_site_build_root_is_one_line_in_asp_check_and_asp_next(tmp_path, monkeypatch,
                                                                       capsys):
    """A relative build_root made asp check and asp next exit with a
    traceback; check now says it on its own line, next in one line with exit 2."""
    import json

    from test_guide import SIM_OK, add, make_study

    from agentsparse import cli
    from agentsparse.flow import check
    from agentsparse.hwtools import site

    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)  # records: asp next reads the last passing run
    conf = tmp_path / "site.json"
    conf.write_text(json.dumps({study_mod.SITE_BUILD_KEY: "relbuilds"}))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(conf))
    monkeypatch.delenv(study_mod.NO_SITE_BUILD_ENV, raising=False)
    monkeypatch.delenv(study_mod.BUILD_ENV, raising=False)
    site.load_site.cache_clear()
    monkeypatch.chdir(root)
    try:
        assert check._quiet_site(check._framework) is None  # raised before
        br = check._build_root()
        assert "is not an absolute path" in br["error"]
        text = check.render({"site_config": str(conf), "part": None, "template": None,
                             "steps": {}, "subpackages": {}, "build_root": br})
        assert "study builds: SITE CONFIG ERROR: site.json build_root = 'relbuilds'" in text
        assert cli.main(["-C", str(root), "next"]) == 2
        out = capsys.readouterr().out
        assert out.strip().splitlines()[-1].startswith("asp: SITE CONFIG ERROR: site.json "
                                                        "build_root = 'relbuilds'")
        assert "Traceback" not in out
    finally:
        site.load_site.cache_clear()
