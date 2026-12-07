"""What ``asp fit``, ``asp fit link`` and ``asp synth explain --from-link`` print, on canned
reports (no vendor tool): the readings a timing-closure trial misread (REVISION.md of the
timing-closure skill, section 8). Each test states the reading its fixture holds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentsparse import exits
from agentsparse.flow import explain, fit, fitcli, fitparse

DATA = Path(__file__).parent / "data" / "fit" / "calib"

# report_route_status of a checkpoint whose router gave up (Vivado's table)
UNROUTED = """Design Route Status
                                               :      # nets :
   ------------------------------------------- : ----------- :
   # of logical nets.......................... :     1205372 :
       # of nets not needing routing.......... :      402114 :
       # of routable nets..................... :      803258 :
           # of fully routed nets............. :      796979 :
       # of nets with routing errors.......... :        6279 :
           # of nets with some unrouted pins.. :          12 :
           # of nets with resource conflicts.. :        6267 :
   ------------------------------------------- : ----------- :
"""
RUNME_FAILED = ("Phase 4 Rip-up And Reroute\n Number of Nodes with overlaps = 6279\n"
                "INFO: [Route 35-57] Estimated Timing Summary | WNS=-9.096 | TNS=-8.0e4 |\n"
                "CRITICAL WARNING: [Route 35-162] 12 signals failed to route due to routing "
                "congestion.\nRouter completed with failures\n")


def test_route_reading_of_an_unrouted_checkpoint(tmp_path):
    (tmp_path / "rs.rpt").write_text(UNROUTED)
    (tmp_path / "runme.log").write_text(RUNME_FAILED)
    r = explain.route_reading(tmp_path / "rs.rpt", tmp_path / "runme.log")
    assert r["routed"] is False
    assert "6,279 nets with routing errors" in r["route_why"]
    assert "12 signals failed to route" in r["route_why"]
    assert explain.route_reading(None, None)["routed"] is None


def test_explain_of_an_unrouted_link_says_so_first():
    """Before: "WNS -9.096 ns ..." then "achieved clock unknown (no .xclbin.info ...)", read
    as timing of a design with no legal route."""
    e = {"stage": "link", "workdir": "x.dcp", "context": "link", "wns_ns": -9.096,
         "period_ns": 3.333, "clock": "clk_kernel_00_unbuffered_net",
         "failing_endpoints": 84256, "total_endpoints": 649327, "requested_mhz": 300.0,
         "paths": [], "failing": 0, "groups": {}, "hierarchy": [], "routed": False,
         "route_why": "6,279 nets with routing errors (report_route_status)"}
    lines = explain.render(e)
    assert lines[1].startswith("  NOT FULLY ROUTED: 6,279 nets with routing errors")
    assert "estimates on detoured or unrouted nets" in lines[1]
    assert "which modules hold the worst paths, not by how much" in lines[1]
    assert "(estimated: not routed)" in lines[2]
    text = "\n".join(lines)
    assert "achieved clock unknown" not in text
    assert "no achieved clock: the link did not route" in text
    routed = explain.render({**e, "routed": True})
    assert not any("NOT FULLY ROUTED" in ln for ln in routed)
    assert "achieved clock unknown" in "\n".join(routed)


def test_footprint_names_each_figure_and_gives_the_fit_scale():
    """A link's footprint (L9's link read: the kernel 69,498 LUT and the platform's 8,030
    in 165,600 LUT positions). Before: "occupied 46.8 % ... the unit takes 44.1 %", which
    three runs set against the 40 % bound. The fit's scale is the kernel's own LUT over the
    same positions: 69,498 / 165,600 = 42.0 %."""
    regions = {"X0Y0": {"slr": "SLR0", "scope": {"lut": 69498, "ff": 55753},
                        "other": {"lut": 8030, "ff": 12458},
                        "sites": {"SLICEL": 12000, "SLICEM": 8700, "slices_used": 14600}}}
    fp = fit.footprint(regions)
    assert fp["kernel_density"] == round(69498 / 165600, 4)
    text = "\n".join(fit.render_footprint(fp))
    assert "the kernel's LUT take 42.0 % (asp fit's region use, the scale its calibration " \
        "counts on)" in text
    assert "all logic there (the kernel's and everyone else's): 46.8 % of the LUT positions" \
        in text and "neither is on asp fit's scale" in text
    assert "the unit" not in text
    # in a fit there is no platform logic: the two figures are one
    fp = fit.footprint(fitparse.regions(DATA / "L9" / "phys" / "phys_regions.tsv"))
    assert fp["kernel_density"] == fp["lut_density"] == 0.3714


def _stopped_in_placement() -> dict:
    log = ("Command: synth_design -top op_krnl\nAGENTSPARSE_FIT_SYNTH 320\n"
           "Command: opt_design\nCommand: place_design\nPhase 1 Placer Initialization\n")
    res = fit.read_run(Path("/nonexistent"), log)
    res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3000, timed_out=True, top="op_krnl",
               region="r", part="p", uncertainty_ns=0.058, wall_seconds=3000.0,
               synth_utilization={"lut": 115028, "ff": 90000})
    res["verdict"] = fit.verdict(res)
    return res


def test_a_budget_stop_in_placement_has_no_verdict_and_names_the_phase():
    """Before: "stage reached: synth ... (budget 50 min: stopped)" and "VERDICT: AT THE EDGE
    (route_design did not finish ...)" for a run in place_design."""
    res = _stopped_in_placement()
    assert res["stage"] == "synth" and res["last_command"] == "place_design"
    v = res["verdict"]
    assert v["call"] == "no verdict" and "link_class" not in v
    assert "in place_design: placement did not finish and routing never started" in v["why"]
    text = "\n".join(fit.render_run(res))
    assert "stage reached: synthesis finished in 3000 s (stopped by the budget of 50 min " \
        "in place_design)" in text
    assert "AT THE EDGE" not in text and "route_design did not finish" not in text
    assert "VERDICT: NO VERDICT" in text


def test_a_budget_stop_in_placement_leaves_a_record(tmp_path, monkeypatch):
    root = tmp_path / "s"
    (root / "results").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text("PARAMS = {'N': 1}\n")
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "big"\n'
                                     '[harness]\nname = "operator"\nunit = "big"\n')
    res = _stopped_in_placement()
    res["workdir"] = str(tmp_path / "w")
    monkeypatch.setattr(fitcli, "_root", lambda: root)
    monkeypatch.setattr(fitcli, "_kernel", lambda args, r, out: (
        {"top": "op_krnl", "sources": [], "units": ["big"]}, 300))
    monkeypatch.setattr(fit, "run", lambda *a, **k: dict(res))
    (tmp_path / "o").mkdir()
    args = argparse.Namespace(out=str(tmp_path / "o"), region="none", clk_mhz=None,
                              budget_min=50, no_record=False, json=False)
    assert fitcli._run(args) == exits.GAPS
    recs = [json.loads(ln) for ln in (root / "results" / "records.jsonl").read_text()
            .splitlines() if ln.strip()]
    assert len(recs) == 1 and recs[0]["ok"] is False
    assert recs[0]["tools"]["fit_class"] == "none"
    assert "verdict no verdict" in recs[0]["note"] and "place_design" in recs[0]["note"]
    assert recs[0]["metrics"]["lut"]["value"] == 115028
    assert "placed and routed" not in recs[0]["note"]  # it never placed
    assert "stopped before placement ended" in recs[0]["note"]
    assert recs[0]["tools"]["fit_call"] == "no verdict"
    # ... and it is no evidence of a fit: the deploy gate and asp next do not count it
    s = fit.status(root, "big")
    assert s["fit"] is None and s["unverdicted"]["id"] == recs[0]["id"]


def test_fit_link_reads_the_links_own_routed_wns(tmp_path):
    """Before: the routed WNS was the router's last estimate in runme.log (Route 35-57,
    -3.669 ns) where the link's routed timing summary and asp deploy status gave -3.657."""
    impl = tmp_path / "impl_1"
    impl.mkdir()
    rpt = (Path(__file__).parent / "fixtures" / "vivado" / "link_timing_summary_routed.rpt")
    (impl / "hw_bb_locked_timing_summary_routed.rpt").write_text(rpt.read_text())
    rt = fit.routed_timing(impl)
    assert rt["wns_ns"] == -3.657 and rt["source"] == "hw_bb_locked_timing_summary_routed.rpt"
    phys = {"dcp": "r.dcp", "scope": "k", "routed_timing": rt,
            "log": fitparse.run_log("INFO: [Route 35-57] Estimated Timing Summary | "
                                    "WNS=-3.669 | TNS=-1 |\nRouter Completed Successfully\n")}
    text = "\n".join(fit.render_link(phys))
    assert "routed WNS -3.657 ns" in text and "the link's own timing summary" in text
    assert "the router's last estimate (Route 35-57) was -3.669 ns" in text
    assert fit.routed_timing(tmp_path) is None


def test_checkpoint_memory_follows_its_size(tmp_path):
    """The memory a checkpoint reading declares grows with the checkpoint: every measured
    peak (fit.CHECKPOINT_PEAKS) has at least 1.2 times its headroom, and the 764 MB
    checkpoint the host killed under the impl kind's 16 GB (its peak had reached 18.7 GB)
    declares more than both. Sparse files: sizes only."""
    from agentsparse.hwtools import slots

    def at(nbytes: int) -> float:
        f = tmp_path / f"c{nbytes}.dcp"
        with open(f, "wb") as fh:
            fh.truncate(nbytes)
        return fit.checkpoint_mem_gb(f)

    for mb, peak in fit.CHECKPOINT_PEAKS:
        assert at(int(mb * 1e6)) >= 1.2 * peak, (mb, peak)
    killed = at(764_355_032)
    assert killed > 18.7 * 1.2 and killed > slots.MEM_GB["impl"]
    assert at(1000) == slots.MEM_GB["impl"]  # never below the impl kind's figure
    assert fit.checkpoint_mem_gb(tmp_path / "missing.dcp") == slots.MEM_GB["impl"]


def test_a_killed_vivado_says_most_likely_out_of_memory(tmp_path, monkeypatch):
    """Before: "Vivado could not read ...: vivado exited 137"."""
    from types import SimpleNamespace

    from agentsparse.hwtools import launch, site, slots, vivado

    assert "most likely out of memory" in vivado.killed_note(137)
    assert "most likely out of memory" in vivado.killed_note(-9)
    assert vivado.killed_note(1) == "" and vivado.killed_note(None) == ""
    dcp = tmp_path / "impl_1" / "r.dcp"
    dcp.parent.mkdir()
    with open(dcp, "wb") as fh:
        fh.truncate(764_355_032)
    seen = {}

    def fake_slot(tool, **kw):
        import contextlib

        seen.update(kw)
        return contextlib.nullcontext()

    monkeypatch.setattr(site, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(slots, "vendor_slot", fake_slot)
    monkeypatch.setattr(launch, "vivado", lambda *a, **k: SimpleNamespace(
        output="", returncode=137, why=lambda: "vivado exited 137", tail=lambda n: ""))
    import pytest

    with pytest.raises(fit.FitError, match="killed .*most likely out of memory.*declared 29 GB"):
        fit.calibrate(dcp, tmp_path / "out", scope="level0_i/ulp/k_1/inst")
    assert seen["kind"] == "impl" and seen["mem_gb"] == fit.checkpoint_mem_gb(dcp) == 29.0
    with pytest.raises(FileNotFoundError, match="most likely out of memory"):
        explain.from_link(dcp, tmp_path / "out2")


def _fit_record(root: Path, call: str, cls: str, **params):
    from agentsparse import results

    rec = results.record(root, link="cost", tier="route_fpga", metrics={"lut": 90000},
                         params={"clk_mhz": 300, "fit": "pblock_dynamic_SLR0", **params},
                         unit="big", tools={"vivado": "v", "fit_class": cls,
                                            "fit_call": call, "fit_units": "big"})
    results.append(root, rec)
    return rec


def _gate_study(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    (root / "results").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "big"\n'
                                     '[harness]\nname = "operator"\nunit = "big"\n')
    from agentsparse import results

    results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                        metrics={"lut": 106557}, params={"clk_mhz": 300},
                                        unit="big", tools={"vivado": "v"}))
    return root


def test_a_fit_without_a_verdict_opens_no_gate(tmp_path):
    """Before: any route_fpga record with params.fit counted as "fitted", so a fit the
    budget stopped (or one with an untimed clock) let a large unit's link through."""
    from agentsparse.harness import cli as hcli

    root = _gate_study(tmp_path)
    args = argparse.Namespace(no_fit_check=False, package_only=False, unit=None, set=None)
    for call in fit.NO_VERDICT_CALLS:
        _fit_record(root, call, "none" if call == "no verdict" else "thin")
        assert fit.status(root, "big")["fit"] is None
        assert "no asp fit record" in hcli.fit_gate(root, args)
    _fit_record(root, "fits", "thin")
    assert fit.status(root, "big")["fit"] is not None and hcli.fit_gate(root, args) == ""


def test_a_fit_counts_only_at_its_own_point(tmp_path):
    """A fit at D = 128 is no fit of a D = 64 build."""
    root = _gate_study(tmp_path)
    _fit_record(root, "fits", "thin", D=128, T=16)
    assert fit.status(root, "big", {"D": 128, "T": 16})["fit"] is not None
    assert fit.status(root, "big", {"D": 64, "T": 16})["fit"] is None
    assert fit.status(root, "big")["fit"] is not None  # no point given: any


def test_a_foreign_package_is_not_recorded_here(tmp_path, monkeypatch):
    root = _gate_study(tmp_path)
    other = (tmp_path / "other").resolve()
    k = {"top": "op_krnl", "from": "pkg", "package": {"build_id": "op_krnl-x-1",
                                                       "studies": [str(other)]}}
    assert "was built from" in fitcli.foreign_package(k, root)
    assert fitcli.foreign_package({**k, "package": {"studies": [str(root.resolve())]}},
                                  root) == ""
    monkeypatch.setattr(fitcli, "_root", lambda: root)
    monkeypatch.setattr(fitcli, "_kernel", lambda args, r, out: (k, 300))
    monkeypatch.setattr(fit, "run", lambda *a, **kw: (_ for _ in ()).throw(AssertionError))
    args = argparse.Namespace(out=str(tmp_path / "o"), region="none", clk_mhz=None,
                              budget_min=50, no_record=False, json=False)
    import pytest

    with pytest.raises(fit.FitError, match="not from this study"):
        fitcli._run(args)


def test_a_killed_run_has_no_verdict_whatever_stage_it_reached():
    res = _stopped_in_placement()
    res.update(stage="placed", timed_out=False, killed="vivado was killed (exit 137, "
               "SIGKILL), most likely out of memory")
    v = fit.verdict(res)
    assert v["call"] == "no result" and "most likely out of memory" in v["why"]
    assert "placement finished" in v["why"]


def test_node_overlaps_alone_mean_not_routed(tmp_path):
    (tmp_path / "runme.log").write_text("Phase 4 Rip-up And Reroute\n"
                                        "INFO: [Route 35-61] There are 6279 node overlaps\n")
    r = explain.route_reading(None, tmp_path / "runme.log")
    assert r["routed"] is False and "6,279 node overlaps left" in r["route_why"]


def test_explain_of_a_large_checkpoint_declares_its_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agentsparse.hwtools import launch, site, slots

    dcp = tmp_path / "impl_1" / "r.dcp"
    dcp.parent.mkdir()
    with open(dcp, "wb") as fh:
        fh.truncate(764_355_032)
    seen = {}

    def fake_slot(tool, **kw):
        import contextlib

        seen.update(kw)
        return contextlib.nullcontext()

    monkeypatch.setattr(site, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(slots, "vendor_slot", fake_slot)
    monkeypatch.setattr(launch, "vivado", lambda *a, **k: SimpleNamespace(
        output="", returncode=1, why=lambda: "vivado exited 1", tail=lambda n: ""))
    import pytest

    with pytest.raises(FileNotFoundError):
        explain.from_link(dcp, tmp_path / "out")
    assert seen["mem_gb"] == fit.checkpoint_mem_gb(dcp) == 29.0


def test_the_route_stages_clock_reading_decides_over_synthesis(tmp_path):
    import shutil

    from agentsparse.hwtools import vivado

    two = "clock\tclk\t3.333\tclk\nregister_clock_pins\t16\nunclocked_clock_pins\t8\n"
    one = "clock\tclk\t3.333\tclk\nregister_clock_pins\t16\nunclocked_clock_pins\t0\n"
    for synth, route, call in ((one, two, "not timed"), (two, one, "fits")):
        work = tmp_path / call.replace(" ", "_")
        shutil.copytree(DATA / "L1", work)
        (work / "synth_clocks.txt").write_text(synth)
        (work / "route_clocks.txt").write_text(route)
        res = fit.read_run(work, (work / "run_log.txt").read_text())
        res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3600, timed_out=False)
        assert fit.verdict(res)["call"] == call
    assert vivado.clock_coverage({}) ["ok"] is None


def test_a_not_timed_fit_fails_the_command_and_its_record(tmp_path, monkeypatch):
    import shutil

    root = _gate_study(tmp_path)
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text("PARAMS = {'N': 1}\n")
    work = tmp_path / "w"
    shutil.copytree(DATA / "L1", work)
    (work / "route_clocks.txt").write_text(
        "clock\tclk\t3.333\tclk\nregister_clock_pins\t16\nunclocked_clock_pins\t8\n")
    res = fit.read_run(work, (work / "run_log.txt").read_text())
    res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3600, timed_out=False, top="op_krnl",
               region="r", part="p", uncertainty_ns=0.058, wall_seconds=1.0,
               workdir=str(work), synth_utilization={"lut": 13392})
    res["verdict"] = fit.verdict(res)
    assert res["verdict"]["call"] == "not timed"
    monkeypatch.setattr(fitcli, "_root", lambda: root)
    monkeypatch.setattr(fitcli, "_kernel", lambda args, r, out: (
        {"top": "op_krnl", "sources": [], "units": ["big"]}, 300))
    monkeypatch.setattr(fit, "run", lambda *a, **k: dict(res))
    (tmp_path / "o").mkdir()
    args = argparse.Namespace(out=str(tmp_path / "o"), region="none", clk_mhz=None,
                              budget_min=50, no_record=False, json=False)
    assert fitcli._run(args) == exits.FAILED
    recs = [json.loads(ln) for ln in (root / "results" / "records.jsonl").read_text()
            .splitlines() if ln.strip()]
    mine = [r for r in recs if "fit" in (r.get("params") or {})]
    assert len(mine) == 1 and mine[0]["ok"] is False
    assert mine[0]["tools"]["fit_call"] == "not timed"


def test_the_classes_bounds_are_pinned():
    """The three constants and which side of each a fit on it falls (a fit exactly on a
    bound is inside it): the values the docs' table states."""
    assert (fit.MEETS_MARGIN_NS, fit.MEETS_REGION_USE, fit.MEETS_ROUTER_LEVEL) == (0.2, 0.40, 5)

    def cls(wns, use, level=None):
        return fit.link_class({"routed": True, "router_level": level, "lut": 9000,
                               "wns_ns": wns, "region_use": use}, 3.333, 300)["link_class"]

    assert cls(0.2, 0.15) == "meets" and cls(0.199, 0.15) == "thin"
    assert cls(0.0, 0.15) == "thin" and cls(-0.001, 0.15) == "misses"
    assert fit._met({"fit_wns_ns": 0.0}) and not fit._met({"fit_wns_ns": -0.001})
    assert cls(0.1, 0.40) == "thin" and cls(0.1, 0.401) == "uncalibrated"
    assert cls(0.1, 0.3, 5) == "thin" and cls(0.1, 0.3, 6) == "uncalibrated"


def _guide_state(root: Path):
    class S:
        study = type("St", (), {"top": "big"})()
        harness = "operator"

    S.root = root
    return S


def test_asp_next_says_no_fit_verdict_yet_and_counts_instead_of_narrating(tmp_path):
    from agentsparse.guide import advice
    from agentsparse.harness import cli as hcli

    root = _gate_study(tmp_path)
    step = advice._fit_step(_guide_state(root))  # type: ignore[arg-type]
    assert step.title == "Fit the kernel before the link"
    assert fit.large_links_note() in step.why and "engine" not in step.why
    assert fit.large_links_note() == (
        "of the seven calibration kernels of 30,000 LUT or more that were linked, three "
        "linked at 300 MHz, one at 260 MHz, one at 230 MHz, one at 143 MHz and one did not "
        "route (docs/fit.md)")
    gate = hcli.fit_gate(root, argparse.Namespace(no_fit_check=False, package_only=False,
                                                  unit=None, set=None))
    assert fit.large_links_note() in gate and "six hours" not in gate
    loose = _fit_record(root, "no verdict", "none")
    step = advice._fit_step(_guide_state(root))  # type: ignore[arg-type]
    assert step.title == "Fit the kernel: no fit verdict yet" and loose["id"] in step.why
    _fit_record(root, "fits", "thin")
    assert advice._fit_step(_guide_state(root)) is None  # type: ignore[arg-type]
    # an attempt without a verdict after the fit: the fit still stands (asp next is quiet)
    later = _fit_record(root, "no verdict", "none")
    assert fit.status(root, "big")["fit"] is not None
    assert fit.status(root, "big")["unverdicted"]["id"] == later["id"]
    assert advice._fit_step(_guide_state(root)) is None  # type: ignore[arg-type]


def test_unverdicted_is_the_latest_attempt_only(tmp_path):
    """``unverdicted`` names an attempt without a verdict only when it is the latest
    attempt: an older one a later fit superseded is not reported."""
    root = _gate_study(tmp_path)
    _fit_record(root, "no verdict", "none")
    _fit_record(root, "fits", "thin")
    s = fit.status(root, "big")
    assert s["fit"] is not None and s["unverdicted"] is None  # superseded by the fit
    root2 = _gate_study(tmp_path / "b")
    first = _fit_record(root2, "not timed", "none")
    s = fit.status(root2, "big")
    assert s["fit"] is None and s["unverdicted"]["id"] == first["id"]


def test_class_none_alone_is_no_fit_evidence(tmp_path):
    """A record of class none with no fit_call (written before fit_call existed) is not a
    fit either."""
    rec = {"tier": "route_fpga", "params": {"fit": "x"}, "tools": {"fit_class": "none"}}
    assert not fit.fit_evidence(rec)
    assert fit.fit_evidence({**rec, "tools": {"fit_class": "thin"}})


def test_asp_next_and_the_deploy_gate_agree_on_the_point(tmp_path):
    """A fit at another point satisfies neither: asp next asks at the base point, as
    asp deploy build without --set builds."""
    from agentsparse.guide import advice
    from agentsparse.harness import cli as hcli

    root = _gate_study(tmp_path)
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text("PARAMS = {'D': 128, 'G': 1}\nPER_CALL = ('G',)\n")
    _fit_record(root, "fits", "thin", D=64, G=1)  # a fit of the D = 64 point
    args = argparse.Namespace(no_fit_check=False, package_only=False, unit=None, set=None)
    assert "no asp fit record" in hcli.fit_gate(root, args)
    assert advice._fit_step(_guide_state(root)) is not None  # type: ignore[arg-type]
    _fit_record(root, "fits", "thin", D=128, G=4)  # the base point (G is per call)
    assert hcli.fit_gate(root, args) == ""
    assert advice._fit_step(_guide_state(root)) is None  # type: ignore[arg-type]
    assert fit.build_point(root, {"D": 128, "G": 1}) == {"D": 128}


def test_a_fit_with_its_clock_check_unfinished_is_not_ok(tmp_path):
    root = _gate_study(tmp_path)
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text("PARAMS = {'N': 1}\n")
    res = {"verdict": {"call": "fits", "routed": True, "wns_ns": 0.1, "clock_mhz": 300.0,
                       "clock_unverified": True},
           "workdir": str(tmp_path / "w"), "top": "op_krnl", "kernel_from": "k",
           "region": "unconfined", "uncertainty_ns": 0.0, "stage": "done", "clk_mhz": 300.0}
    assert fitcli.record(root, res)["ok"] is False
    res["verdict"]["clock_unverified"] = False
    assert fitcli.record(root, res)["ok"] is True


ROUTED_OK = """Design Route Status
                                               :      # nets :
   # of routable nets..................... :      803258 :
       # of fully routed nets............. :      803258 :
   # of nets with routing errors.......... :           0 :
"""


def test_fit_link_without_runme_log_says_why_and_reads_the_checkpoints_route_status(
        tmp_path, monkeypatch):
    """A checkpoint a link hook wrote (link/ckpt/routed.dcp) has no
    runme.log beside it, and asp fit link printed 'routed: None ... placed WNS None ns'.
    The route state now comes from the checkpoint's own route status, the missing log is
    said plainly, and --log reads the link's runme.log where it is."""
    phys = {"dcp": str(tmp_path / "ckpt" / "routed.dcp"), "scope": "k", "log": {},
            "log_file": None, "log_looked": str(tmp_path / "ckpt" / "runme.log"),
            "route_status": fitparse.route_status(ROUTED_OK)}
    text = "\n".join(fit.render_link(phys))
    assert "None" not in text, text
    assert "routed: yes (the checkpoint's route status: 803,258 of 803,258 routable nets" \
        in text
    assert "no runme.log at " + str(tmp_path / "ckpt" / "runme.log") in text
    assert "--log" in text
    phys["route_status"] = fitparse.route_status(UNROUTED)
    text = "\n".join(fit.render_link(phys))
    assert "routed: no (the checkpoint's route status: 796,979 of 803,258" in text
    assert "6,279 with routing errors" in text
    # a log that has no placer summary says that, not None
    phys.update(log=fitparse.run_log("Router Completed Successfully\n"),
                log_file=str(tmp_path / "runme.log"))
    text = "\n".join(fit.render_link(phys))
    assert "None" not in text and "routed: yes (runme.log)" in text
    assert "placed WNS: not in " + str(tmp_path / "runme.log") in text


def test_fit_link_log_option_reads_a_runme_log_elsewhere(tmp_path, monkeypatch,
                                                         isolated_slots):
    from types import SimpleNamespace

    from agentsparse.hwtools import launch

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    dcp = ckpt / "routed.dcp"
    dcp.write_bytes(b"x")
    log = tmp_path / "runme.log"
    log.write_text("INFO: [Place 30-746] Post Placement Timing Summary WNS=0.004. For\n"
                   "INFO: [Route 35-16] Router Completed Successfully\n")
    out = tmp_path / "out"

    def fake(tcl, args, **kw):
        (out / "phys_scope.txt").write_text("level0_i/ulp/k_1/inst\n")
        (out / "phys_regions.tsv").write_text("")
        return SimpleNamespace(output="AGENTSPARSE_FIT_LINK_DONE\n", returncode=0,
                               why=lambda: "")

    monkeypatch.setattr(launch, "vivado", fake)
    monkeypatch.setattr("agentsparse.hwtools.site.tool_path", lambda n: "/bin/true")
    phys = fit.calibrate(dcp, out, scope="level0_i/ulp/k_1/inst")
    assert phys["log"] == {} and phys["log_looked"] == str(ckpt / "runme.log")
    phys = fit.calibrate(dcp, out, scope="level0_i/ulp/k_1/inst", log=log)
    assert phys["log"]["place_wns_ns"] == 0.004 and phys["log"]["routed"] is True
    assert phys["log_file"] == str(log)
    assert phys["routed_timing"] is None  # no summary beside either
    # the link's routed timing summary beside the given log is read too
    rpt = Path(__file__).parent / "fixtures" / "vivado" / "link_timing_summary_routed.rpt"
    (tmp_path / "hw_bb_locked_timing_summary_routed.rpt").write_text(rpt.read_text())
    phys = fit.calibrate(dcp, out, scope="level0_i/ulp/k_1/inst", log=log)
    assert phys["routed_timing"]["wns_ns"] == -3.657
    with __import__("pytest").raises(fit.FitError, match="no such log"):
        fit.calibrate(dcp, out, scope="level0_i/ulp/k_1/inst", log=tmp_path / "nope.log")
