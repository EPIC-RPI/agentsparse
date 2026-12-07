"""asp fit: the readers of Vivado's placement and routing text, the region model, the
verdict, the early warnings, and where the fit sits in the flow (asp next, asp deploy
build). No Vivado: the texts are excerpts of the U280 links in docs/fit.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from agentsparse import results
from agentsparse.flow import fit, fitparse, fitwarn

DATA = Path(__file__).parent / "data" / "fit"
ROUTER_LOG = (DATA / "router_log.txt").read_text()

CONGESTION_RPT = (DATA / "congestion.rpt").read_text()


def test_level_is_log2_of_the_window():
    assert fitparse.level("64x64") == 6
    assert fitparse.level("1x1") == 0
    assert fitparse.level("4x8") is None


def test_run_log_reads_congestion_overlaps_and_failure():
    r = fitparse.run_log(ROUTER_LOG)
    assert r["place_wns_ns"] == -1.518  # the trailing period of the sentence is not a digit
    assert r["router_level"] == 6 and r["timing_congestion_level"] == 6
    assert r["router_congestion"]["north"]["long"] == {"level": 6, "tiles_pct": 2.61}
    assert r["placer_congestion"]["east"]["short"] == 6
    assert r["max_router_level"] == 6 and r["router_tiles_pct"] == 2.62
    assert r["overlaps_first"] == 202503 and r["overlaps_last"] == 6788
    assert r["failed_signals"] == 6858 and r["node_overlaps"] == 6279
    assert r["routed"] is False
    assert r["windows"][0] == (32, 48, 63, 79)  # listed most often first
    assert r["high_pin_clbs"] == 456


def test_run_log_of_an_unfinished_route_says_so():
    r = fitparse.run_log(ROUTER_LOG.split("Phase 4 Rip-up")[0])
    assert r["routed"] is None and r["max_router_level"] == 6


def test_congestion_report_sections_and_top_cells():
    c = fitparse.congestion_report(CONGESTION_RPT)
    assert [r["level"] for r in c["placer"]] == [5]
    (row,) = c["router"]
    assert row["direction"] == "south" and row["lut_pct"] == 92
    assert row["cells"] == [("k/u_dot", 31.0), ("k/u_vacc", 12.0)]


def test_achievable_clock_is_how_vpp_scales_a_missed_kernel_clock():
    # L2: 300 MHz requested, routed WNS -3.657 ns, the bitstream runs at 143 MHz
    assert fit.achievable_mhz(3.333, -3.657, 300) == 143.1
    assert fit.achievable_mhz(3.333, 0.2, 300) == 300
    assert fit.achievable_mhz(3.333, None, 300) is None


def _regions(tmp: Path) -> Path:
    rows = ["#region\tslr\twho\tclass\tcount",
            "X0Y0\tSLR0\tsites\tSLICEL\t600", "X0Y0\tSLR0\tsites\tSLICEM\t400",
            "X0Y0\tSLR0\tscope\tlut_bels\t6000", "X0Y0\tSLR0\tother\tlut_bels\t1000",
            "X0Y0\tSLR0\tscope\tff\t4000", "X0Y0\tSLR0\tscope\tslices\t900",
            "X0Y0\tSLR0\tother\tslices\t80", "X0Y0\tSLR0\tsites\tslices_used\t950",
            "X1Y0\tSLR0\tsites\tSLICEL\t600", "X1Y0\tSLR0\tsites\tSLICEM\t400",
            "X1Y0\tSLR0\tscope\tlut_bels\t10",  # below 1 % of the scope: not its region
            "X0Y0\tSLR0\tsites\tdynamic_slices\t1000", "X1Y0\tSLR0\tsites\tdynamic_slices\t1000"]
    p = tmp / "phys_regions.tsv"
    p.write_text("\n".join(rows) + "\n")
    return p


def test_footprint_counts_positions_and_the_share_left(tmp_path):
    fp = fit.footprint(fitparse.regions(_regions(tmp_path)))
    assert fp["regions"] == ["X0Y0"]
    assert fp["lut_capacity"] == 8000 and fp["scope_lut"] == 6000 and fp["other_lut"] == 1000
    assert fp["lut_density"] == 0.875 and fp["slice_density"] == 0.95
    assert fp["scope_share_of_free"] == round(6000 / 7000, 4)


def test_region_model_from_a_link_and_its_tcl(tmp_path):
    (tmp_path / "phys_other_sites.tsv").write_text(
        "#site\tregion\tclass\tcount\nSLICE_X1Y1\tX0Y0\tlut\t5\nSLICE_X1Y2\tX0Y0\tff\t1\n"
        "DSP48E2_X0Y0\tX0Y0\tdsp\t8\nSLICE_X9Y900\tX0Y9\tlut\t8\n")
    phys = {"pblocks": [{"name": "pblock_dynamic_SLR0", "parent": "x", "cells": 1,
                         "ranges": ["CLOCKREGION_X0Y0:CLOCKREGION_X1Y0", "SLICE_X5Y5:SLICE_X6Y6"]}],
            "other_sites": fitparse.other_sites(tmp_path / "phys_other_sites.tsv"),
            "regions": fitparse.regions(_regions(tmp_path)), "clock_uncertainty_ns": 0.058}
    region = fit.region_from_link(phys)
    # a stray flop does not take a site; a site outside the pblock's regions is not listed
    assert region["prohibit"] == ["DSP48E2_X0Y0", "SLICE_X1Y1"]
    assert region["free_lut"] == 8 * (2000 - 1)
    tcl = fit.region_tcl(region, tmp_path / "region.tcl").read_text()
    assert ("resize_pblock pb_fit -add {CLOCKREGION_X0Y0:CLOCKREGION_X1Y0 "
            "SLICE_X5Y5:SLICE_X6Y6}") in tcl
    assert "CONTAIN_ROUTING true" in tcl and "PROHIBIT true" in tcl
    # slices are not prohibited: scattered PROHIBITs broke the placer's carry shapes
    assert "DSP48E2_X0Y0" in tcl and "SLICE_X1Y1" not in tcl


def _res(**log):
    return {"stage": "done", "period_ns": 3.333, "clk_mhz": 300.0, "budget_s": 3600,
            "log": {"routed": True, "max_router_level": 3, **log},
            "route_timing": {"wns_ns": -0.2}, "place_timing": {"wns_ns": -0.1}}


def test_verdicts():
    assert fit.verdict(_res())["call"] == "routes below the target clock"
    assert fit.verdict(_res())["clock_mhz"] == round(1000 / 3.533, 1)
    assert fit.verdict(_res(max_router_level=6))["call"] == \
        "routes below the target clock, congested"
    met = {**_res(), "route_timing": {"wns_ns": 0.1}}
    assert fit.verdict(met)["call"] == "fits" and fit.verdict(met)["clock_mhz"] == 300
    assert fit.verdict(_res(routed=False, failed_signals=10))["call"] == "does not route"
    r = _res(routed=None, max_router_level=6)
    r["timed_out"] = True
    v = fit.verdict(r)
    assert v["call"] == "at the edge" and v["clock_mhz"] is None
    assert "did not finish within the budget" in v["why"]
    assert fit.verdict({**_res(), "stage": None})["call"] == "no result"


def test_early_warning_names_a_lutram_read_address(tmp_path):
    (tmp_path / "synth_fanout.tsv").write_text(
        "#fanout\tdriver\tlutram_loads\tce_loads\tnet\n"
        "774\tFDRE\t768\t0\tu_kplanes/gen_buf[0].u_plane/rd_addr_q[3]\n"
        "24891\tLUT3\t0\t0\tu_vacc/rot\n300\tFDRE\t0\t300\tu_x/en\n"
        # the shell's own drain FIFO pointer (every kernel): not a warning
        "339\tFDRE\t336\t0\tu_out_port/u_drain/u_buf/wr_ptr_q[0]\n")
    w = fitwarn.warnings(tmp_path)
    assert len(w) == 2
    assert "768 distributed-RAM cells" in w[0] and "fan-out 774" in w[0]
    assert "u_vacc/rot" in w[1] and "24,891" in w[1]
    assert fitwarn.warnings(tmp_path / "none") == []


def test_early_warning_share_of_the_region(tmp_path):
    region = {"free_lut": 200000}
    w = fitwarn.warnings(tmp_path, lut=106557, region=region, harness="operator")
    assert len(w) == 1 and "53 %" in w[0]
    assert fitwarn.warnings(tmp_path, lut=7000, region=region, harness="operator") == []
    assert fitwarn.warnings(tmp_path, lut=106557, region=region, harness="none") == []


def _study(tmp: Path) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "study.toml").write_text('[study]\nname = "s"\ntop = "big"\n'
                                    '[harness]\nname = "operator"\nunit = "big"\n')
    return tmp


def _rec(root: Path, tier: str, lut: int, params: dict | None = None, **metrics):
    rec = results.record(root, link="cost", tier=tier, metrics={"lut": lut, **metrics},
                         params={"clk_mhz": 300, **(params or {})}, unit="big",
                         tools={"vivado": "v"})
    results.append(root, rec)


def test_status_and_the_deploy_gate(tmp_path):
    from agentsparse.harness import cli as hcli

    root = _study(tmp_path / "s")
    args = argparse.Namespace(no_fit_check=False, package_only=False)
    assert hcli.fit_gate(root, args) == ""  # no synthesis yet: nothing to say
    _rec(root, "synth_fpga", 106557, wns_ns=0.175)
    s = fit.status(root, "big")
    assert s["large"] and s["fit"] is None
    why = hcli.fit_gate(root, args)
    assert "106,557 LUT" in why and "--no-fit-check" in why
    assert hcli.fit_gate(root, argparse.Namespace(no_fit_check=True)) == ""
    _rec(root, "route_fpga", 106000, {"fit": "pblock_dynamic_SLR0"},
         routed=(True, "bool"), fit_clock_mhz=(143.0, "MHz"))
    assert fit.status(root, "big")["fit_clock_mhz"] == 143.0
    assert hcli.fit_gate(root, args) == ""


def test_a_small_unit_needs_no_fit(tmp_path):
    from agentsparse.harness import cli as hcli

    root = _study(tmp_path / "s")
    _rec(root, "synth_fpga", 7074)
    assert hcli.fit_gate(root, argparse.Namespace(no_fit_check=False)) == ""


def test_asp_next_sends_a_large_unit_to_fit_before_the_card(tmp_path):
    from agentsparse.guide import advice

    root = _study(tmp_path / "s")
    _rec(root, "synth_fpga", 106557)

    class S:
        study = type("St", (), {"top": "big"})()
        harness = "operator"

    S.root = root
    step = advice._fit_step(S)  # type: ignore[arg-type]
    assert step is not None and step.commands == ["asp fit"]
    _rec(root, "route_fpga", 106000, {"fit": "pblock_dynamic_SLR0"})
    assert advice._fit_step(S) is None  # type: ignore[arg-type]


@pytest.mark.parametrize("harness", ["stream", "memory-path"])
def test_asp_next_sends_no_stream_or_memory_path_unit_to_fit(tmp_path, harness):
    """asp fit builds only the operator kernel (fit.FIT_HARNESSES) and refuses the others:
    a large unit of a stream or memory-path study is not sent there."""
    from agentsparse.guide import advice

    assert harness not in fit.FIT_HARNESSES
    root = _study(tmp_path / "s")
    _rec(root, "synth_fpga", 106557)

    class S:
        study = type("St", (), {"top": "big"})()

    S.root, S.harness = root, harness
    assert advice._fit_step(S) is None  # type: ignore[arg-type]


def test_ip_sources_reads_a_packaged_kernel(tmp_path):
    ip = tmp_path / "b" / "kernel_pkg" / "ip"
    (ip / "src").mkdir(parents=True)
    (ip / "include").mkdir()
    for n in ("b.sv", "a.sv"):
        (ip / "src" / n).write_text("module x; endmodule\n")
    (ip.parent / "sources.txt").write_text("/elsewhere/b.sv\n/elsewhere/a.sv\n")
    (tmp_path / "b" / "build.json").write_text(json.dumps({"name": "op_krnl"}))
    k = fit.ip_sources(tmp_path / "b")
    assert [Path(s).name for s in k["sources"]] == ["b.sv", "a.sv"]  # packaging order
    assert k["top"] == "op_krnl" and k["clk_port"] == "ap_clk"
    with pytest.raises(fit.FitError):
        fit.ip_sources(tmp_path / "nothing")


def test_the_region_model_shipped_is_readable():
    region = fit.load_region()
    assert region["ranges"] and region["prohibit"] and region["free_lut"]
    assert region["clock_uncertainty_ns"] is not None


def test_asp_fit_is_a_command():
    from agentsparse.cli import build_parser

    args = build_parser().parse_args(["fit", "link", "x.dcp"])
    assert args.action == "link" and args.dcp == "x.dcp"
    args = build_parser().parse_args(["fit", "--kernel", "b", "--budget-min", "30"])
    assert args.action == "run" and args.budget_min == 30


def test_lint_repeats_the_last_synthesis_warnings(tmp_path):
    from agentsparse import study as study_mod
    from agentsparse.lint import core

    root = _study(tmp_path / "s")
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "hw" / "rtl" / "big.sv").write_text("module big; endmodule\n")
    work = root / "build" / "default" / "synth" / "vivado"
    work.mkdir(parents=True)
    (work / "synth_fanout.tsv").write_text(
        "#fanout\tdriver\tlutram_loads\tce_loads\tnet\n774\tLUT6\t774\t0\tu_planes/waddr\n")
    notes = core.synthesis_notes(study_mod.load(root))
    assert len(notes) == 1 and "774 distributed-RAM cells" in notes[0]
    assert "older than the RTL" not in notes[0]
    (root / "hw" / "rtl" / "big.sv").write_text("module big; endmodule // edited\n")
    import os
    os.utime(root / "hw" / "rtl" / "big.sv", (2e9, 2e9))
    assert "older than the RTL" in core.synthesis_notes(study_mod.load(root))[0]


def test_pblock_use_reads_the_columns_by_name():
    text = ("| Site Type | Parent | Child | Non-Assigned | Used | Fixed | Prohibited | "
            "Available | Util% |\n"
            "| CLB LUTs  | 106000 | 0 | 0 | 106000 | 0 | 22184 | 311432 | 34.04 |\n"
            "| DSPs      | 196 | 0 | 0 | 196 | 0 | 0 | 1410 | 13.90 |\n")
    u = fit.pblock_use(text)
    assert u["lut"] == {"used": 106000, "prohibited": 22184, "available": 311432,
                        "util_pct": 34.04}
    assert u["dsp"]["available"] == 1410


def test_a_failed_placement_is_no_result_not_unrouted():
    r = {**_res(routed=None), "stage": "synth", "timed_out": False,
         "log_text": "ERROR: [Place 30-99] Placer failed with error: 'Build Shapes Failed.'"}
    v = fit.verdict(r)
    assert v["call"] == "no result" and "Place 30-99" in v["why"]


def test_wide_nets_are_one_warning_and_resets_are_not_counted(tmp_path):
    (tmp_path / "synth_fanout.tsv").write_text(
        "#fanout\tdriver\tlutram_loads\tce_loads\tsr_loads\tnet\n"
        "30973\tLUT1\t0\t0\t30973\tu_tree/p_0_in\n"
        "24835\tLUT3\t0\t24835\t0\tu_vacc/rot\n"
        "8323\tFDRE\t0\t0\t0\tu_mul/o3[1]\n")
    (w,) = fitwarn.warnings(tmp_path)
    assert "2 net(s)" in w and "u_vacc/rot` 24,835 (LUT3, clock enables)" in w
    assert "p_0_in" not in w


def test_run_hands_vivado_the_region(tmp_path, monkeypatch, isolated_slots):
    from agentsparse.hwtools import launch, site

    seen = []

    class R:
        timed_out, ran, output = False, True, "AGENTSPARSE_FIT_SYNTH 1\n"

        def why(self):
            return ""

    def fake(tcl, args, **kw):
        seen.append(list(args))
        Path(kw["log"]).write_text("AGENTSPARSE_FIT_SYNTH 1\n")
        return R()

    monkeypatch.setattr(launch, "vivado", fake)
    monkeypatch.setattr(site, "tool_path", lambda name: "/bin/vivado")
    k = {"top": "op_krnl", "clk_port": "ap_clk", "sources": ["a.sv"], "include_dirs": []}
    region = {"ranges": ["CLOCKREGION_X0Y0:CLOCKREGION_X0Y0"], "prohibit": [],
              "clock_uncertainty_ns": 0.058, "part": "xcu280-fsvh2892-2L-e"}
    fit.run(k, tmp_path / "a", clk_mhz=300, region=region)
    assert seen[-1][4] == "0.058" and seen[-1][8].endswith("region.tcl")
    # unconfined: no region gives the part, so name it (the ci tier has no site file)
    fit.run(k, tmp_path / "b", clk_mhz=300, region=None, part="xcu280-fsvh2892-2L-e")
    assert seen[-1][8] == "-"


# What each class prints for the calibration's own fits, written out from the table in
# docs/fit.md (counts by size and region use), not from the code that builds them.
WORSE = ("both calibration fits that missed (L2, L3) were followed by worse links; no "
         "calibration fit failed to route or ran out of budget")
SMALL = ("The fit met 300 MHz. Two kernels of 11k and 13k LUT at 19 to 20 % region use met "
         "in the fit and linked at 300 MHz; that is the whole basis")
LARGE = ("The fit met 300 MHz; of the four calibration kernels of 71k to 80k LUT that also "
         "met at 36 to 39 % region use, three linked at 300 MHz and one at 260 MHz, and no "
         "fit quantity reliably told them apart. Treat the link clock as not predicted; "
         + WORSE)
MISSES = ("the fit missed the clock in the confined route; both calibration fits that "
          "missed (L2, L3) were followed by worse links (L2 143 MHz; L3 no route); no "
          "calibration fit failed to route or ran out of budget; the fit's clock is an upper "
          "bound, the link's is not predicted")
UNROUTED = ("the fit did not route in the confined route; no calibration fit did so, so the "
            "calibration says nothing of this link; the link's clock is not predicted")
ROUTER5 = "; router level 5: Vivado warns of routability and timing there (Route 35-448)"
BEYOND = ("The fit met 300 MHz with region use {use} %, beyond the range counted for fits "
          "that met (up to 39.2 %): the calibration counted one kernel that met there: L8 "
          "(fit met at 48.1 %) linked at 230 MHz. Treat the link clock as not predicted; "
          + WORSE)
CLAIMS = {"L1": ("meets", 300.0, SMALL), "L6": ("meets", 300.0, SMALL),
          "L4": ("thin", None, LARGE), "L5": ("thin", None, LARGE + ROUTER5),
          "L7": ("thin", None, LARGE + ROUTER5), "L9": ("thin", None, LARGE),
          "L2": ("misses", None, MISSES), "L3": ("misses", None, MISSES),
          "L8": ("uncalibrated", None, BEYOND.format(use="48.1")),
          # the two fit-only twins: a few LUT of change move a fit across the classes
          "L10": ("uncalibrated", None, BEYOND.format(use="40.0")),
          "L11": ("misses", None, MISSES)}


def _row(name):
    return next(c for c in fit.CALIBRATION if c["name"] == name)


def _class_of(c):
    return fit.link_class({"routed": True, "router_level": c["fit_level"], "lut": c["lut"],
                           "wns_ns": c["fit_wns_ns"], "region_use": c["fit_region_use"]},
                          3.333, 300)


@pytest.mark.parametrize("name", sorted(CLAIMS))
def test_each_calibration_fit_prints_only_what_its_rows_support(name):
    """The printed claim of every calibration fit, pinned: small kernels that met state
    their basis; a large kernel that met gets the counted reading and no link clock; no
    sentence compares fit slack with link slack."""
    v = _class_of(_row(name))
    cls, mhz, note = CLAIMS[name]
    assert (v["link_class"], v["link_mhz"]) == (cls, mhz)
    assert v["link_note"] == note
    for unlike in ("slack moved", "losing", "lost", "link WNS", "margin"):
        assert unlike not in v["link_note"]


def test_a_large_kernel_with_a_small_kernels_margin_gets_no_link_clock():
    """Only the two small kernels met with +0.2 ns or more: a larger or more crowded one
    that does is told so, with no link clock (no x ns of margin is enough)."""
    big = fit.link_class({"routed": True, "router_level": None, "lut": 80000,
                          "wns_ns": 0.25, "region_use": 0.30}, 3.333, 300)
    assert big["link_class"] == "meets" and big["link_mhz"] is None
    assert big["link_note"] == (SMALL + ". This kernel (80,000 LUT, 30.0 % region use) is "
                                "larger or more crowded than they were: treat the link clock "
                                "as not predicted")
    crowded = fit.link_class({"routed": True, "router_level": None, "lut": 9000,
                              "wns_ns": 0.25, "region_use": 0.25}, 3.333, 300)
    assert crowded["link_mhz"] is None
    unknown = fit.link_class({"routed": True, "router_level": None, "wns_ns": 0.25,
                              "region_use": 0.1}, 3.333, 300)
    assert unknown["link_mhz"] is None and "size unknown" in unknown["link_note"]
    small = fit.link_class({"routed": True, "router_level": None, "lut": 9000,
                            "wns_ns": 0.25, "region_use": 0.15}, 3.333, 250)
    assert small["link_mhz"] == 250 and small["link_note"].startswith("The fit met 250 MHz.")
    six = fit.link_class({"routed": True, "router_level": 6, "lut": 9000, "wns_ns": 0.3,
                          "region_use": 0.15}, 3.333, 300)
    assert six["link_class"] == "uncalibrated" and "router level 6, beyond the range " \
        "counted (up to 5)" in six["link_note"]
    for routed in (False, None):  # no "always" sentence: no calibration fit was there
        v = fit.link_class({"routed": routed, "wns_ns": None, "region_use": 0.2}, 3.333, 300)
        assert v["link_class"] == "misses" and "followed by" not in v["link_note"]
    assert fit.link_class({"routed": False, "wns_ns": None, "region_use": 0.2}, 3.333,
                          300)["link_note"] == UNROUTED
    assert "did not finish routing in the confined route; no calibration fit did so" in \
        fit.link_class({"routed": None, "wns_ns": None}, 3.333, 300)["link_note"]
    assert fit.link_class({"routed": True, "wns_ns": 0.3, "region_use": None}, 3.333,
                          300)["link_class"] == "uncalibrated"


def test_the_calibration_line_counts_cases():
    note = fit.calibration_note()
    assert note.startswith("rests on nine links of operator-harness kernels at 300 MHz on "
                           "the U280, one fit and one link each: ")
    assert "two meets (L1, L6): both linked at 300 MHz" in note
    assert "four thin (L4, L5, L7, L9): three linked at 300 MHz and one at 260 MHz" in note
    assert "two misses (L2, L3): one linked at 143 MHz and one did not route" in note
    assert note.endswith("fit-only rows (no link): L10, L11")


def test_the_classes_separate_the_rows_they_rest_on():
    """Every `meets` row linked at its fit's clock, every `misses` row did far worse, the
    margin lies between the `thin` and `meets` rows, and fit-only rows are counted in no
    class (a new row that breaks this needs the classes restated, docs/fit.md)."""
    rows = fit.linked_rows()
    assert [c["name"] for c in rows] == [f"L{i}" for i in range(1, 10)]
    for c in rows:
        cls = fit.row_class(c)
        if cls == "meets":
            assert c["link_routed"] and c["link_mhz"] == 300.0, c["name"]
        elif cls == "misses":
            assert not c["link_routed"] or c["link_mhz"] < 0.75 * c["fit_mhz"], c["name"]
    meets = [c["fit_wns_ns"] for c in rows if fit.row_class(c) == "meets"]
    thin = [c["fit_wns_ns"] for c in rows if fit.row_class(c) == "thin"]
    assert max(thin) < fit.MEETS_MARGIN_NS <= min(meets)
    assert max(c["fit_region_use"] for c in rows if fit._within(c)) <= fit.MEETS_REGION_USE
    # the link column is the kernel clock's own slack, not the design's
    assert {c["name"]: c["link_kernel_wns_ns"] for c in rows if fit.row_class(c) == "thin"} \
        == {"L4": 0.046, "L5": 0.044, "L7": 0.038, "L9": -0.507}
    assert all("link_wns_ns" not in c for c in fit.CALIBRATION)


CALIB = DATA / "calib"


@pytest.mark.parametrize("name", sorted(CLAIMS))
def test_the_stored_fits_read_back_into_their_rows(name):
    """The stored fit reports of the eleven rows (excerpts of the asp fit runs) read back
    into the numbers of their CALIBRATION row, placed WNS included, and into the claim the
    table supports."""
    work = CALIB / name
    res = fit.read_run(work, (work / "run_log.txt").read_text())  # vivado.log, cut
    res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3600, timed_out=False,
               synth_utilization={"lut": _row(name)["lut"]})
    v = fit.verdict(res)
    row = _row(name)
    assert v["wns_ns"] == row["fit_wns_ns"] and v["overlaps_first"] == row["fit_overlaps"]
    assert v["place_wns_ns"] == row["fit_place_wns_ns"]
    assert v["router_level"] == row["fit_level"]
    assert v["router_tiles_pct"] == row["fit_tiles_pct"]
    assert v["region_use"] == row["fit_region_use"]
    cls, mhz, note = CLAIMS[name]
    if v["wns_ns"] < 0:  # the verdict says the fit missed; the class follows
        assert cls == "misses"
    assert (v["link_class"], v["link_mhz"], v["link_note"]) == (cls, mhz, note)
    assert "rests on nine links" in v["calibration"]
    text = "\n".join(fit.render_run({**res, "verdict": v, "top": "op_krnl", "region": "r",
                                     "part": "p", "uncertainty_ns": 0.058,
                                     "wall_seconds": 1.0}))
    assert f"IN A LINK ({cls})" in text and "rests on nine links" in text


def test_tool_messages_name_no_design():
    """Warnings and the calibration line state a threshold, where it comes from and the
    reading: no calibration design's name, no remedy (REVISION.md section 8, item 5)."""
    import re as _re

    names = _re.compile(r"opspa|opk\d|opseq|spa2|engine|u_vacc|split it|replicate|"
                        r"block RAM|register them")
    texts = [fit.calibration_note(), fitwarn.case_lutram(), fitwarn.case_fanout(),
             fitwarn.case_share(311432)]
    for c in fit.CALIBRATION:
        texts.append(fit.link_class({"routed": True, "router_level": c["fit_level"],
                                     "wns_ns": c["fit_wns_ns"],
                                     "region_use": c["fit_region_use"]}, 3.333, 300)
                     ["link_note"])
    for t in texts:
        assert not names.search(t), t


def test_footprint_counts_dsp_sites_not_primitives():
    regions = fitparse.regions(CALIB / "L4" / "phys" / "phys_regions.tsv")
    fp = fit.footprint(regions)
    assert fp["scope"]["dsp"] == 8 * fp["scope"]["dsp_sites"]  # eight primitives a DSP48E2
    text = "\n".join(fit.render_footprint(fp))
    assert f"DSP sites {fp['scope']['dsp_sites']:,}" in text


def test_the_deploy_gate_checks_the_units_in_the_kernel(tmp_path):
    """A large study unit the kernel leaves out does not stop the link; a fit of a kernel
    without the unit is no fit of it (`--unit op_passthrough --sequencer` in a study with a
    large unit was refused for that unit)."""
    from agentsparse.harness import cli as hcli

    root = _study(tmp_path / "s")
    _rec(root, "synth_fpga", 106557)

    def gate(*unit):
        return hcli.fit_gate(root, argparse.Namespace(no_fit_check=False, package_only=False,
                                                      unit=list(unit) or None))

    assert gate("op_passthrough") == ""  # the built-in units only
    assert "big synthesized at 106,557 LUT" in gate()  # default: [harness] unit
    assert "big" in gate("op_passthrough", "big")
    rec = results.record(root, link="cost", tier="route_fpga", metrics={"lut": 9000},
                         params={"clk_mhz": 300, "fit": "pblock_dynamic_SLR0"}, unit="big",
                         tools={"vivado": "v", "fit_units": "op_passthrough,op_dense_small"})
    results.append(root, rec)
    assert fit.status(root, "big")["fit"] is None  # that kernel did not hold big
    assert "big" in gate("big")
    rec = results.record(root, link="cost", tier="route_fpga", metrics={"lut": 99000},
                         params={"clk_mhz": 300, "fit": "pblock_dynamic_SLR0"}, unit="big",
                         tools={"vivado": "v", "fit_units": "op_passthrough,big"})
    results.append(root, rec)
    assert gate("big") == ""


def test_asp_fit_takes_the_kernel_options_of_deploy_build(tmp_path):
    from agentsparse import cli as asp_cli
    from agentsparse.flow import fitcli

    ap = asp_cli.build_parser()
    argv = ["fit"]
    args = ap.parse_args([*argv, "--soft-reset", "--sequencer", "--engines", "unit_a=2",
                          "--no-dense-small"])
    assert args.sequencer and args.soft_reset and args.engines == "unit_a=2"
    assert fitcli.kernel_options(args) == ("--soft-reset --sequencer --no-dense-small "
                                           "--engines unit_a=2")
    # the study's kernel with the sequencer: prepare_kernel sees the option
    root = _study(tmp_path / "s")
    args = ap.parse_args([*argv, "--unit", "op_passthrough", "--soft-reset", "--sequencer"])
    k, _ = fitcli._kernel(args, root, tmp_path / "fit")
    build = json.loads((tmp_path / "fit" / "kernel" / "build.json").read_text())
    assert build.get("sequencer") and build.get("soft_reset")
    assert any(Path(s).name == "op_seq.sv" for s in k["sources"])
    assert k["options"] == "--soft-reset --sequencer"
    with pytest.raises(fit.FitError, match="--kernel"):
        fitcli._kernel(ap.parse_args([*argv, "--kernel", str(tmp_path), "--sequencer"]),
                       root, tmp_path / "fit2")


def test_early_warnings_state_what_the_calibration_counted():
    """Before: "at most 304 in kernels that linked at their clock, 774 to 888 in kernels that
    did not", contradicted by a kernel with both warnings (1,184 LUTRAM loads, fan-out 24,836)
    that linked at 300 MHz. Now counted from the rows' synthesis readings (docs/fit.md)."""
    seven = ("of the seven calibration kernels at or above it, three linked at 300 MHz, one "
             "at 260 MHz, one at 230 MHz, one at 143 MHz and one did not route; of the two "
             "calibration kernels below it, both linked at 300 MHz (docs/fit.md)")
    assert fitwarn.case_lutram() == "threshold 512 LUTRAM loads: " + seven
    assert fitwarn.case_fanout() == "threshold fan-out 5,000: " + seven
    assert fitwarn.case_share(311432) == (
        "threshold 25 %: of the four calibration kernels at or above it, one linked at 300 "
        "MHz, one at 230 MHz, one at 143 MHz and one did not route; of the five calibration "
        "kernels below it, four linked at 300 MHz and one at 260 MHz (docs/fit.md)")
    linked = {c["name"]: c for c in fit.linked_rows()}
    assert linked["L4"]["synth_lutram_loads"] >= fitwarn.LUTRAM_LOADS \
        and linked["L4"]["link_mhz"] == 300.0  # the kernel that contradicted the old text
