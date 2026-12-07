"""A second clock domain is not "timing met" (out-of-context synthesis, ``asp synth
--impl`` and ``asp fit``): the flow writes one ``create_clock`` on the clock port, so
registers of another clock are untimed and WNS / WHS say nothing about them. The Tcl
(``hwtools/tcl/asp_clocks.tcl``) writes the clock facts and Vivado's ``check_timing``; the
Python fails the timing verdict on them.

No Vivado here: the reports are canned, in the formats the Tcl writes (``<stage>_clocks.txt``)
and Vivado prints (``check_timing``, the Check Timing section of ``report_timing_summary``:
the captured synthesis report of ``tests/fixtures/vivado`` with its ``no_clock`` section
rewritten as Vivado words a design with an unconstrained ``clk2``).

THE TCL HAS NOT BEEN EXECUTED (no vendor tool in this wave). The check to run under a vendor
slot, from the repository root (``tests/data/two_clock/check_vendor.py``: first a single-clock
control with a block RAM, a DSP and SRLs that must read ``met`` / ``fits``, then the two-clock
design, three lines ``failed`` / ``not timed`` naming ``clk2``; exit 0)::

    ASP_SLOT_POLICY=wait python tests/data/two_clock/check_vendor.py <scratch dir>
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from agentsparse.flow import fit
from agentsparse.hwtools import site as site_mod
from agentsparse.hwtools import vivado

FIX = Path(__file__).parent / "fixtures" / "vivado"
TWO_CLOCK_SV = Path(__file__).parent / "data" / "two_clock" / "two_clock.sv"

# asp_clock_facts of two_clock.sv (clk constrained, clk2 not): 16 register clock pins, the
# 8 of qb reached by no clock, their clock net started at the port clk2
FACTS_TWO = ("clock\tclk\t3.333\tclk\nregister_clock_pins\t16\nunclocked_clock_pins\t8\n"
             "unclocked_pin\tqb_reg[0]/C\tclk2\nunclocked_pin\tqb_reg[1]/C\tclk2\n")
FACTS_ONE = "clock\tclk\t3.333\tclk\nregister_clock_pins\t16\nunclocked_clock_pins\t0\n"
FACTS_TWO_DEFINED = ("clock\tclk\t3.333\tclk\nclock\tclk_div\t6.666\tu_div/q_reg/Q\n"
                     "register_clock_pins\t16\nunclocked_clock_pins\t0\n")
NO_CLOCK = """1. checking no_clock (8)
-----------------------
 There are 8 register/latch pins with no clock driven by root clock pin: clk2 (HIGH)

qb_reg[0]/C
qb_reg[1]/C
"""


def _summary_with_no_clock(name: str = "synth_timing_summary.rpt") -> str:
    """A captured timing summary (synthesis: WNS +1.685 ns), its no_clock section as Vivado
    prints it for eight registers clocked from an unconstrained port."""
    text = (FIX / name).read_text()
    assert "1. checking no_clock (0)\n" in text
    text = text.replace("1. checking no_clock (0)\n", "1. checking no_clock (8)\n")  # both
    return text.replace(" There are 0 register/latch pins with no clock.",
                        " There are 8 register/latch pins with no clock driven by root clock "
                        "pin: clk2 (HIGH)", 1)


def test_parse_check_timing_of_the_captured_and_a_two_clock_report():
    ok = vivado.parse_check_timing((FIX / "synth_timing_summary.rpt").read_text())
    assert ok["no_clock"] == 0 and ok["no_input_delay"] == 34 and ok["multiple_clock"] == 0
    assert ok["no_clock_roots"] == []
    bad = vivado.parse_check_timing(_summary_with_no_clock())
    assert bad["no_clock"] == 8 and bad["no_clock_roots"] == ["clk2"]
    assert vivado.parse_check_timing(NO_CLOCK)["no_clock"] == 8


def test_parse_clock_facts():
    f = vivado.parse_clock_facts(FACTS_TWO)
    assert [c["name"] for c in f["clocks"]] == ["clk"] and f["clocks"][0]["period_ns"] == 3.333
    assert f["register_clock_pins"] == 16 and f["unclocked_clock_pins"] == 8
    assert f["unclocked_pins"][0] == {"pin": "qb_reg[0]/C", "from": ["clk2"]}
    assert vivado.parse_clock_facts("error\tall_registers: no design")["errors"]


def _stage(**kw):
    return {"wns_ns": 1.685, "whs_ns": 0.05, "timed": True,
            "utilization": {"lut": 10, "ff": 16}, **kw}


def test_a_second_clock_domain_fails_the_verdict_and_says_why():
    """Before: WNS +1.685 and WHS +0.05 read "met" with clk2's registers untimed."""
    two = _stage(clock_facts=vivado.parse_clock_facts(FACTS_TWO))
    assert vivado.timing_verdict(two) == "failed"
    note = vivado.timing_note(two)
    assert "8 of 16 register clock pins are reached by no constrained clock" in note
    assert "driven from clk2" in note and "untimed" in note
    # check_timing alone (an older facts-less run of the new Tcl, or the summary's section)
    ct = _stage(check_timing=vivado.parse_check_timing(NO_CLOCK))
    assert vivado.timing_verdict(ct) == "failed"
    assert "8 register/latch pins with no clock (root clock pin clk2)" in vivado.timing_note(ct)
    # two clocks defined (a derived clock): refused until multi-clock constraints exist
    two_def = _stage(clock_facts=vivado.parse_clock_facts(FACTS_TWO_DEFINED))
    assert vivado.timing_verdict(two_def) == "failed"
    assert "2 clocks defined (clk, clk_div)" in vivado.timing_note(two_def)
    assert "more than one clock is not supported yet" in vivado.timing_note(two_def)
    assert "untimed" not in vivado.timing_note(two_def)  # both clocks may well be timed
    # one clock reaching every register: met, as before; no facts at all: as before
    one = _stage(clock_facts=vivado.parse_clock_facts(FACTS_ONE),
                 check_timing=vivado.parse_check_timing(
                     (FIX / "synth_timing_summary.rpt").read_text()))
    assert vivado.timing_verdict(one) == "met" and vivado.timing_note(one) == ""
    assert vivado.timing_verdict(_stage()) == "met"


def test_check_timing_decides_and_the_facts_name_the_pins():
    """Vivado's check_timing decides when it was read; the Tcl facts name the pins, decide
    only without it, and a disagreement, a facts error or no reading at all is a note."""
    ct_bad = vivado.parse_check_timing(NO_CLOCK)
    ct_ok = vivado.parse_check_timing((FIX / "synth_timing_summary.rpt").read_text())
    facts_bad = vivado.parse_clock_facts(FACTS_TWO)
    facts_ok = vivado.parse_clock_facts(FACTS_ONE)
    both = vivado.clock_coverage({"check_timing": ct_bad, "clock_facts": facts_bad})
    assert both["ok"] is False and "e.g. qb_reg[0]/C, qb_reg[1]/C" in both["why"]
    # facts say 8, check_timing says 0: check_timing decides, the record says so
    dis = vivado.clock_coverage({"check_timing": ct_ok, "clock_facts": facts_bad})
    assert dis["ok"] is True and "clock readings disagree" in dis["note"]
    dis2 = vivado.clock_coverage({"check_timing": ct_bad, "clock_facts": facts_ok})
    assert dis2["ok"] is False and "clock readings disagree" in dis2["note"]
    assert "clock readings disagree" in vivado.timing_note(_stage(check_timing=ct_ok,
                                                                  clock_facts=facts_bad))
    # a facts error line is read
    err = vivado.clock_coverage({"check_timing": ct_ok, "clock_facts": vivado.parse_clock_facts(
        "clock\tclk\t3.333\tclk\nerror\tinvalid command name all_registers\n")})
    assert err["ok"] is True and "clock facts incomplete: invalid command name" in err["note"]
    # no reading at all: the old WNS rule, and the note says the coverage was not checked
    old_run = {"clock_facts": None, "check_timing": None, "clock_reading_due": False}
    none = vivado.clock_coverage(old_run)
    assert none["ok"] is None and "clock coverage not checked" in none["note"]
    assert vivado.timing_verdict(_stage(**old_run)) == "met"
    assert "clock coverage not checked" in vivado.timing_note(_stage(**old_run))
    # a stage that never went through a report reading (built by a caller): no claim
    assert vivado.clock_coverage({}) == {"ok": None, "why": "", "note": ""}
    assert vivado.timing_note(_stage()) == ""


# Real stored timing summaries of single-clock designs (cut to the Check Timing section and
# the design and clock summaries; host paths left out), which must read covered
REAL = Path(__file__).parent / "data" / "check_timing"


@pytest.mark.parametrize("name", sorted(p.name for p in REAL.glob("*.rpt")))
def test_real_single_clock_summaries_read_covered(name):
    text = (REAL / name).read_text()
    ct = vivado.parse_check_timing(text)
    assert ct["no_clock"] == 0 and "constant_clock" in ct
    cover = vivado.clock_coverage({"check_timing": ct})
    assert cover["ok"] is True and cover["note"] == ""
    stage = {**vivado.parse_timing_summary(text), "check_timing": ct,
             "utilization": {"lut": 1, "ff": 1}}
    assert vivado.timing_verdict(stage) == ("met" if stage["wns_ns"] >= 0 else "failed")


def _fake_vivado(tmp_path: Path, monkeypatch, facts: str | None, summary: str) -> None:
    """A stand-in 'vivado' writing the captured reports, the given timing summary and clock
    facts (as vivado_ooc.tcl and asp_clocks.tcl write them) into <outdir>."""
    fx = tmp_path / "fx"
    fx.mkdir()
    for f in FIX.glob("synth_*"):
        shutil.copy(f, fx / f.name)
    for f in FIX.glob("impl_*"):
        shutil.copy(f, fx / f.name)
    (fx / "synth_timing_summary.rpt").write_text(summary)
    if facts == FACTS_TWO:  # Vivado's own check after implementation says the same
        (fx / "impl_timing_summary.rpt").write_text(
            _summary_with_no_clock("impl_timing_summary.rpt"))
    if facts is not None:
        (fx / "synth_clocks.txt").write_text(facts)
        (fx / "impl_clocks.txt").write_text(facts)
    script = tmp_path / "vivado"
    script.write_text(
        "#!/bin/sh\necho '# Vivado v2099.1 (64-bit)'\n"
        'while [ $# -gt 0 ] && [ "$1" != "-tclargs" ]; do shift; done\n'
        '[ $# -eq 0 ] && exit 0; shift; out=$1; impl=$6\n'
        f'cp {fx}/synth_* "$out"/\necho "AGENTSPARSE_SYNTH_DONE 24"\n'
        f'if [ "$impl" = 1 ]; then cp {fx}/impl_* "$out"/; echo "AGENTSPARSE_IMPL_DONE 9"; fi\n')
    script.chmod(0o755)
    (tmp_path / "site.json").write_text(json.dumps({"tools": {"vivado": str(script)},
                                                    "part": "xcfake-part"}))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()


@pytest.mark.parametrize("impl", [False, True])
def test_ooc_refuses_a_design_with_an_untimed_clock(tmp_path, monkeypatch, impl,
                                                     isolated_slots):
    _fake_vivado(tmp_path, monkeypatch, FACTS_TWO, _summary_with_no_clock())
    try:
        r = vivado.ooc([TWO_CLOCK_SV], "two_clock", "clk", 300, impl=impl,
                       workdir=tmp_path / "wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] is True  # the flow ran and its reports parsed ...
    assert r["timing"] == "failed" and r["timing_met"] is False  # ... the timing is not met
    stage = r["impl"] if impl else r["synth"]
    assert stage["clock_coverage"]["ok"] is False
    assert "clk2" in vivado.timing_note(stage)


def test_ooc_clears_an_earlier_runs_clock_facts(tmp_path, monkeypatch, isolated_slots):
    """A run that leaves no facts is not judged by the previous run's."""
    _fake_vivado(tmp_path, monkeypatch, None, (FIX / "synth_timing_summary.rpt").read_text())
    (tmp_path / "wd").mkdir()
    (tmp_path / "wd" / "synth_clocks.txt").write_text(FACTS_TWO)
    try:
        r = vivado.ooc([TWO_CLOCK_SV], "two_clock", "clk", 300, workdir=tmp_path / "wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["timing"] == "met" and r["synth"]["clock_facts"] is None


def test_the_clock_search_says_why_no_clock_passes(tmp_path, monkeypatch,
                                                   isolated_slots):
    _fake_vivado(tmp_path, monkeypatch, FACTS_TWO, _summary_with_no_clock())
    try:
        r = vivado.find_fmax([TWO_CLOCK_SV], "two_clock", "clk", 300, workdir=tmp_path / "s")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] is False and r["error"].startswith("timing not verified:")
    assert "clk2" in r["error"] and len(r["runs"]) == 1


def test_fit_of_a_kernel_with_an_untimed_clock_has_no_timing_verdict(tmp_path):
    """asp fit: a routed fit whose route stage has registers no clock reaches is "not
    timed" (no link class, the record not ok), whatever its WNS."""
    work = tmp_path / "w"
    shutil.copytree(Path(__file__).parent / "data" / "fit" / "calib" / "L1", work)
    (work / "route_clocks.txt").write_text(FACTS_TWO)
    res = fit.read_run(work, (work / "run_log.txt").read_text())
    res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3600, timed_out=False)
    v = fit.verdict(res)
    assert v["call"] == "not timed" and "link_class" not in v and v["clock_mhz"] is None
    assert "reached by no constrained clock" in v["why"] and "clk2" in v["why"]
    (work / "route_clocks.txt").write_text(FACTS_ONE)
    res = fit.read_run(work, (work / "run_log.txt").read_text())
    res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3600, timed_out=False)
    assert fit.verdict(res)["call"] == "fits"


def test_the_tcl_writes_the_facts_the_parser_reads():
    """The Tcl has not run here: at least its output keys and file names are the parser's,
    and both out-of-context scripts source it for every timed stage."""
    tcl = Path(vivado.__file__).parent / "tcl"
    body = (tcl / "asp_clocks.tcl").read_text()
    for key in ("clock\\t", "register_clock_pins\\t", "unclocked_clock_pins\\t",
                "unclocked_pin\\t", "${stage}_clocks.txt", "${stage}_check_timing.rpt",
                "check_timing -verbose", "all_registers -clock_pins"):
        assert key in body, key
    ooc = (tcl / "vivado_ooc.tcl").read_text()
    assert "asp_clock_facts $outdir synth" in ooc and "asp_clock_facts $outdir impl" in ooc
    fo = (tcl / "fit_ooc.tcl").read_text()
    assert "asp_clock_facts $outdir synth" in fo and "asp_clock_facts $outdir route" in fo
    assert "[catch {check_timing -verbose" in body  # check_timing's own error is caught
    # never-executed Tcl must not abort a run (after route_design it would lose its reports)
    for text in (ooc, fo):
        calls = [ln for ln in text.splitlines() if "asp_clock_facts $outdir" in ln
                 or "asp_clocks.tcl]" in ln and ln.lstrip().startswith(("source", "if"))]
        assert calls and all(ln.lstrip().startswith("if {[catch {") for ln in calls), calls


def test_tied_clock_pins_do_not_fail_a_single_clock_kernel():
    """A DSP with no internal register or an unused block RAM port has its clock pin tied
    off; if the facts still counted such pins, check_timing (no_clock 0) decides and the
    disagreement is a note, never a failure (one stored fit held 164 register-less DSPs)."""
    facts = vivado.parse_clock_facts("clock\tclk\t3.333\tap_clk\nregister_clock_pins\t50000\n"
                                     "tied_clock_pins\t164\nunclocked_clock_pins\t164\n")
    assert facts["tied_clock_pins"] == 164
    ct = vivado.parse_check_timing((REAL / "fit_route_kernel.rpt").read_text())
    cover = vivado.clock_coverage({"clock_facts": facts, "check_timing": ct})
    assert cover["ok"] is True and "clock readings disagree" in cover["note"]
    assert vivado.timing_verdict(_stage(clock_facts=facts, check_timing=ct)) == "met"


def test_an_empty_check_timing_file_does_not_hide_the_summarys_section(tmp_path):
    """Before: an empty <stage>_check_timing.rpt and a facts error line read ok None and the
    stage passed on WNS (fail open)."""
    (tmp_path / "synth_check_timing.rpt").write_text("")
    (tmp_path / "synth_clocks.txt").write_text("error\tinvalid command name all_registers\n")
    summary = _summary_with_no_clock()
    got = vivado.clock_reading(tmp_path, "synth", summary)
    assert got["check_timing"]["no_clock"] == 8 and got["clock_coverage"]["ok"] is False
    assert "clock facts incomplete" in got["clock_coverage"]["note"]
    # neither file says anything and the summary has no section: failed, with the reason
    got = vivado.clock_reading(tmp_path, "synth", "no sections here")
    assert got["clock_coverage"]["ok"] is False
    assert "clock coverage could not be read" in got["clock_coverage"]["why"]
    assert "invalid command name all_registers" in got["clock_coverage"]["why"]
    stage = _stage(**{k: v for k, v in got.items() if k != "clock_coverage"})
    assert vivado.timing_verdict(stage) == "failed"
    # a run before asp_clocks.tcl (neither file) and no section: not checked, the old rule
    got = vivado.clock_reading(tmp_path / "old", "synth", "no sections here")
    assert got["clock_coverage"]["ok"] is None
    assert "clock coverage not checked" in got["clock_coverage"]["note"]


def test_no_clock_defined_says_the_port_is_probably_misnamed():
    facts = vivado.parse_clock_facts("register_clock_pins\t16\nunclocked_clock_pins\t16\n")
    note = vivado.timing_note(_stage(clock_facts=facts))
    assert "no clock is defined although the design holds registers" in note
    assert "the one the flow constrains (clk)" in note


def test_the_summarys_own_section_decides_without_a_check_timing_file(tmp_path):
    got = vivado.clock_reading(tmp_path, "synth", _summary_with_no_clock())
    assert got["check_timing"]["no_clock"] == 8 and got["clock_coverage"]["ok"] is False


def test_the_clock_search_keeps_the_best_probes_clock_facts(tmp_path, monkeypatch,
                                                            isolated_slots):
    _fake_vivado(tmp_path, monkeypatch, FACTS_ONE, (FIX / "synth_timing_summary.rpt").read_text())
    try:
        r = vivado.find_fmax([TWO_CLOCK_SV], "two_clock", "clk", 300, workdir=tmp_path / "s",
                             max_runs=2)
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] is True
    assert (tmp_path / "s" / "synth_clocks.txt").read_text() == FACTS_ONE


def test_inconsistent_check_timing_counts_read_the_larger():
    """A count listed twice (contents, then the section) that disagrees, as in a cut or
    damaged report: the larger decides, so a damaged report cannot read covered."""
    text = "1. checking no_clock (8)\n...\n1. checking no_clock (0)\n"
    assert vivado.parse_check_timing(text)["no_clock"] == 8
    text = "1. checking no_clock (0)\n...\n1. checking no_clock (8)\n"
    assert vivado.parse_check_timing(text)["no_clock"] == 8


def test_the_tcl_lines_reach_the_note(tmp_path):
    """Before: an error of the clock Tcl was only in vivado.log."""
    (tmp_path / "synth_clocks.txt").write_text(FACTS_ONE)
    log = ("AGENTSPARSE_NO_CHECK_TIMING synth: ERROR: [Common 17-53] no design\n"
           "AGENTSPARSE_CLOCK_FACTS_DONE synth\n")
    got = vivado.clock_reading(tmp_path, "synth", "", log)
    assert got["clock_tcl_errors"] == ["ERROR: [Common 17-53] no design"]
    assert "clock Tcl: ERROR: [Common 17-53] no design" in got["clock_coverage"]["note"]
    assert vivado.clock_reading(tmp_path, "impl", "", log)["clock_tcl_errors"] == []


def test_a_fit_stopped_during_the_clock_check_is_routed_with_the_check_unfinished(tmp_path):
    """fit_ooc.tcl writes AGENTSPARSE_FIT_ROUTED before the route stage's clock check: a
    budget stop during check_timing reads as routed, its note says the check did not
    finish, and its record is not ok."""
    from agentsparse.flow import fit

    tcl = (Path(vivado.__file__).parent / "tcl" / "fit_ooc.tcl").read_text()
    assert tcl.index('puts "AGENTSPARSE_FIT_ROUTED') < tcl.index("asp_clock_facts $outdir route")
    work = tmp_path / "w"
    shutil.copytree(Path(__file__).parent / "data" / "fit" / "calib" / "L1", work)
    (work / "synth_clocks.txt").write_text(FACTS_ONE)
    (work / "route_clocks.txt").write_text("clock\tclk\t3.333\tclk\n")  # cut short
    log = (work / "run_log.txt").read_text() + "AGENTSPARSE_CLOCK_FACTS_DONE synth\n"
    res = fit.read_run(work, log)
    res.update(period_ns=3.333, clk_mhz=300.0, budget_s=3600, timed_out=True)
    assert res["stage"] in ("routed", "done")
    v = fit.verdict(res)
    assert "clock check not finished" in v["why"] and v["clock_unverified"]
    assert v["call"] != "not timed"


def test_a_failed_clock_proc_is_an_error_not_an_unfinished_check(tmp_path):
    """The caller's AGENTSPARSE_NO_CLOCK_FACTS line means the proc failed, not that
    the run stopped during it; and only a line of its own counts (M6): Vivado's echo of the
    sourced Tcl, `# puts "..."`, is not the marker."""
    (tmp_path / "route_clocks.txt").write_text("clock\tclk\t3.333\tclk\n")
    failed = vivado.clock_reading(tmp_path, "route", "",
                                  "AGENTSPARSE_NO_CLOCK_FACTS route: invalid command\n")
    assert failed["clock_check_unfinished"] is False
    assert failed["clock_tcl_errors"] == ["invalid command"]
    echoed = vivado.clock_reading(tmp_path, "route", "",
                                  '# puts "AGENTSPARSE_CLOCK_FACTS_DONE route"\n'
                                  '# puts "AGENTSPARSE_NO_CLOCK_FACTS route: $err"\n')
    assert echoed["clock_check_unfinished"] is True and echoed["clock_tcl_errors"] == []
    done = vivado.clock_reading(tmp_path, "route", "", "AGENTSPARSE_CLOCK_FACTS_DONE route\n")
    assert done["clock_check_unfinished"] is False
