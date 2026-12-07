"""asp_clocks.tcl run by tclsh against a stand-in for Vivado's commands
(tests/data/clock_facts_mock.tcl), whose every query returns fresh object handles: the
facts must come from the objects' names, never from comparing objects in Tcl, which in
Vivado builds every object's name one by one (pLCA8, 2026-11-25: the check had not
finished after 23 min on a 43k flip-flop, 512-DSP module). A second clock must still be
caught, tied and unconnected clock pins left out. No Vivado here: the real-tool check is
tests/data/two_clock/check_vendor.py."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.hwtools import vivado

TCL = Path(vivado.__file__).parent / "tcl" / "asp_clocks.tcl"
MOCK = Path(__file__).parent / "data" / "clock_facts_mock.tcl"
TCLSH = shutil.which("tclsh") or shutil.which("tclsh8.6")
pytestmark = pytest.mark.skipif(TCLSH is None, reason="no tclsh on PATH")


def _run(tmp_path: Path, design: str, n: int = 0, timeout: float = 120,
         bound: int | None = None) -> tuple[dict, str]:
    r = subprocess.run([TCLSH, str(MOCK), str(tmp_path), "synth", design, str(n), str(TCL),
                        "" if bound is None else str(bound)],
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr
    facts = vivado.parse_clock_facts((tmp_path / "synth_clocks.txt").read_text())
    return facts, r.stdout


def test_a_second_clock_is_caught_by_name(tmp_path):
    facts, out = _run(tmp_path, "small")
    assert facts["errors"] == []
    assert facts["register_clock_pins"] == 4  # a, b on clk; c, d on the unconstrained clk2
    assert facts["tied_clock_pins"] == 2  # the DSP's tied clock, the unconnected RAM port
    assert facts["unclocked_clock_pins"] == 2
    assert [p["pin"] for p in facts["unclocked_pins"]] == ["c_reg/C", "d_reg/C"]
    assert all(p["from"] == ["clk2"] for p in facts["unclocked_pins"])
    assert "AGENTSPARSE_CLOCK_FACTS_DONE synth" in out
    assert re.search(r"^AGENTSPARSE_CLOCK_FACTS_TIME synth [\d.]+$", out, re.M)


def _names(out: str) -> int:
    return int(re.search(r"^MOCK_PIN_NAMES (\d+)$", out, re.M).group(1))


def test_a_large_single_clock_module_reads_covered_without_a_name(tmp_path):
    """The passing case builds no pin name: the counts are Vivado's (the 43k flip-flop
    module that stalled passed: every name it built was the cost)."""
    facts, out = _run(tmp_path, "big", 43_000)
    assert facts["errors"] == []
    assert facts["register_clock_pins"] == 43_000 and facts["tied_clock_pins"] == 0
    assert facts["unclocked_clock_pins"] == 0
    assert _names(out) == 0


def test_a_large_failing_module_names_its_unclocked_pins_within_the_bound(tmp_path):
    facts, out = _run(tmp_path, "bigfail", 10_000)
    assert facts["unclocked_clock_pins"] == 3
    assert [p["pin"] for p in facts["unclocked_pins"]] == ["r9997/C", "r9998/C", "r9999/C"]
    assert all(p["from"] == ["clk2"] for p in facts["unclocked_pins"])
    facts, out = _run(tmp_path, "bigfail", 10_000, bound=5_000)
    assert facts["unclocked_clock_pins"] == 3 and facts["unclocked_pins"] == []
    assert _names(out) == 0
    text = (tmp_path / "synth_clocks.txt").read_text()
    assert "unclocked_unnamed\t10000 register clock pins, above the 5000 named" in text, text


def test_a_register_clock_pin_on_a_constant_net_is_tied(tmp_path):
    facts, _ = _run(tmp_path, "bigtied", 1_000)
    assert facts["tied_clock_pins"] == 1 and facts["unclocked_clock_pins"] == 0
    # above the bound it is not matched: counted live, so unclocked (the safe side)
    facts, _ = _run(tmp_path, "bigtied", 1_000, bound=100)
    assert facts["tied_clock_pins"] == 0 and facts["unclocked_clock_pins"] == 1
    assert "tied_unmatched\t1" in (tmp_path / "synth_clocks.txt").read_text()


def test_no_tcl_loop_walks_a_vivado_collection():
    """Every foreach of the proc walks the clocks, a list of names (asp_names), or the
    first 20 unclocked pins; never a pin collection itself."""
    body = TCL.read_text()
    proc = body[body.index("proc asp_clock_facts"):]
    loops = re.findall(r"foreach\s+(\w+)\s+(\[[^\]]*\]+|\$\w+)", proc)
    assert loops, proc
    for var, over in loops:
        ok = over in ("$clocks", "$all_names", "$live_names") \
            or over.startswith(("[asp_names", "[lrange $missing"))
        assert ok, f"foreach {var} {over}"


@pytest.mark.parametrize("design", ["ramtied", "ramunconn"])
def test_a_reached_tied_clock_pin_does_not_cancel_an_unclocked_register(tmp_path, design):
    """A clock that reaches port A of a block RAM may return its tied (or
    unconnected) port B clock pin too; live - reached then read 0 with c_reg unclocked."""
    facts, _ = _run(tmp_path, design)
    assert facts["errors"] == []
    assert (facts["register_clock_pins"], facts["tied_clock_pins"],
            facts["unclocked_clock_pins"]) == (3, 1, 1)
    assert [p["pin"] for p in facts["unclocked_pins"]] == ["c_reg/C"]


def test_a_design_with_no_clock_reads_every_register_unclocked(tmp_path):
    facts, _ = _run(tmp_path, "noclock")
    assert facts["errors"] == [] and facts["clocks"] == []
    assert facts["unclocked_clock_pins"] == 3
    assert sorted(p["pin"] for p in facts["unclocked_pins"]) == ["a_reg/C", "c_reg/C",
                                                                 "ram/CLKA"]


def test_more_reached_than_live_pins_is_an_error_not_a_count(tmp_path):
    """Above the name bound the count cannot be checked by names: a negative count is an
    error line and no unclocked count, so the check fails unless check_timing decides."""
    facts, _ = _run(tmp_path, "ghost", bound=1)
    assert facts["unclocked_clock_pins"] is None
    assert any("reached by a clock but only" in e for e in facts["errors"]), facts


def test_only_the_constant_nets_clock_pins_are_named(tmp_path):
    """The IS_CLOCK filter: the constant nets reach every tied input (1,000 R pins here);
    only their clock pins are taken, so the names built stay those of the register clock
    pins and the one tied pin."""
    facts, out = _run(tmp_path, "bigtied", 1_000)
    assert facts["tied_clock_pins"] == 1
    assert _names(out) <= 2 * 1_001 + 2, _names(out)


def test_above_the_bound_an_unconnected_reached_pin_is_filtered_out(tmp_path):
    """Above the name bound the counts alone decide: the reached pins' unconnected ones are
    taken out, so the unclocked register still counts (named by check_timing)."""
    facts, _ = _run(tmp_path, "ramunconn", bound=1)
    assert (facts["tied_clock_pins"], facts["unclocked_clock_pins"]) == (1, 1)
    assert "unclocked_unnamed" in (tmp_path / "synth_clocks.txt").read_text()


def test_the_caveats_above_the_bound_reach_the_note(tmp_path):
    facts, _ = _run(tmp_path, "bigtied", 1_000, bound=100)
    assert any("not matched to registers" in c for c in facts["caveats"])
    cover = vivado.clock_coverage({"clock_facts": facts})
    assert cover["ok"] is False and "not matched to registers" in cover["note"]
