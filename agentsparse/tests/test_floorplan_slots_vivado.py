"""The half-SLR pblocks of asp floorplan apply's pre-place Tcl, made in Vivado on a routed
checkpoint of the U280 shell (2026-11-28): for each SLR, its two halves hold 0 sites outside
the SLR's dynamic-region pblock, and together exactly its sites, type by type. An earlier
form clipped the parent's clock-region ranges and held 420 to 960 slices a half more than
the parent.

Vivado opens the checkpoint (minutes, a host slot of kind synth; a vendor test). Name the
checkpoint with ASP_FP_SLOT_DCP (any routed link on xilinx_u280_gen3x16_xdma_1_202211_1;
a decode kernel's skeleton link was used); the test is skipped otherwise."""

from __future__ import annotations

import os
import re

import pytest

from agentsparse.floorplan import apply as ap
from agentsparse.hwtools.site import tool_path

DCP = os.environ.get("ASP_FP_SLOT_DCP")
pytestmark = [pytest.mark.vendor, pytest.mark.skipif(
    not DCP or tool_path("vivado") is None,
    reason="needs Vivado and a routed U280 checkpoint (ASP_FP_SLOT_DCP)")]

PROBE = r"""
proc allsites {pb} {
  # get_sites -of_objects a pblock returns no LAGUNA site: those of its LAGUNA ranges and
  # of the clock regions its CLOCKREGION ranges cover, too
  set ss [get_sites -quiet -of_objects [get_pblocks $pb]]
  foreach r [get_property GRID_RANGES [get_pblocks $pb]] {
    if {[string match LAGUNA_* $r]} { set ss [concat $ss [get_sites -quiet -range $r]] }
    if {[regexp {^CLOCKREGION_X(\d+)Y(\d+):CLOCKREGION_X(\d+)Y(\d+)$} $r -> a b c d]} {
      for {set x $a} {$x <= $c} {incr x} {
        for {set y $b} {$y <= $d} {incr y} {
          set ss [concat $ss [get_sites -quiet \
            -filter "SITE_TYPE == LAGUNA && CLOCK_REGION == X${x}Y${y}"]]
        }
      }
    }
  }
  return [lsort -unique $ss]
}
proc laguna_in {sites x0 x1 y0 y1} {
  set n 0
  foreach s $sites {
    if {![string match LAGUNA_* $s]} { continue }
    if {[regexp {X(\d+)Y(\d+)} [get_property CLOCK_REGION [get_sites $s]] -> x y]
        && $x >= $x0 && $x <= $x1 && $y >= $y0 && $y <= $y1} { incr n }
  }
  return $n
}
proc types {sites} {
  array set n {}
  foreach s $sites {
    if {[regexp {^(.+)_X\d+Y\d+$} $s -> t]} {
      if {[info exists n($t)]} { incr n($t) } else { set n($t) 1 }
    }
  }
  set out {}
  foreach t [lsort [array names n]] { lappend out "$t=$n($t)" }
  return $out
}
"""


def test_each_half_is_a_subset_of_its_parent_and_the_two_cover_it(tmp_path):
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.slots import vendor_slot

    lines = [f"open_checkpoint {DCP}", ap.SLOT_PROC, PROBE]
    for slr in range(3):
        par = f"pblock_dynamic_SLR{slr}"
        lines += [f"set ps [allsites {par}]",
                  "array unset in", "foreach s $ps { set in($s) 1 }",
                  f'puts "PARENT {slr} [types $ps]"']
        for h, (x0, x1) in enumerate(((0, 3), (4, 7))):
            name = f"asp_fp_SLR{slr}{'LR'[h]}"
            lines += [f"asp_fp_slot {name} {par} {x0} {x1} {4 * slr} {4 * slr + 3}",
                      # per half: its Laguna equals the parent's in the half's clock regions
                      f'puts "LAGUNA {name} [laguna_in [allsites {name}] {x0} {x1} {4 * slr} '
                      f'{4 * slr + 3}] [laguna_in $ps {x0} {x1} {4 * slr} {4 * slr + 3}]"',
                      f"set cs{h} [allsites {name}]",
                      f"set out 0; foreach s $cs{h} {{ if {{![info exists in($s)]}} "
                      "{ incr out } }",
                      f'puts "OUTSIDE {name} $out"']
        lines.append(f'puts "HALVES {slr} [types [concat $cs0 $cs1]]"')
    tcl = tmp_path / "probe.tcl"
    tcl.write_text("\n".join(lines) + "\n")
    with vendor_slot("vivado", kind="synth"):
        r = launch.run("vivado", ["-mode", "batch", "-nojournal", "-nolog", "-source",
                                  str(tcl)], cwd=tmp_path, timeout=3600)
    out = r.output
    assert r.ok, out[-3000:]
    outside = dict(re.findall(r"^OUTSIDE (\S+) (\d+)$", out, re.M))
    assert len(outside) == 6 and set(outside.values()) == {"0"}, outside
    parents = dict(re.findall(r"^PARENT (\d) (.*)$", out, re.M))
    halves = dict(re.findall(r"^HALVES (\d) (.*)$", out, re.M))
    assert parents and parents == halves  # every site type, every count
    # per half (until 2026-11-28: the left halves held none, the right ones carried
    # the check): each half's Laguna is the parent's in its clock regions, and not none
    lag = re.findall(r"^LAGUNA (\S+) (\d+) (\d+)$", out, re.M)
    assert len(lag) == 6 and all(a == b and int(a) > 0 for _n, a, b in lag), lag
    # Vivado echoes the sourced Tcl (the proc's own text, lines starting "#"): only a
    # printed message counts
    assert not re.search(r"^ASP_FLOORPLAN_SLOT \S+: range .* left out", out, re.M)
