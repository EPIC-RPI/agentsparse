"""The vendor check of the clock-coverage Tcl (hwtools/tcl/asp_clocks.tcl), not run by the
test suite. First the single-clock control (one_clock.sv: a block RAM, a DSP and SRLs, one
clock), which must read "met" / "fits" with its coverage read as covered; then the
two-clock design (two_clock.sv: clk constrained, clk2 not), which must read "failed" /
"not timed" with a reason naming clk2. Each through out-of-context synthesis, place and
route, and asp fit's run. Run under a vendor slot from the repository root:

    ASP_SLOT_POLICY=wait python tests/data/two_clock/check_vendor.py <scratch dir>

Expected: six lines, the first three "met", "met", "fits" (coverage True), the last three
"failed", "failed", "not timed" naming clk2; exit 0. Any other line: exit 1, and the Tcl
or its parser is wrong (the printed note says which reading)."""

from __future__ import annotations

import sys
from pathlib import Path

from agentsparse.flow import fit
from agentsparse.hwtools import vivado

HERE = Path(__file__).parent


def _three(top: str, out: Path) -> list[tuple[str | None, bool | None, str]]:
    src = [str(HERE / f"{top}.sv")]
    rows = []
    for impl in (False, True):
        r = vivado.ooc(src, top, "clk", 300, impl=impl,
                       workdir=out / top / ("impl" if impl else "synth"))
        stage = (r.get("impl") if impl else r.get("synth")) or {}
        cover = (stage.get("clock_coverage") or {}).get("ok")
        rows.append((r.get("timing"), cover, vivado.timing_note(stage) or str(r.get("error"))))
    f = fit.run({"top": top, "clk_port": "clk", "sources": src}, out / top / "fit",
                clk_mhz=300, region=None)
    v = f.get("verdict") or {}
    rows.append((v.get("call"), (f.get("clock_coverage") or {}).get("ok"), str(v.get("why"))))
    return rows


def main(out: Path) -> int:
    control = _three("one_clock", out)  # first: a wrong "failed" here means the Tcl is wrong
    two = _three("two_clock", out)
    for call, cover, why in control + two:
        print(call, "| coverage", cover, "|", why)
    good = [c for c, _, _ in control] == ["met", "met", "fits"] \
        and all(cov is True for _, cov, _ in control) \
        and [c for c, _, _ in two] == ["failed", "failed", "not timed"] \
        and all("clk2" in w for _, _, w in two)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
