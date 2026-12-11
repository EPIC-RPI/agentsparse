#!/usr/bin/env python3
"""A repeat link of the bitstream on the card against the original (link/RELINK.md, "What
'same result' means"): the floorplanned top, the clock v++ chose, the worst slack before and
after the post-route phys_opt, and the routed utilisation, each beside the committed
original (evidence/link/) with its band. Reads the link directory only; no vendor tool.

    python link/relink_compare.py LINK_DIR [--orig-top FILE] [--out FILE]
    (default --out LINK_DIR/compare.md; --orig-top: the original link's fp/apply/hdl/dk_top.v)
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
EV = STUDY / "evidence" / "link"
IMPL = "_x/link/vivado/vpl/prj/prj.runs/impl_1"
# the original's figures (evidence/link/*.txt) and the bands a repeat must fall in
ORIG_CLOCK = 299.8
CLOCK_MIN = 298.0           # v++'s scaled clock; below it the repeat is a slower bitstream
WNS_BAND = (-0.25, 0.10)    # post-route phys_opt WNS, ns (original -0.002)
UTIL_TOL = 0.01             # routed device utilisation per resource, relative


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def util_rows(text: str) -> dict[str, float]:
    out = {}
    for lab in ("CLB LUTs", "CLB Registers", "Block RAM Tile", "DSPs"):
        m = re.search(r"^\|\s*" + re.escape(lab) + r"\s*\|\s*([\d.]+)", text, re.M)
        if m:
            out[lab] = float(m.group(1))
    return out


def wns(text: str) -> float | None:
    m = re.search(r"WNS\(ns\).*\n.*\n\s*(-?[\d.]+)", text)
    return float(m.group(1)) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("link", type=Path)
    ap.add_argument("--orig-top", type=Path, help="the original's applied top, if at hand")
    ap.add_argument("--out", type=Path, help="default LINK_DIR/compare.md")
    a = ap.parse_args()
    d = a.link
    rows, ok = [], True

    def row(what, orig, new, verdict):
        nonlocal ok
        ok &= verdict in ("same", "within band", "n/a")
        rows.append(f"| {what} | {orig} | {new} | {verdict} |")

    # the floorplanned top and pre-place Tcl: the original's digests are committed
    # (link/link_1b_n2/applied.sha256); --orig-top compares against a file instead
    want = dict(reversed(ln.split()) for ln in
                (HERE / "link_1b_n2" / "applied.sha256").read_text().splitlines())
    if a.orig_top:
        want["fp/apply/hdl/dk_top.v"] = sha(a.orig_top)
    for rel, h in sorted(want.items()):
        f = d / rel
        got = sha(f) if f.is_file() else None
        row(rel, h[:16], got and got[:16], "n/a" if got is None
            else ("same" if got == h else "DIFFERENT"))
    log = (d / "link.log").read_text() if (d / "link.log").is_file() else ""
    m = re.search(r"automatically changed to ([\d.]+) MHz", log)
    exit_f = d / "link_exit.txt"
    done = exit_f.is_file() and exit_f.read_text().strip() == "0"
    clk = float(m.group(1)) if m else (300.0 if done else None)
    row("kernel clock chosen by v++, MHz", ORIG_CLOCK, clk,
        "n/a" if clk is None else ("within band" if clk >= CLOCK_MIN else "SLOWER"))
    for name, rpt, orig in [("WNS after route, ns", "hw_bb_locked_timing_summary_routed.rpt",
                             -0.093),
                            ("WNS of the bitstream's netlist, ns",
                             "hw_bb_locked_timing_summary_postroute_physopted.rpt", -0.002)]:
        f = d / IMPL / rpt
        w = wns(f.read_text()) if f.is_file() else None
        verdict = "n/a" if w is None or "routed.rpt" in rpt else (
            "within band" if WNS_BAND[0] <= w <= WNS_BAND[1] else "OUTSIDE")
        row(name, orig, w, verdict)
    f = d / IMPL / "full_util_routed.rpt"
    new = util_rows(f.read_text()) if f.is_file() else {}
    orig = util_rows((EV / "util_routed.txt").read_text())
    for k, v in orig.items():
        n = new.get(k)
        verdict = "n/a" if n is None else (
            "within band" if abs(n - v) <= UTIL_TOL * v else "OUTSIDE")
        row(f"routed {k}", v, n, verdict)
    xb = d / "dk_top.xclbin"
    row("xclbin sha256 (never expected equal)", "fe78d8d2...", sha(xb)[:16] if xb.is_file()
        else None, "n/a")
    text = ["# Repeat link against the bitstream on the card", "",
            f"Link directory: `{d}`. Bands: clock >= {CLOCK_MIN} MHz, post-route phys_opt WNS in "
            f"{WNS_BAND} ns, routed utilisation within {100 * UTIL_TOL:.0f} %.", "",
            "| quantity | original | repeat | verdict |", "|---|---|---|---|", *rows, "",
            f"Overall: {'SAME RESULT' if ok else 'NOT THE SAME RESULT'} (by these bands; the card "
            "evidence set is the rest of the proof, RELINK.md)."]
    (a.out or d / "compare.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
