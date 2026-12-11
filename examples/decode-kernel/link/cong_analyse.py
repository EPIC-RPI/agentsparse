#!/usr/bin/env python3
"""Offline analysis of link/cong_dump.tcl's output (a project note): who holds the placer's
congestion windows, where the SLR-crossing nets' SLR0 ends sit, where the HBM subsystem sits
beside the memory side, the HBM[12] path's crossings, and the kernel's LUT-RAM and SRLs in
SLR0 by owner. Prints Markdown. A script run.

    python link/cong_analyse.py DUMP_DIR
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path(sys.argv[1])
K = "level0_i/ulp/dk_top_1/inst/"
ROWS = 240          # CLB rows (slice Y) a U280 SLR
SITE = re.compile(r"SLICE_X(\d+)Y(\d+)")
MEM = ("RAM32M", "RAM32M16", "RAM64M", "RAM64M8", "RAM32X1D", "RAM64X1D", "RAM128X1D", "RAM256X1D",
       "RAM32X1S", "RAM64X1S", "RAM128X1S", "RAM256X1S", "RAM512X1S")
SRL = ("SRL16E", "SRLC32E", "SRLC16E")


def xy(site: str):
    m = SITE.match(site or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def owner(name: str, depth: int = 1) -> str:
    rest = name[len(K):] if name.startswith(K) else name
    parts = rest.split("/")
    o = "/".join(parts[:depth])
    return re.sub(r"_(\d+)$", "_*", o) if depth == 1 else o


def load(f):
    out = []
    for ln in open(D / f):
        p = ln.split()
        if len(p) >= 3:
            out.append((p[0], p[1], p[2]))
    return out


kern = load("cells_kernel.txt")
hmss = load("cells_hmss.txt")
other = load("cells_ulp_other.txt")
print(f"# Placement facts of {D} (script run)\n")
print(f"placed leaf cells: kernel {len(kern):,}, hmss_0 {len(hmss):,}, other ulp {len(other):,}\n")

# 1. the windows
for w in sorted(D.glob("win_*.txt")):
    a, b = w.read_text().split("|")
    pts = [xy(s) for s in (a.split() + b.split()) if xy(s)]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    inside = lambda s: (p := xy(s)) and x0 <= p[0] <= x1 and y0 <= p[1] <= y1   # noqa: E731
    ck = Counter(owner(n) for n, s, r in kern if inside(s))
    nh = sum(1 for n, s, r in hmss if inside(s))
    no = sum(1 for n, s, r in other if inside(s))
    tot = sum(ck.values()) + nh + no
    print(f"## window {w.stem[4:]}: SLICE_X{x0}..{x1} Y{y0}..{y1}: {tot:,} cells "
          f"(kernel {sum(ck.values()):,}, hmss_0 {nh:,}, other ulp {no:,})\n")
    print("| kernel owner (instance family) | cells | % of the window |\n|---|---|---|")
    for o, c in ck.most_common(15):
        print(f"| {o} | {c:,} | {100 * c / tot:.1f} |")
    print()

# 2. rows: hmss_0 and the kernel's memory side in SLR0
def rows(cells, slr=0):
    h = Counter()
    for n, s, r in cells:
        p = xy(s)
        if p and slr * ROWS <= p[1] < (slr + 1) * ROWS:
            h[(p[1] - slr * ROWS) // 30] += 1
    return h


hh, hk = rows(hmss), rows(kern)
print("## SLR0 rows (30-row bands from the bottom; the SLR0|1 boundary is above band 7)\n")
print("| band (rows) | hmss_0 cells | kernel cells |\n|---|---|---|")
for b in range(8):
    print(f"| {30 * b}-{30 * b + 29} | {hh[b]:,} | {hk[b]:,} |")
print()

# 3. crossing nets: the SLR0 end of the kernel's 0-1 crossings, and HBM[12]'s path
dist = Counter()
fam = Counter()
p12 = Counter()
n0 = 0
for ln in open(D / "xnets.txt"):
    name, slrs, locs = ln.rstrip("\n").split("|", 2)
    if "SLR0" not in slrs or "SLR1" not in slrs:
        continue
    ys = [xy(s)[1] for s in locs.split() if xy(s)]
    if name.startswith(K):
        n0 += 1
        y0s = [y for y in ys if y < ROWS]
        if y0s:
            dist[(ROWS - 1 - max(y0s)) // 20] += 1          # rows below the boundary of the nearest SLR0 end
        fam[owner(name)] += 1
    elif "hmss_0/inst/path_12" in name:
        for y in ys:
            p12[y // ROWS] += 1
print(f"## the kernel's SLR0-SLR1 crossing nets: {n0:,}; their SLR0 end, rows below the boundary\n")
print("| rows below the boundary | nets |\n|---|---|")
for b in sorted(dist):
    print(f"| {20 * b}-{20 * b + 19} | {dist[b]:,} |")
print("\n| net owner (instance family) | crossing nets |\n|---|---|")
for o, c in fam.most_common(15):
    print(f"| {o} | {c:,} |")
print(f"\nhmss_0 path_12 crossing nets' leaf ends by SLR: {dict(sorted(p12.items()))}\n")

# 4. LUT-RAM and SRL in SLR0 by owner
mem, srl = Counter(), Counter()
for n, s, r in kern:
    p = xy(s)
    if not p or p[1] >= ROWS:
        continue
    if r in MEM:
        mem[owner(n, 2)] += 1
    elif r in SRL:
        srl[owner(n, 2)] += 1
print(f"## the kernel's LUT-RAM cells in SLR0: {sum(mem.values()):,}; SRL cells: {sum(srl.values()):,}\n")
print("| owner (two levels) | LUT-RAM cells |\n|---|---|")
for o, c in mem.most_common(15):
    print(f"| {o} | {c:,} |")
print("\n| owner (two levels) | SRL cells |\n|---|---|")
for o, c in srl.most_common(15):
    print(f"| {o} | {c:,} |")
