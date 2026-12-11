#!/usr/bin/env python3
"""The l1b kernel's slice occupancy per SLR for the alternatives the project lead may choose
between: an ESTIMATE, not a floorplan and not a record. Task LUT from the per-task
out-of-context syntheses (link/areas_l1b.py: the table and its sources); the rest from
three placements of this platform (below), not from one ratio.

  link/area_l1b.py [--slr0 TASK_LUT] [--cap S0,S1,S2] [--growth G0,G1,G2]
                      [--nontask N0,N1,N2]

Two readings of the same placements, both worth printing (they bracket the answer):
  A (default)  non-task LUT 134k / 70k / 26k, growth 1 / 1 / 1: everything that is not a
               task taken as a constant of the SLR at 32 masters (as measured in link 4)
  B            --nontask 94000,36000,10000 --growth 1.5,1.3,1.3: a project note's
               reading: the platform alone (SLR0 94k without a DDR controller; SLR1 27k to
               50k and SLR2 about 0 to 10k by difference in the three placements) and an
               overhead on the tasks' out-of-context LUT of 0.5 in SLR0 and 0.3 elsewhere
               (the toy's placed SLR2 shows 0.11: B is the harsher reading there)

Model, per SLR:
  LUT used   = non-task LUT of that SLR (platform, async_mmap adapters, FIFOs, relay
               stations, control; SLR0's grows with the kernel's HBM masters)
               + growth x task LUT placed there
  occupancy  = f_slr(LUT used / LUT of the SLR), f from the measured points

The three placements (the project's figures, 2026-11-28; link 1: a project note):
  link 1  skeleton, routed, 38 masters (6 on DDR), tasks 111,216 / 106,785 / 0:
          LUT used 300,910 / 171,224 / 34,331; occupancy 94.6 / 56.0 / 17.4 %; no bitstream
  link 4  skeleton, routed, 32 HBM masters, tasks 57,984 / 66,744 / 83,840:
          LUT use 43.7 / 31.6 / 25.4 %; occupancy 73.45 / 42.74 / 41.50 %; met 300 MHz with
          0.000 ns of margin
  toy     the toy-D kernel, PLACED (not yet routed), 12 HBM masters, tasks 35,918 /
          143,524 / 157,172: LUT used 104,879 / 213,442 / 175,048; occupancy 43.8 / 68.3 /
          58.1 %
What they give:
  non-task LUT: SLR0 69k at 12 masters and 134k at 32 (about 30k + 3.26k a master: 134k at
  l1b's 32); SLR1 about 70k in both (the static region reaches into it); SLR2 18k to 26k
  (26k used). They already hold those designs' FIFOs and relay stations, so growth is 1.0
  by default (--growth to try more: the real graph has 259 FIFOs).
  occupancy over LUT share: SLR0 1.84, 1.68, 1.38 at 23.9, 43.7, 68.4 % (interpolated
  through its three points); SLR1 and SLR2 1.35 to 1.43 between 25 and 49 % (1.40 used; no
  point above 49 % LUT share, so beyond about 70 % occupancy it is an extrapolation).

Rows: HAD_SHARE 2 / 4 (dk-elem measured both), P = 22 .. 16 lanes, E = 2 / 1 attention
engines. Placement of a row: SLR0 takes the memory tasks (weight readers, K/V tasks, the
small-buffer masters and clients) and then other tasks up to --slr0 task LUT in all
(default 57,984: link 4's load, the only SLR0 with 32 masters that met timing; link 1
failed at 111,216); the rest is split between SLR1 and SLR2 in proportion to their room
under --cap (default 0.80, 0.75, 0.75). Token rates are derived, not measured: the kernel
study's 205.8 tok/s (sparse, 4k, E = 2, P = 22, HAD_SHARE 2) with its weight time of
4.05 ms scaled by 22 / P, and dk-elem's +0.74 % / +2.2 % of token time for HAD_SHARE
2 / 4; no rate is derived for E = 1 (the kernel study gives E = 2 and E = 8 only).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import areas_l1b  # noqa: E402

N_KV = 8
LUTS = (439_680, 432_000, 432_000)          # 8 LUT a slice: 54,960 / 54,000 / 54,000 slices
NONTASK = (134_000, 70_000, 26_000)         # at 32 HBM masters (see above)
S0_PTS = ((0.239, 0.438), (0.437, 0.7345), (0.684, 0.946))
MEM = ("e_rd_sb", "g_rd_sb", "r_rd_sb", "t_rd_sb", "p_wr_sb", "sb_rd", "sb_rw", "K_stat_sb")
ONCE = ("lin4_coll", "lin4_fork", "lin4_dec", "d_quant", "d_rscale", "d_qkv", "d_anorm", "K_seq",
        "K_demux", "K_fan_kv", "K_fan_w", "K_merge", "K_mrg_app", "K_scan_kvm", "K_scan_rmux",
        "d_had", "d_swiglu", "d_rope", "d_norm", "d_state", "d_embed", "d_argmax")


def occ(i: int, lut: float) -> float:
    s = lut / LUTS[i]
    if i:
        return min(1.0, 1.40 * s)
    p = S0_PTS
    a, b = (p[0], p[1]) if s < p[1][0] else (p[1], p[2])
    return min(1.0, a[1] + (s - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))


def room(i: int, cap: float) -> float:
    """Task LUT x growth that SLR i takes at occupancy cap."""
    lo, hi = 0.0, float(LUTS[i])
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if occ(i, NONTASK[i] + mid) < cap else (lo, mid)
    return lo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slr0", type=int, default=57_984)
    ap.add_argument("--cap", default="0.80,0.75,0.75")
    ap.add_argument("--growth", default="1,1,1")
    ap.add_argument("--nontask", default=",".join(str(x) for x in NONTASK))
    ap.add_argument("--elem-shared", action="store_true",
                    help="dk-elem b380ac6's lane-sharing sizes (pinned; areas_l1b.py (f)); "
                    "adds its 0.89 %% of token time to the derived rate")
    a = ap.parse_args()
    areas_l1b.SHARED = a.elem_shared
    cap = [float(x) for x in a.cap.split(",")]
    gr = [float(x) for x in a.growth.split(",")]
    globals()["NONTASK"] = tuple(int(x) for x in a.nontask.split(","))
    r = [room(i, cap[i]) / gr[i] for i in range(3)]
    print(f"ESTIMATE, not a record. SLR0 holds at most {a.slr0:,} LUT of tasks; caps "
          + " / ".join(f"{c:.0%}" for c in cap) + f"; non-task LUT {NONTASK}; growth {gr}; task LUT each SLR "
          "takes at its cap: " + " / ".join(f"{x:,.0f}" for x in r))
    print("| Hadamard | P | E | task LUT | memory tasks (SLR0) | task LUT S0 / S1 / S2 | LUT used "
          "S0 / S1 / S2 | occupancy S0 / S1 / S2 | over its cap | tok/s sparse 4k (derived) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    # HADQ (the target, kernel f2b71db) at every P and E; one float row (d_had, HAD_SHARE 2, P 22,
    # E 2) for comparison
    rows = [("q", E, P) for E in (2, 1) for P in (22, 20, 18, 16)] + [(2, 2, 22)]
    for had, E, P in rows:
        t = {k: v[0] for k, v in areas_l1b.table(had).items()}
        if True:
            if True:
                mem = P * t["w_rd"] + N_KV * (t["kv_mem"] + t["kv_app"]) + sum(t[k] for k in MEM)
                rest = P * t["lin4_lane"] + sum(t[k] for k in ONCE) + E * (t["attn_task"]
                                                                          + t["attn_rmux"])
                s0 = max(mem, min(a.slr0, mem + rest))
                left = mem + rest - s0
                s1 = left * r[1] / (r[1] + r[2])
                tl = (s0, s1, left - s1)
                used = [NONTASK[i] + gr[i] * tl[i] for i in range(3)]
                oc = [occ(i, used[i]) for i in range(3)]
                bad = [f"SLR{i}" for i in range(3) if oc[i] > cap[i] + 5e-4]
                ms = 1000 / 205.8 + 4.05 * (22 / P - 1)
                ms *= (1.022 / 1.0074) if had == 4 else 1.0
                ms *= 1.0089 if a.elem_shared else 1.0   # dk-elem b380ac6: +0.89 % a token
                rate = f"{1000 / ms:.0f}" if E == 2 else "not derived"
                print(f"| {'HADQ' if had == 'q' else f'float {had}'} | {P} | {E} | {mem + rest:,} | {mem:,} | "
                      + " / ".join(f"{x:,.0f}" for x in tl) + " | "
                      + " / ".join(f"{x:,.0f}" for x in used) + " | "
                      + " / ".join(f"{x:.0%}" for x in oc) + f" | {', '.join(bad) or 'none'} | "
                      f"{rate} |")


if __name__ == "__main__":
    main()
