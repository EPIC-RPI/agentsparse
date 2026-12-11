#!/usr/bin/env python3
"""--areas for `asp floorplan solve` of the l1b graph from the per-task syntheses that exist,
without a `tapa compile` (the graph is `tapa analyze`'s work/graph.json, seconds, no HLS):
every instance of the graph gets its module's LUT, FF, BRAM (18K units), URAM, DSP from the
table below. Each row names its source. Not records: inputs of a floorplan estimate.

    python link/areas_l1b.py WORK OUT.json [--had 2|4]

Sources: (a) this study's out-of-context script runs at l1b sizes, ports untimed (a later step,
scratch ooc/l1b and ooc/l1b3; the study's design log 2026-11-27/28); (b) lin4 verdict.md, the
split engine's table at 7f72cca, timed ports (records 885025, 485db6, 51ffa9, 7cd78b);
(c) dk-attn verdict.md, record ae3b46; (d) dk-elem's HAD_SHARE table (2:
89,190 LUT; 4: 50,964; the FF, BRAM and DSP of share 2's script run (a) are kept for both);
(e) below. What no row holds: the FIFOs of the top (the two masters' response streams are
257 and 9 words deep, 257 bits wide, three each), the async_mmap adapters and the relay
stations: the occupancy calibration carries them.
"""
import argparse
import json
from pathlib import Path

# module: (LUT, FF, BRAM tiles, DSP, source)
T = {
    "w_rd": (522, 765, 0, 0, "a"), "kv_mem": (1107, 1421, 0, 0, "a"),
    "kv_app": (1647, 1554, 7.5, 0, "a"), "attn_rmux": (3468, 3531, 0, 0, "a"),
    "d_anorm": (21186, 23892, 0, 8, "a"), "d_argmax": (4447, 4058, 0, 0, "a"),
    "d_embed": (2420, 2518, 11.5, 2, "a"), "d_norm": (17422, 23867, 0, 70, "a"),
    "d_quant": (9811, 9040, 8, 34, "a"), "d_rope": (29235, 32016, 0, 64, "a"),
    "d_rscale": (3012, 2150, 0, 2, "a"), "d_state": (11418, 11917, 0, 0, "a"),
    "d_swiglu": (22029, 18911, 8, 48, "a"), "d_qkv": (14691, 16199, 21, 2, "a"),
    "K_demux": (66, 171, 0, 0, "e"), "K_fan_kv": (11, 2, 0, 0, "e"),
    "K_fan_w": (15, 2, 0, 0, "e"), "K_merge": (1725, 543, 0, 0, "a"),
    "K_mrg_app": (285, 1010, 0, 0, "e"), "K_scan_kvm": (618, 379, 0, 0, "a"),
    "K_scan_rmux": (221, 325, 0, 0, "a"), "K_seq": (4922, 8542, 5.5, 5, "a"),
    "lin4_lane": (4941, 4054, 4, 2, "b"), "lin4_coll": (2894, 408, 0, 0, "b"),
    "lin4_fork": (260, 32, 0, 0, "b"), "lin4_dec": (571, 240, 0, 0, "b"),
    "attn_task": (44796, 38046, 7, 324, "c"),
    # (e) this study's out-of-context script run of the l1b compile
    # (scratch ooc_l1b, 2026-11-28; ports untimed; every one meets 300 MHz, the
    # thinnest e_rd_sb at +1.053 ns)
    "e_rd_sb": (1157, 1630, 0, 0, "e"), "g_rd_sb": (963, 2131, 0, 0, "e"),
    "r_rd_sb": (946, 2142, 0, 0, "e"), "t_rd_sb": (712, 1084, 0, 0, "e"),
    "p_wr_sb": (1913, 3420, 0, 2, "e"), "sb_rd": (1833, 1980, 0, 0, "e"),
    "sb_rw": (3111, 3407, 0, 0, "e"), "K_stat_sb": (531, 1208, 0, 0, "e"),
}
HAD = {2: (89190, 65045, 32, 16, "d"), 4: (50964, 65045, 32, 16, "d")}
# (g) HADQ (kernel f2b71db): unit 4 is dk-elem's d_hadq (d_quant with site 3 fused to
# the fixed-point Hadamard), d_had is gone. dk-elem hadfx d778ce8's out-of-context run as the
# relayed (2026-11-28; ports untimed, +0.84 ns): 36,574 LUT, 33,124 FF, 70 DSP,
# 49 BRAM (taken as tiles). Not yet synthesised from this study's build.
HADQ = (36574, 33124, 49, 70, "g")


# (f) dk-elem b380ac6's lane-sharing defaults (SWIGLU_SHARE, ROPE_SHARE, STATE_SHARE,
# NORM_SHARE 8), PINNED here since its fifth area run: this study's out-of-context script run
# of the l1b compile (scratch ooc_l1b5, 2026-11-28; Vivado 300 MHz, ports untimed). WNS:
# d_swiglu +0.717, d_rope -0.106 (dk-elem's own build +0.091), d_state +0.999, d_norm +0.935 ns.
ELEM_SHARED = {"d_swiglu": (4361, 5130, 2, 6, "f"), "d_rope": (8425, 12330, 0, 8, "f"),
               "d_state": (5993, 5511, 0, 0, "f"), "d_norm": (12214, 14592, 1, 64, "f")}
SHARED = False      # set by --elem-shared (and by area_l1b.py --elem-shared)


def table(had) -> dict:
    """had: \"q\" (HADQ: d_hadq in d_quant's place, no d_had) or the float d_had's HAD_SHARE."""
    if had == "q":
        t = dict(T, d_quant=HADQ, d_had=(0, 0, 0, 0, "g"))
    else:
        t = dict(T, d_had=HAD[had])
    if SHARED:
        t.update(ELEM_SHARED)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--had", default="q", choices=["q"] + [str(k) for k in sorted(HAD)],
                    help="q: HADQ (the target); 2, 4: the float d_had's HAD_SHARE")
    ap.add_argument("--elem-shared", action="store_true")
    a = ap.parse_args()
    globals()["SHARED"] = a.elem_shared
    g = json.loads((a.work / "graph.json").read_text())
    tasks = g["tasks"][g["top"]]["tasks"]
    t = table(a.had if a.had == "q" else int(a.had))
    t = {k: v for k, v in t.items() if v[0] or k != "d_had"}
    missing = sorted(set(tasks) - set(t))
    if missing:
        raise SystemExit(f"no area for {missing}")
    areas, tot, est = {}, 0, 0
    for name, objs in tasks.items():
        lut, ff, bram, dsp, src = t[name]
        for i in range(len(objs)):
            areas[f"{name}_{i}"] = {"LUT": lut, "FF": ff, "BRAM": int(2 * bram), "URAM": 0,
                                    "DSP": dsp}
            tot += lut
            est += lut if src == "EST" else 0
    a.out.write_text(json.dumps(areas, indent=1))
    print(f"{len(areas)} instances, {tot:,} LUT (of which {est:,} stand-ins) -> {a.out}")


if __name__ == "__main__":
    main()
