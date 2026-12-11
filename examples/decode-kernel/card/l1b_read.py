"""What a call of the l1b kernel left (card/l1b_call.py's OUT after the TAPA host or
`asp xclbin run`), read back and compared with a reference run of the same call.

    python card/l1b_read.py CALL_OUT [REF_RUN] [--rundir DIR]

CALL_OUT/buf holds sbb.bin and kv_<j>.bin as read back after the call. Read from them:
the status block (its region of sbb; kernel contract 3.9), the dump's records (3.8: tokens,
tokens fed, top-2, block inputs; at level 2 the taps: codes and zero points of attn_in,
o_in, mlp_in, down_in, head_in and the q codes) and the appended
K/V tokens (3.5: the raw pages, at each layer's tail base from the call's kvtab entry).
REF_RUN: a system-run directory of the reference (dk-export's
card_l1b/runs/<call>/emu); the first n_steps steps of its probes token, token_fed,
top2_ids, top2_values, block_in, k_new, v_new, sv_new must be bit-equal. Prints one line a
probe and `L1B PASS` or `L1B FAIL`; exit 1 on a difference, a nonzero status word or a bad
record. A script run, not a record: with --rundir the probes are also saved as .npy for a
later `asp bridge system check`.

The status block's clock words (`seq_table.TIMING_WORDS`) are printed decoded
and never compared (no reference can know them): the call's cycles and milliseconds at
--mhz (the kernel clock the link reached; default 300), the cycles per phase kind, and the
busy cycles of each done port by its unit's name.

    python card/l1b_read.py --stat STAT.txt --config toy-D [--mhz F]

prints only those of a host's stat.txt (`index value` lines: sim/tapa/host.cpp's, as TAPA's
co-simulation bench leaves it) at a configuration of `dk_seq.config`.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))

REC_MAGIC = 0x544B5244


def print_timing(cfg, stat, mhz: float) -> None:
    """The clock words of a status block (seq_table.stat_words), decoded."""
    import seq_table as T

    sw = T.stat_words(cfg)
    cyc = stat[sw["clk_cycles"]]
    ph = list(stat[sw["clk_phase"]:sw["clk_phase"] + 6])
    names = [u.name for u in T.units(cfg) if u.done]
    busy = list(stat[sw["busy"]:sw["busy"] + len(names)])
    ms = lambda c: c / (mhz * 1e3)  # noqa: E731
    print(f"clock: {cyc} cycles = {ms(cyc):.3f} ms at {mhz:g} MHz (sequencer trips {stat[4]}: "
          f"{cyc / stat[4] if stat[4] else 0:.3f} cycles a trip)")
    kinds = ["EMBED", "ATTN", "OPROJ", "MLP", "DOWN", "HEAD"]
    print("clock per phase kind: " + ", ".join(f"{k} {v} ({ms(v):.3f} ms)"
                                               for k, v in zip(kinds, ph))
          + f"; outside the phases (scalar checks, validation, END): {cyc - sum(ph)}")
    print("busy per done port: " + ", ".join(f"{u} {v}" for u, v in zip(names, busy)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("ref", type=Path, nargs="?")
    ap.add_argument("--stat", type=Path, help="a stat.txt: print its clock words only")
    ap.add_argument("--config", default="toy-D", help="the configuration of --stat")
    ap.add_argument("--rundir", type=Path)
    ap.add_argument("--mhz", type=float, default=300.0,
                    help="the kernel clock, for the clock words in milliseconds")
    a = ap.parse_args(argv)
    import dk_config
    import dk_pack
    import dk_seq as S
    import seq_table as T

    if a.stat:
        words = dict(tuple(int(x) for x in ln.split()) for ln in a.stat.read_text().splitlines())
        stat = [words.get(i, 0) for i in range(max(words) + 1)]
        print(f"stat: magic {stat[0]:#018x}, status {stat[1]:#x}, steps_done {stat[2]}")
        print_timing(S.config(a.config), stat, a.mhz)
        return 0
    call = json.loads((a.out / "call.json").read_text())
    man = json.loads((Path(call["images"]) / "MANIFEST.json").read_text())
    kc = dk_config.get(man["config"])
    cfg = S.config(man["config"])
    L, D, KV, HD, TT = kc.L, kc.D_MODEL, kc.N_KV, kc.HEAD_DIM, kc.T
    n, probe = call["n_steps"], call["probe"]
    reg = dk_pack.small_regions(kc)
    sbb = (a.out / "buf" / "sbb.bin").read_bytes()
    ok = True

    # the status block
    sw = T.stat_words(cfg)
    b = reg["stat"]["base"]
    stat = struct.unpack_from(f"<{sw['n_words']}Q", sbb, b)
    print(f"stat: magic {stat[0]:#018x}, status {stat[1]:#x}, steps_done {stat[2]}, progress "
          f"{stat[3]:#x}, trips {stat[4]}, per phase kind {list(stat[5:11])}")
    print_timing(cfg, stat, a.mhz)
    if stat[0] != T.STAT_MAGIC or stat[1] != 0 or stat[2] != n:
        print(f"FAIL stat: want the magic, status 0 and steps_done {n}")
        ok = False
    for k in ("eos", "mode", "probe", "n_steps", "pos0"):
        if stat[sw[k]] != call[k]:
            print(f"FAIL stat word {k}: {stat[sw[k]]}, the call's {call[k]}")
            ok = False

    # the dump
    rb = dk_pack.rec_bytes(kc, probe)
    base = reg["dump"]["base"]
    got = {"token": np.zeros(n, np.int32), "token_fed": np.zeros(n, np.int32),
           "top2_ids": np.zeros((n, 2), np.int32), "top2_values": np.zeros((n, 2), np.float32)}
    if probe >= 1:
        got["block_in"] = np.zeros((n, L + 1, D), np.float32)
    FF, ATT, GQ = kc.D_FF, kc.N_HEADS * HD, kc.G_Q
    QN = KV * GQ * HD
    if probe >= 2:   # the level-2 taps, decoded (contract 3.8; manifest probe names and shapes)
        got["q_codes"] = np.zeros((n, L, KV, GQ, HD), np.int8)
        for site, shp in (("attn_in", (D,)), ("o_in", (kc.N_HEADS, HD)), ("mlp_in", (D,)),
                          ("down_in", (FF,))):
            got[f"{site}_codes"] = np.zeros((n, L) + shp, np.uint8)
            got[f"{site}_z"] = np.zeros((n, L), np.uint8)
        got["head_codes"] = np.zeros((n, D), np.uint8)
        got["head_z"] = np.zeros(n, np.uint8)
    for s in range(n):
        r = base + s * rb
        w = struct.unpack_from("<8I", sbb, r)
        if w[7] != REC_MAGIC:
            print(f"FAIL dump: record {s} has no magic ({w[7]:#x})")
            ok = False
        got["token"][s], got["token_fed"][s] = w[0], w[1]
        got["top2_ids"][s] = [w[3], w[5]]
        got["top2_values"][s] = np.array([w[2], w[4]], np.uint32).view(np.float32)
        if probe >= 1:
            got["block_in"][s] = np.frombuffer(sbb, "<f4", (L + 1) * D, r + 32).reshape(L + 1, D)
        if probe >= 2:   # the taps (contract 3.8): per layer attn_in, q_codes, o_in, mlp_in,
            # down_in, then head_in; a tap is its S8 header word (z at byte 4) and its codes
            o = r + 32 + (L + 1) * D * 4
            for ly in range(L):
                for site, cnt in (("attn_in", D), ("q", QN), ("o_in", ATT), ("mlp_in", D),
                                  ("down_in", FF)):
                    if site == "q":
                        got["q_codes"][s, ly] = np.frombuffer(sbb, np.int8, QN, o).reshape(KV, GQ, HD)
                        o += QN
                        continue
                    got[f"{site}_z"][s, ly] = sbb[o + 4]
                    codes = np.frombuffer(sbb, np.uint8, cnt, o + 32)
                    got[f"{site}_codes"][s, ly] = codes.reshape(got[f"{site}_codes"].shape[2:])
                    o += 32 + cnt
            got["head_z"][s] = sbb[o + 4]
            got["head_codes"][s] = np.frombuffer(sbb, np.uint8, D, o + 32)
    print(f"dump: {n} records of {rb} bytes at {base}; tokens {got['token'].tolist()}")

    # the appended K/V tokens: each layer's raw tail, its base from the call's kvtab entry
    kvtab = (Path(call["images"]) / "calls" / call["call"] / call["kvtab"]).read_bytes()
    raw = 2 * TT + 2 * TT * HD
    n0, bd = call["pos0"], call["boundary"]
    got["k_new"] = np.zeros((n, L, KV, HD), np.int8)
    got["v_new"] = np.zeros((n, L, KV, HD), np.int8)
    got["sv_new"] = np.zeros((n, L, KV), np.uint16)
    for j in range(KV):
        img = (a.out / "buf" / f"kv_{j}.bin").read_bytes()
        for ly in range(L):
            e = (ly * KV + j) * kc.KVTAB_STRIDE
            tail = struct.unpack_from("<I", kvtab, e + 20)[0]
            if tail >> dk_pack.PORT_TAG_LSB & 7 != j:
                print(f"FAIL kvtab: entry ({ly}, {j}) is tagged for another port")
                ok = False
            tail &= (1 << dk_pack.PORT_TAG_LSB) - 1
            for s in range(n):
                t = n0 + s
                pa = tail + ((t - bd) // TT) * raw
                slot = (t - bd) % TT
                got["sv_new"][s, ly, j] = struct.unpack_from("<H", img, pa + 2 * slot)[0]
                got["k_new"][s, ly, j] = np.frombuffer(img, np.int8, HD, pa + 2 * TT + HD * slot)
                got["v_new"][s, ly, j] = np.frombuffer(img, np.int8, HD,
                                                       pa + 2 * TT + TT * HD + HD * slot)
    if a.rundir:
        a.rundir.mkdir(parents=True, exist_ok=True)
        for k, v in got.items():
            np.save(a.rundir / f"{k}.npy", v)
    if a.ref:
        rj = json.loads((a.ref / "run.json").read_text())
        for k, v in got.items():
            if k not in rj["probes"]:
                print(f"{k}: the reference has no such probe")
                continue
            want = np.load(a.ref / rj["probes"][k]["file"])[:n]
            same = want.shape == v.shape and want.tobytes() == v.astype(want.dtype).tobytes()
            if same:
                print(f"{k}: equal ({v.size} values, {n} steps)")
            else:
                ok = False
                if want.shape != v.shape:
                    print(f"FAIL {k}: shape {v.shape}, the reference {want.shape}")
                else:
                    d = np.argwhere(want.view(np.uint8).reshape(want.shape + (-1,)).astype(int)
                                    != v.astype(want.dtype).view(np.uint8)
                                    .reshape(want.shape + (-1,)).astype(int))
                    print(f"FAIL {k}: {len(np.unique(d[:, :-1], axis=0))} of {v.size} values "
                          f"differ, the first at {d[0][:-1].tolist()}")
    else:
        print("no reference given: nothing compared")
    print("L1B PASS" if ok else "L1B FAIL", f"({call['call']}, {n} of {call['n_steps_ref']} steps, "
          f"probe {probe}, reference {a.ref})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
