"""The buffers a kernel call left (the probe dump, the stat words, the K/V ports), as the
files the checks read: probes.txt, stat.txt, kv.txt, kv_after<j>.bin, summary.txt, in the
formats of the TAPA software simulation's host (sim/tapa/host.cpp), so that
sim/check_sim.py, sim/check_fault.py and sim/write_rundir.py judge a card run (or a
co-simulation) exactly as they judge a simulated one. Layouts: kernel contract 3.8 (the
dump's records), 3.9 (stat), 3.5 (the raw pages of the K/V tails).

    python card/read_run.py DATA_DIR BUF_DIR OUT_DIR

DATA_DIR: the call's inputs (sim/make_inputs.py); BUF_DIR: dump.bin, stat.bin and
kv_<j>.bin as read back after the call (card/make_job.py names them so).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

REC_MAGIC = 0x544B5244
T = 16                                    # tokens a raw page


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    data, buf, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = {k: int(v) for k, v in (ln.split() for ln in (data / "dims.txt").read_text().splitlines())}
    L, D, FF, NH, KV, HD, GQ = d["L"], d["D"], d["FF"], d["NH"], d["KV"], d["HD"], d["GQ"]
    n, probe, n0 = d["NSTEPS"], d["PROBE"], d["N0"]
    dump = (buf / "dump.bin").read_bytes()
    layer_bytes = (32 + D) + KV * GQ * HD + (32 + NH * HD) + (32 + D) + (32 + FF)
    b2 = 32 + 4 * D * (L + 1)
    rb = 32 + (4 * D * (L + 1) if probe >= 1 else 0) + (L * layer_bytes + 32 + D if probe == 2 else 0)
    u32 = lambda a: struct.unpack_from("<I", dump, a)[0]   # noqa: E731
    lines = []

    def tap(s, ly, site, a, codes):
        lines.append(f"tap {s} {ly} {site} {dump[a + 4]} " + " ".join(str(x) for x in dump[a + 32:a + 32 + codes]))

    for s in range(n):
        r = s * rb
        if u32(r + 28) != REC_MAGIC:
            lines.append(f"bad_record {s}")
        lines.append(f"tokin {s} {u32(r + 4)}")
        for ly in range(L + 1 if probe >= 1 else 0):
            lines.append(f"block_in {s} {ly} " + " ".join(f"{u32(r + 32 + 4 * (D * ly + c)):08x}" for c in range(D)))
        for ly in range(L if probe == 2 else 0):
            a = r + b2 + ly * layer_bytes
            tap(s, ly, 0, a, D)
            a += 32 + D
            q = struct.unpack_from(f"<{KV * GQ * HD}b", dump, a)
            lines.append(f"qcodes {s} {ly} " + " ".join(str(x) for x in q))
            a += KV * GQ * HD
            tap(s, ly, 1, a, NH * HD)
            a += 32 + NH * HD
            tap(s, ly, 2, a, D)
            a += 32 + D
            tap(s, ly, 3, a, FF)
        if probe == 2:
            tap(s, L, 4, r + b2 + L * layer_bytes, D)
        lines.append(f"token {s} {u32(r)} {u32(r + 8):08x} {u32(r + 12)} {u32(r + 16):08x} {u32(r + 20)}")
    (out / "probes.txt").write_text("\n".join(lines) + "\n")

    stat = (buf / "stat.bin").read_bytes()
    words = struct.unpack_from(f"<{len(stat) // 8}Q", stat)
    (out / "stat.txt").write_text("".join(f"{i} {w}\n" for i, w in enumerate(words)))
    steps_done = words[2]

    stride, raw = d["KVSTRIDE"], 2 * T + 2 * T * HD
    kv_lines = []
    imgs = []
    for j in range(KV):
        img = (buf / f"kv_{j}.bin").read_bytes()
        imgs.append(img)
        (out / f"kv_after{j}.bin").write_bytes(img)
    for ly in range(L):
        for j in range(KV):
            for t in range(d.get("BOUNDARY", 0), n0 + steps_done):
                pa = ly * stride + d.get("TAILBASE", 0) + ((t - d.get("BOUNDARY", 0)) // T) * raw
                slot = t % T
                sv = struct.unpack_from("<H", imgs[j], pa + 2 * slot)[0]
                k = struct.unpack_from(f"<{HD}b", imgs[j], pa + 2 * T + HD * slot)
                v = struct.unpack_from(f"<{HD}b", imgs[j], pa + 2 * T + T * HD + HD * slot)
                kv_lines.append(f"kv {ly} {j} {t} {sv} " + " ".join(str(x) for x in k + v))
    (out / "kv.txt").write_text("\n".join(kv_lines) + "\n")
    (out / "summary.txt").write_text(f"deadlock 0\nqkv_mismatch 0\nstatus {words[1]}\n"
                                     f"steps_done {steps_done}\ncalls 1\n")
    print(f"wrote {out}: status 0x{words[1]:x}, steps done {steps_done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
