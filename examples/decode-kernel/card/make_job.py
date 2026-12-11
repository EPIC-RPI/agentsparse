"""A job file for `asp xclbin run` (framework docs/foreign-xclbin.md) that issues one
kernel call of dk_top on the card from a call's inputs (sim/make_inputs.py's directory):
every buffer argument filled from the packed image the software simulation's host loads,
the scalars of sim/tapa/host.cpp, and the probe dump, the stat words and the K/V ports read
back for card/read_run.py.

    python card/make_job.py DATA_DIR XCLBIN OUT_DIR [--timeout S]

Writes OUT_DIR/job.toml (and OUT_DIR/tokin.bin); the run's files go to OUT_DIR/buf.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("xclbin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--kernel", default="dk_top")
    a = ap.parse_args(argv)
    import dk_seq as S
    import seq_table as T
    d = {k: int(v) for k, v in (ln.split() for ln in (a.data / "dims.txt").read_text().splitlines())}
    cfg = S.config("toy-D" if d["E"] == 2 else "toy-D1")
    assert (cfg.L, cfg.N_KV, cfg.P, cfg.D_MODEL) == (d["L"], d["KV"], d["P"], d["D"]), "not toy-D"
    L, D, FF, NH, KV, HD, GQ, n, probe = (d[k] for k in ("L", "D", "FF", "NH", "KV", "HD", "GQ",
                                                         "NSTEPS", "PROBE"))
    layer = (32 + D) + KV * GQ * HD + (32 + NH * HD) + (32 + D) + (32 + FF)
    rec = 32 + (4 * D * (L + 1) if probe >= 1 else 0) + (L * layer + 32 + D if probe == 2 else 0)
    dump_bytes = -(-n * rec // 32) * 32
    a.out.mkdir(parents=True, exist_ok=True)
    forced = (a.data / "forced.i32").read_bytes()
    (a.out / "tokin.bin").write_bytes(forced + bytes(4))
    kvb = d.get("KVB", d["KVBYTES"])
    data = a.data.resolve()
    o = [f'xclbin = "{a.xclbin.resolve()}"', f'kernel = "{a.kernel}"', f"timeout_s = {a.timeout}",
         'outdir = "buf"', ""]

    def buf(name, file=None, size=None, read=None):
        o.append(f"[buffers.{name}]")
        if file:
            o.append(f'file = "{file}"')
        if size:
            o.append(f"size = {size}")
        if read:
            o.append(f'read = "{read}"')
        o.append("")
    buf("emb", data / "img_emb.bin")
    buf("tokin", a.out.resolve() / "tokin.bin")
    buf("gains", data / "img_gains.bin")
    buf("rope", data / "img_rope.bin")
    for k in range(cfg.P):
        buf(f"w_{k}", data / f"img_w_port{k}.bin")
    buf("dump", size=dump_bytes, read="dump.bin")
    buf("kvtab", data / "img_kvtab.bin")
    for j in range(KV):
        buf(f"kv_{j}", data / f"img_kv_port{j}.bin", read=f"kv_{j}.bin")
    buf("stat", size=8 * T.stat_words(cfg)["n_words"], read="stat.bin")
    af = n * L * KV // cfg.E + d.get("AF_DELTA", 0)
    sc = {"n_steps": n, "pos0": d["POS0"], "tok0": d["TOK0"], "mode": d["MODE"], "probe": probe,
          "eos": d["EOS"], "attn_frames": af, "attn_dense": d["ADENSE"], "attn_frames_u": af,
          "attn_dense_u": d["ADENSE"], "probe_w": probe,
          "kv_bytes_rmux": d.get("KVB_RMUX", kvb), "kv_bytes_mem": kvb, "kv_bytes_app": kvb,
          **{f"rmux_eng{e}": e for e in range(cfg.E)},
          "kv_cap": d["KVCAP"] + d.get("KVCAP_DELTA", 0),
          **{f"hq_f{i}": d.get(f"HQF{i}", 0) for i in range(4)},   # HADQ (contract 2.1)
          "opnd_base_0": 0, "opnd_base_1": 0, "opnd_base_2": 0, "opnd_base_3": 0,
          "opnd_bytes_0": 0, "opnd_bytes_1": 1 << 31, "opnd_bytes_2": 0, "opnd_bytes_3": 0}
    o.append("[scalars]")
    o += [f"{k} = {v}" for k, v in sc.items()]
    o += ["", "[record]", f'workload = "{a.data.name}"', ""]
    (a.out / "job.toml").write_text("\n".join(o))
    print(f"wrote {a.out / 'job.toml'}: {n} steps, dump {dump_bytes} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
