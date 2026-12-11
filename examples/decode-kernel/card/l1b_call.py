"""One call of the l1b kernel prepared from the packed card images: every buffer of the
32-master map (kernel contract 2.1: `w_k`, `kv_j`, `sba`, `sbb`) from the images' manifest,
nothing about a file's place retyped (argument, offset and region are the manifest's).

    python card/l1b_call.py IMAGES CALL OUT [--steps N] [--probe P] [--xclbin FILE]
                            [--timeout S] [--kvtab FILE]

IMAGES: the directory holding MANIFEST.json (dk-export's model/card_l1b.py:
<card images>/images, e.g. $DK_WORK/card_l1b_hadq_m2/images); CALL: a name under its calls/
(dense16, sparse2k, ...). Written to OUT:

  sba.bin     the common `sba` image with the call's regions patched in at the manifest's
              offsets (`kvtab`, `tokin`); a copy, the images are never written
  sbb.bin     `sbb` as the call needs it: the rotary rows of the call's positions at the
              rope region's base (contract 3.4: row s of the buffer is position pos0 + s;
              the call's rope.bin of the manifest, checked against the whole table), then
              zeros where the kernel writes the status block and the dump
  call.txt    for the TAPA host (sim/tapa/host_l1b.cpp: software simulation, co-simulation):
              `scalar NAME VALUE`, `in NAME FILE`, `inout NAME FILE OUTFILE` lines in the
              order of dk_top's arguments
  job.toml    with --xclbin: the same call for `asp xclbin run` (the card), the read-back
              files under OUT/buf
  call.json   the call's own description, with the steps and probe level used

--steps N runs the call's first N steps only (a prefix of the reference run: the same
prompt, `kv_cap` unchanged); --probe overrides the probe level; --kvtab picks another
kvtab file of the call (sparse calls: `kvtab_B140.bin`).

Besides the kernel's own scalar checks (status 1), a call past the tail limit is refused here
(kernel contract 2.1, `pos0`, REVISED 2026-11-29): a frame's `n_tail = pos + 1 - boundary` is
the attention unit's 16-bit descriptor field, so `pos0 + n_steps - boundary` must not pass
65,535. The kernel does not check it: the wrapping step's frame reads nothing and `d_anorm`
reports status 6 (the card's dense64k call, a project note).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))


#: the attention unit's descriptor field `n_tail` is 16 bits (`spa_frame.DESC_FIELDS`, "H")
N_TAIL_MAX = (1 << 16) - 1


def tail_limit(pos0: int, n_steps: int, boundary: int) -> str | None:
    """Why the call passes the tail limit, or None. The last step's frame has
    `n_tail = pos0 + n_steps - boundary` (its position `pos0 + n_steps - 1`, plus one)."""
    last = pos0 + n_steps - boundary
    if last > N_TAIL_MAX:
        return (f"the tail limit: the last step's n_tail would be {last} (pos0 {pos0} + "
                f"n_steps {n_steps} - boundary {boundary}), the unit's 16-bit field holds at "
                f"most {N_TAIL_MAX} (kernel contract 2.1, pos0)")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("call")
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--probe", type=int)
    ap.add_argument("--xclbin", type=Path)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--kvtab", default="kvtab.bin")
    ap.add_argument("--kernel", default="dk_top")
    a = ap.parse_args(argv)
    import dk_config
    import dk_pack
    import dk_seq as S

    man = json.loads((a.images / "MANIFEST.json").read_text())
    kc = dk_config.get(man["config"])
    cfg = S.config(man["config"])
    if man["P"] != kc.P:
        raise SystemExit(f"the images are packed for P = {man['P']}, the pinned kernel has {kc.P}")
    hbm = dk_pack.hbm_map(kc)
    files = {f["path"]: f for f in man["files"]}
    for f in man["files"]:                    # the images' channels are the pinned map's
        if f["argument"] and f["hbm"] != f"HBM[{hbm[f['argument']]}]":
            raise SystemExit(f"{f['path']}: packed for {f['hbm']}, the pinned kernel's map "
                             f"puts {f['argument']} on HBM[{hbm[f['argument']]}]")
    reg = dk_pack.small_regions(kc)
    for f in man["files"]:                    # and the regions' bases (a file with no
        if f["region"] in reg and f["argument"] and f["offset"] != reg[f["region"]]["base"]:  # argument is not uploaded)
            raise SystemExit(f"{f['path']}: region {f['region']} at {f['offset']}, the pinned "
                             f"kernel has it at {reg[f['region']]['base']}")
    call = json.loads((a.images / "calls" / a.call / "call.json").read_text())
    n_ref = call["n_steps"]
    n = a.steps or n_ref
    probe = call["probe"] if a.probe is None else a.probe
    if n > n_ref:
        raise SystemExit(f"--steps {n}: the call has {n_ref}")
    if S.check_scalars(cfg, S.Scalars(n, call["pos0"], call["tok0"], mode=call["mode"],
                                      probe=probe, kv_cap=call["kv_cap"])) != 0:
        raise SystemExit("the kernel would refuse these scalars (status 1)")
    why = tail_limit(call["pos0"], n, call.get("boundary", 0))
    if why:
        raise SystemExit(f"refused by the host: {why}")
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out.resolve()

    # sba: the common image, the call's regions patched in
    sba = bytearray((a.images / "common" / "sba.bin").read_bytes())
    for name in (a.kvtab, "tokin.bin"):
        f = files[f"calls/{a.call}/{name}"]
        assert f["argument"] == "sba", f
        data = (a.images / f["path"]).read_bytes()
        if f["offset"] + len(data) > reg[f["region"]]["base"] + reg[f["region"]]["bytes"]:
            raise SystemExit(f"{f['path']} passes its region")
        if len(sba) < f["offset"] + len(data):
            sba.extend(bytes(f["offset"] + len(data) - len(sba)))
        sba[f["offset"]:f["offset"] + len(data)] = data
    sba.extend(bytes(-len(sba) % 32))
    (out / "sba.bin").write_bytes(sba)

    # sbb: the rotary rows of the call's positions, then the kernel's own regions. Row s of
    # the buffer is position pos0 + s (contract 3.4): the call's rope.bin of the manifest
    # (rows pos0 .. pos0 + n_steps - 1 of the table, at the rope region's base); checked
    # here against the whole table when the images carry it
    f = files[f"calls/{a.call}/rope.bin"]
    assert f["argument"] == "sbb" and f["region"] == "rope", f
    row = kc.HEAD_DIM * 4
    rows = (a.images / f["path"]).read_bytes()[:n * row]
    if len(rows) != n * row:
        raise SystemExit(f"{f['path']} holds fewer than {n} rows")
    table = a.images / "common" / "sbb_rope.bin"
    if table.is_file():
        with open(table, "rb") as fh:
            fh.seek(call["pos0"] * row)
            if fh.read(n * row) != rows:
                raise SystemExit(f"{f['path']} is not the table's rows from pos0 = {call['pos0']}")
    dump_bytes = dk_pack.rec_bytes(kc, probe) * n
    sbb_bytes = reg["dump"]["base"] + dump_bytes
    sbb_bytes += -sbb_bytes % 4096
    sbb = bytearray(sbb_bytes)
    sbb[f["offset"]:f["offset"] + len(rows)] = rows
    (out / "sbb.bin").write_bytes(sbb)

    af = n * kc.L * kc.N_KV // cfg.E
    kvb = call["kv_bytes"]
    scal = [("n_steps", n), ("pos0", call["pos0"]), ("tok0", call["tok0"]), ("mode", call["mode"]),
            ("probe", probe), ("eos", call["eos"]), ("attn_frames", af),
            ("attn_dense", call["attn_dense"])]
    tail = [("attn_frames_u", af), ("attn_dense_u", call["attn_dense"]), ("probe_w", probe),
            ("kv_bytes_rmux", kvb), ("kv_bytes_mem", kvb), ("kv_bytes_app", kvb)]
    tail += [(f"rmux_eng{e}", call[f"rmux_eng{e}"]) for e in range(cfg.E)]
    tail += [("kv_cap", call["kv_cap"])]
    # HADQ: the per-layer F as hq_f0..3 (kernel contract 2.1, dk_pack.hq_f_scalars): from the
    # call's call.json when it has them, else from the images' hq_f file (one int8 a layer)
    hq = [0, 0, 0, 0]
    if "hq_f0" in call:                       # the packer's words (card_l1b_hadq)
        hq = [int(call[f"hq_f{i}"]) for i in range(4)]
    elif "hq_f" in call:
        hq = dk_pack.hq_f_scalars(call["hq_f"])
    else:
        fq = [p for p in files if Path(p).name.startswith("hq_f")]
        if fq:
            raw = (a.images / fq[0]).read_bytes()
            hq = dk_pack.hq_f_scalars([b - 256 if b > 127 else b for b in raw])
        elif kc.p.get("HADQ") and kc.p.get("HAD"):
            raise SystemExit("HADQ: neither call.json nor the images give hq_f")
    tail += [(f"hq_f{i}", hq[i]) for i in range(4)]
    tail += [(f"opnd_base_{i}", call[f"attn_opnd_base{i}"]) for i in range(4)]
    tail += [(f"opnd_bytes_{i}", call[f"attn_opnd_bytes{i}"]) for i in range(4)]
    w = [(f"w_{k}", (a.images / "common" / f"w_{k}.bin").resolve()) for k in range(kc.P)]
    kv = [(f"kv_{j}", (a.images / "calls" / a.call / f"kv_{j}.bin").resolve())
          for j in range(kc.N_KV)]
    for name, path in w + kv:
        if files[str(path.relative_to(a.images.resolve()))]["argument"] != name:
            raise SystemExit(f"{path}: not the manifest's file for {name}")
    (out / "buf").mkdir(exist_ok=True)
    lines = [f"scalar {k} {v}" for k, v in scal]
    lines += [f"in {k} {p}" for k, p in w]
    lines += [f"inout {k} {p} {out / 'buf' / (k + '.bin')}" for k, p in kv]
    lines += [f"in sba {out / 'sba.bin'}", f"inout sbb {out / 'sbb.bin'} {out / 'buf' / 'sbb.bin'}"]
    lines += [f"scalar {k} {v}" for k, v in tail]
    (out / "call.txt").write_text("\n".join(lines) + "\n")
    desc = dict(call, call=a.call, n_steps=n, probe=probe, attn_frames=af, n_steps_ref=n_ref,
                dump_bytes=dump_bytes, sbb_bytes=sbb_bytes, kvtab=a.kvtab,
                images=str(a.images.resolve()), manifest_kernel_commit=man["kernel_commit"])
    (out / "call.json").write_text(json.dumps(desc, indent=1) + "\n")
    if a.xclbin:
        o = [f'xclbin = "{a.xclbin.resolve()}"', f'kernel = "{a.kernel}"',
             f"timeout_s = {a.timeout}", 'outdir = "buf"', ""]
        for k, p in w:
            o += [f"[buffers.{k}]", f'file = "{p}"', ""]
        for k, p in kv:
            o += [f"[buffers.{k}]", f'file = "{p}"', f'read = "{k}.bin"', ""]
        o += ["[buffers.sba]", f'file = "{out / "sba.bin"}"', ""]
        o += ["[buffers.sbb]", f'file = "{out / "sbb.bin"}"', 'read = "sbb.bin"', ""]
        o.append("[scalars]")
        o += [f"{k} = {v}" for k, v in scal + tail]
        o += ["", "[record]", f'workload = "{a.images.resolve().parent.name}/{a.call}"', ""]
        (out / "job.toml").write_text("\n".join(o))
    print(f"wrote {out}: {a.call}, {n} of {n_ref} steps, probe {probe}, sba {len(sba)} bytes, "
          f"sbb {sbb_bytes} bytes (dump {dump_bytes})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
