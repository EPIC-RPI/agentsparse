"""A software-kernel run (the output directory of a TAPA host, sim/tapa/, or of the study's threaded kernel kernel_sim.cpp, not in this snapshot; from DATA_DIR of sim/make_inputs.py)
as a system-check run directory (format 1, executor ``csim``), for `asp bridge system check`
against the kernel study's manifest: every probe the manifest declares that the kernel's dump
holds (tokens, tokens fed, top-2, block inputs, the five activation quantisers' codes and
zero points, the head's codes, the appended K/V codes read back, q codes), and the guarded
prompt regions as read back after the call. With RULES files (the output of the kernel's
rule-vector mode, sim/rules_elem.cpp and sim/rules_qkv.cpp: the real quantiser code driven
at exact halves, zero point 0) the run carries rule vectors declared "datapath"; without,
none, and the check says the rounding rule was not exercised.

    python sim/write_rundir.py DATA_DIR OUT_DIR RUN_DIR [RULES.txt ...]

DK_EXECUTOR names what ran (default csim: a software simulation; rtl: a co-simulation;
card: a card run read back by card/read_run.py) and DK_KERNEL_FILE the file whose sha256
identifies the kernel (the simulation binary, the .xo, the .xclbin). A card run's record also
carries the card identity (card_ident: DK_CARD_IDENTITY, else read from the xclbin, with
DK_CARD_STARTED).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from agentsparse.bridge.system import manifest as mf  # noqa: E402
from agentsparse.bridge.system import rundir  # noqa: E402


def card_ident(xclbin: Path) -> dict[str, str]:
    """A card run's identity (`agentsparse.results.card_identity`, the keys every card-run
    record carries): DK_CARD_IDENTITY, a JSON file of the identity the run itself read while it
    held the card (`asp xclbin run`'s record: it has the loaded-xclbin check), else read now
    from the xclbin DK_KERNEL_FILE names, with DK_CARD_STARTED (ISO time the run started)
    for the check against the link's finish. Read now, it cannot say what the card held:
    the record says so (`card_xclbin_check` absent, `identity_verified` as the reader finds)."""
    f = os.environ.get("DK_CARD_IDENTITY")
    if f:
        d = json.loads(Path(f).read_text())
        d = d.get("identity", d.get("tools", d))
        return {str(k): str(v) for k, v in d.items()}
    if not xclbin.is_file():
        raise SystemExit(f"DK_EXECUTOR=card: no xclbin at {xclbin} (DK_KERNEL_FILE)")
    from agentsparse.results.card_identity import card_identity
    return card_identity(xclbin, started=os.environ.get("DK_CARD_STARTED"))


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    data, out, run = Path(argv[0]), Path(argv[1]), Path(argv[2])
    ref = json.loads((data / "ref.json").read_text())
    dims = ref["scalars"]
    m = mf.load(STUDY / "model" / "systems" / ref["manifest"])
    n, L, KV, HD, D, GQ = dims["NSTEPS"], dims["L"], dims["KV"], dims["HD"], dims["D"], dims["GQ"]
    n0 = dims["N0"]
    arr = {p.name: np.zeros(m.array_shape(p, n), dtype=p.dtype) for p in m.probes
           if p.role != "values"}
    sites = {0: "attn_in", 1: "o_in", 2: "mlp_in", 3: "down_in"}
    for line in (out / "probes.txt").read_text().splitlines():
        f = line.split()
        s = int(f[1])
        if f[0] == "tokin":
            arr["token_fed"][s] = int(f[2])
        elif f[0] == "token":
            arr["token"][s] = int(f[2])
            arr["top2_ids"][s] = [int(f[4]), int(f[6])]
            arr["top2_values"][s] = np.array([int(f[3], 16), int(f[5], 16)],
                                             dtype=np.uint32).view(np.float32)
        elif f[0] == "block_in":
            arr["block_in"][s, int(f[2])] = np.array([int(x, 16) for x in f[3:]][:D],
                                                     dtype=np.uint32).view(np.float32)
        elif f[0] == "tap":
            ly, site, z = int(f[2]), int(f[3]), int(f[4])
            codes = np.array([int(x) for x in f[5:]])
            if site == 4:
                arr["head_codes"][s] = codes.reshape(arr["head_codes"].shape[1:])
                arr["head_z"][s] = z
            else:
                a = arr[f"{sites[site]}_codes"]
                a[s, ly] = codes.reshape(a.shape[2:])
                arr[f"{sites[site]}_z"][s, ly] = z
        elif f[0] == "qcodes":
            ly = int(f[2])
            arr["q_codes"][s, ly] = np.array([int(x) for x in f[3:]][:KV * GQ * HD]
                                             ).reshape(KV, GQ, HD)
    prompt = {"k_new": np.zeros((L, n0, KV, HD), np.int8), "v_new": np.zeros((L, n0, KV, HD),
                                                                           np.int8),
              "sv_new": np.zeros((L, n0, KV), np.uint16)}
    for line in (out / "kv.txt").read_text().splitlines():
        f = line.split()
        ly, j, t = int(f[1]), int(f[2]), int(f[3])
        sv, k, v = int(f[4]), [int(x) for x in f[5:5 + HD]], [int(x) for x in f[5 + HD:]]
        if t < n0:
            prompt["k_new"][ly, t, j], prompt["v_new"][ly, t, j] = k, v
            prompt["sv_new"][ly, t, j] = sv
        else:
            s = t - n0
            arr["k_new"][s, ly, j], arr["v_new"][s, ly, j] = k, v
            arr["sv_new"][s, ly, j] = sv
    d_in = {k: int(v) for k, v in (ln.split() for ln in (data / "dims.txt").read_text()
                                   .splitlines())}
    if d_in.get("BOUNDARY", 0):
        # A sparse call's paged image: the prompt before the boundary is in pages this
        # study's host does not decode. It is taken from the prompt state the image was
        # packed from, and only after the bytes of every layer's image below its raw tail
        # are found unchanged by the call (the buffers read back against the ones loaded);
        # the tokens from the boundary on are read back from the raw tail (kv.txt).
        bd, tb, stride = d_in["BOUNDARY"], d_in["TAILBASE"], d_in["KVSTRIDE"]
        for j in range(KV):
            pre = (data / f"img_kv_port{j}.bin").read_bytes()
            post = (out / f"kv_after{j}.bin").read_bytes()
            for ly in range(L):
                a = ly * stride
                if pre[a:a + tb] != post[a:a + tb]:
                    raise SystemExit(f"port {j} layer {ly}: the paged prompt image changed "
                                     "during the call; no run directory written")
        ps = np.load(data / "prompt_state.npz")
        for name in prompt:
            prompt[name][:, :bd] = np.asarray(ps[f"history.{name}"])[:, :bd]
    hps = {p.region: p.name for p in m.histories()}
    guards = {g.region: prompt[hps[g.region]] for g in m.guards}
    forced = "all" if ref.get("forced") else None
    rules: dict = {}
    for f in argv[3:]:
        for line in Path(f).read_text().splitlines():
            q, v, c = line.split()
            rules.setdefault(q, ([], []))
            rules[q][0].append(float(v))
            rules[q][1].append(int(c))
    rv = {q: (np.array(v, np.float64), np.array(c, np.int64)) for q, (v, c) in rules.items()
          if q in m.quantisers} or None
    kfile = Path(os.environ.get("DK_KERNEL_FILE", out / "kernel_sim.sha"))
    ex = os.environ.get("DK_EXECUTOR", "csim")
    ident = card_ident(kfile) if ex == "card" else None
    rundir.write(run, m, executor=ex, steps=n, probes=arr, identity=ident,
                 prompt_state=data / "prompt_state.npz", guards_after=guards,
                 kernel={"name": os.environ.get("DK_KERNEL_NAME", "dk-seq-software-kernel"),
                         "sha256": rundir.sha256_file(kfile) if kfile.is_file() else ""},
                 prompt_source="dk_emu prefill of a seeded prompt",
                 workload=f"{data.name}", forced_tokens=forced, rule_vectors=rv,
                 rule_vectors_source="datapath" if rv else None)
    if (data / "call.json").is_file():       # a sparse run declares its call
        (run / "call.json").write_text((data / "call.json").read_text())
    print(f"wrote {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
