"""Injected errors (one, or several joined by '+') through the composed TAPA graph (sim/tapa/faults.sh), checked against
the kernel's executable error-path model (`model/dk_graph.py`) on the same call:

- the call ended (every task returned: TAPA's invoke came back; no deadlock),
- the status word (stat word 1) is the model's first refusal, `dk_graph.run`'s,
- the K/V appends the image holds are exactly the model's ``kv`` writes (step, layer, head),
- every K/V byte the call changed is the clean twin call's byte (no write a clean call does
  not make),
- the probe records written (`p_wr`'s record magic) are the model's ``TOKEN`` writes,
- the model itself sees no problem with the call (`dk_graph.problems` empty).

    python sim/check_fault.py IN_FAULT OUT_FAULT OUT_CLEAN
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))

import dk_config  # noqa: E402
import dk_graph as G  # noqa: E402
import dk_seq as S  # noqa: E402


def model_fault(g, kind: str) -> tuple:
    """The model's faults for an injected error of sim/make_inputs.py (FAULTS)."""
    cmds = G.commands(g)
    per = g.N_KV // g.E            # frames an engine serves per (step, layer)

    def frame(layer, j):           # engine j % E's frame index of (step 0, layer, head j)
        return layer * per + j // g.E

    def cmd(unit, phase, step, layer, op=None, inst=0):
        return next(c for c in cmds if c.unit == unit and c.phase == phase and c.step == step
                    and c.layer == layer and (op is None or c.op == op) and c.inst == inst)
    if kind in ("scalars", "kv_cap"):     # kv_cap: the model's own scalar check (main)
        return (G.Fault("scalars"),) if kind == "scalars" else ()
    if kind == "e_rd":
        return (G.Fault("cmd", cmd("e_rd", "EMBED", 1, 0).seq, 7),)
    if kind == "d_norm":
        return (G.Fault("cmd", cmd("d_norm", "ATTN", 0, 1).seq, 3),)
    if kind == "lin4":
        return (G.Fault("cmd", cmd("lin4", "OPROJ", 0, 1, op="RUN").seq, 2),)
    if kind == "kv_app":
        return (G.Fault("cmd", cmd("kv_app", "ATTN", 0, 1, inst=1).seq, 2),)
    if kind == "attn_rmux":       # every request of layer 1's frames (step 0), each engine
        return tuple(G.Fault("rmux", n=frame(1, j) * g.R, inst=j % g.E) for j in range(g.N_KV))
    if kind == "kv_bytes":        # layer 1's appends (each port's second), then its reads
        return tuple(G.Fault("kvwrite", n=1, inst=j) for j in range(g.N_KV)) \
            + model_fault(g, "attn_rmux")
    if kind == "attn":            # the frame of (step 0, layer 1, head 0), on engine 0
        return (G.Fault("engine", n=frame(1, 0), inst=0),)
    raise ValueError(kind)


def appended(out: Path, dims: dict, T: int, stride: int) -> tuple[set, list[bytes]]:
    """(step, layer, head) of every token slot the call wrote (its sv nonzero: C23)."""
    HD, L, KV, n0 = dims["HD"], dims["L"], dims["KV"], dims["N0"]
    raw = 2 * T + 2 * T * HD
    imgs = [(out / f"kv_after{j}.bin").read_bytes() for j in range(KV)]
    got = set()
    for s in range(dims["NSTEPS"]):
        t = n0 + s
        for ly in range(L):
            for j in range(KV):
                a = ly * stride + dims.get("TAILBASE", 0) + ((t - dims.get("BOUNDARY", 0)) // T) * raw \
                    + 2 * (t % T)
                if imgs[j][a] or imgs[j][a + 1]:
                    got.add((s, ly, j))
    return got, imgs


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    din, out, clean = Path(argv[0]), Path(argv[1]), Path(argv[2])
    ref = json.loads((din / "ref.json").read_text())
    dims = {k: int(v) for k, v in (ln.split() for ln in (din / "dims.txt").read_text()
                                   .splitlines())}
    kind = (din / "fault.txt").read_text().strip()
    cfg = S.config(ref.get("config", "toy-D"))
    g = G.Graph.of(dk_config.get("toy-D"), E=cfg.E, n_steps=dims["NSTEPS"], probe=dims["PROBE"])
    if "kv_cap" in kind.split("+"):       # the call as issued: pos0 and the short kv_cap
        g.pos0, g.kv_cap = dims["POS0"], dims["KVCAP"] + dims.get("KVCAP_DELTA", 0)
    assert g.E == dims["E"]
    f = tuple(x for k in kind.split("+") for x in model_fault(g, k))
    r = G.run(g, f)
    res = {}
    summ = dict(ln.split(None, 1) for ln in (out / "summary.txt").read_text().splitlines()) \
        if (out / "summary.txt").is_file() else {}
    res["the call ended (every task returned)"] = summ.get("deadlock") == "0"
    want = G.pack_status(r.status)
    got_st = int(summ.get("status", "-1"))
    res[f"status word 0x{got_st:x} is the model's 0x{want:x}"] = got_st == want
    kv_model = {(w[2], w[3], w[1]) for w in r.writes if w[0] == "kv" and w[2] != "byte 0"}
    kv_got, imgs = appended(out, dims, cfg.T, dims["KVSTRIDE"])
    res[f"K/V appends {sorted(kv_got)} are the model's"] = kv_got == kv_model
    pre = [(din / f"img_kv_port{j}.bin").read_bytes() for j in range(dims["KV"])]
    cl = [(clean / f"kv_after{j}.bin").read_bytes() for j in range(dims["KV"])]
    extra = sum(1 for j in range(dims["KV"]) for a, b, c in zip(pre[j], imgs[j], cl[j])
                if b != a and b != c)
    res[f"every K/V byte changed is the clean call's ({extra} not)"] = extra == 0
    bad = {int(ln.split()[1]) for ln in (out / "probes.txt").read_text().splitlines()
           if ln.startswith("bad_record")}
    rec_got = set(range(dims["NSTEPS"])) - bad
    rec_model = {w[3] for w in r.writes if w[0] == "dump" and w[1] == "TOKEN"}
    res[f"probe records of steps {sorted(rec_got)} are the model's"] = rec_got == rec_model
    pr = G.problems(g, f)
    res["the model sees no problem with this call"] = not pr
    ok = all(res.values())
    for k, v in res.items():
        print(f"{'OK  ' if v else 'FAIL'}  {k}")
    print(f"FAULT {kind} (E = {g.E}): {'PASS' if ok else 'FAIL'} (status 0x{got_st:x}; model "
          f"{', '.join(f'{x.where} n={x.n} inst={x.inst} code={x.code}' for x in f)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
