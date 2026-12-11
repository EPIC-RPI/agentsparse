"""The GPU sparse carrier (:mod:`dk_fast_sparse`) against the kernel's NumPy emulator in
sparse mode (``DkEmulatorSparse`` / ``DkEmulatorUnit(sparse=...)``), bit for bit, and its
speed at long context.

``python model/check_fast_sparse.py toyd-run RUN_DIR``
    the kernel's ``system_toyD_sparse.toml`` run (``dk_make_runs.py toyd-sparse``: a
    1,610-token prompt, B70): the prefill's K/V codes equal the run's prompt state, the
    first token its token, and over the run's steps (its own tokens fed) every block input,
    K/V code and token equals the run's probes;
``python model/check_fast_sparse.py toyd [--n 300] [--steps 12]``
    toy-D against the NumPy emulator directly, at a ranked two-tier budget, its boundary
    named and not, and the dense call on the paged image;
``python model/check_fast_sparse.py l1b [--n 200] [--steps 6]``
    ``l1b`` on the calibrated export against the NumPy ``DkEmulatorUnit(sparse=...)``: the
    prompt (WikiText-2 tokens from the evaluation set), then decode steps;
``python model/check_fast_sparse.py speed --n 4096 16384``
    ``l1b`` prefill and decode times per token at B70, B140 and dense (no check).

Outputs are printed and written as JSON with ``--out``. Run in the ``agentsparse``
environment (torch with CUDA).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dk_data import DATA  # noqa: E402
import dk_fast as FA  # noqa: E402
import dk_fast_sparse as FS  # noqa: E402
import dk_l1b  # noqa: E402

import dk_config as C  # noqa: E402  (the pinned kernel, via dk_l1b)
import dk_emu as E  # noqa: E402
import dk_fp as F  # noqa: E402
import dk_pack  # noqa: E402

TENSORS = DATA / "export_cal" / "tensors_l1b_hq.npz"  # + hq_f
TOKENS = DATA / "eval" / "tokens_w2_8x2048.npy"


def bits_eq(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.array_equal(a.astype(np.float32).view(np.uint32),
                              b.astype(np.float32).view(np.uint32))
    return np.array_equal(a.astype(np.int64), b.astype(np.int64))


def fast_for(cfg, t, device):
    f = FA.Fast(t, cfg, device=device, hadamard=bool(cfg.p.get("HAD")), rsqrt_cpu=F.rsqrt)
    f.had_inv = torch.tensor(E.had_inv(cfg.D_FF), dtype=torch.float32, device=f.dev)
    return f


def kernel_manifest(name: str):
    from agentsparse.bridge.system import manifest as mf

    return mf.load(dk_l1b.KROOT / name)


def numpy_decode(emu, toks, steps):
    """The NumPy emulator: prefill (its own), then ``steps`` decode rows fed its own
    tokens; per step the block inputs, the K/V codes appended and the logits."""
    m = emu.manifest
    st = emu.prefill(toks)
    hp = m.histories()
    hist = [{p.name: np.asarray(st[m.history_key(p)][ly]) for p in hp} for ly in range(m.layers)]
    pos, tok = int(st["position"]), int(st["token"])
    rec = []
    for s in range(steps):
        h = emu.run_embed(tok)
        blocks, new = [h], []
        for ly in range(m.layers):
            o = emu.run_layer(ly, h, hist[ly], pos + s)
            nw = {}
            for p in hp:
                c = o.taps[p.quantiser].codes.astype(p.dtype)
                hist[ly][p.name] = np.concatenate([hist[ly][p.name], c[None]])
                nw[p.name] = c
            new.append(nw)
            h = o.value
            blocks.append(h)
        logits = np.asarray(emu.run_head(h).value)
        rec.append({"block_in": np.stack(blocks), "new": new, "logits": logits, "tok": tok})
        tok = emu.pick(logits)
    return st, rec


def compare(dec, toks, st, rec) -> dict:
    """The decoder against the NumPy emulator's prompt state and decode records."""
    out = dec.prefill(toks)
    res = {"prompt_codes": True, "first_token": FS.pick(out["logits"]) == int(st["token"]),
           "steps": 0, "block_in": True, "kv": True, "logits": True, "tokens": True}
    for ly in range(dec.L):
        k, v, sv = dec.codes(ly, dec.n_prompt)
        res["prompt_codes"] &= (bits_eq(k, st["history.k_new"][ly])
                                and bits_eq(v, st["history.v_new"][ly])
                                and bits_eq(sv, st["history.sv_new"][ly]))
    for r in rec:
        o = dec.step(r["tok"], keep=True)
        res["steps"] += 1
        res["block_in"] &= bits_eq(o["block_in"], r["block_in"])
        res["logits"] &= bits_eq(o["logits"], r["logits"])
        p = dec.n - 1
        for ly in range(dec.L):
            k, v, sv = (x[p] for x in dec.codes(ly))
            nw = r["new"][ly]
            res["kv"] &= (bits_eq(k, nw["k_new"]) and bits_eq(v, nw["v_new"])
                          and bits_eq(sv, nw["sv_new"]))
        res["tokens"] &= FS.pick(o["logits"]) == FS.pick(r["logits"])
    res["ok"] = all(v for k, v in res.items() if k not in ("steps",))
    return res


def run_toyd(a) -> dict:
    cfg = C.get("toy-D")
    m = kernel_manifest("system_toyD_sparse.toml")
    t = E.make_tensors(cfg)
    toks = [int(x) for x in np.random.default_rng([a.seed, 0x5052]).integers(0, cfg.VOCAB, a.n)]
    out = {}
    for name, sp, dense in (
            ("ranked", {"n_prompt": a.n, "tiers": ((8, 8, 3), (4, 4, 5))}, False),
            ("ranked_b_named", {"n_prompt": a.n, "tiers": ((8, 8, 2), (2, 2, 3), (4, 4, 2)),
                                "boundary": 64 * (a.n // 64)}, False),
            ("all_8bit", {"n_prompt": a.n, "tiers": ((8, 8, 4096),)}, False)):
        sp = {**sp, "capacity": a.n + a.steps}
        emu = E.DkEmulatorUnit(m, sparse=sp)
        st, rec = numpy_decode(emu, toks, a.steps)
        t = emu.t                       # with the toy's calibrated hq_f (HADQ)
        dec = FS.Decoder(fast_for(cfg, t, a.device), n_prompt=a.n, tiers=sp["tiers"],
                         capacity=sp["capacity"], boundary=emu.sparse["boundary"],
                         dense=dense)
        out[name] = compare(dec, toks, st, rec)
        print(name, out[name], flush=True)
        if name == "ranked":            # control: one page fewer in the low tier must differ
            bad = FS.Decoder(fast_for(cfg, t, a.device), n_prompt=a.n,
                             tiers=((8, 8, 3), (4, 4, 4)), capacity=sp["capacity"])
            r = compare(bad, toks, st, rec)
            out["control_tiers"] = {"caught": not r["ok"], "ok": not r["ok"], **{
                k: v for k, v in r.items() if k != "ok"}}
            print("control_tiers", out["control_tiers"], flush=True)
    return out


def run_toyd_run(a) -> dict:
    from agentsparse.bridge.system import rundir

    cfg = C.get("toy-D")
    m = kernel_manifest("system_toyD_sparse.toml")
    emu = E.DkEmulatorSparse(m)
    emu.check_call(a.run)
    run = rundir.open_run(a.run)
    st = run.prompt_state()
    sp = emu.sparse
    toks = [int(x) for x in np.random.default_rng([a.seed, 0x5052]).integers(
        0, cfg.VOCAB, sp["n_prompt"])]
    dec = FS.Decoder(fast_for(cfg, emu.t, a.device), n_prompt=sp["n_prompt"],
                     tiers=sp["tiers"], capacity=sp["capacity"], boundary=sp["boundary"])
    t0 = time.time()
    out = dec.prefill(toks)
    res = {"prefill_s": time.time() - t0, "first_token": FS.pick(out["logits"]) == int(st["token"]),
           "prompt_codes": all(
               bits_eq(dec.codes(ly, sp["n_prompt"])[i], st[f"history.{n}"][ly])
               for ly in range(cfg.L) for i, n in enumerate(("k_new", "v_new", "sv_new")))}
    blk, kn, vn, svn = (run.probe(x) for x in ("block_in", "k_new", "v_new", "sv_new"))
    fed, tok = run.probe("token_fed"), run.probe("token")
    ok_b = ok_kv = ok_t = True
    for s in range(run.steps):
        o = dec.step(int(fed[s]), keep=True)
        ok_b &= bits_eq(o["block_in"], blk[s])
        p = dec.n - 1
        for ly in range(cfg.L):
            k, v, sv = (x[p] for x in dec.codes(ly))
            ok_kv &= bits_eq(k, kn[s, ly]) and bits_eq(v, vn[s, ly]) and bits_eq(sv, svn[s, ly])
        ok_t &= FS.pick(o["logits"]) == int(tok[s])
    res.update(steps=run.steps, block_in=ok_b, kv=ok_kv, tokens=ok_t)
    res["ok"] = all(v for k, v in res.items() if k not in ("steps", "prefill_s"))
    print(res, flush=True)
    return res


def l1b_fast(device):
    t = dk_l1b.load_tensors(TENSORS)
    return t, fast_for(C.get("l1b"), t, device)


def run_l1b(a) -> dict:
    t, f = l1b_fast(a.device)
    m = dk_l1b.manifest()
    toks = [int(x) for x in np.load(TOKENS)[0, :a.n]]
    out = {}
    for name, tiers in (("ranked", ((8, 8, 2), (4, 4, 3))), ("all_8bit", ((8, 8, 4096),))):
        sp = {"n_prompt": a.n, "tiers": tiers, "capacity": a.n + a.steps}
        emu = E.DkEmulatorUnit(m, tensors=t, scale_rule="calibrated", sparse=sp)
        t0 = time.time()
        st, rec = numpy_decode(emu, toks, a.steps)
        tn = time.time() - t0
        dec = FS.Decoder(f, n_prompt=a.n, tiers=tiers, capacity=sp["capacity"])
        t0 = time.time()
        out[name] = {**compare(dec, toks, st, rec), "numpy_s": tn,
                     "gpu_s": time.time() - t0}
        print(name, out[name], flush=True)
    return out


def run_speed(a) -> dict:
    t, f = l1b_fast(a.device)
    rows = np.load(TOKENS).reshape(-1)
    out = {}
    for n in a.n:
        toks = [int(x) for x in rows[:n]]
        for name, tiers, dense in (("B70", dk_pack.BUDGETS["B70"], False),
                                   ("B140", dk_pack.BUDGETS["B140"], False),
                                   ("dense", ((8, 8, 4096),), True)):
            dec = FS.Decoder(f, n_prompt=n, tiers=tiers, capacity=n + a.steps, dense=dense)
            torch.cuda.synchronize()
            t0 = time.time()
            o = dec.prefill(toks)
            torch.cuda.synchronize()
            tp = time.time() - t0
            tok = FS.pick(o["logits"])
            t0 = time.time()
            for _ in range(a.steps):
                tok = FS.pick(dec.step(tok)["logits"])
            torch.cuda.synchronize()
            td = (time.time() - t0) / a.steps
            out[f"{n}_{name}"] = {"n": n, "prefill_s": tp, "decode_s_per_token": td,
                                  "steps": a.steps}
            print(n, name, out[f"{n}_{name}"], flush=True)
            del dec
            torch.cuda.empty_cache()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("toyd-run")
    p.add_argument("run", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("toyd")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=3)
    p = sub.add_parser("l1b")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--steps", type=int, default=6)
    p = sub.add_parser("speed")
    p.add_argument("--n", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--steps", type=int, default=16)
    for p in sub.choices.values():
        p.add_argument("--device", default="cuda")
        p.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    fn = {"toyd-run": run_toyd_run, "toyd": run_toyd, "l1b": run_l1b, "speed": run_speed}
    res = fn[a.cmd](a)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    ok = all(r.get("ok", True) for r in (res.values() if a.cmd != "toyd-run" else [res]))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
