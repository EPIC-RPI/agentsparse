"""The GPU fast path against the NumPy emulator, bit for bit (``docs/contracts/bridge.md``,
"Unit golden model": a fast path is checked against the NumPy ops).

Reads the window-0 dump ``run_eval`` wrote on the GPU (``fast_w0_dump.npz``) and the token
sample, and runs the NumPy emulator (``dk_l1b.emulator``: the pinned ``DkEmulator`` with
the exported tensors and the proposed ``had`` op) itself:

1. **full steps**: the first ``STEPS`` positions teacher-forced, every block input
   (17 per position), every quantiser's codes and zero point, and the logits of every
   position must be equal (bytes of the float32 values, integer codes);
2. **late positions**: for each sampled ``(p, l)``, the NumPy layer ``l`` at position
   ``p`` on the dumped block input and the dumped K/V history of positions ``0 .. p-1``
   (codes the fast path appended) must give the dumped block output and the same new
   K/V codes; and the NumPy head on the dumped final state of ``p`` the dumped logits.

Usage (environment ``agentsparse``): ``python model/check_fast.py DUMP.npz TOKENS.npy
[--local-dump]``; ``--local-dump`` first makes the dump with the fast path on the CPU
(a smoke test of the comparison itself, not the GPU check).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dk_data import DATA  # noqa: E402
import dk_l1b as K  # noqa: E402

#: the calibrated export (E6): the only l1b tensors the kernel's emulator accepts since A3
TENSORS = DATA / "export_cal" / "tensors_l1b_hq.npz"  # + hq_f (HADQ)
SITES = ("attn_in_quant", "k_quant", "v_quant", "sv_quant", "q_quant", "o_in_quant",
         "mlp_in_quant", "down_in_quant")


def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.array_equal(a.astype(np.float32).view(np.uint32),
                              b.astype(np.float32).view(np.uint32))
    return np.array_equal(a.astype(np.int64), b.astype(np.int64))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("tokens", type=Path)
    ap.add_argument("--local-dump", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--s-k", type=Path, default=None,
                    help="another static key scale [L, KV, HD] (run_k8b's s_k_kmax.npy)")
    ap.add_argument("--unit", action="store_true",
                    help="compare with DkEmulatorUnit (the attention unit's attend_frame)")
    ap.add_argument("--late-max", type=int, default=None,
                    help="compare only the late points with position below this (NumPy cost)")
    ap.add_argument("--sigma", type=Path, default=None,
                    help="another value-scale base [L, KV] (run_k8c's sigma_*.npy)")
    a = ap.parse_args(argv)
    t = K.load_tensors(TENSORS)
    if a.sigma is not None:
        import dk_fp as F

        t["sigma"] = np.load(a.sigma).astype(np.float32)
        t["inv_sigma"] = F.recip(t["sigma"])
    if a.s_k is not None:
        import dk_fp as F

        t["s_k"] = np.load(a.s_k).astype(np.float32)
        t["inv_s_k"] = F.recip(t["s_k"])
    toks = np.load(a.tokens)[0]
    if a.local_dump:
        import dk_config as C
        import dk_fast as FA
        import dk_fp as F
        import run_eval as RE

        steps = a.steps or 6
        fast = FA.Fast(t, C.get("l1b"), device="cpu", hadamard=True, rsqrt_cpu=F.rsqrt)
        if a.unit:
            fast.attn_mode = "unit"
        late = [(p, l_) for p, l_ in RE.LATE if p < 64]
        rec = fast.forward(toks[:64], keep={"steps": steps, "late": late or [(40, 3)]})
        late = late or [(40, 3)]
        dump = {"block_in": np.stack(rec["block_in"], axis=1),
                "logits_steps": rec["logits"][:steps],
                "late_pos": np.array(late, dtype=np.int64),
                "late_logits": rec["logits"][[p for p, _ in late]],
                "late_h_final": rec["h_final"][[p for p, _ in late]]}
        for q, v in rec["taps"].items():
            dump["tap_" + q] = np.stack(v, axis=1)
        for i, ((p, l_), d) in enumerate(rec["late"].items()):
            for k, v in d.items():
                dump[f"late{i}_{k}"] = v
        np.savez(a.dump, **dump)
        del fast
    d = dict(np.load(a.dump))
    S = d["block_in"].shape[0]
    if a.steps and not a.local_dump and a.steps < S:      # compare the first steps only
        S = a.steps
        for k in [k for k in d if k == "block_in" or k == "logits_steps" or k.startswith("tap_")]:
            d[k] = d[k][:S]
    emu = K.emulator(t, unit=a.unit)
    rep: dict = {"steps": int(S), "late": [], "mismatch": [], "emulator": type(emu).__name__}
    t0 = time.time()
    r = K.run_steps(emu, [int(x) for x in toks[:S]])
    rep["numpy_steps_s"] = round(time.time() - t0, 1)
    L = emu.cfg.L
    n_cmp = 0
    if not same(r["block_in"], d["block_in"]):
        bad = np.argwhere(r["block_in"].view(np.uint32) != d["block_in"].view(np.uint32))
        rep["mismatch"].append(f"block_in first differs at (step, layer, elem) {bad[0].tolist()}")
    n_cmp += r["block_in"].size
    if not same(r["logits"], d["logits_steps"]):
        rep["mismatch"].append("logits of the full steps")
    n_cmp += r["logits"].size
    for q in SITES + ("head_in_quant",):
        np_c = r["tap_" + q]
        fa = d["tap_" + q]                      # [S, L, ...] (head: [S, 1, ...])
        fa = fa.reshape(np_c.shape) if q != "head_in_quant" else fa[:, 0]
        if not same(np_c, fa):
            rep["mismatch"].append(f"codes of {q}")
        n_cmp += np_c.size
        if "tap_" + q + "_z" in d and "tap_" + q + "_z" in r and q not in ("k_quant", "v_quant",
                                                                  "sv_quant", "q_quant"):
            zn = np.asarray(r["tap_" + q + "_z"], dtype=np.int64).reshape(-1)
            zf = d["tap_" + q + "_z"].reshape(-1)
            if not same(zn, zf):
                rep["mismatch"].append(f"zero points of {q}")
    rep["full_step_values_compared"] = int(n_cmp)
    for i, (p, l_) in enumerate(d["late_pos"].tolist()):
        if a.late_max is not None and p >= a.late_max:
            continue
        hist = {"k_new": d[f"late{i}_k_hist"].astype(np.int8),
                "v_new": d[f"late{i}_v_hist"].astype(np.int8),
                "sv_new": d[f"late{i}_sv_hist"].astype(np.uint16)}
        o = emu.run_layer(l_, d[f"late{i}_h_in"], hist, p)
        ok = {"h_out": same(o.value, d[f"late{i}_h_out"]),
              "k_new": same(o.taps["k_quant"].codes, d[f"late{i}_k_new"]),
              "v_new": same(o.taps["v_quant"].codes, d[f"late{i}_v_new"]),
              "sv_new": same(o.taps["sv_quant"].codes, d[f"late{i}_sv_new"])}
        hd = emu.run_head(d["late_h_final"][i])
        ok["logits"] = same(hd.value, d["late_logits"][i])
        rep["late"].append({"pos": p, "layer": l_, **ok})
        if not all(ok.values()):
            rep["mismatch"].append(f"late ({p}, {l_}): {ok}")
    rep["equal"] = not rep["mismatch"]
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
