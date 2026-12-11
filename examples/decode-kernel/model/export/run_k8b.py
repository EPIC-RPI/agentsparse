"""Second round of the accuracy check (a review, items 1, 2 and 4), on
the same 8 x 2,048 evaluation sample as ``run_eval`` and the same GPU:

A. Meta's reference with the bfloat16 rounding of its scales and rotary tables
   (``meta_ref.MetaRef(rounding="bf16")``, W1).
B. The attention isolation (W2), every mode with the emulator's key-scale rule P6:
   ``p5`` the kernel (must reproduce run 1), ``deq`` the kernel's q/k/v/sv codes
   dequantised with a float32 softmax, ``deq_noclip`` the same with keys rounded but not
   clipped, ``float`` float32 attention on unquantised q/k/v.
C. The key-scale rule K8-KMAX (recipe.md E5), in the existing format (one static binary32
   ``s_k`` per layer, KV head and channel): ``s_k[l, j, c]`` = the binary32 nearest
   ``kmax[l, j, c] / 127``, ``kmax`` the largest ``|k|`` the emulator's arithmetic
   presents to ``k_quant`` at channel ``c`` over the **calibration** sample (sequences
   8-15 of the same text stream, disjoint from the evaluation sample), computed with
   float32 attention so that the calibration does not depend on the key scale it sets;
   ``inv_s_k = recip(s_k)``.
D. The kernel (P5) with K8-KMAX on the evaluation sample, and its window-0 dump for
   ``check_fast``.

Usage: as ``run_eval`` plus ``--cal TOKENS --prev RUN1_DIR``.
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
sys.path.insert(0, str(HERE.parent))


def kstats(st: list[dict]) -> dict:
    tot = sum(s["k_total"] for s in st)
    return {"clip_frac": sum(s["k_clip"] for s in st) / tot,
            "at_127_frac": sum(s["k_max127"] for s in st) / tot,
            "mean_abs_code": sum(s["k_abs_sum"] for s in st) / tot,
            "abs_code_le3_frac": sum(s["k_small"] for s in st) / tot,
            "sv_low_clamp_frac": sum(s["sv_lo"] for s in st) / sum(s["sv_total"] for s in st),
            "sv_high_clamp_frac": sum(s["sv_hi"] for s in st) / sum(s["sv_total"] for s in st)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--cal", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--prev", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import dk_config as C
    import dk_export as X
    import dk_fast as K
    import dk_fp as F
    import meta_ref as M
    from run_eval import LATE, STEPS, nll_argmax

    a.out.mkdir(parents=True, exist_ok=True)
    toks, cal = np.load(a.tokens), np.load(a.cal)
    prev = np.load(a.prev / "per_token.npz")
    W = toks.shape[0]
    t0 = time.time()
    S: dict = {"device": torch.cuda.get_device_name(a.device), "torch": torch.__version__,
               "predicted": int(W * (toks.shape[1] - 1)),
               "run1_ppl": {"float": float(np.exp(prev["flt_nll"].mean())),
                            "meta_ref_legacy": float(np.exp(prev["ref_nll"].mean())),
                            "emulator_p5": float(np.exp(prev["emu_nll"].mean()))}}
    ppl = lambda x: float(np.exp(np.mean(x)))  # noqa: E731

    def agree(arg):
        return {"vs_float": float((arg == prev["flt_arg"]).mean()),
                "vs_meta_ref_legacy": float((arg == prev["ref_arg"]).mean())}

    # A. the reference, bf16 rounding
    sd = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)
    ref = M.MetaRef(sd, json.loads(a.params.read_text()), device=a.device, rounding="bf16")
    rn, ra = [], []
    for w in range(W):
        tk = torch.from_numpy(toks[w]).to(a.device)
        n_, a_ = nll_argmax(ref.forward(tk), tk)
        rn.append(n_); ra.append(a_)
    RN, RA = np.stack(rn), np.stack(ra)
    S["meta_ref_bf16"] = {"ppl": ppl(RN), **agree(RA),
                          "ppl_change_vs_legacy": ppl(RN) / ppl(prev["ref_nll"]) - 1}
    del ref, sd
    torch.cuda.empty_cache()

    # B. isolation, P6
    cfg = C.get("l1b")
    t, _ = X.logical_tensors(X.load_published(a.ckpt), cfg)
    s_k_p6 = t["s_k"].copy()
    fast = K.Fast(t, cfg, device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    del t
    out: dict = {"ref_bf16_nll": RN, "ref_bf16_arg": RA}

    def run(mode, tk_all, keep0=None):
        fast.attn_mode = mode
        nl, ar, st, dump = [], [], [], None
        for w in range(tk_all.shape[0]):
            rec = fast.forward(tk_all[w], keep=keep0 if w == 0 else None)
            lg = torch.from_numpy(rec["logits"]).to(a.device)
            n_, _ = nll_argmax(lg, torch.from_numpy(tk_all[w]).to(a.device))
            nl.append(n_); ar.append(K.argmax_c30(lg[:-1]).cpu().numpy()); st.append(rec["stats"])
            if w == 0 and keep0:
                dump = rec
            del rec, lg
        return np.stack(nl), np.stack(ar), st, dump

    S["isolation_p6"] = {}
    for mode in ("p5", "deq", "deq_noclip", "float"):
        N_, A_, st, _ = run(mode, toks)
        out[f"{mode}_nll"], out[f"{mode}_arg"] = N_, A_
        S["isolation_p6"][mode] = {"ppl": ppl(N_), **agree(A_),
                                   "vs_meta_ref_bf16": float((A_ == RA).mean()),
                                   "keys": kstats(st)}
    S["isolation_p6"]["p5"]["equals_run1"] = bool(
        np.array_equal(out["p5_nll"], prev["emu_nll"]) and np.array_equal(out["p5_arg"], prev["emu_arg"]))

    # C. calibration of K8-KMAX on the disjoint sample (float attention)
    fast.start_kmax()
    run("float", cal)
    kmax = fast.kmax.cpu().numpy().astype(np.float64)
    fast.kmax = None
    s_k_new = (kmax / 127.0).astype(np.float32)
    if np.any(s_k_new <= 2.0 ** -126):
        raise SystemExit("K8-KMAX: a channel's key maximum is zero or subnormal")
    inv_new = F.recip(s_k_new)
    np.save(a.out / "s_k_kmax.npy", s_k_new)
    r = np.log2(s_k_new.astype(np.float64) / s_k_p6.astype(np.float64))
    S["kmax_rule"] = {"cal_tokens": int(cal.size), "log2_ratio_vs_p6": {
        "min": float(r.min()), "median": float(np.median(r)), "p90": float(np.quantile(r, 0.9)),
        "max": float(r.max()), "frac_larger": float((r > 0).mean())},
        "s_k_min": float(s_k_new.min()), "s_k_max": float(s_k_new.max())}

    # D. the kernel with K8-KMAX
    fast.set_key_scale(s_k_new, inv_new)
    N_, A_, st, rec = run("p5", toks, keep0={"steps": STEPS, "late": LATE})
    out["kmax_nll"], out["kmax_arg"] = N_, A_
    S["kernel_p5_kmax"] = {"ppl": ppl(N_), **agree(A_), "vs_meta_ref_bf16": float((A_ == RA).mean()),
                           "keys": kstats(st)}
    dump = {"block_in": np.stack(rec["block_in"], axis=1), "logits_steps": rec["logits"][:STEPS],
            "late_pos": np.array(LATE, dtype=np.int64),
            "late_logits": rec["logits"][[p for p, _ in LATE]],
            "late_h_final": rec["h_final"][[p for p, _ in LATE]]}
    for q, v in rec["taps"].items():
        dump["tap_" + q] = np.stack(v, axis=1)
    for i, (_, d) in enumerate(rec["late"].items()):
        for k, v in d.items():
            dump[f"late{i}_{k}"] = v
    np.savez(a.out / "fast_w0_dump_kmax.npz", **dump)
    np.savez(a.out / "per_token_k8b.npz", **out)
    S["wall_s"] = round(time.time() - t0, 1)
    (a.out / "summary_k8b.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps(S, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
