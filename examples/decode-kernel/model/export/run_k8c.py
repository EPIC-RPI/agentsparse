"""Round 3 (the project lead's answer of 2026-11-27): the l1b export's
attention scales by the attention unit's own calibration (an earlier attention study of this project
contract section 3, Phase 1 formats, KIVI-style), within the kernel's formats:

- keys: ``s_k[l, j, c]`` = the binary32 nearest ``absmax_t |k_t[l, j, c]| / 127`` over the
  calibration tokens (one scale per channel per KV head per layer; folded into the query
  by ``q_quant``, as both contracts say); ``inv_s_k = recip(s_k)``;
- values: ``sigma[l, j]`` = the binary32 nearest ``max_t s_v[t, l, j] / 65535``, with
  ``s_v`` the kernel's per-token value scale (``a * f32(1/127)``, ``a = absmax_c |v|``);
  ``inv_sigma = recip(sigma)``.

``k`` and ``s_v`` are what the emulator's arithmetic presents to ``k_quant`` and
``sv_quant`` (keys after rope), computed with float32 attention so the calibration does
not depend on the scales it sets. Two runs, no sweeps:

A. calibration held out: wikitext-2-raw-v1 **train** split, 8 x 2,048 tokens
   (``make_tokens --split train``); scored on the evaluation sample (test split, 8 x 2,048);
B. calibration on the scored window itself (the earlier study's stand-in, "static scales
   over the evaluated window"): each of the 8 scored windows calibrated on itself.

Usage: ``--tokens EVAL --cal TRAIN --ckpt --prev RUN1_DIR --k8b RUN3_DIR --out DIR``.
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("tokens", "cal", "ckpt", "prev", "k8b", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    import dk_config as C
    import dk_export as X
    import dk_fast as K
    import dk_fp as F
    from run_eval import LATE, STEPS, nll_argmax

    a.out.mkdir(parents=True, exist_ok=True)
    toks, cal = np.load(a.tokens), np.load(a.cal)
    prev = np.load(a.prev / "per_token.npz")
    k8b = np.load(a.k8b / "per_token_k8b.npz")
    flt_arg, ref_arg = prev["flt_arg"], k8b["ref_bf16_arg"]
    t0 = time.time()
    cfg = C.get("l1b")
    t, _ = X.logical_tensors(X.load_published(a.ckpt), cfg)
    fast = K.Fast(t, cfg, device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    del t

    def calibrate(tk_all):
        fast.attn_mode = "float"
        fast.start_kmax()
        for w in range(tk_all.shape[0]):
            fast.forward(tk_all[w])
        km = fast.kmax.cpu().numpy().astype(np.float64)
        sm = fast.svmax.cpu().numpy().astype(np.float64)
        fast.kmax = fast.svmax = None
        s_k = (km / 127.0).astype(np.float32)
        sig = (sm / 65535.0).astype(np.float32)
        if np.any(s_k < 2.0 ** -126) or np.any(sig < 2.0 ** -126):
            raise SystemExit("calibration: a zero or subnormal scale")
        fast.set_key_scale(s_k, F.recip(s_k))
        fast.set_value_base(sig, F.recip(sig))
        fast.attn_mode = "p5"
        return s_k, sig

    def score(tk, keep=None):
        rec = fast.forward(tk, keep=keep)
        lg = torch.from_numpy(rec["logits"]).to(a.device)
        n_, _ = nll_argmax(lg, torch.from_numpy(tk).to(a.device))
        return n_, K.argmax_c30(lg[:-1]).cpu().numpy(), rec

    def report(N, A, st):
        tot = sum(s["k_total"] for s in st)
        L = len(st[0]["k_clip_layer"])
        per = sum(s["per_layer"] for s in st)
        return {"ppl": float(np.exp(N.mean())), "vs_float": float((A == flt_arg).mean()),
                "vs_meta_ref_bf16": float((A == ref_arg).mean()),
                "key_clip_frac": sum(s["k_clip"] for s in st) / tot,
                "value_clip_frac": sum(s["v_clip"] for s in st) / tot,
                "sv_low_clamp_frac": sum(s["sv_lo"] for s in st) / sum(s["sv_total"] for s in st),
                "sv_high_clamp_frac": sum(s["sv_hi"] for s in st) / sum(s["sv_total"] for s in st),
                "key_mean_abs_code": sum(s["k_abs_sum"] for s in st) / tot,
                "key_clip_frac_per_layer": [sum(s["k_clip_layer"][ly] for s in st) / per
                                            for ly in range(L)],
                "sv_clamp_frac_per_layer": [sum(s["sv_clamp_layer"][ly] for s in st)
                                            / (per // cfg.HEAD_DIM) for ly in range(L)]}

    S: dict = {"device": torch.cuda.get_device_name(a.device), "eval_tokens": int(toks.size),
               "cal_tokens_heldout": int(cal.size)}
    # A. held-out calibration
    s_k, sig = calibrate(cal)
    np.save(a.out / "s_k_kivi_train.npy", s_k); np.save(a.out / "sigma_kivi_train.npy", sig)
    S["A_heldout_scales"] = {"s_k_min": float(s_k.min()), "s_k_max": float(s_k.max()),
                             "log2_sigma_min": float(np.log2(sig).min()),
                             "log2_sigma_max": float(np.log2(sig).max())}
    nl, ar, st = [], [], []
    for w in range(toks.shape[0]):
        n_, a_, rec = score(toks[w], keep={"steps": STEPS, "late": LATE} if w == 0 else None)
        nl.append(n_); ar.append(a_); st.append(rec["stats"])
        if w == 0:
            dump = {"block_in": np.stack(rec["block_in"], axis=1),
                    "logits_steps": rec["logits"][:STEPS],
                    "late_pos": np.array(LATE, dtype=np.int64),
                    "late_logits": rec["logits"][[p for p, _ in LATE]],
                    "late_h_final": rec["h_final"][[p for p, _ in LATE]]}
            for q, v in rec["taps"].items():
                dump["tap_" + q] = np.stack(v, axis=1)
            for i, (_, d) in enumerate(rec["late"].items()):
                for k, v in d.items():
                    dump[f"late{i}_{k}"] = v
            np.savez(a.out / "fast_w0_dump_kivi_train.npz", **dump)
        del rec
    NA, AA = np.stack(nl), np.stack(ar)
    S["A_heldout"] = report(NA, AA, st)
    # B. calibration on each scored window itself
    nl, ar, st = [], [], []
    for w in range(toks.shape[0]):
        calibrate(toks[w:w + 1])
        n_, a_, rec = score(toks[w])
        nl.append(n_); ar.append(a_); st.append(rec["stats"])
        del rec
    NB, AB = np.stack(nl), np.stack(ar)
    S["B_in_window"] = report(NB, AB, st)
    np.savez(a.out / "per_token_k8c.npz", A_nll=NA, A_arg=AA, B_nll=NB, B_arg=AB)
    S["wall_s"] = round(time.time() - t0, 1)
    (a.out / "summary_k8c.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps(S, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
