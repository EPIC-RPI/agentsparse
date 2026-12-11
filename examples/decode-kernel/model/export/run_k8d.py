"""Round 4 (after the kernel's DkEmulatorUnit at afca140): the same
evaluation as run_k8c's held-out case (16,376 scored tokens; E6 scales calibrated on the
wikitext-2 train split, run 4's ``s_k_kivi_train.npy`` and ``sigma_kivi_train.npy``),
with the attention unit's own arithmetic (``dk_fast`` mode ``unit`` =
``DkEmulatorUnit.attend``: ``spa_frame.attend_frame``, dense, tail-only image) in place
of the dense definition P5. One run, no tuning.

Usage: ``--tokens EVAL --ckpt --cal-dir RUN4 --prev RUN1 --k8b RUN3 --out DIR``.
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
    for k in ("tokens", "ckpt", "cal_dir", "prev", "k8b", "out"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=Path, required=True)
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
    toks = np.load(a.tokens)
    flt = np.load(a.prev / "per_token.npz")["flt_arg"]
    ref = np.load(a.k8b / "per_token_k8b.npz")["ref_bf16_arg"]
    p5 = np.load(a.cal_dir / "per_token_k8c.npz")
    t0 = time.time()
    cfg = C.get("l1b")
    t, _ = X.logical_tensors(X.load_published(a.ckpt), cfg)
    t["s_k"] = np.load(a.cal_dir / "s_k_kivi_train.npy").astype(np.float32)
    t["sigma"] = np.load(a.cal_dir / "sigma_kivi_train.npy").astype(np.float32)
    t["inv_s_k"], t["inv_sigma"] = F.recip(t["s_k"]), F.recip(t["sigma"])
    dig = X.tensors_digest(t)
    fast = K.Fast(t, cfg, device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    del t
    fast.attn_mode = "unit"
    nl, ar, st = [], [], []
    for w in range(toks.shape[0]):
        t1 = time.time()
        rec = fast.forward(toks[w], keep={"steps": STEPS, "late": LATE} if w == 0 else None)
        lg = torch.from_numpy(rec["logits"]).to(a.device)
        n_, _ = nll_argmax(lg, torch.from_numpy(toks[w]).to(a.device))
        nl.append(n_); ar.append(K.argmax_c30(lg[:-1]).cpu().numpy()); st.append(rec["stats"])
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
            np.savez(a.out / "fast_w0_dump_unit.npz", **dump)
        print(f"unit window {w}: {time.time() - t1:.1f} s, nll {n_.mean():.4f}", flush=True)
        del rec, lg
    N, A = np.stack(nl), np.stack(ar)
    tot = sum(s["k_total"] for s in st)
    S = {"device": torch.cuda.get_device_name(a.device), "tensors_sha256": dig,
         "predicted": int(N.size),
         "unit": {"ppl": float(np.exp(N.mean())), "vs_float": float((A == flt).mean()),
                  "vs_meta_ref_bf16": float((A == ref).mean()),
                  "vs_p5_same_scales": float((A == p5["A_arg"]).mean()),
                  "key_clip_frac": sum(s["k_clip"] for s in st) / tot,
                  "sv_high_clamp_frac": sum(s["sv_hi"] for s in st) / sum(s["sv_total"] for s in st)},
         "p5_same_scales_ppl": float(np.exp(p5["A_nll"].mean())),
         "nll_mean_abs_diff_vs_p5": float(np.abs(N - p5["A_nll"]).mean()),
         "wall_s": round(time.time() - t0, 1)}
    np.savez(a.out / "per_token_k8d.npz", unit_nll=N, unit_arg=A)
    (a.out / "summary_k8d.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps(S, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
