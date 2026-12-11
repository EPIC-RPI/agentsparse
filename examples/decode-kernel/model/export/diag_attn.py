"""One attribution diagnostic of the accuracy check (not part of the kernel, not tuning):
the emulator's arithmetic everywhere except ``attend``/``attn_norm``, which become float32
softmax attention on the unquantised q, k, v (``dk_fast.Fast.attend_float``). Same token
sample as ``run_eval``; compares with its saved float and reference argmaxes.

Usage: as ``run_eval`` plus ``--prev DIR`` (the run_eval output directory).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--prev", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    import dk_config as C
    import dk_export as X
    import dk_fast as K
    import dk_fp as F
    from run_eval import nll_argmax

    toks = np.load(a.tokens)
    cfg = C.get("l1b")
    t, _ = X.logical_tensors(X.load_published(a.ckpt), cfg)
    fast = K.Fast(t, cfg, device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    fast.attn_mode = "float"
    del t
    prev = np.load(a.prev / "per_token.npz")
    nlls, args = [], []
    for w in range(toks.shape[0]):
        rec = fast.forward(toks[w])
        lg = torch.from_numpy(rec["logits"]).to(a.device)
        nll, _ = nll_argmax(lg, torch.from_numpy(toks[w]).to(a.device))
        nlls.append(nll); args.append(K.argmax_c30(lg[:-1]).cpu().numpy())
    N, A = np.stack(nlls), np.stack(args)
    out = {"ppl_emulator_float_attention": float(np.exp(N.mean())),
           "top1_agree_vs_float": float((A == prev["flt_arg"]).mean()),
           "top1_agree_vs_meta_ref": float((A == prev["ref_arg"]).mean()),
           "predicted": int(N.size)}
    np.savez(a.prev / "diag_attn_float.npz", nll=N, arg=A)
    (a.prev / "diag_attn_float.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
