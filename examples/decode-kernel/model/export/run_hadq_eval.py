"""The 1B perplexity of the kernel's HADQ definition (contract 6.1 ``down_in_hadq``, kernel
2f22b0b): ``dk_fast`` on ``tensors_l1b_hq.npz`` (the calibrated export with ``hq_f``), the
16,376-token WikiText-2 evaluation, attention as P5 (``p5``, against 13.200) and as the unit
(``unit``, against 13.192). Writes ``OUT/summary.json`` and ``OUT/DONE``.

    python model/run_hadq_eval.py --out DIR [--modes p5,unit]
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
from dk_data import DATA  # noqa: E402

TENSORS = DATA / "export_cal" / "tensors_l1b_hq.npz"
TEST = DATA / "eval" / "tokens_w2_8x2048.npy"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", default="p5,unit")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    import dk_config as C
    import dk_fast as K
    import dk_fp as F
    import dk_l1b
    from run_eval import nll_argmax

    a.out.mkdir(parents=True, exist_ok=True)
    t = dk_l1b.load_tensors(TENSORS)
    fast = K.Fast(t, C.get("l1b"), device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    assert fast.hq_f is not None, "the tensors carry no hq_f"
    del t
    toks = np.load(TEST)
    S = {"tensors": str(TENSORS), "hq_f": fast.hq_f.tolist(), "modes": {}}
    for mode in a.modes.split(","):
        t0 = time.time()
        fast.attn_mode = mode
        nl = []
        for w in range(toks.shape[0]):
            lg = torch.from_numpy(fast.forward(toks[w])["logits"]).to(a.device)
            n_, _ = nll_argmax(lg, torch.from_numpy(toks[w]).to(a.device))
            nl.append(n_)
        N = np.stack(nl)
        np.save(a.out / f"nll_{mode}.npy", N)
        S["modes"][mode] = {"ppl": float(np.exp(N.mean())), "predicted": int(N.size),
                            "wall_s": round(time.time() - t0, 1)}
        print(mode, S["modes"][mode], flush=True)
    S["device"] = torch.cuda.get_device_name(a.device)
    (a.out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    (a.out / "DONE").write_text("done\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
