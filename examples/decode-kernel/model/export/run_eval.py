"""The one bounded accuracy check (brief, question 4): on one GPU, over a fixed token
sample, the kernel emulator's arithmetic (GPU fast path, ``dk_fast``) on the exported
tensors against (a) the float model and (b) Meta's quantised reference arithmetic
(``meta_ref``). Writes per-window next-token log-likelihoods and argmaxes, a summary, and
the window-0 dump that ``check_fast`` compares with the NumPy emulator.

Runs where torch and transformers are (environment ``tmi``, or the GPU hosts' project
environment); reads the published checkpoint and the float checkpoint from the local HF
cache; writes nothing but under ``--out``.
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

LATE = [(2047, 0), (1536, 4), (1024, 8), (700, 12), (2000, 15), (1900, 15)]
STEPS = 48


def nll_argmax(logits, toks):
    import torch

    lp = torch.log_softmax(logits[:-1].to(torch.float64), dim=-1)
    tgt = toks[1:]
    nll = -lp.gather(-1, tgt[:, None])[:, 0]
    return nll.cpu().numpy(), logits[:-1].argmax(-1).cpu().numpy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--float-model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--expect-tensors", default="")
    a = ap.parse_args(argv)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.out.mkdir(parents=True, exist_ok=True)
    toks_all = np.load(a.tokens)
    W, N = toks_all.shape
    summary: dict = {"windows": int(W), "seq_len": int(N), "predicted": int(W * (N - 1)),
                     "device": torch.cuda.get_device_name(a.device), "torch": torch.__version__}
    res: dict = {}
    t0 = time.time()

    # ---- the kernel emulator's arithmetic (fast path) on the exported tensors
    import dk_config as C
    import dk_export as X
    import dk_fp as F
    import dk_fast as K

    cfg = C.get("l1b")
    pub = X.load_published(a.ckpt)
    t, rep = X.logical_tensors(pub, cfg)
    dig = X.tensors_digest(t)
    summary["tensors_sha256"] = dig
    if a.expect_tensors and dig != a.expect_tensors:
        raise SystemExit(f"tensors digest {dig} is not the local export's {a.expect_tensors}")
    del pub
    fast = K.Fast(t, cfg, device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    del t
    summary["load_fast_s"] = round(time.time() - t0, 1)
    emu_nll, emu_arg, stats = [], [], []
    for w in range(W):
        tk = toks_all[w]
        keep = {"steps": STEPS, "late": LATE} if w == 0 else None
        t1 = time.time()
        rec = fast.forward(tk, keep=keep)
        lg = torch.from_numpy(rec["logits"]).to(a.device)
        nll, arg = nll_argmax(lg, torch.from_numpy(tk).to(a.device))
        c30 = K.argmax_c30(lg[:-1]).cpu().numpy()
        emu_nll.append(nll); emu_arg.append(c30); stats.append(rec["stats"])
        if w == 0:
            dump = {"block_in": np.stack(rec["block_in"], axis=1),
                    "logits_steps": rec["logits"][:STEPS],
                    "late_pos": np.array(LATE, dtype=np.int64),
                    "late_logits": rec["logits"][[p for p, _ in LATE]],
                    "late_h_final": rec["h_final"][[p for p, _ in LATE]]}
            for q, v in rec["taps"].items():
                dump["tap_" + q] = np.stack(v, axis=1)
            for i, ((p, l_), d) in enumerate(rec["late"].items()):
                for k, v in d.items():
                    dump[f"late{i}_{k}"] = v
            np.savez(a.out / "fast_w0_dump.npz", **dump)
        print(f"emu window {w}: {time.time() - t1:.1f} s, nll {nll.mean():.4f}", flush=True)
        del rec, lg
    # the pinned emulator as is (no online Hadamard): window 0 only
    fast.hadamard = False
    rec = fast.forward(toks_all[0])
    lg = torch.from_numpy(rec["logits"]).to(a.device)
    nh_nll, nh_arg = nll_argmax(lg, torch.from_numpy(toks_all[0]).to(a.device))
    nh_arg = K.argmax_c30(lg[:-1]).cpu().numpy()
    del rec, lg, fast
    torch.cuda.empty_cache()

    # ---- Meta's reference arithmetic
    import meta_ref as M

    sd = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)
    params = json.loads(a.params.read_text())
    ref = M.MetaRef(sd, params, device=a.device, hadamard=True)
    ref_nll, ref_arg = [], []
    for w in range(W):
        tk = torch.from_numpy(toks_all[w]).to(a.device)
        nll, arg = nll_argmax(ref.forward(tk), tk)
        ref_nll.append(nll); ref_arg.append(arg)
    ref.hadamard = False
    tk = torch.from_numpy(toks_all[0]).to(a.device)
    rnh_nll, rnh_arg = nll_argmax(ref.forward(tk), tk)
    del ref, sd
    torch.cuda.empty_cache()

    # ---- the float model (bf16 checkpoint computed in float32, eager attention)
    from transformers import AutoModelForCausalLM

    fm = AutoModelForCausalLM.from_pretrained(str(a.float_model), dtype=torch.float32,
                                              attn_implementation="eager").to(a.device).eval()
    flt_nll, flt_arg = [], []
    with torch.no_grad():
        for w in range(W):
            tk = torch.from_numpy(toks_all[w]).to(a.device)
            lg = fm(input_ids=tk[None], use_cache=False).logits[0].float()
            nll, arg = nll_argmax(lg, tk)
            flt_nll.append(nll); flt_arg.append(arg)
    del fm

    E_, R_, F_ = (np.stack(x) for x in (emu_nll, ref_nll, flt_nll))
    eA, rA, fA = (np.stack(x) for x in (emu_arg, ref_arg, flt_arg))
    np.savez(a.out / "per_token.npz", emu_nll=E_, ref_nll=R_, flt_nll=F_, emu_arg=eA,
             ref_arg=rA, flt_arg=fA, emu_nohad_nll=nh_nll, emu_nohad_arg=nh_arg,
             ref_nohad_nll=rnh_nll, ref_nohad_arg=rnh_arg, tokens=toks_all)

    def ppl(x):
        return float(np.exp(np.mean(x)))

    summary["ppl"] = {"float": ppl(F_), "meta_ref": ppl(R_), "emulator": ppl(E_)}
    summary["ppl_window0"] = {"float": ppl(F_[0]), "meta_ref": ppl(R_[0]),
                              "emulator": ppl(E_[0]), "emulator_no_hadamard": ppl(nh_nll),
                              "meta_ref_no_hadamard": ppl(rnh_nll)}
    summary["ppl_per_window"] = {"float": [ppl(x) for x in F_], "meta_ref": [ppl(x) for x in R_],
                                 "emulator": [ppl(x) for x in E_]}
    summary["top1_agree"] = {"emulator_vs_float": float((eA == fA).mean()),
                             "emulator_vs_meta_ref": float((eA == rA).mean()),
                             "meta_ref_vs_float": float((rA == fA).mean()),
                             "emulator_no_hadamard_vs_float_w0": float((nh_arg == fA[0]).mean())}
    tgt = toks_all[:, 1:]
    summary["top1_correct"] = {"float": float((fA == tgt).mean()),
                               "meta_ref": float((rA == tgt).mean()),
                               "emulator": float((eA == tgt).mean())}
    summary["emu_stats"] = {
        "k_clip_frac": sum(s["k_clip"] for s in stats) / sum(s["k_total"] for s in stats),
        "sv_low_clamp_frac": sum(s["sv_lo"] for s in stats) / sum(s["sv_total"] for s in stats),
        "sv_high_clamp_frac": sum(s["sv_hi"] for s in stats) / sum(s["sv_total"] for s in stats),
        "sv_median_of_layer_medians": float(np.median([s["sv_median"] for s in stats]))}
    summary["wall_s"] = round(time.time() - t0, 1)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
