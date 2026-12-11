"""EXPERIMENT (project lead's gut check, 2026-11-28): a fixed-point Hadamard fused with the down
projection's activation quantiser, against the float32 one, on the 1B export. Not the
kernel's definition: nothing here is pinned or used by the kernel study.

Variants of the ``had`` + ``act_quant`` pair before ``down`` (everything else as ``dk_fast``,
bit for bit; attention as the unit, ``attn_mode = "unit"``):

``A``           float32 ``had`` as now, then ``act_quant`` (the reference).
``B:W:g:s``     STATIC fixed point: ``X = sat(rne(x / sc))``, W-bit two's complement, ``sc =
                absmax / (2^(W-1) - 1)`` calibrated on the train windows per layer (``g =
                layer``) or one for all (``g = global``); saturation counted.
``C:W:-:s``     BLOCK floating point: one exponent a frame (a token's 8,192 values), the
                largest ``frexp`` exponent ``E``; ``X = rne(x / 2^(E - W + 1))`` clamped to W
                bits (never more than the top value).
``s``           the butterfly schedule: ``full``, integers with full growth (W + 13 bits at
                8,192 points, exact); ``shift``, width kept at W: each of the 13 stages
                ``(a +- b + 1) >> 1`` (round half up, arithmetic shift; no overflow possible).
``HS:W:layer:full`` / ``HB:W:-:full``  THE HARDWARE'S ARITHMETIC (dk-elem branch
                ``hadfx`` b5b4fcf, ``model/dk_hadq.py``: ``to_fixed``, ``scale_exp``,
                ``butterflies``, ``fused_codes``, the s_x of ``hadq_task``), mirrored here in
                torch and checked bit for bit against those functions (``--check-hw``):
                static scale 2^-F with ``F = -ceil(log2(absmax / (2^(W-1) - 1)))`` per layer
                (up to one bit of headroom lost), block ``F = W + 125 - e_max``; input
                rounded half away from zero, saturating; full growth; codes from the
                integer reciprocal ``M = floor(q 2^K / R + 1/2)``, ``K = bitlength(R) +
                HQ_MQ`` (8), half up; ``s = ftz(ftz(f32(R) 2^-F had_inv) f32(1/255))``.
Fused quantiser (both B and C): on the integer result ``Y`` of a row, Meta's per-token
asymmetric activation quantiser as contract 6.1's ``act_quant`` has it, in integers: ``lo =
min(Y, 0)``, ``hi = max(Y, 0)``, ``R = hi - lo``; ``z = rne(-lo q / R)``, ``code =
clamp(rne(Y q / R) + z, 0, q)`` (``q / R`` exact here, float64; hardware: a reciprocal of R);
the scale passed on to ``down`` is ``s = R step / q`` with ``step`` the input LSB times the
schedule's 2^shifts times the normalisation 1 / (64 sqrt 2) (folded, no multiply on the
data). Codes are compared with ``A``'s codes for the same input row (per call).

    python model/had_fx.py --out DIR [--variants A,B:24:layer:full,...] [--device cuda:0]
Writes ``DIR/results.jsonl`` (one line a variant, as it finishes) and ``DIR/DONE``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from dk_data import DATA  # noqa: E402
import dk_fast as K  # noqa: E402

EVAL = DATA / "eval"
CAL = EVAL / "run4"                                   # E6 attention scales (train split)
TRAIN = EVAL / "tokens_w2train_8x2048.npy"
TEST = EVAL / "tokens_w2_8x2048.npy"
FIRST = ["A", "B:24:layer:full", "C:24:-:full", "B:24:layer:shift", "C:24:-:shift"]
REST = [f"{k}:{w}:{g}:{s}" for k, g in (("B", "layer"), ("C", "-"), ("B", "global"))
        for w in (16, 20, 24, 32) for s in ("full", "shift")]


HQ_MQ = 8
HW = Path(os.environ.get("DK_HADFX", "hadfx")) / "model"   # the element study's hadfx-base checkout (not published), for --check-hw


def hw_to_fixed(x: torch.Tensor, f: torch.Tensor, w: int) -> tuple[torch.Tensor, int]:
    """dk_hadq.to_fixed on a float32 tensor [rows, n] with ``f`` [rows] (int64)."""
    u = x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e = (u >> 23) & 0xFF
    sig = torch.where(e == 0, torch.zeros_like(u), (u & 0x7FFFFF) | (1 << 23))
    k = e - 150 + f[:, None]
    left = sig << torch.clamp(k, 0, 38)
    r = torch.clamp(-k, 1, 26)
    right = (sig + (torch.ones_like(r) << (r - 1))) >> r
    mag = torch.where(k >= 0, left, right)
    q = torch.where((u >> 31) == 1, -mag, mag)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    sat = int(((q < lo) | (q > hi)).sum())
    return torch.clamp(q, lo, hi), sat


def hw_block_f(x: torch.Tensor, w: int) -> torch.Tensor:
    """dk_hadq.scale_exp, block: ``W + 125 - e_max`` (0 for an all-zero row)."""
    e = ((x.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF) >> 23) & 0xFF
    em = e.max(dim=1).values
    return torch.where(em > 0, w + 125 - em, torch.zeros_like(em))


def hw_codes(y: torch.Tensor, fq: torch.Tensor, qmax: int, had_inv: float):
    """dk_hadq.fused_codes and hadq_task's s_x on integer rows ``y``."""
    lo = torch.clamp(y.min(dim=1).values, max=0)
    hi = torch.clamp(y.max(dim=1).values, min=0)
    R = hi - lo
    deg = R == 0
    Rs = torch.where(deg, torch.ones_like(R), R)
    L = torch.frexp(Rs.to(torch.float64))[1].to(torch.int64)      # bitlength (R < 2^53)
    K = L + HQ_MQ
    M = ((qmax << (K + 1)) // Rs + 1) >> 1
    half = torch.ones_like(K) << (K - 1)
    z = torch.clamp((-lo * M + half) >> K, 0, qmax)
    codes = torch.clamp(((y * M[:, None] + half[:, None]) >> K[:, None]) + z[:, None], 0, qmax)
    t = torch.ldexp(Rs.to(torch.float32), -fq.to(torch.float32))  # f32(R) 2^-Fq
    rg = K_ftz(t * torch.tensor(had_inv, dtype=torch.float32, device=y.device))
    s = K_ftz(rg * torch.tensor(np.float32(1.0 / qmax), device=y.device))
    codes = torch.where(deg[:, None], torch.zeros_like(codes), codes)
    z = torch.where(deg, torch.zeros_like(z), z)
    s = torch.where(deg, torch.zeros_like(s), s)
    return codes, z, s


def K_ftz(v: torch.Tensor) -> torch.Tensor:
    return K.ftz(v)


def wht_int(X: torch.Tensor, shift: bool) -> tuple[torch.Tensor, int]:
    """Unnormalised Walsh-Hadamard over the last axis in int64 (dk_fast.had's order); with
    ``shift`` each stage halves with round half up. Returns Y and the shifts applied."""
    n0, n = X.shape
    step, k = 1, 0
    while step < n:
        y = X.reshape(n0, n // (2 * step), 2, step)
        a, b = y[:, :, 0], y[:, :, 1]
        s, d = a + b, a - b
        if shift:
            s, d = (s + 1) >> 1, (d + 1) >> 1
            k += 1
        X = torch.stack([s, d], dim=2).reshape(n0, n)
        step *= 2
    return X, k


class FastHadFx(K.Fast):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.variant = "A"
        self.cal = None                      # per-layer absmax of the SwiGLU output
        self.layer = 0
        self.pending = None
        self.stats = {}
        self.compare = True                  # also A's codes for the same row (statistics)

    def reset_stats(self):
        self.stats = {"codes": 0, "diff": 0, "sat": 0, "inputs": 0, "absdiff_max": 0}

    def had(self, x, ly=None):
        ly = self.layer % self.L
        self.layer += 1
        if self.cal is not None and self.variant == "cal":
            self.calmax[ly] = max(self.calmax[ly], float(x.abs().max()))
        if self.variant in ("A", "cal"):
            return super().had(x)
        kind, W, g, sch = self.variant.split(":")
        W = int(W)
        if kind in ("HS", "HB"):
            if kind == "HS":
                amax = self.cal[ly] if g == "layer" else max(self.cal)
                F = -math.ceil(math.log2(amax / ((1 << (W - 1)) - 1)))
                f = torch.full((x.shape[0],), F, dtype=torch.int64, device=x.device)
            else:
                f = hw_block_f(x, W)
            X, sat = hw_to_fixed(x, f, W)
            self.stats["sat"] += sat
            self.stats["inputs"] += X.numel()
            Y, _ = wht_int(X, False)
            self.pending = ("hw", Y, f, super().had(x) if self.compare else None)
            return x
        top = (1 << (W - 1)) - 1
        x64 = x.to(torch.float64)
        if kind == "B":
            amax = self.cal[ly] if g == "layer" else max(self.cal)
            lsb = torch.full((x.shape[0],), amax / top, dtype=torch.float64, device=x.device)
            q = torch.round(x64 / lsb[:, None])
            self.stats["sat"] += int((q.abs() > top).sum())
        else:
            _, e = torch.frexp(x.abs().max(dim=1).values.to(torch.float64))
            lsb = torch.ldexp(torch.ones_like(e, dtype=torch.float64), (e - (W - 1)))
            q = torch.round(x64 / lsb[:, None])
        X = torch.clamp(q, -top - 1, top).to(torch.int64)
        self.stats["inputs"] += X.numel()
        Y, k = wht_int(X, sch == "shift")
        step = lsb * (2.0 ** k) * float(self.had_inv)       # Y = H X / 2^k
        self.pending = (Y, step, super().had(x) if self.compare else None)
        return x

    def act_quant(self, x):
        if self.pending is None:
            return super().act_quant(x)
        if self.pending[0] == "hw":
            _, Y, f, ref = self.pending
            self.pending = None
            codes, z, s = hw_codes(Y, f, self.qmax, float(self.had_inv))
            return self._count(codes, ref, z, s)
        Y, step, ref = self.pending
        self.pending = None
        qm = self.qmax
        lo = torch.clamp(Y.min(dim=1).values, max=0)
        hi = torch.clamp(Y.max(dim=1).values, min=0)
        R = hi - lo
        deg = R == 0
        inv = qm / torch.where(deg, torch.ones_like(R), R).to(torch.float64)
        z = torch.clamp(torch.round(-lo.to(torch.float64) * inv).to(torch.int64), 0, qm)
        codes = torch.clamp(torch.round(Y.to(torch.float64) * inv[:, None]).to(torch.int64)
                            + z[:, None], 0, qm)
        s = (R.to(torch.float64) * step / qm).to(torch.float32)
        codes = torch.where(deg[:, None], torch.zeros_like(codes), codes)
        z = torch.where(deg, torch.zeros_like(z), z)
        s = torch.where(deg, torch.zeros_like(s), s)
        return self._count(codes, ref, z, s)

    def _count(self, codes, ref, z, s):
        if ref is None:
            return codes, z, s
        rc, _, _ = super().act_quant(ref)
        d = (codes != rc)
        self.stats["codes"] += codes.numel()
        self.stats["diff"] += int(d.sum())
        self.stats["absdiff_max"] = max(self.stats["absdiff_max"],
                                        int((codes - rc).abs().max()))
        return codes, z, s


def check_hw(rows: int = 6, seed: int = 1) -> dict:
    """The torch mirror against dk-elem's dk_hadq.py (hadfx b5b4fcf) on random rows
    with outliers, a zero row and a saturating row: codes, z and s bits must be equal."""
    sys.path.insert(0, str(HW))
    import dk_elem as D
    import dk_hadq as Q
    import dkv_had as HH

    n, out = 8192, {"rows": 0, "equal": 0}
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, n)) * rng.choice([1e-3, 1.0, 50.0], (rows, 1))).astype(np.float32)
    x[0, :] = 0
    x[1, 17] = 3000.0
    hinv = float(np.float32(HH.had_inv(n)))
    assert hinv == float(torch.tensor(1.0) / (torch.tensor(64.0) * torch.tensor(math.sqrt(2)))), "had_inv"
    for W in (16, 20, 24, 32):
        for mode in (0, 1):
            p = {"HQ_W": W, "HQ_MODE": mode, "HQ_SHIFT": 0, "HQ_MQ": HQ_MQ}
            xt = torch.from_numpy(x)
            F0 = -math.ceil(math.log2(40.0 / ((1 << (W - 1)) - 1)))       # row 1 saturates
            f = hw_block_f(xt, W) if mode else torch.full((rows,), F0, dtype=torch.int64)
            q, _ = hw_to_fixed(xt, f, W)
            y, _ = wht_int(q, False)
            c, z, sx = hw_codes(y, f, 255, hinv)
            for i in range(rows):
                u = x[i].view(np.uint32).astype(np.uint64)
                cmd = D.Cmd(1, 3, 0, 0, 0, F0 & 0xFF, n)
                fi = Q.scale_exp(u, cmd, p)
                qi, _ = Q.to_fixed(u, fi, W)
                yi = Q.butterflies(qi, 0)
                ci, zi, ri, _ = Q.fused_codes(yi, 255, p)
                if ri:
                    t, _ = Q.i2f_scaled(ri, Q.fq_of(fi, n, p))
                    rg, _ = D.fmul(t, int(D.bits(HH.had_inv(n))))
                    sb, _ = D.fmul(rg, Q.RCP[255])
                else:
                    sb = 0
                ok = (int(f[i]) == fi and np.array_equal(q[i].numpy(), qi)
                      and c[i].tolist() == ci and int(z[i]) == zi
                      and int(sx[i:i + 1].view(torch.int32)[0]) & 0xFFFFFFFF == sb)
                out["rows"] += 1
                out["equal"] += int(ok)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", default=",".join(FIRST + [v for v in REST if v not in FIRST]))
    ap.add_argument("--cal-windows", type=int, default=4)
    ap.add_argument("--windows", type=int, default=8, help="test windows (8: 16,376 tokens)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--check-hw", action="store_true", help="only the mirror's bit check")
    ap.add_argument("--ref-a", type=Path, default=None, help="A's per_token_A.npz (top-1)")
    a = ap.parse_args(argv)
    if a.check_hw:
        r = check_hw()
        print(json.dumps(r))
        return 0 if r["rows"] == r["equal"] else 1
    torch.backends.cuda.matmul.allow_tf32 = False
    import dk_config as C
    import dk_export as X
    import dk_fp as F
    from run_eval import nll_argmax

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = C.get("l1b")
    t, _ = X.logical_tensors(X.load_published(X.CKPT), cfg)
    t["s_k"] = np.load(CAL / "s_k_kivi_train.npy").astype(np.float32)
    t["sigma"] = np.load(CAL / "sigma_kivi_train.npy").astype(np.float32)
    t["inv_s_k"], t["inv_sigma"] = F.recip(t["s_k"]), F.recip(t["sigma"])
    fast = FastHadFx(t, cfg, device=a.device, hadamard=True, rsqrt_cpu=F.rsqrt)
    del t
    fast.attn_mode = "unit"
    # calibration: the SwiGLU output's absmax per layer on train windows
    fast.cal, fast.calmax, fast.variant = [], [0.0] * fast.L, "cal"
    tr = np.load(TRAIN)
    for w in range(min(a.cal_windows, tr.shape[0])):
        fast.layer = 0
        fast.forward(tr[w])
    fast.cal = list(fast.calmax)
    (a.out / "cal_absmax.json").write_text(json.dumps(fast.cal) + "\n")
    toks = np.load(TEST)[:a.windows]
    ref_arg = np.load(a.ref_a)["arg"][:a.windows] if a.ref_a else None
    for v in a.variants.split(","):
        t0 = time.time()
        fast.variant = v
        fast.reset_stats()
        nl, ar = [], []
        for w in range(toks.shape[0]):
            fast.layer = 0
            rec = fast.forward(toks[w])
            lg = torch.from_numpy(rec["logits"]).to(a.device)
            n_, _ = nll_argmax(lg, torch.from_numpy(toks[w]).to(a.device))
            nl.append(n_)
            ar.append(K.argmax_c30(lg[:-1]).cpu().numpy())
            del rec, lg
        N, A = np.stack(nl), np.stack(ar)
        if v == "A":
            ref_arg = A
            np.savez(a.out / "per_token_A.npz", nll=N, arg=A)
        st = fast.stats
        row = {"variant": v, "ppl": float(np.exp(N.mean())), "predicted": int(N.size),
               "top1_vs_A": float((A == ref_arg).mean()) if ref_arg is not None else None,
               "code_diff_frac": st["diff"] / st["codes"] if st.get("codes") else 0.0,
               "code_absdiff_max": st.get("absdiff_max", 0),
               "sat_frac": st["sat"] / st["inputs"] if st.get("inputs") else 0.0,
               "sat": st.get("sat", 0), "wall_s": round(time.time() - t0, 1),
               "device": torch.cuda.get_device_name(a.device)}
        with open(a.out / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    (a.out / "DONE").write_text("done\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
