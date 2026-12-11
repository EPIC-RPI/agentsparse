"""Meta's published Llama-3.2-1B SpinQuant INT4 export through the kernel's packer.

Reads ``consolidated.00.pth`` of ``meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8``
(Meta's own export, used locally under Meta's licence; never copied into a repository),
turns it into the decode kernel's logical tensors at configuration ``l1b`` (the names of
``model/kernel/hw/layout/dk.layout.toml``, shapes of ``dk_emu.shapes``) and packs them
with the kernel's packer (``model/kernel/model/dk_pack.py``, pinned in ``study.toml``).

What the published file holds (recipe.md, section 2): per transformer-block linear an
int8 tensor of int4 codes in [-8, 7] (``.weight``) and one float32 scale per group of 32
inputs of an output row (``.scales``, shape [rows, d_in / 32]); no zero points
(symmetric); ``tok_embeddings`` and ``output`` as int8 codes with one float32 scale per
row; every RMSNorm gain 1.0 (folded into the next linears by SpinQuant); q and k rows in
Meta's interleaved rotary order; the down projection's input expects an online
Walsh-Hadamard transform (SpinQuant's R4).

The mapping to the kernel's tensors, each step exact except the two scale roundings:

- ``qkv[l]``: grouped per KV head (contract C4): for KV head ``j`` the rows of query
  heads ``4j .. 4j+3``, then k head ``j``, then v head ``j``. The q and k rows of each head
  are permuted from Meta's interleaved pairs ``(2i, 2i+1)`` to the kernel's rotate-half
  pairs ``(i, i+32)`` (contract C6): row ``a * 32 + i`` of a head is Meta's row
  ``2 i + a``. A row permutation moves each row with its own scales, so it is exact.
- ``o[l]``: ``wo`` as published (its columns follow v's channel order, which is unchanged).
- ``gu[l]``: rows interleaved (C5): row ``2i`` gate ``w1[i]``, row ``2i+1`` up ``w3[i]``.
- ``down[l]``: ``w2`` as published (the Hadamard is merged into it; the kernel must apply
  the online transform to its input: recipe.md D1).
- head: ``output`` codes as ``16 hi + lo`` (C2); embedding: ``tok_embeddings`` codes.
- scales: ``dk_emu.scale_format`` per row (one exponent per row, a 16-bit mantissa per
  group; head and embedding: one group). Its relative change is reported per tensor kind.
- ``gain``: the published gains (all 1.0); ``rope``: the kernel's ``dk_emu.rope_table``,
  which applies Llama 3's scaling since the kernel's A2 revision (this file's own
  ``rope_table`` was the definition before; the two are byte-equal, checked by the tensor
  digest); ``s_k``: the emulator's own rule P6 on the dequantised k rows;
  ``sigma``: an export-side rule of this study (recipe.md E2), a power of two above the
  Cauchy-Schwarz bound of the value scale.

Usage (environment ``agentsparse``: NumPy, torch to read the file, the framework)::

    python model/dk_export.py [--ckpt PATH] [--out DIR] [--no-pack]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KMODEL = HERE.parent
if str(KMODEL) not in sys.path:
    sys.path.insert(0, str(KMODEL))

import dk_config as C  # noqa: E402
import dk_emu as E  # noqa: E402
import dk_fp as F  # noqa: E402

f32 = np.float32
from dk_data import DATA, HF_HUB  # noqa: E402

CKPT = (HF_HUB / ("models--meta-llama--Llama-3.2-1B-Instruct-"
            "SpinQuant_INT4_EO8/snapshots/b8c08c95d0476ccb6fc86e9410818d602ecca19d/"
            "consolidated.00.pth"))
OUT = DATA / "export"

# Llama 3.x rotary scaling (ExecuTorch examples/models/llama/rope.py apply_scaling, with
# scale_factor 32 for llama3_2 set in model.py; the HF config of Llama-3.2-1B gives the
# same four numbers): recipe.md section 2.6
ROPE_FACTOR, ROPE_LOW, ROPE_HIGH, ROPE_OLD_CTX = 32.0, 1.0, 4.0, 8192
SIGMA_MARGIN = 1.01      # E2: slack over the bound for the activation quantiser's error


def sha256_file(p: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_published(path: Path) -> dict[str, np.ndarray]:
    import torch

    sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    out = {}
    for k, v in sd.items():
        out[k] = (v.float() if v.dtype == torch.bfloat16 else v).numpy()
    return out


def rope_perm(hd: int) -> np.ndarray:
    """Index map for one head: kernel row ``a * hd/2 + i`` is Meta's row ``2 i + a``."""
    h = hd // 2
    return np.array([2 * i + a for a in (0, 1) for i in range(h)], dtype=np.int64)


def scaled_freqs(hd: int, theta: float) -> list[float]:
    """Llama-3 rotary frequencies with the 3.2 scaling, in float64 (recipe.md 2.6)."""
    out = []
    lo_wl, hi_wl = ROPE_OLD_CTX / ROPE_LOW, ROPE_OLD_CTX / ROPE_HIGH
    for i in range(hd // 2):
        f = 1.0 / theta ** (2.0 * i / hd)
        wl = 2 * math.pi / f
        if wl < hi_wl:
            out.append(f)
        elif wl > lo_wl:
            out.append(f / ROPE_FACTOR)
        else:
            sm = (ROPE_OLD_CTX / wl - ROPE_LOW) / (ROPE_HIGH - ROPE_LOW)
            out.append((1 - sm) * f / ROPE_FACTOR + sm * f)
    return out


def rope_table(cfg, max_pos: int | None = None) -> np.ndarray:
    """``[MAX_POS, HD]`` float32: ``cos`` of the HD/2 scaled frequencies, then ``sin``
    (contract 3.4 layout), angles and trigonometry in float64, rounded once."""
    hd = cfg.HEAD_DIM
    n = int(max_pos or cfg.MAX_POS)
    fr = np.array(scaled_freqs(hd, float(cfg.ROPE_THETA)), dtype=np.float64)
    ang = np.arange(n, dtype=np.float64)[:, None] * fr[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(f32)


def fmt_rows(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``dk_emu.scale_format`` row by row: mantissas uint16 ``[rows, groups]``, exponents
    int8 ``[rows]``."""
    m = np.zeros(s.shape, dtype=np.uint16)
    e = np.zeros(s.shape[0], dtype=np.int8)
    for r in range(s.shape[0]):
        m[r], e[r] = E.scale_format(s[r])
    return m, e


def scale_stats(s: np.ndarray, m: np.ndarray, e: np.ndarray) -> dict:
    """Relative change of each float scale when stored as ``m * 2^-e``, and the part that
    the shared row exponent causes (a per-group exponent would keep 16 mantissa bits)."""
    s64 = s.astype(np.float64)
    hw = m.astype(np.float64) * np.ldexp(1.0, -e.astype(np.int64))[:, None]
    rel = np.abs(hw - s64) / s64
    # what the same 16-bit mantissa would give with its own exponent per group
    fe = np.floor(np.log2(65535.0 / s64))
    own = np.abs(np.rint(s64 * 2.0 ** fe) * 2.0 ** -fe - s64) / s64
    bits = np.log2(np.maximum(m.astype(np.float64), 1.0))
    return {"groups": int(s.size), "rel_max": float(rel.max()), "rel_mean": float(rel.mean()),
            "rel_p99": float(np.quantile(rel, 0.99)),
            "rel_own_exp_max": float(own.max()),
            "mantissa_bits_min": float(bits.min()),
            "mantissa_bits_p01": float(np.quantile(bits, 0.01)),
            "mantissa_bits_median": float(np.median(bits)),
            "row_ratio_max": float((s64.max(1) / s64.min(1)).max()),
            "zero_mantissas": int((m == 0).sum())}


def weight_change(codes: np.ndarray, s: np.ndarray, m: np.ndarray, e: np.ndarray,
                  group: int) -> float:
    """``||W_hw - W_pub||_F / ||W_pub||_F`` of the dequantised matrix."""
    w = codes.astype(np.float64).reshape(codes.shape[0], -1, group)
    hw = m.astype(np.float64) * np.ldexp(1.0, -e.astype(np.int64))[:, None]
    d = w * (hw - s.astype(np.float64))[:, :, None]
    return float(np.linalg.norm(d) / np.linalg.norm(w * s.astype(np.float64)[:, :, None]))


def logical_tensors(pub: dict[str, np.ndarray], cfg) -> tuple[dict[str, np.ndarray], dict]:
    """The kernel's logical tensors at ``cfg`` from the published state dict, and the
    rounding report."""
    L, D, HD, KV, GQ, G = (cfg.L, cfg.D_MODEL, cfg.HEAD_DIM, cfg.N_KV, cfg.G_Q, cfg.GROUP)
    perm = rope_perm(HD)
    t: dict[str, np.ndarray] = {}
    stats: dict = {"qkv": [], "o": [], "gu": [], "down": []}
    wchg: dict = {"qkv": [], "o": [], "gu": [], "down": []}
    gains = np.zeros((2 * L + 1, D), dtype=f32)
    s_k = np.zeros((L, KV, HD), dtype=f32)
    sig = np.zeros((L, KV), dtype=f32)
    for ly in range(L):
        p = f"layers.{ly}."
        gains[2 * ly] = pub[p + "attention_norm.weight"]
        gains[2 * ly + 1] = pub[p + "ffn_norm.weight"]

        def wq(name):
            return pub[p + name + ".weight"].astype(np.int8), pub[p + name + ".scales"]

        (q, qs), (k, ks), (v, vs) = wq("attention.wq"), wq("attention.wk"), wq("attention.wv")
        rows_c, rows_s = [], []
        for j in range(KV):
            for hh in range(GQ * j, GQ * j + GQ):
                idx = hh * HD + perm
                rows_c.append(q[idx]); rows_s.append(qs[idx])
            idx = j * HD + perm
            rows_c.append(k[idx]); rows_s.append(ks[idx])
            rows_c.append(v[j * HD:(j + 1) * HD]); rows_s.append(vs[j * HD:(j + 1) * HD])
        blocks = {"qkv": (np.concatenate(rows_c), np.concatenate(rows_s))}
        blocks["o"] = wq("attention.wo")
        (w1, s1), (w3, s3) = wq("feed_forward.w1"), wq("feed_forward.w3")
        gc = np.empty((2 * w1.shape[0], w1.shape[1]), dtype=np.int8)
        gs = np.empty((2 * s1.shape[0], s1.shape[1]), dtype=np.float32)
        gc[0::2], gc[1::2], gs[0::2], gs[1::2] = w1, w3, s1, s3
        blocks["gu"] = (gc, gs)
        blocks["down"] = wq("feed_forward.w2")
        for name, (c, s) in blocks.items():
            m, e = fmt_rows(s)
            t[f"w_{name}{ly}"], t[f"m_{name}{ly}"], t[f"e_{name}{ly}"] = c, m, e
            stats[name].append(scale_stats(s, m, e))
            wchg[name].append(weight_change(c, s, m, e, G))
        # P6 (the emulator's rule): s_k = 4 x the larger rotary-pair norm of the
        # dequantised k row (times the gain) over 127, on the kernel's rotate-half rows
        kd = (k[: KV * HD].astype(np.float64).reshape(KV * HD, -1, G)
              * ks.astype(np.float64)[:, :, None]).reshape(KV * HD, -1)
        g = gains[2 * ly].astype(np.float64)
        vd = (v.astype(np.float64).reshape(KV * HD, -1, G)
              * vs.astype(np.float64)[:, :, None]).reshape(KV * HD, -1)
        for j in range(KV):
            kr = kd[j * HD + perm] * g[None, :]
            nrm = np.linalg.norm(kr, axis=1)
            pair = np.maximum(nrm, np.roll(nrm, HD // 2))
            s_k[ly, j] = (E.KEY_CLIP * pair / E.KV_QMAX).astype(f32)
            # E2 (this study): |v_c| <= ||w_v,c|| ||x||, ||x|| = sqrt(D) after RMSNorm
            # with unit gains; sigma a power of two with the bound's sv <= 65535
            vb = np.linalg.norm(vd[j * HD:(j + 1) * HD] * g[None, :], axis=1).max()
            bound = vb * math.sqrt(D) * SIGMA_MARGIN / E.KV_QMAX
            sig[ly, j] = f32(2.0 ** math.ceil(math.log2(bound / E.SV_MAX)))
    gains[2 * L] = pub["norm.weight"]
    t["gain"] = gains
    t["s_k"], t["inv_s_k"] = s_k, F.recip(s_k)
    t["sigma"], t["inv_sigma"] = sig, F.recip(sig)
    oc, os_ = pub["output.weight"].astype(np.int8), pub["output.scales"].reshape(-1, 1)
    t["w_head_hi"] = (oc.astype(np.int16) >> 4).astype(np.int8)
    t["w_head_lo"] = (oc.astype(np.int16) & 15).astype(np.uint8)
    mh, eh = fmt_rows(os_)
    t["m_head"], t["e_head"] = mh[:, 0], eh
    ec, es = pub["tok_embeddings.weight"].astype(np.int8), pub["tok_embeddings.scales"].reshape(-1, 1)
    me, ee = fmt_rows(es)
    t["emb"], t["m_emb"], t["e_emb"] = ec, me[:, 0], ee
    t["rope"] = E.rope_table(cfg)   # the kernel's own table (A2: Llama 3 scaling)
    t["sig_table"] = F.sigmoid_table().copy()
    rep = {"block_scales": {}, "head_scales": scale_stats(os_, mh, eh),
           "emb_scales": scale_stats(es, me, ee),
           "head_weight_change": weight_change(oc, os_, mh, eh, D),
           "emb_weight_change": weight_change(ec, es, me, ee, D)}
    for name in stats:
        ss = stats[name]
        rep["block_scales"][name] = {
            "rel_max": max(x["rel_max"] for x in ss),
            "rel_mean": float(np.mean([x["rel_mean"] for x in ss])),
            "rel_p99_max": max(x["rel_p99"] for x in ss),
            "rel_own_exp_max": max(x["rel_own_exp_max"] for x in ss),
            "mantissa_bits_min": min(x["mantissa_bits_min"] for x in ss),
            "mantissa_bits_p01_min": min(x["mantissa_bits_p01"] for x in ss),
            "mantissa_bits_median": float(np.median([x["mantissa_bits_median"] for x in ss])),
            "row_ratio_max": max(x["row_ratio_max"] for x in ss),
            "zero_mantissas": sum(x["zero_mantissas"] for x in ss),
            "weight_change_max": max(wchg[name]),
            "weight_change_mean": float(np.mean(wchg[name]))}
    rep["code_ranges"] = {
        "block_min": int(min(t[f"w_{n}{ly}"].min() for ly in range(L) for n in stats)),
        "block_max": int(max(t[f"w_{n}{ly}"].max() for ly in range(L) for n in stats)),
        "head_min": int(oc.min()), "head_max": int(oc.max()),
        "emb_min": int(ec.min()), "emb_max": int(ec.max()),
        "head_minus128": int((oc == -128).sum()), "emb_minus128": int((ec == -128).sum())}
    rep["tied"] = {"codes_equal": bool(np.array_equal(oc, ec)),
                   "scales_equal": bool(np.array_equal(os_, es))}
    rep["gains_all_one"] = bool(np.all(gains == 1.0))
    rep["sigma_log2"] = {"min": int(np.log2(sig).min()), "max": int(np.log2(sig).max())}
    rep["s_k"] = {"min": float(s_k.min()), "max": float(s_k.max())}
    return t, rep


def check_shapes(t: dict, cfg) -> None:
    want = E.shapes(cfg)
    for k, sh in want.items():
        if k not in t:
            raise KeyError(f"export lacks {k}")
        if tuple(t[k].shape) != tuple(sh):
            raise ValueError(f"{k}: shape {t[k].shape}, the emulator wants {sh}")


def tensors_digest(t: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(t):
        a = np.ascontiguousarray(t[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-pack", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="digest only (GPU host)")
    ap.add_argument("--attn-cal", type=Path, default=None,
                    help="the attention scales of the unit's own calibration (run_k8c: "
                         "s_k_kivi_train.npy, sigma_kivi_train.npy) in place of P6 and E2")
    a = ap.parse_args(argv)
    cfg = C.get("l1b")
    t0 = time.time()
    pub = load_published(a.ckpt)
    t, rep = logical_tensors(pub, cfg)
    if a.attn_cal is not None:
        # recipe.md E6 (K8-KIVI, the attention unit's calibration on held-out text)
        t["s_k"] = np.load(a.attn_cal / "s_k_kivi_train.npy").astype(f32)
        t["sigma"] = np.load(a.attn_cal / "sigma_kivi_train.npy").astype(f32)
        t["inv_s_k"], t["inv_sigma"] = F.recip(t["s_k"]), F.recip(t["sigma"])
        rep["attn_scales"] = {"rule": "E6 K8-KIVI: s_k = absmax_t |k| / 127 per (l, j, c), "
                              "sigma = max_t s_v / 65535 per (l, j), wikitext-2 train 8 x "
                              "2,048 tokens (run_k8c)",
                              "s_k_sha256": hashlib.sha256(t["s_k"].tobytes()).hexdigest(),
                              "sigma_sha256": hashlib.sha256(t["sigma"].tobytes()).hexdigest()}
    check_shapes(t, cfg)
    dig = tensors_digest(t)
    rep["tensors_sha256"] = dig
    rep["export_s"] = round(time.time() - t0, 1)
    print(f"logical tensors {dig} in {rep['export_s']} s")
    if a.no_save:
        print(json.dumps(rep, indent=1))
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "tensors_l1b.npz", **t)
    meta = {"source": str(a.ckpt), "source_sha256": sha256_file(a.ckpt),
            "config": "l1b", "tensors_sha256": dig, "rope_scaling":
            {"factor": ROPE_FACTOR, "low": ROPE_LOW, "high": ROPE_HIGH, "old_ctx": ROPE_OLD_CTX},
            "rules": {"s_k": "dk_emu P6 (KEY_CLIP 4) on dequantised k rows",
                      "sigma": f"E2: 2^ceil(log2(max_c ||w_v,c|| sqrt(D) {SIGMA_MARGIN} / 127 "
                               "/ 65535))",
                      "scales": "dk_emu.scale_format per row"},
            "report": rep}
    if not a.no_pack:
        import dk_pack as P

        t1 = time.time()
        images, _ = P.pack(t, cfg)
        img = {}
        for name, b in images.items():
            (a.out / f"{name}.bin").write_bytes(b)
            img[name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        meta["images"] = img
        meta["pack_s"] = round(time.time() - t1, 1)
        print(f"packed {len(images)} images in {meta['pack_s']} s")
    (a.out / "tensors.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
