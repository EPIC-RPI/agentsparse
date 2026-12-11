"""dk_emu: the NumPy reference emulator of the decode kernel (contract.md sections 1.1,
3.1, 6.1 and the PROPOSED section; a project note), under the framework's emulator
protocol (`agentsparse.bridge.system`, docs/system-check.md "The emulator").

Configurations (`model/dk_config.py`), bound by the manifest's ``[system] name``
(``decode-kernel-<toyA|toyB|toyD|l1b>[-a4]``):

- ``toy-A`` (:class:`DkToyA`): the framework fixture tinydec's arithmetic and seeded
  weights; equal to its emulator K0 on every probe (model/test_dk_toya.py, and
  ``asp bridge system check --against`` on a run directory of each);
- ``toy-B`` (:class:`DkEmulator`): the kernel's arithmetic at toy size: 4-bit weights in
  groups of 32 with a 16-bit mantissa per group and a power-of-two exponent per row,
  asymmetric per-token activation codes (8 bits, or 4 with ``-a4``), exact integer
  accumulation, float32 elsewhere in the declared order with subnormals flushed and no
  fused multiply-add, RMSNorm, rotary embedding (rotate-half pairs, C6), grouped-query
  attention, SwiGLU, an 8-bit two-pass head, argmax (C30); seeded weights generated here
  (:func:`make_tensors`, the toy's "export");
- ``toy-D`` (:class:`DkEmulator`): toy-B's arithmetic at width 512, ``HEAD_DIM = 64`` and
  ``P = 3`` (a review: wide accumulators, padding rows, the unit's head width);
- ``l1b`` (:class:`DkEmulator`): shape-checked (:meth:`DkEmulator.shapes`) and, with
  ``tensors=`` (the export of `dk-export`), run (A2; a framework limitation noted by the study).

**The online Hadamard** (op ``had``, A2, `dk-export` recipe.md D1): where the
configuration sets ``HAD``, SwiGLU's output passes through the normalised Walsh-Hadamard
transform of length ``D_FF`` before ``down_in_quant`` (:func:`had`); the toys' export folds
the same orthonormal matrix into ``down``'s input side, as the published model's export
does.

**Attention is dense and exact here** (op ``attend``): every token of the history, integer
scores, one maximum per query, weights from a 64-entry exponent table, integer sums
(contract PROPOSED P5). It is the study's own definition, *not* the attention unit's
arithmetic (`spa_frame.attend_frame`: sparse pages, online softmax, page-local key
levels, which this study has not read), and nothing shows the unit's dense mode computes
P5's bits: ``DkEmulatorUnit`` (below) puts the unit's arithmetic in its place, and the
kernel's checks against the real attention unit use it.

The framework's op declarations are per class (`@op` carries ``scale_bits`` and the class
into the negative controls), so the two arithmetics are two classes of this one module
sharing the configuration, the prefill and the run writer (the study's design log, R1).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.bridge.system import Emulator, op

# the framework loads this file by its path (no package): its siblings by name
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import dk_config as C  # noqa: E402
import dk_fp as F  # noqa: E402

f32 = np.float32
SEED = 0


# ======================================================================================
# toy-A: the fixture's arithmetic (tinydec K0), rewritten here op by op
# ======================================================================================

A_QMAX, A_SCALE_BITS, A_KV_SHIFT = 127, 8, 4


def a_mantissa(x: np.ndarray, bits: int) -> np.ndarray:
    """Positive ``x`` rounded to a ``bits``-bit mantissa, as float32."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    return np.ldexp(np.rint(m * 2.0 ** bits) / 2.0 ** bits, e).astype(f32)


def a_weights(seed: int = SEED, tie_rows: tuple[int, int] | None = None) -> dict:
    """toy-A's logical weights: the fixture's seeded draws in the fixture's order."""
    cfg = C.get("toy-A")
    D, H, KVH, HD, FF, V = (cfg.D_MODEL, cfg.N_HEADS, cfg.N_KV, cfg.HEAD_DIM, cfg.D_FF,
                            cfg.VOCAB)
    rng = np.random.default_rng(seed)

    def lin(rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
        w = rng.standard_normal((rows, cols)) / np.sqrt(cols)
        s = a_mantissa(np.max(np.abs(w), axis=1) / A_QMAX, A_SCALE_BITS)
        q = np.clip(np.rint(w / s[:, None].astype(np.float64)), -A_QMAX, A_QMAX)
        return q.astype(np.int8), s

    def norm() -> np.ndarray:
        return (1.0 + 0.1 * rng.standard_normal(D)).astype(f32)

    w: dict = {"emb": rng.standard_normal((V, D)).astype(f32), "layers": []}
    for _ in range(cfg.L):
        ly = {}
        ly["attn_norm"] = norm()
        for name, r, c in (("q_proj", H * HD, D), ("k_proj", KVH * HD, D),
                           ("v_proj", KVH * HD, D), ("o_proj", D, H * HD)):
            ly[name] = lin(r, c)
        ly["mlp_norm"] = norm()
        for name, r, c in (("gate_proj", FF, D), ("up_proj", FF, D), ("down_proj", D, FF)):
            ly[name] = lin(r, c)
        w["layers"].append(ly)
    w["final_norm"] = norm()
    wl, sl = lin(V, D)
    if tie_rows is not None:
        a, b = tie_rows
        wl[b], sl[b] = wl[a], sl[a]
    w["lm_head"] = (wl, sl)
    inv = 10000.0 ** (-np.arange(0, HD, 2) / HD)
    ang = np.arange(cfg.MAX_POS)[:, None] * inv[None, :]
    w["cos"], w["sin"] = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
    return w


class _DkBase(Emulator):
    """Configuration binding, token choice and prefill shared by both arithmetics."""

    CONFIG_KEYS: tuple[str, ...] = ()

    def __init__(self, manifest, **kw: Any) -> None:
        super().__init__(manifest)
        self.cfg, self.bits = C.from_manifest_name(manifest.name)
        if self.cfg.name not in self.CONFIG_KEYS:
            raise ValueError(f"{type(self).__name__} takes {self.CONFIG_KEYS}, the "
                             f"manifest names {self.cfg.name}")
        want = C.manifest_dims(self.cfg)
        if dict(manifest.dims) != want:
            raise ValueError(f"manifest dims {manifest.dims} are not {self.cfg.name}'s {want}")

    def pick(self, logits: np.ndarray) -> int:
        return int(np.argmax(logits))

    def prefill(self, tokens: list[int]) -> dict[str, np.ndarray]:
        """The prompt state after ``tokens``: per layer and history probe the codes the
        emulator appended (each history probe's quantiser), the first decode token (the
        argmax at the last prompt position) and its position. One history probe: the key
        ``history``; several: ``history.<probe>`` each."""
        m = self.manifest
        hps = m.histories()
        hist = [{p.name: np.zeros((0, *m.shape_of(p)), dtype=p.dtype) for p in hps}
                for _ in range(m.layers)]
        h = None
        for pos, t in enumerate(tokens):
            h = self.run_embed(int(t))
            for ly in range(m.layers):
                fed = hist[ly] if len(hps) > 1 else hist[ly][hps[0].name]
                out = self.run_layer(ly, h, fed, pos)
                for p in hps:
                    hist[ly][p.name] = np.concatenate(
                        [hist[ly][p.name], out.taps[p.quantiser].codes[None].astype(p.dtype)])
                h = out.value
        first = self.pick(self.run_head(h).value)
        state = {"token": np.int64(first), "position": np.int64(len(tokens))}
        for p in hps:
            state[m.history_key(p)] = np.stack([hist[ly][p.name] for ly in range(m.layers)])
        return state


class DkToyA(_DkBase):
    """dk_emu at ``toy-A``: tinydec's arithmetic (int8 per-row weights with an 8-bit
    mantissa scale, symmetric int8 per-token activations, fp-library RMSNorm, softmax and
    SiLU, interleaved rotary pairs, K/V codes of ``x * 16``)."""

    CONFIG_KEYS = ("toy-A",)

    def __init__(self, manifest, *, seed: int = SEED,
                 tie_rows: tuple[int, int] | None = None) -> None:
        super().__init__(manifest)
        c = self.cfg
        self.D, self.H, self.KVH, self.HD = c.D_MODEL, c.N_HEADS, c.N_KV, c.HEAD_DIM
        self.w = a_weights(seed, tie_rows)

    @op("embed", cls="exact")
    def embed_lookup(self, token):
        return self.w["emb"][int(token)].copy()

    def embed(self, token):
        return self.embed_lookup(token)

    @op("sum_sq", cls="fp-basic", dtype="float32", order="sequential")
    def sum_sq(self, x):
        return np.add.accumulate(x * x, dtype=f32)[-1]

    @op("rsqrt", cls="fp-library", dtype="float32")
    def rsqrt(self, m):
        return f32(1.0) / np.sqrt(m)

    @op("exp", cls="fp-library", dtype="float32")
    def exp(self, x):
        return np.exp(x)

    @op("rmsnorm", cls="fp-library", dtype="float32")
    def rmsnorm(self, x, g):
        mean = self.sum_sq(x) / f32(self.D)
        return (x * self.rsqrt(mean + f32(self.cfg.RMS_EPS))) * g

    def _sym(self, name, x):
        absmax = np.max(np.abs(x))
        if absmax == 0:
            return self.codes(name, np.zeros_like(x)), f32(1.0)
        return self.codes(name, x * (f32(A_QMAX) / absmax)), absmax / f32(A_QMAX)

    @op("attn_in_quant", cls="quantiser", dtype="float32", quantiser="attn_in_quant")
    def attn_in_quant(self, x):
        return self._sym("attn_in_quant", x)

    @op("o_in_quant", cls="quantiser", dtype="float32", quantiser="o_in_quant")
    def o_in_quant(self, x):
        return self._sym("o_in_quant", x)

    @op("mlp_in_quant", cls="quantiser", dtype="float32", quantiser="mlp_in_quant")
    def mlp_in_quant(self, x):
        return self._sym("mlp_in_quant", x)

    @op("down_in_quant", cls="quantiser", dtype="float32", quantiser="down_in_quant")
    def down_in_quant(self, x):
        return self._sym("down_in_quant", x)

    @op("head_in_quant", cls="quantiser", dtype="float32", quantiser="head_in_quant")
    def head_in_quant(self, x):
        return self._sym("head_in_quant", x)

    @op("kv_quant", cls="quantiser", dtype="float32", quantiser="kv_quant")
    def kv_quant(self, k, v):
        both = np.stack([k, v]) * f32(2.0 ** A_KV_SHIFT)
        return self.codes("kv_quant", both).astype(np.int8)

    def _mat(self, name, codes, scale, layer):
        q, s = self.w["layers"][layer][name] if layer is not None else self.w[name]
        acc = q.astype(np.int64) @ codes.astype(np.int64)
        return acc.astype(f32) * (scale * s)

    _LIN = dict(cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
                scale_bits=A_SCALE_BITS)

    @op("q_proj", **_LIN)
    def q_proj(self, c, s, layer):
        return self._mat("q_proj", c, s, layer)

    @op("k_proj", **_LIN)
    def k_proj(self, c, s, layer):
        return self._mat("k_proj", c, s, layer)

    @op("v_proj", **_LIN)
    def v_proj(self, c, s, layer):
        return self._mat("v_proj", c, s, layer)

    @op("o_proj", **_LIN)
    def o_proj(self, c, s, layer):
        return self._mat("o_proj", c, s, layer)

    @op("gate_proj", **_LIN)
    def gate_proj(self, c, s, layer):
        return self._mat("gate_proj", c, s, layer)

    @op("up_proj", **_LIN)
    def up_proj(self, c, s, layer):
        return self._mat("up_proj", c, s, layer)

    @op("down_proj", **_LIN)
    def down_proj(self, c, s, layer):
        return self._mat("down_proj", c, s, layer)

    @op("lm_head", **_LIN)
    def lm_head(self, c, s):
        return self._mat("lm_head", c, s, None)

    @op("rope", cls="fp-basic", dtype="float32", formula="table cos/sin at pos")
    def rope(self, x, pos):
        cs, sn = self.w["cos"][pos], self.w["sin"][pos]
        even, odd = x[:, 0::2], x[:, 1::2]
        out = np.empty_like(x)
        out[:, 0::2] = even * cs - odd * sn
        out[:, 1::2] = even * sn + odd * cs
        return out

    @op("softmax", cls="fp-library", dtype="float32")
    def softmax(self, scores):
        e = self.exp(scores - np.max(scores))
        return e, np.add.accumulate(e, dtype=f32)[-1]

    @op("attention", cls="fp-library", dtype="float32",
        formula="f32(sum p v) * (1 / den)")
    def attention(self, q, hist):
        k = hist[:, 0].astype(f32) * f32(2.0 ** -A_KV_SHIFT)
        v = hist[:, 1].astype(f32) * f32(2.0 ** -A_KV_SHIFT)
        out = np.empty((self.H, self.HD), dtype=f32)
        scale = f32(1.0 / np.sqrt(self.HD))
        per = self.H // self.KVH
        for h in range(self.H):
            g = h // per
            sc = np.add.accumulate(k[:, g, :] * q[h][None, :], axis=1, dtype=f32)[:, -1]
            e, den = self.softmax(sc * scale)
            acc = np.add.accumulate(e[:, None] * v[:, g, :], axis=0, dtype=f32)[-1]
            out[h] = acc * (f32(1.0) / den)
        return out.reshape(-1)

    @op("silu_mul", cls="fp-library", dtype="float32")
    def silu_mul(self, g, u):
        return g * (f32(1.0) / (f32(1.0) + self.exp(-g))) * u

    @op("add", cls="fp-basic", dtype="float32")
    def add(self, a, b):
        return a + b

    def layer(self, ly, h_in, history, pos):
        W = self.w["layers"][ly]
        x = h_in.astype(f32)
        c, s = self.attn_in_quant(self.rmsnorm(x, W["attn_norm"]))
        q = self.rope(self.q_proj(c, s, ly).reshape(self.H, self.HD), pos)
        k = self.rope(self.k_proj(c, s, ly).reshape(self.KVH, self.HD), pos)
        v = self.v_proj(c, s, ly).reshape(self.KVH, self.HD)
        hist = self.append(history, self.kv_quant(k, v))
        c, s = self.o_in_quant(self.attention(q, hist))
        x2 = self.add(x, self.o_proj(c, s, ly))
        c, s = self.mlp_in_quant(self.rmsnorm(x2, W["mlp_norm"]))
        p = self.silu_mul(self.gate_proj(c, s, ly), self.up_proj(c, s, ly))
        c, s = self.down_in_quant(p)
        return self.add(x2, self.down_proj(c, s, ly))

    def head(self, h):
        c, s = self.head_in_quant(self.rmsnorm(h.astype(f32), self.w["final_norm"]))
        return self.lm_head(c, s)


# ======================================================================================
# toy-B / l1b: the kernel's arithmetic
# ======================================================================================

SV_MAX, KV_QMAX, Q_QMAX = 65535, 127, 127
SIGMA_LOG2 = -19          # sigma[l, j] = 2^-19 at toy-B; a configuration may set its own (P6)
KEY_CLIP = 4.0            # s_k: 4 times the channel's weight-row norm, over 127 (P6)
STRESS_EVERY, STRESS_NOISE = 32, 0.3   # toy-D's stress structure (P10)


def scale_format(s: np.ndarray, m_w: int = 16, e_bits: int = 8) -> tuple[np.ndarray, int]:
    """Group mantissas and the row exponent of one row's non-negative group scales ``s``
    (contract 3.1, C3, as corrected by PROPOSED P1): the **largest** ``e`` in the int8
    range with ``max_g rne(s_g 2^e) <= 2^m_w - 1``; ``m_g = rne(s_g 2^e)``."""
    s = np.asarray(s, dtype=np.float64)
    top = (1 << m_w) - 1
    lo, hi = -(1 << (e_bits - 1)), (1 << (e_bits - 1)) - 1
    smax = float(np.max(s)) if s.size else 0.0
    if smax == 0.0:
        return np.zeros(s.shape, dtype=np.uint16), 0
    e = int(math.floor(math.log2(top / smax)))
    while e < hi and np.rint(smax * 2.0 ** (e + 1)) <= top:
        e += 1
    while np.rint(smax * 2.0 ** e) > top:
        e -= 1
    e = max(lo, min(hi, e))
    return np.rint(s * 2.0 ** e).astype(np.uint16), e


def quant_block(w: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RTN 4-bit export of float rows ``w`` (the toy's export, model side): per group of
    ``group`` columns ``s = absmax / 7``, codes ``clamp(rne(w / s), -8, 7)``; then the
    hardware scale format. Returns int8 codes, uint16 mantissas, int8 exponents."""
    rows, cols = w.shape
    wg = w.reshape(rows, cols // group, group)
    s = np.max(np.abs(wg), axis=2) / 7.0
    safe = np.where(s == 0, 1.0, s)
    codes = np.clip(np.rint(wg / safe[:, :, None]), -8, 7).astype(np.int8).reshape(rows, cols)
    m = np.zeros(s.shape, dtype=np.uint16)
    e = np.zeros(rows, dtype=np.int8)
    for r in range(rows):
        m[r], e[r] = scale_format(s[r])
    return codes, m, e


def quant_row8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-bit per-row export (head, embedding): ``s = absmax / 127``, codes in [-127, 127],
    one mantissa and exponent per row."""
    s = np.max(np.abs(w), axis=1) / 127.0
    safe = np.where(s == 0, 1.0, s)
    codes = np.clip(np.rint(w / safe[:, None]), -127, 127).astype(np.int8)
    m = np.zeros(len(w), dtype=np.uint16)
    e = np.zeros(len(w), dtype=np.int8)
    for r in range(len(w)):
        mm, e[r] = scale_format(s[r:r + 1])
        m[r] = mm[0]
    return codes, m, e


def rope_freqs(cfg) -> list[float]:
    """The ``HEAD_DIM / 2`` rotary frequencies in float64: ``theta^(-2i / HEAD_DIM)``, then,
    where the configuration has ``ROPE_SCALE = (factor, low, high, old)``, Llama 3's
    scaling (A2, `dk-export` recipe.md 2.6 and D3; ExecuTorch ``apply_scaling``):
    wavelength ``2 pi / f`` below ``old / high`` kept, above ``old / low`` divided by
    ``factor``, between them ``(1 - sm) f / factor + sm f`` with ``sm = (old / wl - low) /
    (high - low)``."""
    hd = cfg.HEAD_DIM
    sc = cfg.p.get("ROPE_SCALE")
    if not sc:
        return [float(cfg.ROPE_THETA) ** (-2.0 * i / hd) for i in range(hd // 2)]
    # with scaling, the base frequencies in the export's form (dk-export scaled_freqs)
    # 1 / theta^(2i / hd), which differs from theta^(-2i / hd) in the last bit of some
    fr = [1.0 / float(cfg.ROPE_THETA) ** (2.0 * i / hd) for i in range(hd // 2)]
    factor, low, high, old = (float(v) for v in sc)
    out = []
    for f in fr:
        wl = 2 * math.pi / f
        if wl < old / high:
            out.append(f)
        elif wl > old / low:
            out.append(f / factor)
        else:
            sm = (old / wl - low) / (high - low)
            out.append((1 - sm) * f / factor + sm * f)
    return out


def rope_table(cfg) -> np.ndarray:
    """float32 ``[MAX_POS, HEAD_DIM]``: per position ``cos`` of the ``HEAD_DIM / 2``
    frequencies (:func:`rope_freqs`, scaling included), then ``sin`` (contract 3.4),
    computed in float64 with the C library and rounded once; an image, not computed on the
    card. At ``l1b`` byte-equal to `dk-export`'s table (model/test_dk_l1b_recipe.py)."""
    hd = cfg.HEAD_DIM
    theta = rope_freqs(cfg)
    out = np.empty((cfg.MAX_POS, hd), dtype=np.float32)
    for p in range(cfg.MAX_POS):
        a = [p * t for t in theta]
        out[p, : hd // 2] = [math.cos(x) for x in a]
        out[p, hd // 2:] = [math.sin(x) for x in a]
    return out


#: the attention-scale rules (contract P6 and 6.3, A3): "toy" is P6's, for the toys only;
#: "calibrated" is the attention unit's KIVI-style calibration, required at ``l1b``
SCALE_RULES = {"toy-A": ("toy",), "toy-B": ("toy",), "toy-D": ("toy",), "l1b": ("calibrated",)}


def make_tensors(cfg, seed: int = SEED) -> dict[str, np.ndarray]:
    """The toy's logical tensors (names of `hw/layout/dk.layout.toml`), seeded: float
    rows drawn N(0, 1/d_in), exported by :func:`quant_block` / :func:`quant_row8`; the
    attention scales by P6's toy rule. Refused at ``l1b`` (A3; `dk-export` F10)."""
    if "toy" not in SCALE_RULES.get(cfg.name, ()):
        raise ValueError(f"{cfg.name}: make_tensors is the toys' export (P6 is toy-only); "
                         "a model configuration takes calibrated tensors (contract 6.3)")
    rng = np.random.default_rng([seed, 0xD4C1])
    G, D, HD, KV, GQ = cfg.GROUP, cfg.D_MODEL, cfg.HEAD_DIM, cfg.N_KV, cfg.G_Q
    stress = bool(cfg.p.get("STRESS"))
    # STRESS (toy-D, PROPOSED P10): a shared direction u (+-1 per channel) in every
    # embedding row, and every 32nd row of qkv and gu equal to +-u / sqrt(d_in), the
    # sign alternating (codes all +-7, every group mantissa at its top), so that those
    # rows' integer sums add coherently (wide accumulators) and reach both clamp signs;
    # u is drawn from a separate stream
    u = np.sign(np.random.default_rng([seed, 0x57]).standard_normal(D)) if stress else None
    t: dict[str, np.ndarray] = {}
    gains = (1.0 + 0.1 * rng.standard_normal((2 * cfg.L + 1, D))).astype(f32)
    t["gain"] = gains

    def draw(rows: int, cols: int) -> np.ndarray:
        return rng.standard_normal((rows, cols)) / np.sqrt(cols)

    s_k = np.zeros((cfg.L, KV, HD), dtype=f32)
    for ly in range(cfg.L):
        wq, wk, wv = draw(cfg.N_HEADS * HD, D), draw(KV * HD, D), draw(KV * HD, D)
        rows = []
        for j in range(KV):                                     # C4: grouped per KV head
            rows += [wq[(GQ * j) * HD:(GQ * j + GQ) * HD], wk[j * HD:(j + 1) * HD],
                     wv[j * HD:(j + 1) * HD]]
        blocks = {"qkv": np.concatenate(rows), "o": draw(D, cfg.N_HEADS * HD)}
        wg, wu = draw(cfg.D_FF, D), draw(cfg.D_FF, D)
        gu = np.empty((2 * cfg.D_FF, D))
        gu[0::2], gu[1::2] = wg, wu                             # C5: interleaved
        blocks["gu"], blocks["down"] = gu, draw(D, cfg.D_FF)
        if cfg.p.get("HAD"):                    # A2: the export folds H / sqrt(D_FF) in
            blocks["down"] = blocks["down"] @ hadamard_matrix(cfg.D_FF)
        if stress:
            for name in ("qkv", "gu"):
                w = blocks[name]
                n = w[::STRESS_EVERY].shape[0]
                sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]  # alternate
                w[::STRESS_EVERY] = sign * u[None, :] / np.sqrt(w.shape[1])
        for name, w in blocks.items():
            t[f"w_{name}{ly}"], t[f"m_{name}{ly}"], t[f"e_{name}{ly}"] = quant_block(w, G)
        # static key scale per channel: 4 x the norm of the k row (times the norm gain),
        # the larger of a rotary pair, over 127 (P6)
        g = gains[2 * ly].astype(np.float64)
        for j in range(KV):
            nrm = np.linalg.norm(wk[j * HD:(j + 1) * HD] * g[None, :], axis=1)
            pair = np.maximum(nrm, np.roll(nrm, HD // 2))
            s_k[ly, j] = (KEY_CLIP * pair / KV_QMAX).astype(f32)
    t["s_k"] = s_k
    t["inv_s_k"] = F.recip(s_k)
    sig = np.full((cfg.L, KV), float(cfg.p.get("SIGMA_LOG2", SIGMA_LOG2)))
    for ly, j, e in cfg.p.get("SIGMA_LOG2_AT", ()):
        sig[ly, j] = e
    t["sigma"] = (2.0 ** sig).astype(f32)
    t["inv_sigma"] = F.recip(t["sigma"])
    codes, m, e = quant_row8(draw(cfg.VOCAB, D))
    t["w_head_hi"] = (codes.astype(np.int16) >> 4).astype(np.int8)        # C2
    t["w_head_lo"] = (codes.astype(np.int16) & 15).astype(np.uint8)
    t["m_head"], t["e_head"] = m, e
    emb = rng.standard_normal((cfg.VOCAB, D))
    if stress:
        emb = STRESS_NOISE * emb + u[None, :]
    t["emb"], t["m_emb"], t["e_emb"] = quant_row8(emb)
    t["rope"] = rope_table(cfg)
    t["sig_table"] = F.sigmoid_table().copy()
    return t


def hadamard_matrix(n: int) -> np.ndarray:
    """The orthonormal Sylvester (natural-order) Walsh-Hadamard matrix ``H_n / sqrt(n)``,
    float64 (the toys' export folds it into ``down``; it is symmetric)."""
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def had_inv(n: int) -> np.float32:
    """The normalisation of :func:`had`: ``f32(1) / (f32(2^(k // 2)) * s)`` with ``k = log2
    n`` and ``s = f32(sqrt 2)`` for odd ``k``, else 1 (ExecuTorch ``normalize_after_fht``;
    at ``n = 8192``: ``f32(1) / (f32(64) * f32(sqrt 2))``, `dk-export`'s ``HAD_INV``)."""
    k = n.bit_length() - 1
    if n <= 0 or 1 << k != n:
        raise ValueError(f"had: length {n} is not a power of two")
    den = f32(1 << (k // 2)) * (f32(math.sqrt(2.0)) if k % 2 else f32(1.0))
    return f32(f32(1.0) / den)


# .. the fixed-point Hadamard fused with the down projection's quantiser (HADQ) .........
# Bit for bit `dk-elem`'s hadfx work (commit 8f4d685) ``model/dk_hadq.py`` (``to_fixed``,
# ``butterflies``, ``fused_codes``, ``i2f_scaled``, the s_x of ``hadq_task``), static mode,
# full growth (``model/test_dk_hadq.py`` compares them when that file is at hand).


def hq_to_fixed(u: np.ndarray, f: int, w: int) -> tuple[np.ndarray, bool]:
    """Binary32 bits ``u`` (finite) to ``q = sat_W(rha(x 2^f))``: half away from zero on the
    magnitude, a subnormal is 0, two's complement of ``w`` bits saturating; and whether any
    element saturated."""
    u = np.asarray(u, dtype=np.uint64)
    e = ((u >> 23) & 0xFF).astype(np.int64)
    sig = np.where(e == 0, 0, (u & 0x7FFFFF) | (1 << 23)).astype(np.int64)
    k = e - 150 + f
    left = sig << np.clip(k, 0, 38)
    r = np.clip(-k, 1, 26)
    right = (sig + (np.int64(1) << (r - 1))) >> r
    mag = np.where(k >= 0, left, right)
    q = np.where((u >> 31) == 1, -mag, mag)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    return np.clip(q, lo, hi).astype(np.int64), bool(np.any((q < lo) | (q > hi)))


def hq_butterflies(q: np.ndarray) -> np.ndarray:
    """:func:`had`'s stage order on integers, exact (full growth): ``y = H q``."""
    x = np.asarray(q, dtype=np.int64)
    n = x.shape[-1]
    step = 1
    while step < n:
        y = x.reshape(n // (2 * step), 2, step)
        x = np.stack([y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]], axis=1).reshape(n)
        step *= 2
    return x


def hq_codes(y: np.ndarray, qmax: int, mq: int) -> tuple[np.ndarray, int, int]:
    """The fused quantiser on the integers ``y``: ``lo = min(y, 0)``, ``hi = max(y, 0)``,
    ``R = hi - lo``; ``R = 0``: values 0, ``z = 0``. Else ``K = bitlength(R) + mq``, ``M =
    floor(qmax 2^K / R + 1/2)``, ``z = clamp(rnd(-lo M), 0, qmax)``, ``v = rnd(y M)`` with
    ``rnd(t) = floor(t / 2^K + 1/2)``; the code is ``clamp(v + z, 0, qmax)``. Returns ``(v,
    z, R)``."""
    yi = np.asarray(y, dtype=np.int64)
    lo, hi = min(int(yi.min()), 0), max(int(yi.max()), 0)
    r = hi - lo
    if r == 0:
        return np.zeros(len(yi), dtype=np.int64), 0, 0
    k = r.bit_length() + mq
    m = ((qmax << (k + 1)) // r + 1) >> 1
    z = min(max((-lo * m + (1 << (k - 1))) >> k, 0), qmax)
    return (yi * m + (1 << (k - 1))) >> k, z, r


def hq_i2f_scaled(y: int, fq: int) -> int:
    """``y 2^-fq`` as binary32 bits: ``y`` rounded to 24 bits (nearest even), its exponent
    lowered by ``fq``; below 2^-126 the zero of its sign; above the range: non-finite."""
    if y == 0:
        return 0
    b = int(np.float32(np.float64(y)).view(np.uint32))
    e = ((b >> 23) & 0xFF) - fq
    if e < 1:
        return b & 0x80000000
    if e > 254:
        raise F.NonFinite("down_in_hadq: s_x overflows")
    return (b & 0x807FFFFF) | (e << 23)


def hq_scale_exp(absmax: float, w: int) -> int:
    """The static ``F`` of a layer: the largest integer with ``absmax 2^F <= 2^(w-1) - 1``
    (``2^-ceil(log2(absmax / (2^(w-1) - 1)))`` as a power of two), a signed byte."""
    top = (1 << (w - 1)) - 1
    if not absmax > 0:
        return 0
    f = -math.ceil(math.log2(absmax / top))
    while math.ldexp(absmax, f) > top:
        f -= 1
    while math.ldexp(absmax, f + 1) <= top:
        f += 1
    if not -128 <= f <= 127:
        raise ValueError(f"hq_scale_exp: F = {f} is not a signed byte")
    return f


HQ_CAL_SEED, HQ_CAL_TOKENS = 0x4AD9, 32


def hq_calibrate(manifest, tensors: dict) -> np.ndarray:
    """A toy's per-layer ``F`` (int8 [L]): the base emulator's float path (``had`` then
    ``down_in_quant``) over ``HQ_CAL_TOKENS`` seeded tokens, the largest ``|x|`` of the
    transform's input per layer, :func:`hq_scale_exp`. At ``l1b`` ``F`` comes with the
    tensors (calibrated on the train split, `dk-export`)."""
    cal = DkEmulator(manifest, tensors={**tensors, "hq_f": np.zeros(0, np.int8)})
    cal._hq_cal = [0.0] * cal.cfg.L
    rng = np.random.default_rng([HQ_CAL_SEED, cal.cfg.VOCAB])
    cal.prefill([int(t) for t in rng.integers(0, cal.cfg.VOCAB, HQ_CAL_TOKENS)])
    return np.array([hq_scale_exp(a, int(cal.cfg.HQ_W)) for a in cal._hq_cal], dtype=np.int8)


def had(x: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``had`` (A2; `dk-export` recipe.md D1, ``dk_l1b.had_f32``): the
    normalised Walsh-Hadamard transform of the last axis, length ``n`` a power of two.
    ``log2 n`` butterfly stages, ``step = 1, 2, 4, ..., n / 2`` in that order; in a stage,
    for every pair ``(i, i + step)`` with ``i mod 2 step < step``: ``(a, b) -> (a + b, a -
    b)``, each rounded to binary32 and flushed; then every element times
    :func:`had_inv` ``(n)``, rounded and flushed."""
    x = np.asarray(x, dtype=f32)
    n = x.shape[-1]
    inv = had_inv(n)
    lead = x.shape[:-1]
    step = 1
    while step < n:
        y = x.reshape(*lead, n // (2 * step), 2, step)
        a, b = y[..., 0, :], y[..., 1, :]
        x = np.stack([F.ftz(a + b), F.ftz(a - b)], axis=-2).reshape(*lead, n)
        step *= 2
    return F.ftz(x * inv)


def shapes(cfg) -> dict[str, tuple[int, ...]]:
    """Every logical tensor's shape at ``cfg`` (no weights needed: the l1b check)."""
    D, HD, KV, L = cfg.D_MODEL, cfg.HEAD_DIM, cfg.N_KV, cfg.L
    out: dict[str, tuple[int, ...]] = {"gain": (2 * L + 1, D), "s_k": (L, KV, HD),
                                       "inv_s_k": (L, KV, HD), "sigma": (L, KV),
                                       "inv_sigma": (L, KV)}
    for ly in range(L):
        for name, rows, d_in, _ in cfg.matrices():
            out[f"w_{name}{ly}"] = (rows, d_in)
            out[f"m_{name}{ly}"] = (rows, d_in // cfg.GROUP)
            out[f"e_{name}{ly}"] = (rows,)
    out.update(w_head_hi=(cfg.VOCAB, D), w_head_lo=(cfg.VOCAB, D), m_head=(cfg.VOCAB,),
               e_head=(cfg.VOCAB,), emb=(cfg.VOCAB, D), m_emb=(cfg.VOCAB,),
               e_emb=(cfg.VOCAB,), rope=(cfg.MAX_POS, HD), sig_table=(F.SIG_N + 1,))
    return out


# .. the kernel's ops as pure functions (contract 1.3 and PROPOSED P9 test these) ......


def act_quant(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.int64, np.float32,
                                                  np.float32]:
    """Contract 6.1 ``act_quant`` up to the rounding: ``(v, z, s, inv)`` with ``v = x * inv``
    (float32, in code units before the zero point), the zero point ``z`` and the scale
    ``s``; ``codes = clamp(rne(v) + z, 0, 2^b - 1)``. All-zero range: ``v = 0``, ``z = 0``,
    ``s = 0`` (C17)."""
    qmax = (1 << bits) - 1
    lo = min(np.min(x), x.dtype.type(0))
    hi = max(np.max(x), x.dtype.type(0))
    rg = F.ftz(hi - lo)
    if rg == 0:
        return np.zeros_like(x), np.int64(0), f32(0), f32(0)
    inv = F.ftz(f32(qmax) * F.recip(rg))
    z = np.int64(min(max(int(F.rne(F.ftz(-lo * inv))), 0), qmax))
    v = F.ftz(x * inv)
    s = F.ftz(rg * f32(1.0 / qmax))
    return v, z, s, inv


def lin_acc(w: np.ndarray, m: np.ndarray, xd: np.ndarray, group: int) -> np.ndarray:
    """Contract 3.3 / 6.1 ``lin``: ``acc[r] = sum_g m[r, g] sum_{c in g} w[r, c] xd[c]``,
    exact (int64); ``xd = code - z``."""
    wm = w.astype(np.int64) * np.repeat(m.astype(np.int64), group, axis=1)
    return wm @ xd.astype(np.int64)


def row_scale(acc: np.ndarray, s_x: np.float32, e: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``row_scale``: ``t = ldexp(s_x, -e[r])`` (flushed; an overflow to
    infinity is status 3), ``y = f32(acc) * t``."""
    with np.errstate(over="ignore"):
        t = np.ldexp(np.full(len(e), s_x, dtype=f32), -np.asarray(e, dtype=np.int32))
    t = F.ftz(t)
    return F.ftz(F.i2f(acc) * t)


def sum_sq(x: np.ndarray, lanes: int = 16) -> np.float32:
    """Contract 6.1 ``sum_sq`` (as revised in R1b): ``p[i] = sum_{c = i mod 16} x[c]^2``,
    each sequential in ``c``; then ``S = T(p0..p7) + T(p8..p15)`` with ``T(a..h) =
    ((a + b) + (c + d)) + ((e + f) + (g + h))``: a pairwise tree in index order."""
    dt = x.dtype.type
    p = np.zeros(lanes, dtype=x.dtype)
    for k in range(len(x) // lanes):
        seg = x[k * lanes:(k + 1) * lanes]
        p = F.ftz(p + F.ftz(seg * seg))
    while len(p) > 1:
        p = F.ftz(p[0::2] + p[1::2])
    return dt(p[0])


def rope_apply(x: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``rope`` on the last axis of ``x`` (length ``HD``) with one table row
    ``[cos[0..HD/2), sin[0..HD/2)]``: pairs ``(c, c + HD/2)``;
    ``lo' = (lo * cos) - (hi * sin)``, ``hi' = (lo * sin) + (hi * cos)``."""
    h = x.shape[-1] // 2
    cs, sn = row[:h].astype(x.dtype), row[h:].astype(x.dtype)
    lo, hi = x[..., :h], x[..., h:]
    out = np.empty_like(x)
    out[..., :h] = F.ftz(F.ftz(lo * cs) - F.ftz(hi * sn))
    out[..., h:] = F.ftz(F.ftz(lo * sn) + F.ftz(hi * cs))
    return out


def sym_quant(x: np.ndarray, qmax: int = 127) -> tuple[np.ndarray, np.float32]:
    """The symmetric per-vector quantiser shared by ``q_quant`` (per frame, after the
    ``s_k`` fold) and ``v_quant`` (per token, **no** ``s_k`` step): ``a = max |x|``;
    ``a = 0``: values 0, scale 1; else ``v = x * (f32(127) * recip(a))``, scale
    ``a * f32(1/127)``. Returns the values in code units (before ``rne``) and the scale."""
    a = np.max(np.abs(x))
    if a == 0:
        return np.zeros_like(x), f32(1.0)
    kq = F.ftz(f32(qmax) * F.recip(a))
    return F.ftz(x * kq), F.ftz(a * f32(1.0 / qmax))


def v_quant(v: np.ndarray, inv_sigma: np.float32) -> tuple[np.ndarray, float]:
    """``v_quant`` and ``sv_quant`` of one token of one KV head: the code values
    (before ``rne``) and the ``sv`` value ``s_v * inv_sigma`` (before ``rne`` and its
    clamp to [1, 65535])."""
    val, s_v = sym_quant(v)
    return val, float(F.ftz(s_v * inv_sigma))


def q_quant(q: np.ndarray, s_k: np.ndarray, kappa_c: np.float32
            ) -> tuple[np.ndarray, np.float32]:
    """``q_quant`` of one frame ``q [G, HD]``: ``q' = q * s_k`` per channel, then
    :func:`sym_quant` over the frame; ``kappa = s_q * kappa_c``. Values before ``rne``."""
    qp = F.ftz(q * s_k[None, :])
    val, s_q = sym_quant(qp)
    return val, F.ftz(s_q * kappa_c)


def attend_dense(qc: np.ndarray, kappa: np.float32, words: np.ndarray, hd: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """PROPOSED P5, one frame: ``qc [G, HD]`` int8 codes, ``kappa`` f32, the history
    ``words [n, 1 + 2 HD]`` (``[sv, k, v]``). Returns ``acc [G, HD]``, ``den [G]``
    (int64)."""
    kq, kf = F.kappa_fixed(kappa)
    sv = words[:, 0].astype(np.int64)
    kc = words[:, 1:1 + hd].astype(np.int64)
    vc = words[:, 1 + hd:1 + 2 * hd].astype(np.int64)
    x = (np.asarray(qc, dtype=np.int64) @ kc.T) * kq                    # (G, n)
    w = F.exp2_weights(x.max(axis=1, keepdims=True) - x, kf)
    return (w * sv[None, :]) @ vc, w.sum(axis=1)


def attn_norm(acc: np.ndarray, den: np.ndarray, sigma: np.float32) -> np.ndarray:
    """Contract 6.1 ``attn_norm``: ``t = f32(sigma) * recip(f32(den))``,
    ``o = f32(acc) * t``."""
    t = F.ftz(f32(sigma) * F.recip(F.i2f(den)))
    return F.ftz(F.i2f(acc) * t[..., None])


def swiglu(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``swiglu``: ``sg = sigmoid(g)``, ``a = g * sg``, ``out = a * u``."""
    sg = F.sigmoid(g)
    return F.ftz(F.ftz(g * sg.astype(g.dtype)) * u)


def argmax_c30(logits: np.ndarray) -> int:
    """C30: argmax by the monotonic integer key of the float32 bits; the lower id wins on
    equal keys; NaN refused."""
    x = np.asarray(logits, dtype=np.float32)
    if np.any(np.isnan(x)):
        raise F.NonFinite("argmax of NaN (status 3)")
    u = x.view(np.uint32).astype(np.int64)
    key = np.where(u >> 31, 0xFFFFFFFF - u, u | 0x80000000)
    return int(np.argmax(key))


class DkEmulator(_DkBase):
    """dk_emu at ``toy-B`` and ``toy-D`` (and ``l1b``, shape-checked only): the kernel's
    arithmetic (module docstring; contract 6.1 and PROPOSED). A non-finite float result of
    any op raises :class:`dk_fp.NonFinite` naming the op and layer (status 3)."""

    CONFIG_KEYS = ("toy-B", "toy-D", "l1b")

    def __init__(self, manifest, *, seed: int = SEED, tensors: dict | None = None,
                 scale_rule: str | None = None) -> None:
        """``scale_rule`` names the rule that made the attention scales (``s_k``,
        ``inv_s_k``, ``sigma``, ``inv_sigma``) of ``tensors``: ``"toy"`` (P6, the default
        for the toys' own export) or ``"calibrated"`` (contract 6.3, required at ``l1b``).
        A3: at ``l1b`` tensors without ``scale_rule="calibrated"`` are refused, so P6's toy
        rule cannot run at 1B unnoticed (`dk-export` a framework limitation noted by the study); the four
        scale tensors must be present and each ``inv`` the ``recip`` of its scale."""
        super().__init__(manifest)
        c = self.cfg
        self.D, self.HD, self.KV, self.GQ = c.D_MODEL, c.HEAD_DIM, c.N_KV, c.G_Q
        self.qmax = (1 << self.bits) - 1
        for q in ("attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant",
                  "head_in_quant"):
            if manifest.quantisers[q].qmax != self.qmax:
                raise ValueError(f"manifest {manifest.name}: {q} qmax "
                                 f"{manifest.quantisers[q].qmax}, the mode needs {self.qmax}")
        self.kappa_c = f32(math.log2(math.e) / math.sqrt(self.HD))
        self.t = None
        if c.name == "l1b" and tensors is None:
            return                     # shapes only; A2: weights when given (dk-export F3)
        rule = scale_rule if scale_rule is not None else "toy"
        if rule not in SCALE_RULES[c.name]:
            raise ValueError(f"{c.name}: attention scales by rule {rule!r} refused; this "
                             f"configuration takes {SCALE_RULES[c.name]} (contract P6, 6.3)"
                             + (": pass scale_rule='calibrated' with the calibrated "
                                "tensors" if c.name == "l1b" else ""))
        if tensors is not None:
            for sc, inv in (("s_k", "inv_s_k"), ("sigma", "inv_sigma")):
                if sc not in tensors or inv not in tensors:
                    raise KeyError(f"{c.name}: tensors lack the attention scale {sc} or {inv}")
                if not np.array_equal(np.asarray(tensors[inv], dtype=f32).view(np.uint32),
                                      F.recip(np.asarray(tensors[sc], dtype=f32)).view(np.uint32)):
                    raise ValueError(f"{c.name}: {inv} is not recip({sc}) bit for bit")
        self.t = tensors if tensors is not None else make_tensors(c, seed)
        self.wm: dict[str, np.ndarray] = {}
        for ly in range(c.L):
            for name, *_ in c.matrices():
                w, m = self.t[f"w_{name}{ly}"], self.t[f"m_{name}{ly}"]
                self.wm[f"{name}{ly}"] = (w.astype(np.int64) *
                                          np.repeat(m.astype(np.int64), c.GROUP, axis=1))
        self.w_head = (16 * self.t["w_head_hi"].astype(np.int64)
                       + self.t["w_head_lo"].astype(np.int64))
        self._hq_cal = None
        if c.p.get("HAD") and c.p.get("HADQ") and "hq_f" not in self.t:
            if c.name == "l1b":
                raise KeyError("l1b: the tensors lack hq_f, the calibrated per-layer F of "
                               "down_in_hadq (dk-export's calibration)")
            self.t = {**self.t, "hq_f": hq_calibrate(manifest, self.t)}

    def _call_op(self, decl, fn, args, kw):
        try:
            return super()._call_op(decl, fn, args, kw)
        except F.NonFinite as exc:
            if str(exc).startswith("status 3 at op"):
                raise
            raise F.NonFinite(f"status 3 at op {decl.name} (layer {self._layer}): "
                              f"{exc}") from None

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return shapes(self.cfg)

    def _need(self) -> None:
        if self.t is None:
            raise NotImplementedError(f"{self.cfg.name}: no weights bound (pass "
                                      "tensors=, the export of dk-export)")

    def pick(self, logits):
        return self.argmax(logits)

    # .. ops ...........................................................................

    @op("embed", cls="exact", formula="t = ldexp(f32(m), -e); h = f32(code) * t")
    def embed_row(self, token):
        self._need()
        tok = int(token)
        t = F.ftz(np.ldexp(f32(self.t["m_emb"][tok]), -int(self.t["e_emb"][tok])))
        return F.ftz(self.t["emb"][tok].astype(f32) * f32(t))

    def embed(self, token):
        return self.embed_row(token)

    @op("sum_sq", cls="fp-basic", dtype="float32", order="16 strided partials, then tree")
    def sum_sq(self, x):
        return sum_sq(x)

    @op("rsqrt", cls="exact", dtype="float32", formula="nearest binary32 to 1/sqrt(x)")
    def rsqrt(self, x):
        return F.rsqrt(x)

    @op("rmsnorm", cls="fp-basic", dtype="float32",
        formula="ms = sum_sq * f32(1/D); r = rsqrt(ms + f32(eps)); y = (x * r) * g")
    def rmsnorm(self, x, g):
        ms = F.ftz(self.sum_sq(x) * x.dtype.type(1.0 / self.D))
        r = self.rsqrt(F.ftz(ms + f32(self.cfg.RMS_EPS)))
        return F.ftz(F.ftz(x * x.dtype.type(r)) * g)

    def _act(self, name, x):
        """The asymmetric codes ``clamp(rne(x * inv) + z, 0, 2^b - 1)`` (R1c: the manifest
        declares ``qmin = 0``, ``qmax`` and the zero point as a probe). The value passed is
        ``x * inv``, before the zero point: rounding ``x * inv + z`` instead differs from
        ``rne(x * inv) + z`` at an exact half when ``z`` is odd (the kernel study's question log, F4). Returns the
        codes, ``z`` and the scale; the lanes take ``code - z``."""
        v, z, s, _ = act_quant(x, self.bits)
        return self.codes(name, np.asarray(v, dtype=np.float64), zero_point=int(z)), int(z), s

    _Q = dict(cls="quantiser", dtype="float32")

    @op("attn_in_quant", quantiser="attn_in_quant", **_Q)
    def attn_in_quant(self, x):
        return self._act("attn_in_quant", x)

    @op("o_in_quant", quantiser="o_in_quant", **_Q)
    def o_in_quant(self, x):
        return self._act("o_in_quant", x)

    @op("mlp_in_quant", quantiser="mlp_in_quant", **_Q)
    def mlp_in_quant(self, x):
        return self._act("mlp_in_quant", x)

    @op("down_in_quant", quantiser="down_in_quant", **_Q)
    def down_in_quant(self, x):
        return self._act("down_in_quant", x)

    @op("head_in_quant", quantiser="head_in_quant", **_Q)
    def head_in_quant(self, x):
        return self._act("head_in_quant", x)

    def _proj(self, key, c, z, s, e):
        acc = self.wm[key] @ (c.astype(np.int64) - z)
        return row_scale(acc, s, e)

    _LIN = dict(cls="fp-basic", dtype="float32", acc_bits=48, linear=True, scale_bits=16)

    @op("qkv_proj", **_LIN)
    def qkv_proj(self, c, z, s, layer):
        return self._proj(f"qkv{layer}", c, z, s, self.t[f"e_qkv{layer}"])

    @op("o_proj", **_LIN)
    def o_proj(self, c, z, s, layer):
        return self._proj(f"o{layer}", c, z, s, self.t[f"e_o{layer}"])

    @op("gu_proj", **_LIN)
    def gu_proj(self, c, z, s, layer):
        return self._proj(f"gu{layer}", c, z, s, self.t[f"e_gu{layer}"])

    @op("down_proj", **_LIN)
    def down_proj(self, c, z, s, layer):
        return self._proj(f"down{layer}", c, z, s, self.t[f"e_down{layer}"])

    @op("lm_head", **_LIN)
    def lm_head(self, c, z, s):
        acc = self.t["m_head"].astype(np.int64) * (self.w_head @ (c.astype(np.int64) - z))
        return row_scale(acc, s, self.t["e_head"])

    @op("rope", cls="fp-basic", dtype="float32",
        formula="lo' = lo*cos - hi*sin; hi' = lo*sin + hi*cos (pairs c, c + HD/2)")
    def rope(self, x, pos):
        return rope_apply(x, self.t["rope"][int(pos)])

    @op("k_quant", cls="quantiser", dtype="float32", quantiser="k_quant",
        formula="kc = clamp(rne(k * inv_s_k), -127, 127)")
    def k_quant(self, k, layer):
        kval = F.ftz(k * self.t["inv_s_k"][layer])
        return self.codes("k_quant", kval.astype(np.float64)).astype(np.int8)

    @op("v_quant", cls="quantiser", dtype="float32", quantiser="v_quant",
        formula="a = max|v|; vc = clamp(rne(v * (127 * recip(a))), -127, 127); "
                "s_v = a * f32(1/127) (no s_k step)")
    def v_quant(self, v, layer):
        vval = np.zeros_like(v)
        svval = np.zeros(self.KV, dtype=np.float64)
        for j in range(self.KV):
            vval[j], svval[j] = v_quant(v[j], self.t["inv_sigma"][layer, j])
        return self.codes("v_quant", vval.astype(np.float64)).astype(np.int8), svval

    @op("sv_quant", cls="quantiser", dtype="float32", quantiser="sv_quant",
        formula="sv = clamp(rne(s_v * inv_sigma), 1, 65535)")
    def sv_quant(self, svval):
        return self.codes("sv_quant", np.asarray(svval, dtype=np.float64)).astype(np.uint16)

    @op("q_quant", cls="quantiser", dtype="float32", quantiser="q_quant",
        formula="q' = q * s_k; a = max|q'| per frame; qc = rne(q' * (127 * recip(a))); "
                "s_q = a * f32(1/127); kappa = s_q * f32(log2(e)/sqrt(HD))")
    def q_quant(self, q, layer):
        val = np.zeros_like(q)
        kappa = np.zeros(self.KV, dtype=f32)
        for j in range(self.KV):
            val[j], kappa[j] = q_quant(q[j], self.t["s_k"][layer, j], self.kappa_c)
        return self.codes("q_quant", val.astype(np.float64)), kappa

    @op("attend", cls="exact", acc_bits=64,
        formula="PROPOSED P5 (dense, not the attention unit's): x = (qc . kc) * kappa_q; "
                "w = EXP2-table(max x - x); den = sum w; acc = sum w * sv * vc")
    def attend(self, qc, kappa, hist):
        acc = np.zeros((self.KV, self.GQ, self.HD), dtype=np.int64)
        den = np.zeros((self.KV, self.GQ), dtype=np.int64)
        for j in range(self.KV):
            words = np.concatenate([hist["sv_new"][:, j, None].astype(np.int64),
                                    hist["k_new"][:, j].astype(np.int64),
                                    hist["v_new"][:, j].astype(np.int64)], axis=1)
            acc[j], den[j] = attend_dense(qc[j], kappa[j], words, self.HD)
        return acc, den

    @op("attn_norm", cls="fp-basic", dtype="float32",
        formula="t = f32(sigma) * recip(f32(den)); o = f32(acc) * t")
    def attn_norm(self, acc, den, layer):
        out = np.zeros(acc.shape, dtype=f32)
        for j in range(self.KV):
            out[j] = attn_norm(acc[j], den[j], self.t["sigma"][layer, j])
        return out.reshape(-1)

    @op("swiglu", cls="fp-basic", dtype="float32",
        formula="sg = sigmoid(g); a = g * sg; out = a * u")
    def swiglu(self, g, u):
        return swiglu(g, u)

    @op("had", cls="fp-basic", dtype="float32",
        order="butterfly stages step 1, 2, .., n/2; (a + b, a - b) each rounded",
        formula="WHT of length D_FF, then * f32(1) / (f32(2^(k//2)) * f32(sqrt 2 if k odd))")
    def had(self, x):
        return had(x)

    @op("down_in_hadq", cls="exact", quantiser="down_in_quant",
        formula="q = sat_W(rha(x 2^F[layer])); y = H q (integers, full growth); "
                "codes = clamp(rnd(y M / 2^K) + z); s = (f32(R) 2^-F) had_inv(n) f32(1/255)")
    def down_in_hadq(self, x, layer):
        """HADQ: the transform in fixed point fused with ``down_in_quant`` (contract 6.1
        ``down_in_hadq``; `dk-elem` d_hadq). Returns the codes, ``z`` and ``s`` as
        :meth:`down_in_quant` does; the values given to the quantiser are the integers
        ``rnd(y M)``, so its rounding rule changes nothing."""
        c = self.cfg
        u = np.asarray(x, dtype=f32).view(np.uint32).astype(np.uint64)
        if np.any(((u >> 23) & 0xFF) == 255):
            raise F.NonFinite("down_in_hadq: a non-finite input")
        fq = int(self.t["hq_f"][layer])
        q, _ = hq_to_fixed(u, fq, int(c.HQ_W))
        v, z, r = hq_codes(hq_butterflies(q), (1 << self.bits) - 1, int(c.HQ_MQ))
        if r == 0:
            return self.codes("down_in_quant", np.zeros(len(v)), zero_point=0), 0, f32(0.0)
        t = np.uint32(hq_i2f_scaled(r, fq)).view(f32)
        rg = F.ftz(t * had_inv(len(v)))
        s = F.ftz(rg * f32(1.0 / ((1 << self.bits) - 1)))
        return self.codes("down_in_quant", v.astype(np.float64), zero_point=int(z)), int(z), s

    @op("add", cls="fp-basic", dtype="float32")
    def add(self, a, b):
        return F.ftz(a + b)

    @op("argmax", cls="exact", formula="C30: monotonic key of the f32 bits, lower id")
    def argmax(self, logits):
        return argmax_c30(logits)

    # .. the protocol .................................................................

    def layer(self, ly, h_in, history, pos):
        self._need()
        HD, KV, GQ = self.HD, self.KV, self.GQ
        gain = self.t["gain"]
        x = np.asarray(h_in, dtype=f32)
        c, z, s = self.attn_in_quant(self.rmsnorm(x, gain[2 * ly]))
        y = self.qkv_proj(c, z, s, ly).reshape(KV, GQ + 2, HD)
        qk = self.rope(y[:, :GQ + 1], pos)
        q, k, v = qk[:, :GQ], qk[:, GQ], y[:, GQ + 1]
        kc = self.k_quant(k, ly)
        vc, svval = self.v_quant(v, ly)
        sv = self.sv_quant(svval)
        hist = self.append_dict(history, {"k_new": kc, "v_new": vc, "sv_new": sv})
        qc, kappa = self.q_quant(q, ly)
        acc, den = self.attend(qc, kappa, hist)
        c, z, s = self.o_in_quant(self.attn_norm(acc, den, ly))
        x2 = self.add(x, self.o_proj(c, z, s, ly))
        c, z, s = self.mlp_in_quant(self.rmsnorm(x2, gain[2 * ly + 1]))
        gu = self.gu_proj(c, z, s, ly)
        a = self.swiglu(gu[0::2], gu[1::2])
        if self.cfg.p.get("HAD") and self.cfg.p.get("HADQ") and self._hq_cal is None:
            c, z, s = self.down_in_hadq(a, ly)            # HADQ: fixed point, fused
        else:
            if self._hq_cal is not None:                  # calibrating F: the input's absmax
                self._hq_cal[ly] = max(self._hq_cal[ly], float(np.abs(a).max()))
            if self.cfg.p.get("HAD"):
                a = self.had(a)                           # A2: the online Hadamard
            c, z, s = self.down_in_quant(a)
        return self.add(x2, self.down_proj(c, z, s, ly))

    def head(self, h):
        self._need()
        x = self.rmsnorm(np.asarray(h, dtype=f32), self.t["gain"][2 * self.cfg.L])
        c, z, s = self.head_in_quant(x)
        return self.lm_head(c, z, s)


class DkEmulatorUnit(DkEmulator):
    """``DkEmulator`` with the attention unit's arithmetic in place of P5: ``attend`` is the
    unit's golden ``spa_frame.attend_frame`` on the K/V image the kernel's packer and
    appender write, with the descriptor the packer writes (``dk_pack.kv_desc``: every token
    in the raw tail, no pages, no sink, dense; the port tag cleared, as ``kv_mem`` sees the
    address) and the step's ``n_tail``, ``kappa_q``, ``kf`` and ``g = G_Q``. Everything else
    is ``DkEmulator``'s. The reference for a kernel with the real attention unit (contract
    6.2, 6.3); ``HEAD_DIM`` 64 only (the unit's ``D``).

    **Its domain** (a review): it is faithful for dense attention over a tail-only
    image; sparse mode is the identical computation on any image this kernel produces
    (raw tail only). Each frame is checked against the unit's refusal domain
    (`dk-attn` ``frame_check``: ``g`` 1 to ``G_MAX`` = 4, one to four tiers, ``kf >=
    KF_MIN = -2``, u16 fields, every read inside the image): a frame outside it raises
    :class:`UnitRefusal` (the unit would answer ``den = 0``, status 6). Needs the injector's
    studies (``agentsparse.bridge.injector``), imported on first use.

    **Sparse calls** (the kernel study's question log, N10; ``sparse = {"n_prompt": N, "tiers": ..., "capacity":
    C}``, or the class attribute ``SPARSE``): a row of a prompt position (history of at
    most ``N`` tokens) is the dense row above (the host's prefill); a decode row reads the
    call's prompt image, ``dk_pack.kv_image`` of the first ``N`` tokens (positional pages
    behind the sink, the boundary ``dk_pack.sparse_boundary(N)``), kept per (layer, KV head)
    with the decode tokens appended to its tail by the kernel's appender
    (``dk_kv.append_bursts``), with the template ``dk_pack.kv_desc_paged`` (the call's
    tiers, C28) and the step's ``n_tail``, ``kappa_q``, ``kf``. Its domain adds the page
    regions and ``n_cand <= N_CAND_MAX`` for a ranked frame; an append outside the image
    (capacity ``C`` tokens) raises ``ValueError`` (``kv_app``'s status 5)."""

    CONFIG_KEYS = ("toy-D", "l1b")
    G_MAX, KF_MIN = 4, -2
    N_CAND_MAX = 4096
    SPARSE: dict | None = None

    def __init__(self, manifest, *, sparse: dict | None = None, **kw: Any) -> None:
        super().__init__(manifest, **kw)
        sp = sparse if sparse is not None else self.SPARSE
        self.sparse = None
        if sp is not None:
            import dk_pack

            n = int(sp["n_prompt"])
            b = int(sp["boundary"]) if sp.get("boundary") is not None \
                else dk_pack.sparse_boundary(n)
            if b % dk_pack.SEGMENT or not dk_pack.SEGMENT <= b <= n:
                raise ValueError(f"boundary {b}: a multiple of {dk_pack.SEGMENT} in "
                                 f"{dk_pack.SEGMENT} .. n_prompt ({n})")
            self.sparse = {"n_prompt": n, "boundary": b,
                           "tiers": dk_pack.check_tiers(sp["tiers"]),
                           "capacity": int(sp.get("capacity", n + 64))}
        self._img: dict = {}
        self._pos: int | None = None
        self._prefilling = False

    def prefill(self, tokens):
        self._prefilling = True
        try:
            return super().prefill(tokens)
        finally:
            self._prefilling = False

    def layer(self, ly, h_in, history, pos):
        self._pos = int(pos)
        try:
            return super().layer(ly, h_in, history, pos)
        finally:
            self._pos = None

    def check_call(self, run_dir) -> dict:
        """The guard of the kernel study's question log, F24: the sparse call a run directory declares (its
        ``call.json``, or ``../host/call.json`` beside it, as ``dk_make_runs.py
        toyd-sparse`` writes them, and its prompt state's ``position``) must be this
        emulator's call; a mismatch raises ``ValueError`` (checked against another call, the
        run's decode rows would be read with the wrong boundary, silently). Returns the
        call."""
        import json
        from pathlib import Path

        from agentsparse.bridge.system import rundir

        if self.sparse is None:
            raise ValueError("not a sparse call")
        d = Path(run_dir)
        f = next((x for x in (d / "call.json", d.parent / "host" / "call.json")
                  if x.exists()), None)
        if f is None:
            raise ValueError(f"{d}: no call.json (the sparse call is not declared)")
        call = json.loads(f.read_text())
        meta = json.loads((d / "run.json").read_text())
        ps = meta.get("prompt_state", {})
        pf = d / (ps.get("file", "prompt_state.npz") if isinstance(ps, dict) else ps)
        pos = int(rundir.read_prompt_state(pf)["position"]) if pf.exists() else None
        sp = self.sparse
        want = {"n_prompt": sp["n_prompt"], "boundary": sp["boundary"],
                "tiers": [list(t) for t in sp["tiers"]], "capacity": sp["capacity"]}
        got = {k: ([list(t) for t in call[k]] if k == "tiers" else call.get(k))
               for k in want}
        bad = [k for k in want if got[k] != want[k]]
        if pos is not None and pos != sp["n_prompt"]:
            bad.append(f"prompt state position {pos}")
        if bad:
            raise ValueError(f"{d}: the run's sparse call differs from the emulator's in "
                             f"{', '.join(bad)} (run {got}, emulator {want})")
        return call

    @op("attend", cls="exact", acc_bits=64,
        formula="the attention unit's spa_frame.attend_frame on the packed K/V image, "
                "descriptor dk_pack.kv_desc")
    def attend(self, qc, kappa, hist):
        import dk_pack

        if self.sparse is not None:
            n_p = self.sparse["n_prompt"]
            pos = self._pos if self._pos is not None else len(hist["k_new"]) - 1
            if pos >= n_p:
                return self._attend_paged(qc, kappa, hist)
            if not self._prefilling and self._pos is not None:
                raise ValueError(f"a decode row at position {pos}, inside this sparse "
                                 f"call's prompt of {n_p} tokens: the run's prompt is "
                                 "shorter than the call's (the kernel study's question log, F24)")
        sf = _unit_frame()
        acc = np.zeros((self.KV, self.GQ, self.HD), dtype=np.int64)
        den = np.zeros((self.KV, self.GQ), dtype=np.int64)
        prm = sf.FrameParams(t=self.cfg.T, d=self.HD)
        n = len(hist["k_new"])
        ly = self._layer or 0          # the layer of the call (0 outside one)
        for j in range(self.KV):
            words = np.concatenate([hist["sv_new"][:, j, None].astype(np.int64),
                                    hist["k_new"][:, j].astype(np.int64),
                                    hist["v_new"][:, j].astype(np.int64)], axis=1)
            stride = dk_pack.kv_img_stride(self.cfg, n)
            image = bytearray((ly + 1) * stride)
            tail = dk_kv_pack_tail(words, self.cfg.T, self.HD, n)
            image[ly * stride:ly * stride + len(tail)] = tail
            tpl = bytearray(dk_pack.kv_desc(self.cfg, ly, j, n - 1, stride))
            kq, kf = F.kappa_fixed(kappa[j])
            import struct

            struct.pack_into("<HbB", tpl, 30, kq, kf, self.GQ)
            desc = _desc_of(sf, bytes(tpl), mask=(1 << 28) - 1)
            self._domain(desc, len(image), prm)
            r = sf.attend_frame(desc, np.asarray(qc[j], dtype=np.int64), bytes(image), prm)
            acc[j], den[j] = r.acc, r.den
        return acc, den

    def _attend_paged(self, qc, kappa, hist):
        """A decode row of a sparse call (class docstring)."""
        import struct

        import dk_kv
        import dk_pack

        sf = _unit_frame()
        sp, cfg = self.sparse, self.cfg
        acc = np.zeros((self.KV, self.GQ, self.HD), dtype=np.int64)
        den = np.zeros((self.KV, self.GQ), dtype=np.int64)
        prm = sf.FrameParams(t=cfg.T, d=self.HD)
        n, N = len(hist["k_new"]), sp["n_prompt"]
        ly = self._layer or 0
        for j in range(self.KV):
            words = np.concatenate([hist["sv_new"][:, j, None].astype(np.int64),
                                    hist["k_new"][:, j].astype(np.int64),
                                    hist["v_new"][:, j].astype(np.int64)], axis=1)
            st = self._image(ly, j, words[:N])
            buf, stride, img = st["buf"], st["stride"], st["img"]
            done = st["appended"]
            if len(done) > n - N or not np.array_equal(done, words[N:N + len(done)]):
                buf[:] = st["prompt"]                 # another history: from the prompt
                done = words[N:N]
            tb = ly * stride + img.tail_base
            for i in range(len(done), n - N):
                t = N + i - img.boundary              # the token's tail index
                if not dk_kv.token_fits(tb, t, cfg.T, self.HD, len(buf)):
                    raise ValueError(f"status 5: tail token {t} of layer {ly} head {j} "
                                     "outside the image (the call's capacity)")
                pa = tb + (t // cfg.T) * cfg.RAW_PAGE
                held = bytes(buf[pa:pa + 32]) if t % cfg.T else None
                dk_kv.write(buf, dk_kv.append_bursts(tb, t, words[N + i], cfg.T, self.HD,
                                                     held=held))
            st["appended"] = words[N:n].copy()
            tpl = bytearray(dk_pack.kv_desc_paged(img, cfg, ly, j, stride, sp["tiers"]))
            kq, kf = F.kappa_fixed(kappa[j])
            n_tail = struct.unpack_from("<H", tpl, 28)[0] + (n - 1 - N)
            struct.pack_into("<H", tpl, 28, n_tail)
            struct.pack_into("<HbB", tpl, 30, kq, kf, self.GQ)
            desc = _desc_of(sf, bytes(tpl), mask=(1 << 28) - 1)
            self._domain(desc, len(buf), prm)
            r = sf.attend_frame(desc, np.asarray(qc[j], dtype=np.int64), bytes(buf), prm)
            acc[j], den[j] = r.acc, r.den
        return acc, den

    def _image(self, ly: int, j: int, prompt: np.ndarray) -> dict:
        """The kept image of (layer, KV head) for this prompt: ``buf`` (``(ly + 1)
        stride`` bytes, the image at ``ly * stride``), rebuilt only when the prompt's
        words change."""
        import hashlib

        import dk_pack

        key = hashlib.sha256(np.ascontiguousarray(prompt).tobytes()).hexdigest()
        st = self._img.get((ly, j))
        if st is None or st["key"] != key:
            img = dk_pack.kv_image(prompt, self.cfg)
            stride = dk_pack.stride_of(dk_pack.kv_image_extent(img, self.cfg,
                                                               self.sparse["capacity"]))
            buf = bytearray((ly + 1) * stride)
            buf[ly * stride:ly * stride + len(img.data)] = img.data
            st = {"key": key, "img": img, "stride": stride, "buf": buf,
                  "prompt": bytes(buf), "appended": prompt[:0]}
            self._img[(ly, j)] = st
        return st

    def _domain(self, d, img_bytes: int, prm) -> None:
        """The unit's refusal domain (`dk-attn` ``op_spa.frame_check``): a frame
        outside it raises :class:`UnitRefusal`. A region counts as read when the frame may
        read it: the centroids when ranked, every candidate's header and planes, the sink,
        the tail's raw pages."""
        why = None
        ranked = bool(d.tiers) and not d.dense and d.n_cand > d.tiers[0][2]
        bases = (d.cent_base, d.hdr_base, d.key_base, d.val_base, d.sink_base, d.tail_base)
        ends = []
        if ranked:
            ends.append(d.cent_base + (d.page_first + d.n_cand) * prm.d)
        if d.n_cand:
            top = d.page_first + d.n_cand
            ends += [d.hdr_base + top * prm.hdr_stride, d.key_base + top * prm.page_planes,
                     d.val_base + top * prm.page_planes]
        if d.sink:
            ends.append(d.sink_base + prm.raw_stride)
        if d.n_tail:
            ends.append(d.tail_base + -(-d.n_tail // prm.t) * prm.raw_stride)
        if not 1 <= d.g <= self.G_MAX:
            why = f"g = {d.g}"
        elif not 1 <= len(d.tiers) <= 4:
            why = "n_tiers"
        elif any(kb not in (8, 6, 4, 2) or vb not in (8, 6, 4, 2) for kb, vb, _ in d.tiers):
            why = "tier bits"
        elif d.kf < self.KF_MIN:
            why = f"kf = {d.kf}"
        elif not 0 <= d.n_tail < 1 << 16 or not 0 <= d.n_cand < 1 << 16:
            why = "a u16 field"
        elif ranked and d.n_cand > self.N_CAND_MAX:
            why = f"n_cand = {d.n_cand} > N_CAND_MAX"
        elif any(b % 32 for b in bases):
            why = "alignment"
        elif any(e > img_bytes for e in ends):
            why = "a read outside the image"
        if why:
            raise UnitRefusal(f"status 6: the attention unit refuses the frame ({why})")


class DkEmulatorSparse(DkEmulatorUnit):
    """``DkEmulatorUnit`` bound to the sparse call of manifest ``system_toyD_sparse.toml``
    (format 1 cannot pass a call's scalars to the emulator, so the call is the class's):
    a prompt of ``n_prompt`` = 1,610 tokens (boundary 1,600: the sink and 99 candidate
    pages), budget B70 (``((8, 8, 16), (4, 4, 54))``: 16 pages at 8 bits, 54 at 4, the
    rest skipped), room for 64 decode tokens. A run with another prompt length is not
    this call: checked against it, its decode rows would be read wrongly."""

    SPARSE = {"n_prompt": 1610, "tiers": ((8, 8, 16), (4, 4, 54)), "capacity": 1674}


#: the calibrated l1b export (dk-export, export_cal/: Meta's SpinQuant weights with
#: the attention unit's KIVI-style scales, contract 6.3), under ``$DK_DATA`` (default ``data``;
#: model/export/dk_data.py); ``DK_L1B_TENSORS`` overrides the path, and the file must have
#: this digest. Made from Meta's weights: not in this snapshot.
L1B_TENSORS = "export_cal/tensors_l1b_hq.npz"  # + hq_f (HADQ)
L1B_TENSORS_SHA256 = "c4eccfcfae35477faab963e4e648315a6c7f837bbd4a41cad673581e7bb7da5a"


def l1b_tensors(path: str | None = None) -> dict:
    """The calibrated l1b tensors, refused unless the file's sha256 is ``L1B_TENSORS_SHA256``
    (a manifest names its emulator class, not its tensors: the class is bound to them)."""
    import hashlib
    import os
    from pathlib import Path

    f = Path(path or os.environ.get("DK_L1B_TENSORS")
             or Path(os.environ.get("DK_DATA", "data")) / L1B_TENSORS)
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != L1B_TENSORS_SHA256:
        raise ValueError(f"{f}: sha256 {h.hexdigest()} is not the calibrated export's")
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


class DkEmulatorUnitL1b(DkEmulatorUnit):
    """``DkEmulatorUnit`` at ``l1b`` on the calibrated export (:func:`l1b_tensors`), the
    attention unit's dense call on the tail-only image (manifest ``system_l1b_unit.toml``):
    the reference of a dense card call."""

    CONFIG_KEYS = ("l1b",)

    def __init__(self, manifest, **kw: Any) -> None:
        kw.setdefault("tensors", l1b_tensors())
        kw.setdefault("scale_rule", "calibrated")
        super().__init__(manifest, **kw)


class DkEmulatorSparseL1b(DkEmulatorUnitL1b):
    """The sparse call of manifest ``system_l1b_sparse.toml``: a prompt of 2,048 tokens
    (boundary 1,984: the sink and 123 candidate pages), B70, room for 64 decode tokens
    (F24: the class is bound to the call)."""

    SPARSE = {"n_prompt": 2048, "tiers": ((8, 8, 16), (4, 4, 54)), "capacity": 2112}


EDGE_SIGMA = f32(1.37)
EDGE_EMB_COLS = (0, 7)          # and the last column: embedding codes of -128


def edge_tensors(t: dict, cfg) -> dict:
    """A copy of the toy tensors ``t`` with what the toys lack and a real export has
    (`dk-seq` d304ffe's ``--edge`` tensors, made the kernel's own; review
    a review): ``sigma`` not a power of two (``x 1.37``, flushed, ``inv_sigma``
    its ``recip``: d_anorm's product order shows); embedding codes of -128 in columns 0, 7
    and ``D_MODEL - 1`` of every row (the code range, contract 3.3: codes reach -128); and
    the head's rows in equal pairs (row ``2k + 1`` = row ``2k``), so every step's two top
    logits are equal and C30's lower id decides every token."""
    e = {k: np.array(v, copy=True) for k, v in t.items()}
    e["sigma"] = F.ftz(np.asarray(e["sigma"], f32) * EDGE_SIGMA)
    e["inv_sigma"] = F.recip(e["sigma"])
    e["emb"][:, [*EDGE_EMB_COLS, cfg.D_MODEL - 1]] = -128
    for name in ("w_head_hi", "w_head_lo", "m_head", "e_head"):
        e[name][1::2] = e[name][0::2][:len(e[name][1::2])]
    return e


class DkEmulatorEdge(DkEmulator):
    """``DkEmulator`` on :func:`edge_tensors` of the toy's tensors (manifest
    ``system_toyB_edge.toml``)."""

    def __init__(self, manifest, *, seed: int = SEED, **kw: Any) -> None:
        cfg, _ = C.from_manifest_name(manifest.name)
        super().__init__(manifest, seed=seed,
                         tensors=edge_tensors(make_tensors(cfg, seed), cfg), **kw)


class DkEmulatorUnitEdge(DkEmulatorUnit):
    """``DkEmulatorUnit`` on :func:`edge_tensors` of the toy's tensors (manifest
    ``system_toyD_unit_edge.toml``)."""

    CONFIG_KEYS = ("toy-D",)

    def __init__(self, manifest, *, seed: int = SEED, **kw: Any) -> None:
        cfg, _ = C.from_manifest_name(manifest.name)
        super().__init__(manifest, seed=seed,
                         tensors=edge_tensors(make_tensors(cfg, seed), cfg), **kw)


class UnitRefusal(ValueError):
    """A frame outside the attention unit's domain (it answers ``den = 0``: status 6)."""


def dk_kv_pack_tail(words, T, D, n):
    import dk_kv

    return dk_kv.pack_tail(words, T, D, n)


def _desc_of(sf, raw: bytes, mask: int):
    """A ``FrameDesc`` from packed descriptor bytes (``spa_frame.DESC_FIELDS``), every base
    with ``mask`` applied (the port tag cleared)."""
    import struct

    v = {nm: struct.unpack_from("<" + code, raw, off)[0] for nm, code, off in sf.DESC_FIELDS}
    tiers = tuple(struct.unpack_from("<BBH", raw, sf.TIER_OFFSET + 4 * i)
                  for i in range(v["n_tiers"]))
    fl = v["flags"]
    bases = {b: v[b] & mask for b in ("cent_base", "hdr_base", "key_base", "val_base",
                                      "sink_base", "tail_base")}
    return sf.FrameDesc(**bases, page_first=v["page_first"], n_cand=v["n_cand"],
                        n_tail=v["n_tail"], kappa_q=v["kappa_q"], kf=v["kf"], g=v["g"],
                        tiers=tiers, dense=bool(fl & sf.F_DENSE), sink=bool(fl & sf.F_SINK),
                        levels=bool(fl & sf.F_LEVELS),
                        repr="signmag" if fl & sf.F_SIGNMAG else "twos")


def _unit_frame():
    from agentsparse.bridge import injector

    injector.ensure(studies=True)
    from tmi_studies.units import spa_frame

    return spa_frame


__all__ = ["DkEmulator", "DkEmulatorEdge", "DkEmulatorSparse", "DkEmulatorSparseL1b", "DkEmulatorUnit", "DkEmulatorUnitEdge", "DkEmulatorUnitL1b", "l1b_tensors", "edge_tensors", "DkToyA", "UnitRefusal", "act_quant", "argmax_c30", "attend_dense", "attn_norm",
           "had", "had_inv", "hadamard_matrix", "hq_butterflies", "hq_calibrate", "hq_codes", "hq_i2f_scaled", "hq_scale_exp", "hq_to_fixed", "lin_acc", "rope_freqs", "rope_table", "make_tensors", "q_quant", "quant_block", "quant_row8", "rope_apply",
           "row_scale", "scale_format", "shapes", "sum_sq", "swiglu", "sym_quant", "v_quant"]
