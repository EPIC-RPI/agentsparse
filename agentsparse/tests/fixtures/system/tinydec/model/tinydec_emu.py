"""tinydec K0: the emulator of a toy decoder (NumPy, the reference of the system-check
tests; ``docs/system-check.md``, "The reference kernel").

Random seeded weights, no checkpoint: 2 layers, ``d_model`` 64, 4 query heads over 2 K/V
heads of 16, an MLP of 128 and a vocabulary of 512. Its arithmetic exercises every class:

- int8 weights with a per-row scale (an 8-bit mantissa), int8 per-token activations
  (``codes = round(x * f32(127 / absmax))``); integer products summed exactly; a float32
  epilogue scale (``fp-basic``);
- RMSNorm with a square root, softmax and SiLU with ``exp`` (``fp-library``);
- rotary embedding from a table (``fp-basic``);
- int8 K/V codes of ``k * 16`` appended to the cache (``quantiser``);
- the embedding lookup and the head's argmax (``exact``).
"""

from __future__ import annotations

import numpy as np

from agentsparse.bridge.system import Emulator, op

D, H, KVH, HD, FF, V, L = 64, 4, 2, 16, 128, 512, 2
QMAX = 127
SCALE_BITS = 8
KV_SHIFT = 4
NORM_EPS = 1e-5
MAX_POS = 2048
SEED = 0
f32 = np.float32


def mantissa(x: np.ndarray, bits: int) -> np.ndarray:
    """Positive ``x`` rounded to a ``bits``-bit mantissa (the kernel's scale format)."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    return np.ldexp(np.rint(m * 2.0 ** bits) / 2.0 ** bits, e).astype(f32)


def quant_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    absmax = np.max(np.abs(w), axis=1)
    s = mantissa(absmax / QMAX, SCALE_BITS)
    codes = np.clip(np.rint(w / s[:, None].astype(np.float64)), -QMAX, QMAX)
    return codes.astype(np.int8), s


def make_weights(seed: int = SEED, tie_rows: tuple[int, int] | None = None) -> dict:
    """The logical weights shared by every form of tinydec. ``tie_rows=(a, b)``: head
    row ``b`` made equal to row ``a`` (their logits are then equal at every step)."""
    rng = np.random.default_rng(seed)

    def lin(rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
        return quant_rows(rng.standard_normal((rows, cols)) / np.sqrt(cols))

    def norm() -> np.ndarray:
        return (1.0 + 0.1 * rng.standard_normal(D)).astype(f32)

    w: dict = {"emb": rng.standard_normal((V, D)).astype(f32), "layers": []}
    for _ in range(L):
        w["layers"].append({
            "attn_norm": norm(), "q_proj": lin(H * HD, D), "k_proj": lin(KVH * HD, D),
            "v_proj": lin(KVH * HD, D), "o_proj": lin(D, H * HD), "mlp_norm": norm(),
            "gate_proj": lin(FF, D), "up_proj": lin(FF, D), "down_proj": lin(D, FF)})
    w["final_norm"] = norm()
    wl, sl = lin(V, D)
    if tie_rows is not None:
        a, b = tie_rows
        wl[b], sl[b] = wl[a], sl[a]
    w["lm_head"] = (wl, sl)
    inv = 10000.0 ** (-np.arange(0, HD, 2) / HD)
    ang = np.arange(MAX_POS)[:, None] * inv[None, :]
    w["cos"], w["sin"] = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
    return w


class TinyDecEmulator(Emulator):
    """tinydec's emulator (K0)."""

    def __init__(self, manifest, *, seed: int = SEED,
                 tie_rows: tuple[int, int] | None = None) -> None:
        super().__init__(manifest)
        self.w = make_weights(seed, tie_rows)

    # .. ops .........................................................................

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
    def rmsnorm(self, x, w):
        r = self.rsqrt(self.sum_sq(x) / f32(D) + f32(NORM_EPS))
        return (x * r) * w

    def _act_quant(self, name, x):
        absmax = np.max(np.abs(x))
        if absmax == 0:
            return self.codes(name, np.zeros_like(x)), f32(1.0)
        inv = f32(QMAX) / absmax
        return self.codes(name, x * inv), absmax / f32(QMAX)

    @op("attn_in_quant", cls="quantiser", dtype="float32", quantiser="attn_in_quant")
    def attn_in_quant(self, x):
        return self._act_quant("attn_in_quant", x)

    @op("o_in_quant", cls="quantiser", dtype="float32", quantiser="o_in_quant")
    def o_in_quant(self, x):
        return self._act_quant("o_in_quant", x)

    @op("mlp_in_quant", cls="quantiser", dtype="float32", quantiser="mlp_in_quant")
    def mlp_in_quant(self, x):
        return self._act_quant("mlp_in_quant", x)

    @op("down_in_quant", cls="quantiser", dtype="float32", quantiser="down_in_quant")
    def down_in_quant(self, x):
        return self._act_quant("down_in_quant", x)

    @op("head_in_quant", cls="quantiser", dtype="float32", quantiser="head_in_quant")
    def head_in_quant(self, x):
        return self._act_quant("head_in_quant", x)

    @op("kv_quant", cls="quantiser", dtype="float32", quantiser="kv_quant")
    def kv_quant(self, k, v):
        return self.codes("kv_quant", np.stack([k, v]) * f32(2.0 ** KV_SHIFT)).astype(np.int8)

    def _linear(self, name, codes, scale, layer):
        wi, ws = (self.w["layers"][layer][name] if layer is not None else self.w[name])
        acc = wi.astype(np.int64) @ codes.astype(np.int64)
        return acc.astype(f32) * (scale * ws)

    @op("q_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def q_proj(self, c, s, layer):
        return self._linear("q_proj", c, s, layer)

    @op("k_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def k_proj(self, c, s, layer):
        return self._linear("k_proj", c, s, layer)

    @op("v_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def v_proj(self, c, s, layer):
        return self._linear("v_proj", c, s, layer)

    @op("o_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def o_proj(self, c, s, layer):
        return self._linear("o_proj", c, s, layer)

    @op("gate_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def gate_proj(self, c, s, layer):
        return self._linear("gate_proj", c, s, layer)

    @op("up_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def up_proj(self, c, s, layer):
        return self._linear("up_proj", c, s, layer)

    @op("down_proj", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def down_proj(self, c, s, layer):
        return self._linear("down_proj", c, s, layer)

    @op("lm_head", cls="fp-basic", dtype="float32", acc_bits=32, linear=True,
        scale_bits=SCALE_BITS)
    def lm_head(self, c, s):
        return self._linear("lm_head", c, s, None)

    @op("rope", cls="fp-basic", dtype="float32", formula="table cos/sin at pos")
    def rope(self, x, pos):
        c, s = self.w["cos"][pos], self.w["sin"][pos]
        a, b = x[:, 0::2], x[:, 1::2]
        out = np.empty_like(x)
        out[:, 0::2] = a * c - b * s
        out[:, 1::2] = a * s + b * c
        return out

    @op("softmax", cls="fp-library", dtype="float32")
    def softmax(self, scores):
        e = self.exp(scores - np.max(scores))
        return e, np.add.accumulate(e, dtype=f32)[-1]

    @op("attention", cls="fp-library", dtype="float32",
        formula="f32(sum p v) * (1 / den)")
    def attention(self, q, hist):
        k = hist[:, 0].astype(f32) * f32(2.0 ** -KV_SHIFT)
        v = hist[:, 1].astype(f32) * f32(2.0 ** -KV_SHIFT)
        out = np.empty((H, HD), dtype=f32)
        rs = f32(1.0 / np.sqrt(HD))
        for h in range(H):
            g = h // (H // KVH)
            scores = np.add.accumulate(k[:, g, :] * q[h][None, :], axis=1, dtype=f32)[:, -1]
            e, den = self.softmax(scores * rs)
            acc = np.add.accumulate(e[:, None] * v[:, g, :], axis=0, dtype=f32)[-1]
            out[h] = acc * (f32(1.0) / den)
        return out.reshape(-1)

    @op("silu_mul", cls="fp-library", dtype="float32")
    def silu_mul(self, g, u):
        return g * (f32(1.0) / (f32(1.0) + self.exp(-g))) * u

    @op("add", cls="fp-basic", dtype="float32")
    def add(self, a, b):
        return a + b

    # .. the protocol ................................................................

    def layer(self, ly, h_in, history, pos):
        W = self.w["layers"][ly]
        x = h_in.astype(f32)
        c, s = self.attn_in_quant(self.rmsnorm(x, W["attn_norm"]))
        q = self.rope(self.q_proj(c, s, ly).reshape(H, HD), pos)
        k = self.rope(self.k_proj(c, s, ly).reshape(KVH, HD), pos)
        v = self.v_proj(c, s, ly).reshape(KVH, HD)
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

    def prefill(self, tokens):
        """The prompt state after ``tokens``: K/V codes per layer, the first decode token
        (the head's argmax at the last prompt position) and its position."""
        hist = [np.zeros((0, 2, KVH, HD), dtype=np.int8) for _ in range(L)]
        h = None
        for pos, t in enumerate(tokens):
            h = self.run_embed(t)
            for ly in range(L):
                out = self.run_layer(ly, h, hist[ly], pos)
                hist[ly] = np.concatenate([hist[ly], out.taps["kv_quant"].codes[None]
                                          .astype(np.int8)])
                h = out.value
        first = int(np.argmax(self.run_head(h).value))
        return {"history": np.stack(hist), "token": np.int64(first),
                "position": np.int64(len(tokens))}
