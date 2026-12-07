"""tinyasym: the emulator of a second toy decoder for the system-check tests (NumPy;
``docs/system-check.md``, "The reference kernels").

What tinydec does not have, and a kernel with asymmetric per-token activations does:

- per-token **asymmetric** activation codes ``clamp(rne(x * inv) + z, 0, 255)`` with a
  per-token zero point ``z`` (dumped by the kernel as a probe) and a power-of-two ``inv``,
  so that inputs on a grid of 1/256 land on exact halves often;
- **three histories**: the key codes, the value codes and a per-token value scale code
  (``sv``, clamped to ``[1, 65535]``), each its own quantiser;
- the head's input codes (asymmetric, its own zero point per step) and its top-2 logits.

Random seeded weights; one layer, ``d_model`` 16, one head of 16, a vocabulary of 64. Every
path is exact on the stand-in (the same float32 operations in the same order), so a code
that differs is a defect.
"""

from __future__ import annotations

import numpy as np

from agentsparse.bridge.system import Emulator, op

D, V, L = 16, 64, 1
SEED = 5
MAX_POS = 512
f32 = np.float32


def make_weights(seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    w = {"emb": (rng.integers(-768, 769, (V, D)) / 256).astype(f32)}  # a grid of 1/256
    for name, rows in (("wq", D), ("wk", D), ("wv", D), ("wo", D)):
        w[name] = rng.integers(-127, 128, (rows, D)).astype(np.int64)
        w["s_" + name] = (rng.uniform(0.5, 1.5, rows) / 2048).astype(f32)
    w["wl"] = rng.integers(-127, 128, (V, D)).astype(np.int64)
    w["s_wl"] = (rng.uniform(0.5, 1.5, V) / 2048).astype(f32)
    ang = np.arange(MAX_POS)[:, None] * (10000.0 ** (-np.arange(0, D, 2) / D))[None, :]
    w["cos"], w["sin"] = np.cos(ang).astype(f32), np.sin(ang).astype(f32)
    return w


class AsymEmulator(Emulator):
    """tinyasym's emulator."""

    def __init__(self, manifest, *, seed: int = SEED) -> None:
        super().__init__(manifest)
        self.w = make_weights(seed)

    @op("embed", cls="exact")
    def embed_lookup(self, token):
        return self.w["emb"][int(token)].copy()

    def embed(self, token):
        return self.embed_lookup(token)

    def _asym(self, name, x):
        """Asymmetric 8-bit codes: a power-of-two ``inv`` below ``255 / range``, the zero
        point ``z = clamp(rne(-min * inv), 0, 255)``; the value passed is ``x * inv`` (code
        units before the zero point), the zero point apart."""
        lo, hi = min(float(np.min(x)), 0.0), max(float(np.max(x)), 0.0)
        rg = hi - lo
        inv = f32(2.0 ** np.floor(np.log2(255.0 / rg))) if rg > 0 else f32(1.0)
        z = int(np.clip(np.rint(-lo * inv), 0, 255))
        return self.codes(name, x * inv, zero_point=z), z, f32(1.0) / inv

    @op("attn_in_quant", cls="quantiser", dtype="float32", quantiser="attn_in_quant")
    def attn_in_quant(self, x):
        return self._asym("attn_in_quant", x)

    @op("head_in_quant", cls="quantiser", dtype="float32", quantiser="head_in_quant")
    def head_in_quant(self, x):
        return self._asym("head_in_quant", x)

    @op("o_in_quant", cls="quantiser", dtype="float32", quantiser="o_in_quant")
    def o_in_quant(self, x):
        a = np.max(np.abs(x))
        inv = f32(127.0) / a if a > 0 else f32(1.0)
        return self.codes("o_in_quant", x * inv), a / f32(127.0)

    @op("proj", cls="fp-basic", dtype="float32", linear=True, scale_bits=23)
    def proj(self, name, xd, s):
        return (self.w[name] @ xd.astype(np.int64)).astype(f32) * (s * self.w["s_" + name])

    @op("rope", cls="fp-basic", dtype="float32")
    def rope(self, x, pos):
        c, s = self.w["cos"][pos], self.w["sin"][pos]
        a, b = x[0::2], x[1::2]
        out = np.empty_like(x)
        out[0::2], out[1::2] = a * c - b * s, a * s + b * c
        return out

    @op("kv_quant", cls="quantiser", dtype="float32", quantiser="k_quant")
    def k_quant(self, k):
        return self.codes("k_quant", k * f32(16.0))

    @op("sv_quant", cls="quantiser", dtype="float32", quantiser="sv_quant")
    def sv_quant(self, v):
        """The value scale's code: ``max|v| * 256``, clamped to ``[1, 65535]``."""
        return self.codes("sv_quant", np.asarray(np.max(np.abs(v)) * f32(256.0)))

    @op("v_quant", cls="quantiser", dtype="float32", quantiser="v_quant")
    def v_quant(self, v, sv):
        scale = f32(int(sv)) / f32(256.0)
        return self.codes("v_quant", v * (f32(127.0) / scale))

    @op("attention", cls="fp-basic", dtype="float32")
    def attention(self, q, hist):
        k = hist["k_new"].astype(f32) / f32(16.0)
        sv = hist["sv_new"].astype(f32) / f32(256.0)
        v = hist["v_new"].astype(f32) * (sv / f32(127.0))[:, None]
        sc = np.add.accumulate(k * q[None, :], axis=1, dtype=f32)[:, -1] * f32(0.25)
        e = np.exp(sc - np.max(sc))
        p = e / np.add.accumulate(e, dtype=f32)[-1]
        return np.add.accumulate(p[:, None] * v, axis=0, dtype=f32)[-1]

    @op("add", cls="fp-basic", dtype="float32")
    def add(self, a, b):
        return a + b

    def layer(self, ly, h_in, history, pos):
        x = h_in.astype(f32)
        c, z, s = self.attn_in_quant(x)
        xd = c - z
        q = self.rope(self.proj("wq", xd, s), pos)
        k = self.rope(self.proj("wk", xd, s), pos)
        v = self.proj("wv", xd, s)
        kc = self.k_quant(k)
        sv = self.sv_quant(v)
        vc = self.v_quant(v, sv)
        hist = self.append_dict(history, {"k_new": kc, "v_new": vc,
                                          "sv_new": np.asarray(sv)})
        c, s = self.o_in_quant(self.attention(q, hist))
        return self.add(x, self.proj("wo", c, s))

    def head(self, h):
        c, z, s = self.head_in_quant(h.astype(f32))
        return (self.w["wl"] @ (c - z)).astype(f32) * (s * self.w["s_wl"])

    def prefill(self, tokens):
        hist = {n: np.zeros((0,) + shp, dtype=dt) for n, shp, dt in (
            ("k_new", (D,), np.int8), ("v_new", (D,), np.int8), ("sv_new", (), np.uint16))}
        h = None
        for pos, t in enumerate(tokens):
            h = self.run_embed(t)
            o = self.run_layer(0, h, hist, pos)
            for n, q in (("k_new", "k_quant"), ("v_new", "v_quant"), ("sv_new", "sv_quant")):
                hist[n] = np.concatenate([hist[n], o.taps[q].codes[None].astype(hist[n].dtype)])
            h = o.value
        first = int(np.argmax(self.run_head(h).value))
        state = {"token": np.int64(first), "position": np.int64(len(tokens))}
        for n, a in hist.items():
            state[f"history.{n}"] = a[None]
        return state
