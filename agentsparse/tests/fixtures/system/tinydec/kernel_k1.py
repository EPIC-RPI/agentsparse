"""tinydec K1: a NumPy stand-in for the kernel, with the emulator's ops in float32 except
the library ones (``docs/system-check.md``, "The reference kernel").

Its ``exp`` is a range-reduced degree-5 polynomial, its reciprocal square root a bit-trick
seed with two Newton steps (both about 1e-6 to 5e-6 relative), and its RMSNorm sums the
squares in a tree. K1 therefore differs from K0 the way a kernel differs from its
emulator: last bits in the library paths, carried into the block outputs through the
per-token scales, and genuine ties at the quantisers. It writes run directories
(executor ``emulator``: a NumPy model of the kernel).

Planted defects (:class:`Defects`), each the kernel's, not the checker's: a lane swap in
one linear from one step on, one op computed with a float16 intermediate (an inflated
upstream error), one code moved by 2, a wrong token fed back, ties at the head broken to
the later index, a write into the guarded prompt region.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system import op, rundir
from agentsparse.bridge.system.emulator import load_class
from agentsparse.bridge.system.faults import parse

HERE = Path(__file__).resolve().parent
_K0, _, _ = load_class("model/tinydec_emu.py:TinyDecEmulator", HERE)
_mod = sys.modules[_K0.__module__]
f32 = np.float32
D, L, V = _mod.D, _mod.L, _mod.V

LN2_HI, LN2_LO = f32(0.693145751953125), f32(1.428606765330187e-06)
LOG2E = f32(1.4426950408889634)
INV_FACT = [f32(1.0 / f) for f in (1, 1, 2, 6, 24, 120)]
EXP_DEGREE = 5   # exp: range reduction, then a degree-5 polynomial (about 2e-6 relative)
SEED_BITS = 8    # rsqrt: an 8-bit table seed, then one Newton step (about 6e-6 relative)


@dataclass
class Defects:
    """What K1 does wrong (all off by default)."""

    swap: str | None = None              # a fault spec, e.g. "swap_rows:op=q_proj,rows=0,1,layer=1"
    swap_from: int = 0                   # ... from this step on
    f16_quant: str | None = None         # this quantiser's value through float16
    noise: tuple[str, float] | None = None   # (quantiser, a): seeded uniform +-a on its value
    bias: tuple[str, float] | None = None    # (quantiser, b): its value rounded as v + b
    sign_bias: tuple[str, float] | None = None   # (quantiser, b): as v + b * sign(v)
    flip_mid: tuple[str, int, float] | None = None  # (quantiser, every, m): every m-th step,
    #                                          the code at margin nearest m flipped across
    flip_near: tuple[int, int, str, int] | None = None  # (step, layer, quantiser, n): the n
    #                                          codes nearest their boundary flipped across
    plus2: tuple[int, int, str, int] | None = None   # (step, layer, quantiser, flat index)
    wrong_feed_at: int | None = None     # the token fed after this step is token + 1
    argmax_last: bool = False            # equal logits: the later index wins
    runner_up_below: float | None = None  # top-2 margin below this: the runner-up is taken
    corrupt_prompt: bool = False         # one byte of the prompt region overwritten


class TinyDecK1(_K0):
    """tinydec's kernel stand-in (K1)."""

    def __init__(self, manifest, *, defects: Defects | None = None, **kw) -> None:
        super().__init__(manifest, **kw)
        self.defects = defects or Defects()
        self._step = 0

    @op("sum_sq", cls="fp-basic", dtype="float32", order="tree")
    def sum_sq(self, x):
        y = (x * x).astype(f32)
        while y.shape[0] > 1:
            y = y[0::2] + y[1::2]
        return y[0]

    @op("rsqrt", cls="fp-library", dtype="float32")
    def rsqrt(self, m):
        m = np.asarray(m, dtype=f32)
        y = _mod.mantissa(1.0 / np.sqrt(np.float64(m)), SEED_BITS)
        return y * (f32(1.5) - f32(0.5) * m * y * y)

    @op("exp", cls="fp-library", dtype="float32")
    def exp(self, x):
        x = np.asarray(x, dtype=f32)
        k = np.rint(x * LOG2E)
        r = (x - k * LN2_HI) - k * LN2_LO
        p = INV_FACT[EXP_DEGREE]
        for c in INV_FACT[EXP_DEGREE - 1::-1]:
            p = p * r + c
        return np.ldexp(p, k.astype(np.int32)).astype(f32)

    def codes(self, quantiser, v):
        d = self.defects
        if d.f16_quant == quantiser:
            v = np.asarray(v, dtype=np.float16).astype(f32)
        if d.noise and d.noise[0] == quantiser:
            rng = np.random.default_rng([self._step, self._layer or 0, 7])
            v = np.asarray(v, dtype=np.float64) + rng.uniform(-d.noise[1], d.noise[1],
                                                               np.shape(v))
        if d.bias and d.bias[0] == quantiser:
            v = np.asarray(v, dtype=np.float64) + d.bias[1]
        if d.sign_bias and d.sign_bias[0] == quantiser:
            v = np.asarray(v, dtype=np.float64)
            v = v + d.sign_bias[1] * np.sign(v)
        c = super().codes(quantiser, v)
        if d.flip_mid and d.flip_mid[0] == quantiser and self._step % d.flip_mid[1] == 0:
            vv = np.asarray(v, dtype=np.float64).reshape(-1)
            mg = np.abs(vv - np.floor(vv) - 0.5)
            cand = np.where(np.abs(vv) < 125, np.abs(mg - d.flip_mid[2]), np.inf)
            i = int(np.argmin(cand))
            lo = int(np.floor(np.floor(vv[i]) + 0.5))
            flat = c.reshape(-1)
            flat[i] = lo + 1 if flat[i] == lo else lo
            self._taps[quantiser].codes = c.copy()
        if d.flip_near and d.flip_near[:3] == (self._step, self._layer, quantiser):
            vv = np.asarray(v, dtype=np.float64).reshape(-1)
            mg = np.where(np.abs(vv) < 125, np.abs(vv - np.floor(vv) - 0.5), np.inf)
            flat = c.reshape(-1)
            for i in np.argsort(mg)[:d.flip_near[3]]:
                lo = int(np.floor(np.floor(vv[i]) + 0.5))
                flat[i] = lo + 1 if flat[i] == lo else lo
            self._taps[quantiser].codes = c.copy()
        if d.plus2 and d.plus2[:3] == (self._step, self._layer, quantiser):
            c.reshape(-1)[d.plus2[3]] += 2
            self._taps[quantiser].codes = c.copy()
        return c

    def _faults_at(self, step):
        d = self.defects
        return [parse(d.swap)] if d.swap and step >= d.swap_from else []

    def run(self, state: dict, steps: int, out: Path, *, taps: bool = True,
            prompt_file: Path | None = None, values: bool = False,
            workload: str | None = None) -> Path:
        """Decode ``steps`` tokens from ``state`` (a prompt state) and write the run
        directory ``out``."""
        m = self.manifest
        hist = [state["history"][ly].copy() for ly in range(L)]
        P = int(state["position"])
        tok_in = int(state["token"])
        block = np.zeros((steps, L + 1, D), dtype=f32)
        kv = np.zeros((steps, L, 2, _mod.KVH, _mod.HD), dtype=np.int8)
        tokens = np.zeros(steps, dtype=np.int32)
        tap_names = [p for p in m.probes if p.cls == "quantiser" and not p.history
                     and p.index == ("step", "layer")]
        val_names = [p for p in m.probes if p.role == "values"] if values else []
        val_arr = {p.name: np.zeros(m.array_shape(p, steps), dtype=p.dtype) for p in val_names}
        head_names = ([p for p in m.probes if p.role in ("head_codes", "top2_values",
                                                          "top2_ids")] if taps or values
                      else [])
        val_arr.update({p.name: np.zeros(m.array_shape(p, steps), dtype=p.dtype)
                        for p in head_names})
        tap_arr = {p.name: np.zeros(m.array_shape(p, steps), dtype=p.dtype) for p in tap_names}
        for s in range(steps):
            self._step = s
            h = self.run_embed(tok_in)
            block[s, 0] = h
            for ly in range(L):
                o = self.run_layer(ly, h, hist[ly], P + s, faults=self._faults_at(s))
                kv[s, ly] = o.taps["kv_quant"].codes.astype(np.int8)
                hist[ly] = np.concatenate([hist[ly], kv[s, ly][None]])
                for p in tap_names:
                    tap_arr[p.name][s, ly] = o.taps[p.quantiser].codes
                for p in val_names:
                    if p.index == ("step", "layer"):
                        val_arr[p.name][s, ly] = o.taps[p.quantiser].value
                h = o.value
                block[s, ly + 1] = h
            oh = self.run_head(h)
            logits = oh.value
            if self.defects.argmax_last:
                t = int(len(logits) - 1 - np.argmax(logits[::-1]))
            else:
                t = int(np.argmax(logits))
            if self.defects.runner_up_below is not None:
                order = np.argsort(np.asarray(logits, dtype=np.float64))[::-1]
                if logits[order[0]] - logits[order[1]] < self.defects.runner_up_below:
                    t = int(order[1])
            if head_names:  # the kernel's own top-2: its token first, then the best other
                lg = np.asarray(logits, np.float64).copy()
                lg[t] = -np.inf
                ids = np.array([t, int(np.argmax(lg))])
                for p in [*val_names, *head_names]:
                    if p.index != ("step",):
                        continue
                    if p.role == "head_codes":
                        val_arr[p.name][s] = oh.taps[p.quantiser].codes
                    elif p.role == "values":
                        val_arr[p.name][s] = oh.taps[p.quantiser].value
                    elif p.role == "top2_ids":
                        val_arr[p.name][s] = ids
                    elif p.role == "top2_values":
                        val_arr[p.name][s] = np.asarray(logits)[ids]
            tokens[s] = t
            tok_in = (t + 1) % V if self.defects.wrong_feed_at == s else t
        probes = {"block_in": block, "kv_new": kv, "token": tokens}
        if taps:
            probes.update(tap_arr)
        probes.update(val_arr)
        after = state["history"].copy()
        if self.defects.corrupt_prompt:
            after.reshape(-1)[7] ^= 1
        if prompt_file is None:
            prompt_file = out.parent / f"{out.name}.prompt_state.npz"
            rundir.write_prompt_state(prompt_file, state)
        return rundir.write(out, m, executor="emulator", steps=steps, probes=probes,
                            prompt_state=prompt_file, guards_after={"kv_cache": after},
                            kernel={"name": "tinydec-K1", "sha256": rundir.sha256_file(
                                Path(__file__))}, prompt_source="tinydec K0 prefill",
                            workload=workload)


def load_manifest(path: Path | None = None):
    return mf.load(path or HERE / "system.toml")


def emulator(manifest=None, **kw):
    return _K0(manifest or load_manifest(), **kw)


def kernel(manifest=None, **kw):
    return TinyDecK1(manifest or load_manifest(), **kw)


def prompt_state(manifest=None, n: int = 12, seed: int = 1, **kw) -> dict:
    """K0's prefill of a seeded prompt of ``n`` tokens."""
    toks = np.random.default_rng(seed).integers(0, V, size=n)
    return emulator(manifest, **kw).prefill([int(t) for t in toks])


__all__ = ["Defects", "TinyDecK1", "emulator", "kernel", "load_manifest", "prompt_state"]
