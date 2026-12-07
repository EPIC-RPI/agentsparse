"""tinyasym K1: the kernel stand-in (the emulator's own arithmetic, so a clean run is
bit-equal), with the defects the tests plant and the run-directory writer.

Planted defects (:class:`Defects`): a quantiser that rounds the shifted value ``v + z``
instead of ``rne(v) + z`` (they differ at an exact half when ``z`` is odd), the other
rounding rule at a quantiser, a zero point dumped one off, a value-scale code written below
its clamp, forced tokens, a head code moved by one, a top-2 logit dumped off.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system import rules, rundir
from agentsparse.bridge.system.emulator import load_class
from agentsparse.bridge.system.faults import parse

HERE = Path(__file__).resolve().parent
_K0, _, _ = load_class("model/asym_emu.py:AsymEmulator", HERE)
_mod = sys.modules[_K0.__module__]
f32 = np.float32
D, V = _mod.D, _mod.V


@dataclass
class Defects:
    shifted: str | None = None                 # this quantiser rounds v + z
    round_rule: str | None = None              # this quantiser rounds half away from zero
    z_off: int | None = None                   # attn_in_z dumped + 1 at this step
    sv_zero: int | None = None                 # sv code 0 written at this step
    forced: list[int] = field(default_factory=list)   # tokens fed (forced-token mode)
    declare_forced: bool = True                # run.json declares the forced tokens
    feed_plus_one: int | None = None           # feeds its own output + 1 after this step
    head_off: int | None = None                # head code 0 moved by one at this step
    top2_off: int | None = None                # top-1 logit dumped + 1 at this step
    head_z_off: int | None = None              # head_z dumped + 1 at this step
    top2_swap: int | None = None               # top-2 dumped in swapped order at this step
    top2_dup: int | None = None                # top-2 ids dumped as [t, t] at this step


class AsymK1(_K0):
    def __init__(self, manifest, *, defects: Defects | None = None, **kw) -> None:
        super().__init__(manifest, **kw)
        self.defects = defects or Defects()
        self.z_used: dict[str, int] = {}

    def codes(self, quantiser, v, zero_point=None):
        if quantiser == self.defects.shifted and zero_point is not None:
            c = super().codes(quantiser, np.asarray(v, dtype=np.float64) + int(zero_point),
                              zero_point=0)
            self.z_used[quantiser] = int(zero_point)
            return c
        if zero_point is not None:
            self.z_used[quantiser] = int(zero_point)
        return super().codes(quantiser, v, zero_point)

    def _planted(self):
        d = self.defects
        return [parse(f"round_rule:{d.round_rule}=half_away")] if d.round_rule else []

    def rule_vectors(self, state: dict, how: str = "datapath") -> dict:
        """The kernel's codes for each quantiser's standard vector (zero point 0).
        ``datapath``: the values driven through the kernel's own quantiser (its planted
        defects included), in chunks of the quantiser's size; ``model``: computed from the
        declared rule, as a kernel that reports its rule without running it would."""
        out = {}
        h = self.run_embed(int(state["token"]))
        hist = {n: state[f"history.{n}"][0] for n in ("k_new", "v_new", "sv_new")}
        P = int(state["position"])
        for q in self.manifest.quantisers.values():
            v = rules.standard_vector(q)
            if how == "model":
                out[q.name] = (v, rules.reference(v, q.rounding, 0, q.lo, q.hi))
                continue
            got = []
            for i in range(0, v.size, 4096):
                chunk = v[i:i + 4096]
                o = self.run_layer(0, h, hist, P, faults=self._planted(),
                                   inject={q.name: (chunk, 0)})
                if q.name not in o.taps:
                    o = self.run_head(h, faults=self._planted(), inject={q.name: (chunk, 0)})
                c = o.taps[q.name].codes.reshape(-1)
                n = c.size
                for a in range(0, chunk.size, n):  # the quantiser's own size per call
                    part = chunk[a:a + n]
                    o = self.run_layer(0, h, hist, P, faults=self._planted(),
                                       inject={q.name: (np.resize(part, n), 0)})
                    if q.name not in o.taps:
                        o = self.run_head(h, faults=self._planted(),
                                          inject={q.name: (np.resize(part, n), 0)})
                    got.append(o.taps[q.name].codes.reshape(-1)[:part.size])
            out[q.name] = (v, np.concatenate(got))
        return out

    def run(self, state: dict, steps: int, out: Path, *, rule_vectors: bool | str = False,
            head_probes: bool = True, workload: str | None = None) -> Path:
        m, d = self.manifest, self.defects
        hist = {n: state[f"history.{n}"][0].copy() for n in ("k_new", "v_new", "sv_new")}
        P, own = int(state["position"]), int(state["token"])
        arr = {"block_in": np.zeros((steps, 2, D), f32), "k_new": np.zeros((steps, 1, D),
               np.int8), "v_new": np.zeros((steps, 1, D), np.int8),
               "sv_new": np.zeros((steps, 1), np.uint16),
               "attn_in_codes": np.zeros((steps, 1, D), np.int16),
               "attn_in_z": np.zeros((steps, 1), np.int16),
               "o_in_codes": np.zeros((steps, 1, D), np.int16),
               "token": np.zeros(steps, np.int32), "token_fed": np.zeros(steps, np.int32),
               "head_codes": np.zeros((steps, D), np.int16), "head_z": np.zeros(steps, np.int16),
               "top2_values": np.zeros((steps, 2), f32), "top2_ids": np.zeros((steps, 2),
                                                                          np.int32)}
        for s in range(steps):
            fed = d.forced[s] if d.forced else own
            arr["token_fed"][s] = fed
            h = self.run_embed(fed)
            arr["block_in"][s, 0] = h
            o = self.run_layer(0, h, hist, P + s, faults=self._planted())
            sv = o.taps["sv_quant"].codes.astype(np.uint16)
            if d.sv_zero == s:
                sv = np.uint16(0)
            new = {"k_new": o.taps["k_quant"].codes.astype(np.int8),
                   "v_new": o.taps["v_quant"].codes.astype(np.int8), "sv_new": np.asarray(sv)}
            for n, a in new.items():
                arr[n][s, 0] = a
                hist[n] = np.concatenate([hist[n], np.asarray(a)[None].astype(hist[n].dtype)])
            arr["attn_in_codes"][s, 0] = o.taps["attn_in_quant"].codes
            arr["attn_in_z"][s, 0] = self.z_used["attn_in_quant"] + (1 if d.z_off == s else 0)
            arr["o_in_codes"][s, 0] = o.taps["o_in_quant"].codes
            arr["block_in"][s, 1] = o.value
            oh = self.run_head(o.value, faults=self._planted())
            c = oh.taps["head_in_quant"].codes.copy()
            z = self.z_used["head_in_quant"]
            logits = np.asarray(oh.value, dtype=f32)
            if d.head_off == s:  # the kernel's head uses (and dumps) the moved code
                c[0] = c[0] + 1 if c[0] < 255 else c[0] - 1
                hv = np.asarray(o.value, dtype=f32)
                rg = max(float(np.max(hv)), 0.0) - min(float(np.min(hv)), 0.0)
                inv = f32(2.0 ** np.floor(np.log2(255.0 / rg)))
                logits = (self.w["wl"] @ (c - z)).astype(f32) * ((f32(1.0) / inv)
                                                                 * self.w["s_wl"])
            arr["head_codes"][s], arr["head_z"][s] = c, z + (1 if d.head_z_off == s else 0)
            order = np.argsort(-logits.astype(np.float64), kind="stable")[:2]
            t = int(order[0])
            if d.top2_swap == s:
                order = order[::-1]
            if d.top2_dup == s:
                order = np.array([t, t])
            arr["top2_ids"][s] = order
            arr["top2_values"][s] = logits[order]
            if d.top2_off == s:
                arr["top2_values"][s, 0] += f32(1.0)
            arr["token"][s] = t
            own = (t + 1) % V if d.feed_plus_one == s else t
        names = [p.name for p in m.probes if not p.optional or p.name in arr]
        if not head_probes:
            names = [n for n in names if n not in ("head_codes", "head_z", "top2_values",
                                                   "top2_ids", "token_fed")]
        probes = {n: arr[n] for n in names}
        how = ("model" if rule_vectors == "model" else "datapath") if rule_vectors else None
        pf = out.parent / f"{out.name}.prompt_state.npz"
        rundir.write_prompt_state(pf, state)
        return rundir.write(out, m, executor="emulator", steps=steps, probes=probes,
                            prompt_state=pf,
                            guards_after={"k_port": state["history.k_new"].copy()},
                            kernel={"name": "tinyasym-K1"}, workload=workload,
                            rule_vectors=self.rule_vectors(state, how) if how else None,
                            rule_vectors_source=how,
                            forced_tokens="all" if d.forced and d.declare_forced else None)


def load_manifest(path: Path | None = None):
    return mf.load(path or HERE / "system.toml")


def emulator(manifest=None, **kw):
    return _K0(manifest or load_manifest(), **kw)


def kernel(manifest=None, **kw):
    return AsymK1(manifest or load_manifest(), **kw)


def prompt_state(manifest=None, n: int = 6, seed: int = 1) -> dict:
    toks = np.random.default_rng(seed).integers(0, V, size=n)
    return emulator(manifest).prefill([int(t) for t in toks])


__all__ = ["AsymK1", "Defects", "emulator", "kernel", "load_manifest", "prompt_state"]
