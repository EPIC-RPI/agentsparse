"""cocotb test of hw/rtl/spa_psplit.sv: beat by beat (data, part, index, planes, valid
tokens) the output of model/op_spa.py::split_planes for a side's beats of every part
(header, plane at 1 to 4 planes, raw, end), runs of plane beats and every part next to
every other, random input gaps and output back-pressure; then the same after a reset in
the middle of a beat's tokens (nothing of the old beat leaves after the reset); the stream
rules. At D = 128 the module is wires and the same checks hold."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import P_END, P_META, P_PLANE, P_RAW, split_planes
from tbkit import monitor

D, T = PARAMS["D"], PARAMS["T"]
BEAT = 32
IDLE = {"in_valid": 0, "in_data": 0, "in_kind": 0, "in_idx": 0, "in_np": 0, "in_ntok": 0,
        "o_ready": 0}


class Feed:
    def __init__(self, beats, seed, p_in=0.7, p_out=0.5):
        self.beats, self.rng, self.offered, self.got = list(beats), random.Random(seed), False, []
        self.p_in, self.p_out, self.cycle = p_in, p_out, 0

    def drive(self, env):
        d = env.dut
        self.cycle += 1  # nothing offered in the first cycle after reset (at D = 128 the
        # module is wires: o_valid is in_valid)
        if not self.offered and self.beats and self.cycle > 1 and self.rng.random() < self.p_in:
            self.offered = True
        d.in_valid.value = int(self.offered)
        if self.offered:
            data, kind, idx, np_, nt = self.beats[0]
            d.in_data.value = int.from_bytes(data, "little")
            d.in_kind.value, d.in_idx.value, d.in_np.value, d.in_ntok.value = kind, idx, np_, nt
        d.o_ready.value = int(self.rng.random() < self.p_out)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.in_ready.value):
            self.beats.pop(0)
            self.offered = False
        if int(d.o_valid.value) and int(d.o_ready.value):
            self.got.append((int(d.o_data.value).to_bytes(BEAT, "little"), int(d.o_kind.value),
                             int(d.o_idx.value), int(d.o_np.value), int(d.o_ntok.value)))


def side_beats(rng):
    """A side's beats as spa_route sends them: a header, plane parts of 1 to 4 planes, raw
    pages, and the end marker, with random bytes."""
    def rnd():
        return rng.integers(0, 256, BEAT, dtype=np.uint8).tobytes()
    beats = []
    meta = 2 * D // BEAT  # the key side's header beats (lo, hi)
    for np_ in (4, 1, 3, 2):
        beats += [(rnd(), P_META, i, np_, T) for i in range(meta)]
        beats += [(rnd(), P_PLANE, i, np_, T) for i in range(np_ * T * D // 4 // BEAT)]
    for nt in (T, 5, 1):
        beats += [(rnd(), P_RAW, i, 4, nt) for i in range(T * D // BEAT)]
    beats.append((rnd(), P_PLANE, 0, 1, T))  # a lone plane beat after raw beats
    beats.append((bytes(BEAT), P_END, 0, 4, T))
    return beats


@cocotb.test()
async def beats_match_golden(dut):
    await start(dut, IDLE)
    rng = np.random.default_rng(17)
    mon = None
    for k, (p_in, p_out) in enumerate(((0.7, 0.5), (1.0, 1.0), (1.0, 0.2), (0.2, 1.0))):
        beats = side_beats(rng)
        want = split_planes(beats)
        f = Feed(beats, 10 + k, p_in, p_out)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        mon = mon or monitor(env, {"in": ["data", "kind", "idx", "np", "ntok"],
                                   "o": ["data", "kind", "idx", "np", "ntok"]})
        await env.run(100_000, until=lambda e: len(f.got) == len(want))
        await env.run(5)
        assert len(f.got) == len(want), (k, len(f.got), len(want))
        for i, (g, w) in enumerate(zip(f.got, want, strict=True)):
            assert g == w, (k, i, g[1:], w[1:])
    mon.check()


@cocotb.test()
async def reset_mid_beat(dut):
    """A reset while a plane beat's first token waits on the output: afterwards only the
    beats fed after the reset leave, as split_planes gives them."""
    await start(dut, IDLE)
    rng = np.random.default_rng(23)
    first = [(rng.integers(0, 256, BEAT, dtype=np.uint8).tobytes(), P_PLANE, 3, 2, T)]
    f = Feed(first, 1, 1.0, 0.0)  # offered at once, never taken
    env = OperatorUnitEnv(dut, 1, hooks=[f])
    await env.run(4)
    assert int(dut.o_valid.value) == 1  # D = 64: the beat is held; D = 128: still offered
    quiet = OperatorUnitEnv(dut, 2)
    for n, v in IDLE.items():
        getattr(dut, n).value = v
    dut.rst_n.value = 0
    await quiet.run(2)
    dut.rst_n.value = 1
    await quiet.run(1)
    assert int(dut.o_valid.value) == 0
    beats = side_beats(rng)
    want = split_planes(beats)
    f = Feed(beats, 3)
    env = OperatorUnitEnv(dut, 3, hooks=[f])
    await env.run(100_000, until=lambda e: len(f.got) == len(want))
    await env.run(5)
    assert f.got == want
