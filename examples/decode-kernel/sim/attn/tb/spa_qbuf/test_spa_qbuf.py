"""cocotb test of hw/rtl/spa_qbuf.sv: frames of query beats (g from 0 to G_MAX, extremes
-128 and 127, frames with fewer queries than the last one of their set, so stale queries
stay in the RAMs and must read as zeros) written at their slots into alternating sets
with random gaps, then every chunk of the set read back through the read port in a random
order, and every chunk of the other set (the frame before, unchanged by this frame's
writes); the chunks and q_sum against model/op_spa.py::query_store with the queries the
previous frames of the set left."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import query_store

D, G_MAX, LANES = PARAMS["D"], PARAMS["G_MAX"], PARAMS["LANES"]
QS_W = 8 + G_MAX.bit_length()
BEAT = 32
CH = D // LANES


class Frame:
    """Writes one frame's beats (one per cycle at most, gaps at random), then reads every
    chunk (the address one cycle, the data the next), the chunk of the last beat written
    first and as early as the write register allows (one idle cycle after that beat)."""

    def __init__(self, beats, seed):
        self.beats, self.rng, self.k = beats, random.Random(seed), 0
        self.order = random.Random(seed + 1).sample(range(CH), CH)
        if beats:  # the last beat's chunk first: it is written the cycle after its beat
            last = ((len(beats) - 1) % (D // BEAT)) // (LANES // BEAT)
            self.order.remove(last)
            self.order.insert(0, last)
        self.asked, self.chunks, self.settle = None, {}, 1

    def drive(self, env):
        d = env.dut
        d.w_valid.value = 0
        if self.k < len(self.beats):
            if self.rng.random() < 0.6:
                d.w_valid.value, d.w_slot.value = 1, self.k
                d.w_data.value = int.from_bytes(self.beats[self.k], "little")
                self.k += 1
        elif self.order:
            d.rd_addr.value = self.order[0]

    def sample(self, env):
        d = env.dut
        if self.asked is not None:  # the address of the last cycle: its chunk is out now
            self.chunks[self.asked] = int(d.rd_data.value)
            self.asked = None
        if self.k == len(self.beats) and self.order and not int(d.w_valid.value):
            if self.settle:  # the last beat's write register: written one cycle later
                self.settle -= 1
                return
            self.asked = self.order.pop(0)


def _signed(v, w):
    return v - (1 << w) if v >> (w - 1) & 1 else v


@cocotb.test()
async def queries_match_golden(dut):
    await start(dut, {"w_valid": 0, "w_slot": 0, "w_data": 0, "w_par": 0, "qen": 0,
                      "rd_par": 0, "rd_qen": 0, "rd_addr": 0})
    rng = np.random.default_rng(23)
    zeros = np.zeros((G_MAX, D), dtype=np.int64)
    kept = {0: zeros, 1: zeros}  # what each set of the RAMs holds (unmasked)
    last = {0: (b"", 0), 1: (b"", 0)}  # each set's last frame: its beats and g
    plan = [G_MAX, 1, 0, 2 % (G_MAX + 1), G_MAX, max(1, G_MAX - 1), 1, G_MAX]
    for i, g in enumerate(plan):
        w = i % 2
        dut.w_par.value = dut.rd_par.value = w
        q = rng.integers(-128, 128, (g, D))
        if i == 0:
            q[0], q[-1] = -128, 127
        raw = q.astype(np.int8).tobytes()
        dut.qen.value = dut.rd_qen.value = (1 << g) - 1  # static for the frame
        f = Frame([raw[BEAT * k:BEAT * (k + 1)] for k in range(len(raw) // BEAT)], i)
        env = OperatorUnitEnv(dut, i, hooks=[f])
        await env.run(400, until=lambda e, f=f: len(f.chunks) == CH)
        want, wsum = query_store(raw, g, kept[w])
        for c in range(CH):
            got = np.frombuffer(f.chunks[c].to_bytes(G_MAX * LANES, "little"), dtype=np.int8)
            assert np.array_equal(got.reshape(G_MAX, LANES),
                                  want[:, c * LANES:(c + 1) * LANES]), (i, c)
        if g:  # a frame without queries leaves q_sum as it was (it starts no job)
            qs = int(dut.q_sum.value)
            assert [_signed((qs >> (QS_W * c)) & ((1 << QS_W) - 1), QS_W)
                    for c in range(D)] == wsum.tolist(), i
        kept[w] = kept[w].copy()
        kept[w][:g] = q  # the RAMs keep every query written, masked only when read
        last[w] = (raw, g)
        # the other set: the frame before, unchanged by this frame's writes
        o = 1 - w
        oraw, og = last[o]
        dut.rd_par.value, dut.rd_qen.value = o, (1 << og) - 1
        f = Frame([], 50 + i)
        env = OperatorUnitEnv(dut, 50 + i, hooks=[f])
        await env.run(400, until=lambda e, f=f: len(f.chunks) == CH)
        owant = kept[o].copy()
        owant[og:] = 0
        for c in range(CH):
            got = np.frombuffer(f.chunks[c].to_bytes(G_MAX * LANES, "little"), dtype=np.int8)
            assert np.array_equal(got.reshape(G_MAX, LANES),
                                  owant[:, c * LANES:(c + 1) * LANES]), ("other", i, c)
