"""cocotb test of hw/rtl/tkm_mac.sv: the accumulator RAM after a frame equals
model/tkm.py::mac_columns, for one column, many columns, extreme operands (-128 x -128,
-128 x 127) and random data, several frames in a row (the first column of each frame
replaces the old sums), gaps between beats and a column FIFO that is sometimes empty; no
write and idle right after reset."""

import random

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    MP,
    Env,
    P,
    Ram,
    clock_and_reset,
    signed,
    weight_memory,
)

LANES = MP["BEAT_W"] // P["W_W"]
CB = tkm.col_beats(P, MP)


class Feed:
    def __init__(self, beats, xs, p_rsp, p_col, seed):
        self.beats, self.xs = list(beats), list(xs)
        self.p_rsp, self.p_col, self.rng = p_rsp, p_col, random.Random(seed)
        self.offer = self.colv = False
        self.ends = 0
        self.go = True

    def drive(self, env):
        d = env.dut
        d.go.value = int(self.go)
        first = self.go  # go precedes the frame's first beat (as in tkm_back)
        self.go = False
        if not first and not self.offer and self.beats and self.rng.random() < self.p_rsp:
            self.offer = True
        d.rsp_valid.value = int(self.offer)
        if self.offer:
            d.rsp_data.value = self.beats[0]
        if not self.colv and self.xs and self.rng.random() < self.p_col:
            self.colv = True
        d.col_valid.value = int(self.colv)
        if self.colv:
            d.col_x.value = self.xs[0] & 0xFF

    def sample(self, env):
        d = env.dut
        if self.offer and int(d.rsp_ready.value):
            self.beats.pop(0)
            self.offer = False
        if self.colv and int(d.col_ready.value):
            self.xs.pop(0)
            self.colv = False
        self.ends += int(d.col_end.value)


def accumulators(words):
    acc = []
    for b in range(CB):
        word = words.get(b, 0)
        acc += [signed((word >> (P["ACC_W"] * j)) & ((1 << P["ACC_W"]) - 1), P["ACC_W"])
                for j in range(LANES)]
    return acc


@cocotb.test()
async def mac_matches_golden(dut):
    await clock_and_reset(dut, {"go": 0, "rsp_valid": 0, "col_valid": 0})
    for _ in range(4):  # after reset nothing is in flight: no write reaches the RAM
        await ReadOnly()
        assert int(dut.idle.value) == 1 and int(dut.wr_en.value) == 0, "write after reset"
        await RisingEdge(dut.clk)
    rng = np.random.default_rng(7)
    n, m = P["N_IN"], P["N_OUT"]
    ram = Ram({}, rd="rd", wr="wr")
    w = rng.integers(-128, 128, (m, n))
    w[:, 0] = -128
    w[:, 1] = 127
    cases = [([5], [3]), ([0, 0, 1], [-128, -128, -128]), (list(range(n)), None),
             (sorted(rng.choice(n, 9, replace=False)), None)]
    mem = weight_memory(w, 0)
    for case, (cols, xs) in enumerate(cases):
        xs = xs or [int(v) for v in rng.integers(-128, 128, len(cols))]
        beats = [int.from_bytes(mem[j * m + b * MP["BEAT_BYTES"]], "little")
                 for j in cols for b in range(CB)]
        for p_rsp, p_col in ((1.0, 1.0), (0.5, 0.7)):
            feed = Feed(beats, xs, p_rsp, p_col, case)
            env = Env(dut, seed=case, rams=[ram], hooks=[feed])
            await env.run(10 * len(beats) + 50,
                          until=lambda e, f=feed: not f.beats and int(e.dut.idle.value))
            await env.run(2)  # the last write lands
            assert feed.ends == len(cols)
            want = tkm.mac_columns(xs, w[:, cols], P)
            assert accumulators(ram.words) == list(want), f"case {case}"
            await RisingEdge(dut.clk)
