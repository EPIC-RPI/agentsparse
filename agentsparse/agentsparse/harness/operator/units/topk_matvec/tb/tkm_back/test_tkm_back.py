"""cocotb test of hw/rtl/tkm_back.sv: requests and output beats per frame from
model/tkm.py::back_frame for two frames handed off back to back (slots 0 and 1), at
k = 1, a middle k with heavy ties, dense, under an ideal memory (hand-off and out_last
cycles from model/tkm.py::back_cycles) and under random latency, stalls and gaps."""

import random

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    MP,
    Env,
    Memory,
    P,
    Ram,
    act_words,
    clock_and_reset,
    weight_memory,
)

BASE = 0x2_0000_0000
LAT = 5


class Front:
    def __init__(self, hands, n_cols, dense, p_hf, seed):
        self.hands, self.n_cols, self.dense = list(hands), n_cols, dense
        self.p_hf, self.rng = p_hf, random.Random(seed)
        self.offered = False
        self.taken, self.frame_done = [], []

    def drive(self, env):
        d = env.dut
        d.n_cols.value, d.dense.value, d.base.value = self.n_cols, int(self.dense), BASE
        if not self.offered and self.hands and self.rng.random() < self.p_hf:
            self.offered = True
        d.hf_valid.value = int(self.offered)
        if self.offered:
            d.hf_slot.value, d.hf_thr.value, d.hf_take.value = self.hands[0]

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.hf_ready.value):
            self.hands.pop(0)
            self.offered = False
            self.taken.append(env.cycle)
        if int(d.frame_done.value):
            self.frame_done.append(env.cycle)


@cocotb.test()
async def back_matches_golden(dut):
    await clock_and_reset(dut, {"hf_valid": 0, "req_ready": 0, "rsp_valid": 0,
                                "out_ready": 0})
    attach(dut, streams=["out"], reqrsp={"max_burst": MP["MAX_BURST"],
                                         "page_bytes": MP["PAGE_BYTES"],
                                         "beat_bytes": MP["BEAT_BYTES"]})
    rng = np.random.default_rng(10)
    n, m = P["N_IN"], P["N_OUT"]
    w = rng.integers(-128, 128, (m, n))
    mem = weight_memory(w, BASE)
    case = 0
    for k, dense, lo, hi in ((1, False, -128, 127), (n // 3, False, -3, 3), (n, True, -128, 127)):
        for ideal in (True, False):
            xs = [rng.integers(lo, hi + 1, n) for _ in range(2)]
            hands = [(f % 2, *tkm.front_frame(x, k, dense, P)) for f, x in enumerate(xs)]
            front = Front(hands, n if dense else k, dense, 1.0 if ideal else 0.3, case)
            env = Env(dut, seed=case, memory=Memory(mem, LAT if ideal else (1, 25)),
                      rams=[Ram(act_words(xs))], p_req=1.0 if ideal else 0.6,
                      p_rsp=1.0 if ideal else 0.7, p_out=1.0 if ideal else 0.5,
                      hooks=[front])
            await env.run(400 * n * tkm.col_beats(P, MP) + 2000,
                          until=lambda e, f=front: len(f.frame_done) == 2)
            want_reqs, want_out = [], []
            for x, (_, thr, take) in zip(xs, hands, strict=True):
                r, o = tkm.back_frame(x, thr, take, dense, w, BASE, P, MP)
                want_reqs += r
                want_out += o
            assert [(a, b) for a, b, _ in env.memory.reqs] == want_reqs, f"case {case}"
            assert env.out == want_out, f"case {case}: output"
            per = len(want_out) // 2
            assert env.lasts == [per - 1, 2 * per - 1]
            if ideal:
                t = 0
                for f, (x, (_, thr, take)) in enumerate(zip(xs, hands, strict=True)):
                    last, free = tkm.back_cycles(tkm.select_pass(x, thr, take, dense),
                                                 P, MP, LAT)
                    assert front.taken[f] == t and front.frame_done[f] == t + last, (
                        f"case {case} frame {f}: taken {front.taken}, done "
                        f"{front.frame_done}, model last {last} free {free} from {t}")
                    t += free
            case += 1
            await RisingEdge(dut.clk)
