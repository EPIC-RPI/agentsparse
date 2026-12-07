"""cocotb test of hw/rtl/tkm_front.sv: hand-offs (slot, T, take) from
model/tkm.py::front_frame for calls of several frames (slots alternate), top-k at
k = 1 and a middle k and dense, tie-heavy data, input gaps and a back that takes the
hand-off late; buffer writes per slot; with no gaps and an always-ready back each frame's
cycles from model/tkm.py::front_cycles."""

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    Env,
    P,
    Source,
    clock_and_reset,
)


class Back:
    """Starts the call in cycle 0; takes hand-offs with probability p; logs them."""

    def __init__(self, frames, k, dense, p, rng):
        self.frames, self.k, self.dense, self.p, self.rng = frames, k, dense, p, rng
        self.hands, self.writes = [], []

    def drive(self, env):
        d = env.dut
        d.start.value = int(env.cycle == 0)
        d.frames.value = self.frames
        d.k.value = self.k
        d.dense.value = int(self.dense)
        d.hf_ready.value = int(self.rng.random() < self.p)

    def sample(self, env):
        d = env.dut
        if int(d.wr_en.value):
            self.writes.append((int(d.wr_addr.value), int(d.wr_data.value)))
        if int(d.hf_valid.value) and int(d.hf_ready.value):
            self.hands.append((env.cycle, int(d.hf_slot.value), int(d.hf_thr.value),
                               int(d.hf_take.value)))


@cocotb.test()
async def front_matches_golden(dut):
    await clock_and_reset(dut, {"start": 0, "in_valid": 0, "hf_ready": 0})
    rng = np.random.default_rng(4)
    n = P["N_IN"]
    xs = [rng.integers(-128, 128, n), rng.integers(-2, 3, n), rng.integers(-128, 128, n)]
    for case, (k, dense, p_in, p_hf) in enumerate([(n // 3, False, 1.0, 1.0),
                                                   (1, False, 0.7, 0.3),
                                                   (n, True, 1.0, 1.0),
                                                   (5, False, 0.5, 0.05)]):
        words, lasts = [], []
        for x in xs:
            w = tkm.stream_words(x, P)
            words += w
            lasts += [i == len(w) - 1 for i in range(len(w))]
        back = Back(len(xs), k, dense, p_hf, np.random.default_rng(case))
        env = Env(dut, seed=case, source=Source(words, lasts), p_in=p_in, hooks=[back])
        await env.run(40 * n * len(xs) + 500, until=lambda e, b=back: len(b.hands) == len(xs))
        want = [(f % 2, *tkm.front_frame(x, k, dense, P)) for f, x in enumerate(xs)]
        got = [h[1:] for h in back.hands]
        if dense:  # T and take mean nothing in dense mode
            want, got = [w[:1] for w in want], [g[:1] for g in got]
        assert got == want, f"case {case}"
        slot_bits = P["ACT_AW"] - 1
        want_writes = [((f % 2) << slot_bits | i, v) for f, x in enumerate(xs)
                       for i, v in enumerate(tkm.load_frame(x, dense, P)[0])]
        assert back.writes == want_writes, f"case {case}: buffer writes"
        if p_in == 1.0 and p_hf == 1.0:
            starts = [0] + [h[0] for h in back.hands[:-1]]
            spans = [h[0] - s for h, s in zip(back.hands, starts, strict=True)]
            assert spans == [tkm.front_cycles(x, k, dense, P) for x in xs], f"case {case}"
        dut.in_valid.value = 0
        await RisingEdge(dut.clk)
