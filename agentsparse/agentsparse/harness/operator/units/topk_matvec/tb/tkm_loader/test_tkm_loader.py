"""cocotb test of hw/rtl/tkm_loader.sv: buffer writes and magnitudes from
model/tkm.py::load_frame for random and extreme (-128, 127, 0) frames, both slots, dense
and top-k modes, with and without input gaps; the frame's cycles without gaps from
model/tkm.py::loader_cycles."""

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


class Log:
    """Pulses go in the first cycle; logs writes, magnitudes and the loaded pulse."""

    def __init__(self, slot, dense):
        self.slot, self.dense = slot, dense
        self.writes, self.mags, self.loaded = [], [], []

    def drive(self, env):
        env.dut.go.value = int(env.cycle == self.start)
        env.dut.slot.value = self.slot
        env.dut.dense.value = int(self.dense)

    def sample(self, env):
        d = env.dut
        if int(d.wr_en.value):
            self.writes.append((int(d.wr_addr.value), int(d.wr_data.value)))
        if int(d.mag_valid.value):
            self.mags.append(int(d.mag.value))
        if int(d.loaded.value):
            self.loaded.append(env.cycle - self.start)


@cocotb.test()
async def loader_matches_golden(dut):
    await clock_and_reset(dut, {"go": 0, "in_valid": 0, "slot": 0, "dense": 0})
    rng = np.random.default_rng(3)
    frames = [rng.integers(-128, 128, P["N_IN"]),
              np.resize([-128, 127, 0, -1, 1], P["N_IN"]), rng.integers(-3, 4, P["N_IN"])]
    for k, x in enumerate(frames):
        for dense in (False, True):
            for p_in in (1.0, 0.6):
                words = tkm.stream_words(x, P)
                lasts = [i == len(words) - 1 for i in range(len(words))]
                log = Log(k % 2, dense)
                env = Env(dut, seed=k, source=Source(words, lasts), p_in=p_in, hooks=[log])
                log.start = 0
                await env.run(4 * P["N_IN"] + 50, until=lambda e, g=log: bool(g.loaded))
                want_words, want_mags = tkm.load_frame(x, dense, P)
                slot_base = (k % 2) << (P["ACT_AW"] - 1)
                assert log.writes == [(slot_base + i, w) for i, w in enumerate(want_words)]
                assert log.mags == list(want_mags)
                if p_in == 1.0:
                    assert log.loaded == [tkm.loader_cycles(dense, P)], log.loaded
                dut.in_valid.value = 0
                await RisingEdge(dut.clk)
