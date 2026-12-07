"""cocotb test of rtl/st_rle.sv against model/rle.py::run: short and long runs, runs at the
count limit, single-word frames, under every source and consumer mode; the protocol
monitor on both streams throughout."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.stream.model import rle
from agentsparse.harness.stream.model.words import random_words
from agentsparse.harness.stream.tb.common import P, StreamEnv, start_clock_and_reset

MODES = [("full", "sink"), ("pattern", "throttled"), ("random", "check"), ("full", "check")]


def frames(seed):
    most = (1 << rle.count_bits(P)) - 1
    yield [5]
    yield random_words(9, P["IN_W"], seed)  # all runs of one (almost surely)
    yield rle.runs_frame(200, 6.0, P["IN_W"], seed)
    yield [7] * 3 + [8] + [8] * 2  # run boundary next to the last word
    if most <= 600:  # a run longer than the count field holds
        yield [3] * (most + 5)


@cocotb.test()
async def rle_matches_golden(dut):
    await start_clock_and_reset(dut)
    dut.cfg_user.value = 0
    mon = None
    for k, (src, con) in enumerate(MODES):
        for j, words in enumerate(frames(k)):
            env = StreamEnv(dut, words, source=src, consumer=con, seed=10 * k + j)
            mon = mon or env.watch()
            await env.run()
            want = rle.run(words, P)
            assert env.out == want, f"{src}/{con} frame {j}: output"
            assert env.lasts == [len(want) - 1], f"{src}/{con} frame {j}: out_last"
            await RisingEdge(dut.clk)
    mon.check()
