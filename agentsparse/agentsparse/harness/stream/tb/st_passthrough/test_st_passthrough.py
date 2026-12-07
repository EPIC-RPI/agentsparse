"""cocotb test of rtl/st_passthrough.sv: output from model/passthrough.py::run under every
source and consumer mode, busy cycles at full rate from model/passthrough.py::cycles; the
protocol monitor on both streams throughout."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.stream.model import passthrough
from agentsparse.harness.stream.model.words import random_words
from agentsparse.harness.stream.tb.common import P, StreamEnv, start_clock_and_reset

MODES = [("full", "sink"), ("pattern", "throttled"), ("random", "check"), ("full", "check"),
         ("random", "sink"), ("full", "throttled")]


@cocotb.test()
async def passthrough_matches_golden(dut):
    await start_clock_and_reset(dut)
    dut.cfg_user.value = 0
    mon = None
    for k, (src, con) in enumerate(MODES):
        for n in (1, 2, 7, 64):
            words = random_words(n, P["IN_W"], 100 * k + n)
            env = StreamEnv(dut, words, source=src, consumer=con, seed=k)
            mon = mon or env.watch()
            await env.run()
            want = passthrough.run(words, P)
            assert env.out == want, f"{src}/{con} n={n}: output"
            assert env.lasts == [len(want) - 1], f"{src}/{con} n={n}: out_last"
            if (src, con) == ("full", "sink"):
                # cycles 0..last out handshake = the wrapper's busy cycles
                assert env.cycles == passthrough.cycles(n, P), f"n={n}: cycles"
                lat = env.out_cycles[0] - env.in_cycles[0]
                assert lat == passthrough.latency(n, P), f"n={n}: latency {lat}"
            await RisingEdge(dut.clk)
    mon.check()
