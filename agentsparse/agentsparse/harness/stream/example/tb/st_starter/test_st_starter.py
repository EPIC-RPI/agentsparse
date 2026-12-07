"""cocotb test of hw/rtl/st_starter.sv against model/st_starter.py::run, driven by the stream
harness's source and consumer in every mode, the protocol monitor on both streams."""

import sys
from pathlib import Path

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.stream.model.words import random_words
from agentsparse.harness.stream.tb.common import P, StreamEnv, start_clock_and_reset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from st_starter import run  # noqa: E402

MODES = [("full", "sink"), ("pattern", "throttled"), ("random", "check")]


@cocotb.test()
async def unit_matches_golden(dut):
    await start_clock_and_reset(dut)
    dut.cfg_user.value = 0
    mon = None
    for k, (src, con) in enumerate(MODES):
        for n in (1, 5, 200):
            words = random_words(n, P["IN_W"], 10 * k + n)
            env = StreamEnv(dut, words, source=src, consumer=con, seed=k)
            mon = mon or env.watch()
            await env.run()
            want = run(words, P)
            assert env.out == want, f"{src}/{con} n={n}"
            assert env.lasts == [len(want) - 1]
            await RisingEdge(dut.clk)
    mon.check()
