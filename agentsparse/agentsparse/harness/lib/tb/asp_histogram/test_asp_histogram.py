"""cocotb bench of rtl/asp_histogram.sv against model/asp_histogram.py: frames of random
values with random input gaps (values >= N_BINS included when N_BINS is not a power of
two), every bin read back through the combinational port, clear between frames and
together with a valid input, counts past 2**CNT_W wrapping. Parameters from
ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.triggers import FallingEdge

from agentsparse.flow.tb import Bench, report
from agentsparse.harness.lib.model.asp_histogram import histogram

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"N_BINS": 16, "CNT_W": 8}'))
N_BINS, CNT_W = int(P["N_BINS"]), int(P["CNT_W"])
MAG_W = max(1, (N_BINS - 1).bit_length())


async def _read_all(bench):
    got = [await bench.peek({"rd_bin": b}, "rd_count") for b in range(N_BINS)]
    for b in range(N_BINS, 1 << MAG_W):  # past the last bin (N_BINS not a power of two)
        assert await bench.peek({"rd_bin": b}, "rd_count") == 0, f"bin {b} reads non-zero"
    return got


async def _frame(dut, bench, mags, r, idle_p):
    for m in mags:
        while r.random() < idle_p:
            dut.in_valid.value = 0
            dut.in_mag.value = r.randrange(1 << MAG_W)  # ignored without valid
            await FallingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.in_mag.value = m
        await FallingEdge(dut.clk)
    dut.in_valid.value = 0


async def _clear(dut, with_valid=False):
    dut.clear.value = 1
    dut.in_valid.value = int(with_valid)  # clear wins over a counted value
    dut.in_mag.value = 0
    await FallingEdge(dut.clk)
    dut.clear.value = 0
    dut.in_valid.value = 0


@cocotb.test(timeout_time=5, timeout_unit="ms")  # a stuck handshake fails, not hangs
async def counts_match_golden(dut):
    bench = Bench(dut)
    await bench.start(idle={"clear": 0, "in_valid": 0, "in_mag": 0, "rd_bin": 0})
    assert await _read_all(bench) == [0] * N_BINS, "bins not empty after reset"
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 17 + N_BINS)
    frames = [[N_BINS - 1] * 3 + [0] * 2, [r.randrange(1 << MAG_W) for _ in range(120)],
              [r.choice((0, N_BINS - 1)) for _ in range(60)],
              [r.randrange(N_BINS) for _ in range(1 + r.randrange(40))]]
    frames.append([N_BINS // 2] * ((1 << CNT_W) + 3))  # one bin past its count range
    cycles = 0
    for k, mags in enumerate(frames):
        await _clear(dut, with_valid=bool(k % 2))
        await _frame(dut, bench, mags, r, idle_p=0.3 if k % 2 else 0.0)
        cycles += len(mags)
        assert await _read_all(bench) == histogram(mags, N_BINS, CNT_W), f"frame {k}"
    report(cycles=cycles, elems=cycles, vectors=len(frames), latency_cycles=1)
