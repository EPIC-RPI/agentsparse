"""cocotb test of hw/rtl/l4_xload.sv against model/l4.py::xload: the activation frames
of every test point (8- and 4-bit, every kernel width, a bad magic), a frame one pair
short, a header-only frame, a site with a nonzero high byte, headers with n = 0 (with and without code words), n = 96 and
n = 32 with their matching counts (not multiples of 64), with random
gaps on x and load_en dropped between frames."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import items, frames, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402


async def _watch(dut, log, stop):
    """Every RAM write and every done cycle, in order."""
    while not stop[0]:
        await ReadOnly()
        if int(dut.xw_en.value):
            log.append(("w", int(dut.xw_addr.value), int(dut.xw_data.value)))
        if int(dut.done.value):
            log.append(("done", int(dut.n64.value), int(dut.site.value),
                        int(dut.x_err.value)))
        await FallingEdge(dut.clk)


@cocotb.test()
async def xload_matches_golden(dut):
    rng = random.Random(8)
    bench = Bench(dut)
    await bench.start(idle={"load_en": 0, "x_valid": 0, "x_data": 0, "x_last": 0})
    xs = [xw for xw, _, _ in frames()]
    xs.append(xs[3][:-2])                             # one pair short: x_err
    xs.append(xs[0][:1])                              # a header only: x_err
    n0 = xs[0][0] & ~(l4.mask(32) << 64)              # the header with n = 0
    xs.append([n0] + xs[0][1:3])                      # n = 0 with code words: x_err
    xs.append([n0])                                   # n = 0, a header only: x_err
    # n an odd multiple of 32 with the matching count of code words (96: three): only
    # the multiple-of-64 test flags it (a review: the bench had no
    # such frame, so that test could be dropped unseen)
    n96 = (xs[0][0] & ~(l4.mask(32) << 64)) | (96 << 64)
    xs.append([n96] + xs[0][1:4])
    n32 = (xs[0][0] & ~(l4.mask(32) << 64)) | (32 << 64)
    xs.append([n32] + xs[0][1:2])                     # n = 32, one code word: x_err
    log, stop = [], [False]
    cocotb.start_soon(_watch(dut, log, stop))
    want = []
    for xw in xs:
        dut.load_en.value = 1
        await bench.send("x", items(xw), idle_p=0.3, rng=rng)
        for _ in range(3):
            await FallingEdge(dut.clk)
        dut.load_en.value = 0                         # the run: x_ready must stay low
        for _ in range(rng.randint(1, 4)):
            await FallingEdge(dut.clk)
        g = l4.xload(xw)
        want += [("w", a, d) for a, d in g["writes"]]
        want.append(("done", g["n64"], g["site"], g["x_err"]))
    stop[0] = True
    await FallingEdge(dut.clk)
    assert log == want
    assert sum(1 for e in want if e[0] == "done" and e[3]) == 8     # with the site + 256
    assert [e[3] for e in want if e[0] == "done"][-2:] == [1, 1]    # n = 96, n = 32
    report(vectors=len(xs))
