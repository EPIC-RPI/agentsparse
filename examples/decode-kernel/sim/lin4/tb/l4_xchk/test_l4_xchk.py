"""cocotb test of hw/rtl/l4_xchk.sv against model/l4c.py::xcheck: good frames of every
kernel width with their own length as the command's, and bad ones between them: one word
short and one long, a header alone (with n set and with n = 0), n = 0 with code words, a
bad magic, a site above 8 bits, n = 96 with a matching count (not a multiple of 64), n
above D_IN_MAX, a command length that is not the frame's; words arrive with gaps; the
verdict is read in the cycle of each frame's last word; a reset in the middle of a frame."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, U, l4, l4c  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"w_valid": 0, "w_data": 0, "w_last": 0, "n_exp": 0}


def cases(rng):
    """(frame, the command's length)."""
    out = []
    for k, shape in enumerate(("toyB_qkv", "toyB_gu", "toyD_qkv", "toyD_gu", "toyB_head")):
        xw = U.engine_frames(shape, 2, seed=k)["xw"]
        n = l4c.x_n(xw)
        hdr = lambda v: (xw[0] & ~(l4.mask(32) << 64)) | (v << 64)  # noqa: E731
        out += [(xw, n), (xw[:-1], n), (xw, n), (xw + [xw[-1]], n), (xw[:1], n),
                ([hdr(0)], n), ([hdr(0)] + xw[1:], n), ([xw[0] ^ (1 << 96)] + xw[1:], n),
                ([xw[0] | (1 << 56)] + xw[1:], n), ([xw[0] | (1 << 63)] + xw[1:], n),
                ([hdr(96)] + xw[1:4], 96), (xw, n + 64), (xw, n - 32), (xw, 0),
                ([hdr(n + 64)] + xw[1:] + xw[1:3], n + 64), (xw, n)]
    big = P["D_IN_MAX"] + 64
    out.append(([hdr(big)] + [rng.getrandbits(256) for _ in range(big // 32)], big))
    return out


async def _frame(bench, fr, n_exp, rng):
    for i, w in enumerate(fr):
        while rng.random() < 0.3:                      # a gap: the verdict is not read
            await bench.peek_many({"w_valid": 0, "w_data": rng.getrandbits(256),
                                   "w_last": rng.getrandbits(1), "n_exp": n_exp}, ("bad",))
        got = await bench.peek_many({"w_valid": 1, "w_data": w, "n_exp": n_exp,
                                     "w_last": int(i == len(fr) - 1)}, ("bad",))
    return got["bad"]


async def _reset(bench):
    """rst_n low for two cycles, on the grid."""
    bench.dut.rst_n.value = 0
    for _ in range(2):
        await FallingEdge(bench.dut.clk)
    bench.dut.rst_n.value = 1


@cocotb.test()
async def xchk_matches_golden(dut):
    rng = random.Random(82)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cs = cases(rng)
    verdicts = []
    for i, (fr, n_exp) in enumerate(cs):
        got = await _frame(bench, fr, n_exp, rng)
        assert bool(got) == l4c.xcheck(fr, n_exp), (i, len(fr), n_exp)
        verdicts.append(bool(got))
    assert verdicts.count(False) == 20 and verdicts.count(True) == len(cs) - 20
    report(vectors=len(cs))


@cocotb.test()
async def a_reset_inside_a_frame_starts_at_a_header(dut):
    rng = random.Random(83)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    xw = U.engine_frames("toyB_gu", 2, seed=1)["xw"]
    n = l4c.x_n(xw)
    for w in xw[:3]:
        await bench.peek_many({"w_valid": 1, "w_data": w, "w_last": 0, "n_exp": n}, ("bad",))
    await _reset(bench)
    assert not await _frame(bench, xw, n, rng)         # a whole good frame after reset
    report(vectors=1)
