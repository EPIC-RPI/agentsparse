"""cocotb test of hw/rtl/l4_calls.sv against model/l4c.py::calls: calls of 0 to 40 tokens
with statuses 0, 2, 7 and 8 at random and an END token after each, with idle cycles
between tokens; count and first read before every token; no reset between calls (the
task is detached), then a reset in the middle of a call."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import l4c  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"tok_valid": 0, "tok_end": 0, "tok_status": 0}
OUTS = ("count", "first")


def _tokens(rng, calls):
    toks = []
    for c in range(calls):
        n = [0, 1, 40][c] if c < 3 else rng.randint(0, 12)
        clean = c % 3 == 1
        toks += [(False, 0 if clean or rng.random() < 0.6 else rng.choice((2, 7, 8)))
                 for _ in range(n)]
        toks.append((True, rng.choice((0, 7))))        # END's own status is not counted
    return toks


async def _check(bench, toks, rng):
    want = l4c.calls(toks)
    for i, (is_end, st) in enumerate(toks):
        while rng.random() < 0.4:                      # idle: the fields are not read
            got = await bench.peek_many({"tok_valid": 0, "tok_end": rng.getrandbits(1),
                                         "tok_status": rng.getrandbits(8)}, OUTS)
            assert (got["count"], got["first"]) == want[i], i
        got = await bench.peek_many({"tok_valid": 1, "tok_end": int(is_end),
                                     "tok_status": st}, OUTS)
        assert (got["count"], got["first"]) == want[i], (i, got, want[i])
    return await bench.peek_many(IDLE, OUTS)


async def _reset(bench):
    """rst_n low for two cycles, on the grid."""
    bench.dut.rst_n.value = 0
    for _ in range(2):
        await FallingEdge(bench.dut.clk)
    bench.dut.rst_n.value = 1


@cocotb.test()
async def calls_match_golden(dut):
    rng = random.Random(84)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    toks = _tokens(rng, 30)
    got = await _check(bench, toks, rng)
    assert (got["count"], got["first"]) == (0, 0)      # the last token was an END
    assert max(c for c, _ in l4c.calls(toks)) == 40
    report(vectors=len(toks))


@cocotb.test()
async def a_reset_clears_the_call(dut):
    rng = random.Random(85)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _check(bench, [(False, 8), (False, 0), (False, 7)], rng)
    await _reset(bench)
    got = await bench.peek_many(IDLE, OUTS)
    assert (got["count"], got["first"]) == (0, 0)
    await _check(bench, _tokens(rng, 4), rng)
    report(vectors=1)
