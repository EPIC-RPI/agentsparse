"""cocotb test of hw/rtl/l4_delay.sv (the lane group's instance: SB_W bits, SB_DLY
stages) against model/l4.py::delay, with random gaps, and a reset in the middle."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4, run_cycles  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402


async def _check(bench, rng, n):
    seq = [(int(rng.random() < 0.6), rng.getrandbits(P["SB_W"])) for _ in range(n)]
    drives = [{"in_valid": v, "in_data": d} for v, d in seq]
    got = await run_cycles(bench, drives + [{"in_valid": 0, "in_data": 0}] * P["SB_DLY"],
                           ("out_valid", "out_data"))
    want = l4.delay([d if v else None for v, d in seq], P["SB_DLY"])
    for k, w in enumerate(want):
        if k < P["SB_DLY"]:
            continue                                   # stages hold the previous run
        assert got[k]["out_valid"] == int(w is not None), k
        if w is not None:
            assert got[k]["out_data"] == w, k
    return n


@cocotb.test()
async def delay_matches_golden(dut):
    rng = random.Random(3)
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0})
    got = await bench.peek_many({}, ("out_valid",))
    assert got["out_valid"] == 0                      # reset empties every stage
    n = await _check(bench, rng, 300)
    n += await bench.reset_mid_activity(lambda: _check(bench, rng, 100), after_cycles=40,
                                        idle={"out_valid": 0},
                                        inputs={"in_valid": 0, "in_data": 0})
    report(vectors=n)
