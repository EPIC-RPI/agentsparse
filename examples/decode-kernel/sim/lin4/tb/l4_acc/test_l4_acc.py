"""cocotb test of hw/rtl/l4_acc.sv against model/l4.py::acc_rows: rows of 1 to 9 beats
with gaps between beats, values over the addend's range, rows driven to the bound of the
head (43 bits) and of the accumulator's width."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4, run_cycles  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"in_valid": 0, "in_first": 0, "in_last": 0, "in_side": 0, "in_val": 0}


@cocotb.test()
async def acc_matches_golden(dut):
    rng = random.Random(5)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    vmax = 1 << (P["SCL_W"] - 1)
    beats, drives = [], []
    for r in range(80):
        length = rng.randint(1, 9)
        top = vmax - 1 if r % 10 == 0 else (-vmax if r % 10 == 1 else None)
        side = rng.getrandbits(P["ACC_SIDE_W"])
        for b in range(length):
            v = top if top is not None else rng.randint(-vmax, vmax - 1)
            beats.append((b == 0, b == length - 1, v, side))
            while rng.random() < 0.3:
                drives.append(dict(IDLE))
            drives.append({"in_valid": 1, "in_first": int(b == 0),
                           "in_last": int(b == length - 1), "in_side": side,
                           "in_val": v & l4.mask(P["SCL_W"])})
    got = await run_cycles(bench, drives + [dict(IDLE)] * 2, ("r_valid", "r_acc", "r_side"),
                           signed=("r_acc",))
    rows = [(g["r_acc"], g["r_side"]) for g in got if g["r_valid"]]
    want = l4.acc_rows([(f, la, v) for f, la, v, _ in beats], P["ACC_W"])
    sides = [s for _, la, _, s in beats if la]
    assert rows == list(zip(want, sides, strict=True))
    report(vectors=len(rows), elems=len(beats), cycles=len(drives))
