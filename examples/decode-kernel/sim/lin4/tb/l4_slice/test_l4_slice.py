"""cocotb test of hw/rtl/l4_slice.sv against model/l4.py::slice_beat: random beats,
both nibble modes and zero beats, with random gaps in in_valid; out_valid low in the
first cycle after reset."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4, pack, run_cycles  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"in_valid": 0, "in_data": 0, "in_lo": 0, "in_zero": 0}


@cocotb.test()
async def slice_matches_golden(dut):
    rng = random.Random(1)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    drives = []
    for k in range(400):
        word = rng.getrandbits(P["BEAT_W"]) if k % 7 else int("8" * 64, 16)  # every -8
        drives.append({"in_valid": int(rng.random() < 0.7), "in_data": word,
                       "in_lo": int(rng.random() < 0.3), "in_zero": int(rng.random() < 0.1)})
    got = await run_cycles(bench, drives, ("out_valid", "out_w"))
    assert got[0]["out_valid"] == 0               # the first cycle after reset: no beat
    n = 0
    for k in range(1, len(drives)):
        d = drives[k - 1]
        assert got[k]["out_valid"] == d["in_valid"], k
        if d["in_valid"]:
            want = l4.slice_beat(d["in_data"], bool(d["in_lo"]), bool(d["in_zero"]))
            assert got[k]["out_w"] == pack(want, P["WQ_W"]), k
            n += 1
    report(vectors=n, cycles=len(drives), elems=n)
