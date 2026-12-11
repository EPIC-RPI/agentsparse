"""cocotb test of hw/rtl/l4_gscale.sv against model/l4.py::gscale: group sums over
their whole range (the extremes of 32 lane products included), every mantissa extreme,
both passes, random gaps."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4, run_cycles  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

GMAX = 32 * 15 * 255                                   # a group sum's magnitude bound


@cocotb.test()
async def gscale_matches_golden(dut):
    rng = random.Random(4)
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_g0": 0, "in_g1": 0, "in_m0": 0, "in_m1": 0,
                            "in_shift": 0, "in_side": 0})
    edges = [-GMAX, GMAX, 0, -1, 1]
    drives = []
    for k in range(400):
        g0 = edges[k % 5] if k < 50 else rng.randint(-GMAX, GMAX)
        g1 = edges[(k // 5) % 5] if k < 50 else rng.randint(-GMAX, GMAX)
        m0 = [0, 65535][k % 2] if k < 50 else rng.getrandbits(16)
        m1 = [65535, 0][(k // 2) % 2] if k < 50 else rng.getrandbits(16)
        drives.append({"in_valid": int(rng.random() < 0.8), "in_g0": g0 & l4.mask(P["GSUM_W"]),
                       "in_g1": g1 & l4.mask(P["GSUM_W"]), "in_m0": m0, "in_m1": m1,
                       "in_shift": int(rng.random() < 0.4),
                       "in_side": rng.getrandbits(P["GS_SIDE_W"]), "g": (g0, g1)})
    got = await run_cycles(bench, [{k: v for k, v in d.items() if k != "g"} for d in drives]
                           + [{"in_valid": 0}] * 2, ("out_valid", "out_val", "out_side"),
                           signed=("out_val",))
    n = 0
    for k, d in enumerate(drives):
        o = got[k + 2]
        assert o["out_valid"] == d["in_valid"], k
        if d["in_valid"]:
            want = l4.gscale(*d["g"], d["in_m0"], d["in_m1"], bool(d["in_shift"]))
            assert (o["out_val"], o["out_side"]) == (want, d["in_side"]), k
            n += 1
    report(vectors=n)
