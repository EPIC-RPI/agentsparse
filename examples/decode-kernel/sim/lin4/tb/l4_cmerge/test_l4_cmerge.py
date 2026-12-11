"""cocotb test of hw/rtl/l4_cmerge.sv against model/l4c.py::cmerge: the collector bench's
runs (good, void, refused, stub-input, late-flag) back to back, plus runs whose ports give
frames of unequal length, with random gaps on every lane and the descriptors and random
stalls on the merged stream; every merged word with its fin, stub, void and code."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Bundle, Source, l4c, runs_of, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"r_valid": 0, "r_void": 0, "r_code": 0, "l_valid": 0, "l_data": 0, "l_last": 0,
        "m_ready": 0}
OUTS = ("r_ready", "l_ready", "m_valid", "m_data", "m_fin", "m_stub", "m_void", "m_code")


def _unequal(rng):
    """A run whose ports give 1 to 4 words (a short or cut frame on some port)."""
    return ([[(rng.getrandbits(96) | (k << 64), int(i == n - 1)) for i in range(n)]
             for k, n in enumerate(rng.randint(1, 4) for _ in range(NP))], 0, False)


@cocotb.test()
async def cmerge_matches_golden(dut):
    rng = random.Random(43)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await bench.peek_many(IDLE, OUTS)
    runs = runs_of([("toyB_qkv", 2 * NP + 1, 1), ("toyD_down", 2 * NP, 2),
                    ("toyB_head", 3 * NP, 3), ("toyB_o", 2 * NP + 1, 4),
                    ("toyB_gu", 2 * NP, 5), ("toyB_qkv", 2 * NP, 6),
                    ("toyB_down", 2 * NP + 1, 7)], NP, rng)
    runs += [_unequal(rng) for _ in range(6)]
    want = [(w, int(f), int(s), int(v), c) for lanes, c, v in runs
            for w, _, f, s in l4c.cmerge(lanes, v or c != 0)
            for _ in [0]]
    lanes = Bundle([[w for lanes, *_ in runs for w in lanes[k]] for k in range(NP)], rng,
                   P["OUT_W"], 0.75)
    desc = Source([(v, c) for _, c, v in runs], rng, 0.75)
    got = []
    for _ in range(60 * len(want) + 500):
        drive = lanes.drive("l_valid", "l_data", "l_last")
        on = desc.offer()
        v, c = desc.item() if on else (0, 0)
        rdy = stall(rng, 0.3)
        drive.update(r_valid=int(on), r_void=int(v), r_code=c, m_ready=rdy)
        g = await bench.peek_many(drive, OUTS)
        lanes.settle(g["l_ready"])
        if on and g["r_ready"]:
            desc.took()
        if g["m_valid"] and rdy:
            got.append((g["m_data"], g["m_fin"], g["m_stub"], g["m_void"], g["m_code"]))
        if len(got) == len(want):
            break
    bad = [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b]
    assert not bad and len(got) == len(want), (bad[:2], len(got), len(want))
    report(vectors=len(runs))
