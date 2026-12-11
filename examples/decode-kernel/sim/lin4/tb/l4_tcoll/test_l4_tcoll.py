"""cocotb test of hw/rtl/l4_tcoll.sv (the collector as a task) against
model/l4c.py::tcoll: the collector bench's runs (good, void, refused, stub-input and
late-flag runs) with an end-of-call word after every third run, after the last, and two in
a row; random gaps on every lane and on the broadcast's words, random stalls on the output
and on the done words; every S11 word and done word, and one done per end-of-call word,
never before the done words of the runs before it (start held high: the next call starts
at once)."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Bundle, Source, l4c, runs_of, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"start": 1, "r_valid": 0, "r_void": 0, "r_code": 0, "r_end": 0, "l_valid": 0,
        "l_data": 0, "l_last": 0, "o_ready": 0, "d_ready": 0}
OUTS = ("r_ready", "l_ready", "o_valid", "o_data", "o_last", "d_valid", "d_status",
        "d_rows", "done")
POINTS = [("toyB_qkv", 3 * NP + 1, 1), ("toyB_head", 2 * NP, 2), ("toyD_down", 2 * NP + 1, 3),
          ("toyB_o", 4 * NP - 1, 5), ("toyD_gu", 2 * NP, 6), ("toyB_down", 3 * NP, 8)]


@cocotb.test()
async def collector_task_matches_golden(dut):
    rng = random.Random(94)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await bench.peek_many(IDLE, OUTS)
    runs = runs_of(POINTS, NP, rng)
    crs = [(0, 0, 1)]                                  # a call with no run
    for i, (_, code, void) in enumerate(runs):
        crs.append((int(void), code, 0))
        if i % 3 == 2:
            crs.append((0, 0, 1))
    crs += [(0, 0, 1), (0, 0, 1)]
    frames = [lanes for lanes, *_ in runs]
    want_o, want_d, want_e = l4c.tcoll(crs, frames)
    lanes = Bundle([[w for fr in frames for w in fr[k]] for k in range(NP)], rng,
                   P["OUT_W"], 0.75)
    desc = Source(crs, rng, 0.75)
    got_o, got_d, got_e = [], [], []
    for _ in range(40 * len(want_o) + 400 * len(crs) + 1000):
        drive = lanes.drive("l_valid", "l_data", "l_last")
        on = desc.offer()
        v, c, e = desc.item() if on else (0, 0, 0)
        o_rdy, d_rdy = stall(rng, 0.3), stall(rng, 0.3)
        drive.update(r_valid=int(on), r_void=v, r_code=c, r_end=e, o_ready=o_rdy,
                     d_ready=d_rdy)
        g = await bench.peek_many(drive, OUTS)
        lanes.settle(g["l_ready"])
        if on and g["r_ready"]:
            desc.took()
        if g["done"]:
            got_e.append(len(got_d))
        if g["o_valid"] and o_rdy:
            got_o.append((g["o_data"], g["o_last"]))
        if g["d_valid"] and d_rdy:
            got_d.append((g["d_status"], g["d_rows"]))
        if len(got_e) == len(want_e):
            break
    assert got_o == want_o, (len(got_o), len(want_o))
    assert got_d == want_d
    assert got_e == want_e and lanes.done and desc.done, (got_e, want_e)
    report(vectors=len(runs))
