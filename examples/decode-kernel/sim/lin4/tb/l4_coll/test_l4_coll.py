"""cocotb test of hw/rtl/l4_coll.sv against model/l4c.py::collect: runs back to back
without reset, each NP lane frames (the golden lane groups' words for one matrix striped
over NP ports, padding rows included) with a run descriptor; void, refused, stub-input and
late-flag runs between good ones; random gaps on every lane and on the descriptors,
random stalls on the output and on the done words; the registers start at random values."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Bundle, Source, l4c, runs_of, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"r_valid": 0, "r_void": 0, "r_code": 0, "l_valid": 0, "l_data": 0, "l_last": 0,
        "o_ready": 0, "d_ready": 0}
OUTS = ("r_ready", "l_ready", "o_valid", "o_data", "o_last", "d_valid", "d_status",
        "d_rows")
POINTS = [("toyB_qkv", 3 * NP + 1, 1), ("toyB_head", 2 * NP, 2), ("toyD_down", 2 * NP + 1, 3),
          ("l1b_qkv", 3 * NP, 4), ("toyB_o", 4 * NP - 1, 5), ("toyD_gu", 2 * NP, 6),
          ("toyB_qkv", 2 * NP + 1, 7), ("toyB_down", 3 * NP, 8)]


async def _session(bench, runs, rng, gap=0.25, stall_p=0.3):
    want_o, want_d = [], []
    for lanes, code, void in runs:
        words, status, rows = l4c.collect(lanes, code, void)
        want_o += words
        want_d.append((status, rows))
    lanes = Bundle([[w for lanes, *_ in runs for w in lanes[k]] for k in range(NP)], rng,
                   P["OUT_W"], 1 - gap)
    desc = Source([(void, code) for _, code, void in runs], rng, 1 - gap)
    got_o, got_d = [], []
    for _ in range(40 * sum(len(o) for o in want_o) + 400 * len(runs) + 1000):
        drive = lanes.drive("l_valid", "l_data", "l_last")
        on = desc.offer()
        v, c = desc.item() if on else (0, 0)
        o_ready, d_rdy = stall(rng, stall_p), stall(rng, stall_p)
        drive.update(r_valid=int(on), r_void=int(v), r_code=c, o_ready=o_ready, d_ready=d_rdy)
        g = await bench.peek_many(drive, OUTS)
        lanes.settle(g["l_ready"])
        if on and g["r_ready"]:
            desc.took()
        if g["o_valid"] and o_ready:
            got_o.append((g["o_data"], g["o_last"]))
        if g["d_valid"] and d_rdy:
            got_d.append((g["d_status"], g["d_rows"]))
        if len(got_d) == len(want_d) and lanes.done:
            break
    await bench.peek_many(IDLE, OUTS)
    bad = [(i, hex(a[0]), a[1], hex(b[0]), b[1]) for i, (a, b) in
           enumerate(zip(got_o, want_o)) if a != b]
    assert not bad and len(got_o) == len(want_o), (bad[:3], len(got_o), len(want_o))
    assert got_d == want_d, (got_d, want_d)
    return len(want_o)


@cocotb.test()
async def collector_matches_golden(dut):
    rng = random.Random(41)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await bench.peek_many(IDLE, OUTS)       # sources are registered in the engine (U12)
    n = await _session(bench, runs_of(POINTS, NP, rng), rng)
    report(vectors=n)


@cocotb.test()
async def one_row_word_per_cycle(dut):
    """Nothing stalled, every lane word there: the collector writes one S11 word a cycle
    over a run's rows (the lane groups write one row each NP cycles at most)."""
    rng = random.Random(42)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await bench.peek_many(IDLE, OUTS)
    runs = runs_of([("toyB_qkv", 6 * NP, 9)], NP, rng, refuse=False)
    lanes = Bundle([runs[0][0][k] for k in range(NP)], rng, P["OUT_W"], 1.0)
    desc = Source([(0, 0)], rng, 1.0)
    cyc = []
    for t in range(2000):
        drive = lanes.drive("l_valid", "l_data", "l_last")
        on = desc.offer()
        drive.update(r_valid=int(on), r_void=0, r_code=0, o_ready=1, d_ready=1)
        g = await bench.peek_many(drive, OUTS)
        lanes.settle(g["l_ready"])
        if on and g["r_ready"]:
            desc.took()
        if g["o_valid"]:
            cyc.append(t)
        if g["d_valid"]:
            break
    assert len(cyc) == 6 * NP and cyc[-1] - cyc[0] + 1 == len(cyc), cyc
    report(cycles=cyc[-1] - cyc[0] + 1, elems=len(cyc))
