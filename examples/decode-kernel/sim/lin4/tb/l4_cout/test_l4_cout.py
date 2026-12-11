"""cocotb test of hw/rtl/l4_cout.sv against model/l4c.py::cout: the merged words of the
collector bench's runs (good, void, refused, stub-input, late-flag, all-padding) back to
back, offered with random gaps, with random stalls on the output and the done words."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Source, l4c, runs_of, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"m_valid": 0, "m_data": 0, "m_fin": 0, "m_stub": 0, "m_void": 0, "m_code": 0,
        "o_ready": 0, "d_ready": 0}
OUTS = ("m_ready", "o_valid", "o_data", "o_last", "d_valid", "d_status", "d_rows")


@cocotb.test()
async def cout_matches_golden(dut):
    rng = random.Random(44)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    runs = runs_of([("toyB_qkv", 2 * NP + 1, 1), ("toyD_down", 2 * NP, 2),
                    ("toyB_head", 3 * NP, 3), ("toyB_o", 2 * NP + 1, 4),
                    ("toyB_gu", 2 * NP, 5), ("toyB_qkv", 2 * NP, 6),
                    ("toyB_down", 2 * NP + 1, 7)], NP, rng)
    pad = (1 << l4c.PAD_BIT)
    runs.append(([[(pad, 1)] for _ in range(NP)], 0, False))     # every row padding
    items, want_o, want_d = [], [], []
    for lanes, code, void in runs:
        m = l4c.cmerge(lanes, void or code != 0)
        items += [(w, int(f), int(s), int(void), code) for w, _, f, s in m]
        words, status, rows = l4c.cout(m, code, void)
        want_o += words
        want_d.append((status, rows))
    src = Source(items, rng, 0.7)
    got_o, got_d = [], []
    for _ in range(60 * len(items) + 500):
        on = src.offer()
        w, f, s, v, c = src.item() if on else (0, 0, 0, 0, 0)
        o_rdy, d_rdy = stall(rng, 0.3), stall(rng, 0.3)
        g = await bench.peek_many({"m_valid": int(on), "m_data": w, "m_fin": f, "m_stub": s,
                                   "m_void": v, "m_code": c, "o_ready": o_rdy,
                                   "d_ready": d_rdy}, OUTS)
        if on and g["m_ready"]:
            src.took()
        if g["o_valid"] and o_rdy:
            got_o.append((g["o_data"], g["o_last"]))
        if g["d_valid"] and d_rdy:
            got_d.append((g["d_status"], g["d_rows"]))
        if len(got_d) == len(want_d):
            break
    assert got_o == want_o, (len(got_o), len(want_o))
    assert got_d == want_d, (got_d, want_d)
    report(vectors=len(runs))
