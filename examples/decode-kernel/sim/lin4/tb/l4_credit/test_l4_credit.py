"""cocotb test of hw/rtl/l4_credit.sv against model/l4.py::credit: admits while ok,
retires at random, both in one cycle, the count up to ROWQ and back to 0."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402


@cocotb.test()
async def credit_matches_golden(dut):
    rng = random.Random(6)
    bench = Bench(dut)
    await bench.start(idle={"admit": 0, "retire": 0})
    count, events, seen = 0, [], []
    for k in range(600):
        burst = (k // 100) % 2 == 0                    # fill to ROWQ, then drain
        admit = int(count < P["ROWQ"] and rng.random() < (0.8 if burst else 0.3))
        retire = int(count > 0 and rng.random() < (0.3 if burst else 0.8))
        got = await bench.peek_many({"admit": admit, "retire": retire}, ("ok", "count"))
        seen.append((bool(got["ok"]), got["count"]))
        events.append((bool(admit), bool(retire)))
        count += admit - retire
    assert seen == l4.credit(events, P["ROWQ"])
    assert max(c for _, c in seen) == P["ROWQ"] and min(c for _, c in seen[1:]) == 0
    report(vectors=len(seen))
