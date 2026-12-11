"""cocotb test of hw/rtl/l4_runctl.sv against model/l4.py::runctl: runs of 0 to 20
declared rows and runs without a count, rows ending with gaps between them."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"cfg_rows": 0, "cfg_rows_en": 0, "run_start": 0, "row_done": 0}
OUT = ("count_on", "last_row", "empty")


@cocotb.test()
async def runctl_matches_golden(dut):
    rng = random.Random(41)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    n = 0
    for run in range(60):
        rows = None if run % 7 == 3 else ([0, 1, 2, 65535][run % 4] if run < 8
                                          else rng.randrange(21))
        ends = max(1, rows or 0) if rows != 65535 else 3
        await bench.peek_many({"cfg_rows": rows or 0, "cfg_rows_en": int(rows is not None),
                               "run_start": 1, "row_done": 0}, OUT)
        want = l4.runctl(rows, ends)
        for i in range(ends):
            while rng.random() < 0.3:                  # a cycle inside the row
                got = await bench.peek_many({**IDLE, "cfg_rows": rng.getrandbits(16)}, OUT)
                assert tuple(bool(got[o]) for o in OUT) == want[i], (run, i)
            got = await bench.peek_many({**IDLE, "row_done": 1}, OUT)
            assert tuple(bool(got[o]) for o in OUT) == want[i], (run, i)
            n += 1
    report(vectors=n)
