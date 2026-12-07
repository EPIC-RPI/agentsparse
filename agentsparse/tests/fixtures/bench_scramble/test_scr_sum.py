import os
import random

import cocotb

from agentsparse.flow.tb import Bench


@cocotb.test()
async def sums(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "in_last": 0, "out_ready": 0,
                            "clear": 0})
    r = random.Random(3)
    for _ in range(int(os.environ.get("ROWS", "12"))):
        row = [r.getrandbits(7) for _ in range(r.randint(1, 5))]
        items = [{"data": v, "last": int(k == len(row) - 1)} for k, v in enumerate(row)]
        tx = cocotb.start_soon(bench.send("in", items, idle_p=0.5, rng=r))
        got, _ = await bench.receive("out", 1)
        await tx
        assert got[0]["data"] == sum(row), (got, row)
