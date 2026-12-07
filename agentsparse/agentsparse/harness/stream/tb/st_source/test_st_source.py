"""cocotb test of rtl/st_source.sv against model/feed.py::source: the table words loaded
after start, beats offered only in pattern cycles (and held once offered), for several
patterns including 0 (full rate), under random upstream valid and downstream ready."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.tb.common import start_clock_and_reset
from agentsparse.harness.stream.model.feed import source


@cocotb.test()
async def source_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(6)
    cycles, got = [], []
    tbl_data = 0
    b_valid = False
    fires = 0
    for pattern in (0, 0xAAAAAAAA, 0x80000001, 0x0F0F0F0F, 0xFFFFFFFF):
        table = [rng.randint(0, 99), pattern]
        for k in range(300):
            if not b_valid:
                b_valid = rng.random() < 0.7
            ev = {"start": k == 0, "b_valid": b_valid, "g_ready": rng.random() < 0.6,
                  "tbl_data": tbl_data}
            dut.start.value = int(ev["start"])
            dut.b_valid.value = int(b_valid)
            dut.b_data.value = k
            dut.b_last.value = int(k % 7 == 0)
            dut.g_ready.value = int(ev["g_ready"])
            dut.tbl_data.value = tbl_data
            await ReadOnly()
            seen = {"g_valid": bool(int(dut.g_valid.value)),
                    "b_ready": bool(int(dut.b_ready.value)),
                    "tbl_addr": int(dut.tbl_addr.value),
                    "frame_beats": int(dut.frame_beats.value)}
            if seen["g_valid"]:
                assert int(dut.g_data.value) == k and int(dut.g_last.value) == int(k % 7 == 0)
            fires += seen["g_valid"] and ev["g_ready"]
            got.append(seen)
            cycles.append(ev)
            if b_valid and seen["b_ready"]:
                b_valid = False
            await RisingEdge(dut.clk)
            tbl_data = table[seen["tbl_addr"]] if seen["tbl_addr"] < 2 else 0  # 1-cycle read
    want = source(cycles)
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        assert g == w, f"cycle {k}: {g} != {w}"
    assert fires > 200
