"""cocotb bench of the vendored PULP `axi_burst_splitter` (fixture
rtl/tbw_axi_burst_splitter.sv), every burst leaves as single-beat transactions (len 0 on
m_axi). A cocotbext-axi master drives s_axi and a cocotbext-axi RAM answers m_axi; both
pause every channel at random; concurrent unaligned reads and writes are checked against
a shadow memory."""

import cocotb
from axitb import RAM_BYTES, set_pauses, setup, traffic, watch_lengths
from tbx import P, rng

from agentsparse.flow.tb import report

BUS_BYTES = int(P.get("DW", 64)) // 8


@cocotb.test()
async def data_survives_random_pauses(dut):
    master, ram = await setup(dut)
    r = rng()
    seen: list = []
    shadow = bytearray(RAM_BYTES)
    cocotb.start_soon(watch_lengths(dut, "m_axi", seen))
    for p in (0.0, 0.3, 0.6):
        set_pauses(master, r, p)
        set_pauses(ram, r, p)
        moved = await traffic(master, r, shadow, ops=12, max_len=8 * BUS_BYTES, bus_bytes=BUS_BYTES)
        assert moved > 0
    assert seen and all(n == 0 for _, n in seen), f"bursts left unsplit: {sorted(set(seen))[:5]}"
    report(vectors=len(seen))
