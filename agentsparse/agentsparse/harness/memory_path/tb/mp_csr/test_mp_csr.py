"""cocotb test of rtl/mp_csr.sv against model/csr.py::RegisterFile: random writes and reads
over the whole map (values with bit 31 set included), the START pulse, side-table writes
with auto-increment, status, counter and checksum read-back."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import config, csr
from agentsparse.harness.memory_path.sim.env import AxiLiteMaster
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset

N_UNITS = 1  # the module's default


async def watch(dut, log):
    while True:
        await ReadOnly()
        if int(dut.start.value):
            log["starts"] += 1
        if int(dut.tbl_we.value):
            log["table"][int(dut.tbl_waddr.value)] = int(dut.tbl_wdata.value)
        await RisingEdge(dut.clk)


@cocotb.test()
async def csr_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(11)
    counters = {n: rng.getrandbits(64) for n in config.COUNTERS}
    checksum, status = rng.getrandbits(64), 0b101
    dut.counters.value = sum(v << (64 * k) for k, v in enumerate(counters.values()))
    dut.checksum.value = checksum
    dut.status.value = status
    regs = AxiLiteMaster(dut, prefix="s_", clk="clk")
    model = csr.RegisterFile(P, N_UNITS)
    log = {"starts": 0, "table": {}}
    cocotb.start_soon(watch(dut, log))
    offsets = [*csr.RW_REGS, csr.CTRL, csr.TBL_WDATA, csr.TBL_WDATA, 0x7FC, 0x800]
    for _ in range(300):
        off = rng.choice(offsets)
        val = rng.choice([rng.getrandbits(32), 0x8000_0000 | rng.getrandbits(31), 1, 0])
        await regs.write(off, val)
        model.write(off, val)
        roff = rng.choice([*csr.RW_REGS, csr.STATUS, csr.MAGIC, csr.GEOMETRY, csr.CHECKSUM,
                           csr.CHECKSUM + 4, 0x7FC,
                           *(csr.counter_offset(n) + h for n in config.COUNTERS for h in (0, 4))])
        got = await regs.read(roff)
        assert got == model.read(roff, status, counters, checksum), f"read {roff:#x}"
    assert log["starts"] == model.starts, "START pulses"
    assert log["table"] == model.table, "side-table writes"
    await ReadOnly()
    assert int(dut.cfg_base.value) == model.regs[csr.BASE] | model.regs[csr.BASE + 4] << 32
    assert int(dut.cfg_len.value) == model.regs[csr.LEN]
    assert int(dut.mode.value) == model.regs[csr.MODE]
