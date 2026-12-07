"""cocotb test of rtl/op_csr.sv against model/csr.py::RegisterFile: every read-write word
written and read back (bit 31 set), the configuration outputs, START as a one-cycle pulse,
STATUS with the call count, RESULT, counters and checksum, unmapped reads 0; the AXI-Lite
channels under the protocol monitor."""

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.sim.env import AxiLiteMaster
from agentsparse.harness.operator.model import config, csr
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset


@cocotb.test()
async def csr_matches_golden(dut):
    regs = AxiLiteMaster(dut, prefix="s_", clk="clk")
    dut.status.value, dut.calls.value, dut.result.value = 0, 0, 0
    dut.counters.value, dut.checksum.value, dut.active.value = 0, 0, 0
    await start_clock_and_reset(dut)
    mon = attach(dut, axi=["s"])
    rf = csr.RegisterFile(P, 1)
    for k, off in enumerate(csr.rw_offsets()):
        rf.write(off, 0x80000000 | (k * 0x01010101))
        await regs.write(off, 0x80000000 | (k * 0x01010101))
    for off in csr.rw_offsets():
        assert await regs.read(off) == rf.read(off), f"{off:#x}"
    await ReadOnly()
    assert int(dut.frames.value) == rf.read(csr.FRAMES)
    assert int(dut.out_base.value) == rf.read(csr.OUT_BASE) | rf.read(csr.OUT_BASE + 4) << 32
    for k in range(P["N_OPND"]):
        base = (int(dut.opnd_base.value) >> (64 * k)) & (2**64 - 1)
        assert base == rf.read(csr.opnd_base(k)) | rf.read(csr.opnd_base(k) + 4) << 32
        assert (int(dut.opnd_bytes.value) >> (32 * k)) & (2**32 - 1) == rf.read(csr.opnd_bytes(k))
    await RisingEdge(dut.clk)
    counters = {n: (i + 1) * 0x1_0000_0003 for i, n in enumerate(config.COUNTERS)}
    dut.counters.value = sum(v << (64 * i) for i, v in enumerate(counters.values()))
    dut.status.value, dut.calls.value, dut.result.value = 0xD, 0x1234, 0x8000
    dut.checksum.value = 0xDEADBEEF_CAFEF00D
    dut.active.value = 0x2_0000_0007
    for off in (csr.STATUS, csr.MAGIC, csr.GEOMETRY, csr.RESULT, csr.CHECKSUM,
                csr.CHECKSUM + 4, csr.ACTIVE, csr.ACTIVE + 4, 0x7F8,
                *(csr.counter_offset(n) + h for n in config.COUNTERS for h in (0, 4))):
        want = rf.read(off, status=0xD, calls=0x1234, result=0x8000, counters=counters,
                       checksum=0xDEADBEEF_CAFEF00D, active=0x2_0000_0007)
        assert await regs.read(off) == want, f"read {off:#x}"
    seen = []

    async def count_pulses():
        while True:
            await ReadOnly()
            seen.append(int(dut.start.value))
            await RisingEdge(dut.clk)

    task = cocotb.start_soon(count_pulses())
    await regs.write(csr.CTRL, 1)
    for _ in range(4):
        await RisingEdge(dut.clk)
    task.cancel()
    assert sum(seen) == 1, seen  # one pulse per START write
    mon.check()
