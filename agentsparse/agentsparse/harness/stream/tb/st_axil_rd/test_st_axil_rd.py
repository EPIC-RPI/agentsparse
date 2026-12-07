"""cocotb test of rtl/st_axil_rd.sv against model/status.py::read: random reads above and
below STAT_BASE; below, a stand-in for the memory-path registers answers with random AR and
R latency; above, every word must be the window's (magic, count, counters, checksum)."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.tb.common import start_clock_and_reset
from agentsparse.harness.stream.model import status
from agentsparse.harness.stream.tb.common import P


def regs_word(addr):  # what the stand-in memory-path registers return (a function of addr)
    return (addr * 2654435761) & 0xFFFFFFFF


async def registers(dut, rng):
    pend = None
    while True:
        dut.m_arready.value = int(pend is None and rng.random() < 0.5)
        dut.m_rvalid.value = int(pend is not None and pend[1] <= 0)
        if pend is not None:
            dut.m_rdata.value = regs_word(pend[0])
            dut.m_rresp.value = 0
        await ReadOnly()
        if pend is None and int(dut.m_arvalid.value) and int(dut.m_arready.value):
            pend = [int(dut.m_araddr.value), rng.randint(0, 3)]
        elif pend is not None:
            if pend[1] <= 0 and int(dut.m_rready.value):
                pend = None
            elif pend[1] > 0:
                pend[1] -= 1
        await RisingEdge(dut.clk)


@cocotb.test()
async def status_reads_match_golden(dut):
    dut.s_arvalid.value = 0
    dut.s_rready.value = 0
    await start_clock_and_reset(dut)
    rng = random.Random(2)
    cocotb.start_soon(registers(dut, rng))
    stat = rng.getrandbits(P["STAT_W"])
    dut.stat.value = stat
    base = P["STAT_BASE"]
    addrs = [base + 4 * i for i in range(P["STAT_W"] // 32 + 4)] + \
        [rng.randrange(0, base, 4) for _ in range(40)]
    rng.shuffle(addrs)
    for addr in addrs:
        dut.s_araddr.value = addr
        dut.s_arvalid.value = 1
        while True:
            await ReadOnly()
            done = int(dut.s_arready.value)
            await RisingEdge(dut.clk)
            if done:
                break
        dut.s_arvalid.value = 0
        dut.s_rready.value = 1
        while True:
            await ReadOnly()
            if int(dut.s_rvalid.value):
                data = int(dut.s_rdata.value)
                await RisingEdge(dut.clk)
                break
            await RisingEdge(dut.clk)
        dut.s_rready.value = 0
        want = status.read(addr, stat, P)
        assert data == (regs_word(addr) if want is None else want), f"read {addr:#x}"
