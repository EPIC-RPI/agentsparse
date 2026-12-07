"""cocotb bench of the vendored PULP `axi_lite_xbar` (fixture rtl/tbw_axi_lite_xbar.sv:
two masters, two slaves, one rule [BASE, LIMIT) to slave 1, the rest to slave 0 by
default): two cocotbext-axi AXI-Lite masters write and read random words at once, with
random pauses on every channel; two AXI-Lite RAMs serve the slaves. Addresses are drawn
below the rule, inside it and above it to the top of the address space, and the words at
both ends of the rule (BASE, LIMIT - word, LIMIT, BASE - word) come first. Every write
lands in the slave its address names and nowhere else, every read returns that slave's
word, and every response is OKAY (the default port takes every address outside the rule,
so none is a decode error)."""

import cocotb
from axitb import set_pauses
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles
from cocotbext.axi import AxiLiteBus, AxiLiteMaster, AxiLiteRam, AxiResp
from tbx import P, rng

AW = int(P.get("AW", 12))
DW = int(P.get("DW", 32))
BASE, LIMIT = int(P.get("BASE", 0xE00)), int(P.get("LIMIT", 0xF00))
BB = DW // 8


@cocotb.test()
async def routes_by_address(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    ms = [AxiLiteMaster(AxiLiteBus.from_prefix(dut, f"s{k}"), dut.clk, dut.rst_n,
                        reset_active_level=False) for k in (0, 1)]
    rams = [AxiLiteRam(AxiLiteBus.from_prefix(dut, f"m{k}"), dut.clk, dut.rst_n,
                       reset_active_level=False, size=1 << AW) for k in (0, 1)]
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 4)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)
    r = rng()
    for p in (*ms, *rams):
        set_pauses(p, r, 0.3)
    shadow = {}
    top = 1 << AW
    # the words at each end of the rule and next to them, written and read back first:
    # BASE and LIMIT itself (the rule's end is exclusive) by master 0, the words just
    # below each by master 1
    edges = {0: [BASE, LIMIT], 1: [BASE - BB, LIMIT - BB]}
    assert all(a // BB % 2 == k for k, ws in edges.items() for a in ws), edges

    async def write(k, addr):
        data = bytes(r.getrandbits(8) for _ in range(BB))
        rsp = await ms[k].write(addr, data)
        assert rsp.resp == AxiResp.OKAY, (k, hex(addr), rsp.resp)
        shadow[addr] = data

    async def read(k, addr):
        rsp = await ms[k].read(addr, BB)
        assert rsp.resp == AxiResp.OKAY, (k, hex(addr), rsp.resp)
        assert bytes(rsp.data) == shadow.get(addr, bytes(BB)), (k, hex(addr))

    async def traffic(k):
        for addr in edges[k]:
            await write(k, addr)
            await read(k, addr)
        for _ in range(80):  # master k: words 2n + k, so the two never race
            # below the rule, in it, and above it up to the top of the address space
            lo, hi = [(0, BASE), (BASE, LIMIT), (LIMIT, top)][r.randrange(3)]
            addr = (lo // BB + 2 * r.randrange((hi - lo) // BB // 2) + k) * BB
            if r.random() < 0.6:
                await write(k, addr)
            else:
                await read(k, addr)

    a, b = cocotb.start_soon(traffic(0)), cocotb.start_soon(traffic(1))
    await a
    await b
    for addr, data in shadow.items():
        slave = 1 if BASE <= addr < LIMIT else 0
        assert rams[slave].read(addr, BB) == data
        assert rams[1 - slave].read(addr, BB) == bytes(BB), hex(addr)
