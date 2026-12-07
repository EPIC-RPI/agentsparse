"""cocotb test of rtl/op_seq_xbar.sv (the vendored PULP axi_lite_xbar behind flat ports)
against model/seq.py::route: two cocotbext-axi AXI-Lite masters (s0 the host's side, s1
the sequencer's) write and read random offsets at once, with random pauses; two RAMs
serve the slaves. Every write lands in the slave the golden route names (the sequencer's
window 0xE00..0xEFF on m1, the rest on m0) and nowhere else; every read returns that
slave's word. All four AXI-Lite ports under the protocol monitor."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import master, pauses, ram, reset, rng


@cocotb.test()
async def routes_follow_the_golden(dut):
    r = rng(18)
    ms = [master(dut, "s0"), master(dut, "s1")]
    rams = [ram(dut, "m0"), ram(dut, "m1")]
    for p in (*ms, *rams):
        pauses(p, r, 0.3)
    await reset(dut)
    mon = attach(dut, axi=["s0", "s1", "m0", "m1"])
    shadow: dict[int, int] = {}

    async def traffic(k):
        for _ in range(80):  # master k: word offsets 8n + 4k, so the two never race
            addr = r.choice([8 * r.randrange(512) + 4 * k, 0xE00 + 8 * r.randrange(32) + 4 * k])
            if r.random() < 0.6:
                v = r.getrandbits(32)
                await ms[k].write(addr, v.to_bytes(4, "little"))
                shadow[addr] = v
            else:
                got = int.from_bytes((await ms[k].read(addr, 4)).data, "little")
                assert got == shadow.get(addr, 0), (k, hex(addr))

    a, b = cocotb.start_soon(traffic(0)), cocotb.start_soon(traffic(1))
    await a
    await b
    for _ in range(5):
        await RisingEdge(dut.clk)
    for addr, v in shadow.items():
        here, other = rams[S.route(addr)], rams[1 - S.route(addr)]
        assert int.from_bytes(here.read(addr, 4), "little") == v
        assert int.from_bytes(other.read(addr, 4), "little") == 0, hex(addr)
    mon.check()
