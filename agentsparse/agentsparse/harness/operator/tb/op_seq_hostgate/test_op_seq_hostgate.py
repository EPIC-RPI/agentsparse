"""cocotb test of rtl/op_seq_hostgate.sv against model/seq.py::gate: a cocotbext-axi
AXI-Lite master writes and reads random offsets (the shell's, SOFT_RESET, the sequencer's
window) while ``busy`` toggles; a RAM on the gated side records what passed. A write
passes exactly when the golden gate says so (answered OKAY either way, a dropped write
pulses ``dropped`` once and leaves the RAM unchanged); every read passes. Both AXI-Lite
ports under the protocol monitor."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge
from cocotbext.axi.constants import AxiResp

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import csr
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import master, pauses, ram, reset, rng


@cocotb.test()
async def writes_gated(dut):
    r = rng(12)
    dut.busy.value = 0
    host = master(dut, "s")
    mem = ram(dut, "m")
    pauses(host, r, 0.3)
    pauses(mem, r, 0.3)
    await reset(dut)
    mon = attach(dut, axi=["s", "m"])
    drops = [0]

    async def count():
        while True:
            await ReadOnly()
            drops[0] += int(dut.dropped.value)
            await RisingEdge(dut.clk)

    cocotb.start_soon(count())
    shadow: dict[int, int] = {}
    want_drops = 0
    for _ in range(120):
        busy = r.random() < 0.5
        await FallingEdge(dut.clk)
        dut.busy.value = int(busy)
        await RisingEdge(dut.clk)
        addr = r.choice([csr.USER, csr.OUT_BASE, csr.SOFT_RESET, 0x7FC, 0xDFC, S.CTRL,
                         S.N_TOKENS, 0xEFC, 0xF00, 4 * r.randrange(1024)])
        if r.random() < 0.7:
            val = r.getrandbits(32)
            resp = await host.write(addr, val.to_bytes(4, "little"))
            assert resp.resp == AxiResp.OKAY
            if S.gate(addr, busy) == "pass":
                shadow[addr] = val
            else:
                want_drops += 1
        else:
            got = await host.read(addr, 4)
            assert int.from_bytes(got.data, "little") == shadow.get(addr, 0), hex(addr)
    for _ in range(5):
        await RisingEdge(dut.clk)
    assert drops[0] == want_drops, (drops, want_drops)
    for addr, v in shadow.items():
        assert int.from_bytes(mem.read(addr, 4), "little") == v
    mon.check()
