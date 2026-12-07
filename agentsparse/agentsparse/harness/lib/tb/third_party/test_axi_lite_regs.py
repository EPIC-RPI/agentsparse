"""cocotb bench of the vendored PULP `axi_lite_regs` (fixture rtl/tbw_axi_lite_regs.sv): a
cocotbext-axi AXI-Lite master writes (random byte offsets and lengths, so random
strobes) and reads every word with random pauses; reg_q follows the writes, read-only
bytes (RO mask) keep their value, a write to a word of only read-only bytes answers
SLVERR, loads from the logic side are read back, and an offset above the last byte
answers SLVERR."""

import cocotb
from axitb import set_pauses
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from cocotbext.axi import AxiLiteBus, AxiLiteMaster
from cocotbext.axi.constants import AxiResp
from tbx import P, rng

from agentsparse.flow.tb import value_of

DW = int(P.get("DW", 32))
NB = int(P.get("NB", 8))
RO = int(P.get("RO", 0))
BB = DW // 8


@cocotb.test()
async def registers_follow_writes(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.reg_d.value = 0
    dut.reg_load.value = 0
    master = AxiLiteMaster(AxiLiteBus.from_prefix(dut, "s_axil"), dut.clk, dut.rst_n,
                           reset_active_level=False)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 4)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)
    r = rng()
    shadow = bytearray(NB)
    for p in (0.0, 0.4):
        set_pauses(master, r, p)
        for _ in range(60):
            word = r.randrange(NB // BB) * BB if NB >= BB else 0
            off = r.randrange(BB)  # the master sets the strobes from offset and length
            n = r.randint(1, BB - off)
            data = bytes(r.getrandbits(8) for _ in range(n))
            resp = await master.write(word + off, data)
            writable = [b for b in range(off, off + n) if word + b < NB
                        and not (RO >> (word + b) & 1)]
            for b in writable:
                shadow[word + b] = data[b - off]
            # SLVERR when every byte of the addressed word is read-only (the RTL's
            # `chunk_ro`), whatever the strobes; upstream's header says "wstrb set only
            # for read-only bytes", which the RTL does not implement (data sheet note).
            word_ro = all(word + b >= NB or RO >> (word + b) & 1 for b in range(BB))
            want = AxiResp.SLVERR if word_ro else AxiResp.OKAY
            assert resp.resp == want, f"write {word + off:#x}+{n}: {resp.resp}"
            got = await master.read(word, BB)
            assert bytes(got.data)[: min(BB, NB - word)] == bytes(shadow[word:word + BB])
            q = value_of(dut.reg_q)
            assert q.to_bytes(NB, "little") == bytes(shadow), "reg_q differs from the writes"
    # logic-side load of byte 0
    await FallingEdge(dut.clk)
    dut.reg_d.value = 0xA5
    dut.reg_load.value = 1
    await FallingEdge(dut.clk)
    dut.reg_load.value = 0
    shadow[0] = 0xA5
    got = await master.read(0, BB)
    assert bytes(got.data)[0] == 0xA5, "logic-side load not visible"
    if (1 << max(1, (NB - 1).bit_length())) > NB:  # an offset inside the slice, above NB
        resp = await master.read(NB, BB)
        assert resp.resp == AxiResp.SLVERR
