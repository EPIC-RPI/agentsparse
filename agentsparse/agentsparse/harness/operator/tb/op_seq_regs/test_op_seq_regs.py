"""cocotb test of rtl/op_seq_regs.sv against model/seq.py::RegisterFile: a cocotbext-axi
AXI-Lite master with random pauses writes every read-write word and reads it back, loads
the program store through PROG_ADDR / PROG_DATA (each word one write pulse at the next
address), reads the trace through TRACE_ADDR / TRACE_DATA from a stand-in trace memory
(one cycle read latency), reads the status and counters as driven; CTRL gives one START
pulse when idle and one ABORT pulse when busy, and the program's words are kept while
busy. The AXI-Lite port under the protocol monitor."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import master, pauses, reset, rng

LIVE = ("busy", "done", "error", "dropped", "overrun", "code", "pc", "token", "calls",
        "cycles", "err_info", "trace_count", "hash", "hash_acc", "hash_count")


@cocotb.test()
async def registers_follow_the_golden(dut):
    r = rng(17)
    host = master(dut, "s")
    pauses(host, r, 0.3)
    for name in LIVE:
        getattr(dut, name).value = 0
    dut.trace_rdata.value = 0
    await reset(dut)
    mon = attach(dut, axi=["s"])
    trace = [r.getrandbits(32) for _ in range(64)]
    pulses = {"start": 0, "abort": 0, "prog": []}

    async def watch():
        while True:
            await ReadOnly()
            pulses["start"] += int(dut.start.value)
            pulses["abort"] += int(dut.abort_cmd.value)
            if int(dut.prog_we.value):
                pulses["prog"].append((int(dut.prog_waddr.value), int(dut.prog_wdata.value)))
            e = int(dut.trace_raddr.value)
            await RisingEdge(dut.clk)
            dut.trace_rdata.value = sum(trace[(4 * e + k) % 64] << (32 * k) for k in range(4))

    cocotb.start_soon(watch())

    async def wr(off, v):
        await host.write(off, (v & S.MASK32).to_bytes(4, "little"))

    async def rd(off):
        return int.from_bytes((await host.read(off, 4)).data, "little")

    rf = S.RegisterFile()
    for off in rf.RW:
        v = r.getrandbits(32)
        rf.write(off, v)
        await wr(off, v)
    for off in rf.RW:
        assert await rd(off) == rf.read(off), hex(off)
    words = [r.getrandbits(32) for _ in range(10)]
    for off, v in [(S.PROG_ADDR, 4090), *((S.PROG_DATA, w) for w in words)]:
        rf.write(off, v)
        await wr(off, v)
    assert pulses["prog"] == [((4090 + k) % rf.store_words, w) for k, w in enumerate(words)]
    assert await rd(S.PROG_ADDR) == rf.read(S.PROG_ADDR)
    await wr(S.TRACE_ADDR, 5)
    rf.write(S.TRACE_ADDR, 5)
    got = [await rd(S.TRACE_DATA) for _ in range(9)]
    assert got == [rf.read(S.TRACE_DATA, trace=trace) for _ in range(9)]
    assert await rd(S.MAGIC) == S.MAGIC_VALUE and await rd(S.CAPS) == S.caps(rf.p, 0)
    live = {"token": 9, "calls": 77, "cycles": 3 << 32 | 5, "err_info": 0xAB,
            "trace_count": 4, "hash": 0x1234, "hash_acc": 0x5678, "hash_count": 3}
    await FallingEdge(dut.clk)
    for k, v in live.items():
        getattr(dut, k).value = v
    dut.done.value, dut.code.value, dut.pc.value, dut.dropped.value = 1, 5, 17, 1
    status = S.DONE | S.HOST_DROP | (5 << S.CODE_SHIFT) | (17 << S.PC_SHIFT)
    assert await rd(S.STATUS) == rf.read(S.STATUS, {"status": status})
    for off in (S.TOKEN, S.CALLS, S.CYCLES, S.CYCLES + 4, S.ERR_INFO, S.TRACE_COUNT,
                S.CFG_HASH, S.HASH_ACC, S.HASH_COUNT, 0xEFC):
        assert await rd(off) == rf.read(off, live), hex(off)
    await wr(S.CTRL, S.START | S.ABORT)  # idle: START only
    await FallingEdge(dut.clk)
    dut.busy.value = 1
    await wr(S.CTRL, S.START | S.ABORT)  # busy: ABORT only
    await wr(S.N_TOKENS, 12345)  # kept while busy
    assert await rd(S.N_TOKENS) == rf.read(S.N_TOKENS)
    assert (pulses["start"], pulses["abort"]) == (1, 1)
    mon.check()
