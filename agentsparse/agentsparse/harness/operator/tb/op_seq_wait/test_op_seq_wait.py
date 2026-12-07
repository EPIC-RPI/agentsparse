"""cocotb test of rtl/op_seq_wait.sv against model/seq.py::wait_check: a stand-in for its
bus client port answers each STATUS read from a scripted sequence and RESULT with a given
value, after random delays. The halt code and the number of STATUS polls equal the
golden's for a call that ends, one whose RESULT differs, one left with FEED_IDLE low, one
with both, a call count that jumps, a START never taken, an AXI error; each case is built
from the call count the waiter has seen so far (a list built once made
every later case a count jump). The watchdog expires within its 2^k cycles, writes
SOFT_RESET and waits for busy to fall; an abort likewise, never ending on a busy STATUS;
init reads the call count and refuses a busy shell."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from agentsparse.harness.operator.model import csr
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import reset, rng


class Bus:
    """The client port's other side: STATUS from ``statuses`` (the last one repeats),
    RESULT ``result``; writes logged; a SOFT_RESET write ends the call."""

    def __init__(self, dut, r):
        self.dut, self.r = dut, r
        self.statuses, self.result, self.reads, self.writes = [0], 0, 0, []
        self.err_at = None  # the read (by index) answered with an error
        self.last_busy = True  # the last STATUS answered was busy

    async def run(self):
        d = self.dut
        d.wt_ready.value = 0
        d.rsp_valid.value = 0
        d.rsp_owner.value = 1
        d.rsp_err.value = 0
        while True:
            await FallingEdge(d.clk)
            d.rsp_valid.value = 0
            d.wt_ready.value = 1
            await ReadOnly()
            if not int(d.wt_valid.value):
                continue
            addr, write = int(d.wt_addr.value), int(d.wt_write.value)
            await RisingEdge(d.clk)
            await FallingEdge(d.clk)
            d.wt_ready.value = 0
            for _ in range(self.r.randint(0, 4)):
                await FallingEdge(d.clk)
            if write:
                self.writes.append(addr)
                if addr == csr.SOFT_RESET:  # busy for two more reads, then ended
                    st = self.statuses[min(self.reads, len(self.statuses)) - 1]
                    self.statuses = [st] * (self.reads + 2) + [
                        (st & ~csr.BUSY | csr.FEED_IDLE) + (1 << 16)]
                data = 0
            elif addr == csr.STATUS:
                data = self.statuses[min(self.reads, len(self.statuses) - 1)]
                self.last_busy = bool(data & csr.BUSY)
                self.reads += 1
            else:
                data = self.result
            d.rsp_rdata.value = data
            d.rsp_err.value = int(self.err_at is not None and self.reads == self.err_at)
            d.rsp_valid.value = 1


async def call(dut, bus, statuses, result, expected, wd=0, abort=False, limit=3000):
    bus.statuses, bus.result, bus.reads = list(statuses), result, 0
    await FallingEdge(dut.clk)
    dut.expected.value, dut.watchdog.value = expected, wd
    dut.abort_pend.value = int(abort)
    dut.go.value = 1
    await FallingEdge(dut.clk)
    dut.go.value = 0
    for cyc in range(limit):
        await ReadOnly()
        if int(dut.done_valid.value):
            out = int(dut.done_err.value), bus.reads
            call.cycles = cyc
            await FallingEdge(dut.clk)
            dut.abort_pend.value = 0
            return out
        await RisingEdge(dut.clk)
    raise AssertionError("no done")


@cocotb.test()
async def checks_follow_the_golden(dut):
    r = rng(16)
    await reset(dut, low=("init", "go", "abort_pend", "expected", "watchdog"))
    bus = Bus(dut, r)
    cocotb.start_soon(bus.run())
    bus.statuses = [7 << 16]
    await FallingEdge(dut.clk)
    dut.init.value = 1
    await FallingEdge(dut.clk)
    dut.init.value = 0
    for _ in range(40):
        await RisingEdge(dut.clk)
    seen = 7

    def case(kind):
        """(statuses, result, expected) of one case at the current count."""
        busy = csr.BUSY | (seen << 16)
        nxt = (seen + 1) << 16
        return {"ok": ([busy] * 3 + [csr.FEED_IDLE | nxt], 96, 96),
                "result": ([busy, csr.FEED_IDLE | nxt], 64, 96),
                "feed": ([busy, nxt], 96, 96),
                "feed_result": ([busy, nxt], 64, 96),
                "jump": ([csr.FEED_IDLE | (seen + 5) << 16], 0, 0),
                "not_started": ([csr.FEED_IDLE | seen << 16], 0, 0),
                "late_not_started": ([busy, busy, csr.FEED_IDLE | seen << 16], 0, 0)}[kind]

    for kind in ("ok", "result", "feed", "ok", "feed_result", "jump", "not_started",
                 "late_not_started", "ok"):
        statuses, result, expected = case(kind)
        want = S.wait_check(statuses, result, expected, seen)
        got = await call(dut, bus, statuses, result, expected)
        assert got == want, (kind, statuses, got, want)
        if want[0] in (S.ERR_NONE, S.ERR_RESULT, S.ERR_FEED):
            seen += 1
    assert {S.wait_check(*case(k), seen)[0] for k in ("result", "feed", "jump",
                                                      "not_started")} == {
        S.ERR_RESULT, S.ERR_FEED, S.ERR_CALLS, S.ERR_START}
    # an AXI error on the second STATUS read
    bus.err_at = 2
    got = await call(dut, bus, [csr.BUSY | (seen << 16)] * 3, 0, 0)
    assert got == (S.ERR_AXI, 2), got
    bus.err_at = None
    # the watchdog: 2^6 cycles of polling a call that never ends, then SOFT_RESET and
    # STATUS polled until busy falls
    bus.writes.clear()
    got = await call(dut, bus, [csr.BUSY | (seen << 16)], 0, 0, wd=6)
    assert got[0] == S.ERR_WATCHDOG and bus.writes == [csr.SOFT_RESET], (got, bus.writes)
    assert 64 <= call.cycles <= 64 + 40, call.cycles  # expired at 2^6, then reset + drain
    assert not bus.last_busy
    seen += 1  # the reset ended the call
    # abort: SOFT_RESET written, STATUS polled until busy falls (a busy STATUS after it)
    got = await call(dut, bus, [csr.BUSY | (seen << 16)], 0, 0, abort=True)
    assert got[0] == S.ERR_ABORT and bus.writes[-1] == csr.SOFT_RESET
    assert not bus.last_busy and got[1] >= 3  # two busy reads after the reset, then idle
    # init: the count read; a busy shell refused
    for status, want in ((csr.BUSY | (3 << 16), S.ERR_BUSY), (9 << 16, S.ERR_NONE)):
        bus.statuses, bus.reads = [status], 0
        await FallingEdge(dut.clk)
        dut.init.value = 1
        await FallingEdge(dut.clk)
        dut.init.value = 0
        for _ in range(40):
            await ReadOnly()
            if int(dut.done_valid.value):
                assert int(dut.done_err.value) == want == S.init_check(status)
                break
            await RisingEdge(dut.clk)
        else:
            raise AssertionError("init: no done")
    # after init at 9: a call to 10 completes
    got = await call(dut, bus, [csr.BUSY | (9 << 16), csr.FEED_IDLE | (10 << 16)], 5, 5)
    assert got == (S.ERR_NONE, 2), got
