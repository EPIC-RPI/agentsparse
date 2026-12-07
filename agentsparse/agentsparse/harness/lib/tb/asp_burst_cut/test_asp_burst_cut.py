"""cocotb bench of rtl/asp_burst_cut.sv against model/asp_burst_cut.py: random reads
(page-end starts, lengths of 0, 1, MAX_BURST +- 1 and many pages) with random command
gaps and request stalls; every request checked against the golden cut; completions
answered by the bench after random delays, the outstanding count checked against
MAX_OUT every cycle, and the limit shown to bind (requests wait while it is reached);
idle at the end; one request per cycle at full rate. Parameters from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.flow.tb import Bench, report, value_of
from agentsparse.harness.lib.model.asp_burst_cut import bursts

P = json.loads(os.environ.get("ASP_TB_PARAMS", json.dumps(
    {"ADDR_W": 64, "LEN_W": 16, "BEAT_BYTES": 32, "PAGE_BYTES": 4096, "MAX_BURST": 64,
     "MAX_OUT": 4})))
ADDR_W, LEN_W = int(P["ADDR_W"]), int(P["LEN_W"])
BEAT, PAGE, MAXB, MAX_OUT = (int(P[k]) for k in ("BEAT_BYTES", "PAGE_BYTES", "MAX_BURST",
                                                  "MAX_OUT"))


def cut(addr, beats):
    return bursts(addr, beats, max_burst=MAXB, page_bytes=PAGE, beat_bytes=BEAT,
                  addr_w=ADDR_W)


class Completer:
    """Answers each issued request with a ``cpl`` pulse ``delay()`` cycles later (one
    pulse per cycle at most) and checks the outstanding count every cycle."""

    def __init__(self, dut, delay):
        self.dut, self.delay = dut, delay
        self.due: list[int] = []
        self.out = self.peak = self.cycle = 0

    async def run(self):
        dut = self.dut
        while True:
            self.cycle += 1
            pulse = bool(self.due) and self.due[0] <= self.cycle
            dut.cpl.value = int(pulse)
            await ReadOnly()
            fire = value_of(dut.req_valid) and value_of(dut.req_ready)
            if pulse:
                self.due.pop(0)
                self.out -= 1
            if fire:
                self.out += 1
                self.due.append(max(self.due[-1] + 1 if self.due else 0,
                                    self.cycle + self.delay()))
            assert 0 <= self.out <= MAX_OUT, f"{self.out} outstanding, limit {MAX_OUT}"
            self.peak = max(self.peak, self.out)
            await FallingEdge(dut.clk)


def _reads(r):
    top = 1 << min(ADDR_W, 20)
    beat_addr = [PAGE - BEAT, 0, PAGE - 2 * BEAT, r.randrange(0, top, BEAT)]
    lens = [0, 1, MAXB - 1, MAXB, MAXB + 1, 3 * PAGE // BEAT + 5, r.randint(1, 4 * MAXB)]
    out = [(beat_addr[i % len(beat_addr)], n) for i, n in enumerate(lens)]
    out += [(r.randrange(0, top, BEAT), r.randint(0, 3 * MAXB)) for _ in range(20)]
    out.append(((1 << ADDR_W) - BEAT, 2))  # the address wraps like the model's
    return [(a, min(n, (1 << LEN_W) - 1)) for a, n in out]


async def _job(dut, bench, reads, r, idle_p, stall_p):
    want = [q for a, n in reads for q in cut(a, n)]
    tx = cocotb.start_soon(bench.send("cmd", [{"addr": a, "beats": n} for a, n in reads],
                                      idle_p=idle_p, rng=r))
    got, rx = await bench.receive("req", len(want), fields=("addr", "beats"),
                                  stall_p=stall_p, rng=r)
    stamps = await tx
    assert [(g["addr"], g["beats"]) for g in got] == want
    return stamps, rx


async def _drain(dut, comp):
    for _ in range(1000):
        await ReadOnly()
        if value_of(dut.idle):
            await FallingEdge(dut.clk)
            return
        await FallingEdge(dut.clk)
    raise AssertionError(f"not idle: {comp.out} outstanding")


@cocotb.test(timeout_time=5, timeout_unit="ms")  # a stuck handshake fails, not hangs
async def requests_match_golden_under_the_limit(dut):
    bench = Bench(dut)
    await bench.start(idle={"cmd_valid": 0, "cmd_addr": 0, "cmd_beats": 0, "req_ready": 0,
                            "cpl": 0})
    assert value_of(dut.idle) == 1 and value_of(dut.req_valid) == 0
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 7 + MAXB)
    slow = Completer(dut, lambda: r.randint(2, 12))
    task = cocotb.start_soon(slow.run())
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.0), (0.5, 0.0)):
        await _job(dut, bench, _reads(r), r, idle_p, stall_p)
        await _drain(dut, slow)
    assert slow.peak == MAX_OUT, f"the limit never bound (peak {slow.peak})"
    task.cancel()
    dut.cpl.value = 0
    await FallingEdge(dut.clk)
    # completions every cycle at once: one request per cycle, the first one cycle after
    # its command
    fast = Completer(dut, lambda: 0)
    task = cocotb.start_soon(fast.run())
    reads = [(0, 8 * MAXB)]
    tx, rx = await _job(dut, bench, reads, r, 0.0, 0.0)
    n = len(cut(*reads[0]))
    if MAX_OUT > 1:
        assert rx[0] - tx[0] == 1 and rx[-1] - rx[0] == n - 1, "not one request per cycle"
    await _drain(dut, fast)
    task.cancel()
    report(cycles=rx[-1] - tx[0] + 1, elems=n, vectors=n, latency_cycles=rx[0] - tx[0])
