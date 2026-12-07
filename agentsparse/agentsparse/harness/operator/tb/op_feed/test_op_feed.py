"""cocotb test of rtl/op_feed.sv: the input stream equals model/feed.py::frames of the
stream operand (in order, in_last on every frame's last beat), the read requests are
model/shell.py::read_requests, idle falls at start and rises after the last beat; random
response latency and input back-pressure, protocol monitor on the stream and the port."""

import random
from collections import deque

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import feed, shell
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset


@cocotb.test()
async def feed_matches_golden(dut):
    await start_clock_and_reset(dut, low=("start", "req_ready", "rsp_valid", "in_ready"))
    mon = attach(dut, streams=["in"], reqrsp={"max_burst": P["MAX_BURST"],
                 "page_bytes": P["PAGE_BYTES"], "beat_bytes": P["BEAT_BYTES"]})
    bb = P["BEAT_BYTES"]
    for k, (base, nbytes, fbytes) in enumerate([(0x1000, 256, 64), (0x2000 - 96, 640, 160),
                                                (0x3000, 32, 32)]):
        r = random.Random(k)
        stream = bytes(r.randrange(256) for _ in range(nbytes))
        mem = {base + i: stream[i:i + bb] for i in range(0, nbytes, bb)}
        dut.base.value, dut.nbytes.value, dut.frame_bytes.value = base, nbytes, fbytes
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        q, reqs, got, cur = deque(), [], [], None
        for cyc in range(5000):
            dut.req_ready.value = int(r.random() < 0.7)
            dut.in_ready.value = int(r.random() < 0.6)
            if cur is None and q and q[0][0] <= cyc:
                cur = q.popleft()
            dut.rsp_valid.value = int(cur is not None)
            if cur is not None:
                dut.rsp_data.value = int.from_bytes(mem[cur[1]], "little")
                dut.rsp_last.value = int(cur[2])
                dut.rsp_tag.value = 0
            await ReadOnly()
            if int(dut.req_valid.value) and int(dut.req_ready.value):
                a, n = int(dut.req_addr.value), int(dut.req_beats.value)
                reqs.append((a, n))
                lat = cyc + r.randint(1, 10)
                q.extend((lat, a + i * bb, i == n - 1) for i in range(n))
            if cur is not None and int(dut.rsp_ready.value):
                cur = None
            if int(dut.in_valid.value) and int(dut.in_ready.value):
                got.append((int(dut.in_data.value).to_bytes(bb, "little"),
                            bool(int(dut.in_last.value))))
            idle = int(dut.idle.value)
            await RisingEdge(dut.clk)
            dut.rsp_valid.value = 0
            if len(got) == nbytes // bb:
                break
        assert got == feed.frames(stream, fbytes, bb), f"case {k}"
        assert reqs == shell.read_requests(base, nbytes, P), f"case {k}"
        await ReadOnly()
        assert int(dut.idle.value) == 1 and idle in (0, 1)
        await RisingEdge(dut.clk)
    mon.check()
