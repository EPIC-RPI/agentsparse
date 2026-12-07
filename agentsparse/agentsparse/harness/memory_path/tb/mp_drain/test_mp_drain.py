"""cocotb test of rtl/mp_drain.sv: write bursts from model/drain.py::write_bursts and the
memory image from model/drain.py::memory_after, with random input gaps and random AW/W
readiness, for several stream lengths (shorter than, equal to and longer than a burst).
The input keeps the stream contract: a word offered and refused stays offered, unchanged,
until taken (the live checker of the buffer's push side fails a bench that withdraws it).
The longest stream drains with W ready in 0.3 of the cycles, so the buffer fills at the
256-bit point too. Each length logs how often the input was refused and in_ready was low
(``stimulus:`` lines), so a test can see that back-pressure was reached."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import drain
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset

OUT = 0x1_8000_0000


@cocotb.test()
async def drain_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(7)
    bb = P["BEAT_BYTES"]
    for name in ("start", "in_valid", "m_awready", "m_wready", "m_bvalid"):
        getattr(dut, name).value = 0
    dut.out_base.value = OUT
    for n in (1, P["MAX_BURST"], 3 * P["MAX_BURST"] + 5, 200):
        stream = rng.randbytes(n * bb)
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        aws, mem, cur, b_owed, sent = [], {}, None, 0, 0
        offered = False  # a word is on the input, not yet taken
        # the longest stream drains slowly, so the buffer fills at the 256-bit point too
        w_ready_p = 0.3 if n == 200 else 0.7
        refused = ready_low = 0
        for _ in range(60 * n + 200):
            if not offered:  # a refused word stays offered (sent is unchanged: same word)
                offered = sent < n and rng.random() < 0.6
            dut.in_valid.value = int(offered)
            if sent < n:
                dut.in_data.value = int.from_bytes(stream[sent * bb:(sent + 1) * bb], "little")
                dut.in_last.value = int(sent == n - 1)
            dut.m_awready.value = int(rng.random() < 0.5)
            dut.m_wready.value = int(rng.random() < w_ready_p)
            b_offer = b_owed > 0 and rng.random() < 0.5
            dut.m_bvalid.value = int(b_offer)
            await ReadOnly()
            all_in = sent == n  # every beat was pushed in an earlier cycle
            ready_low += not int(dut.in_ready.value)
            if offered and int(dut.in_ready.value):
                sent += 1
                offered = False
            elif offered:
                refused += 1
            if int(dut.m_awvalid.value) and int(dut.m_awready.value):
                aws.append([int(dut.m_awaddr.value), int(dut.m_awlen.value) + 1])
                if cur is None:
                    cur = [aws[-1][0], 0, aws[-1][1], len(aws) - 1]
            if int(dut.m_wvalid.value) and int(dut.m_wready.value):
                if cur is None:
                    cur = [aws[0][0], 0, aws[0][1], 0]
                mem[cur[0] + cur[1] * bb] = int(dut.m_wdata.value).to_bytes(bb, "little")
                cur[1] += 1
                assert int(dut.m_wlast.value) == (cur[1] == cur[2]), "WLAST position"
                if cur[1] == cur[2]:
                    b_owed += 1
                    nxt = cur[3] + 1
                    cur = [aws[nxt][0], 0, aws[nxt][1], nxt] if nxt < len(aws) else None
            if b_offer:
                b_owed -= 1
            idle = int(dut.idle.value)
            await RisingEdge(dut.clk)
            if all_in and idle and b_owed == 0:
                break
        dut._log.info(f"stimulus: n={n} refused={refused} ready_low={ready_low}")
        assert [tuple(a) for a in aws] == drain.write_bursts(n, P, OUT), f"n={n}: bursts"
        assert mem == drain.memory_after(stream, P, OUT), f"n={n}: memory"
