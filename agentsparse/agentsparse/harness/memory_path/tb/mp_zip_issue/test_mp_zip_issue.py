"""cocotb test of rtl/mp_zip_issue.sv against model/zip2.py::issue: per tag, the requests
in order; and every stream's beats requested and not yet released stay within
model/zip2.py::credit_limit. The testbench releases a stream's beats at random once
requested (what mp_zip2's FIFOs do), with random request back-pressure."""

import json
import os
import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import zip2
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset

BASE = 0x4_0000_0000
CASES = [(2, 300, 0, None), (4, 200, 16, 7), (1, 50, 0, None), (2, 129, 40, 1),
         (4, 0, 0, None)]  # streams, beats per stream, credit, stride pages


@cocotb.test()
async def issue_matches_golden(dut):
    await start_clock_and_reset(dut)
    s_max = json.loads(os.environ.get("ASP_TB_MODULE_PARAMS", "{}")).get("S", 4)
    for k, (streams, n, credit, stride) in enumerate(CASES):
        if streams > s_max:
            continue
        rng = random.Random(30 + k)
        if stride is None:
            stride = -(-n * P["BEAT_BYTES"] // P["PAGE_BYTES"])
        user = zip2.cfg_user(streams, {**P, "OUT_BEATS": 1}, credit, stride)
        dut.cfg_base.value, dut.cfg_len.value = BASE, n
        dut.log2s.value = user & 3
        dut.credit.value = credit
        dut.stride.value = stride
        dut.pop.value = 0
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        limit = zip2.credit_limit(credit, P)
        held = [0] * s_max  # beats requested, not yet released
        got: dict[int, list] = {}
        for _ in range(60 * n + 200):
            pops = [s for s in range(s_max) if held[s] and rng.random() < 0.4]
            dut.pop.value = sum(1 << s for s in pops)
            dut.req_ready.value = int(rng.random() < 0.6)
            await ReadOnly()
            for s in pops:
                held[s] -= 1
            if int(dut.req_valid.value) and int(dut.req_ready.value):
                t, a, b = int(dut.req_tag.value), int(dut.req_addr.value), int(
                    dut.req_beats.value)
                got.setdefault(t, []).append((a, b))
                held[t] += b
                assert held[t] <= limit, f"case {k}: stream {t} over its credit"
            await RisingEdge(dut.clk)
        want = {t: r for t, r in zip2.issue(n, streams, stride, P, BASE).items() if r}
        assert got == want, f"case {k}: per-tag requests"
