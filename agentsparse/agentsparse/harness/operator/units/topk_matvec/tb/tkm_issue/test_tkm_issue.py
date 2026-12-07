"""cocotb test of hw/rtl/tkm_issue.sv: the requests (address, beats, tag 0) from
model/tkm.py::column_requests and the column activations in selection order, for first,
last, repeated-neighbour and random columns, with gaps in the selections, a column FIFO
that refuses (credit exhausted) and a request port that stalls."""

import random

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    MP,
    Env,
    P,
    clock_and_reset,
    signed,
)

BASE = 0x4_0000_0000


class Ports:
    def __init__(self, sel, p_sel, p_col, p_req, seed):
        self.sel, self.p_sel, self.p_col, self.p_req = list(sel), p_sel, p_col, p_req
        self.rng = random.Random(seed)
        self.offered = False
        self.reqs, self.cols = [], []

    def drive(self, env):
        d = env.dut
        d.base.value = BASE
        if not self.offered and self.sel and self.rng.random() < self.p_sel:
            self.offered = True
        d.sel_valid.value = int(self.offered)
        if self.offered:
            d.sel_idx.value, d.sel_x.value = self.sel[0][0], self.sel[0][1] & 0xFF
        d.col_ready.value = int(self.rng.random() < self.p_col)
        d.req_ready.value = int(self.rng.random() < self.p_req)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.sel_ready.value):
            self.sel.pop(0)
            self.offered = False
        if int(d.col_valid.value) and int(d.col_ready.value):
            self.cols.append(signed(int(d.col_x.value), P["ACT_W"]))
        if int(d.req_valid.value) and int(d.req_ready.value):
            self.reqs.append((int(d.req_addr.value), int(d.req_beats.value),
                              int(d.req_tag.value)))


@cocotb.test()
async def issue_matches_golden(dut):
    await clock_and_reset(dut, {"sel_valid": 0, "col_ready": 0, "req_ready": 0})
    rng = np.random.default_rng(6)
    n = P["N_IN"]
    cases = [[0, 1, 2, n - 1], sorted(rng.choice(n, 20, replace=False)), list(range(n))]
    for case, cols in enumerate(cases):
        for p_sel, p_col, p_req in ((1.0, 1.0, 1.0), (0.5, 0.3, 0.6)):
            sel = [(int(i), int(rng.integers(-128, 128))) for i in cols]
            ports = Ports(sel, p_sel, p_col, p_req, case)
            env = Env(dut, seed=case, hooks=[ports])
            want = tkm.column_requests([i for i, _ in sel], BASE, P, MP)
            await env.run(40 * len(want) + 100,
                          until=lambda e, g=ports, w=want: len(g.reqs) == len(w))
            for _ in range(5):  # nothing more may follow
                await env.run(1)
            assert [(a, b) for a, b, _ in ports.reqs] == want, f"case {case}"
            assert {t for _, _, t in ports.reqs} == {0}
            assert ports.cols == [v for _, v in sel], f"case {case}: column activations"
            await RisingEdge(dut.clk)
