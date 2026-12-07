"""cocotb test of hw/rtl/tkm_fetch.sv: requests and output beats from
model/tkm.py::fetch_frame for one column, every column and random selections, three
frames in a row, under an ideal memory and under random latency, stalled requests, gaps
in the responses and a throttled consumer. The testbench plays tkm_back's part: go,
counting col_end, drain_go once the MAC is idle, draining until drain_done."""

import random

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    MP,
    Env,
    Memory,
    P,
    clock_and_reset,
    weight_memory,
)

BASE = 0x1_0000_0000


class Back:
    def __init__(self, sel, p_sel, seed):
        self.sel, self.n = list(sel), len(sel)
        self.p_sel, self.rng = p_sel, random.Random(seed)
        self.offered = False
        self.cols = 0
        self.state = "go"
        self.finished = False

    def drive(self, env):
        d = env.dut
        d.base.value = BASE
        d.go.value = int(self.state == "go")
        d.drain_go.value = int(self.state == "drain_go")
        d.draining.value = int(self.state == "draining")
        if not self.offered and self.sel and self.rng.random() < self.p_sel:
            self.offered = True
        d.sel_valid.value = int(self.offered)
        if self.offered:
            d.sel_idx.value, d.sel_x.value = self.sel[0][0], self.sel[0][1] & 0xFF

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.sel_ready.value):
            self.sel.pop(0)
            self.offered = False
        self.cols += int(d.col_end.value)
        if self.state == "go":
            self.state = "run"
        elif self.state == "run" and self.cols == self.n and int(d.mac_idle.value):
            self.state = "drain_go"
        elif self.state == "drain_go":
            self.state = "draining"
        elif self.state == "draining" and int(d.drain_done.value):
            self.state, self.finished = "idle", True


@cocotb.test()
async def fetch_matches_golden(dut):
    await clock_and_reset(dut, {"go": 0, "drain_go": 0, "draining": 0, "sel_valid": 0,
                                "req_ready": 0, "rsp_valid": 0, "out_ready": 0})
    attach(dut, streams=["out"], reqrsp={"max_burst": MP["MAX_BURST"],
                                         "page_bytes": MP["PAGE_BYTES"],
                                         "beat_bytes": MP["BEAT_BYTES"]})
    rng = np.random.default_rng(9)
    n, m = P["N_IN"], P["N_OUT"]
    w = rng.integers(-128, 128, (m, n))
    mem = weight_memory(w, BASE)
    frames = [[0], list(range(n)), sorted(rng.choice(n, n // 5, replace=False))]
    for env_kw in ({"latency": 3}, {"latency": (1, 30), "p_req": 0.5, "p_rsp": 0.6,
                                     "p_out": 0.5, "p_sel": 0.5}):
        for f, cols in enumerate(frames):
            sel = [(int(i), int(rng.integers(-128, 128))) for i in cols]
            back = Back(sel, env_kw.get("p_sel", 1.0), f)
            env = Env(dut, seed=f, memory=Memory(mem, env_kw["latency"]),
                      p_req=env_kw.get("p_req", 1.0), p_rsp=env_kw.get("p_rsp", 1.0),
                      p_out=env_kw.get("p_out", 1.0), hooks=[back])
            await env.run(200 * len(sel) * tkm.col_beats(P, MP) + 2000,
                          until=lambda e, b=back: b.finished)
            want_reqs, want_out = tkm.fetch_frame(sel, w, BASE, P, MP)
            assert [(a, b) for a, b, _ in env.memory.reqs] == want_reqs, f"frame {f}"
            assert env.out == want_out, f"frame {f}: output"
            assert env.lasts == [len(want_out) - 1]
            await RisingEdge(dut.clk)
