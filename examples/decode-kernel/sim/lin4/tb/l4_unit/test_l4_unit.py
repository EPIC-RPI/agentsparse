"""cocotb test of hw/rtl/l4_unit.sv against model/l4_unit.py::run, driven by the stream
harness's source and consumer in every mode, the protocol monitor on both streams: the
harness jobs of every test point."""

import sys
from pathlib import Path

import cocotb
from cocotb.triggers import RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import POINTS, U, l4  # noqa: E402

UNIT_POINTS = POINTS + [                       # frames with no weight words (S1)
    {"shape": "toyB_qkv", "rows": 6, "bad": "no_w", "seed": 30},
    {"shape": "toyB_qkv", "rows": 9, "seed": 31},
    {"shape": "toyD_down", "rows": 4, "bad": "x_hdr", "seed": 32},
    {"shape": "toyB_head", "rows": 6, "bad": "no_w", "count": "off", "seed": 33},
    {"shape": "toyD_qkv", "rows": 7, "seed": 34},
    # REVISED K1: refused runs that read their whole frame, each followed by a good run.
    # At full rate: the harness's source stops at out_last, and a run that ends by count
    # drops its frame's rest after its last row's word is under way (a framework limitation noted by the study)
    {"shape": "toyB_qkv", "rows": 6, "count": "short", "seed": 35, "_src": "full"},
    {"shape": "toyB_qkv", "rows": 6, "seed": 36},
    {"shape": "toyB_gu", "rows": 6, "count": "zero", "bad": "no_w", "seed": 37,
     "_src": "full"},
    {"shape": "toyB_gu", "rows": 6, "seed": 38},
    {"shape": "toyB_o", "rows": 6, "count": "zero", "seed": 39, "_src": "full"},
    {"shape": "toyB_o", "rows": 6, "seed": 40},
]

from agentsparse.harness.stream.model import config as st_config  # noqa: E402
from agentsparse.harness.stream.tb.common import StreamEnv, start_clock_and_reset  # noqa: E402

HP = st_config.params({k: l4.P[k] for k in ("IN_W", "OUT_W", "CFG_W")})
MODES = [("full", "sink"), ("pattern", "throttled"), ("random", "check")]


@cocotb.test()
async def unit_matches_golden(dut):
    await start_clock_and_reset(dut)
    mon = None
    n = 0
    for k, pt in enumerate(UNIT_POINTS):
        src, con = MODES[k % len(MODES)]
        if pt.get("_src"):
            src, con = pt["_src"], "sink"
        j = U.job(pt, HP)
        dut.cfg_user.value = j.cfg_user
        env = StreamEnv(dut, j.words, source=src, consumer=con, seed=k)
        mon = mon or env.watch()
        await env.run()
        assert env.out == U.run(j.words, HP, j.cfg_user), (pt, src, con)
        assert env.lasts == [len(j.expected) - 1]
        n += len(j.expected)
        await RisingEdge(dut.clk)
    mon.check()
