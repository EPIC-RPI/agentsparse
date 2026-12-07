"""cocotb test of rtl/op_dense_small.sv: each call's output equals
model/dense_small.py::dense_small (with and without the bias operand, several frames,
N_IN from 32 to 160, cfg_frames = 0), its resident requests equal
model/dense_small.py::requests in order, one done per call, under random input gaps,
response latency and back-pressure; the protocol monitor on the streams and the
request/response port."""

import cocotb
import numpy as np

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb.common import P, SlotEnv, start_clock_and_reset

LOW = ("start", "in_valid", "out_ready", "req_ready", "rsp_valid")
W_BASE, B_BASE = 0x4000_0000 + 4096 - 96, 0x5000_0040


@cocotb.test()
async def dense_small_matches_golden(dut):
    await start_clock_and_reset(dut, low=LOW)
    mon = attach(dut, streams=["in", "out"], reqrsp={"max_burst": P["MAX_BURST"],
                 "page_bytes": P["PAGE_BYTES"], "beat_bytes": P["BEAT_BYTES"]})
    bb = P["BEAT_BYTES"]
    rng = np.random.default_rng(3)
    for k, (frames, n_in, bias) in enumerate([(1, 32, False), (3, 64, True), (0, 64, True),
                                              (2, 160, True), (4, 96, False)]):
        x = rng.integers(-128, 128, (frames, n_in), dtype=np.int8)
        w = rng.integers(-128, 128, (32, n_in), dtype=np.int8)
        b = rng.integers(-2**31, 2**31, 32).astype(np.int32)
        mem = {}
        wb = w.T.copy().tobytes()
        for i in range(0, len(wb), bb):
            mem[W_BASE + i] = wb[i:i + bb]
        for i in range(0, 128, bb):
            mem[B_BASE + i] = b.tobytes()[i:i + bb]
        beats = feed.frames(x.tobytes(), n_in, bb) if frames else []
        env = SlotEnv(dut, beats, mem, seed=k, p_in=0.5, p_req=0.6, p_out=0.6)
        await env.start(frames, ds.cfg_user(n_in, bias, P), [0, W_BASE, B_BASE, 0],
                        [len(x.tobytes()), len(wb), 128 if bias else 0, 0])
        await env.run()
        want = ds.dense_small(x, w, b if bias else None).astype("<i4").tobytes()
        assert b"".join(env.out) == want, f"call {k}: output"
        assert env.reqs == ds.requests(n_in, frames, bias, W_BASE, B_BASE, P), f"call {k}"
        assert env.lasts == [4 * i + 3 for i in range(frames)] and env.dones == 1
    mon.check()
