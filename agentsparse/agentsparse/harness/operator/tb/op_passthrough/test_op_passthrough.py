"""cocotb test of rtl/op_passthrough.sv: every call's output frames equal
model/passthrough.py::passthrough of its input frames, out_last on each frame's last beat,
one done per call (cfg_frames = 0 included), under random gaps and back-pressure, with the
protocol monitor on both streams."""

import cocotb
import numpy as np

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import feed, passthrough
from agentsparse.harness.operator.tb.common import P, SlotEnv, start_clock_and_reset

LOW = ("start", "in_valid", "out_ready", "req_ready", "rsp_valid")


@cocotb.test()
async def passthrough_matches_golden(dut):
    await start_clock_and_reset(dut, low=LOW)
    mon = attach(dut, streams=["in", "out"])
    bb = P["BEAT_BYTES"]
    rng = np.random.default_rng(1)
    for k, (frames, n) in enumerate([(1, 32), (3, 64), (0, 32), (5, 96), (2, 32)]):
        x = rng.integers(-128, 128, (frames, n), dtype=np.int8)
        beats = feed.frames(x.tobytes(), n, bb) if frames else []
        env = SlotEnv(dut, beats, {}, seed=k, p_in=0.6, p_out=0.5)
        await env.start(frames, 0, [0] * P["N_OPND"], [0] * P["N_OPND"])
        await env.run()
        want = passthrough.passthrough(x).tobytes()
        assert b"".join(env.out) == want, f"call {k}: output"
        assert env.lasts == [i * (n // bb) + n // bb - 1 for i in range(frames)], f"call {k}"
        assert env.dones == 1 and env.reqs == []
    mon.check()
