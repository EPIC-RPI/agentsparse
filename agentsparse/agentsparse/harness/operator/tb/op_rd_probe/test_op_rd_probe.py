"""cocotb test of rtl/op_rd_probe.sv: per frame, its requests are the bursts
model/rd_probe.py::addresses names (in order, at the image's base) and its output beat is
model/rd_probe.py::rd_probe of the image, one done per call (cfg_frames = 0 included),
under random request acceptance, response latency and back-pressure, with the protocol
monitors on both streams and the request/response rules."""

import cocotb
import numpy as np

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import rd_probe as rp
from agentsparse.harness.operator.tb.common import P, SlotEnv, start_clock_and_reset

LOW = ("start", "in_valid", "out_ready", "req_ready", "rsp_valid")
BASE = 0x40000
SPAN = 1 << 14


@cocotb.test()
async def rd_probe_matches_golden(dut):
    await start_clock_and_reset(dut, low=LOW)
    bb = P["BEAT_BYTES"]
    mon = attach(dut, streams=["in", "out"],
                 reqrsp={"max_burst": P["MAX_BURST"], "page_bytes": P["PAGE_BYTES"],
                         "beat_bytes": bb})
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, SPAN, dtype=np.uint8)
    mem = {BASE + i: img[i:i + bb].tobytes() for i in range(0, SPAN, bb)}
    calls = [[rp.sequential(4096)], [],
             [rp.scattered(SPAN, 16), rp.sequential(1024, offset=2048, beats=4),
              rp.descriptor(0, 0, bb)],
             [rp.scattered(SPAN, 24, page=256, offset=0), rp.sequential(512, beats=1)],
             [rp.sequential(8192, offset=4096)] * 2]
    for k, rows in enumerate(calls):
        x = np.stack(rows) if rows else np.zeros((0, bb), np.uint8)
        beats = [(r.tobytes(), True) for r in x]
        env = SlotEnv(dut, beats, mem, seed=k, p_in=0.6, p_req=0.6, p_out=0.5, max_lat=20)
        await env.start(len(x), 0, [0, BASE, 0, 0], [0, SPAN, 0, 0])
        await env.run()
        want = rp.rd_probe(x, img).tobytes() if len(x) else b""
        assert b"".join(env.out) == want, f"call {k}: output"
        reqs = [(BASE + int(a), b) for r in x for a, b in
                [(s, rp.addresses(r)[1]) for s in rp.addresses(r)[0]]]
        assert env.reqs == reqs, f"call {k}: requests"
        assert env.dones == 1 and env.lasts == list(range(len(x)))
    mon.check()
