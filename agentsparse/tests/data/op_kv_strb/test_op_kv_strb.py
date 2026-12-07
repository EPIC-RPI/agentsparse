"""cocotb test of op_kv_strb alone in the harness's unit environment with a write port
(``tb.common.WritePort``): requests and beats taken with gaps, bursts acknowledged late,
a read memory with random latency serving the image the writes go into; every output
frame from ``kv_strb_model.golden`` and the image after the call from
``kv_strb_model.golden_resident``."""

import cocotb
import numpy as np
from kv_strb_model import BB, FULL, frame, golden, golden_resident

from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb.common import (
    IDLE,
    FixedMemory,
    OperatorUnitEnv,
    StreamSource,
    WritePort,
    start,
)

IMG_BASE = 0x4000_0000


@cocotb.test()
async def appends_with_strobes_match_golden(dut):
    await start(dut, IDLE)
    rng = np.random.default_rng(7)
    for seed in range(3):
        img = rng.integers(0, 256, 64 * BB, dtype=np.uint8)
        rows = []
        for k in range(6):
            tok = rng.integers(0, 256, BB, dtype=np.uint8).tobytes()
            strb = int(rng.integers(0, FULL + 1)) if k % 2 else None
            rows.append(frame(0, 8 + k % 4, data=tok, strb=strb))
            rows.append(frame(1, 8, 4))
        x = np.stack(rows)
        image = {IMG_BASE + i: img.tobytes()[i:i + BB] for i in range(0, img.size, BB)}
        wp = WritePort(image, seed, p_req=0.5, p_data=0.6, ack=(1, 25))
        mem = FixedMemory(image, BB, latency=(1, 20), p_req=0.7, p_rsp=0.7, seed=seed)
        beats = feed.frames(x.tobytes(), 2 * BB, BB)
        src = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                           [last for _, last in beats])
        env = OperatorUnitEnv(dut, seed, source=src, memory=mem, write=wp, p_in=0.7,
                              p_out=0.5, out_bytes=BB)
        mon = env.attach_monitors()
        await env.call(len(x), 0, [0, IMG_BASE, 0, 0], [x.nbytes, img.size, 0, 0])
        mon.check()
        got = np.frombuffer(b"".join(env.out), dtype=np.uint8).reshape(len(x), BB)
        assert np.array_equal(got, golden(x, img)), "output frames differ from golden"
        after = np.frombuffer(b"".join(image[IMG_BASE + i] for i in range(0, img.size, BB)),
                              dtype=np.uint8)
        want = golden_resident(x, img)["img"]
        assert np.array_equal(after, want), "image differs from golden_resident"
        assert wp.requests == 6 and any(s != FULL for _, _, s in wp.writes)
