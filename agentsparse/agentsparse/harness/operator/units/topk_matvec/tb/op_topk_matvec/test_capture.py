"""Full-size replay of real frames through op_topk_matvec (N_IN 5632, N_OUT 2048): the
activations and the whole weight from ``full_layer.py`` (``ASP_TKM_CAPTURE``), one call
of ``ASP_TKM_FRAMES`` frames per configuration in ``ASP_TKM_RUNS`` (a JSON list of
``{"K": k, "DENSE": d, "memory": "ideal" | "hbm"}``). Output and requests are checked
bit for bit against model/tkm.py::call; under the ideal memory the call's cycles must
equal model/tkm.py::call_cycles. ``hbm`` is a request/response stand-in with the
calibrated constants of the site card's port (at most 17 requests outstanding, 86 cycles
round trip plus 0..8 of jitter; harness README "Calibration source"), not the AXI
memory model itself. Measured cycles go to ``ASP_TKM_REPORT`` (JSON lines)."""

import json
import os

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge
from test_op_topk_matvec import BASE, IDLE, LAT, Call, check, stream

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


@cocotb.test()
async def capture_frames_bit_exact(dut):
    await clock_and_reset(dut, IDLE)
    attach(dut, streams=["in", "out"], reqrsp={"max_burst": MP["MAX_BURST"],
                                               "page_bytes": MP["PAGE_BYTES"],
                                               "beat_bytes": MP["BEAT_BYTES"]})
    data = np.load(os.environ["ASP_TKM_CAPTURE"])
    frames = int(os.environ.get("ASP_TKM_FRAMES", "4"))
    xs = [np.asarray(x, dtype=np.int64) for x in data["x"][:frames]]
    w = np.asarray(data["w"], dtype=np.int64)
    mem_image = weight_memory(w, BASE)
    report = os.environ.get("ASP_TKM_REPORT")
    for run in json.loads(os.environ["ASP_TKM_RUNS"]):
        cfg = tkm.cfg_user(run["K"], run["DENSE"], P)
        ideal = run["memory"] == "ideal"
        n = run.get("frames", frames)
        mem = Memory(mem_image, LAT if ideal else (86, 94), None if ideal else 17)
        env = Env(dut, seed=run["K"], source=stream(xs[:n]), memory=mem,
                  hooks=[Call(n, cfg)])
        budget = n * (P["N_IN"] * tkm.col_beats(P, MP) * 2 + 20000)
        await env.run(budget, until=lambda e: bool(e.dones))
        check(env, xs[:n], w, cfg, ideal, f"{run}")
        lasts = [env.out_cycles[i] for i in env.lasts]
        rec = {**run, "frames": n, "cycles": env.dones[0], "frame_last_cycles": lasts,
               "periods": [b - a for a, b in zip(lasts, lasts[1:], strict=False)],
               "requests": len(mem.reqs), "beats": mem.beats, "bit_exact": True,
               "model_ideal_cycles": tkm.call_cycles(xs[:n], cfg, P, MP, LAT),
               "formula_period": tkm.frame_cycles_formula(
                   tkm.mode(cfg, P)[0] if not tkm.mode(cfg, P)[1] else P["N_IN"], P, MP,
                   LAT if ideal else 90)}
        if report:
            with open(report, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        await RisingEdge(dut.clk)
