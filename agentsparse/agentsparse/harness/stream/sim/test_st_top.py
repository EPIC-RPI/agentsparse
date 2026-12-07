"""cocotb test module: run a list of jobs through the generated ``st_top`` (one unit and the
wrapper) and write one result per run.

Driven by ``sim/run.py`` through ``ASP_ST_SPEC`` (a JSON file): ``{"params": {...},
"unit": ..., "runs": [{"index", "job_ref", "point", "as_baseline", "source", "consumer",
"source_pattern", "source_prob", "throttle", "ready_prob", "seed"}], "out": ...}``. Each
run's expected values come from the unit's golden model (its ``job`` function), never from
this file. The protocol monitor watches both streams of every run.
"""

import json
import os
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.stream.host import protocol
from agentsparse.harness.stream.model import config
from agentsparse.harness.stream.tb.common import StreamEnv, start_clock_and_reset

_SPEC_FILE = os.environ.get("ASP_ST_SPEC")
SPEC = json.loads(Path(_SPEC_FILE).read_text()) if _SPEC_FILE else {}
TRAFFIC = ("source", "consumer", "source_pattern", "source_prob", "throttle", "ready_prob")


async def one(dut, mon, run, p):
    job = protocol.run_job(run, p)
    dut.cfg_user.value = job.cfg_user
    seen = len(mon.violations)
    await RisingEdge(dut.clk)
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    env = StreamEnv(dut, job.words, seed=int(run.get("seed", 0)),
                    **{k: run[k] for k in TRAFFIC if run.get(k) is not None})
    await env.run()
    await ReadOnly()
    done = int(dut.done.value)
    raw = int(dut.counters.value)
    mask = (1 << p["CNT_W"]) - 1
    counters = {n: (raw >> (p["CNT_W"] * k)) & mask for k, n in enumerate(config.COUNTERS)}
    res = protocol.judge(job, {"counters": counters, "checksum": int(dut.checksum.value)},
                         p, out=env.out, lasts=env.lasts)
    if not done:
        res["bit_exact"] = False
        res["mismatches"].append("done did not pulse the cycle after the out_last handshake")
    res["protocol_violations"] = [str(v) for v in mon.violations[seen:]]
    res["sim_cycles"] = env.cycles
    await RisingEdge(dut.clk)
    return res


@cocotb.test()
async def run_spec(dut):
    p = config.params(SPEC.get("params"))
    await start_clock_and_reset(dut)
    mon = attach(dut, streams=["in", "out"], strict=False)  # judged per run, below
    results = []
    for run in SPEC["runs"]:
        res = await one(dut, mon, run, p)
        res.update(index=run["index"], role=run["role"], paired=run.get("paired", False),
                   traffic={k: run[k] for k in TRAFFIC if run.get(k) is not None})
        results.append(res)
    with open(SPEC["out"], "w") as fh:
        json.dump({"params": p, "unit": SPEC["unit"], "results": results}, fh, indent=1)
    bad = [r for r in results if not r["bit_exact"] or r["protocol_violations"]]
    assert not bad, (f"{len(bad)} run(s) failed: "
                     f"{bad[0]['mismatches'] or bad[0]['protocol_violations'][:3]}")
