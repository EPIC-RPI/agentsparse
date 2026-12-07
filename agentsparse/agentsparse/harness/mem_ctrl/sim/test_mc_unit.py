"""cocotb test: memory-path units in front of the model controller (rtl/mc_sim_top.sv),
against the DRAM device model and its timing checker; one result per job.

Driven by ``sim/run.py::simulate`` through ``ASP_MC_SPEC``: ``{"params": {...}, "jobs":
[{"unit", "point", "job_ref", "slot_cfg", "port", "rd_golden"}], "out": "results.json"}``.
Each job is the unit's own memory-path Job (``host/protocol.py::build_job``): its image is
loaded into the device at the channel's address 0, its side table answers ``tbl_addr``,
and its golden output is passed through the read slot's golden function (the controller's
slot transforms every beat the unit reads). ``port`` = ``"u280"`` lets the consumer take
one output beat every third cycle: the site card's 300 MHz kernel port beside a 900 MHz
memory clock (otherwise the consumer is always ready).
"""

import importlib.util
import json
import os
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model import config, counters, rd_mask
from agentsparse.harness.mem_ctrl.sim.env import read_counters, start
from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config as mp_config

SPEC = json.loads(Path(os.environ["ASP_MC_SPEC"]).read_text()) if "ASP_MC_SPEC" in os.environ \
    else {}
PORT_EVERY = {"u280": 3, None: 1, "full": 1}  # consumer takes a beat every N cycles
BASE = 0  # the job's data at channel address 0 (16 KiB aligned, like a card buffer)
LAT_BINS = 32  # latency histogram bin width in cycles


def expected_output(job, cfg, p, spec):
    """The unit's golden output with every beat passed through the read slot's golden
    function: a study's (``rd_golden`` = ``"file.py::function"``), the reference unit's,
    or none (the pass-through)."""
    ref = spec.get("rd_golden")
    if ref:
        path, _, name = ref.partition("::")
        mod_spec = importlib.util.spec_from_file_location("rd_golden", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        bb = p["BEAT_BYTES"]
        return b"".join(getattr(mod, name)(job.expected[i:i + bb], cfg, p)
                        for i in range(0, len(job.expected), bb))
    if p["RD_SLOT"] == "mc_rd_mask":
        return rd_mask.mask_stream(job.expected, cfg, p)
    return job.expected


def _quantile(xs, q):
    if not xs:
        return 0
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


async def one(dut, drv, job, spec, p, mp):
    d = dut
    cfg = int(spec.get("slot_cfg", 0))
    every = PORT_EVERY[spec.get("port")]
    drv.dev.data.clear()
    drv.dev.load(BASE, job.image)
    d.slot_cfg.value = cfg
    d.cnt_clear.value = 1
    await RisingEdge(d.clk)
    d.cnt_clear.value = 0
    d.cfg_base.value, d.cfg_len.value, d.cfg_user.value = BASE, job.cfg_len, job.cfg_user
    d.start.value = 1
    out, req_cycles, last_cycles = [], [], []
    cyc, busy, tbl_next, done = 0, None, 0, False
    limit = 400 * max(1, len(job.image) // mp["BEAT_BYTES"]) + 100000
    while not done and cyc < limit:
        d.tbl_data.value = tbl_next
        d.out_ready.value = int(cyc % every == every - 1)
        await ReadOnly()
        a = int(d.tbl_addr.value)
        tbl_next = job.table[a] if a < len(job.table) else 0
        u = d.u_ctrl
        if int(u.req_valid.value) and int(u.req_ready.value):
            req_cycles.append(cyc)
        if int(u.rsp_valid.value) and int(u.rsp_ready.value) and int(u.rsp_last.value):
            last_cycles.append(cyc)
        if int(d.out_valid.value) and int(d.out_ready.value):
            out.append(int(d.out_data.value).to_bytes(mp["OUT_BYTES"], "little"))
        if int(d.done.value):
            done, busy = True, cyc
        await RisingEdge(d.clk)
        d.start.value = 0
        cyc += 1
    cnt = read_counters(dut, p)
    want = expected_output(job, cfg, p, spec)
    got = b"".join(out)
    lat = [b - a for a, b in zip(req_cycles, last_cycles, strict=False)]
    ts = drv.ts
    cycles = busy or cyc
    beats = len(got) // mp["BEAT_BYTES"]
    res = {
        "unit": job.unit, "point": job.point, "slot_cfg": cfg, "port": spec.get("port"),
        "bit_exact": done and got == want, "done": done, "cycles": cycles,
        "beats": beats, "requests": len(req_cycles), "counters": cnt,
        "derived": counters.derived(cnt, cycles, p, ts.tck_ps),
        "port_efficiency": beats / cycles if cycles else 0.0,
        "port_efficiency_card": beats * every / cycles if cycles else 0.0,
        "latency": {"mean": sum(lat) / len(lat) if lat else 0.0, "p50": _quantile(lat, 0.5),
                    "p95": _quantile(lat, 0.95), "max": max(lat, default=0),
                    "bins": LAT_BINS,
                    "hist": [sum(1 for x in lat if k * LAT_BINS <= x < (k + 1) * LAT_BINS)
                             for k in range(max(lat, default=0) // LAT_BINS + 1)]},
        "refreshes": drv.dev.refs,
    }
    if not res["bit_exact"]:
        res["mismatch"] = ("did not finish" if not done else
                           f"output differs ({len(got)} bytes, want {len(want)})")
    return res


@cocotb.test()
async def run_jobs(dut):
    p = config.params(SPEC.get("params"))
    mp = mp_config.params({"BEAT_W": p["BEAT_W"], "MAX_BURST": p["MAX_BURST"],
                           "TAG_W": p["TAG_W"]})
    drv = await start(dut, p, idle={"start": 0, "out_ready": 0, "slot_cfg": 0, "tbl_data": 0,
                                    "cfg_base": 0, "cfg_len": 0, "cfg_user": 0})
    results = []
    for spec in SPEC["jobs"]:
        job = protocol.build_job(spec["unit"], spec.get("point", {}), mp, spec.get("job_ref"))
        res = await one(dut, drv, job, spec, p, mp)
        res.update({k: spec[k] for k in ("role", "variant", "pair") if k in spec})
        results.append(res)
        for _ in range(8):
            await RisingEdge(dut.clk)
    Path(SPEC["out"]).write_text(json.dumps({"results": results}, indent=1))
    bad = [r for r in results if not r["bit_exact"]]
    assert not bad, f"{len(bad)} job(s) not bit-exact: {bad[0].get('mismatch')}"
