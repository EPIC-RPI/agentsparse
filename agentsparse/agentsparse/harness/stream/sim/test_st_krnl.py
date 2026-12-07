"""cocotb test module: jobs through the memory-path kernel that holds stream units in
slots (``kernel.write_kernel``), against the calibrated memory model, with the protocol
monitor on every interface (``memory_path/sim/test_mp_krnl.py::monitors``: AXI master and AXI-Lite
channels, the datapath's request/response and output streams, every unit's
request/response and output streams, each slot's two stream-unit streams, and the FIFOs),
the full output stream compared as well as the checksum, and the memory-path job checks
(write region, POISON, idle before writes settle). ``write`` in the spec stresses the write
side; a job with ``reset_after`` resets the kernel mid-job (its outcome in ``resets``).

Driven by ``sim/kernel_run.py`` through ``ASP_ST_KSPEC``: ``{"mp_params", "units",
"jobs", "out"}``; jobs are memory-path jobs (``unit``, ``point``, ``mode``, ``job_ref``),
judged exactly as the memory-path simulation judges them (``memory_path.sim.
test_mp_krnl.one``), plus the monitor's verdict per job.
"""

import json
import os
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config
from agentsparse.harness.memory_path.sim import test_mp_krnl as mpk
from agentsparse.harness.memory_path.sim.env import AxiLiteMaster, AxiMemory, HandshakeCount
from agentsparse.harness.stream.host import protocol as st_protocol
from agentsparse.harness.stream.model import config as st_config
from agentsparse.harness.stream.model import status

_SPEC_FILE = os.environ.get("ASP_ST_KSPEC")
SPEC = json.loads(Path(_SPEC_FILE).read_text()) if _SPEC_FILE else {}
SLOT_JOB = "agentsparse.harness.stream.host.protocol::slot_job"
# a status-window counter -> the bench's own count at the slot's stream-unit ports
SLOT_COUNTED = {"in_beats": "in_fire", "in_stall_cycles": "in_stall",
                "out_beats": "out_fire", "out_stall_cycles": "out_stall"}


def slot_counts(dut, units):
    """Per stream slot, the bench's handshake count on its unit's ``s_in`` / ``s_out``."""
    out = {}
    for k, unit in enumerate(units):
        if unit.startswith("st_slot_"):
            scope = getattr(dut, f"u_unit{k}")
            out[k] = HandshakeCount(dut.ap_clk, {"in": (scope, "s_in_"),  # the job's last:
                                                 "out": (scope, "s_out_", "s_job_last")})
            cocotb.start_soon(out[k].run())
    return out


async def read_status(regs):
    """The selected slot's unit-side counters and checksum (model/status.py)."""
    magic = await regs.read(st_config.FIXED["STAT_BASE"])
    assert magic == st_config.FIXED["STAT_MAGIC"], f"status window magic {magic:#x}"
    counters = {n: await regs.read64(status.counter_offset(n)) for n in st_config.COUNTERS}
    return {"counters": counters, "checksum": await regs.read64(status.CHECKSUM)}


@cocotb.test()
async def run_spec(dut):
    p = config.params(SPEC.get("mp_params"))
    units = SPEC["units"]
    cocotb.start_soon(Clock(dut.ap_clk, 10, unit="ns").start())
    regs = AxiLiteMaster(dut)
    axi = AxiMemory(dut, mpk.memory_core({}, p, 0), write=SPEC.get("write"),
                    rst_n=mpk.SLAVE_RESET if hasattr(dut, mpk.SLAVE_RESET) else None)
    cocotb.start_soon(axi.run())
    tap = mpk.output_tap(dut, p)  # the full output, compared as well as the checksum
    cocotb.start_soon(tap.run())
    dut.ap_rst_n.value = 0
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    dut.ap_rst_n.value = 1
    mons = mpk.monitors(dut, units, p)
    slots = slot_counts(dut, units)
    count = mpk.handshakes(dut, axi)
    cocotb.start_soon(count.run())
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    results, resets = [], []
    for k, spec in enumerate(SPEC["jobs"]):
        job = protocol.build_job(spec["unit"], spec.get("point", {}), p, spec.get("job_ref"))
        mode = spec.get("mode", "sink")
        throttle = spec.get("throttle", protocol.DEFAULT_THROTTLE)
        if spec.get("reset_after") is not None:  # the kernel reset mid-job (test_mp_krnl)
            resets.append(await mpk.reset_mid_job(
                dut, regs, axi, job, units.index(spec["unit"]), mode, throttle, p,
                spec.get("seed", k), spec["reset_after"], spec.get("rsp_policy")))
            continue
        seen = [len(m.violations) for m in mons]
        slot = slots.get(units.index(spec["unit"]))
        if slot is not None:
            slot.reset()
            slot.on = True
        res = await mpk.one(regs, axi, job, units.index(spec["unit"]), mode, throttle, p,
                            spec.get("seed", k), spec.get("rsp_policy"), tap, count)
        if slot is not None:
            slot.on = False
        res["protocol_violations"] = mpk.violations(mons, seen)
        if spec.get("job_ref") == SLOT_JOB:  # the unit-side status window, as the host reads
            raw = await read_status(regs)
            res.update(st_protocol.judge_stream(raw, st_protocol.slot_expect(
                spec["point"], p), st_protocol.stream_params()))
            if slot is not None:  # its counters against the bench's count
                res["slot_counts"] = dict(slot.counts)
                bad = [f"status counter {n} = {raw['counters'][n]} but the bench counted "
                       f"{slot.counts[key]} ({key.replace('_', ' ')} cycles at the unit)"
                       for n, key in SLOT_COUNTED.items()
                       if raw["counters"][n] != slot.counts[key]]
                res["stream_ok"] = res["stream_ok"] and not bad
                res["stream_mismatches"] += bad
            res["bit_exact"] = res["bit_exact"] and res["stream_ok"]
            res["mismatches"] += res["stream_mismatches"]
        results.append(res)
    for m in mons:
        m.stop()
    with open(SPEC["out"], "w") as fh:
        json.dump({"params": p, "units": units, "results": results, "resets": resets,
                   "monitors": [m.summary() for m in mons]}, fh, indent=1)
    failed = [r for r in results if not r["bit_exact"]]
    assert not failed, f"{len(failed)} job(s) not bit-exact: {failed[0]['mismatches']}"
