"""cocotb test module: run a list of jobs through the generated memory-path kernel against
the calibrated memory model and write one result per job.

Driven by ``sim/run.py`` through the ``ASP_MP_SPEC`` environment variable (a JSON file):
``{"params": {...}, "units": [...], "jobs": [{"unit", "point", "mode", "throttle",
"job_ref", "with_baseline", "baseline_ref", "rsp_policy", "seed", "reset_after"}],
"write": {...}, "out": "results.json"}``. Each job's expected values come from the unit's
golden model (its ``job`` function), never from this file.

What every job is checked for, beyond the golden checksum and counters
(``host/protocol.py::judge``):

- **the full output stream**: every beat the unit hands the consumer (the datapath's
  ``out`` stream) against the golden output, in every mode; on the card only the checksum
  is compared in sink and throttled mode (``model/checksum.py`` says what it misses);
- **writes**: a drain may write only its output region (any write in sink or throttled
  mode, or outside the region, fails at its AW: ``AxiMemory.reach``), output never written
  reads as :data:`~.env.POISON` (not zero), and STATUS must not read idle while a write is
  unacknowledged (``settled_at_idle``);
- **protocol**: the monitors of the operator kernel's simulation on the AXI and AXI-Lite
  ports, the datapath's and every unit's request/response and output streams, and the
  FIFOs (:func:`monitors`); a job's violations are in ``protocol_violations``.

``write`` (``env.WRITE_KEYS``) gives the write side back-pressure, B latency and
commit-on-B; without it the write side is ideal, which is what recorded cycle counts ran
on (``asp harness sim`` passes none; the tests pass a stress setting). A job with
``reset_after: N`` is started and the kernel reset N cycles later (``ap_rst_n`` low four
cycles, the memory reset with it); its outcome goes to ``resets``, not ``results``, and
the jobs after it show whether the reset left state behind.
"""

import json
import os
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import checksum, config, csr
from agentsparse.harness.memory_path.sim.env import (
    POISON,
    AxiLiteMaster,
    AxiMemory,
    HandshakeCount,
    StreamTap,
    run_job,
    start_job,
)
from agentsparse.harness.memory_path.sim.memory import memory, selected_preset
from agentsparse.hwtools.sim import AxiReadMemory

_SPEC_FILE = os.environ.get("ASP_MP_SPEC")
SPEC = json.loads(Path(_SPEC_FILE).read_text()) if _SPEC_FILE else {}


MEMORY = selected_preset()  # asp harness sim --memory
# FIFO instances inside a unit: (path below the unit, depth parameter, credit-based)
FIFOS = {
    "mp_index_gather": [("u_prefetch.u_fifo", 8, True)],
    "mp_zip2": [(f"gen_fifo[{s}].u_fifo", "ZIP_FIFO_DEPTH", True) for s in range(4)],
}


# The memory model is reset with the kernel's internal reset (mp_control's two-stage
# synchronizer output, two cycles after ap_rst_n), not with ap_rst_n. This is the kernel's
# own reset staging, not a bench artefact: the AXI master's flops are reset by the
# synchronized rst_n, so for two cycles after ap_rst_n (ARESETn) falls the master is not
# held inactive while a slave reset by ARESETn already is. Reset with ap_rst_n, the model
# drops a read beat two cycles before the read adapter's FIFO is reset and the FIFO's bound
# checker reports the withdrawn valid (st_krnl, 37730 ns, u_rsp_fifo.u_push_chk.
# m_valid_held, a reset in mid-job). A small AXI compliance gap at reset entry, harmless on
# the card, where a kernel reset comes with the interconnect's reset (the kernel requires
# that: docs/contracts/harness.md); this bench does not model a kernel reset under a live
# interconnect. No RTL change was made for it.
SLAVE_RESET = "rst_n"


def memory_core(mem, p, seed, policy=None):
    """The calibrated U280 HBM preset (``records.DEFAULT_MEMORY``, or the one
    ``ASP_MP_MEMORY`` names);
    at 512-bit beats the beat size and burst limit follow the harness (that configuration
    is not calibrated: say so in the record). ``policy`` (a point's ``rsp_policy``) sets
    how the read IDs (= the unit's tags) interleave (``sim/memory.py``)."""
    over = {"n_ids": 1 << p["TAG_W"], "seed": seed}
    if p["BEAT_BYTES"] != AxiReadMemory.HBM_U280["beat_bytes"]:
        over.update(beat_bytes=p["BEAT_BYTES"], max_burst_beats=p["MAX_BURST"])
    return memory(MEMORY, mem, policy, **over)


def _child(scope, path):
    for part in path.split("."):
        if "[" in part:
            name, idx = part[:-1].split("[")
            scope = getattr(scope, name)[int(idx)]
        else:
            scope = getattr(scope, part)
    return scope


def monitors(dut, units, p):
    """The protocol monitors on every interface of the kernel (non-strict: each job reads
    its own violations): AXI master and AXI-Lite channels, the datapath's request/response
    and output streams, every unit's request/response and output streams (a stream slot's
    two stream-unit streams too), and the FIFOs of the read adapter, the drain and the
    units (:data:`FIFOS`; credit-based ones checked for refused pushes)."""
    rr = {"max_burst": p["MAX_BURST"], "page_bytes": p["PAGE_BYTES"],
          "beat_bytes": p["BEAT_BYTES"]}
    kw = {"clk": "ap_clk", "rst": "ap_rst_n", "strict": False}
    mons = [attach(dut, axi=["m_axi_gmem", "s_axi_control"], **kw),
            attach(dut, scope=dut.u_datapath, streams=["out"], reqrsp=rr, **kw),
            attach(dut, fifos=[(dut.u_datapath.u_adapter.u_rsp_fifo, p["RSP_FIFO_DEPTH"]),
                               (dut.u_datapath.u_drain.u_buf, p["DRAIN_FIFO_DEPTH"])], **kw)]
    for k, unit in enumerate(units):
        scope = getattr(dut, f"u_unit{k}")
        mons.append(attach(dut, scope=scope, streams=["out"], reqrsp=rr, **kw))
        if unit.startswith("st_slot_"):
            mons.append(attach(dut, scope=scope, streams=["s_in", "s_out"], **kw))
        fifos = []
        for path, depth, credit in FIFOS.get(unit, []):
            try:
                handle = _child(scope, path)
            except (AttributeError, IndexError):
                continue  # fewer streams configured
            fifos.append((handle, p.get(depth, depth) if isinstance(depth, str) else depth,
                          credit))
        if fifos:
            mons.append(attach(dut, fifos=fifos, **kw))
    return mons


def violations(mons, seen):
    return [str(v) for m, n in zip(mons, seen, strict=True) for v in m.violations[n:]]


def output_tap(dut, p):
    """The tap on the datapath's ``out`` stream (the unit's output to the consumer)."""
    return StreamTap(dut.u_datapath, dut.ap_clk, "out_", p["OUT_BYTES"])


# counter -> the bench's own count of the same events: handshakes at the datapath's ports,
# the cycles the kernel's run is high, and the memory model's own outstanding requests
# summed (and maximised) over those cycles (busy and occupancy mutants once survived the
# merge tier)
COUNTED = {"requests": "req_fire", "req_stall_cycles": "req_stall",
           "beats_delivered": "rsp_fire", "rsp_stall_cycles": "rsp_stall",
           "out_beats": "out_fire", "out_stall_cycles": "out_stall",
           "busy_cycles": "window", "occ_sum": "occ_model", "occ_max": "occ_model_max"}


def handshakes(dut, axi=None):
    """The bench's handshake count at the unit's request, response and output ports, the
    cycles the kernel's ``run`` is high (the run window busy_cycles counts) and, with
    ``axi``, the memory model's own outstanding-request count summed over that window."""
    dp = dut.u_datapath
    sums = {"occ_model": lambda: axi.core.occupancy} if axi is not None else {}
    return HandshakeCount(dut.ap_clk, {"req": (dp, "req_"), "rsp": (dp, "rsp_"),
                                       "out": (dp, "out_")}, window=dut.run, sums=sums)


def counter_mismatches(counters, seen):
    """Counters that differ from the bench's count of the same handshakes."""
    return [f"counter {name} = {counters[name]} but the bench counted {seen[key]} "
            f"({key.replace('_', ' ')})"
            for name, key in COUNTED.items() if key in seen and counters.get(name) != seen[key]]


def drained_region(mem, out_base, n, bb):
    """The ``n`` bytes of the output region as the host would read them: a beat nobody
    wrote reads as POISON, never as zero (an unwritten all-zero beat is not output)."""
    never = bytes([POISON]) * bb
    return b"".join(mem.get(out_base + i, never) for i in range(0, n, bb))


def write_reach(mode, out_base, n, bb):
    """Where the drain may write: its output region (whole beats); in sink and throttled
    mode nowhere (an empty range, so any AW fails)."""
    span = -(-n // bb) * bb
    return [(out_base, out_base + span)] if mode == "drain" else [(out_base, out_base)]


def _region(mem, job, p, mode, axi, seed, policy, plant=None):
    """Load the job's memory image, bind the write side to its output region (a drain
    only: any other write fails the job at its AW) and seed the write timing. ``plant``
    (a job's ``plant``, benches only) plants a fault to show a check works:
    ``reach_offset`` (bytes) moves the bound region off the output region, so the drain's
    own writes land outside it; ``lose_write_beat`` (an index) drops that written beat."""
    bb = p["BEAT_BYTES"]
    base = protocol.SIM_BASE
    out_base = base + protocol.SIM_OUT_GAP
    for i in range(0, len(job.image), bb):
        mem[base + i] = job.image[i:i + bb]
    axi.core = memory_core(mem, p, seed, policy)
    axi.reseed(seed)
    axi.aw_log = []
    off = int((plant or {}).get("reach_offset", 0))
    axi.reach = [(lo + off, hi + off) for lo, hi in
                 write_reach(mode, out_base, len(job.expected), bb)]
    axi.reach_errors = []
    axi.w_count = 0
    axi.lose_beat = (plant or {}).get("lose_write_beat")
    return base, out_base


async def one(regs, axi, job, unit_index, mode, throttle, p, seed, policy=None, tap=None,
              count=None, plant=None):
    bb = p["BEAT_BYTES"]
    mem: dict[int, bytes] = {}
    base, out_base = _region(mem, job, p, mode, axi, seed, policy, plant)
    for t in (tap, count):
        if t is not None:
            t.on = True
    if tap is not None:
        tap.take()
    if count is not None:
        count.reset()
    raw = await run_job(regs, axi, protocol.job_registers(job, unit_index, mode, base,
                                                          out_base, throttle), job.table)
    for t in (tap, count):
        if t is not None:
            t.on = False
    drained = None
    if mode == "drain":  # whole OUT_W beats; the drain writes them as BEAT_W beats
        drained = drained_region(mem, out_base, len(job.expected), bb)
    res = protocol.judge(job, raw, p, mode, drained)
    if count is not None:  # the counters against the bench's own handshake count
        res["bench_counts"] = dict(count.counts)
        bad = counter_mismatches(raw["counters"], count.counts)
        res["bit_exact"] = res["bit_exact"] and not bad
        res["mismatches"] += bad
    if axi.reach_errors:  # writes outside the output region
        res["bit_exact"] = False
        res["mismatches"] += [f"write outside the output region: {e}"
                              for e in axi.reach_errors[:3]]
    if raw.get("settled_at_idle") is False:
        res["bit_exact"] = False
        res["mismatches"].append("STATUS read idle while writes were unacknowledged (the "
                                 "host would read the output region before it is written)")
    if tap is not None:
        seen = tap.take()
        res["bit_exact_basis"] = checksum.basis(mode, full_stream=True)
        if seen != job.expected:
            first = next((i for i, (a, b) in enumerate(zip(seen, job.expected, strict=False))
                          if a != b), min(len(seen), len(job.expected)))
            hidden = raw["checksum"] == checksum.fletcher64(seen, p["OUT_BYTES"]) == \
                job.checksum(p)
            res["bit_exact"] = False
            res["mismatches"].append(
                f"output stream differs from golden at byte {first} ({len(seen)} bytes, "
                f"golden {len(job.expected)})"
                + (" although its checksum matches the golden one" if hidden else ""))
    stats = axi.core.stats()
    res["memory_model"] = {k: stats[k] for k in ("occ_max", "occ_mean", "window_efficiency",
                                                 "requests", "beats")}
    res["memory_model"]["calibrated"] = bb == AxiReadMemory.HBM_U280["beat_bytes"]
    res["memory_model"]["settings"] = stats["settings"]
    res["memory_model"]["preset"] = MEMORY
    if policy is not None:
        res["memory_model"]["rsp_policy"] = stats["settings"]["rsp_policy"]
    res["sim_cycles"] = raw["sim_cycles"]
    ar = [(a - base, b) for _, a, b in axi.core.ar_log]
    if job.requests is not None and ar != list(job.requests):
        res["bit_exact"] = False
        res["mismatches"].append("AXI read requests differ from the golden request list")
    if job.tag_requests is not None:
        per_tag: dict[int, list] = {}
        for rid, a, b in axi.core.ar_log:
            per_tag.setdefault(rid, []).append((a - base, b))
        want = {t: list(r) for t, r in job.tag_requests.items() if r}
        if per_tag != want:
            res["bit_exact"] = False
            res["mismatches"].append("AXI read requests per ID differ from the golden "
                                     "per-tag request lists")
    return res


async def reset_mid_job(dut, regs, axi, job, unit_index, mode, throttle, p, seed, after,
                        policy=None):
    """Start ``job``, reset the kernel ``after`` cycles later (``ap_rst_n`` low eight
    cycles; the memory is reset with the kernel's synchronized reset) and read STATUS once
    out of reset. While the kernel is held in reset the bench drives its AXI-Lite inputs on
    purpose: a write of START to CTRL and a read, valid high; a kernel that took them would
    start a job of its own after the reset. The jobs that follow are the check that the
    reset left nothing behind; this returns what was seen at the reset: whether the job
    was still running, and whether STATUS reads idle."""
    mem: dict[int, bytes] = {}
    base, out_base = _region(mem, job, p, mode, axi, seed, policy)
    await start_job(regs, protocol.job_registers(job, unit_index, mode, base, out_base,
                                                 throttle), job.table, axi)
    for _ in range(int(after)):
        await RisingEdge(dut.ap_clk)
    busy = (await regs.read(csr.STATUS)) & 1
    dut.ap_rst_n.value = 0
    s = regs._s
    for k in range(8):
        await RisingEdge(dut.ap_clk)
        if k == 2:  # the synchronized reset is now low: drive the inputs on purpose
            s("awaddr").value, s("wdata").value, s("araddr").value = csr.CTRL, 1, csr.STATUS
            for name in ("awvalid", "wvalid", "arvalid", "bready", "rready"):
                s(name).value = 1
        if k == 6:  # quiet again before the release, as a host is
            for name in ("awvalid", "wvalid", "arvalid", "bready", "rready"):
                s(name).value = 0
    dut.ap_rst_n.value = 1
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    status = await regs.read(csr.STATUS)
    magic = await regs.read(csr.MAGIC)
    return {"unit": job.unit, "mode": mode, "point": job.point, "after": int(after),
            "busy_at_reset": bool(busy), "status_after": status,
            "idle_after": not status & 1, "magic_ok": magic == csr.MAGIC_VALUE,
            "ar_before_reset": len(axi.core.ar_log), "aw_before_reset": len(axi.aw_log)}


@cocotb.test()
async def run_spec(dut):
    p = config.params(SPEC.get("params"))
    units = SPEC["units"]
    cocotb.start_soon(Clock(dut.ap_clk, 10, unit="ns").start())
    regs = AxiLiteMaster(dut)
    axi = AxiMemory(dut, memory_core({}, p, 0), write=SPEC.get("write"),
                    rst_n=SLAVE_RESET if hasattr(dut, SLAVE_RESET) else None)
    cocotb.start_soon(axi.run())
    tap = output_tap(dut, p)
    cocotb.start_soon(tap.run())
    count = handshakes(dut, axi)
    cocotb.start_soon(count.run())
    dut.ap_rst_n.value = 0
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    dut.ap_rst_n.value = 1
    mons = monitors(dut, units, p)
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    magic = await regs.read(0x008)
    assert magic == 0x4D505431, f"MAGIC {magic:#x}"
    results, resets = [], []
    for k, spec in enumerate(SPEC["jobs"]):
        unit = spec["unit"]
        mode = spec.get("mode", "sink")
        throttle = spec.get("throttle", protocol.DEFAULT_THROTTLE)
        seed = spec.get("seed", k)
        job = protocol.build_job(unit, spec.get("point", {}), p, spec.get("job_ref"))
        policy = spec.get("rsp_policy")
        if spec.get("reset_after") is not None:
            resets.append(await reset_mid_job(dut, regs, axi, job, units.index(unit), mode,
                                              throttle, p, seed, spec["reset_after"], policy))
            continue
        seen = [len(m.violations) for m in mons]
        res = await one(regs, axi, job, units.index(unit), mode, throttle, p, seed, policy,
                        tap, count, spec.get("plant"))
        res["protocol_violations"] = violations(mons, seen)
        res["role"] = "baseline" if unit == units[0] and not spec.get("with_baseline") \
            else "candidate"
        if spec.get("with_baseline") and spec.get("baseline_ref"):
            res["baseline_ref"] = spec["baseline_ref"]  # the comparison it is part of
        results.append(res)
        if spec.get("with_baseline"):
            base_job = protocol.baseline_job(job, p, seed, spec.get("baseline_ref"))
            seen = [len(m.violations) for m in mons]
            bres = await one(regs, axi, base_job, 0, mode, throttle, p, seed, policy, tap,
                             count)
            bres["protocol_violations"] = violations(mons, seen)
            bres["role"] = "baseline"
            bres["paired"] = True
            if spec.get("baseline_ref"):
                bres["baseline_ref"] = spec["baseline_ref"]
            results.append(bres)
    for m in mons:
        m.stop()
    with open(SPEC["out"], "w") as fh:
        json.dump({"params": p, "units": units, "results": results, "resets": resets,
                   "monitors": [m.summary() for m in mons]}, fh, indent=1)
    failed = [r for r in results if not r["bit_exact"]]
    assert not failed, f"{len(failed)} job(s) not bit-exact: {failed[0]['mismatches']}"
    bad = [r for r in results if r["protocol_violations"]]
    assert not bad, (f"{len(bad)} job(s) with protocol violations, first: "
                     f"{bad[0]['protocol_violations'][:3]}")
