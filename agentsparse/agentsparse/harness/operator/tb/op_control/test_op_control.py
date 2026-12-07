"""cocotb test of rtl/op_control.sv against model/shell.py::control and the memory-path
counter golden (model/counters.py::count, model/shell.py::active_cycles).

Every expected value comes from the stimulus and the golden models, never from the
module's own outputs: the bench drives START writes on the AXI-Lite port (some while a
call, its drain or its checksum is still busy), the unit's done (also outside a call),
drain, checksum and feeder idle, and random counter events on both ports. The cycle a
START reaches the call logic is the bench's own AW/W handshake cycle plus op_csr's write
latency (CSR_START_LATENCY, op_csr's header; op_csr has its own bench). Per cycle, start,
run, busy and the completed-call count are compared with the golden trace; STATUS is read
on the AXI-Lite port at random moments of the run (whole word: busy, run, drain idle,
feeder idle and the call count, at least once with drain and feeder idle differing) and
at the end; at the end every counter of both sets, RESULT and ACTIVE with the golden
counts over the golden run window.

The golden ``shell.control`` is a transcription of the RTL's equations (run, busy, the
registered busy START is tested against, the call count): independent of this bench, not
of the design. A mistake in the rule itself would be in both; the anchors outside both are
op_control's and op_csr's header latencies."""

import random

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import counters as mp_counters
from agentsparse.harness.memory_path.sim.env import AxiLiteMaster
from agentsparse.harness.operator.model import config, csr, shell
from agentsparse.harness.operator.tb.common import P

# op_csr: AW and W taken in cycle h -> the write is done in h + 1 (aw_got_q, w_got_q) ->
# its start register is high in cycle h + 2, the cycle op_control sees csr_start
CSR_START_LATENCY = 2
CYCLES = 1500
EV_KEYS = ("req_fire", "rsp_fire", "req_stall", "rsp_stall", "out_fire", "out_stall")


def _events(word: int) -> dict[str, int]:
    """The counter events of one port's event word ({req_fire, rsp_fire, req_stall,
    rsp_stall, s_fire, s_stall}, the port comment of rtl/op_control.sv)."""
    return {k: (word >> (5 - i)) & 1 for i, k in enumerate(EV_KEYS)}


@cocotb.test()
async def control_matches_golden(dut):
    from cocotb.clock import Clock

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in ("s_awvalid", "s_wvalid", "s_arvalid", "s_rready", "done", "res_ev",
                 "in_ev", "res_beats", "in_beats", "res_occ", "in_occ", "res_arvalid",
                 "res_rvalid", "checksum", "s_awaddr", "s_wdata", "s_araddr"):
        getattr(dut, name).value = 0
    dut.s_bready.value = 1
    dut.s_wstrb.value = 0xF
    dut.drain_idle.value, dut.csum_idle.value, dut.feed_idle.value = 1, 1, 1
    dut.ap_rst_n.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.ap_rst_n.value = 1
    for _ in range(4):  # the reset synchronizer releases rst_n two cycles later
        await RisingEdge(dut.clk)

    r = random.Random(11)
    occ_max = (1 << P["OCC_W"]) - 1
    beats_max = (1 << P["BEATS_W"]) - 1
    stim: list[dict] = []  # per cycle: the inputs the golden models read
    csr_start = [0] * (CYCLES + CSR_START_LATENCY + 1)
    aw_pend = w_pend = False  # a START write offered on AW / W and not yet taken
    aw_at = w_at = -1
    drain_idle = csum_idle = 1
    gold_run = 0  # the golden's run, to place done pulses inside calls (stimulus only)
    seen: list[dict] = []
    rd = random.Random(12)  # STATUS reads (their own draws: the stimulus is unchanged)
    ar_pend = r_wait = False
    ar_at = -1
    reads: list[tuple[int, int]] = []  # (cycle the read was taken, STATUS it returned)
    dut.s_rready.value = 1
    tail = CYCLES - 60  # the last cycles: no new START, the call ends, all idle
    for t in range(CYCLES):
        await FallingEdge(dut.clk)
        if t < tail and not ar_pend and not r_wait and rd.random() < 0.05:
            ar_pend = True
            dut.s_araddr.value = csr.STATUS
        dut.s_arvalid.value = int(ar_pend)
        if t < tail and not aw_pend and not w_pend and r.random() < 0.04:
            aw_pend = w_pend = True  # a START write (CTRL bit 0)
            dut.s_awaddr.value, dut.s_wdata.value = csr.CTRL, 1
        dut.s_awvalid.value, dut.s_wvalid.value = int(aw_pend), int(w_pend)
        if t < tail:
            done = int(r.random() < (0.06 if gold_run else 0.01))
            if r.random() < 0.15:
                drain_idle ^= 1
            if r.random() < 0.1:
                csum_idle ^= 1
        else:
            done = int(bool(gold_run) and t == tail + 5)
            drain_idle = csum_idle = 1
        res_w = r.getrandbits(6) if t < tail else 0
        in_w = r.getrandbits(6) if t < tail else 0
        ev = {"done": done, "drain_idle": drain_idle, "csum_idle": csum_idle,
              "res_ev": res_w, "res_beats": r.randint(1, beats_max),
              "res_occ": r.randint(0, occ_max), "res_arvalid": r.getrandbits(1),
              "res_rvalid": r.getrandbits(1), "in_ev": in_w,
              "in_beats": r.randint(1, beats_max), "in_occ": r.randint(0, occ_max)}
        if t >= tail:
            ev.update(res_occ=0, in_occ=0, res_arvalid=0, res_rvalid=0)
        ev["feed_idle"] = r.getrandbits(1)
        for k, v in ev.items():
            getattr(dut, k).value = v
        await ReadOnly()
        if r_wait and int(dut.s_rvalid.value):  # op_csr: data 1 cycle after AR is taken
            reads.append((ar_at, int(dut.s_rdata.value)))
            r_wait = False
        if ar_pend and int(dut.s_arready.value):
            ar_pend, r_wait, ar_at = False, True, t
        if aw_pend and int(dut.s_awready.value):
            aw_pend, aw_at = False, t
        if w_pend and int(dut.s_wready.value):
            w_pend, w_at = False, t
        if not aw_pend and not w_pend and max(aw_at, w_at) >= 0:
            csr_start[max(aw_at, w_at) + CSR_START_LATENCY] = 1
            aw_at = w_at = -1
        ev["csr_start"] = csr_start[t]
        stim.append(ev)
        seen.append({k: int(getattr(dut, k).value) for k in ("start", "run", "busy",
                                                              "calls_q")})
        gold_run = _next_run(stim)  # where the next done pulses go (stimulus only)
    assert not aw_pend and not w_pend, "a START write was never taken"
    assert not ar_pend and not r_wait, "a STATUS read was never answered"

    trace = shell.control(stim)
    for t, (g, s) in enumerate(zip(trace, seen, strict=True)):
        assert (s["start"], s["run"], s["busy"], s["calls_q"]) == \
            (g["start"], g["run"], g["busy"], g["calls"]), (t, s, g)
    starts = sum(g["start"] for g in trace)
    ignored = sum(e["csr_start"] for e in stim) - starts
    dut._log.info(f"stimulus: {starts} calls started, {ignored} START writes ignored, "
                  f"{trace[-1]['calls']} completed, "
                  f"{sum(g['busy'] and not g['run'] for g in trace)} busy cycles outside run")
    assert starts >= 5 and ignored >= 3, "the stimulus must start calls and send ignored STARTs"

    def status_of(t: int) -> int:  # STATUS as op_csr reads it in cycle t (model/csr.py)
        g, e = trace[t], stim[t]
        return (g["busy"] | g["run"] << 1 | e["drain_idle"] << 2 | e["feed_idle"] << 3
                | g["calls"] << 16)

    for t, got in reads:
        assert got == status_of(t), (t, hex(got), hex(status_of(t)))
    apart = sum(stim[t]["drain_idle"] != stim[t]["feed_idle"] for t, _ in reads)
    dut._log.info(f"stimulus: {len(reads)} STATUS reads, {apart} with the idles differing")
    assert apart >= 1, "no STATUS read saw drain idle and feeder idle differ"

    await RisingEdge(dut.clk)
    regs = AxiLiteMaster(dut, prefix="s_", clk="clk")
    status = await regs.read(csr.STATUS)
    want_calls = (trace[-1]["calls"] + (trace[-1]["run"] and stim[-1]["done"]))
    # idle at the end: not busy, not running, drain idle, the feeder's last level
    want_status = 1 << 2 | stim[-1]["feed_idle"] << 3 | want_calls << 16
    assert status == want_status, f"STATUS {status:#x}, want {want_status:#x}"

    # the counters over the golden run window: start clears, events count while run
    def port(prefix: str) -> list[dict]:
        return [{"start": g["start"], "run": g["run"], **_events(e[f"{prefix}_ev"]),
                 "req_beats": e[f"{prefix}_beats"], "occupancy": e[f"{prefix}_occ"]}
                for g, e in zip(trace, stim, strict=True)]

    want = {}
    for prefix, names in (("res", config.COUNTERS[:config.COUNTERS_PER_PORT]),
                          ("in", config.COUNTERS[config.COUNTERS_PER_PORT:])):
        got = mp_counters.count(port(prefix))
        want.update(zip(names, (got[k] for k in mp_counters.COUNTERS), strict=True))
    for name, value in want.items():
        off = csr.counter_offset(name)
        got = (await regs.read(off)) | (await regs.read(off + 4)) << 32
        assert got == value, (name, got, value)
    result = await regs.read(csr.RESULT)
    assert result == want["out_beats"] * P["BEAT_BYTES"] % (1 << 32), (result, want)
    active = shell.active_cycles([{"clear": g["start"], "run": g["run"],
                                   "occupancy": e["res_occ"], "arvalid": e["res_arvalid"],
                                   "rvalid": e["res_rvalid"]}
                                  for g, e in zip(trace, stim, strict=True)])
    got = (await regs.read(csr.ACTIVE)) | (await regs.read(csr.ACTIVE + 4)) << 32
    assert got == active, ("res_active_cycles", got, active)


def _next_run(stim: list[dict]) -> int:
    """The golden's run in the cycle after the last of ``stim``."""
    g = shell.control(stim)[-1]
    return int(bool(g["start"]) or (bool(g["run"]) and not stim[-1]["done"]))
