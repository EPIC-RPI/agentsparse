"""cocotb test module: run a list of calls through the generated operator kernel against
the calibrated memory model (one memory image shared by the three AXI ports, one
calibrated read model per port) and write each call's read-back and output region.

Driven by ``sim/run.py`` through ``ASP_OP_SPEC`` (a JSON file): ``{"params", "units",
"mem": [[address, file]], "calls": [{"regs": {offset: value}, "out_base", "out_bytes",
"seed", "readback": [[address, bytes]]}], "out": "results.json"}``. Nothing here
computes an expected value: the caller judges every call with ``model/shell.py::judge``
(hardware-style G5).
"""

import json
import os
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.sim.env import POISON, AxiLiteMaster, AxiMemory
from agentsparse.harness.memory_path.sim.memory import selected_preset
from agentsparse.harness.operator.model import config, csr
from agentsparse.hwtools.sim import AxiReadMemory, SharedBank

_SPEC_FILE = os.environ.get("ASP_OP_SPEC")
SPEC = json.loads(Path(_SPEC_FILE).read_text()) if _SPEC_FILE else {}
MAX_POLLS = 400_000


def _core(mem, p, seed, ddr=False):
    """Each AXI port's memory: the selected HBM preset (``hbm_u280_banks2`` by default,
    ``ASP_MP_MEMORY`` overrides; one model per port, so banks are not shared between
    ports), recorded as ``params.memory``; a DDR-bound master (``ddr``) the assumed DDR
    model (``memory_plan.DDR_U280``)."""
    if ddr:
        from agentsparse.harness.operator.memory_plan import DDR_U280

        kw = {k: v for k, v in DDR_U280.items() if k != "calibration"}
        return AxiReadMemory(mem, n_ids=1 << p["TAG_W"], seed=seed,
                             **{**kw, "beat_bytes": p["BEAT_BYTES"]})
    # a beat is the slot's (a 512-bit slot read 32-byte preset beats: unmapped addresses)
    return AxiReadMemory.preset(selected_preset(), mem, n_ids=1 << p["TAG_W"], seed=seed,
                                beat_bytes=p["BEAT_BYTES"])


async def _call(regs, ports, mem, p, call, prev):
    ddr = set(SPEC.get("ddr_ports", []))
    for port in ports:
        k = ports.index(port)
        port.core = _core(mem, p, call.get("seed", 0) * len(ports) + k, ddr=k in ddr)
        port.reseed(call.get("seed", 0) * len(ports) + k)  # the write side's draws too
    models = SPEC.get("ddr_share_model") or []
    for g, group in enumerate(SPEC.get("ddr_share", [])):  # masters on one DDR bank share it
        bank = SharedBank(*models[g])
        for k in group:
            ports[k].core.share = (bank, k)
    for off, value in sorted(call["regs"].items(), key=lambda kv: int(kv[0])):
        if prev.get(int(off)) != value:  # only what changed, as the card runtime does
            await regs.write(int(off), value)
            prev[int(off)] = value
    calls0 = (await regs.read(csr.STATUS)) >> csr.CALLS_SHIFT
    start_cycle = ports[0].core.cycle
    await regs.write(csr.CTRL, 1)
    if call.get("abort_after") is not None:  # the host gives up on the call: soft reset
        for _ in range(int(call["abort_after"])):
            await RisingEdge(regs.clk)
        await regs.write(csr.SOFT_RESET, 1)
    status = 0
    for _ in range(MAX_POLLS):
        status = await regs.read(csr.STATUS)
        if (status >> csr.CALLS_SHIFT) == (calls0 + 1) & 0xFFFF and not status & csr.BUSY:
            break
    else:
        raise AssertionError(f"call did not finish within {MAX_POLLS} polls: "
                             f"STATUS {status:#x}")
    reach = SPEC.get("reach") or []
    for k, port in enumerate(ports):  # --bind: a master reads only what it is bound to
        mine = [(lo, hi) for j, lo, hi in reach if j == k]
        for _, a, _n in (port.core.ar_log if mine else []):
            assert any(lo <= a < hi for lo, hi in mine), \
                f"master {k}: AR addr {a:#x} outside the memory it is bound to"
        # every call, aborted or not, ends with its writes settled
        assert port.settled(), (f"call ended with master {k}'s writes unsettled: "
                                f"{len(port.pending)} AW without beats, burst open: "
                                f"{port.burst is not None}, {port.b_owed} B owed")
    counters = {n: await regs.read64(csr.counter_offset(n)) for n in config.COUNTERS}
    counters["res_active_cycles"] = await regs.read64(csr.ACTIVE)
    for name, off in SPEC.get("extra_counters", []):  # an engine array's, after ACTIVE
        counters[name] = await regs.read64(int(off))
    result = await regs.read(csr.RESULT)
    checksum = await regs.read64(csr.CHECKSUM)
    bb = p["BEAT_BYTES"]
    n = min(call["out_bytes"], result)
    written = b"".join(mem.get(call["out_base"] + i, b"\0" * bb) for i in range(0, n, bb))
    never = bytes([POISON]) * bb  # bytes nobody wrote
    readback = []  # resident ranges after the call (a unit that writes its memory)
    for addr, nbytes in call.get("readback", []):
        lo = addr - addr % bb
        blob = b"".join(mem.get(a, never) for a in range(lo, addr + nbytes, bb))
        readback.append(blob[addr - lo:addr - lo + nbytes].hex())
    return {"counters": counters, "result": result, "checksum": checksum, "status": status,
            "aborted": call.get("abort_after") is not None,
            "written": written.hex(), "readback": readback,
            "sim_cycles": ports[0].core.cycle - start_cycle,
            "ar_res": [(a, b) for _, a, b in ports[1].core.ar_log],
            "ar_ports": [[(a, b) for _, a, b in port.core.ar_log] for port in ports[3:]]}


async def _quiet_after_reset(dut):
    """The unit-side input streams are idle on the first two edges after the shell's rst_n
    rises: a unit that bridges its rst_n to vendored cells (asp_rst_bridge, one cycle
    late) holds them in reset one edge longer, and a PULP spill register is ready while
    held in reset, so a transfer then would be lost (harness/reset.py)."""
    while not (dut.rst_n.value.is_resolvable and int(dut.rst_n.value) == 0):
        await RisingEdge(dut.ap_clk)
    while int(dut.rst_n.value) == 0:
        await RisingEdge(dut.ap_clk)
    for _ in range(2):  # rst_n now high: the next two edges
        await ReadOnly()
        assert int(dut.in_valid.value) == 0 and int(dut.rsp_valid.value) == 0, \
            "a unit input is valid on the edge after the reset release"
        await RisingEdge(dut.ap_clk)


@cocotb.test()
async def run_spec(dut):
    p = config.params(SPEC.get("params"))
    bb = p["BEAT_BYTES"]
    mem = {}
    for addr, path in SPEC["mem"]:
        blob = Path(path).read_bytes()
        for i in range(0, len(blob), bb):
            mem[addr + i] = blob[i:i + bb]
    cocotb.start_soon(Clock(dut.ap_clk, 10, unit="ns").start())
    regs = AxiLiteMaster(dut)
    names = SPEC.get("ports", ["in", "res", "out"])  # then an engine array's masters
    ddr = set(SPEC.get("ddr_ports", []))
    ports = [AxiMemory(dut, _core(mem, p, k, ddr=k in ddr), prefix=f"m_axi_{name}_",
                       write=SPEC.get("write"), port=k) for k, name in enumerate(names)]
    for k, port in enumerate(ports):  # a write outside the master's memory fails at its AW
        port.reach = [(lo, hi) for j, lo, hi in SPEC.get("reach") or [] if j == k]
    for port in ports:
        cocotb.start_soon(port.run())
    quiet = cocotb.start_soon(_quiet_after_reset(dut))
    dut.ap_rst_n.value = 0
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    dut.ap_rst_n.value = 1
    for _ in range(4):
        await RisingEdge(dut.ap_clk)
    await quiet
    mon = None
    if SPEC.get("monitor", True):
        streams = ["in", "out"]
        mon = attach(dut, scope=dut, clk="ap_clk", rst="ap_rst_n",
                     axi=[*(f"m_axi_{n}" for n in names), "s_axi_control"])
        rr = {"max_burst": p["MAX_BURST"], "page_bytes": p["PAGE_BYTES"], "beat_bytes": bb}
        attach(dut, scope=dut, clk="ap_clk", rst="ap_rst_n", streams=streams, reqrsp=rr)
        # an engine's ports follow its own reset: with soft reset, op_soft_reset's
        # unit_rst_n (a held reset drops the engines' streams mid-transfer, as intended)
        e_rst = "unit_rst_n" if hasattr(dut, "unit_rst_n") else "ap_rst_n"
        for k in range(int(SPEC.get("engines", 0))):  # every engine's own ports
            unit = getattr(getattr(dut, f"u_unit{SPEC['engine_slot']}"), f"u_e{k}")
            attach(dut, scope=unit, clk="ap_clk", rst=e_rst, streams=["in", "out"],
                   reqrsp=rr)
    magic = await regs.read(csr.MAGIC)
    assert magic == csr.MAGIC_VALUE, f"MAGIC {magic:#x}"
    geometry = await regs.read(csr.GEOMETRY)
    results, prev = [], {}
    for call in SPEC["calls"]:
        results.append(await _call(regs, ports, mem, p, call, prev))
    with open(SPEC["out"], "w") as fh:
        json.dump({"geometry": geometry, "results": results}, fh)
    if mon is not None:
        mon.check()
