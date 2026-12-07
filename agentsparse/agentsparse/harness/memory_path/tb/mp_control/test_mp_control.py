"""cocotb test of rtl/mp_control.sv: the job window and counters per
model/job.py::expected_counters' semantics (model/counters.py::count over the run window),
and the side table's one-cycle read (model/csr.py::RegisterFile for what was written).
A start while busy is ignored; busy holds until the drain and the checksum are idle."""

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import config, csr
from agentsparse.harness.memory_path.model.counters import count
from agentsparse.harness.memory_path.sim.env import AxiLiteMaster
from agentsparse.harness.memory_path.tb.common import P


async def monitor(dut, trace):
    while True:
        await ReadOnly()
        trace.append({"start": int(dut.start.value), "run": int(dut.run.value),
                      "req_fire": int(dut.req_fire.value), "req_beats": int(dut.req_beats.value),
                      "occupancy": int(dut.occupancy.value)})
        await RisingEdge(dut.clk)


@cocotb.test()
async def control_job_window(dut):
    from cocotb.clock import Clock
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in ("done", "req_fire", "rsp_fire", "req_stall", "rsp_stall", "out_fire",
                 "out_stall", "req_beats", "occupancy", "checksum", "tbl_addr"):
        getattr(dut, name).value = 0
    dut.drain_idle.value = 1
    dut.csum_idle.value = 1
    # the AXI-Lite master drives its valids low from here on, before and through reset (the
    # simulator starts every undriven input at a random value)
    regs = AxiLiteMaster(dut, prefix="s_", clk="clk")
    dut.ap_rst_n.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.ap_rst_n.value = 1
    for _ in range(4):
        await RisingEdge(dut.clk)
    model = csr.RegisterFile(P, 1)
    for k, word in enumerate([5, 0x8000_0007, 9]):
        if k == 0:
            await regs.write(csr.TBL_WADDR, 0)
            model.write(csr.TBL_WADDR, 0)
        await regs.write(csr.TBL_WDATA, word)
        model.write(csr.TBL_WDATA, word)
    for addr, word in model.table.items():
        dut.tbl_addr.value = addr
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.tbl_data.value) == word, f"table word {addr}"
        await RisingEdge(dut.clk)
    # one job: every cycle's start/run and event inputs are sampled by the monitor
    trace = []
    cocotb.start_soon(monitor(dut, trace))
    dut.req_fire.value = 1
    dut.req_beats.value = 3
    dut.occupancy.value = 2
    await regs.write(csr.CTRL, 1)
    for _ in range(50):
        await RisingEdge(dut.clk)
    dut.done.value = 1
    dut.drain_idle.value = 0  # drain still busy after the unit is done
    await RisingEdge(dut.clk)
    dut.done.value = 0
    dut.req_fire.value = 0
    await regs.write(csr.CTRL, 1)  # ignored: still busy
    st = await regs.read(csr.STATUS)
    assert st & 1 and not st & 2, f"STATUS {st:#x}: busy, not running"
    dut.drain_idle.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    assert not (await regs.read(csr.STATUS)) & 1
    assert sum(1 for t in trace if t["start"]) == 1, "exactly one start reached the unit"
    want = count(trace)
    got = {n: await regs.read64(csr.counter_offset(n)) for n in config.COUNTERS}
    assert got == want, f"{got} != {want}"
