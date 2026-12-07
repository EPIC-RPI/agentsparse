"""cocotb bench of a TAPA-compiled kernel (kernel_rtl.cpp or kernel_async.cpp, built by
build.py), the same before and after `asp floorplan apply` with either reset tree. The
host side is cocotbext-axi: an AXI-lite master on s_axi_control (TAPA's control block)
and AXI RAMs on m_axi_src and m_axi_dst. Four scenarios in order:

1. a power-up reset of 20 cycles, then ap_start written over AXI-lite 200 cycles later;
2. a reset, then ap_start written as the first AXI-lite access after release (the
   arguments are reset to zero: an empty job every task starts and ends at once, within a
   few cycles of release), then the arguments and a job;
3. back-to-back jobs: three started by host writes (each after the last ap_done), then
   auto-restart (ap_ctrl bit 7) for three jobs;
4. a reset in the middle of a long job (which also clears the control block), then a job.

Per job: the output words (dst[i] = (src[i] + k) * 3) are checked; per scenario: the read
addresses on m_axi_src and the write addresses on m_axi_dst, and the starts each task
accepted (ap_start with ap_ready, one per job). Everything is written to $ASP_FP_TRACE so
the test can compare the designs."""

import json
import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge
from cocotbext.axi import AxiBus, AxiLiteBus, AxiLiteMaster, AxiRam

from agentsparse.flow.tb import value_of

CTRL, SRC, DST, N, K = 0x00, 0x10, 0x1C, 0x28, 0x30
SRC_BASE, DST_BASE = 0x1000, 0x8000
TASKS = ("FpMem_0", "FpUnit_0", "FpNb_0", "FpStore_0")
M32 = 0xFFFFFFFF


class Monitor:
    """AR addresses on src, AW addresses on dst, starts accepted per task."""

    def __init__(self, dut):
        self.dut = dut
        self.reset()

    def reset(self):
        self.cycle = getattr(self, "cycle", 0)
        self.ar, self.aw = [], []
        self.starts = dict.fromkeys(TASKS, 0)

    async def run(self):
        d = self.dut
        while True:
            await FallingEdge(d.ap_clk)
            self.cycle += 1
            if not value_of(d.ap_rst_n):
                continue
            if value_of(d.m_axi_src_ARVALID) and value_of(d.m_axi_src_ARREADY):
                self.ar.append(value_of(d.m_axi_src_ARADDR))
            if value_of(d.m_axi_dst_AWVALID) and value_of(d.m_axi_dst_AWREADY):
                self.aw.append(value_of(d.m_axi_dst_AWADDR))
            for t in TASKS:
                inst = getattr(d, t)
                if value_of(inst.ap_start) and value_of(inst.ap_ready):
                    self.starts[t] += 1

    def take(self) -> dict:
        out = {"ar": self.ar, "aw": self.aw, "starts": dict(self.starts)}
        self.reset()
        return out


async def reset(dut, cycles: int) -> None:
    dut.ap_rst_n.value = 0
    await ClockCycles(dut.ap_clk, cycles)
    await FallingEdge(dut.ap_clk)
    dut.ap_rst_n.value = 1


async def args(axil, n: int, k: int) -> None:
    await axil.write_dword(SRC, SRC_BASE)
    await axil.write_dword(SRC + 4, 0)
    await axil.write_dword(DST, DST_BASE)
    await axil.write_dword(DST + 4, 0)
    await axil.write_dword(N, n)
    await axil.write_dword(K, k)


async def wait_done(dut, axil, limit: int = 200000) -> None:
    for _ in range(limit // 8):
        if (await axil.read_dword(CTRL)) & 0x2:  # ap_done (clear on read)
            return
    raise AssertionError("no ap_done")


def check(dst: AxiRam, src_words: list[int], n: int, k: int) -> list[int]:
    got = [int.from_bytes(dst.read(DST_BASE + 4 * i, 4), "little") for i in range(n)]
    want = [((w + k) * 3) & M32 for w in src_words[:n]]
    assert got == want, f"k={k}: got {got[:8]}..., want {want[:8]}..."
    return got


@cocotb.test()
async def four_scenarios(dut):
    r = random.Random(int(os.environ.get("ASP_FP_SEED", "3")))
    cocotb.start_soon(Clock(dut.ap_clk, 10, unit="ns").start())
    dut.ap_rst_n.value = 0
    axil = AxiLiteMaster(AxiLiteBus.from_prefix(dut, "s_axi_control"), dut.ap_clk,
                         dut.ap_rst_n, reset_active_level=False)
    src = AxiRam(AxiBus.from_prefix(dut, "m_axi_src"), dut.ap_clk, dut.ap_rst_n,
                 reset_active_level=False, size=1 << 16)
    dst = AxiRam(AxiBus.from_prefix(dut, "m_axi_dst"), dut.ap_clk, dut.ap_rst_n,
                 reset_active_level=False, size=1 << 16)
    words = [r.getrandbits(32) for _ in range(1024)]
    src.write(SRC_BASE, b"".join(w.to_bytes(4, "little") for w in words))
    mon = Monitor(dut)
    cocotb.start_soon(mon.run())
    trace: dict = {}

    def clear_dst(n):
        dst.write(DST_BASE, bytes(4 * n))

    # 1. power-up reset, ap_start long after
    await reset(dut, 20)
    await ClockCycles(dut.ap_clk, 200)
    mon.reset()
    clear_dst(64)
    await args(axil, 64, 5)
    await axil.write_dword(CTRL, 1)
    await wait_done(dut, axil)
    trace["s1"] = {"words": check(dst, words, 64, 5), **mon.take()}

    # 2. ap_start right after release: first an empty job, then a job
    await reset(dut, 20)
    mon.reset()
    released = mon.cycle
    await axil.write_dword(CTRL, 1)
    start_after = mon.cycle - released  # cycles from release to the start write's end
    await wait_done(dut, axil)
    clear_dst(48)
    await args(axil, 48, 77)
    await axil.write_dword(CTRL, 1)
    await wait_done(dut, axil)
    trace["s2"] = {"words": check(dst, words, 48, 77), **mon.take(),
                   "start_after_release": start_after}

    # 3. back to back: three jobs by host writes, then auto-restart
    got = []
    for k in (1, 2, 3):
        clear_dst(40)
        await axil.write_dword(K, k)
        await axil.write_dword(N, 40)
        await axil.write_dword(CTRL, 1)
        await wait_done(dut, axil)
        got += check(dst, words, 40, k)
    host = mon.take()
    clear_dst(40)
    await axil.write_dword(K, 9)
    await axil.write_dword(CTRL, 0x81)  # ap_start with auto-restart
    while mon.starts["FpStore_0"] < 3:
        await ClockCycles(dut.ap_clk, 50)
    await axil.write_dword(CTRL, 0x0)  # auto-restart off: the running job ends
    for _ in range(4000):
        if (await axil.read_dword(CTRL)) & 0x4:  # ap_idle
            break
    auto = mon.take()
    assert auto["starts"]["FpStore_0"] >= 3
    trace["s3"] = {"words": got + check(dst, words, 40, 9), "ar": host["ar"],
                   "aw": host["aw"], "starts": host["starts"],
                   "auto_jobs": auto["starts"]["FpStore_0"], "auto_starts": auto["starts"]}
    assert len(set(auto["starts"].values())) == 1, auto["starts"]  # one start per task per job

    # 4. a reset in the middle of a long job, then a job
    clear_dst(1024)
    await args(axil, 1024, 11)
    await axil.write_dword(CTRL, 1)
    await ClockCycles(dut.ap_clk, 300)
    await reset(dut, 20)
    mon.reset()
    clear_dst(56)
    await args(axil, 56, 4)
    await axil.write_dword(CTRL, 1)
    await wait_done(dut, axil)
    trace["s4"] = {"words": check(dst, words, 56, 4), **mon.take()}
    for s, jobs in (("s1", 1), ("s2", 2), ("s4", 1)):
        assert set(trace[s]["starts"].values()) == {jobs}, (s, trace[s]["starts"])
    assert set(trace["s3"]["starts"].values()) == {3}, trace["s3"]["starts"]
    if os.environ.get("ASP_FP_TRACE"):
        Path(os.environ["ASP_FP_TRACE"]).write_text(json.dumps(trace))
