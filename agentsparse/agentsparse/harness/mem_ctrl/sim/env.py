"""cocotb drivers of the mem-ctrl harness: the DRAM device model on the controller's
command and read-data buses, and the user side for direct controller tests. They move
signals and log; every expected value comes from ``model/`` (hardware-style G5).

Every cycle the DRAM driver (1) presents the read beat due in this cycle (``Dram.tick``),
then (2) at ``ReadOnly`` samples the row and column buses and hands any command to the
device, whose checker raises ``TimingViolation`` (the test fails) on a broken constraint.
Commands are ignored until reset is first released (registers start at random values in
simulation, so the buses can be high before reset). A reset asserted again later (a bench
that resets the controller mid-traffic) re-initialises the device with it, as a controller
reset re-runs the device's initialisation: banks closed, reads in flight dropped, the
device's clock and refresh count restarted, its contents kept (:meth:`DramDriver.reinit`).
"""

from __future__ import annotations

import random
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model import config, dram, timing


def unpack(value: int, width: int, n: int) -> list[int]:
    """A packed SystemVerilog array ``[n][width]`` as a list, entry 0 first."""
    return [(value >> (k * width)) & ((1 << width) - 1) for k in range(n)]


class DramDriver:
    """The device model on the DRAM buses of ``dut`` (an mc_top or mc_sim_top)."""

    def __init__(self, dut: Any, p: dict[str, Any], *, refresh: bool = True) -> None:
        self.dut, self.p = dut, p
        self.ts = timing.load(str(p["TIMING"]))
        self.dev = dram.Dram(self.ts, p, refresh_required=bool(refresh and p["REFRESH"]))
        self.cycle = 0
        self.live = False  # reset has been released once
        self.cmd_log: list[tuple[int, str, int]] = []  # (cycle, command, bank), if logging
        self.log = False

    def _row(self, c: int) -> None:
        d, p = self.dut, self.p
        if not int(d.row_valid.value):
            return
        code, bank, row = int(d.row_cmd.value), int(d.row_bank.value), int(d.row_addr.value)
        if code == p["ROW_ACT"]:
            self.dev.act(c, bank, row)
        elif code == p["ROW_PRE"]:
            self.dev.pre(c, bank)
        elif code == p["ROW_PREA"]:
            self.dev.prea(c)
        else:
            self.dev.ref(c)
        if self.log:
            self.cmd_log.append((c, ("ACT", "PRE", "PREA", "REF")[code], bank))

    def reinit(self) -> None:
        """The device after a reset with the controller: a fresh device (banks closed,
        nothing pending, counts zero, its cycle 0) holding the same contents. A MODELLING
        ASSUMPTION: the controller issues no initialisation after a reset (no PREA, no
        mode-register sequence), so the bench re-initialises the device with it; against
        a device left live (banks open, reads in flight) the controller would issue ACT to
        an open bank. What this tests is that the controller leaves nothing behind."""
        data = self.dev.data
        self.dev = dram.Dram(self.ts, self.p, refresh_required=self.dev.refresh_required)
        self.dev.data = data
        self.cycle = 0
        self.live = False

    async def run(self) -> None:
        d = self.dut
        d.dram_valid.value = 0
        d.dram_data.value = 0
        while True:
            await RisingEdge(d.clk)
            if not self.live:
                await ReadOnly()
                self.live = bool(int(d.rst_n.value))
                continue
            if not int(d.rst_n.value):  # reset again: the device is re-initialised
                d.dram_valid.value = 0
                self.reinit()
                continue
            beat = self.dev.tick(self.cycle)
            d.dram_valid.value = int(beat is not None)
            if beat is not None:
                d.dram_data.value = int.from_bytes(beat, "little")
            await ReadOnly()
            self._row(self.cycle)
            if int(d.col_valid.value):
                self.dev.rd(self.cycle, int(d.col_bank.value), int(d.col_addr.value))
                if self.log:
                    self.cmd_log.append((self.cycle, "RD", int(d.col_bank.value)))
            assert not int(d.lost.value), f"cycle {self.cycle}: read beat with no RD out"
            self.cycle += 1


async def start(dut: Any, p: dict[str, Any], *, refresh: bool = True,
                idle: dict[str, int] | None = None) -> DramDriver:
    """Clock, reset (inputs in ``idle`` held low first) and the DRAM driver."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name, value in (idle or {}).items():
        getattr(dut, name).value = value
    dut.cnt_clear.value = 0
    dut.rst_n.value = 0
    drv = DramDriver(dut, p, refresh=refresh)
    cocotb.start_soon(drv.run())
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    return drv


def read_counters(dut: Any, p: dict[str, Any]) -> dict[str, int]:
    vals = unpack(int(dut.cnt.value), p["CNT_W"], p["N_CNT"])
    return dict(zip(config.COUNTERS, vals, strict=True))


class UserDriver:
    """The user side of a bare mc_top: offers ``requests`` ((byte address, beats, tag)) in
    order with seeded random valid gaps, and takes responses with a seeded random ready.
    Logs each accepted request's cycle and each response beat (cycle, data, tag, last)."""

    def __init__(self, dut: Any, requests: list[tuple[int, int, int]], seed: int,
                 p_req: float = 0.9, p_rsp: float = 0.9) -> None:
        self.dut, self.reqs = dut, list(requests)
        self.rng = random.Random(seed)
        self.p_req, self.p_rsp = p_req, p_rsp
        self.accepted: list[int] = []
        self.rsp: list[tuple[int, bytes, int, bool]] = []

    async def run(self, max_cycles: int, bb: int) -> int:
        """Drive until every response beat arrived or ``max_cycles``. An offered request
        stays offered, unchanged, until the controller takes it (valid/ready: a refused
        request is never withdrawn); a new gap is drawn only
        after a request was taken."""
        d = self.dut
        k, cyc = 0, 0
        total = sum(b for _, b, _ in self.reqs)
        held = False
        while cyc < max_cycles and len(self.rsp) < total:
            offer = held or (k < len(self.reqs) and self.rng.random() < self.p_req)
            d.req_valid.value = int(offer)
            if offer:
                a, b, t = self.reqs[k]
                d.req_addr.value, d.req_beats.value, d.req_tag.value = a, b, t
            d.rsp_ready.value = int(self.rng.random() < self.p_rsp)
            await ReadOnly()
            held = offer
            if offer and int(d.req_ready.value):
                self.accepted.append(cyc)
                k += 1
                held = False
            if int(d.rsp_valid.value) and int(d.rsp_ready.value):
                self.rsp.append((cyc, int(d.rsp_data.value).to_bytes(bb, "little"),
                                 int(d.rsp_tag.value), bool(int(d.rsp_last.value))))
            await RisingEdge(d.clk)
            cyc += 1
        d.req_valid.value = 0
        return cyc
