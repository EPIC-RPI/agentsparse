"""cocotb environment of the memory-path kernel: AXI-Lite master, calibrated AXI memory
(read side from :class:`agentsparse.hwtools.sim.AxiReadMemory`, plus an in-order write
side for the drain) and the job sequence the card host also follows.

Imported only inside a cocotb simulation (it needs cocotb); the job logic it shares with
the host lives in ``model/`` and ``host/protocol.py``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.hwtools.sim import AxiReadMemory

from ..model import csr


class AxiLiteMaster:
    """Single-outstanding AXI-Lite master on ``<prefix>*`` (the kernel's
    ``s_axi_control_*`` by default)."""

    def __init__(self, dut: Any, prefix: str = "s_axi_control_", clk: str = "ap_clk") -> None:
        self.dut = dut
        self.prefix = prefix
        self.clk = getattr(dut, clk)
        for name in ("awvalid", "wvalid", "bready", "arvalid", "rready"):
            self._s(name).value = 0
        self._s("wstrb").value = 0xF

    def _s(self, name: str) -> Any:
        return getattr(self.dut, f"{self.prefix}{name}")

    async def write(self, offset: int, value: int) -> None:
        s = self._s
        s("awaddr").value = offset
        s("wdata").value = value & 0xFFFFFFFF
        s("awvalid").value = 1
        s("wvalid").value = 1
        aw_done = w_done = False
        while not (aw_done and w_done):
            await ReadOnly()
            aw_now = int(s("awvalid").value) and int(s("awready").value)
            w_now = int(s("wvalid").value) and int(s("wready").value)
            await RisingEdge(self.clk)
            if aw_now:
                aw_done = True
                s("awvalid").value = 0
            if w_now:
                w_done = True
                s("wvalid").value = 0
        s("bready").value = 1
        while True:
            await ReadOnly()
            got = int(s("bvalid").value)
            await RisingEdge(self.clk)
            if got:
                break
        s("bready").value = 0

    async def read(self, offset: int) -> int:
        s = self._s
        s("araddr").value = offset
        s("arvalid").value = 1
        while True:
            await ReadOnly()
            fire = int(s("arready").value)
            await RisingEdge(self.clk)
            if fire:
                break
        s("arvalid").value = 0
        s("rready").value = 1
        while True:
            await ReadOnly()
            if int(s("rvalid").value):
                data = int(s("rdata").value)
                await RisingEdge(self.clk)
                break
            await RisingEdge(self.clk)
        s("rready").value = 0
        return data

    async def read64(self, offset: int) -> int:
        lo = await self.read(offset)
        return lo | (await self.read(offset + 4)) << 32


POISON = 0xA5  # a byte nobody wrote (card memory is not zeroed): never 0
WRITE_KEYS = ("aw_ready_p", "w_ready_p", "b_latency", "b_jitter", "seed")


def outside_reach(reach: list[tuple[int, int]], addr: int, nbytes: int) -> bool:
    """Whether a write of ``nbytes`` at ``addr`` leaves every ``[lo, hi)`` range of
    ``reach`` (an empty ``reach``: nothing is outside)."""
    return bool(reach) and not any(lo <= addr and addr + nbytes <= hi for lo, hi in reach)


class AxiMemory:
    """Drives an AXI4 master's slave side every cycle: reads from ``core`` (an
    :class:`~agentsparse.hwtools.sim.AxiReadMemory`, which may be replaced between jobs),
    writes into ``core.mem`` in order (AW/W/B, when the master has write channels).

    This is the cocotb driver for ``AxiReadMemory`` for any unit with an AXI master:
    signals are ``<prefix>arvalid/arready/araddr/arlen/arid/rvalid/rready/rdata/rid/rlast``
    (and ``aw*/w*/b*``); the clock is ``clk`` or ``ap_clk`` unless named.

        core = AxiReadMemory.hbm_u280(mem, n_ids=4, seed=1)
        cocotb.start_soon(AxiMemory(dut, core, prefix="m_").run())

    Until the reset (``ap_rst_n``, else ``rst_n``, else the name given) is first released
    the slave is held in reset too: its ready and valid outputs stay low and the master's
    signals are not sampled. The master's registers start at random values (the flow's
    random initial state) and a synchronous reset only clears them at the first clock edge,
    so sampling ``arvalid`` in reset would accept a burst the hardware never issued (AXI: a
    slave ignores the bus while reset is asserted).

    The write side by default is ideal: AWREADY and WREADY high every cycle, B the cycle
    after WLAST, each beat's bytes in memory as it arrives (what every earlier record ran
    on). ``write`` (keys :data:`WRITE_KEYS`) makes it closer to the card: AWREADY / WREADY
    high with probability ``aw_ready_p`` / ``w_ready_p``, B ``b_latency`` +
    ``randrange(b_jitter + 1)`` cycles after WLAST, in order, and a burst's bytes reach
    memory only when its B is taken (a read before then sees the old bytes); the draws come
    from ``random.Random(seed * 1000003 + 500 + port)``, one generator per port, re-seeded
    by :meth:`reseed` (the operator test, with each call's read model), in the order the
    fastsim testbench makes them (``operator/fastsim/harness.cpp``), so both simulators
    give the same cycles. A strobed write into a beat never written fills its other bytes
    with :data:`POISON`. :meth:`settled`: every accepted AW has all its beats and every
    burst its B taken.

    A reset asserted again later (a bench that resets the kernel mid-job) resets the slave
    with it, as the card's interconnect is reset with the kernel: every output low while
    the reset is held, the read model's outstanding bursts and every accepted write that
    was not acknowledged dropped (:meth:`drop_outstanding`), nothing sampled.
    """

    def __init__(self, dut: Any, core: AxiReadMemory, prefix: str = "m_axi_gmem_",
                 clk: str | None = None, rst_n: str | None = None,
                 write: dict[str, Any] | None = None, port: int = 0) -> None:
        import random

        self.dut = dut
        self.core = core
        self.prefix = prefix
        self.clk = getattr(dut, clk) if clk else (dut.clk if hasattr(dut, "clk")
                                                  else dut.ap_clk)
        self.has_write = hasattr(dut, f"{prefix}awvalid")
        self.has_strb = hasattr(dut, f"{prefix}wstrb")
        self.has_id = hasattr(dut, f"{prefix}arid")
        self.aw_log: list[tuple[int, int]] = []
        name = rst_n or next((n for n in ("ap_rst_n", "rst_n") if hasattr(dut, n)), None)
        self.rst_n = getattr(dut, name) if name else None
        w = dict(write or {})
        bad = sorted(set(w) - set(WRITE_KEYS))
        if bad:
            raise ValueError(f"write: unknown key(s) {bad}; known: {list(WRITE_KEYS)}")
        self.timed = bool(w)
        self.aw_ready_p = float(w.get("aw_ready_p", 1.0))
        self.w_ready_p = float(w.get("w_ready_p", 1.0))
        self.b_latency = int(w.get("b_latency", 1))
        self.b_jitter = int(w.get("b_jitter", 0))
        self.wseed = int(w.get("seed", 0))
        self.wrng = random.Random(self.wseed * 1000003 + 500 + port)
        self.reach: list[tuple[int, int]] = []  # [lo, hi) a write must lie in (empty: all)
        # A list: a write outside ``reach`` is recorded here (the job fails) instead of
        # raised (the whole simulation fails); the memory-path bench judges per job.
        self.reach_errors: list[str] | None = None
        # A planted fault (benches only): the W beat of this index (counted from 0 since
        # ``w_count`` was last set to 0) is accepted but never stored, as a lost write.
        self.lose_beat: int | None = None
        self.w_count = 0
        self.pending: deque[list[int]] = deque()  # AWs accepted, beats not yet begun
        self.burst: list[int] | None = None  # the burst taking beats: [addr, beats left]
        self.b_owed = 0
        self.bq: deque[tuple[int, list[tuple[int, bytes, int]]]] = deque()  # timed: B queue
        self.open_beats: list[tuple[int, bytes, int]] = []

    def _s(self, name: str) -> Any:
        return getattr(self.dut, f"{self.prefix}{name}")

    def reseed(self, seed: int) -> None:
        """The write side's generator from ``seed`` (a call's read-model seed)."""
        import random

        self.wrng = random.Random(self.wseed * 1000003 + 500 + seed)

    def settled(self) -> bool:
        """Every accepted AW has all its beats and every burst its B taken."""
        return not self.pending and self.burst is None and self.b_owed == 0

    def drop_outstanding(self) -> None:
        """Forget every read burst in flight and every write not yet acknowledged (a reset
        of the slave): their bytes never reach memory."""
        core = self.core
        for q in core.queues.values():
            q.clear()
        core.occupancy = 0
        core._cur_id = None
        self.pending.clear()
        self.burst = None
        self.b_owed = 0
        self.bq.clear()
        self.open_beats = []

    def _quiet(self) -> None:
        for name in ("arready", "rvalid", "rlast") + (
                ("awready", "wready", "bvalid") if self.has_write else ()):
            self._s(name).value = 0

    def _store(self, addr: int, new: bytes, strb: int | None) -> None:
        mem, bpb = self.core.mem, self.core.beat_bytes
        if strb is not None:  # byte enables (operator model/wr_port.py::store)
            old = mem.get(addr, bytes([POISON]) * bpb)
            new = bytes(n if strb >> i & 1 else o
                        for i, (n, o) in enumerate(zip(new, old, strict=True)))
        mem[addr] = new

    async def run(self) -> None:
        s = self._s
        for name in ("arready", "rvalid", "rlast") + (
                ("awready", "wready", "bvalid") if self.has_write else ()):
            s(name).value = 0
        wcycle = 0
        if self.rst_n is not None:  # held in reset with the master: sample nothing yet
            while True:
                await ReadOnly()
                if int(self.rst_n.value):
                    break
                await RisingEdge(self.clk)
            await RisingEdge(self.clk)
        while True:
            if self.rst_n is not None and not int(self.rst_n.value):
                self._quiet()  # reset again: the slave is reset with the master
                self.drop_outstanding()
                await RisingEdge(self.clk)
                continue
            core = self.core
            out = core.begin_cycle()
            s("arready").value = int(out["arready"])
            s("rvalid").value = int(out["rvalid"])
            if out["rvalid"]:
                s("rdata").value = out["rdata"]
                s("rlast").value = int(out["rlast"])
                if self.has_id:
                    s("rid").value = out["rid"]
            if self.timed:
                aw_rdy = self.aw_ready_p >= 1.0 or self.wrng.random() < self.aw_ready_p
                w_rdy = self.w_ready_p >= 1.0 or self.wrng.random() < self.w_ready_p
                b_offered = bool(self.bq) and self.bq[0][0] <= wcycle
            else:
                aw_rdy = w_rdy = True
                b_offered = self.b_owed > 0
            if self.has_write:
                s("awready").value = int(aw_rdy)
                s("wready").value = int(w_rdy)
                s("bvalid").value = int(b_offered)
            await ReadOnly()
            core.end_cycle(bool(int(s("arvalid").value)),
                           int(s("arid").value) if self.has_id else 0,
                           int(s("araddr").value), int(s("arlen").value),
                           bool(int(s("rready").value)))
            bpb = core.beat_bytes
            if not self.has_write:
                await RisingEdge(self.clk)
                continue
            if int(s("awvalid").value) and aw_rdy:
                addr, beats = int(s("awaddr").value), int(s("awlen").value) + 1
                if addr % bpb or addr % core.page_bytes + beats * bpb > core.page_bytes:
                    raise AssertionError(f"bad write burst at {addr:#x}, {beats} beats")
                if outside_reach(self.reach, addr, beats * bpb):
                    why = (f"AW addr {addr:#x} ({beats} beats) outside the memory master "
                           f"{self.prefix} is bound to")
                    if self.reach_errors is None:
                        raise AssertionError(why)
                    self.reach_errors.append(why)
                self.pending.append([addr, beats])
                self.aw_log.append((addr, beats))
            if int(s("wvalid").value) and w_rdy:
                if self.burst is None:
                    if not self.pending:
                        raise AssertionError("W beat with no accepted AW")
                    self.burst = self.pending.popleft()
                new = int(s("wdata").value).to_bytes(bpb, "little")
                strb = int(s("wstrb").value) if self.has_strb else None
                lost = self.lose_beat is not None and self.w_count == self.lose_beat
                self.w_count += 1
                if lost:
                    pass  # the planted lost write: accepted, never stored
                elif self.timed:
                    self.open_beats.append((self.burst[0], new, strb))
                else:
                    self._store(self.burst[0], new, strb)
                self.burst[0] += bpb
                self.burst[1] -= 1
                if int(s("wlast").value):
                    if self.burst[1] != 0:
                        raise AssertionError("WLAST does not end the burst")
                    self.burst = None
                    self.b_owed += 1
                    if self.timed:
                        ready = wcycle + self.b_latency + (
                            self.wrng.randrange(self.b_jitter + 1) if self.b_jitter else 0)
                        self.bq.append((ready, self.open_beats))
                        self.open_beats = []
                elif self.burst[1] == 0:
                    raise AssertionError("write burst longer than its AWLEN")
            if b_offered and int(s("bready").value):
                self.b_owed -= 1
                if self.timed:  # the burst's bytes reach memory with its B
                    for addr, new, strb in self.bq.popleft()[1]:
                        self._store(addr, new, strb)
            if self.timed:
                wcycle += 1
            await RisingEdge(self.clk)


class StreamTap:
    """Every beat of one valid/ready stream (``<prefix>valid/ready/data`` in ``scope``),
    as bytes, while :attr:`on`: the full output a checksum stands for, compared in
    simulation as well as the checksum (the checksum alone is blind to lane order inside
    a beat, ``model/checksum.py``). Sampled once per cycle after the falling edge, like the
    protocol monitor."""

    def __init__(self, scope: Any, clk: Any, prefix: str, nbytes: int) -> None:
        self.valid = getattr(scope, f"{prefix}valid")
        self.ready = getattr(scope, f"{prefix}ready")
        self.data = getattr(scope, f"{prefix}data")
        self.clk, self.nbytes = clk, nbytes
        self.beats: list[bytes] = []
        self.on = False

    async def run(self) -> None:
        from cocotb.triggers import FallingEdge

        while True:
            await FallingEdge(self.clk)
            await ReadOnly()
            if self.on and int(self.valid.value) and int(self.ready.value):
                self.beats.append(int(self.data.value).to_bytes(self.nbytes, "little"))

    def take(self) -> bytes:
        out, self.beats = b"".join(self.beats), []
        return out


class HandshakeCount:
    """Handshakes and stalls of valid/ready streams, counted by the bench while :attr:`on`
    (``streams``: name -> (scope, prefix)): for each, ``<name>_fire`` (valid and ready)
    and ``<name>_stall`` (valid, not ready) cycles. What the kernel's own counters must
    read for the same window, observed at the interface, never taken from the counters
    (a stall counter that also counted fires once survived the merge tier). Sampled once
    per cycle after the falling edge."""

    def __init__(self, clk: Any, streams: dict[str, tuple[Any, str]],
                 window: Any | None = None, sums: dict[str, Any] | None = None) -> None:
        self.clk = clk
        # (scope, prefix[, name of the last flag]): the stream's own <prefix>last by default
        self.sigs = {n: (getattr(s[0], f"{s[1]}valid"), getattr(s[0], f"{s[1]}ready"),
                         getattr(s[0], s[2] if len(s) > 2 else f"{s[1]}last", None))
                     for n, s in streams.items()}
        self.window = window  # a level (the kernel's run): counted cycles, and the gate
        self.sums = dict(sums or {})  # name -> callable, summed over the window's cycles
        self.counts: dict[str, int] = {}
        self.on = False
        self.reset()

    def reset(self) -> None:
        self.counts = {f"{n}_{k}": 0 for n in self.sigs
                       for k in ("fire", "stall", "last_stall")}
        self.counts.update(window=0, **{n: 0 for n in self.sums},
                           **{f"{n}_max": 0 for n in self.sums})

    async def run(self) -> None:
        from cocotb.triggers import FallingEdge

        while True:
            await FallingEdge(self.clk)
            await ReadOnly()
            if not self.on:
                continue
            for n, (v, r, last) in self.sigs.items():
                if int(v.value):
                    self.counts[f"{n}_{'fire' if int(r.value) else 'stall'}"] += 1
                    if not int(r.value) and last is not None and int(last.value):
                        self.counts[f"{n}_last_stall"] += 1  # a stall on the last word
            if self.window is not None and int(self.window.value):
                self.counts["window"] += 1
                for n, f in self.sums.items():
                    v = int(f())
                    self.counts[n] += v
                    self.counts[f"{n}_max"] = max(self.counts[f"{n}_max"], v)


async def start_job(regs: AxiLiteMaster, job_regs: dict[int, int], table: list[int],
                    mem: AxiMemory | None = None) -> tuple[int, int]:
    """Load the table and the registers and start (the card host's order). Returns the
    SCRATCH word read back and the memory model's cycle just before the CTRL write
    (``sim_cycles`` counts from there, as it always has; 0 without ``mem``)."""
    await regs.write(csr.SCRATCH, 0x80000001)
    scratch = await regs.read(csr.SCRATCH)
    await regs.write(csr.TBL_WADDR, 0)
    for word in table:
        await regs.write(csr.TBL_WDATA, word)
    for offset, value in job_regs.items():
        await regs.write(offset, value)
    start_cycle = mem.core.cycle if mem is not None else 0
    await regs.write(csr.CTRL, 1)
    return scratch, start_cycle


async def run_job(regs: AxiLiteMaster, mem: AxiMemory, job_regs: dict[int, int],
                  table: list[int], max_polls: int = 200_000) -> dict[str, Any]:
    """Load the table and registers, start, wait for idle, read the results back. The same
    sequence as ``host/protocol.py`` on the card. ``settled_at_idle``: whether every write
    the kernel issued was acknowledged when STATUS first read idle (the moment the card
    host reads the output region); a kernel that reports idle with writes in flight lets
    the host read output that is not there yet."""
    scratch, start_cycle = await start_job(regs, job_regs, table, mem)
    settled = None
    for _ in range(max_polls):
        status = await regs.read(csr.STATUS)
        if not status & 1:
            settled = mem.settled()
            break
    counters = {name: await regs.read64(csr.counter_offset(name)) for name in csr.COUNTERS}
    if status & 1:
        raise AssertionError(
            f"job did not finish within {max_polls} status polls "
            f"({counters.get('busy_cycles')} busy cycles; a job longer than about 400 k "
            "cycles is a card-only point, the Python memory model runs ~20 k cycles/s): "
            f"STATUS {status:#x}, counters {counters}")
    checksum = await regs.read64(csr.CHECKSUM)
    return {"counters": counters, "checksum": checksum, "scratch": scratch,
            "sim_cycles": mem.core.cycle - start_cycle, "settled_at_idle": settled}
