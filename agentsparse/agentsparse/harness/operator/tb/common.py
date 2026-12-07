"""The operator unit environment: cocotb drivers for a module with the operator slot's
ports (``harness.md``, operator), shared by the harness's own testbenches and by every
study whose units sit in the slot. They move signals and log what crossed each interface;
every expected value comes from a golden function in ``model/`` (hardware-style G5).

One clocked loop (:class:`OperatorUnitEnv`) drives every interface of the module under
test once per cycle: inputs are written just after the clock edge (the falling edge by
default, as ``agentsparse.flow.tb.Bench``), every handshake is decided at ``ReadOnly``
(all combinational paths settled), and a transfer is a valid/ready pair high there, taken
at the next rising edge. The parts attach by the ports the module has:

- ``in_*``: a :class:`StreamSource` of ``(word, last)``, offered with probability ``p_in``
  per cycle and held until taken;
- ``req_*`` / ``rsp_*``: a memory. :class:`FixedMemory` answers each request after a fixed
  (or seeded random) latency, per tag in order, with optional ready gaps and an
  outstanding cap (a stress or cycle-model memory). :class:`OperandMemory` serves each
  operand region from its own ``agentsparse.hwtools.sim.AxiReadMemory`` preset
  (``hbm_u280``: the U280 pseudo-channel's measured round trip and 17-request cap;
  ``hbm_u280_banks`` / ``hbm_u280_banks2``: plus its bank structure), as the operator
  shell places each operand on its own pseudo-channel: the card's memory, cycle by cycle;
- ``wr_*`` (the slot's write port, ``kernel.write_port``): a :class:`WritePort`
  (``write=``), the shell's ``op_wr_adapter`` as the unit sees it: requests and beats
  taken with gaps, each burst acknowledged after a seeded delay, ``wr_pending`` as the
  adapter presents it, the burst, page and beat rules checked, the beats (with their
  byte enables) written into the image the read memory serves, so a read-back sees them;
- ``out_*``: a sink, ready with probability ``p_out``;
- synchronous-read RAMs of a submodule's neighbours: :class:`Ram`;
- anything else through ``hooks`` with ``drive(env)`` and ``sample(env)``.

Besides the transfers, the loop counts ``active_cycles``: cycles with a read outstanding
at the memory, ``req_valid`` or ``rsp_valid`` high, the unit-level twin of the shell's
``res_active_cycles`` counter (``rtl/op_active.sv``). :func:`report_traffic` turns one
call's counts into the harness's behaviour metrics (``bytes_read``, ``requests``,
``beats_per_request``, ``port_efficiency`` as a fraction, ``cycles``, ``elems``,
``res_active_cycles``, ``active_port_efficiency``, ``preamble_cycles``) for the flow's
function record and, under ``asp harness sim --level unit``, for a ``behaviour`` record
naming the memory preset. :meth:`OperatorUnitEnv.attach_monitors` starts the protocol
monitor (stream rules on ``in``/``out``, request/response rules) in one line.

Earlier names stay: :class:`SlotEnv` (the harness's first driver, now a thin layer over
:class:`OperatorUnitEnv`), ``Env``, ``Source`` and ``CardMemory``.
"""

from __future__ import annotations

import json
import os
import random
from collections import deque
from collections.abc import Callable
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge

from agentsparse.flow import tb
from agentsparse.harness import reset
from agentsparse.harness.operator.model import config

P = config.params(json.loads(os.environ.get("ASP_TB_OP_PARAMS", "{}")))

# TB_MEM -> AxiReadMemory preset (a study parameter that picks the testbench's memory;
# 0 is a FixedMemory). Kept as the sparse-attention study numbered them.
PRESETS = {1: "hbm_u280", 2: "hbm_u280_banks", 3: "hbm_u280_banks2"}
# Idle values of the slot's inputs (for start(dut, IDLE)).
# The write port's inputs (a unit with wr_*): :func:`start` drives those the module has.
WR_IDLE = {"wr_ready": 0, "wr_dready": 0, "wr_pending": 0}
IDLE = {"start": 0, "cfg_user": 0, "cfg_frames": 0, "cfg_opnd_base": 0, "cfg_opnd_bytes": 0,
        "in_valid": 0, "in_data": 0, "in_last": 0, "req_ready": 0, "rsp_valid": 0,
        "rsp_data": 0, "rsp_tag": 0, "rsp_last": 0, "out_ready": 0, **WR_IDLE}
# the memory name of a FixedMemory (not a card model: never a behaviour record) and the
# file report_traffic appends to under `asp harness sim --level unit`
from agentsparse.harness.operator.cli import FIXED_MEMORY as FIXED  # noqa: E402
from agentsparse.harness.operator.cli import TRAFFIC_ENV  # noqa: E402


def signed(v: int, bits: int) -> int:
    return v - (1 << bits) if v >> (bits - 1) & 1 else v


def has(dut: Any, name: str) -> bool:
    try:
        getattr(dut, name)
    except AttributeError:
        return False
    return True


async def start(dut: Any, idle: dict[str, int]) -> None:
    """Clock, idle inputs, three cycles of reset; returns just after a falling edge (where
    :class:`OperatorUnitEnv` with the default edge expects to be called). The write
    port's inputs (:data:`WR_IDLE`) are driven only on a module that has them."""
    idle = {k: v for k, v in idle.items() if k not in WR_IDLE or has(dut, k)}
    tb.clean_start(dut.clk)  # no phantom edge at time 0 (flow.tb.clean_start)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name, value in idle.items():
        getattr(dut, name).value = value
    reset.follow(dut)  # a unit's rst_ni, as the shell drives it
    dut.rst_n.value = 0
    for _ in range(3):
        tb.drive_reset_junk(dut, idle)  # stream payload random in reset (flow.tb)
        await FallingEdge(dut.clk)
    for name, value in idle.items():
        getattr(dut, name).value = value
    dut.rst_n.value = 1


async def start_clock_and_reset(dut: Any, clk: str = "clk", rst: str = "rst_n",
                                low: tuple[str, ...] = ()) -> None:
    """Clock, ``low`` inputs at 0, three cycles of reset; returns just after a rising
    edge (the discipline of :class:`SlotEnv`)."""
    tb.clean_start(getattr(dut, clk))  # no phantom edge at time 0 (flow.tb.clean_start)
    cocotb.start_soon(Clock(getattr(dut, clk), 10, unit="ns").start())
    for name in low:
        getattr(dut, name).value = 0
    reset.follow(dut, clk, rst)  # a unit's rst_ni, as the shell drives it
    getattr(dut, rst).value = 0
    for _ in range(3):
        await RisingEdge(getattr(dut, clk))
    getattr(dut, rst).value = 1
    await RisingEdge(getattr(dut, clk))


def pack_opnds(bases: list[int], nbytes: list[int], addr_w: int = 64,
               bytes_w: int = 32) -> tuple[int, int]:
    """cfg_opnd_base / cfg_opnd_bytes vectors (entry k at [k*addr_w +: addr_w] /
    [k*bytes_w +: bytes_w])."""
    b = sum((v & (2**addr_w - 1)) << (addr_w * k) for k, v in enumerate(bases))
    n = sum((v & (2**bytes_w - 1)) << (bytes_w * k) for k, v in enumerate(nbytes))
    return b, n


class StreamSource:
    """Words for ``in_*``; logs the cycle of each transfer."""

    def __init__(self, words: list[int], lasts: list[bool] | None = None) -> None:
        self.words = deque(words)
        self.lasts = deque(lasts or [False] * len(words))
        self.offered = False
        self.cycles: list[int] = []


class FixedMemory:
    """Requests answered after ``latency`` cycles (an int, or a ``(lo, hi)`` range drawn
    per request), beats per tag in request order, a ready tag chosen at random; requests
    taken with probability ``p_req`` while fewer than ``max_outstanding`` are
    outstanding, a beat offered with probability ``p_rsp``. A read of an address the
    image does not hold fails the test."""

    name = FIXED

    def __init__(self, image: dict[int, bytes], beat_bytes: int, latency: Any = 1,
                 max_outstanding: int | None = None, p_req: float = 1.0,
                 p_rsp: float = 1.0, seed: int = 0) -> None:
        self.image, self.bb, self.latency = image, beat_bytes, latency
        self.max_outstanding, self.p_req, self.p_rsp = max_outstanding, p_req, p_rsp
        self.rng = random.Random(seed)
        self.queues: dict[int, deque[tuple[int, int, bool]]] = {}
        self.outstanding = 0
        self.cur: int | None = None
        self.reqs: list[tuple[int, int, int]] = []  # (tag, addr, beats)
        self.beats = 0

    def begin(self, cycle: int, req_addr: int) -> dict[str, int]:
        room = self.max_outstanding is None or self.outstanding < self.max_outstanding
        out = {"req_ready": int(room and self.rng.random() < self.p_req), "rsp_valid": 0}
        if self.cur is None:
            ready = [t for t, q in self.queues.items() if q and q[0][0] <= cycle]
            if ready and self.rng.random() < self.p_rsp:
                self.cur = self.rng.choice(ready)
        if self.cur is not None:
            _, addr, last = self.queues[self.cur][0]
            out.update(rsp_valid=1, rsp_data=int.from_bytes(self.image[addr], "little"),
                       rsp_tag=self.cur, rsp_last=int(last))
        return out

    def end(self, cycle: int, req: tuple[int, int, int] | None, rsp_taken: bool) -> None:
        if req is not None:
            tag, addr, n = req
            self.reqs.append(req)
            self.outstanding += 1
            lat = self.latency if isinstance(self.latency, int) else self.rng.randint(
                *self.latency)
            q = self.queues.setdefault(tag, deque())
            for k in range(n):
                assert addr + k * self.bb in self.image, f"read of unmapped {addr:#x}"
                q.append((cycle + lat, addr + k * self.bb, k == n - 1))
        if rsp_taken and self.cur is not None:
            self.outstanding -= int(self.queues[self.cur].popleft()[2])
            self.beats += 1
            self.cur = None

    def in_flight(self) -> int:
        """Requests accepted whose last beat has not been taken."""
        return self.outstanding

    def stats(self) -> dict[str, Any]:
        return {"requests": len(self.reqs), "beats": self.beats}


class WritePort:
    """The slot's write port as ``op_wr_adapter`` presents it to a unit (golden:
    ``model/wr_port.py``), writing into ``image`` (the beat-address dict a
    :class:`FixedMemory` or :class:`OperandMemory` region serves, so a read-back sees the
    writes): a burst request is taken with probability ``p_req`` while fewer than
    ``max_pending`` (the adapter's ``WR_MAX_PEND``) are pending, a beat of a taken burst
    with probability ``p_data``, each burst acknowledged ``ack`` cycles (an int or a
    ``(lo, hi)`` range drawn per burst) after its last beat, but as the adapter's AXI B
    channel does: in order and at most one a cycle (a later one waits); ``wr_pending`` counts bursts
    taken and not yet acknowledged, updated the cycle after, as the adapter's register.

    Checked every cycle: a burst's address beat-aligned, 1..``MAX_BURST`` beats, inside
    one ``PAGE_BYTES`` page (``wr_port.check_burst``); a write to an address the image
    does not hold (``strict``); ``wr_dlast`` on a burst's last beat only; a request or a
    beat offered and not taken stays offered with the same payload (the stream rule).
    With ``wr_dstrb`` (the module has the port) byte i of a beat is written only when bit
    i is set (``wr_port.store``). Logs ``bursts`` (``(addr, beats)``) and ``writes``
    (``(addr, data, strb)``); :meth:`check_idle` at the end of a call: every burst
    written and acknowledged."""

    def __init__(self, image: dict[int, bytes], seed: int = 0, p_req: float = 1.0,
                 p_data: float = 1.0, ack: Any = 1, max_pending: int | None = None,
                 strict: bool = True) -> None:
        self.image, self.rng = image, random.Random(seed)
        self.p_req, self.p_data, self.ack, self.strict = p_req, p_data, ack, strict
        self.max_pending = P["WR_MAX_PEND"] if max_pending is None else max_pending
        self.open: deque[list[int]] = deque()  # [address, beats, beats written]
        self.acks: list[int] = []  # cycle of each pending acknowledgement
        self.pending = 0
        self.bursts: list[tuple[int, int]] = []
        self.writes: list[tuple[int, int, int]] = []
        self._held: dict[str, tuple[int, ...] | None] = {"wr": None, "wd": None}

    @property
    def requests(self) -> int:
        return len(self.bursts)

    def drive(self, env: OperatorUnitEnv) -> None:
        d = env.dut
        room = self.pending < self.max_pending
        d.wr_ready.value = int(room and self.rng.random() < self.p_req)
        d.wr_dready.value = int(bool(self.open) and self.rng.random() < self.p_data)
        d.wr_pending.value = self.pending

    def _stable(self, which: str, valid: bool, taken: bool, payload: tuple[int, ...]) -> None:
        held = self._held[which]
        if held is not None:
            assert valid and payload == held, (
                f"write port {which}: an offer not taken was dropped or changed "
                f"({held} -> {payload if valid else 'withdrawn'})")
        self._held[which] = payload if valid and not taken else None

    def sample(self, env: OperatorUnitEnv) -> None:
        from agentsparse.harness.operator.model import wr_port

        d = env.dut
        if env._in_reset():
            self._held = {"wr": None, "wd": None}
            return
        bb = P["BEAT_BYTES"]
        rv, rr = int(d.wr_valid.value), int(d.wr_ready.value)
        req = (int(d.wr_addr.value), int(d.wr_beats.value)) if rv else ()
        self._stable("wr", bool(rv), bool(rv and rr), req)
        dv, dr = int(d.wr_dvalid.value), int(d.wr_dready.value)
        strb = int(d.wr_dstrb.value) if has(d, "wr_dstrb") and dv else (1 << bb) - 1
        beat = (int(d.wr_data.value), strb, int(d.wr_dlast.value)) if dv else ()
        self._stable("wd", bool(dv), bool(dv and dr), beat)
        if rv and rr:
            a, n = req
            wr_port.check_burst(a, n, P)
            self.open.append([a, n, 0])
            self.bursts.append((a, n))
            self.pending += 1
        if dv and dr:
            assert self.open, "a write beat taken with no burst requested"
            b = self.open[0]
            addr = b[0] + b[2] * bb
            data, strb, last = beat
            if self.strict:
                assert addr in self.image, f"write of unmapped {addr:#x}"
            old = self.image.get(addr, bytes(bb))
            self.image[addr] = wr_port.store(old, data.to_bytes(bb, "little"), strb)
            self.writes.append((addr, data, strb))
            b[2] += 1
            assert bool(last) == (b[2] == b[1]), \
                f"wr_dlast {'on' if last else 'missing on'} beat {b[2]} of {b[1]} at {b[0]:#x}"
            if b[2] == b[1]:
                self.open.popleft()
                lat = self.ack if isinstance(self.ack, int) else self.rng.randint(*self.ack)
                # op_wr_adapter: one B a cycle, in order (AWID 0): never before the
                # previous burst's acknowledgement, never on the same cycle
                at = env.cycle + lat
                if self.acks:
                    at = max(at, self.acks[-1] + 1)
                self.acks.append(at)
        if self.acks and self.acks[0] <= env.cycle:
            self.acks.pop(0)
            self.pending -= 1

    def check_idle(self) -> None:
        """Every requested burst written and acknowledged (call after a call's ``done``:
        a unit that ends its call with writes in flight fails here)."""
        assert not self.open, f"bursts requested and not written: {list(self.open)}"
        assert self.pending == 0, f"{self.pending} bursts not acknowledged at the end"


class OperandMemory:
    """The card's memory behind ``req_*``/``rsp_*``: one ``AxiReadMemory`` preset per
    operand region ``(base, image)`` (the shell places operands on distinct
    pseudo-channels); a request goes to the region holding its address, the response
    stream takes one offered beat per cycle (the lower region first when two offer).
    ``preset`` defaults to the process's selected preset (``asp harness sim --memory``,
    ``ASP_MP_MEMORY``, else ``hbm_u280_banks2``); ``n_ids`` is ``2**TAG_W``."""

    def __init__(self, regions: list[tuple[int, dict[int, bytes]]], preset: str | None = None,
                 seed: int = 0, n_ids: int = 4) -> None:
        from agentsparse.harness.memory_path.sim.memory import selected_preset
        from agentsparse.hwtools.sim import AxiReadMemory

        self.name = preset or selected_preset()
        self.bases = [b for b, _ in regions]
        self.mems = [AxiReadMemory.preset(self.name, img, n_ids=n_ids, seed=seed + i)
                     for i, (_, img) in enumerate(regions)]
        self.offer: list[dict[str, Any]] = []
        self.target = 0
        self.taken: int | None = None
        self.reqs: list[tuple[int, int, int]] = []
        self.outstanding = 0  # requests whose last beat has not been taken

    def _region(self, addr: int) -> int:
        return max((i for i, b in enumerate(self.bases) if addr >= b), default=0)

    def begin(self, cycle: int, req_addr: int) -> dict[str, int]:
        self.offer = [m.begin_cycle() for m in self.mems]
        self.target = self._region(req_addr)
        out = {"req_ready": int(self.offer[self.target]["arready"]), "rsp_valid": 0}
        self.taken = next((i for i, o in enumerate(self.offer) if o["rvalid"]), None)
        if self.taken is not None:
            o = self.offer[self.taken]
            out.update(rsp_valid=1, rsp_data=o["rdata"], rsp_tag=o["rid"],
                       rsp_last=int(o["rlast"]))
        return out

    def end(self, cycle: int, req: tuple[int, int, int] | None, rsp_taken: bool) -> None:
        if req is not None:
            self.reqs.append(req)
            self.outstanding += 1
        if rsp_taken and self.taken is not None and self.offer[self.taken]["rlast"]:
            self.outstanding -= 1
        for i, m in enumerate(self.mems):
            ar = req is not None and i == self.target
            tag, addr, n = req if ar else (0, 0, 1)
            m.end_cycle(ar, tag, addr, n - 1, rsp_taken and i == self.taken)

    def in_flight(self) -> int:
        return self.outstanding

    def stats(self) -> dict[str, Any]:
        st = [m.stats() for m in self.mems]
        return {"requests": len(self.reqs), "beats": sum(s["beats"] for s in st),
                "activations": sum(s["activations"] for s in st),
                "bank_wait_cycles": sum(s["bank_wait_cycles"] for s in st),
                "row_hits": sum(s["row_hits"] for s in st)}


class Ram:
    """A synchronous-read RAM a neighbour owns: ``rd`` names the module's read ports
    (``<rd>_addr`` out, ``<rd>_data`` in, data one cycle after the address), ``wr`` its
    write ports (``<wr>_en``, ``<wr>_addr``, ``<wr>_data``; applied at the edge,
    read-before-write)."""

    def __init__(self, words: dict[int, int], rd: str = "rd", wr: str | None = None) -> None:
        self.words, self.rd, self.wr = words, rd, wr
        self.next = 0


class OperatorUnitEnv:
    """The clocked loop around a module with (some of) the slot's ports (module doc).

    ``edge``: ``"falling"`` (inputs written just after the falling edge; call :meth:`run`
    right after :func:`start`) or ``"rising"`` (just after the rising edge, as
    :func:`start_clock_and_reset` leaves it). Logs ``out`` (output words as integers, or
    as ``out_bytes``-long little-endian bytes), ``out_lasts``, ``out_cycles``, ``dones``
    (cycles of each ``done``) and ``active_cycles``. ``write``: a :class:`WritePort` on
    the module's ``wr_*`` (checked idle after each call's ``done``)."""

    IDLE = IDLE  # the slot's idle inputs, the write port's included (start() takes them)

    def __init__(self, dut: Any, seed: int, *, source: StreamSource | None = None,
                 memory: Any = None, p_in: float = 1.0, p_out: float = 1.0,
                 out_w: int | None = None, hooks: list[Any] | None = None,
                 rams: list[Ram] | None = None, edge: str = "falling",
                 out_bytes: int | None = None, write: WritePort | None = None) -> None:
        if edge not in ("falling", "rising"):
            raise ValueError(f"edge {edge!r}: falling or rising")
        self.dut, self.rng = dut, random.Random(seed)
        self.source, self.memory, self.p_in, self.p_out = source, memory, p_in, p_out
        self.write = write
        self.hooks = [*(hooks or []), *([write] if write is not None else [])]
        self.rams = rams or []
        self.out_w, self.out_bytes = out_w, out_bytes
        self.edge = FallingEdge if edge == "falling" else RisingEdge
        self.out: list[Any] = []
        self.out_lasts: list[bool] = []
        self.out_cycles: list[int] = []
        self.done_cycles: list[int] = []
        self.cycle = 0
        self.active_cycles = 0
        self._has_called = False
        self._in_call = False
        self._call_stats: dict[str, Any] | None = None
        self.has_out, self.has_done = has(dut, "out_valid"), has(dut, "done")
        self.has_req = has(dut, "req_valid")
        self.monitors: list[Any] = []  # stepped in this loop (falling-edge discipline)

    @property
    def dones(self) -> Any:
        """Cycles of each ``done`` pulse."""
        return self.done_cycles

    # ── one call ─────────────────────────────────────────────────────────────────────────

    def configure(self, frames: int, cfg_user: int, bases: list[int] | None = None,
                  nbytes: list[int] | None = None) -> None:
        """Write ``cfg_frames``, ``cfg_user`` and the operand table (entry k's base and
        byte count) for the next ``start`` pulse; widths from the slot's parameters."""
        d = self.dut
        d.cfg_frames.value, d.cfg_user.value = frames, cfg_user
        if bases is not None:
            b, n = pack_opnds(bases, nbytes or [0] * len(bases), P["ADDR_W"],
                              P["OPND_BYTES_W"])
            d.cfg_opnd_base.value = b
            if has(d, "cfg_opnd_bytes"):
                d.cfg_opnd_bytes.value = n

    async def call(self, frames: int, cfg_user: int, bases: list[int] | None = None,
                   nbytes: list[int] | None = None, max_cycles: int = 1_000_000) -> int:
        """One call: configure, pulse ``start``, run until ``done``, check one ``done``
        and the stream drained, drop the valids (nothing carries into the next call).
        Returns the call's cycles, from the cycle after ``start`` to ``done``."""
        self.configure(frames, cfg_user, bases, nbytes)
        await self.run(1)
        st0 = dict(self.memory.stats()) if self.memory is not None else {}
        self.active_cycles = 0
        self._has_called = True
        self._in_call = True
        self.dut.start.value = 1
        await self.run(1)
        self.dut.start.value = 0
        t0, n0 = self.cycle, len(self.done_cycles)
        try:
            await self.run(max_cycles, until=lambda e: len(e.done_cycles) > n0)
        finally:
            self._in_call = False
        st1 = dict(self.memory.stats()) if self.memory is not None else {}
        self._call_stats = {k: st1[k] - st0.get(k, 0) for k in st1}
        assert len(self.done_cycles) == n0 + 1, "more than one done in a call"
        assert self.source is None or not self.source.words, "input words left untaken"
        if self.write is not None:
            self.write.check_idle()
        self.idle()
        return self.done_cycles[-1] - t0

    def idle(self) -> None:
        """Drop every valid this environment drives (between calls)."""
        d = self.dut
        if self.source is not None and has(d, "in_valid"):
            d.in_valid.value = 0
            self.source.offered = False
        if self.memory is not None and has(d, "rsp_valid"):
            d.rsp_valid.value = 0

    def attach_monitors(self, *, streams: tuple[str, ...] | None = None,
                        reqrsp: bool | None = None, fifos: tuple[Any, ...] = ()) -> Any:
        """Start the protocol monitor (``harness.lib.monitor.attach``): the stream rules
        on ``in`` and ``out`` (those the module has) and the request/response rules with
        the slot's burst, page and beat sizes when it has ``req_*``. Call
        ``.check()`` on the result at the end of the test.

        With the falling-edge discipline the rules are stepped by this loop at its
        settled point, where every input of the cycle is driven, so the rules see exactly
        the cycles this loop counts (the monitor's own task samples at the same settled
        point, ReadOnly after the falling edge, and is stopped here only to keep one
        cycle numbering)."""
        from agentsparse.harness.lib.monitor import attach

        if streams is None:
            streams = tuple(s for s in ("in", "out") if has(self.dut, f"{s}_valid"))
        if reqrsp is None:
            reqrsp = self.has_req
        rr: bool | dict[str, Any] = ({"max_burst": P["MAX_BURST"],
                                      "page_bytes": P["PAGE_BYTES"],
                                      "beat_bytes": P["BEAT_BYTES"]} if reqrsp else False)
        mon = attach(self.dut, streams=list(streams), reqrsp=rr, fifos=fifos)
        if self.edge is FallingEdge:
            mon.stop()
            self.monitors.append(mon)
        return mon

    def _step_monitors(self) -> None:
        from agentsparse.harness.lib.protocol import ProtocolError

        for mon in self.monitors:  # as Monitor._run, at this loop's settled point
            mon.cycle += 1
            if mon.rst is not None and not int(mon.rst.value):
                for c in mon.checks:
                    c.rule.reset()
                continue
            new: list[Any] = []
            for c in mon.checks:
                new += c.step(mon.cycle)
            if new:
                mon.violations += new
                if mon.strict:
                    raise ProtocolError("; ".join(str(v) for v in new))

    # ── the loop ─────────────────────────────────────────────────────────────────────────

    def _drive(self) -> None:
        d, s, m = self.dut, self.source, self.memory
        if s is not None:
            # no beat is offered while the unit is held in reset: an offer standing across
            # a reset would be dropped untaken, which the stream checkers flag
            if self._in_reset():
                s.offered = False
            elif not s.offered and s.words and self.rng.random() < self.p_in:
                s.offered = True
            d.in_valid.value = int(s.offered)
            if s.offered:
                d.in_data.value = s.words[0]
                d.in_last.value = int(s.lasts[0])
        if m is not None:
            o = m.begin(self.cycle, int(d.req_addr.value))
            d.req_ready.value = o["req_ready"]
            d.rsp_valid.value = o["rsp_valid"]
            if o["rsp_valid"]:
                d.rsp_data.value = o["rsp_data"]
                d.rsp_tag.value = o["rsp_tag"]
                d.rsp_last.value = o["rsp_last"]
        if self.has_out:
            d.out_ready.value = int(self.rng.random() < self.p_out)
        for ram in self.rams:
            getattr(d, f"{ram.rd}_data").value = ram.next
        for h in self.hooks:
            h.drive(self)

    def _in_reset(self) -> bool:
        rst = getattr(self.dut, "rst_n", None) if has(self.dut, "rst_n") else None
        try:
            return rst is not None and int(rst.value) == 0
        except ValueError:  # an unresolved reset level counts as reset
            return True

    def _sample(self) -> None:
        d, s, m = self.dut, self.source, self.memory
        if s is not None and s.offered and int(d.in_ready.value):
            s.words.popleft()
            s.lasts.popleft()
            s.offered = False
            s.cycles.append(self.cycle)
        if m is not None:
            req = None
            req_valid = int(d.req_valid.value)
            rsp_valid = int(d.rsp_valid.value)
            if (not self._has_called or self._in_call) and (
                    m.in_flight() or req_valid or rsp_valid):
                self.active_cycles += 1
            if req_valid and int(d.req_ready.value):
                req = (int(d.req_tag.value), int(d.req_addr.value), int(d.req_beats.value))
            m.end(self.cycle, req, bool(rsp_valid and int(d.rsp_ready.value)))
        if self.has_out and int(d.out_valid.value) and int(d.out_ready.value):
            word = int(d.out_data.value)
            self.out.append(word.to_bytes(self.out_bytes, "little") if self.out_bytes
                            else word)
            self.out_lasts.append(bool(int(d.out_last.value)))
            self.out_cycles.append(self.cycle)
        if self.has_done and int(d.done.value):
            self.done_cycles.append(self.cycle)
        for ram in self.rams:
            ram.next = ram.words.get(int(getattr(d, f"{ram.rd}_addr").value), 0)
            if ram.wr is not None and int(getattr(d, f"{ram.wr}_en").value):
                ram.words[int(getattr(d, f"{ram.wr}_addr").value)] = int(
                    getattr(d, f"{ram.wr}_data").value)
        for h in self.hooks:
            h.sample(self)
        self._step_monitors()

    async def run(self, cycles: int, until: Callable[[OperatorUnitEnv], bool] | None = None
                  ) -> None:
        """Run up to ``cycles`` cycles; with ``until``, stop once it holds (fail if never).
        Call it just after the environment's edge (:func:`start` leaves the clock just
        after a falling edge); it returns just after one, so the caller may write inputs
        before the next run."""
        for _ in range(cycles):
            self._drive()
            await ReadOnly()
            self._sample()
            self.cycle += 1
            await self.edge(self.dut.clk)
            if until is not None and until(self):
                return
        if until is not None:
            raise AssertionError(f"testbench timed out after {cycles} cycles")


Env = OperatorUnitEnv  # earlier names (the sparse-attention study's tb/common.py)
Source = StreamSource
CardMemory = OperandMemory


# ── behaviour metrics of one call ────────────────────────────────────────────────────────


def traffic(env: OperatorUnitEnv, cycles: int, *, elems: int,
            beat_bytes: int | None = None, per_elem: bool = False) -> dict[str, Any]:
    """The behaviour metrics of the call ``env`` just ran (``cycles`` long, ``elems``
    logical items: queries, frames): ``bytes_read`` (beats delivered x beat bytes),
    ``requests``, ``beats_per_request``, ``port_efficiency`` (beats per cycle, a
    fraction), ``res_active_cycles``, ``active_port_efficiency`` (beats per active cycle)
    and ``preamble_cycles`` (cycles outside the active window), plus ``cycles`` and
    ``elems``. ``per_elem``: the counts (bytes, requests, active and preamble cycles) per
    item, as a study states per-query traffic; ``cycles`` stays the call's busy cycles and
    ``elems`` its items (contract harness.md), and the ratios are the call's.

    The memory counts are those of the last :meth:`OperatorUnitEnv.call` alone (a second
    call on one environment does not carry the first one's over)."""
    st = getattr(env, "_call_stats", None)
    if st is None:
        st = env.memory.stats()
    bb = beat_bytes or P["BEAT_BYTES"]
    beats, reqs, act = st["beats"], st["requests"], env.active_cycles
    div = max(1, elems) if per_elem else 1
    m: dict[str, Any] = {
        "cycles": cycles, "elems": elems,
        "bytes_read": (beats * bb / div, "bytes"),
        "requests": (reqs / div, "count"),
        "beats_per_request": (beats / max(reqs, 1), "beats"),
        "port_efficiency": (beats / cycles if cycles else 0.0, "fraction"),
        "res_active_cycles": (act / div, "cycles"),
        "active_port_efficiency": (beats / act if act else 0.0, "fraction"),
        "preamble_cycles": (max(0, cycles - act) / div, "cycles"),
    }
    return m


def traffic_folds(env: OperatorUnitEnv, cycles: int, *, elems: int,
                  per_elem: bool = False) -> dict[str, Any]:
    """How the metrics of :func:`traffic` fold over a testbench's calls
    (``flow.tb.report``'s ``fold``; contract harness.md): the counts (bytes, requests,
    active and preamble cycles) add, or, per item, are weighted by the call's items; each
    ratio is weighted by its denominator (``beats_per_request`` by the requests,
    ``port_efficiency`` by the cycles, ``active_port_efficiency`` by the active cycles), so
    the folded ratio is the summed beats over the summed denominator."""
    st = getattr(env, "_call_stats", None)
    if st is None:
        st = env.memory.stats()
    count: Any = ("mean", max(1, elems)) if per_elem else "sum"
    return {"bytes_read": count, "requests": count, "res_active_cycles": count,
            "preamble_cycles": count,
            "beats_per_request": ("mean", int(st["requests"])),
            "port_efficiency": ("mean", int(cycles)),
            "active_port_efficiency": ("mean", int(env.active_cycles))}


def report_traffic(env: OperatorUnitEnv, cycles: int, *, elems: int,
                   beat_bytes: int | None = None, per_elem: bool = False,
                   **extra: Any) -> dict[str, Any]:
    """Report one call's behaviour metrics (:func:`traffic`, plus ``extra`` metrics) to
    the flow (``agentsparse.flow.tb.report``: the testbench's function record) and, when
    ``asp harness sim --level unit`` runs the testbench, to the harness, which records
    them on the behaviour link with the memory preset in ``params.memory``. Returns the
    metrics."""
    from agentsparse.flow.tb import report

    m = traffic(env, cycles, elems=elems, beat_bytes=beat_bytes, per_elem=per_elem)
    folds = traffic_folds(env, cycles, elems=elems, per_elem=per_elem)
    m.update(extra)
    report(**m, fold=folds)
    path = os.environ.get(TRAFFIC_ENV)
    if path:
        name = getattr(env.memory, "name", FIXED)
        line = {"memory": name, "metrics": {k: list(v) if isinstance(v, tuple) else v
                                            for k, v in m.items()},
                "fold": {k: list(v) if isinstance(v, tuple) else v
                         for k, v in folds.items()}}
        with open(path, "a") as fh:
            fh.write(json.dumps(line) + "\n")
    return m


# ── the harness's first driver, kept for its testbenches ─────────────────────────────────


class SlotEnv(OperatorUnitEnv):
    """One call into a unit with the slot interface, rising-edge discipline. ``beats``
    (input beats as bytes, with their ``in_last``) are offered with probability ``p_in``
    per cycle; requests are taken with probability ``p_req`` and answered from ``mem``
    (beat address -> bytes) after 1 to ``max_lat`` cycles; ``out_ready`` is high with
    probability ``p_out``. Logs ``reqs`` (``(addr, beats)``), ``out`` (output beats as
    bytes), ``lasts`` (indices of the beats with ``out_last``) and ``dones`` (a count)."""

    def __init__(self, dut: Any, beats: list[tuple[bytes, bool]], mem: dict[int, bytes],
                 seed: int, p_in: float = 0.8, p_req: float = 0.7, p_out: float = 0.8,
                 max_lat: int = 12) -> None:
        src = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                           [bool(last) for _, last in beats])
        memory = FixedMemory(mem, P["BEAT_BYTES"], latency=(1, max_lat), p_req=p_req,
                             seed=seed + 7919)
        super().__init__(dut, seed, source=src, memory=memory, p_in=p_in, p_out=p_out,
                         edge="rising", out_bytes=P["OUT_W"] // 8)

    @property
    def dones(self) -> Any:
        """How many ``done`` pulses the call gave (one, when it works)."""
        return len(self.done_cycles)

    @property
    def reqs(self) -> list[tuple[int, int]]:
        return [(a, n) for _, a, n in self.memory.reqs]

    @property
    def lasts(self) -> list[int]:
        return [i for i, last in enumerate(self.out_lasts) if last]

    async def start(self, frames: int, cfg_user: int, bases: list[int],
                    nbytes: list[int]) -> None:
        self.configure(frames, cfg_user, bases, nbytes)
        self.dut.start.value = 1
        await RisingEdge(self.dut.clk)
        self.dut.start.value = 0

    async def run(self, max_cycles: int = 200_000, until: Any = True) -> None:  # type: ignore[override]
        if until is True:  # until done, then the valids drop (SlotEnv's contract)
            await super().run(max_cycles, until=lambda e: bool(e.done_cycles))
            self.idle()
            return
        await super().run(max_cycles, until=until or None)
