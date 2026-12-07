"""Shared cocotb drivers of the top-k matvec unit's testbenches. They move signals and log
what crossed each interface; every expected value comes from a golden function in
``model/tkm.py`` (hardware-style G5), never from here.

One clocked loop (:class:`Env`) drives every interface of the module under test once per
cycle with the discipline of the memory-path ``UnitEnv``: inputs are driven just after
the rising edge, everything is sampled once the cycle has settled (``ReadOnly``), and a
transfer is a valid/ready pair high at that point. The parts attach by the ports the
module has:

- ``in_*``: a :class:`Source` of words (``last`` flags), offered with probability
  ``p_in`` per cycle, held until taken;
- ``req_*`` / ``rsp_*``: a :class:`Memory`: requests accepted with probability
  ``p_req``, each request's beats available ``latency`` cycles after its handshake
  (an int, or a ``(lo, hi)`` range drawn per request), returned in request order per tag,
  offered with probability ``p_rsp`` per cycle (gaps); with ``max_outstanding`` no
  request is accepted while that many are outstanding (the platform's 17 at the card);
- ``out_*``: a sink, ready with probability ``p_out``;
- synchronous-read RAMs of the module's neighbours: :class:`Ram` (address sampled in a
  cycle, data driven in the next, writes applied at the edge, read-before-write).

Module-specific streams are driven by ``hooks``: ``drive(env)`` after the edge and
``sample(env)`` in the settled cycle. ``env.cycle`` counts cycles from the first run.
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
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.units.topk_matvec.model import tkm

P = tkm.params()  # the run's parameters: config.PARAMS with ASP_PARAMS applied
MP = tkm.harness(json.loads(os.environ.get("ASP_TB_PARAMS") or "{}"))


def sig(dut: Any, name: str) -> Any:
    return getattr(dut, name)


def has(dut: Any, name: str) -> bool:
    try:
        getattr(dut, name)
    except AttributeError:
        return False
    return True


def signed(v: int, bits: int) -> int:
    return v - (1 << bits) if v >> (bits - 1) & 1 else v


async def clock_and_reset(dut: Any, idle: dict[str, int] | None = None) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name, value in (idle or {}).items():
        sig(dut, name).value = value
    dut.rst_n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


class Source:
    """Words for ``in_*``: ``words`` with ``lasts``; logs the cycle of each transfer."""

    def __init__(self, words: list[int], lasts: list[bool]) -> None:
        self.words, self.lasts = deque(words), deque(lasts)
        self.offered = False
        self.cycles: list[int] = []


class Memory:
    """A read memory behind ``req_*``/``rsp_*``: ``image`` maps beat-aligned byte
    addresses to beats (bytes). Logs ``reqs`` as (addr, beats, tag) and the cycle of each
    request handshake."""

    def __init__(self, image: dict[int, bytes], latency: int | tuple[int, int],
                 max_outstanding: int | None = None) -> None:
        self.image, self.latency, self.max_outstanding = image, latency, max_outstanding
        self.outstanding = 0  # requests whose last beat has not been accepted
        self.queues: dict[int, deque[tuple[int, int, bool]]] = {}
        self.reqs: list[tuple[int, int, int]] = []
        self.req_cycles: list[int] = []
        self.cur: int | None = None
        self.beats = 0


class Ram:
    """A synchronous-read RAM a neighbour owns: ``prefix`` names the module's ports
    (``rd_addr``/``rd_data``; ``wr_en``/``wr_addr``/``wr_data`` when ``writes``)."""

    def __init__(self, words: dict[int, int], rd: str = "rd", wr: str | None = None) -> None:
        self.words, self.rd, self.wr = words, rd, wr
        self.next = 0


class Env:
    def __init__(self, dut: Any, seed: int, *, source: Source | None = None,
                 memory: Memory | None = None, rams: list[Ram] | None = None,
                 p_in: float = 1.0, p_req: float = 1.0, p_rsp: float = 1.0,
                 p_out: float = 1.0, hooks: list[Any] | None = None) -> None:
        self.dut, self.rng = dut, random.Random(seed)
        self.source, self.memory, self.rams = source, memory, rams or []
        self.p_in, self.p_req, self.p_rsp, self.p_out = p_in, p_req, p_rsp, p_out
        self.hooks = hooks or []
        self.out: list[bytes] = []
        self.lasts: list[int] = []
        self.out_cycles: list[int] = []
        self.dones: list[int] = []
        self.cycle = 0
        self.has_out = has(dut, "out_valid")
        self.has_done = has(dut, "done")

    def _drive(self) -> None:
        d, s, m = self.dut, self.source, self.memory
        if s is not None:
            if not s.offered and s.words and self.rng.random() < self.p_in:
                s.offered = True
            d.in_valid.value = int(s.offered)
            if s.offered:
                d.in_data.value = s.words[0]
                d.in_last.value = int(s.lasts[0])
        if m is not None:
            room = m.max_outstanding is None or m.outstanding < m.max_outstanding
            d.req_ready.value = int(self.rng.random() < self.p_req and room)
            if m.cur is None:
                ready = [t for t, q in m.queues.items() if q and q[0][0] <= self.cycle]
                if ready and self.rng.random() < self.p_rsp:
                    m.cur = self.rng.choice(ready)
            d.rsp_valid.value = int(m.cur is not None)
            if m.cur is not None:
                _, addr, last = m.queues[m.cur][0]
                d.rsp_data.value = int.from_bytes(m.image[addr], "little")
                d.rsp_last.value = int(last)
                d.rsp_tag.value = m.cur
        if self.has_out:
            d.out_ready.value = int(self.rng.random() < self.p_out)
        for ram in self.rams:
            sig(d, f"{ram.rd}_data").value = ram.next
        for h in self.hooks:
            h.drive(self)

    def _sample(self) -> None:
        d, s, m = self.dut, self.source, self.memory
        if s is not None and s.offered and int(d.in_ready.value):
            s.words.popleft()
            s.lasts.popleft()
            s.offered = False
            s.cycles.append(self.cycle)
        if m is not None:
            if int(d.req_valid.value) and int(d.req_ready.value):
                a, n, t = int(d.req_addr.value), int(d.req_beats.value), int(d.req_tag.value)
                m.reqs.append((a, n, t))
                m.outstanding += 1
                m.req_cycles.append(self.cycle)
                lat = m.latency if isinstance(m.latency, int) else self.rng.randint(*m.latency)
                q = m.queues.setdefault(t, deque())
                for k in range(n):
                    q.append((self.cycle + lat, a + k * MP["BEAT_BYTES"], k == n - 1))
            if m.cur is not None and int(d.rsp_ready.value):
                m.outstanding -= int(m.queues[m.cur].popleft()[2])
                m.cur = None
                m.beats += 1
        if self.has_out and int(d.out_valid.value) and int(d.out_ready.value):
            self.out.append(int(d.out_data.value).to_bytes(MP["OUT_BYTES"], "little"))
            self.out_cycles.append(self.cycle)
            if int(d.out_last.value):
                self.lasts.append(len(self.out) - 1)
        if self.has_done and int(d.done.value):
            self.dones.append(self.cycle)
        for ram in self.rams:
            addr = int(sig(d, f"{ram.rd}_addr").value)
            ram.next = ram.words.get(addr, 0)
            if ram.wr is not None and int(sig(d, f"{ram.wr}_en").value):
                ram.words[int(sig(d, f"{ram.wr}_addr").value)] = int(
                    sig(d, f"{ram.wr}_data").value)
        for h in self.hooks:
            h.sample(self)

    async def run(self, cycles: int, until: Callable[[Env], bool] | None = None) -> None:
        """Run ``cycles`` cycles; with ``until``, stop (after the edge) once ``until(env)``
        holds, and fail if it never does."""
        for _ in range(cycles):
            self._drive()
            await ReadOnly()
            self._sample()
            self.cycle += 1
            await RisingEdge(self.dut.clk)
            if until is not None and until(self):
                return
        if until is not None:
            raise AssertionError(f"testbench timed out after {cycles} cycles")


def weight_memory(w: Any, base: int) -> dict[int, bytes]:
    """The resident weights as the memory image: tkm.weight_image at ``base``."""
    img = tkm.weight_image(w, P)
    bb = MP["BEAT_BYTES"]
    return {base + i: img[i:i + bb] for i in range(0, len(img), bb)}


def act_words(frames: list[Any]) -> dict[int, int]:
    """Activation-buffer contents with frame f in slot f % 2 (address {slot, word})."""
    words: dict[int, int] = {}
    slot_bits = P["ACT_AW"] - 1
    for f, x in enumerate(frames):
        for w, v in enumerate(tkm.stream_words(x, P)):
            words[((f % 2) << slot_bits) | w] = v
    return words
