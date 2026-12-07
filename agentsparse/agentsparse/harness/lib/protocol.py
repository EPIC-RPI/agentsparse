"""Handshake protocol rules, checked cycle by cycle on sampled signal values.

Simulation-only and simulator-free: each rule is a small Python state machine fed one
cycle's values at a time (``step``), so it runs under any simulator through the cocotb
monitor twin (``lib/monitor.py``: one line attaches it to a testbench) and is itself tested
in plain pytest. The monitor reads signals by name (and internal ones by hierarchy:
cocotb's Verilator build is ``--public-flat-rw``), so it attaches to any design without
touching it, and its message names the cycle, the signal and both values.

SystemVerilog checkers exist too (2026-11-22; the reason once given here against them,
that Verilator runs immediate assertions only, is out of date: Verilator 5.050 runs
``bind`` and concurrent assertions): ``verify/props/asp_stream_*_chk.sv``, bound to a
module by its property file ``hw/fv/<module>_props.sv``, are proven by ``asp prove`` and run
as live assertions in every regress simulation. They sit outside the module's RTL, so
hardware-style S3 is untouched. The rules here remain for what a property file does not
state (request/response tags, R1-R5) and for harness benches.

Rules (each violation is a :class:`Violation` with a rule id):

- :class:`StreamRule` (valid/ready, hardware-style S6): **V1** valid never drops without a
  transfer; **V2** the payload is stable while stalled (``valid && !ready``); **V3** ``last``
  is stable while stalled (reported apart from the rest of the payload).
- :class:`ReqRspRule` (the memory-path request/response interface, harness.md): the
  stream rules on both streams, and **R1** a response arrives only on a tag with a request
  outstanding; **R2** ``rsp_last`` is high exactly on the ``req_beats``-th beat of the
  tag's oldest request (so per-tag order of request lengths and last placement hold);
  **R3** ``req_beats`` is 1..``max_burst``; **R4** a request does not cross a page;
  **R5** (with ``expect``) each response beat's data is the memory word at its address,
  which is what per-tag request order means for data.
- :class:`FifoRule` (a FIFO such as ``asp_fifo``, watched at its ports): **F1** overflow,
  a push accepted while the tracked occupancy is ``depth``; **F2** underflow, a pop
  accepted while it is 0; **F3** popped data is not the oldest pushed word; **F4** the
  FIFO's ``count`` disagrees with the tracked occupancy (F2 assumes no same-cycle bypass,
  as in ``asp_fifo``: a word pushed is poppable from the next cycle); **F5** (``credit=True``, for a
  FIFO whose producer reserves room before it pushes) a push offered and refused.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class ProtocolError(AssertionError):
    """A protocol rule was broken (raised by the monitor when ``strict``)."""


@dataclass
class Violation:
    rule: str
    cycle: int
    where: str
    message: str

    def __str__(self) -> str:
        return f"{self.rule} cycle {self.cycle} {self.where}: {self.message}"


@dataclass
class StreamRule:
    """Valid/ready rules on one stream ``name``: call :meth:`step` once per cycle with the
    values that cycle's clock edge samples."""

    name: str
    violations: list[Violation] = field(default_factory=list)
    beats: int = 0
    stalls: int = 0
    _held: tuple[Any, ...] | None = None  # payload of a stalled offer, else None
    _held_last: Any = None

    def reset(self) -> None:
        self._held, self._held_last = None, None

    def step(self, cycle: int, valid: int, ready: int, payload: tuple[Any, ...] = (),
             last: Any = None) -> list[Violation]:
        new: list[Violation] = []
        if self._held is not None:
            if not valid:
                new.append(Violation("V1", cycle, self.name,
                                     "valid dropped without a transfer (offered, not taken)"))
            else:
                if payload != self._held:
                    new.append(Violation("V2", cycle, self.name,
                                         f"payload changed while stalled: {_fmt(self._held)}"
                                         f" -> {_fmt(payload)}"))
                if last != self._held_last:
                    new.append(Violation("V3", cycle, self.name,
                                         f"last changed while stalled: {self._held_last} -> "
                                         f"{last}"))
        if valid and ready:
            self.beats += 1
        if valid and not ready:
            self.stalls += 1
            self._held, self._held_last = payload, last
        else:
            self._held, self._held_last = None, None
        self.violations += new
        return new


def _fmt(payload: tuple[Any, ...]) -> str:
    return "(" + ", ".join(hex(v) if isinstance(v, int) else str(v) for v in payload) + ")"


@dataclass
class ReqRspRule:
    """The memory-path request/response rules on one unit (``name`` prefixes the
    messages). ``expect(addr) -> int`` (optional) gives the memory word at a byte address,
    for R5."""

    name: str = "req/rsp"
    max_burst: int | None = None
    page_bytes: int | None = None
    beat_bytes: int | None = None
    expect: Callable[[int], int] | None = None
    violations: list[Violation] = field(default_factory=list)
    requests: int = 0
    responses: int = 0

    def __post_init__(self) -> None:
        self.req = StreamRule(f"{self.name} req")
        self.rsp = StreamRule(f"{self.name} rsp")
        self.outstanding: dict[int, deque[list[int]]] = {}  # tag -> [addr, beats, received]

    def reset(self) -> None:
        self.req.reset()
        self.rsp.reset()
        self.outstanding.clear()

    def step(self, cycle: int, *, req_valid: int, req_ready: int, req_addr: int,
             req_beats: int, req_tag: int, rsp_valid: int, rsp_ready: int, rsp_tag: int,
             rsp_last: int, rsp_data: int | None = None) -> list[Violation]:
        new = self.req.step(cycle, req_valid, req_ready, (req_addr, req_beats, req_tag))
        new += self.rsp.step(cycle, rsp_valid, rsp_ready, (rsp_tag, rsp_data), rsp_last)
        # A response and a request in one cycle: the response belongs to an earlier request.
        if rsp_valid and rsp_ready:
            self.responses += 1
            new += self._response(cycle, rsp_tag, rsp_last, rsp_data)
        if req_valid and req_ready:
            self.requests += 1
            new += self._request(cycle, req_addr, req_beats, req_tag)
        self.violations += new
        return new

    def _request(self, cycle: int, addr: int, beats: int, tag: int) -> list[Violation]:
        new = []
        where = f"{self.name} req tag {tag}"
        if beats < 1 or (self.max_burst is not None and beats > self.max_burst):
            new.append(Violation("R3", cycle, where,
                                 f"req_beats {beats} outside 1..{self.max_burst}"))
        if (self.page_bytes and self.beat_bytes
                and addr % self.page_bytes + beats * self.beat_bytes > self.page_bytes):
            new.append(Violation("R4", cycle, where, f"request at {addr:#x} for {beats} "
                                 f"beats crosses a {self.page_bytes}-byte page"))
        self.outstanding.setdefault(tag, deque()).append([addr, max(beats, 1), 0])
        return new

    def _response(self, cycle: int, tag: int, last: int, data: int | None
                  ) -> list[Violation]:
        where = f"{self.name} rsp tag {tag}"
        queue = self.outstanding.get(tag)
        if not queue:
            return [Violation("R1", cycle, where, "response with no request outstanding")]
        head = queue[0]
        new = []
        if self.expect is not None and data is not None and self.beat_bytes:
            want = self.expect(head[0] + head[2] * self.beat_bytes)
            if want != data:
                new.append(Violation("R5", cycle, where, f"beat {head[2]} of the request at "
                                     f"{head[0]:#x} is not the memory word there "
                                     "(responses out of request order?)"))
        head[2] += 1
        at_end = head[2] == head[1]
        if bool(last) != at_end:
            new.append(Violation("R2", cycle, where, f"rsp_last={int(bool(last))} on beat "
                                 f"{head[2]} of a {head[1]}-beat request"))
        if last or at_end:
            queue.popleft()
        return new

    def pending(self) -> dict[int, int]:
        """Requests still outstanding per tag (a finished job has none)."""
        return {t: len(q) for t, q in self.outstanding.items() if q}


@dataclass
class FifoRule:
    """Occupancy rules on one FIFO of ``depth`` entries, watched at its ports."""

    name: str
    depth: int
    credit: bool = False
    violations: list[Violation] = field(default_factory=list)
    peak: int = 0

    def __post_init__(self) -> None:
        self.store: deque[Any] = deque()

    def reset(self) -> None:
        self.store.clear()

    def step(self, cycle: int, *, push_valid: int, push_ready: int, push_data: Any,
             pop_valid: int, pop_ready: int, pop_data: Any, count: int | None = None
             ) -> list[Violation]:
        new = []
        if count is not None and count != len(self.store):
            new.append(Violation("F4", cycle, self.name, f"count {count} but {len(self.store)} "
                                 "words pushed and not popped"))
        if self.credit and push_valid and not push_ready:
            new.append(Violation("F5", cycle, self.name, "push refused: the producer reserved "
                                 "room (credits) and would lose this word"))
        if pop_valid and pop_ready:
            if not self.store:
                new.append(Violation("F2", cycle, self.name, "underflow: pop from an empty FIFO"))
            else:
                head = self.store.popleft()
                if head != pop_data:
                    new.append(Violation("F3", cycle, self.name, f"popped {_fmt((pop_data,))}, "
                                         f"oldest pushed word is {_fmt((head,))}"))
        if push_valid and push_ready:
            if len(self.store) >= self.depth:
                new.append(Violation("F1", cycle, self.name,
                                     f"overflow: push into a full FIFO ({self.depth} words)"))
            self.store.append(push_data)
            self.peak = max(self.peak, len(self.store))
        self.violations += new
        return new
