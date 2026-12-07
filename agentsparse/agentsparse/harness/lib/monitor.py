"""The protocol rules of ``lib/protocol.py`` attached to a running cocotb testbench.

One line in a testbench, after the clock is started::

    from agentsparse.harness.lib.monitor import attach

    mon = attach(dut, streams=["in", "out"])              # valid/ready on in_* and out_*
    mon = attach(dut, streams="auto", reqrsp=True)         # every <x>_valid/<x>_ready pair,
                                                           # and the memory-path req/rsp rules
    mon = attach(dut, fifos=[(dut.u_unit.u_fifo, 16)])     # an asp_fifo inside the design
    mon = attach(dut, axi=["m_axi_gmem"], clk="ap_clk", rst="ap_rst_n")  # AXI channels
    ...
    mon.check()   # at the end: raise if anything was broken (strict=False collects only)

The monitor samples every signal once per cycle at the settled point half a cycle before
the edge that latches them: ``ReadOnly`` after the falling edge. There both testbench
disciplines have driven the cycle's inputs (``flow.tb.Bench`` writes just after the
falling edge, a rising-edge testbench just after the rising edge) and the registers still
hold what the coming rising edge sees, so a transfer is judged on the values that edge
latches. (Sampling just after the rising edge would put a register's new value beside a
falling-edge testbench's previous inputs and report a correct design as broken.) A
testbench that writes handshake signals at any other time, with ``Timer`` steps, is
outside this. Cycles in reset (``rst`` low) are skipped and clear the rules' state.
``flow.tb.Bench`` starts a monitor by itself on every stream it drives (``Bench(dut,
protocol=False)`` turns that off). With ``strict``
(default) the first violation raises :class:`~agentsparse.harness.lib.protocol.
ProtocolError` from the monitor's task, which fails the running test at that cycle.

A stream ``x`` is ``x_valid``, ``x_ready``, its payload ``x_data`` (or the fields named in
``fields={"x": ["addr", "beats"]}``: a scope's internal nets are visible too, so payload is
never guessed from a prefix) and ``x_last``, checked apart when present. ``streams="auto"``
reads the module's port list from the run's sources instead, so it takes the port streams
only, each with its other ports as the payload (an internal ``push_valid``/``push_ready``
pair used to be picked up and raise for a payload it could not name). Internal signals
are reached through the hierarchy (``dut.u_unit``), which cocotb's Verilator build exposes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from .protocol import FifoRule, ProtocolError, ReqRspRule, StreamRule, Violation

REQ_FIELDS = ("addr", "beats", "tag")
RSP_FIELDS = ("tag", "last", "data")


def _names(scope: Any) -> list[str]:
    names = []
    for child in scope:
        name = getattr(child, "_name", None)
        if name:
            names.append(name)
    return names


def _val(handle: Any) -> Any:
    v = handle.value
    try:
        return int(v)
    except ValueError:  # X or Z: compare as text, so a change still shows
        return str(v)


def stream_prefixes(scope: Any) -> list[str]:
    """Every ``x`` with both ``x_valid`` and ``x_ready`` in ``scope``."""
    names = set(_names(scope))
    return sorted(n[:-6] for n in names if n.endswith("_valid") and f"{n[:-6]}_ready" in names)


def module_ports(scope: Any) -> list[str] | None:
    """The port names of the module instance ``scope`` (the toplevel ``dut`` or a child),
    read from the simulation's sources (``ASP_SOURCES``, which the package's runners put
    in the environment); None when the sources or the module are not found. cocotb's
    Verilator build exposes a scope's internal nets beside its ports and gives no port
    direction, so the ports come from the source."""
    import os
    from pathlib import Path

    try:
        module = scope._handle.get_definition_name()
    except Exception:  # not a module scope
        return None
    srcs = [Path(s) for s in os.environ.get("ASP_SOURCES", "").split()]
    if not module or not srcs:
        return None
    from agentsparse.lint import sv

    for src in sorted(srcs, key=lambda p: p.stem != module):
        try:
            text = src.read_text(errors="replace")
        except OSError:
            continue
        if f"module {module}" not in text:
            continue
        for m in sv.load(src, src.name).modules:
            if m.name == module:
                return [p.name for p in m.ports]
    return None


def _auto_fields(prefix: str, ports: list[str], prefixes: list[str]) -> list[str]:
    """The payload fields of the port stream ``prefix``: every other port ``prefix_*``
    that is not its ``last`` and belongs to no longer stream's prefix."""
    longer = [p for p in prefixes if p != prefix and p.startswith(f"{prefix}_")]
    return [p[len(prefix) + 1:] for p in ports if p.startswith(f"{prefix}_")
            and p not in (f"{prefix}_valid", f"{prefix}_ready", f"{prefix}_last")
            and not any(p.startswith(f"{q}_") for q in longer)]


class _Stream:
    def __init__(self, label: str, valid: Any, ready: Any, payload: list[Any],
                 last: Any | None) -> None:
        self.valid, self.ready, self.payload, self.last = valid, ready, payload, last
        self.rule = StreamRule(label)

    @classmethod
    def named(cls, scope: Any, prefix: str, label: str,
              fields: Sequence[str] | None = None) -> _Stream:
        names = set(_names(scope))
        if fields is None:  # by name only x_data: internal nets share prefixes (x_fire)
            if f"{prefix}_data" not in names:
                raise ValueError(f"stream {prefix} in {label}: no {prefix}_data; name its "
                                 f"payload fields (fields={{{prefix!r}: [...]}})")
            fields = ("data",)
        last = getattr(scope, f"{prefix}_last") if f"{prefix}_last" in names else None
        return cls(label, getattr(scope, f"{prefix}_valid"), getattr(scope, f"{prefix}_ready"),
                   [getattr(scope, f"{prefix}_{f}") for f in fields], last)

    def step(self, cycle: int) -> list[Violation]:
        return self.rule.step(cycle, _val(self.valid), _val(self.ready),
                              tuple(_val(h) for h in self.payload),
                              _val(self.last) if self.last is not None else None)


# AXI channel payloads (the last flag apart), by channel; a signal the port lacks is skipped
AXI_FIELDS = {"ar": ("addr", "len", "id", "size", "burst"), "r": ("data", "id", "resp"),
              "aw": ("addr", "len", "id", "size", "burst"), "w": ("data", "strb"),
              "b": ("resp", "id")}


def _axi(scope: Any, prefix: str, where: str) -> list[_Stream]:
    """The valid/ready rules on every channel of the AXI port ``prefix`` (``m_axi_gmem``:
    ``m_axi_gmem_arvalid`` ...; AXI-Lite as well)."""
    names = set(_names(scope))
    out = []
    for ch, fields in AXI_FIELDS.items():
        base = f"{prefix}_{ch}"
        if f"{base}valid" not in names or f"{base}ready" not in names:
            continue
        payload = [getattr(scope, f"{base}{f}") for f in fields if f"{base}{f}" in names]
        last = getattr(scope, f"{base}last") if f"{base}last" in names else None
        out.append(_Stream(f"{where}.{base}", getattr(scope, f"{base}valid"),
                           getattr(scope, f"{base}ready"), payload, last))
    if not out:
        raise ValueError(f"no AXI channels {prefix}_<ch>valid/ready in {where}")
    return out


class _ReqRsp:
    def __init__(self, scope: Any, label: str, **kw: Any) -> None:
        self.scope = scope
        self.rule = ReqRspRule(label, **kw)

    def step(self, cycle: int) -> list[Violation]:
        s = self.scope
        return self.rule.step(
            cycle, req_valid=_val(s.req_valid), req_ready=_val(s.req_ready),
            req_addr=_val(s.req_addr), req_beats=_val(s.req_beats), req_tag=_val(s.req_tag),
            rsp_valid=_val(s.rsp_valid), rsp_ready=_val(s.rsp_ready), rsp_tag=_val(s.rsp_tag),
            rsp_last=_val(s.rsp_last), rsp_data=_val(s.rsp_data))


class _Fifo:
    def __init__(self, scope: Any, depth: int, label: str, credit: bool) -> None:
        self.scope = scope
        self.has_count = "count" in _names(scope)
        self.rule = FifoRule(label, depth, credit=credit)

    def step(self, cycle: int) -> list[Violation]:
        s = self.scope
        return self.rule.step(
            cycle, push_valid=_val(s.push_valid), push_ready=_val(s.push_ready),
            push_data=_val(s.push_data), pop_valid=_val(s.pop_valid),
            pop_ready=_val(s.pop_ready), pop_data=_val(s.pop_data),
            count=_val(s.count) if self.has_count else None)


class Monitor:
    """The attached rules and what they found (``violations``)."""

    def __init__(self, clk: Any, rst: Any | None, strict: bool) -> None:
        self.clk, self.rst, self.strict = clk, rst, strict
        self.checks: list[Any] = []
        self.violations: list[Violation] = []
        self.cycle = 0
        self.task: Any = None
        self.skipped: list[str] = []  # attach(streams="auto"): pairs it could not name

    async def _run(self) -> None:
        # One sample per cycle, at ReadOnly after the falling edge (module docstring).
        # Attached while the clock is low (just after a falling edge, where Bench returns)
        # the current cycle is sampled at once, so a transfer the testbench set up just
        # before is checked too; attached while it is high (just after a rising edge),
        # the cycle's sample is the coming falling edge.
        if _val(self.clk) == 1:
            await FallingEdge(self.clk)
        while True:
            await ReadOnly()
            self.cycle += 1
            if self.rst is not None and not _val(self.rst):
                for c in self.checks:
                    c.rule.reset()
            else:
                new: list[Violation] = []
                for c in self.checks:
                    new += c.step(self.cycle)
                if new:
                    self.violations += new
                    if self.strict:
                        raise ProtocolError("; ".join(str(v) for v in new))
            await FallingEdge(self.clk)

    def watch(self, scope: Any, prefix: str, fields: Sequence[str] | None = None) -> None:
        """Add the stream rules on ``prefix`` in ``scope`` to this (running) monitor; a
        stream already watched is left as it is."""
        label = f"{getattr(scope, '_path', 'dut')}.{prefix}"
        if any(isinstance(c, _Stream) and c.rule.name == label for c in self.checks):
            return
        if fields is not None:  # x_last is checked apart (V3), never as payload
            fields = [f for f in fields if f != "last"]
        self.checks.append(_Stream.named(scope, prefix, label, fields))

    def start(self) -> Monitor:
        """Start the sampling task (once)."""
        if self.task is None:
            self.task = cocotb.start_soon(self._run())
        return self

    def rules(self) -> list[Any]:
        return [c.rule for c in self.checks]

    def summary(self) -> str:
        parts = []
        for r in self.rules():
            if isinstance(r, StreamRule):
                parts.append(f"{r.name}: {r.beats} beats, {r.stalls} stalls")
            elif isinstance(r, ReqRspRule):
                parts.append(f"{r.name}: {r.requests} requests, {r.responses} beats")
            else:
                parts.append(f"{r.name}: peak {r.peak}/{r.depth}")
        return f"{len(self.violations)} violations; " + "; ".join(parts)

    def check(self) -> None:
        """Raise if any rule was broken."""
        if self.violations:
            raise ProtocolError(f"{len(self.violations)} protocol violations, first: "
                                f"{self.violations[0]}")

    def stop(self) -> None:
        if self.task is not None:
            self.task.cancel()


def attach(dut: Any, *, streams: Sequence[str] | str = (), scope: Any = None,
           reqrsp: bool | dict[str, Any] = False,
           fifos: Iterable[tuple[Any, int] | tuple[Any, int, bool]] = (),
           clk: str = "clk", rst: str | None = "rst_n", strict: bool = True,
           expect: Callable[[int], int] | None = None,
           fields: dict[str, Sequence[str]] | None = None,
           axi: Sequence[str] = ()) -> Monitor:
    """Start a monitor on ``dut`` (clock ``clk``, active-low reset ``rst``, ``None``: no
    reset gating). ``streams``: stream prefixes in ``scope`` (default ``dut``), or
    ``"auto"`` for every valid/ready pair among the ports of ``scope``'s module (its
    payload: the stream's other ports; read from the run's sources, :func:`module_ports`;
    when they are not found, the pairs with an ``x_data``, the others listed in
    ``skipped``); ``fields`` names a stream's payload fields when it has no ``x_data``;
    ``axi``: AXI ports (``m_axi_gmem``) whose channels get the valid/ready rules.
    ``reqrsp``: the memory-path request/response rules on ``scope``'s
    ``req_*``/``rsp_*`` (a dict passes ``max_burst``, ``page_bytes``, ``beat_bytes``,
    ``expect``). ``fifos``: ``(handle, depth[, credit])``
    of FIFO instances with ``asp_fifo``'s ports."""
    scope = dut if scope is None else scope
    names = _names(dut)
    mon = Monitor(getattr(dut, clk), getattr(dut, rst) if rst and rst in names else None,
                  strict)
    where = getattr(scope, "_path", "dut")
    named = dict(fields or {})
    if streams == "auto":  # req and rsp belong to the req/rsp rules when those are on
        ports = module_ports(scope)
        found = stream_prefixes(scope)
        if ports is not None:  # the module's port streams only, payload from its ports
            found = [x for x in found if f"{x}_valid" in ports and f"{x}_ready" in ports]
            for x in found:
                named.setdefault(x, _auto_fields(x, ports, found))
        else:  # ports unknown: a pair without a nameable payload is internal, skipped
            have = set(_names(scope))
            mon.skipped = [x for x in found if x not in named and f"{x}_data" not in have]
            found = [x for x in found if x not in mon.skipped]
        streams = [x for x in found if not reqrsp or x not in ("req", "rsp")]
    for prefix in streams:
        mon.checks.append(_Stream.named(scope, prefix, f"{where}.{prefix}",
                                        named.get(prefix)))
    for prefix in axi:
        mon.checks += _axi(scope, prefix, where)
    if reqrsp:
        kw = dict(reqrsp) if isinstance(reqrsp, dict) else {}
        if expect is not None:
            kw["expect"] = expect
        mon.checks.append(_ReqRsp(scope, f"{where}", **kw))
    for entry in fifos:
        handle, depth = entry[0], int(entry[1])
        credit = bool(entry[2]) if len(entry) > 2 else False
        mon.checks.append(_Fifo(handle, depth, getattr(handle, "_path", "fifo"), credit))
    if not mon.checks:
        raise ValueError("attach: nothing to check (give streams, reqrsp or fifos)")
    return mon.start()
