"""A session over one kernel with several units, from one study or from several::

    from agentsparse import runtime
    k = runtime.open_kernel("fastsim", ["studies/kv-sink::kvw",
                                         "studies/paged-attn::op_spa"],
                            params={"op_spa": {"G": 4}}, build_dir=...)
    img = k.to(image_bytes, name="kv")              # one card tensor ...
    k.call("kvw", frames, img.view((-1, 32)), params={"APPEND": 1})  # ... the writer's
    y = k.call("op_spa", queries, img)              # ... and the reader's operand
    k["kvw"].counters()                              # each unit's Session
    with k.program() as prog: ...                    # the same calls as one sequencer program
    k.close()

The kernel is ``op_krnl`` with ``op_passthrough`` (unit 0) and the given units in that
order (``UNIT_SEL``); a unit is named as :func:`runtime.open` takes it (a study's
``"<study dir>::<unit>"``, a registered or built-in unit, an ``OperatorUnit``) and
afterwards by its RTL name. Each unit has its own :class:`~.session.Session` (its
signature, its parameters, per-call ``params``); all of them address one memory, so a
card tensor made through any of them is an operand of every unit and what one unit
writes into it the next call of another reads (``Session`` module doc, writes persist).

Backends:

- ``golden``: each unit's golden function (and ``golden_resident`` for a writer);
- ``sim`` / ``fastsim``: every call simulates the same kernel, compiled once from every
  unit's RTL at its session's parameters (``sim.KernelUnits``; fastsim: one compiled model
  and one runner for all the units); cycles and counters are that kernel's;
- ``card``: the bitstream named by ``xclbin`` (``build.json`` ``units`` must hold every
  unit; the units' ``UNIT_SEL`` is the bitstream's order); the sessions share the
  process's opened card, its lock and its memory (``card._Card``).

Not built: an engine array in such a kernel (``engines=`` is refused, and on the card a
bitstream whose ``build.json`` holds one); a kernel connects one writing unit
(``kernel.write_build``).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.harness.operator import kernel as op_kernel
from agentsparse.harness.operator import units as op_units

from .session import CardTensor, RuntimeCallError, Session, teardown


class Kernel:
    """The sessions of one kernel's units (module doc); ``runtime.open_kernel`` makes it."""

    def __init__(self, backend: str, sessions: dict[str, Session], names: list[str],
                 share: Any = None) -> None:
        self.backend = backend
        self.sessions = sessions  # unit name -> its Session
        #: the kernel's units in UNIT_SEL order (op_passthrough first)
        self.units = list(names)
        self._share = share
        self._closed = False

    def __getitem__(self, unit: str) -> Session:
        return self.session(unit)

    def session(self, unit: str | op_units.OperatorUnit) -> Session:
        """The session of ``unit`` (its RTL name, the reference it was opened with, or the
        ``OperatorUnit``)."""
        name = (unit.rpartition(op_units.STUDY_REF)[2] if isinstance(unit, str)
                else getattr(unit, "name", unit))
        if name not in self.sessions:
            raise RuntimeCallError(f"{unit!r} is not a unit of this kernel "
                                   f"({', '.join(self.sessions)})")
        return self.sessions[name]

    @property
    def first(self) -> Session:
        return next(iter(self.sessions.values()))

    def call(self, unit: str, *operands: Any, **kw: Any) -> Any:
        """``Session.call`` of ``unit``'s session."""
        return self.session(unit).call(*operands, **kw)

    def to(self, array: Any, name: str | None = None, layout: str | None = None,
           channel: int | None = None) -> CardTensor:
        """A card tensor every unit of the kernel can take (``Session.to``); ``layout``
        may name an operand of any unit of the kernel (that operand's layout; refused
        when units of the kernel lay out operands of that name differently)."""
        if layout is not None:
            got = {s.unit.name: s._resolve_layout(layout) for s in self.sessions.values()
                   if any(o["name"] == layout for o in s.unit.operands)}
            if len(set(got.values())) > 1:
                raise RuntimeCallError(
                    f"layout {layout!r}: units of this kernel lay out an operand of that "
                    f"name differently ({', '.join(f'{u}: {v}' for u, v in got.items())}); "
                    "give the layout ('row' or 'column')")
            layout = next(iter(got.values()), layout)
        return self.first.to(array, name=name, layout=layout, channel=channel)

    def empty(self, shape: tuple[int, ...], dtype: Any, **kw: Any) -> CardTensor:
        return self.first.empty(shape, dtype, **kw)

    def program(self) -> Any:
        """Record calls of every unit into one sequencer program (``runtime/program.py``):
        compile it with ``units=kernel.units``."""
        ss = list(self.sessions.values())
        return ss[0].program(*ss[1:])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # every session, then what they share, even when one close raises (a failed free
        # must not keep the other sessions, or the card's lock, open); first error raised
        teardown([s.close for s in self.sessions.values()]
                 + ([self._share.close] if self._share is not None else []))

    def __enter__(self) -> Kernel:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def open_kernel(backend: str, units: list[Any], params: dict[str, dict[str, Any]] | None = None,
                slot: dict[str, Any] | None = None, **backend_options: Any) -> Kernel:
    """A :class:`Kernel` of ``units`` on ``backend`` (module doc). ``params``: per unit (by
    RTL name or by the reference given), that unit's session parameters."""
    from . import BACKENDS

    if backend not in BACKENDS:
        raise ValueError(f"backend {backend!r}: one of {BACKENDS}")
    if backend_options.get("engines"):
        raise ValueError("open_kernel: an engine array in a kernel of several units is not "
                         "built")
    backend_options.pop("engines", None)
    xclbin = None
    if backend == "card":  # the bitstream the card backend opens: xclbin=, else the variable
        from .card import XCLBIN_ENV

        xclbin = backend_options.get("xclbin") or os.environ.get(XCLBIN_ENV) or None
    us = [op_units.get(u, xclbin=xclbin) if isinstance(u, str) else u for u in units]
    if not us:
        raise ValueError("open_kernel: no units")
    given = dict(params or {})
    per: dict[str, dict[str, Any]] = {}
    for ref, u in zip(units, us, strict=True):
        p = given.pop(u.name, None)
        if p is None and isinstance(ref, str):
            p = given.pop(ref, None)
        per[u.name] = dict(p or {})
    if given:
        raise ValueError(f"open_kernel: params for {sorted(given)}, which are not units of "
                         f"the kernel ({[u.name for u in us]})")
    names = [op_kernel.BASELINE] + [u.name for u in us if u.name != op_kernel.BASELINE]
    if len(set(names)) != len(names):
        raise ValueError(f"open_kernel: a unit named twice ({names})")
    share = None
    sessions: dict[str, Session] = {}
    try:
        if backend == "golden":
            from .golden import GoldenBackend

            for u in us:
                sessions[u.name] = Session(GoldenBackend(u, **backend_options), u,
                                           per[u.name], slot)
        elif backend in ("sim", "fastsim"):
            from .sim import KernelUnits

            bdir = Path(backend_options.pop("build_dir", None)
                        or tempfile.mkdtemp(prefix=f"asp_kernel_{backend}_"))
            share = KernelUnits(us, per, bdir, slot)
            if backend == "sim":
                from .sim import SimBackend as cls
            else:
                from .fastsim import FastsimBackend as cls  # type: ignore[assignment]
            for u in us:
                be = cls(u, slot_overrides=slot, kernel_units=share, **backend_options)
                sessions[u.name] = Session(be, u, per[u.name], slot)
        else:
            import json

            from .card import CardBackend

            path = Path(xclbin or "")
            if path.is_file():
                build = json.loads(path.with_name("build.json").read_text())
                built = build.get("units") or []
                missing = [n for n in names if n not in built]
                if missing:
                    raise RuntimeCallError(f"{path} holds units {built}, not {missing}")
                if build.get("engines"):
                    raise ValueError(f"open_kernel: {path} holds an engine array "
                                     f"({build['engines'].get('unit')}); an engine array in "
                                     "a kernel of several units is not built")
                names = list(built)
            for u in us:
                be = CardBackend(u, slot_overrides=slot, unit_params=u.params(per[u.name]),
                                 **backend_options)
                sessions[u.name] = Session(be, u, per[u.name], slot)
    except Exception:
        for s in sessions.values():
            s.close()
        if share is not None:
            share.close()
        raise
    return Kernel(backend, sessions, names, share)


__all__ = ["Kernel", "open_kernel"]
