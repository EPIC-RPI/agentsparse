"""The ``golden`` backend: the unit's golden function on the operands, no hardware.
Card tensors live in host memory behind the same handles (``hostmem.HostArena``)."""

from __future__ import annotations

import time
from typing import Any

from . import layout as lay
from .hostmem import SHARED
from .session import Backend, Buffer, CallPlan


class GoldenBackend(Backend):
    name = "golden"

    def __init__(self, unit: Any = None, engines: int | dict[str, Any] | None = None,
                 **options: Any) -> None:
        if options:
            raise ValueError(f"the golden backend takes no options but engines; got "
                             f"{sorted(options)}")
        self.arena = SHARED
        self.device = SHARED  # sessions of this process share the host stand-in
        # the unit as an engine array: each engine's frames against its own operands, as
        # the simulated and the card kernels run them (engines.per_engine_golden)
        self.engine_spec = None
        if engines:
            from .sim import engine_spec

            self.engine_spec = engine_spec(unit, engines)

    def alloc(self, nbytes: int, channel: int) -> Buffer:
        return self.arena.alloc(nbytes, channel)

    def run(self, plan: CallPlan) -> dict[str, Any]:
        """The golden output; for a unit with ``golden_resident``, its image of the
        resident operands after the call is written into them (the next call reads it, as
        on the card)."""
        t0 = time.perf_counter()
        y = plan.golden()
        images = (plan.golden_images() if plan.writes and plan.unit.golden_resident
                  is not None else {})
        lay.pack_into(plan.out.host, y, plan.unit.out["layout"], plan.p["BEAT_BYTES"])
        for (k, e), blob in images.items():
            v = plan.readback_view(k, e)
            v.buf.host[:blob.size] = blob
        return {"host_s": time.perf_counter() - t0}

    def read_back(self, plan: CallPlan) -> dict[str, bytes]:
        """The read-back is the unit's golden image (``golden_resident``), which
        :meth:`run` wrote into the operands."""
        if plan.unit.golden_resident is None:
            return plan.golden_readback()  # raises: nothing to judge against
        return super().read_back(plan)
