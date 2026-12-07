"""Internal FIFOs of a generated task, found by their ports: Vitis HLS's channel FIFOs
(``<top>_fifo_w32_d2_S``, the ``start_for_*`` start FIFOs) and TAPA's ``fifo`` all expose
``if_full_n`` and ``if_empty_n``; the stall check reads those two (and the occupancy
``if_num_data_valid`` where the module has it) by hierarchical name when it reports a hang.

Depth: the ``_d<N>`` in a Vitis HLS FIFO's name (its words), else the module's
``DEPTH`` parameter.
Width: ``if_din``'s. Two kinds are marked apart from the data channels, so a hang report
does not point at them: Vitis HLS's start FIFOs (``start_for_*``) and its copies of a
scalar argument (``<scalar>_c_U``, ``<scalar>_c1_U``, ...: one word, empty once read).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .ports import Design, Instance

FULL, EMPTY, COUNT = "if_full_n", "if_empty_n", "if_num_data_valid"
_DEPTH = re.compile(r"_d(\d+)(?:_[A-Za-z]+)?$")
_SCALAR_COPY = re.compile(r"^(\w+?)_c\d*_U$")


@dataclass
class Fifo:
    path: str  # dotted instance path under the top
    module: str
    depth: int | None
    width: int | None
    has_count: bool
    start: bool  # a start-propagation FIFO (Vitis HLS start_for_*), not a data channel
    scalar: bool = False  # Vitis HLS's copy of a top scalar argument, not a data channel

    def to_json(self) -> dict:
        return {"path": self.path, "module": self.module, "depth": self.depth,
                "width": self.width, "has_count": self.has_count, "start": self.start,
                "scalar": self.scalar}


def is_fifo(inst: Instance) -> bool:
    return inst.port(FULL) is not None and inst.port(EMPTY) is not None


def find(design: Design) -> list[Fifo]:
    inputs = {p.name for p in design.ports if p.direction == "in"}
    out = []
    for inst in design.instances:
        if not is_fifo(inst):
            continue
        # the _d<N> of a Vitis HLS FIFO's name first: its block-RAM FIFO holds DEPTH + 1
        # words (if_fifo_cap = DEPTH + 1), so DEPTH read "1000 of 999" for a stream of
        # depth 1,000 (since 2026-11-29); else the module's DEPTH (TAPA's fifo)
        m = _DEPTH.search(inst.module)
        depth = int(m.group(1)) if m else inst.params.get("DEPTH")
        din = inst.port("if_din")
        m = _SCALAR_COPY.match(inst.path.split(".")[-1])
        out.append(Fifo(inst.path, inst.module, depth, din.width if din else None,
                        inst.port(COUNT) is not None, "start_for_" in inst.module,
                        bool(m and m.group(1) in inputs)))
    return out
