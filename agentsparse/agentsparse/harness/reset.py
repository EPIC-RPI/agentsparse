"""The registered active-low reset every shell hands a unit beside its synchronous ``rst_n``.

The vendored library cells (PULP ``common_cells``, ``axi``) reset asynchronously from an
active-low ``rst_ni``; a unit's own flops reset synchronously from ``rst_n`` (house rule
S5). A unit that holds a vendored cell declares an input port ``rst_ni`` and connects it to
the cell; the shell drives that port from a register of its own, low while the unit's
``rst_n`` is low, so the cell's reset pin is never driven by combinational logic (a gated
reset such as ``rst_n & ~soft_reset`` can glitch the cell into reset) and is released on a
clock edge, the same edge as ``rst_n`` (a cell still in reset after the unit's flops left
it would drop a transfer: a PULP spill register is ready while held in reset).

The port is optional: a shell connects ``rst_ni`` only to the units whose module header
declares it (:func:`takes_rst_ni`), so every existing unit keeps its port list. The unit's
header names it in a group whose note says ``registered`` (``cell reset [level]: rst_ni
(registered, active low)``): lint rule S15 accepts a module input on an asynchronous reset
pin only then. A unit may instead bridge its own ``rst_n`` (``asp_rst_bridge``, as the frame
starter does); the unit's ``rst_n`` itself is a flop output in every shell too (with soft
reset, ``op_soft_reset``'s registered ``unit_rst_n``). Where the
register sits: in ``mp_control`` (memory-path kernel) and ``op_control`` (operator kernel)
it is the reset synchronizer's output (the vendored ``sync``), ``rst_n`` itself;
with soft reset, ``op_soft_reset``'s one flop is both the unit's ``rst_n`` and its
``rst_ni`` (taken from the next state; after the kernel's own reset it rises one cycle after
the shell's ``rst_n``, while the shell's streams are still idle). A stream slot in a
memory-path kernel takes the memory-path kernel's ``rst_ni``; the stream simulation top
``st_top`` and every
unit bench take it from the bench (:func:`follow`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PORT = "rst_ni"  # the unit port name, the PULP cells' own
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def module_header(module: str, sources: Iterable[str | Path]) -> str | None:
    """The text of ``module``'s declaration up to the end of its port list (comments
    removed), from the first of ``sources`` that declares it; None when none does."""
    pat = re.compile(rf"\bmodule\s+{re.escape(module)}\b(.*?)\)\s*;", re.S)
    for src in sources:
        path = Path(src)
        if not path.is_file():
            continue
        m = pat.search(_COMMENT.sub(" ", path.read_text(errors="replace")))
        if m:
            return m.group(1)
    return None


_INPUT = re.compile(rf"\binput\s+(?:wire\s+|logic\s+|var\s+logic\s+)?(?:\[[^\]]*\]\s*)?"
                    rf"{PORT}\b")


def takes_rst_ni(module: str, sources: Iterable[str | Path]) -> bool:
    """Whether ``module`` (declared in one of ``sources``) has an ``rst_ni`` input port (an
    ``rst_ni`` output, as ``asp_rst_bridge`` drives, is not one)."""
    header = module_header(module, sources)
    return header is not None and _INPUT.search(header) is not None


def units_taking_rst_ni(units: Iterable[str], sources: Iterable[str | Path]) -> set[str]:
    """The names among ``units`` whose module takes ``rst_ni``."""
    srcs = [Path(s) for s in sources]
    return {u for u in units if takes_rst_ni(u, srcs)}


def follow(dut: Any, clk: str = "clk", rst: str = "rst_n") -> bool:
    """In a cocotb bench of a unit or module: when ``dut`` has an ``rst_ni`` input, drive it
    as the shell does: equal to ``rst`` (the shells' copy leaves reset on the same edge as
    ``rst_n``), so a cell is out of reset for the bench's first transfer. ``clk`` is kept
    for the callers' symmetry. Returns whether it does. A top
    with ``ap_rst_n`` (a kernel or a shell control block, where ``rst_ni`` is the shell's
    own output) is left alone, and so is a top whose source shows ``rst_ni`` is no port of
    it (a generated top holding the register's net). Call it before the reset sequence."""
    if not hasattr(dut, PORT) or hasattr(dut, "ap_rst_n"):
        return False
    try:
        name, path = dut._def_name, dut._def_file
    except Exception:  # a simulator without definition names: the name test alone
        name, path = None, None
    if name and path and Path(path).is_file() and not takes_rst_ni(name, [path]):
        return False
    import cocotb

    pin, source = getattr(dut, PORT), getattr(dut, rst)
    pin.value = 0

    async def mirror() -> None:
        while True:
            await source.value_change
            value = source.value
            pin.value = int(value) if value.is_resolvable else 0

    cocotb.start_soon(mirror())
    return True
