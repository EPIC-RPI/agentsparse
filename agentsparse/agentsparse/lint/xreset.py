"""The value of a module's outputs on the first cycle after reset, in three-valued logic
(0, 1, unknown), with the registers each unknown bit comes from. S14 uses it to drop a
reset-less register that a reset register masks there (lint/cone.py).

The flattened yosys netlist (``prep -flatten``, JSON) is evaluated bit by bit from the
outputs: every register that has a reset holds its reset value, every other register is
unknown and is the source of its own unknown bits, inputs are unknown (``rst_n`` is 1),
constants are known. A cell gives a known bit only when its known inputs decide it whatever
the unknown ones are (a ``$mux`` whose select is known, an AND with a 0, a shift of
zeros, ...); any other unknown output carries the sources of every unknown input. A cell
type not modelled here is unknown whenever an input is, so the evaluation can only keep a
register in, never drop one that matters.

The case it exists for: ``valid = v_q ? (1 << ch_q) : '0`` with ``v_q`` reset to 0 and
``ch_q`` without a reset. After reset ``valid`` is 0 whatever ``ch_q`` holds; S14 reported
``ch_q`` (report 35, a foreign DMA). ``v_q`` reset to 1, or ``v_q | ch_q[0]``, still reports.

What it does not decide: whether the reset-less register is written before the reset one
lets it through (a sequence, not a value): random initial state in simulation and
``asp prove`` see that.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

Bit = int | frozenset  # 0, 1, or unknown with the names of the registers it comes from
X: frozenset = frozenset()
_SEQ = re.compile(r"^\$(\w*dff\w*|\w*dlatch\w*|sr|\w*_ff_|ff)$")
_BITWISE = {"$and", "$or", "$xor", "$xnor"}
_UNARY = {"$not", "$pos", "$buf"}
_REDUCE = {"$reduce_and", "$reduce_or", "$reduce_xor", "$reduce_xnor", "$reduce_bool",
           "$logic_not"}
_ARITH = {"$add", "$sub", "$mul", "$neg", "$lt", "$le", "$gt", "$ge", "$eq", "$ne", "$eqx",
          "$nex", "$logic_and", "$logic_or"}
_SHIFT = {"$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx"}


def _join(bits: Iterable[Bit]) -> frozenset:
    out: set[str] = set()
    for b in bits:
        if isinstance(b, frozenset):
            out |= b
    return frozenset(out)


def _param(cell: dict[str, Any], name: str, default: int = 0) -> int:
    v = cell.get("parameters", {}).get(name)
    if v is None:
        return default
    if isinstance(v, int):
        return v
    try:
        return int(str(v), 2)
    except ValueError:
        return default


def _const(b: Any) -> Bit | None:
    if isinstance(b, int):
        return None
    return 1 if b == "1" else 0 if b == "0" else X


def _ext(bits: list[Bit], width: int, signed: bool) -> list[Bit]:
    if len(bits) >= width:
        return bits[:width]
    fill = bits[-1] if signed and bits else 0
    return bits + [fill] * (width - len(bits))


def _int(bits: list[Bit], signed: bool) -> int | None:
    if any(isinstance(b, frozenset) for b in bits):
        return None
    v = sum(int(b) << i for i, b in enumerate(bits))
    if signed and bits and bits[-1] == 1:
        v -= 1 << len(bits)
    return v


def _bits(v: int, width: int) -> list[Bit]:
    return [(v >> i) & 1 for i in range(width)]


def _and(a: Bit, b: Bit) -> Bit:
    if a == 0 or b == 0:
        return 0
    if a == 1 and b == 1:
        return 1
    return _join([a, b])


def _or(a: Bit, b: Bit) -> Bit:
    if a == 1 or b == 1:
        return 1
    if a == 0 and b == 0:
        return 0
    return _join([a, b])


def _xor(a: Bit, b: Bit) -> Bit:
    if isinstance(a, frozenset) or isinstance(b, frozenset):
        return _join([a, b])
    return int(a) ^ int(b)


def _not(a: Bit) -> Bit:
    return a if isinstance(a, frozenset) else 1 - int(a)


def _any(bits: list[Bit]) -> Bit:
    """OR of ``bits``."""
    out: Bit = 0
    for b in bits:
        out = _or(out, b)
    return out


def _all(bits: list[Bit]) -> Bit:
    out: Bit = 1
    for b in bits:
        out = _and(out, b)
    return out


def _mux(s: Bit, a: Bit, b: Bit) -> Bit:
    if s == 0:
        return a
    if s == 1:
        return b
    if not isinstance(a, frozenset) and a == b:
        return a
    return _join([s, a, b])


class Evaluator:
    """Three-valued values of the bits of a flattened yosys module (``mod``) in one
    state: ``inputs`` (port name -> 0/1) fixes inputs, every other input is unknown;
    ``state(cell_name, cell, k)`` gives bit ``k`` of a register's output."""

    def __init__(self, mod: dict[str, Any], inputs: dict[str, int], state) -> None:
        self.mod = mod
        self.cells = mod.get("cells", {})
        self.state = state
        self.value: dict[int, Bit] = {}
        for name, p in mod.get("ports", {}).items():
            if p.get("direction") != "input":
                continue
            for b in p["bits"]:
                if isinstance(b, int):
                    self.value[b] = inputs.get(name, frozenset({f"<input {name}>"}))
        self.driver: dict[int, tuple[str, str, int]] = {}
        for cname, cell in self.cells.items():
            dirs = cell.get("port_directions", {})
            for port, bits in cell.get("connections", {}).items():
                if dirs.get(port) == "output":
                    for k, b in enumerate(bits):
                        if isinstance(b, int):
                            self.driver.setdefault(b, (cname, port, k))

    def bit(self, b: Any) -> Bit:
        c = _const(b)
        if c is not None:
            return c
        self._settle([b])
        return self.value.get(b, X)

    def bits(self, bits: list[Any]) -> list[Bit]:
        self._settle([b for b in bits if isinstance(b, int)])
        return [_const(b) if not isinstance(b, int) else self.value.get(b, X) for b in bits]

    def _settle(self, bits: list[int]) -> None:
        """Evaluate the cells driving ``bits``, inputs first (iterative; a combinational
        loop is unknown)."""
        todo = [b for b in bits if b not in self.value]
        on_stack: set[str] = set()
        stack: list[str] = []
        for b in todo:
            if b in self.value or b not in self.driver:
                continue
            stack.append(self.driver[b][0])
            while stack:
                cname = stack[-1]
                cell = self.cells[cname]
                if _SEQ.match(cell.get("type", "")):
                    self._sequential(cname, cell)
                    stack.pop()
                    continue
                on_stack.add(cname)
                need = []
                for port, pbits in cell.get("connections", {}).items():
                    if cell.get("port_directions", {}).get(port) != "input":
                        continue
                    for x in pbits:
                        if isinstance(x, int) and x not in self.value and x in self.driver:
                            d = self.driver[x][0]
                            if d in on_stack:  # a loop: its bits are unknown
                                self.value[x] = X
                            else:
                                need.append(d)
                if need:
                    stack.append(need[0])
                    continue
                self._comb(cell)
                on_stack.discard(cname)
                stack.pop()
        for b in bits:
            self.value.setdefault(b, X)  # undriven

    def _sequential(self, cname: str, cell: dict[str, Any]) -> None:
        for k, b in enumerate(cell.get("connections", {}).get("Q", [])):
            if isinstance(b, int):
                self.value[b] = self.state(cname, cell, k)

    def _in(self, cell: dict[str, Any], port: str) -> list[Bit]:
        return [_const(b) if not isinstance(b, int) else self.value.get(b, X)
                for b in cell.get("connections", {}).get(port, [])]

    def _comb(self, cell: dict[str, Any]) -> None:
        conns = cell.get("connections", {})
        dirs = cell.get("port_directions", {})
        outs = {p: bits for p, bits in conns.items() if dirs.get(p) == "output"}
        if "Y" in outs and len(outs) == 1:
            ys = _eval(cell, self._in)
            if ys is not None:
                for b, v in zip(outs["Y"], ys, strict=False):
                    if isinstance(b, int):
                        self.value[b] = v
                return
        # not modelled (a memory read, a divider, ...): unknown, from every unknown input
        unknown = _join(v for p in conns if dirs.get(p) == "input"
                        for v in self._in(cell, p))
        for bits in outs.values():
            for b in bits:
                if isinstance(b, int):
                    self.value[b] = unknown


def _eval(cell: dict[str, Any], get) -> list[Bit] | None:
    """The output bits ``Y`` of a combinational cell, or None for a cell not modelled."""
    t = cell.get("type", "")
    yw = _param(cell, "Y_WIDTH", _param(cell, "WIDTH", len(cell["connections"].get("Y", []))))
    sa, sb = bool(_param(cell, "A_SIGNED")), bool(_param(cell, "B_SIGNED"))
    if t == "$mux":
        a, b, s = get(cell, "A"), get(cell, "B"), get(cell, "S")
        return [_mux(s[0], x, y) for x, y in zip(a, b, strict=False)]
    if t == "$pmux":
        a, b, s = get(cell, "A"), get(cell, "B"), get(cell, "S")
        w = len(a)
        if all(not isinstance(x, frozenset) for x in s):
            hot = [i for i, x in enumerate(s) if x == 1]
            if not hot:
                return a
            if len(hot) == 1:
                return b[hot[0] * w:(hot[0] + 1) * w]
        out = []
        for k in range(w):  # a bit all the possible choices agree on is known
            choices = [a[k], *[b[i * w + k] for i, x in enumerate(s) if x != 0]]
            known = {c for c in choices if not isinstance(c, frozenset)}
            if len(known) == 1 and all(not isinstance(c, frozenset) for c in choices):
                out.append(known.pop())
            else:
                out.append(_join([*s, *choices]))
        return out
    if t in _UNARY:
        a = _ext(get(cell, "A"), yw, sa)
        return [_not(x) for x in a] if t == "$not" else a
    if t in _BITWISE:
        a, b = _ext(get(cell, "A"), yw, sa), _ext(get(cell, "B"), yw, sb)
        op = {"$and": _and, "$or": _or, "$xor": _xor,
              "$xnor": lambda p, q: _not(_xor(p, q))}[t]
        return [op(x, y) for x, y in zip(a, b, strict=True)]
    if t in _REDUCE:
        a = get(cell, "A")
        if t == "$reduce_and":
            r = _all(a)
        elif t in ("$reduce_or", "$reduce_bool"):
            r = _any(a)
        elif t == "$logic_not":
            r = _not(_any(a))
        else:
            r = _join(a) if any(isinstance(x, frozenset) for x in a) else sum(a) & 1
            if t == "$reduce_xnor":
                r = _not(r)
        return _ext([r], yw, False)
    if t in ("$logic_and", "$logic_or"):
        a, b = _any(get(cell, "A")), _any(get(cell, "B"))
        return _ext([_and(a, b) if t == "$logic_and" else _or(a, b)], yw, False)
    if t in ("$eq", "$ne", "$eqx", "$nex"):
        w = max(_param(cell, "A_WIDTH"), _param(cell, "B_WIDTH"))
        signed = sa and sb
        a, b = _ext(get(cell, "A"), w, signed), _ext(get(cell, "B"), w, signed)
        eq = _all([_not(_xor(x, y)) for x, y in zip(a, b, strict=True)])
        return _ext([eq if t in ("$eq", "$eqx") else _not(eq)], yw, False)
    if t in _SHIFT:
        return _shift(t, cell, get, yw, sa, sb)
    if t in _ARITH:
        signed = sa and sb
        w = max(_param(cell, "A_WIDTH"), _param(cell, "B_WIDTH", 0), yw)
        a = _ext(get(cell, "A"), w, signed)
        b = _ext(get(cell, "B"), w, signed) if t != "$neg" else []
        x, y = _int(a, signed), (_int(b, signed) if t != "$neg" else 0)
        if x is None or y is None:
            return [_join([*a, *b])] * yw
        r = {"$add": x + y, "$sub": x - y, "$mul": x * y, "$neg": -x, "$lt": int(x < y),
             "$le": int(x <= y), "$gt": int(x > y), "$ge": int(x >= y)}[t]
        return _bits(r % (1 << yw), yw)
    return None


def _shift(t: str, cell: dict[str, Any], get, yw: int, sa: bool, sb: bool) -> list[Bit]:
    a, b = get(cell, "A"), get(cell, "B")
    if t == "$shiftx":  # Y[i] = A[i + B], unknown outside A
        n = _int(b, sb)
        if n is None:
            return [_join([*a, *b])] * yw
        return [a[i + n] if 0 <= i + n < len(a) else X for i in range(yw)]
    w = max(len(a), yw)
    a = _ext(a, w, sa)
    n = _int(b, sb and t == "$shift")
    if n is None:
        if all(x == 0 for x in a):
            return [0] * yw  # zeros shifted any distance
        return [_join([*a, *b])] * yw
    if t in ("$shl", "$sshl") or (t == "$shift" and n < 0):
        n = abs(n)
        out = [0] * n + a
    else:
        fill = a[-1] if t == "$sshr" and sa else 0
        out = a[n:] + [fill] * n
    return (out + [0] * yw)[:yw]


def _levels(rst: str | dict[str, int], during: bool) -> dict[str, int]:
    """Port values while reset is applied (``during``) or released: ``rst`` is the
    active-low reset's name, or ``{port: active level}`` (foreign code: ``ap_rst`` high,
    ``ap_rst_n`` low; lint's foreign profile)."""
    levels = {rst: 0} if isinstance(rst, str) else dict(rst)
    return {n: (v if during else 1 - v) for n, v in levels.items()}


def reset_values(mod: dict[str, Any], has_reset: dict[str, bool],
                 rst: str | dict[str, int] = "rst_n") -> dict[tuple[str, int], Bit]:
    """(register cell, bit) -> the value the bit holds after reset, for the registers in
    ``has_reset``: an asynchronous reset's value, else the next state with ``rst`` low
    (a synchronous reset is a mux in front of D after ``prep``); unknown when that does not
    decide it. ``rst``: a name (active low) or ``{port: active level}``."""
    during = Evaluator(mod, _levels(rst, True), lambda cname, cell, k: X)
    out: dict[tuple[str, int], Bit] = {}
    for cname, cell in mod.get("cells", {}).items():
        if not has_reset.get(cname):
            continue
        conns = cell.get("connections", {})
        q = conns.get("Q", [])
        for param in ("ARST_VALUE", "SRST_VALUE"):
            if param in cell.get("parameters", {}):
                raw = str(cell["parameters"][param])[::-1]  # MSB first in the JSON
                for k in range(len(q)):
                    out[(cname, k)] = (1 if raw[k] == "1" else 0) if k < len(raw) \
                        and raw[k] in "01" else X
                break
        else:
            src = conns.get("AD") or conns.get("D", [])
            vals = during.bits(src)
            for k in range(len(q)):
                out[(cname, k)] = vals[k] if k < len(vals) else X
    return out


def after_reset(mod: dict[str, Any], has_reset: dict[str, bool], names: dict[int, str],
                outputs: Iterable[str], rst: str | dict[str, int] = "rst_n"
                ) -> dict[str, frozenset | None]:
    """output port -> the registers its unknown bits come from on the first cycle after
    reset (None: every bit known). ``has_reset``: register cell -> it has a reset;
    ``names``: bit -> net name (a reset-less register is named by its output net)."""
    resets = reset_values(mod, has_reset, rst)

    def state(cname: str, cell: dict[str, Any], k: int) -> Bit:
        if has_reset.get(cname):
            return resets.get((cname, k), X)
        q = cell.get("connections", {}).get("Q", [])
        b = q[k] if k < len(q) else None
        return frozenset({names.get(b, "?").split("[")[0]}) if isinstance(b, int) else X

    ev = Evaluator(mod, _levels(rst, False), state)
    ports = mod.get("ports", {})
    out: dict[str, frozenset | None] = {}
    for port in outputs:
        vals = ev.bits(ports.get(port, {}).get("bits", []))
        unknown = [v for v in vals if isinstance(v, frozenset)]
        out[port] = _join(unknown) if unknown else None
    return out
