"""A module's own logic, from yosys: the word-level netlist (operators), the generic gate
netlist (gates), and an evaluator of the word-level cells.

One yosys run per elaborated design writes three netlists, hierarchy kept (no flatten):

- ``op``: after ``proc; memory_collect`` and light cleanup (``opt_expr; opt_clean;
  wreduce``): adders, comparators, muxes, shifts, reductions, bitwise gates, constants,
  registers (``$dff`` with the reset and enable logic as the code writes them) and
  memories, each cell with its ``src`` line. This is "what the code says", before any
  mapping.
- ``gate``: the same after ``techmap; opt_expr; opt_clean``: yosys's generic gate library
  (``$_AND_``, ``$_OR_``, ``$_XOR_``, ``$_MUX_``, ``$_NOT_``, flip-flops), every gate keeping
  the ``src`` of the operator it came from. It is yosys's generic mapping, neither an FPGA's
  LUTs nor an ASIC's cells.
- ``abc``: the gate netlist after ``abc -g AND,OR,XOR,MUX`` (counts and depth only).

The evaluator computes every word-level cell from the values of the module's sources (its
input ports, register outputs, memory read data and child outputs) with the semantics of
yosys's cell library (``techlibs/common/simlib.v``): operands extended by their own
signedness when both are signed, else zero-extended; results truncated to the output
width. It works on NumPy arrays, so one call evaluates one cycle or every operand pair of
a small cell. A cell whose inputs are unknown, or whose type it does not evaluate, gives
no value; :func:`unevaluated` lists those types.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentsparse.hwdoc import elab

OP_PASSES = "proc; memory_collect; opt_expr; opt_clean; wreduce; opt_clean"
GATE_PASSES = "techmap; opt_expr; opt_clean"
ABC_PASSES = "abc -g AND,OR,XOR,MUX; opt_clean"

FF_TYPES = elab.FF_TYPES | {"$_DFF_P_", "$_DFF_N_"}
LATCH_TYPES = elab.LATCH_TYPES
MEM_TYPES = elab.MEM_TYPES
IGNORED = {"$scopeinfo", "$assert", "$assume", "$cover", "$live", "$fair", "$print",
           "$check", "$meminit", "$meminit_v2", "$specify2", "$specify3", "$specrule",
           "$initstate", "$anyconst", "$anyseq", "$allconst", "$allseq"}

UNARY = {"$not", "$pos", "$neg", "$reduce_and", "$reduce_or", "$reduce_xor", "$reduce_xnor",
         "$reduce_bool", "$logic_not"}
BINARY = {"$and", "$or", "$xor", "$xnor", "$add", "$sub", "$mul", "$div", "$mod",
          "$divfloor", "$modfloor", "$logic_and", "$logic_or", "$eq", "$ne", "$eqx", "$nex",
          "$lt", "$le", "$gt", "$ge", "$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx"}
MUXES = {"$mux", "$pmux", "$bmux", "$demux", "$bwmux"}
GATES = {"$_AND_", "$_OR_", "$_XOR_", "$_XNOR_", "$_NAND_", "$_NOR_", "$_ANDNOT_",
         "$_ORNOT_", "$_NOT_", "$_BUF_", "$_MUX_", "$_NMUX_"}
EVALUATED = UNARY | BINARY | MUXES | GATES | {"$lut"}

INT_BITS = 62  # widths up to this are evaluated in int64, wider ones as Python integers


class LogicError(RuntimeError):
    """yosys is missing or rejected the design."""


# ── running yosys ───────────────────────────────────────────────────────────────────────


def run(sources: list[Path], top: str, include_dirs: list[Path], work: Path,
        binary: str | None = None) -> dict[str, dict[str, Any]]:
    """The ``op``, ``gate`` and ``abc`` netlists of a design (hierarchy kept)."""
    binary = binary or elab.yosys_binary()
    if not binary:
        raise LogicError("yosys not found")
    work.mkdir(parents=True, exist_ok=True)
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.synth import yosys_reads

    read = yosys_reads([Path(s).resolve() for s in sources], top,
                       [Path(i).resolve() for i in include_dirs], defines={"SYNTHESIS": None})
    out = {k: work / f"{top}_{k}.json" for k in ("op", "gate", "abc")}
    script = (f"{read}; hierarchy -check -top {top}; "
              f"{OP_PASSES}; write_json {out['op']}; {GATE_PASSES}; write_json {out['gate']}; "
              f"{ABC_PASSES}; write_json {out['abc']}")
    proc = launch.yosys(["-q", "-p", script], exe=binary, timeout=1200)
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or proc.why()).strip().splitlines()[-8:])
        raise LogicError(f"yosys could not map {top}:\n{tail}")
    return {k: json.loads(p.read_text()) for k, p in out.items()}


# ── the netlist ─────────────────────────────────────────────────────────────────────────


def _num(v: Any) -> Any:
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v and set(v) <= {"0", "1"}:
        return int(v, 2)
    return v


@dataclass
class Cell:
    id: int
    name: str
    type: str
    params: dict[str, Any]
    ins: dict[str, list[Any]]  # port -> bits, LSB first (int bit ids or "0"/"1"/"x"/"z")
    outs: dict[str, list[Any]]
    src: str = ""  # first src location, ``file:line.col-line.col``
    line: int | None = None
    kind: str = "comb"  # comb, ff, latch, mem, inst, ignored

    def p(self, key: str, default: int = 0) -> int:
        v = self.params.get(key, default)
        return int(v) if isinstance(v, int) else default

    @property
    def y(self) -> list[Any]:
        return next(iter(self.outs.values()), [])


@dataclass
class Port:
    name: str
    direction: str
    bits: list[Any]


@dataclass
class Module:
    key: str
    name: str
    ports: list[Port]
    cells: list[Cell]
    names: dict[str, list[Any]]  # public netnames -> bits
    src_of: dict[str, str] = field(default_factory=dict)  # netname -> src
    driver: dict[int, tuple[str, str, int]] = field(default_factory=dict)  # bit -> (node, pin, i)
    sinks: dict[int, list[tuple[str, str, int]]] = field(default_factory=dict)

    def cell(self, cid: int) -> Cell:
        return self.cells[cid]

    def port(self, name: str) -> Port | None:
        return next((p for p in self.ports if p.name == name), None)

    @property
    def comb(self) -> list[Cell]:
        return [c for c in self.cells if c.kind == "comb"]


def _first_src(attrs: dict[str, Any]) -> tuple[str, int | None]:
    src = str(attrs.get("src", "")).split("|")[0]
    m = re.match(r"^(.*):(\d+)(?:\.\d+-\d+\.\d+)?$", src)
    return src, (int(m.group(2)) if m else None)


def read(data: dict[str, Any]) -> dict[str, Module]:
    """Every module of a yosys JSON netlist, by yosys key."""
    mods = data.get("modules", {})
    keys = {k: elab._base_name(k, m) for k, m in mods.items()}
    return {k: _module(k, keys[k], m, keys) for k, m in sorted(mods.items())}


def _module(key: str, name: str, mod: dict[str, Any], keys: dict[str, str]) -> Module:
    ports = [Port(n, p["direction"], list(p["bits"])) for n, p in mod.get("ports", {}).items()]
    names: dict[str, list[Any]] = {}
    srcs: dict[str, str] = {}
    for raw, n in mod.get("netnames", {}).items():
        nm = elab._clean(raw)
        if nm.startswith("$") or n.get("hide_name"):
            continue
        names[nm] = list(n["bits"])
        srcs[nm] = _first_src(n.get("attributes", {}))[0]
    cells: list[Cell] = []
    for cname, c in sorted(mod.get("cells", {}).items()):
        ctype = c["type"]
        dirs = c.get("port_directions", {})
        conns = c.get("connections", {})
        if ctype in keys or not ctype.startswith("$"):
            kind = "inst"
        elif ctype in FF_TYPES or ctype.startswith(("$_DFF", "$_SDFF", "$_DFFE", "$_SDFFE",
                                                    "$_SDFFCE", "$_ALDFF", "$_DFFSR")):
            kind = "ff"
        elif ctype in LATCH_TYPES or ctype.startswith(("$_DLATCH", "$_SR_")):
            kind = "latch"
        elif ctype in MEM_TYPES or ctype.startswith("$mem"):
            kind = "mem"
        elif ctype in IGNORED:
            kind = "ignored"
        else:
            kind = "comb"
        ins = {p: list(b) for p, b in conns.items() if dirs.get(p, "input") == "input"}
        outs = {p: list(b) for p, b in conns.items() if dirs.get(p) == "output"}
        src, line = _first_src(c.get("attributes", {}))
        params = {p: _num(v) for p, v in c.get("parameters", {}).items()}
        cells.append(Cell(len(cells), elab._clean(cname), ctype, params, ins, outs, src, line,
                          kind))
    m = Module(key, name, ports, cells, names, srcs)
    for p in ports:
        if p.direction in ("input", "inout"):
            for i, b in enumerate(p.bits):
                if isinstance(b, int):
                    m.driver[b] = (f"port:{p.name}", p.name, i)
        if p.direction in ("output", "inout"):
            for i, b in enumerate(p.bits):
                if isinstance(b, int):
                    m.sinks.setdefault(b, []).append((f"port:{p.name}", p.name, i))
    for c in cells:
        for pin, bits in c.outs.items():
            for i, b in enumerate(bits):
                if isinstance(b, int):
                    m.driver[b] = (f"c:{c.id}", pin, i)
        for pin, bits in c.ins.items():
            for i, b in enumerate(bits):
                if isinstance(b, int):
                    m.sinks.setdefault(b, []).append((f"c:{c.id}", pin, i))
    return m


# ── naming bits ─────────────────────────────────────────────────────────────────────────


class Namer:
    """The source's names for bits: the narrowest public net that carries a run of bits
    in order, written as Verilog (``row[1][8:4]``, ``mag_a``, ``acc_q[3]``)."""

    def __init__(self, mod: Module) -> None:
        self.mod = mod
        self.at: dict[int, list[tuple[str, int]]] = {}
        for nm, bits in mod.names.items():
            for i, b in enumerate(bits):
                if isinstance(b, int):
                    self.at.setdefault(b, []).append((nm, i))
        for v in self.at.values():
            v.sort(key=lambda t: (self._rank(t[0]), t[0]))

    def _rank(self, nm: str) -> tuple:
        port = self.mod.port(nm) is not None
        width = len(self.mod.names.get(nm, []))
        return (not port, nm.startswith("_"), width, len(nm))

    def run(self, bits: list[int]) -> str:
        """A name for ``bits`` (consecutive, LSB first), or "" when no net carries them."""
        hit = self.where(bits)
        return self.slice(*hit) if hit else ""

    def where(self, bits: list[int]) -> tuple[str, int, int] | None:
        """(net, low, high) of the net that carries ``bits`` in order."""
        if not bits:
            return None
        for nm, i in self.at.get(bits[0], []):
            full = self.mod.names[nm]
            if full[i:i + len(bits)] == bits:
                return nm, i, i + len(bits) - 1
        return None

    def container(self, bits: list[Any]) -> str:
        """The narrowest net holding every one of ``bits`` (a cell's output inside a wider
        net with constant bits, ``row[1]``), else ""."""
        ints = [b for b in bits if isinstance(b, int)]
        if not ints:
            return ""
        for nm, _ in self.at.get(ints[0], []):
            full = set(self.mod.names[nm])
            if all(b in full for b in ints):
                return nm
        return ""

    def slice(self, nm: str, lo: int, hi: int) -> str:
        full = self.mod.names[nm]
        if lo == 0 and hi == len(full) - 1:
            return nm
        if lo == hi:
            return f"{nm}[{lo}]"
        return f"{nm}[{hi}:{lo}]"

    def exact(self, bits: list[Any]) -> str:
        """A net whose bits are exactly ``bits``, else ""."""
        for nm, i in self.at.get(bits[0], []) if bits and isinstance(bits[0], int) else []:
            if i == 0 and self.mod.names[nm] == bits:
                return nm
        return ""


# ── the evaluator ───────────────────────────────────────────────────────────────────────


def unevaluated(mod: Module) -> dict[str, int]:
    """Combinational cell types of ``mod`` the evaluator gives no value for, with counts."""
    out: dict[str, int] = {}
    for c in mod.comb:
        if c.type not in EVALUATED:
            out[c.type] = out.get(c.type, 0) + 1
    return dict(sorted(out.items()))


def topo(mod: Module) -> list[Cell]:
    """Combinational cells in an order where every cell follows the cells it reads."""
    comb = mod.comb
    by_bit: dict[int, int] = {}
    for c in comb:
        for bits in c.outs.values():
            for b in bits:
                if isinstance(b, int):
                    by_bit[b] = c.id
    deps: dict[int, set[int]] = {}
    for c in comb:
        deps[c.id] = {by_bit[b] for bits in c.ins.values() for b in bits
                      if isinstance(b, int) and b in by_bit} - {c.id}
    order: list[Cell] = []
    state: dict[int, int] = {}
    for c in comb:
        stack = [(c.id, iter(sorted(deps[c.id])))]
        if c.id in state:
            continue
        state[c.id] = 1
        while stack:
            cid, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                state[cid] = 2
                order.append(mod.cells[cid])
                continue
            if state.get(nxt) is None:
                state[nxt] = 1
                stack.append((nxt, iter(sorted(deps[nxt]))))
            # a cycle (state 1) is left: its cells see unknown inputs
    return order


class Values:
    """Bit values over ``n`` lanes (NumPy arrays); a missing bit is unknown."""

    def __init__(self, n: int = 1, wide: bool = False) -> None:
        self.n = n
        self.dtype = object if wide else np.int64
        self.bits: dict[int, np.ndarray] = {}

    def const(self, v: int) -> np.ndarray:
        return np.full(self.n, v, dtype=self.dtype)

    def word(self, bits: list[Any]) -> np.ndarray | None:
        acc = self.const(0)
        for i, b in enumerate(bits):
            if isinstance(b, int):
                v = self.bits.get(b)
                if v is None:
                    return None
                if self.dtype is object or i < 63:
                    acc = acc | (v << i) if self.dtype is object else acc | (v << np.int64(i))
                continue
            if b == "1":
                acc = acc | (self.const(1) << i) if self.dtype is object else acc | (
                    np.int64(1) << np.int64(i))
            elif b != "0":
                return None  # x or z
        return acc

    def put(self, bits: list[Any], v: np.ndarray | None) -> None:
        for i, b in enumerate(bits):
            if not isinstance(b, int):
                continue
            if v is None:
                self.bits.pop(b, None)
            else:
                self.bits[b] = (v >> i) & 1 if self.dtype is object else (v >> np.int64(i)) & 1

    def set_word(self, bits: list[Any], value: int | np.ndarray) -> None:
        arr = np.asarray(value).astype(self.dtype) if not isinstance(value, int) else \
            self.const(value)
        if self.dtype is not object:
            arr = arr & np.int64((1 << min(len(bits), INT_BITS + 1)) - 1)
        self.put(bits, arr)


def _mask(w: int) -> int:
    return (1 << w) - 1


def evaluate(mod: Module, vals: Values, order: list[Cell] | None = None) -> Values:
    """Compute every combinational cell of ``mod`` (in place) from the source bits already
    in ``vals``. Cells with an unknown input, or of a type not evaluated, stay unknown."""
    for c in order if order is not None else topo(mod):
        try:
            out = _cell(c, vals)
        except (ZeroDivisionError, OverflowError, ValueError, TypeError):
            out = None
        for pin, bits in c.outs.items():
            vals.put(bits, None if out is None else out.get(pin))
    return vals


def _wide(mod: Module) -> bool:
    w = 0
    for c in mod.comb:
        for bits in [*c.ins.values(), *c.outs.values()]:
            w = max(w, len(bits))
    for p in mod.ports:
        w = max(w, len(p.bits))
    return w > INT_BITS


def new_values(mod: Module, n: int = 1) -> Values:
    return Values(n, _wide(mod))


def _sx(v: np.ndarray, w: int, signed: bool, wide: bool) -> np.ndarray:
    """``v`` (``w`` bits) as a signed or unsigned integer value."""
    if w <= 0:
        return v * 0
    v = v & _mask(w) if wide else v & np.int64(_mask(min(w, 63)))
    if signed:
        top = (v >> (w - 1)) & 1
        return v - (top << w) if wide else v - (top << np.int64(w))
    return v


def _cell(c: Cell, vals: Values) -> dict[str, np.ndarray] | None:
    t = c.type
    wide = vals.dtype is object
    if t not in EVALUATED:
        return None
    if t in GATES:
        return _gate(c, vals)
    yw = len(c.outs.get("Y", []))
    ym = _mask(yw)

    def fin(v: np.ndarray) -> dict[str, np.ndarray]:
        if not wide and yw > INT_BITS:
            raise OverflowError
        return {"Y": (v & ym) if wide else (v & np.int64(ym))}

    def b01(x: np.ndarray) -> np.ndarray:
        return np.asarray(x).astype(vals.dtype)

    if t in UNARY:
        a = vals.word(c.ins["A"])
        if a is None:
            return None
        aw = len(c.ins["A"])
        sa = bool(c.p("A_SIGNED"))
        if t == "$not":
            return fin(~_sx(a, aw, sa, wide))
        if t == "$pos":
            return fin(_sx(a, aw, sa, wide))
        if t == "$neg":
            return fin(-_sx(a, aw, sa, wide))
        if t == "$reduce_and":
            return fin(b01(a == (_mask(aw) if wide else np.int64(_mask(aw)))))
        if t in ("$reduce_or", "$reduce_bool"):
            return fin(b01(a != 0))
        if t in ("$reduce_xor", "$reduce_xnor"):
            par = vals.const(0)
            for i in range(aw):
                par = par ^ ((a >> i) & 1) if wide else par ^ ((a >> np.int64(i)) & 1)
            return fin(par if t == "$reduce_xor" else par ^ 1)
        if t == "$logic_not":
            return fin(b01(a == 0))
    if t in BINARY:
        a, b = vals.word(c.ins["A"]), vals.word(c.ins["B"])
        if a is None or b is None:
            return None
        aw, bw = len(c.ins["A"]), len(c.ins["B"])
        sa, sb = bool(c.p("A_SIGNED")), bool(c.p("B_SIGNED"))
        both = sa and sb
        if t in ("$shl", "$sshl", "$shr", "$sshr", "$shift", "$shiftx"):
            return _shift(t, c, a, b, aw, bw, sa, sb, yw, vals)
        if t in ("$logic_and", "$logic_or"):
            r = (a != 0) & (b != 0) if t == "$logic_and" else (a != 0) | (b != 0)
            return fin(b01(r))
        x, y = _sx(a, aw, both, wide), _sx(b, bw, both, wide)
        if t == "$and":
            return fin(x & y)
        if t == "$or":
            return fin(x | y)
        if t == "$xor":
            return fin(x ^ y)
        if t == "$xnor":
            return fin(~(x ^ y))
        if t == "$add":
            return fin(x + y)
        if t == "$sub":
            return fin(x - y)
        if t == "$mul":
            if not wide and aw + bw > INT_BITS:
                return fin(np.asarray((x.astype(object) * y.astype(object)) & ym).astype(
                    np.int64)) if yw <= INT_BITS else None
            return fin(x * y)
        if t in ("$div", "$mod", "$divfloor", "$modfloor"):
            if np.any(y == 0):
                return None
            xo, yo = x.astype(object), y.astype(object)
            if t in ("$divfloor", "$modfloor"):
                r = xo // yo if t == "$divfloor" else xo % yo
            else:
                q = np.array([abs(p) // abs(s) * (1 if (p < 0) == (s < 0) else -1)
                              for p, s in zip(xo, yo, strict=True)], dtype=object)
                r = q if t == "$div" else xo - yo * q
            r = np.asarray(r & ym, dtype=object)
            return {"Y": r if wide else r.astype(np.int64)}
        cmp = {"$eq": x == y, "$eqx": x == y, "$ne": x != y, "$nex": x != y, "$lt": x < y,
               "$le": x <= y, "$gt": x > y, "$ge": x >= y}
        return fin(b01(cmp[t]))
    if t in MUXES:
        return _mux(c, vals, wide)
    if t == "$lut":
        a = vals.word(c.ins["A"])
        if a is None:
            return None
        lut = c.params.get("LUT")
        lut = int(lut) if isinstance(lut, int) else 0
        return {"Y": np.vectorize(lambda i: (lut >> int(i)) & 1, otypes=[vals.dtype])(a)}
    return None


def _shift(t: str, c: Cell, a: np.ndarray, b: np.ndarray, aw: int, bw: int, sa: bool,
           sb: bool, yw: int, vals: Values) -> dict[str, np.ndarray] | None:
    wide = vals.dtype is object
    ym = _mask(yw)
    cw = max(aw, yw)
    lim = cw + 1
    bs = _sx(b, bw, True, wide) if t in ("$shift", "$shiftx") and sb else b
    if t == "$shiftx":  # Y = A[B +: Y_WIDTH]; out of range bits are x: no value
        bo = bs.astype(object)
        if np.any(bo < 0) or np.any(bo + yw > aw):
            return None
        ao = a.astype(object)
        r = np.asarray((ao >> bo) & ym, dtype=object)
        return {"Y": r if wide else r.astype(np.int64)}
    ao = _sx(a, aw, sa, wide).astype(object)
    if t in ("$shl", "$sshl"):
        bo = np.minimum(bs.astype(object), lim)
        r = (ao << bo) & ym
    elif t == "$sshr" and sa:
        bo = np.minimum(bs.astype(object), lim)
        r = (ao >> bo) & ym
    elif t == "$shift":
        bo = bs.astype(object)
        left = np.minimum(-bo, lim)
        right = np.minimum(bo, lim)
        r = np.where(bo < 0, (ao << np.maximum(left, 0)) & ym,
                     ((ao & _mask(cw)) >> np.maximum(right, 0)) & ym)
    else:  # $shr, and $sshr of an unsigned operand
        bo = np.minimum(bs.astype(object), lim)
        r = ((ao & _mask(cw)) >> bo) & ym
    r = np.asarray(r, dtype=object)
    return {"Y": r if wide else r.astype(np.int64)}


def _mux(c: Cell, vals: Values, wide: bool) -> dict[str, np.ndarray] | None:
    t = c.type
    w = c.p("WIDTH", len(c.outs.get("Y", [])))
    s = vals.word(c.ins["S"])
    if s is None:
        return None
    if t == "$mux":  # only the selected input needs a value
        a, b = vals.word(c.ins["A"]), vals.word(c.ins["B"])
        sel = s != 0
        if a is None and b is None or (a is None and not np.all(sel)) or (
                b is None and np.any(sel)):
            return None
        if a is None:
            return {"Y": b}
        if b is None:
            return {"Y": a}
        return {"Y": np.where(sel, b, a).astype(vals.dtype)}
    if t == "$bwmux":
        a, b = vals.word(c.ins["A"]), vals.word(c.ins["B"])
        if a is None or b is None:
            return None
        return {"Y": (a & ~s) | (b & s)}
    if t == "$pmux":
        a = vals.word(c.ins["A"])
        bb = c.ins["B"]
        sw = len(c.ins["S"])
        if a is None:
            return None
        out = a.copy()
        done = np.zeros(vals.n, dtype=bool)
        for k in range(sw):  # the first selected case wins (a case statement's priority)
            sel = ((s >> k) & 1) != 0 if wide else ((s >> np.int64(k)) & 1) != 0
            pick = sel & ~done
            if np.any(pick):
                word = vals.word(bb[k * w:(k + 1) * w])
                if word is None:
                    return None
                out = np.where(pick, word, out).astype(vals.dtype)
            done |= sel
        return {"Y": out}
    if t == "$bmux":
        a = vals.word(c.ins["A"])
        if a is None:
            return None
        ao, so = a.astype(object), s.astype(object)
        r = np.asarray((ao >> (so * w)) & _mask(w), dtype=object)
        return {"Y": r if wide else r.astype(np.int64)}
    if t == "$demux":
        a = vals.word(c.ins["A"])
        if a is None:
            return None
        ao, so = a.astype(object), s.astype(object)
        r = np.asarray((ao & _mask(w)) << (so * w), dtype=object)
        return {"Y": r if wide or len(c.outs["Y"]) > INT_BITS else r.astype(np.int64)}
    return None


def _gate(c: Cell, vals: Values) -> dict[str, np.ndarray] | None:
    t = c.type
    ins = {}
    for p in ("A", "B", "S"):
        if p in c.ins:
            v = vals.word(c.ins[p])
            if v is None:
                return None
            ins[p] = v
    a, b = ins.get("A"), ins.get("B")
    r = {"$_AND_": lambda: a & b, "$_OR_": lambda: a | b, "$_XOR_": lambda: a ^ b,
         "$_XNOR_": lambda: 1 ^ (a ^ b), "$_NAND_": lambda: 1 ^ (a & b),
         "$_NOR_": lambda: 1 ^ (a | b), "$_ANDNOT_": lambda: a & (1 ^ b),
         "$_ORNOT_": lambda: a | (1 ^ b), "$_NOT_": lambda: 1 ^ a, "$_BUF_": lambda: a,
         "$_MUX_": lambda: np.where(ins["S"] != 0, b, a).astype(vals.dtype),
         "$_NMUX_": lambda: 1 ^ np.where(ins["S"] != 0, b, a).astype(vals.dtype)}[t]()
    return {"Y": r}


# ── sources ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Source:
    """A value the evaluator does not compute: an input port, a register's output, a
    memory's read data, a child's output. ``trace`` is its name in the waveform."""

    label: str
    bits: list[Any]
    kind: str  # in, reg, mem, child
    trace: str = ""


def sources(mod: Module) -> list[Source]:
    """Every source of ``mod``, named as the source and the trace name it."""
    namer = Namer(mod)
    out: list[Source] = []
    for p in mod.ports:
        if p.direction in ("input", "inout"):
            out.append(Source(p.name, p.bits, "in", p.name))
    for c in mod.cells:
        if c.kind in ("ff", "latch"):
            q = c.outs.get("Q", [])
            nm = namer.exact(q) or namer.run([b for b in q if isinstance(b, int)]) or c.name
            out.append(Source(nm, q, "reg", nm))
        elif c.kind == "mem":
            for pin, bits in c.outs.items():
                memid = str(c.params.get("MEMID", c.name)).lstrip("\\")
                out.append(Source(f"{memid}.{pin.lower()}", bits, "mem", ""))
        elif c.kind == "inst":
            for pin, bits in c.outs.items():
                out.append(Source(f"{c.name}.{pin}", bits, "child", f"{c.name}.{pin}"))
    return out
