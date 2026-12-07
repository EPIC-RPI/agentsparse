"""Model-scale emulation of an arithmetic cell from its synthesized gate netlist.

A study's cell (``y = cell(a, b)``, stateless: combinational or a feed-forward pipeline) is
synthesized to generic gates (yosys ``write_json``: ``$_AND_``, ``$_OR_``, ``$_XOR_``,
``$_MUX_``, ... and flip-flops). This module reads that netlist, checks that it is
stateless, simplifies it (constant propagation, structural hashing, dead logic removed) and
evaluates it **bit-sliced**: one machine word carries one wire for 32 or 64 products, so
one pass over the gate list computes 32 or 64 products. Because the cell path accumulates
exactly (the sum is associative and commutative), the products of one dot product can be
sliced along the reduction index and summed with popcounts:
``sum_j y_j = sum_k ±2**k · popcount(word of output bit k)``.

Evaluators (all bit-exact to each other; the generated CUDA kernel is in
``netlist_cuda.py``):

- :func:`eval_vectors_numpy` -- per-product reference on ``uint64`` words (NumPy only);
- :func:`eval_vectors_torch` / :func:`bitslice_matmul_torch` -- the pure-PyTorch fallback
  (no compiler needed; slow, also the cross-check of the CUDA kernel);
- :class:`netlist_cuda.CudaNetlist` -- the generated kernel (system ``nvcc``, ctypes).

**Modes** (:func:`choose_mode`; ``--cell-mode`` overrides): ``table`` when both operands
have at most 8 bits (the injector's table path); ``correction`` when the cell is provably
``a*b + E[bits]`` with ``E`` a table over at most 16 operand bits (:func:`find_correction`:
exhaustive when the operands have at most 20 bits, else random plus corner vectors); else
``bitslice``.

**The manifest** (``<cell>.emu.json``, :func:`load_manifest`) names the netlist file, its
sha256, the cell's widths, signedness, latency, declared accumulation and the twin, and
carries the equivalence check (``equivalence.ok``, ``equivalence.record``: the id of the
``function`` record of the check). A model-scale run refuses a manifest without a passing
check for this exact netlist (:func:`require_equivalence`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .spec import SpecError

MANIFEST_FORMAT = 1
ACCUMULATE = ("exact",)  # version 1: the cell path accumulates exactly
#: Declared accumulations this version refuses, with why (never approximated).
REFUSED_ACCUMULATE = {
    "saturating": "a saturating accumulator depends on the order of the adds, so the "
    "products of a dot product cannot be summed by popcount; model it as a unit golden "
    "model (policy unit_model, asp replay eval --unit) with this cell inside",
    "fused": "a fused multiply-accumulate puts the running sum inside the cell, which is "
    "state carried from product to product; this emulator covers stateless cells only",
}
CORRECTION_MAX_BITS = 16  # E table entries: at most 2**16
EXHAUSTIVE_MAX_BITS = 20  # operand bits up to which checks enumerate every pair
CHECK_SAMPLES = 1 << 16
CONTROL_INPUTS = {"clk": 0, "rst_n": 1, "in_valid": 1}  # steady streaming, out of reset
IGNORED_OUTPUTS = {"out_valid"}

ZERO, ONE = -1, -2  # constant signals; nodes are integers >= 0

# yosys generic gate cells -> (internal op, input ports)
GATES: dict[str, tuple[str, tuple[str, ...]]] = {
    "$_BUF_": ("buf", ("A",)),
    "$_NOT_": ("not", ("A",)),
    "$_AND_": ("and", ("A", "B")),
    "$_NAND_": ("nand", ("A", "B")),
    "$_OR_": ("or", ("A", "B")),
    "$_NOR_": ("nor", ("A", "B")),
    "$_XOR_": ("xor", ("A", "B")),
    "$_XNOR_": ("xnor", ("A", "B")),
    "$_ANDNOT_": ("andnot", ("A", "B")),
    "$_ORNOT_": ("ornot", ("A", "B")),
    "$_MUX_": ("mux", ("A", "B", "S")),
    "$_NMUX_": ("nmux", ("A", "B", "S")),
    "$_AOI3_": ("aoi3", ("A", "B", "C")),
    "$_OAI3_": ("oai3", ("A", "B", "C")),
    "$_AOI4_": ("aoi4", ("A", "B", "C", "D")),
    "$_OAI4_": ("oai4", ("A", "B", "C", "D")),
}
FLOP_KINDS = ("DFF", "DFFE", "SDFF", "SDFFE", "SDFFCE")


class NetlistError(SpecError):
    """The netlist cannot be emulated (stateful, unknown cell type, ports) or its manifest
    is missing, stale or unchecked."""


# ── the netlist ─────────────────────────────────────────────────────────────────────────


@dataclass
class Netlist:
    """A stateless cell as a gate list in topological order.

    Nodes ``0 .. w_a-1`` are the bits of ``a`` (LSB first), ``w_a .. w_a+w_b-1`` those of
    ``b``; every op ``(name, out, ins)`` defines node ``out`` from earlier nodes or the
    constants ``ZERO``/``ONE``. ``y`` holds a node or a constant per output bit. Ops are
    ``not``, ``and``, ``or``, ``xor`` and ``mux`` (``ins = (a, b, s)``: ``s ? b : a``)."""

    name: str
    w_a: int
    w_b: int
    ops: list[tuple[str, int, tuple[int, ...]]]
    y: list[int]
    latency: int = 0
    source_cells: dict[str, int] = field(default_factory=dict)
    flops: int = 0

    @property
    def w_y(self) -> int:
        return len(self.y)

    @property
    def n_nodes(self) -> int:
        return self.w_a + self.w_b + len(self.ops)

    @property
    def gates(self) -> int:
        """Two- and three-input operations (``not`` excluded: it folds into the others on
        a GPU's three-input logic instruction)."""
        return sum(1 for op, _, _ in self.ops if op != "not")

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for op, _, _ in self.ops:
            out[op] = out.get(op, 0) + 1
        return dict(sorted(out.items()))

    def canonical(self) -> str:
        """A text form that two netlists share exactly when they compute the same gate
        list (the generated kernels are a function of it)."""
        lines = [f"cell {self.name} a{self.w_a} b{self.w_b} y{self.w_y} L{self.latency}"]
        lines += [f"{o} {op} {' '.join(map(str, ins))}" for op, o, ins in self.ops]
        lines.append("y " + " ".join(map(str, self.y)))
        return "\n".join(lines) + "\n"

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {
            "cell": self.name,
            "widths": {"a": self.w_a, "b": self.w_b, "y": self.w_y},
            "latency": self.latency,
            "gates": self.gates,
            "ops": self.counts(),
            "flops_removed": self.flops,
            "source_cells": self.source_cells,
            "gate_list_sha256": self.digest(),
        }


class _Builder:
    """Simplifying constructor: constant folding, double negation, structural hashing."""

    def __init__(self, n_inputs: int) -> None:
        self.next = n_inputs
        self.ops: list[tuple[str, int, tuple[int, ...]]] = []
        self.memo: dict[tuple[str, tuple[int, ...]], int] = {}
        self.inv: dict[int, int] = {}

    def _emit(self, op: str, ins: tuple[int, ...]) -> int:
        key = (op, ins)
        if key in self.memo:
            return self.memo[key]
        out = self.next
        self.next += 1
        self.ops.append((op, out, ins))
        self.memo[key] = out
        if op == "not":
            self.inv[out] = ins[0]
            self.inv[ins[0]] = out
        return out

    def NOT(self, x: int) -> int:  # noqa: N802
        if x == ZERO:
            return ONE
        if x == ONE:
            return ZERO
        if x in self.inv:
            return self.inv[x]
        return self._emit("not", (x,))

    def _is_not(self, x: int, y: int) -> bool:
        return self.inv.get(x) == y

    def AND(self, x: int, y: int) -> int:  # noqa: N802
        if ZERO in (x, y) or self._is_not(x, y):
            return ZERO
        if x == ONE:
            return y
        if y == ONE or x == y:
            return x
        return self._emit("and", (min(x, y), max(x, y)))

    def OR(self, x: int, y: int) -> int:  # noqa: N802
        if ONE in (x, y) or self._is_not(x, y):
            return ONE
        if x == ZERO:
            return y
        if y == ZERO or x == y:
            return x
        return self._emit("or", (min(x, y), max(x, y)))

    def XOR(self, x: int, y: int) -> int:  # noqa: N802
        if x == ZERO:
            return y
        if y == ZERO:
            return x
        if x == ONE:
            return self.NOT(y)
        if y == ONE:
            return self.NOT(x)
        if x == y:
            return ZERO
        if self._is_not(x, y):
            return ONE
        return self._emit("xor", (min(x, y), max(x, y)))

    def MUX(self, a: int, b: int, s: int) -> int:  # noqa: N802
        """``s ? b : a``."""
        if s == ZERO or a == b:
            return a
        if s == ONE:
            return b
        if a == ZERO and b == ONE:
            return s
        if a == ONE and b == ZERO:
            return self.NOT(s)
        if a == ZERO:
            return self.AND(s, b)
        if b == ZERO:
            return self.AND(self.NOT(s), a)
        if a == ONE:
            return self.OR(self.NOT(s), b)
        if b == ONE:
            return self.OR(s, a)
        return self._emit("mux", (a, b, s))

    def gate(self, op: str, v: list[int]) -> int:
        if op == "buf":
            return v[0]
        if op == "not":
            return self.NOT(v[0])
        if op == "and":
            return self.AND(v[0], v[1])
        if op == "nand":
            return self.NOT(self.AND(v[0], v[1]))
        if op == "or":
            return self.OR(v[0], v[1])
        if op == "nor":
            return self.NOT(self.OR(v[0], v[1]))
        if op == "xor":
            return self.XOR(v[0], v[1])
        if op == "xnor":
            return self.NOT(self.XOR(v[0], v[1]))
        if op == "andnot":
            return self.AND(v[0], self.NOT(v[1]))
        if op == "ornot":
            return self.OR(v[0], self.NOT(v[1]))
        if op == "mux":
            return self.MUX(v[0], v[1], v[2])
        if op == "nmux":
            return self.NOT(self.MUX(v[0], v[1], v[2]))
        if op == "aoi3":
            return self.NOT(self.OR(self.AND(v[0], v[1]), v[2]))
        if op == "oai3":
            return self.NOT(self.AND(self.OR(v[0], v[1]), v[2]))
        if op == "aoi4":
            return self.NOT(self.OR(self.AND(v[0], v[1]), self.AND(v[2], v[3])))
        if op == "oai4":
            return self.NOT(self.AND(self.OR(v[0], v[1]), self.OR(v[2], v[3])))
        raise NetlistError(f"internal: unknown op {op}")  # pragma: no cover


def _flop_kind(cell_type: str) -> tuple[str, dict[str, str]] | None:
    """``("SDFFE", {"R": "N", "E": "P"})`` for a yosys flip-flop type, None otherwise; a
    flip-flop form the emulator does not model (set/reset pairs, async load) raises."""
    if not cell_type.startswith("$_") or "DFF" not in cell_type:
        return None
    parts = cell_type.strip("$_").split("_")
    kind, pol = parts[0], parts[1] if len(parts) > 1 else ""
    if kind not in FLOP_KINDS:
        raise NetlistError(f"flip-flop {cell_type}: this form (set/reset or async load) is "
                           "not modelled; a stateless pipelined cell needs plain, reset or "
                           "enable flip-flops only")
    ports: dict[str, str] = {}
    if kind == "DFF" and len(pol) == 3:
        ports["R"] = pol[1]
    elif kind == "DFFE" and len(pol) == 2:
        ports["E"] = pol[1]
    elif kind == "DFFE" and len(pol) == 4:
        ports.update(R=pol[1], E=pol[3])
    elif kind == "SDFF" and len(pol) == 3:
        ports["R"] = pol[1]
    elif kind in ("SDFFE", "SDFFCE") and len(pol) == 4:
        ports.update(R=pol[1], E=pol[3])
    elif not (kind == "DFF" and len(pol) == 1):
        raise NetlistError(f"flip-flop {cell_type}: unrecognised polarity field {pol!r}")
    return kind, ports


def _top_module(doc: dict[str, Any], top: str | None) -> tuple[str, dict[str, Any]]:
    mods = doc.get("modules") or {}
    if not mods:
        raise NetlistError("not a yosys JSON netlist (no 'modules')")
    if top is not None:
        if top not in mods:
            raise NetlistError(f"netlist has no module {top!r} (has {sorted(mods)})")
        return top, mods[top]
    tops = [n for n, m in mods.items() if int(str(m.get("attributes", {}).get("top", "0")), 2)]
    if len(tops) == 1:
        return tops[0], mods[tops[0]]
    if len(mods) == 1:
        return next(iter(mods.items()))
    raise NetlistError(f"several modules {sorted(mods)} and no single top: pass top=")


def from_yosys(doc: dict[str, Any] | str | Path, top: str | None = None,
               latency: int | None = None) -> Netlist:
    """Read a flattened yosys JSON netlist of generic gates into a :class:`Netlist`.

    The module has ports ``a``, ``b`` (inputs) and ``y`` (output), and for a pipelined
    cell ``clk``, ``rst_n``, ``in_valid`` (held at 0, 1, 1: streaming, out of reset) and
    ``out_valid`` (ignored). Flip-flops become wires when their reset is inactive and their
    enable active under those constants; anything else (a data-dependent enable, a loop
    through a register, outputs or gates that combine operands of different cycles) is
    state, and the netlist is refused. ``latency`` (the sidecar's) is checked against the
    registers on every path to ``y``.
    """
    if not isinstance(doc, dict):
        doc = json.loads(Path(doc).read_text())
    name, mod = _top_module(doc, top)
    ports = mod.get("ports") or {}
    for need, direction in (("a", "input"), ("b", "input"), ("y", "output")):
        if need not in ports or ports[need]["direction"] != direction:
            raise NetlistError(f"{name}: needs {direction} port {need!r} (the cell contract)")
    for pname, p in ports.items():
        if p["direction"] == "input" and pname not in ("a", "b", *CONTROL_INPUTS):
            raise NetlistError(f"{name}: input port {pname!r} is not part of the cell contract "
                               f"(a, b, {', '.join(CONTROL_INPUTS)})")
        if p["direction"] == "output" and pname not in ("y", *IGNORED_OUTPUTS):
            raise NetlistError(f"{name}: output port {pname!r} is not part of the cell contract")
        if p["direction"] == "inout":
            raise NetlistError(f"{name}: inout port {pname!r}")
    a_bits, b_bits = ports["a"]["bits"], ports["b"]["bits"]
    w_a, w_b = len(a_bits), len(b_bits)
    bld = _Builder(w_a + w_b)
    value: dict[Any, int] = {}  # yosys bit id -> signal
    depth: dict[int, int] = {}  # signal -> registers between the operands and it
    for i, bit in enumerate(a_bits):
        value[bit] = i
    for i, bit in enumerate(b_bits):
        value[bit] = w_a + i
    for pname, const in CONTROL_INPUTS.items():
        for bit in (ports.get(pname) or {}).get("bits", []):
            value[bit] = ONE if const else ZERO
    for i in range(w_a + w_b):
        depth[i] = 0

    drivers: dict[Any, tuple[str, dict[str, Any], str]] = {}
    seen_types: dict[str, int] = {}
    for cname, cell in (mod.get("cells") or {}).items():
        ctype = cell["type"]
        seen_types[ctype] = seen_types.get(ctype, 0) + 1
        conns = cell["connections"]
        if ctype in GATES:
            out_port = "Y"
        else:
            fk = _flop_kind(ctype)
            if fk is None:
                raise NetlistError(
                    f"{name}: cell {cname} of type {ctype} is not a generic gate; synthesize "
                    "the cell flattened to yosys's generic gates (synth -flatten; abc -g ...)")
            out_port = "Q"
        for k, bit in enumerate(conns[out_port]):
            if isinstance(bit, int):
                drivers[bit] = (cname, cell, out_port if len(conns[out_port]) == 1 else str(k))

    flops = 0

    def sig(bit: Any) -> int:
        if isinstance(bit, str):  # "0", "1", "x", "z": undriven or don't-care reads 0
            return ONE if bit == "1" else ZERO
        return value[bit]

    # Iterative depth-first resolution (no recursion limit on deep netlists).
    for start in [*ports["y"]["bits"]]:
        if isinstance(start, str) or start in value:
            continue
        stack: list[tuple[Any, bool]] = [(start, False)]
        on_path: set[Any] = set()
        while stack:
            bit, expanded = stack.pop()
            if bit in value:
                on_path.discard(bit)
                continue
            if bit not in drivers:
                raise NetlistError(f"{name}: net bit {bit} has no driver")
            cname, cell, _ = drivers[bit]
            ctype, conns = cell["type"], cell["connections"]
            in_ports = GATES[ctype][1] if ctype in GATES else (
                ("D", *(_flop_kind(ctype) or ("", {}))[1].keys()))
            in_bits = [conns[p][0] if ctype in GATES or p != "D" else
                       conns["D"][conns["Q"].index(bit)] for p in in_ports]
            if not expanded:
                if bit in on_path:
                    raise NetlistError(
                        f"{name}: feedback loop through {cname} ({ctype}): the cell holds "
                        "state; this emulator covers stateless cells only")
                on_path.add(bit)
                stack.append((bit, True))
                for ib in in_bits:
                    if not isinstance(ib, str) and ib not in value:
                        if ib in on_path:
                            raise NetlistError(
                                f"{name}: feedback loop through {cname} ({ctype}): the cell "
                                "holds state; this emulator covers stateless cells only")
                        stack.append((ib, False))
                continue
            on_path.discard(bit)
            v = [sig(ib) for ib in in_bits]
            if ctype in GATES:
                ds = {depth[s] for s in v if s >= 0}
                if len(ds) > 1:
                    raise NetlistError(
                        f"{name}: gate {cname} combines values {sorted(ds)} registers deep: "
                        "the output would mix operands of different cycles (state)")
                out = bld.gate(GATES[ctype][0], v)
                if out >= 0 and out not in depth:
                    depth[out] = ds.pop() if ds else 0
            else:
                kind, pol = _flop_kind(ctype)  # type: ignore[misc]
                d, rest = v[0], dict(zip(pol, v[1:], strict=True))
                if "R" in rest:
                    active = ONE if pol["R"] == "P" else ZERO
                    if rest["R"] not in (ZERO, ONE) or rest["R"] == active:
                        raise NetlistError(
                            f"{name}: flip-flop {cname} ({ctype}) is reset by something "
                            "other than rst_n held inactive: state")
                if "E" in rest:
                    active = ONE if pol["E"] == "P" else ZERO
                    if rest["E"] != active:
                        raise NetlistError(
                            f"{name}: flip-flop {cname} ({ctype}) has an enable that is not "
                            "constantly active while streaming (in_valid = 1): it holds state")
                flops += 1
                # a register on a constant is still the constant; otherwise one deeper
                out = _delayed(bld, d, depth) if d >= 0 else d
            value[bit] = out
    y = [sig(bit) for bit in ports["y"]["bits"]]
    dy = {depth[s] for s in y if s >= 0}
    if len(dy) > 1:
        raise NetlistError(f"{name}: output bits are {sorted(dy)} registers deep: not a "
                           "uniform pipeline")
    lat = dy.pop() if dy else (latency or 0)
    if latency is not None and lat != latency:
        raise NetlistError(f"{name}: {lat} registers from the operands to y, the sidecar "
                           f"states latency {latency}")
    nl = Netlist(name=name, w_a=w_a, w_b=w_b, ops=bld.ops, y=y, latency=lat,
                 source_cells=dict(sorted(seen_types.items())), flops=flops)
    return prune(nl)


def _delayed(bld: _Builder, d: int, depth: dict[int, int]) -> int:
    """The signal of a register on ``d``: a fresh node one register deeper (an identity
    op, never merged by structural hashing, so every node keeps one depth), resolved back
    to ``d`` by :func:`prune` once the depths have been checked."""
    out = bld.next
    bld.next += 1
    bld.ops.append(("or", out, (d, d)))  # identity, removed by prune()
    depth[out] = depth[d] + 1
    return out


def prune(nl: Netlist) -> Netlist:
    """Remove logic that does not reach ``y``, resolve identity ops (registers turned
    into wires) and renumber nodes densely in topological order."""
    alias: dict[int, int] = {}

    def res(x: int) -> int:
        while x in alias:
            x = alias[x]
        return x

    ops = []
    for op, out, ins in nl.ops:
        ins = tuple(res(i) for i in ins)
        if op == "or" and ins[0] == ins[1]:
            alias[out] = ins[0]
            continue
        ops.append((op, out, ins))
    y = [res(s) if s >= 0 else s for s in nl.y]
    need = {s for s in y if s >= 0}
    keep = []
    for op, out, ins in reversed(ops):
        if out in need:
            keep.append((op, out, ins))
            need.update(i for i in ins if i >= 0)
    keep.reverse()
    n_in = nl.w_a + nl.w_b
    remap = {i: i for i in range(n_in)}
    new_ops = []
    for op, out, ins in keep:
        remap[out] = n_in + len(new_ops)
        new_ops.append((op, remap[out], tuple(remap[i] if i >= 0 else i for i in ins)))
    new_y = [remap[s] if s >= 0 else s for s in y]
    return Netlist(name=nl.name, w_a=nl.w_a, w_b=nl.w_b, ops=new_ops, y=new_y,
                   latency=nl.latency, source_cells=nl.source_cells, flops=nl.flops)


# ── word evaluation (NumPy or torch) ────────────────────────────────────────────────────


def eval_words(nl: Netlist, a_planes: Sequence[Any], b_planes: Sequence[Any], zero: Any,
               ones: Any, *, free: bool = False) -> list[Any]:
    """Evaluate the gate list on words: ``a_planes[i]`` holds bit ``i`` of ``a`` for every
    lane. Works for NumPy and torch integer arrays alike (``&``, ``|``, ``^``, ``~``).
    ``zero``/``ones`` are the constant words. ``free`` drops each intermediate after its
    last use (large torch blocks). Returns one word array per output bit."""
    n_in = nl.w_a + nl.w_b
    vals: list[Any] = [*a_planes, *b_planes] + [None] * len(nl.ops)
    last: dict[int, int] = {}
    if free:
        for k, (_, _, ins) in enumerate(nl.ops):
            for i in ins:
                last[i] = k
        for s in nl.y:
            if s >= 0:
                last[s] = len(nl.ops)

    def v(i: int) -> Any:
        return zero if i == ZERO else ones if i == ONE else vals[i]

    for k, (op, out, ins) in enumerate(nl.ops):
        if op == "not":
            r = ~v(ins[0])
        elif op == "and":
            r = v(ins[0]) & v(ins[1])
        elif op == "or":
            r = v(ins[0]) | v(ins[1])
        elif op == "xor":
            r = v(ins[0]) ^ v(ins[1])
        else:  # mux: s ? b : a
            a, b, s = v(ins[0]), v(ins[1]), v(ins[2])
            r = a ^ ((a ^ b) & s)
        vals[out] = r
        if free:
            for i in ins:
                if i >= n_in and last.get(i) == k:
                    vals[i] = None
    return [v(s) for s in nl.y]


def to_signed(u: np.ndarray, bits: int, signed: bool) -> np.ndarray:
    u = np.asarray(u, dtype=np.int64) & ((1 << bits) - 1)
    return u - ((u >> (bits - 1)) << bits) if signed else u


def pack_numpy(v: np.ndarray, bits: int) -> list[np.ndarray]:
    """Bit planes of ``v`` (int64, any length): plane ``i`` word ``k`` bit ``l`` = bit
    ``i`` of ``v[64 k + l]`` (two's complement pattern), zero padded."""
    v = np.asarray(v, dtype=np.int64).ravel()
    n = -(-v.size // 64) * 64
    u = np.zeros(n, dtype=np.uint64)
    u[: v.size] = (v & ((1 << bits) - 1)).astype(np.uint64)
    lanes = np.arange(64, dtype=np.uint64)
    u = u.reshape(-1, 64)
    return [np.bitwise_or.reduce(((u >> np.uint64(i)) & np.uint64(1)) << lanes, axis=1)
            for i in range(bits)]


def unpack_numpy(planes: Sequence[np.ndarray], n: int, signed: bool) -> np.ndarray:
    lanes = np.arange(64, dtype=np.uint64)
    out = np.zeros(len(planes[0]) * 64, dtype=np.int64)
    for k, w in enumerate(planes):
        w = np.broadcast_to(np.asarray(w, dtype=np.uint64), (len(planes[0]),))
        bits = ((w[:, None] >> lanes[None, :]) & np.uint64(1)).astype(np.int64).ravel()
        out |= bits << k
    return to_signed(out[:n], len(planes), signed)


def eval_vectors_numpy(nl: Netlist, a: np.ndarray, b: np.ndarray, signed: bool) -> np.ndarray:
    """``y`` for every pair ``(a[i], b[i])`` (operand values, int64), bit-sliced 64 pairs
    per ``uint64`` word: the NumPy reference evaluation of the netlist."""
    a = np.asarray(a, dtype=np.int64).ravel()
    b = np.asarray(b, dtype=np.int64).ravel()
    if a.shape != b.shape:
        raise ValueError("a and b differ in length")
    if a.size == 0:
        return np.zeros(0, dtype=np.int64)
    pa, pb = pack_numpy(a, nl.w_a), pack_numpy(b, nl.w_b)
    zero = np.zeros_like(pa[0])
    ys = eval_words(nl, pa, pb, zero, ~zero)
    return unpack_numpy(ys, a.size, signed)


def cell_at_zero(nl: Netlist, signed: bool) -> int:
    """``cell(0, 0)``: what one zero-padded product lane contributes."""
    return int(eval_vectors_numpy(nl, np.zeros(1, np.int64), np.zeros(1, np.int64), signed)[0])


# ── torch fallback ──────────────────────────────────────────────────────────────────────


def _torch() -> Any:
    import torch

    return torch


_POPC: dict[Any, Any] = {}


def popcount64_torch(w: Any) -> Any:
    """Per-element popcount of an int64 tensor (byte lookup; torch has no popcount)."""
    torch = _torch()
    dev = w.device
    if dev not in _POPC:
        _POPC[dev] = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int64,
                                  device=dev)
    by = w.contiguous().view(torch.uint8).view(*w.shape, 8)
    return _POPC[dev][by.long()].sum(-1)


def planes_torch(t: Any, bits: int) -> Any:
    """``(R, K) -> (R, ceil(K/64), bits)`` int64 bit planes along the last dimension: bit
    ``l`` of word ``c`` of plane ``i`` = bit ``i`` of ``t[r, 64 c + l]``, zero padded."""
    torch = _torch()
    r, k = t.shape
    kw = -(-k // 64)
    out = torch.empty(r, kw, bits, dtype=torch.int64, device=t.device)
    lanes = torch.arange(64, device=t.device, dtype=torch.int64).view(1, 1, 64)
    step = max(1, (64 * 2**20) // max(1, kw * 64 * 8))  # rows per block: about 64 MB
    for lo in range(0, r, step):
        hi = min(r, lo + step)
        u = torch.zeros(hi - lo, kw * 64, dtype=torch.int64, device=t.device)
        u[:, :k] = t[lo:hi].to(torch.int64)
        u = u.view(hi - lo, kw, 64)
        for i in range(bits):
            # distinct bits: the int64 sum is their OR (bit 63 wraps to the sign)
            out[lo:hi, :, i] = (((u >> i) & 1) << lanes).sum(-1)
    return out


def eval_vectors_torch(nl: Netlist, a: Any, b: Any, signed: bool) -> Any:
    """Per-pair ``y`` (int64 tensor) through the torch word evaluator: the fallback's
    product path, checked against :func:`eval_vectors_numpy`."""
    torch = _torch()
    a = a.reshape(1, -1)
    b = b.reshape(1, -1)
    n = a.shape[1]
    pa, pb = planes_torch(a, nl.w_a)[0], planes_torch(b, nl.w_b)[0]  # (kw, bits)
    zero = torch.zeros_like(pa[:, 0])
    ys = eval_words(nl, [pa[:, i] for i in range(nl.w_a)], [pb[:, i] for i in range(nl.w_b)],
                    zero, ~zero)
    lanes = torch.arange(64, device=a.device, dtype=torch.int64)
    out = torch.zeros(n, dtype=torch.int64, device=a.device)
    for k, w in enumerate(ys):
        w = w.expand_as(zero)
        bits = ((w[:, None] >> lanes[None, :]) & 1).reshape(-1)[:n]
        out |= bits << k
    w_y = nl.w_y
    out &= (1 << w_y) - 1 if w_y < 63 else -1
    if signed:
        out = out - ((out >> (w_y - 1)) << w_y)
    return out


def bitslice_matmul_torch(q: Any, w_planes: Any, nl: Netlist, signed: bool, y00: int,
                          n_in: int, budget_bytes: int = 256 * 2**20) -> Any:
    """``out[m, o] = sum_j cell(q[m, j], w[o, j])`` exactly (int64), bit-sliced 64 j per
    word: per output bit, ``popcount`` over the words, weighted ``±2**k``. ``w_planes``
    is :func:`planes_torch` of the weights. Pure torch: no compiler, slow."""
    torch = _torch()
    xp = planes_torch(q, nl.w_a)  # (M, KW, wa)
    m, kw, _ = xp.shape
    o = w_planes.shape[0]
    pad = kw * 64 - n_in
    live = max(8, _max_live(nl))
    rows = max(1, budget_bytes // max(1, o * kw * 8 * live))
    out = torch.empty(m, o, dtype=torch.int64, device=q.device)
    for lo in range(0, m, rows):
        hi = min(m, lo + rows)
        A = [xp[lo:hi, None, :, i].expand(hi - lo, o, kw) for i in range(nl.w_a)]
        B = [w_planes[None, :, :, i].expand(hi - lo, o, kw) for i in range(nl.w_b)]
        zero = torch.zeros(hi - lo, o, kw, dtype=torch.int64, device=q.device)
        ys = eval_words(nl, A, B, zero, ~zero, free=True)
        acc = torch.zeros(hi - lo, o, dtype=torch.int64, device=q.device)
        top = nl.w_y - 1
        for k, yk in enumerate(ys):
            cnt = popcount64_torch(yk.expand_as(zero)).sum(-1)
            acc += (-cnt if (signed and k == top) else cnt) << k
        out[lo:hi] = acc
    if pad and y00:
        out -= pad * y00
    return out


def _max_live(nl: Netlist) -> int:
    """Largest number of simultaneously live intermediate words in the gate order."""
    n_in = nl.w_a + nl.w_b
    last: dict[int, int] = {}
    for k, (_, _, ins) in enumerate(nl.ops):
        for i in ins:
            last[i] = k
    for s in nl.y:
        if s >= 0:
            last[s] = len(nl.ops)
    live = best = 0
    ends: dict[int, int] = {}
    for k, (_, out, _) in enumerate(nl.ops):
        live += 1
        ends[last.get(out, k)] = ends.get(last.get(out, k), 0) + 1
        best = max(best, live)
        live -= ends.pop(k, 0)
    del n_in
    return best


# ── exact product plus correction ───────────────────────────────────────────────────────


@dataclass
class Correction:
    """``cell(a, b) == a*b + table[key_a(a), key_b(b)]`` with ``key_x`` the operand's
    two's complement bits ``a_bits`` / ``b_bits`` packed LSB first."""

    a_bits: tuple[int, ...]
    b_bits: tuple[int, ...]
    table: np.ndarray  # (2**len(a_bits), 2**len(b_bits)) int64
    vectors: int
    exhaustive: bool

    def keys(self, v: Any, bits: tuple[int, ...]) -> Any:
        out = v * 0
        for k, i in enumerate(bits):
            out = out | (((v >> i) & 1) << k)
        return out

    def apply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.int64)
        b = np.asarray(b, dtype=np.int64)
        return a * b + self.table[self.keys(a, self.a_bits), self.keys(b, self.b_bits)]

    def describe(self) -> dict[str, Any]:
        return {"a_bits": list(self.a_bits), "b_bits": list(self.b_bits),
                "table_entries": int(self.table.size),
                "nonzero_entries": int(np.count_nonzero(self.table)),
                "max_abs_correction": int(np.abs(self.table).max()) if self.table.size else 0,
                "vectors": self.vectors, "exhaustive": self.exhaustive}


def operand_range(bits: int, signed: bool) -> tuple[int, int]:
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)


def corner_values(bits: int, signed: bool) -> np.ndarray:
    """0, ±1, the extremes, every power of two and its neighbours, alternating patterns:
    the operand values every sampled check includes."""
    lo, hi = operand_range(bits, signed)
    vals = {0, 1, hi, lo, hi - 1, lo + 1}
    if signed:
        vals |= {-1, -2}
    for i in range(bits):
        for v in (1 << i, (1 << i) - 1, (1 << i) + 1):
            vals |= {v, -v} if signed else {v}
    m = (1 << bits) - 1
    for pat in (0x5555555555555555 & m, 0xAAAAAAAAAAAAAAAA & m):
        vals.add(int(to_signed(np.array([pat]), bits, signed)[0]))
    return np.array(sorted(v for v in vals if lo <= v <= hi), dtype=np.int64)


def check_vectors(w_a: int, w_b: int, signed: bool, samples: int = CHECK_SAMPLES,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray, bool]:
    """The operand pairs of a check: every pair when ``w_a + w_b <= 20``, else every pair
    of corner values plus ``samples`` uniform random pairs. Returns ``(a, b, exhaustive)``."""
    lo_a, hi_a = operand_range(w_a, signed)
    lo_b, hi_b = operand_range(w_b, signed)
    if w_a + w_b <= EXHAUSTIVE_MAX_BITS:
        a = np.arange(lo_a, hi_a + 1, dtype=np.int64)
        b = np.arange(lo_b, hi_b + 1, dtype=np.int64)
        return np.repeat(a, b.size), np.tile(b, a.size), True
    ca, cb = corner_values(w_a, signed), corner_values(w_b, signed)
    rng = np.random.default_rng(seed)
    a = np.concatenate([np.repeat(ca, cb.size), rng.integers(lo_a, hi_a + 1, samples)])
    b = np.concatenate([np.tile(cb, ca.size), rng.integers(lo_b, hi_b + 1, samples)])
    return a.astype(np.int64), b.astype(np.int64), False


def find_correction(nl: Netlist, signed: bool, *, max_bits: int = CORRECTION_MAX_BITS,
                    samples: int = CHECK_SAMPLES, seed: int = 0
                    ) -> tuple[Correction | None, str]:
    """Try to prove ``cell(a, b) == a*b + E[bits of a, bits of b]`` with ``E`` over at most
    ``max_bits`` operand bits. Which bits ``E`` depends on is found by flipping each operand
    bit on the check vectors; the form is then checked on every pair (operands of at most
    20 bits) or on corner plus ``samples`` random pairs (recorded as not exhaustive).
    Returns ``(Correction, how)`` or ``(None, why not)``."""
    a, b, exhaustive = check_vectors(nl.w_a, nl.w_b, signed, samples, seed)
    if not exhaustive:  # dependence probing on a smaller set is enough to reject early
        a, b = a[: 4096 + 1024], b[: 4096 + 1024]
    y = eval_vectors_numpy(nl, a, b, signed)
    e = y - a * b

    def flip(v: np.ndarray, i: int, bits: int) -> np.ndarray:
        return to_signed((v & ((1 << bits) - 1)) ^ (1 << i), bits, signed)

    a_dep, b_dep = [], []
    for i in range(nl.w_a):
        a2 = flip(a, i, nl.w_a)
        if np.any(eval_vectors_numpy(nl, a2, b, signed) - a2 * b != e):
            a_dep.append(i)
    for i in range(nl.w_b):
        b2 = flip(b, i, nl.w_b)
        if np.any(eval_vectors_numpy(nl, a, b2, signed) - a * b2 != e):
            b_dep.append(i)
    n = len(a_dep) + len(b_dep)
    if n > max_bits:
        return None, (f"the error y - a*b depends on {n} operand bits ({len(a_dep)} of a, "
                      f"{len(b_dep)} of b), more than the {max_bits} a correction table "
                      "may cover")
    ka = np.arange(1 << len(a_dep), dtype=np.int64)
    kb = np.arange(1 << len(b_dep), dtype=np.int64)

    def compose(keys: np.ndarray, bits: list[int], w: int) -> np.ndarray:
        v = np.zeros_like(keys)
        for k, i in enumerate(bits):
            v |= ((keys >> k) & 1) << i
        return to_signed(v, w, signed)

    ga, gb = compose(np.repeat(ka, kb.size), a_dep, nl.w_a), compose(np.tile(kb, ka.size),
                                                                     b_dep, nl.w_b)
    table = (eval_vectors_numpy(nl, ga, gb, signed) - ga * gb).reshape(ka.size, kb.size)
    corr = Correction(tuple(a_dep), tuple(b_dep), table, 0, exhaustive)
    a, b, exhaustive = check_vectors(nl.w_a, nl.w_b, signed, samples, seed + 1)
    y = eval_vectors_numpy(nl, a, b, signed)
    if not np.array_equal(corr.apply(a, b), y):
        return None, ("the error y - a*b is not a function of the bits it was found to depend "
                      "on (it depends on their combination with others)")
    corr.vectors, corr.exhaustive = int(a.size), exhaustive
    return corr, (f"y = a*b + E over {n} bits (a{list(a_dep)}, b{list(b_dep)}), checked on "
                  f"{a.size} pairs ({'every pair' if exhaustive else 'corners + random'})")


def choose_mode(nl: Netlist, signed: bool, *, small: bool, requested: str = "auto"
                ) -> tuple[str, Correction | None, str]:
    """The evaluation mode of a netlist cell: ``table`` (both operands of at most 8 bits),
    ``correction`` (proved form), else ``bitslice``; ``requested`` overrides (a
    ``correction`` that cannot be proved is refused)."""
    if requested in ("table", "gather", "direct"):
        return requested, None, "requested"
    if requested == "auto" and small:
        return "table", None, "both operands of at most 8 bits"
    if requested == "bitslice":
        return "bitslice", None, "requested"
    corr, how = find_correction(nl, signed)
    if requested == "correction" and corr is None:
        raise NetlistError(f"--cell-mode correction: {how}")
    if corr is not None:
        return "correction", corr, how
    return "bitslice", None, how


# ── the manifest ────────────────────────────────────────────────────────────────────────

_MANIFEST_KEYS = {"format", "cell", "twin", "params", "widths", "signed", "latency",
                  "accumulate", "netlist", "netlist_sha256", "top", "tools", "source",
                  "equivalence", "gates"}


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class EmuCell:
    """A cell's netlist emulation, as its manifest describes it (:func:`load_manifest`)."""

    path: Path
    raw: dict[str, Any]
    netlist: Netlist
    signed: bool
    twin: str
    params: dict[str, Any]
    netlist_sha256: str
    equivalence: dict[str, Any]

    @property
    def label(self) -> str:
        from .fixed_point import cell_label

        return cell_label(self.twin, self.params)

    @property
    def record(self) -> str | None:
        return self.equivalence.get("record")

    def describe(self) -> dict[str, Any]:
        return {"manifest": str(self.path), "netlist_sha256": self.netlist_sha256,
                "gates": self.netlist.gates, "gate_list_sha256": self.netlist.digest(),
                "equivalence_record": self.record,
                "equivalence_vectors": self.equivalence.get("vectors"),
                "equivalence_exhaustive": self.equivalence.get("exhaustive")}


def load_manifest(path: str | Path) -> EmuCell:
    """Read a ``<cell>.emu.json`` manifest and the netlist it names (path relative to the
    manifest), checking the netlist's sha256 and the declared accumulation."""
    path = Path(path).resolve()
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise NetlistError(f"netlist manifest {path}: {e}") from None
    where = f"netlist manifest {path}"
    if raw.get("format") != MANIFEST_FORMAT:
        raise NetlistError(f"{where}: format {raw.get('format')!r} (this tool reads 1)")
    unknown = set(raw) - _MANIFEST_KEYS
    if unknown:
        raise NetlistError(f"{where}: unknown keys {sorted(unknown)}")
    for need in ("cell", "twin", "widths", "signed", "latency", "netlist", "netlist_sha256"):
        if need not in raw:
            raise NetlistError(f"{where}: missing {need!r}")
    acc = raw.get("accumulate", "exact")
    check_accumulate(acc, where)
    npath = (path.parent / raw["netlist"]).resolve()
    if not npath.is_file():
        raise NetlistError(f"{where}: netlist {npath} not found")
    digest = file_sha256(npath)
    if digest != raw["netlist_sha256"]:
        raise NetlistError(f"{where}: netlist {npath} changed since the manifest was written "
                           f"(sha256 {digest[:12]} != {str(raw['netlist_sha256'])[:12]}); "
                           "regenerate and re-check it")
    nl = from_yosys(npath, raw.get("top"), int(raw["latency"]))
    w = raw["widths"]
    if (nl.w_a, nl.w_b, nl.w_y) != (int(w["a"]), int(w["b"]), int(w["y"])):
        raise NetlistError(f"{where}: netlist widths a{nl.w_a} b{nl.w_b} y{nl.w_y} differ "
                           f"from the manifest's {w}")
    return EmuCell(path=path, raw=raw, netlist=nl, signed=bool(raw["signed"]),
                   twin=str(raw["twin"]), params=dict(raw.get("params") or {}),
                   netlist_sha256=digest, equivalence=dict(raw.get("equivalence") or {}))


def check_accumulate(acc: Any, where: str) -> None:
    if acc in ACCUMULATE:
        return
    why = REFUSED_ACCUMULATE.get(str(acc))
    raise NetlistError(
        f"{where}: accumulate {acc!r} is not supported by netlist emulation (version 1 "
        f"supports {', '.join(ACCUMULATE)})" + (f": {why}" if why else ""))


def require_equivalence(emu: EmuCell) -> None:
    """Refuse a model-scale run without a passing equivalence check of this netlist."""
    eq = emu.equivalence
    if not eq:
        raise NetlistError(f"{emu.path}: no equivalence check recorded; run the check "
                           "(asp replay emu, or tmi emu check) before any model-scale run")
    if eq.get("netlist_sha256") not in (None, emu.netlist_sha256):
        raise NetlistError(f"{emu.path}: the equivalence check was of another netlist")
    if eq.get("ok") is not True:
        raise NetlistError(
            f"{emu.path}: the equivalence check failed (record {eq.get('record')}: "
            f"{eq.get('summary', 'mismatches')}); the generated evaluation does not match "
            "the RTL and the twin, so no model-scale run")


__all__ = [
    "Correction",
    "EmuCell",
    "Netlist",
    "NetlistError",
    "bitslice_matmul_torch",
    "cell_at_zero",
    "check_accumulate",
    "check_vectors",
    "choose_mode",
    "eval_vectors_numpy",
    "eval_vectors_torch",
    "find_correction",
    "from_yosys",
    "load_manifest",
    "planes_torch",
    "prune",
    "require_equivalence",
]
