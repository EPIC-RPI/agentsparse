"""The gate view: yosys's generic gates for one module (``logic.py``'s ``gate`` netlist),
bounded to what a reader can follow.

A **cone** is the set of gates that compute a signal. Two cones are measured:

- the *local* cone of a named net stops at every other named net of the module and at
  its sources (inputs, register outputs, memory read data, child outputs): the gates that
  compute this signal from the signals the source names around it. It is the one drawn.
- the *full* cone stops only at the sources: its gate count and depth say how much logic
  sits behind the signal.

Gate counts are by yosys type after ``techmap; opt_expr; opt_clean``; depth is the number
of gates on the longest path (inverters included). In a drawing an inverter that feeds only
gates is drawn as a bubble on the inputs it feeds, and one that only follows an AND, OR or
XOR turns that gate into NAND, NOR or XNOR; the counts are not changed by that.

The **column profile** of a word (``profile``) gives, for every bit, the full cone's size,
depth and gate types, the source bits it depends on, and how many of its gates each
operator of the operator view contributes (each gate keeps the ``src`` of the operator
yosys mapped it from).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import layout, logic, svg, symbols
from .diagram import DEdge, Diagram, Node, Row

GATE_DRAW = 160  # gates in one drawn cone
GATE_WHOLE = 160  # a module this small is also drawn whole
ANALYSE_BYTES = 150_000  # gate drawings per module
SHORT = {"$_AND_": "AND", "$_OR_": "OR", "$_XOR_": "XOR", "$_XNOR_": "XNOR", "$_NAND_": "NAND",
         "$_NOR_": "NOR", "$_NOT_": "NOT", "$_MUX_": "MUX", "$_NMUX_": "NMUX", "$_BUF_": "BUF",
         "$_ANDNOT_": "ANDNOT", "$_ORNOT_": "ORNOT"}


@dataclass
class Cone:
    net: str
    width: int
    gates: int = 0  # local cone
    depth: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  # named nets it starts from
    full_gates: int = 0
    full_depth: int = 0
    svg: str = ""
    note: str = ""  # why it is not drawn


@dataclass
class GateView:
    module: str
    total: int = 0  # gates (combinational) of the module
    counts: dict[str, int] = field(default_factory=dict)
    flops: int = 0
    abc_total: int = 0
    abc_counts: dict[str, int] = field(default_factory=dict)
    abc_depth: int = 0
    cones: dict[str, Cone] = field(default_factory=dict)  # named net -> cone
    whole_svg: str = ""
    note: str = ""


class Gates:
    """Cone queries on one module's gate netlist."""

    def __init__(self, mod: logic.Module) -> None:
        self.mod = mod
        self.gate_of: dict[int, int] = {}  # bit -> combinational gate driving it
        for c in mod.cells:
            if c.kind == "comb":
                for bits in c.outs.values():
                    for b in bits:
                        if isinstance(b, int):
                            self.gate_of[b] = c.id
        self.source_bits: set[int] = set()
        for s in logic.sources(mod):
            self.source_bits.update(b for b in s.bits if isinstance(b, int))
        self.order = [c.id for c in logic.topo(mod)]
        self.named_bits: dict[int, set[str]] = {}
        for nm, bits in mod.names.items():
            for b in bits:
                if isinstance(b, int):
                    self.named_bits.setdefault(b, set()).add(nm)

    def cone(self, bits: list[Any], *, stop_named: set[str] | None = None
             ) -> tuple[list[int], set[int]]:
        """(gates, input bits) behind ``bits``. With ``stop_named``, the walk also stops at
        bits of any named net outside that set."""
        seen: set[int] = set()
        inputs: set[int] = set()
        stack = [b for b in bits if isinstance(b, int)]
        visited: set[int] = set()
        targets = set(stack)
        while stack:
            b = stack.pop()
            if b in visited:
                continue
            visited.add(b)
            stop = b in self.source_bits
            if not stop and stop_named is not None and b not in targets:
                names = self.named_bits.get(b, set())
                stop = bool(names - stop_named)
            g = self.gate_of.get(b)
            if stop or g is None:
                inputs.add(b)
                continue
            if g in seen:
                continue
            seen.add(g)
            for ins in self.mod.cells[g].ins.values():
                stack.extend(x for x in ins if isinstance(x, int))
        return sorted(seen), inputs

    def depth(self, gates: list[int]) -> dict[int, int]:
        """Gate id -> gates on the longest path ending at it, within ``gates``."""
        gs = set(gates)
        memo: dict[int, int] = {}
        for g in (x for x in self.order if x in gs):
            d = 0
            for ins in self.mod.cells[g].ins.values():
                for x in ins:
                    if isinstance(x, int):
                        h = self.gate_of.get(x)
                        if h in gs:
                            d = max(d, memo.get(h, 0))
            memo[g] = d + 1
        return memo


def _counts(mod: logic.Module, gates: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for g in gates:
        t = SHORT.get(mod.cells[g].type, mod.cells[g].type.lstrip("$"))
        out[t] = out.get(t, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def counts_text(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {t}" for t, n in counts.items())


def analyse(gate_mod: logic.Module, abc_mod: logic.Module | None, nets: list[str],
            module_name: str, *, budget: int = 160_000, line_href: str = "") -> GateView:
    """Cones of ``nets`` (drawn while each is small and the byte budget lasts), the
    module's gate counts, and its whole drawing when it is small."""
    gv = GateView(module_name)
    comb = [c for c in gate_mod.cells if c.kind == "comb"]
    gv.total = len(comb)
    gv.counts = _counts(gate_mod, [c.id for c in comb])
    gv.flops = sum(1 for c in gate_mod.cells if c.kind in ("ff", "latch"))
    if abc_mod is not None:
        ac = [c for c in abc_mod.cells if c.kind == "comb"]
        gv.abc_total = len(ac)
        gv.abc_counts = _counts(abc_mod, [c.id for c in ac])
        ga = Gates(abc_mod)
        dep = ga.depth([c.id for c in ac])
        gv.abc_depth = max(dep.values(), default=0)
    g = Gates(gate_mod)
    namer = logic.Namer(gate_mod)
    spent = 0
    for nm in nets:
        bits = gate_mod.names.get(nm)
        if not bits or not any(isinstance(b, int) for b in bits):
            continue
        if all(isinstance(b, int) and b in g.source_bits for b in bits):
            continue  # an input or a register output: nothing computes it here
        gates, ins = g.cone(bits, stop_named={nm})
        full, _ = g.cone(bits)
        dep = g.depth(gates)
        fdep = g.depth(full)
        cone = Cone(nm, len(bits), len(gates), max(dep.values(), default=0),
                    _counts(gate_mod, gates), sorted({w[0] for b in ins if b not in set(bits)
                                                      and (w := namer.where([b]))}),
                    len(full), max(fdep.values(), default=0))
        if not gates:
            cone.note = "no gates: a wire or a constant here"
        elif len(gates) > GATE_DRAW:
            cone.note = (f"{len(gates)} gates: above the drawing's limit of {GATE_DRAW}; "
                         "the counts stand for it")
        elif spent + 700 * len(gates) > budget:
            cone.note = (f"not drawn: this module's budget for gate drawings ({budget // 1024}"
                         " KiB) is spent")
        else:
            cone.svg = draw(g, gates, ins, {nm: bits}, title=f"gates computing {nm}",
                            line_href=line_href)
            spent += len(cone.svg)
        gv.cones[nm] = cone
    if 0 < gv.total <= GATE_WHOLE and spent + 700 * gv.total < budget:
        outs = {p.name: p.bits for p in gate_mod.ports if p.direction == "output"}
        allbits = [b for bits in outs.values() for b in bits]
        gates, ins = g.cone(allbits)
        extra = [c.id for c in comb if c.id not in set(gates)]
        gv.whole_svg = draw(g, sorted(set(gates) | set(extra)), ins, outs,
                            title=f"all gates of {module_name}", line_href=line_href)
    return gv


# ── drawing a cone ──────────────────────────────────────────────────────────────────────


def draw(g: Gates, gates: list[int], inputs: set[int], targets: dict[str, list[Any]], *,
         title: str, line_href: str = "") -> str:
    mod = g.mod
    namer = logic.Namer(mod)
    gs = set(gates)
    # inverters: absorbed into the gate they follow, or drawn as input bubbles
    alias: dict[int, tuple[int, bool]] = {}  # bit -> (bit it inverts, True)
    merged_out: dict[int, int] = {}  # gate -> its absorbed output inverter
    drop: set[int] = set()
    target_bits = {b for bits in targets.values() for b in bits if isinstance(b, int)}
    readers: dict[int, list[tuple[int, str]]] = {}
    for gid in gates:
        for pin, ins in mod.cells[gid].ins.items():
            for x in ins:
                if isinstance(x, int):
                    readers.setdefault(x, []).append((gid, pin))
    for gid in gates:
        c = mod.cells[gid]
        if c.type != "$_NOT_":
            continue
        a, y = c.ins["A"][0], c.y[0]
        h = g.gate_of.get(a) if isinstance(a, int) else None
        if h in gs and mod.cells[h].type in ("$_AND_", "$_OR_", "$_XOR_") and \
                len(readers.get(a, [])) == 1 and a not in target_bits and h not in merged_out:
            merged_out[h] = gid
            drop.add(gid)
            continue
        if y not in target_bits and readers.get(y) and all(
                mod.cells[r].type in symbols.GATE for r, _ in readers[y]):
            alias[y] = (a, True)
            drop.add(gid)
    nodes: dict[str, Node] = {}
    edges: list[DEdge] = []
    # input buses: one node per named net (rows: its bits), others per bit
    in_rows: dict[str, list[tuple[int, str]]] = {}
    pin_of: dict[int, tuple[str, str]] = {}
    for b in sorted(inputs):
        if b in target_bits:
            continue
        hit = namer.where([b])
        nm, i = (hit[0], hit[1]) if hit else (f"n{b}", 0)
        in_rows.setdefault(nm, []).append((b, str(i)))
    for nm, rows in sorted(in_rows.items()):
        nid = f"in:{nm}"
        n = Node(id=nid, kind="op", title=nm, shape="reg" if False else "box",
                 glyph=nm if len(rows) == 1 and rows[0][1] == "0" else nm,
                 tooltip=f"{nm}: bits used by this cone")
        n.shape = "bus"
        n.rows = [Row(f"b{bit}", idx, "r") for bit, idx in sorted(rows, key=lambda r: -int(
            r[1]) if r[1].isdigit() else 0)]
        _size_bus(n)
        nodes[nid] = n
        for bit, _ in rows:
            pin_of[bit] = (nid, f"b{bit}")
    for gid in gates:
        if gid in drop:
            continue
        c = mod.cells[gid]
        t = c.type
        if gid in merged_out:
            t = {"$_AND_": "$_NAND_", "$_OR_": "$_NOR_", "$_XOR_": "$_XNOR_"}[t]
        shape, glyph = symbols.shape_of(t)
        pins = [p for p in ("A", "B", "S") if p in c.ins]
        n = Node(id=f"g:{gid}", kind="op", title=SHORT.get(t, t), shape=shape, glyph="",
                 tooltip=f"{SHORT.get(t, t)}" + (f", from line {c.line}" if c.line else ""),
                 href=(f"{line_href}{c.line}" if line_href and c.line else ""))
        n.rows = [Row(p, {"A": "0", "B": "1", "S": "s"}[p] if shape == "mux" else "", "l")
                  for p in pins] + [Row("Y", "", "r")]
        for r in n.rows:
            if r.side == "l":
                x = c.ins[r.port][0]
                if isinstance(x, int) and x in alias:
                    r.note = "inv"
        symbols.size(n)
        nodes[n.id] = n
        out_bit = c.y[0]
        if gid in merged_out:
            out_bit = mod.cells[merged_out[gid]].y[0]
        pin_of[out_bit] = (n.id, "Y")
    out_nodes = {}
    for nm, bits in targets.items():
        nid = f"out:{nm}"
        n = Node(id=nid, kind="op", title=nm, shape="bus", tooltip=f"{nm}")
        n.rows = [Row(f"b{i}", str(i), "l") for i in range(len(bits) - 1, -1, -1)
                  if isinstance(bits[i], int)]
        _size_bus(n, right=False)
        nodes[nid] = n
        out_nodes[nm] = nid
    k = 0

    def src_of(x: Any) -> tuple[str, str] | None:
        if not isinstance(x, int):
            return None
        if x in alias:
            x = alias[x][0]
        return pin_of.get(x)

    for gid in gates:
        if gid in drop:
            continue
        c = mod.cells[gid]
        for p in ("A", "B", "S"):
            if p not in c.ins:
                continue
            s = src_of(c.ins[p][0])
            if s is None:
                nodes[f"g:{gid}"].row(p).note = f"= {c.ins[p][0]}" if not isinstance(
                    c.ins[p][0], int) else nodes[f"g:{gid}"].row(p).note
                continue
            edges.append(DEdge(f"e{k}", s, (f"g:{gid}", p), 1, "wire"))
            k += 1
    for nm, bits in targets.items():
        for i, x in enumerate(bits):
            s = src_of(x)
            if s is not None:
                edges.append(DEdge(f"e{k}", s, (out_nodes[nm], f"b{i}"), 1, "wire"))
                k += 1
    for n in nodes.values():
        if n.shape not in ("bus",):
            symbols.size(n)
    dg = Diagram(title, list(nodes.values()), edges, "", [], [])
    pl = layout.place(dg)
    return svg.render(dg, pl, title=title, cls="blk logic gates", lean=True)


def _size_bus(n: Node, right: bool = True) -> None:
    """A bus breakout: the net's name and one pin per bit (index labels)."""
    from .diagram import CHAR, CHAR_SMALL

    rows = [r for r in n.rows]
    w = max(40.0, CHAR * len(n.title) + 14, CHAR_SMALL * 3 + 22)
    top = 18.0
    for k, r in enumerate(rows):
        r.y = top + symbols.PIN * k + symbols.PIN / 2 - 2
    n.w = float(round(w))
    n.h = float(round(top + symbols.PIN * max(1, len(rows)) + 2))
    n.body = (0.0, 0.0, n.w, n.h)


# ── the column profile ──────────────────────────────────────────────────────────────────


def profile(gate_mod: logic.Module, net: str, op_of_src: dict[str, str]) -> dict[str, Any]:
    """Per bit of ``net`` (LSB first): full-cone gates, depth, gate types, source bits it
    depends on, and gates per operator (``op_of_src`` maps a ``src`` location to an
    operator label of the operator view)."""
    g = Gates(gate_mod)
    namer = logic.Namer(gate_mod)
    bits = gate_mod.names.get(net, [])
    out = []
    for b in bits:
        if not isinstance(b, int):
            out.append({"gates": 0, "depth": 0, "types": {}, "deps": [], "ops": {},
                        "const": str(b)})
            continue
        gates, ins = g.cone([b])
        dep = g.depth(gates)
        ops: dict[str, int] = {}
        for gid in gates:
            lbl = op_of_src.get(gate_mod.cells[gid].src.split("|")[0], "other")
            ops[lbl] = ops.get(lbl, 0) + 1
        deps = sorted((namer.run([x]) or f"n{x}") for x in ins if x in g.source_bits)
        out.append({"gates": len(gates), "depth": dep.get(g.gate_of.get(b, -1), 0),
                    "types": _counts(gate_mod, gates), "deps": deps, "ops": ops})
    return {"net": net, "bits": out}
