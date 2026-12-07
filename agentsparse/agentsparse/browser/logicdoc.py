"""The logic views of every module with logic of its own: one extra yosys run per
elaborated design (``logic.run``), then per module the operator view (``opview``), the gate
view (``gates``) and, for arithmetic on bit columns, the arithmetic view (``arith``)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import arith, gates, layout, logic, opview, svg, symbols

MAX_GATE_NETS = 40  # cones measured per module (counts and depth; drawn within the budget)
UNFOLD_MAX = 400  # word-level cells up to which the unfolded drawing is also made
UNFOLD_NODES = 90  # and drawn nodes up to which it is kept
PAGE_GATE_BYTES = 300_000  # gate drawings on one page
MODULE_GATE_BYTES = 100_000  # and per module (the deep gate reading is the exported netlist's)
TOUR_GATE_BYTES = 60_000  # a module whose cones a tour shows draws them past the page budget
OP_RANKSEP = 1.15  # inches between columns of the operator view: room for wire names


@dataclass
class LogicDoc:
    module: str
    op: opview.OpView
    mod: logic.Module
    op_svg: str = ""
    unfolded_svg: str = ""
    gates: gates.GateView | None = None
    arith: arith.ArithView | None = None
    trace: dict[str, Any] | None = None  # the evaluator checked against the waveform
    gate_mod: logic.Module | None = None  # the generic gate netlist (cones, columns)
    default: str = "ops"  # the tab shown first: "ops" or "blocks"
    sources: list[logic.Source] = field(default_factory=list)
    combinational: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    op_labels: dict[str, str] = field(default_factory=dict)  # src -> operator label
    radix: str = "dec"  # how values are written first: "signed" for two's complement cells

    def page_data(self) -> dict[str, Any]:
        d = dict(self.op.data)
        d["module"] = self.module
        d["edgeNets"] = self.op.edge_nets
        d["cones"] = sorted(n for n, c in (self.gates.cones.items() if self.gates else [])
                            if c.svg)
        d["comb"] = self.combinational
        d["radix"] = self.radix
        if self.arith and self.arith.errmap and self.arith.errmap.agrees:
            em = self.arith.errmap
            d["err"] = {"a": em.a, "b": em.b, "y": em.y, "ar": list(em.a_range),
                        "br": list(em.b_range)}
        return d


def _slug(label: str, k: int) -> str:
    return f"d{k}_" + re.sub(r"[^A-Za-z0-9]+", "_", label)[:24]


def attach(mods: dict[str, Any], designs: list[tuple[str, Any]],
           recipe: dict[str, tuple[list[Path], str, list[Path]]], inp: Any,
           headers: dict[str, dict[str, Any]], keep: dict[str, set[str]] | None = None
           ) -> None:
    """Set ``md.logic`` (or ``md.logic_note``) on every module document. ``keep``: module
    -> nets whose gate cones are measured and drawn first (the ones a tour shows); the
    module's outputs come next, then the nets on the operator view's wires."""
    keep = keep or {}
    work = inp.work / "logic"
    nets: dict[str, dict[str, dict[str, logic.Module]]] = {}
    for k, (label, _d) in enumerate(designs):
        srcs, top, incs = recipe[label]
        try:
            raw = logic.run(srcs, top, incs, work / _slug(label, k))
        except logic.LogicError as exc:
            for md in mods.values():
                if md.views and md.views[0][0] == label:
                    md.logic_note = str(exc).splitlines()[0]
            continue
        nets[label] = {kind: logic.read(v) for kind, v in raw.items()}
    spent = 0
    for md in mods.values():
        if not md.views:
            continue
        label, view = md.views[0]
        n = nets.get(label)
        if not n or view.key not in n["op"]:
            continue
        budget = max(0, min(gates.ANALYSE_BYTES, MODULE_GATE_BYTES, PAGE_GATE_BYTES - spent))
        if keep.get(md.name):
            budget = max(budget, TOUR_GATE_BYTES)
        ld = build_one(md.name, view, n, inp, headers, gate_budget=budget,
                       first=sorted(keep.get(md.name, set())))
        if ld is not None:
            md.logic = ld
            if ld.gates is not None:
                spent += sum(len(c.svg) for c in ld.gates.cones.values()) + len(
                    ld.gates.whole_svg)


def build_one(name: str, view: Any, n: dict[str, dict[str, logic.Module]], inp: Any,
              headers: dict[str, dict[str, Any]], gate_budget: int = 160_000,
              first: list[str] | None = None) -> LogicDoc | None:
    opm = n["op"][view.key]
    own = [c for c in opm.cells if c.kind in ("comb", "ff", "latch", "mem")]
    if not own:
        return None
    names = {k: m.name for k, m in n["op"].items()}
    ov = opview.build(opm, name, names, headers)
    ld = LogicDoc(name, ov, opm, sources=logic.sources(opm), params=dict(view.params))
    ld.combinational = not any(c.kind in ("ff", "latch", "mem") for c in opm.cells) and not \
        any(p.name == "clk" for p in opm.ports)
    ld.default = "ops" if not view.instances else "blocks"
    if ov.diagram is not None:
        pl = layout.place(ov.diagram, inp.engine, ranksep=OP_RANKSEP)
        ld.op_svg = svg.render(ov.diagram, pl, title=f"Operators of {name}",
                               cls="blk logic ops", attrs=f' data-mod="{name}"')
        if ov.folds and ov.cells <= UNFOLD_MAX:
            un = opview.build(opm, name, names, headers, fold_on=False)
            if un.diagram is not None and len(un.diagram.nodes) <= UNFOLD_NODES:
                upl = layout.place(un.diagram, inp.engine, ranksep=OP_RANKSEP)
                ld.unfolded_svg = svg.render(un.diagram, upl,
                                             title=f"Operators of {name}, unfolded",
                                             cls="blk logic ops unfolded",
                                             attrs=f' data-mod="{name}"')
                ld.op.data["upins"] = un.data["pins"]
    ld.op_labels = op_labels(opm, ov)
    gm, am = n["gate"].get(view.key), n["abc"].get(view.key)
    if gm is not None:
        ld.gate_mod = gm
        order: list[str] = [x for x in first or [] if x in gm.names]
        for p in opm.ports:
            if p.direction == "output" and p.name not in order:
                order.append(p.name)
        for _e, nets_ in sorted(ov.edge_nets.items(), key=lambda kv: int(kv[0][1:])):
            for x in nets_:
                if x not in order:
                    order.append(x)
        ld.gates = gates.analyse(gm, am, order[:MAX_GATE_NETS], name,
                                 line_href=f"#src-{name}-L", budget=gate_budget)
        sc = arith.sidecars_for(getattr(inp, "root", None), name)
        why = arith.detect(opm, sc)
        if why:
            ld.arith = _arith(name, why, opm, gm, sc, inp, ld)
            em = ld.arith.errmap
            if em is not None and em.a_range[0] < 0:
                ld.radix = "signed"  # the cell's sidecar says its operands are signed
    if any(p.direction == "input" and p.name in view_signed(view) for p in opm.ports):
        ld.radix = "signed"
    return ld


def view_signed(view: Any) -> set[str]:
    return {p.name for p in view.ports if p.signed}


def op_labels(opm: logic.Module, ov: opview.OpView) -> dict[str, str]:
    """``src`` location -> an operator label for the column profile (one per source
    expression: the cells of one loop share it)."""
    namer = logic.Namer(opm)
    by_src: dict[str, list[logic.Cell]] = {}
    for c in opm.cells:
        if c.kind == "comb" and c.src:
            by_src.setdefault(c.src, []).append(c)
    out = {}
    for src, cs in by_src.items():
        c0 = cs[0]
        shape, glyph = symbols.shape_of(c0.type)
        sym = glyph or {"and": "&", "or": "|", "xor": "^", "not": "~", "mux": "?:"}.get(
            shape, c0.type.lstrip("$"))
        outs = []
        for c in cs:
            bits = [b for b in c.y if isinstance(b, int)]
            nm = namer.exact(c.y) or namer.container(bits) if bits else ""
            outs.append(nm)
        name = opview.pattern(outs) if any(outs) else ""
        count = f" ×{len(cs)}" if len(cs) > 1 else ""
        line = f" · L{c0.line}" if c0.line else ""
        out[src] = f"{sym}{count} {name}".strip() + line
    return out


def _arith(name: str, why: str, opm: logic.Module, gm: logic.Module, sc: list[Path],
           inp: Any, ld: LogicDoc) -> arith.ArithView:
    av = arith.ArithView(name, why)
    srcs = {b for s in logic.sources(gm) for b in s.bits if isinstance(b, int)}
    nets = [p.name for p in gm.ports if p.direction == "output"]
    for nm, bits in sorted(gm.names.items(), key=lambda kv: -len(kv[1])):
        if len(bits) >= 4 and nm not in nets and not all(
                isinstance(b, int) and b in srcs for b in bits):
            nets.append(nm)
    order = [ld.op_labels[s] for s in sorted(ld.op_labels, key=lambda s: _line_key(s))]
    for nm in nets[:arith.MAX_PROFILE_NETS]:
        prof = gates.profile(gm, nm, ld.op_labels)
        av.profiles.append(prof)
        av.svgs[nm] = arith.heat_svg(prof, order)
    root = getattr(inp, "root", None)
    if sc and root is not None:
        av.errmap = arith.error_map(opm, sc, dict(getattr(inp, "point", {}) or {}), root)
    return av


def _line_key(src: str) -> tuple:
    m = re.search(r":(\d+)\.(\d+)", src)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def check_trace(ld: LogicDoc, mw: Any) -> dict[str, Any]:
    """The evaluator against the module's waveform (``opview.check_trace``)."""
    ld.trace = opview.check_trace(ld.mod, mw.signals.sigs, mw.tests)
    return ld.trace
