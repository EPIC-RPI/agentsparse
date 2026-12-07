"""The operator view of one module: its word-level netlist (``logic.py``'s ``op``) drawn as
a schematic, with the source's names on the wires.

What is drawn is the netlist; three readability rules change how, never what:

- **Registers.** A multiplexer in front of a register that selects a constant under a
  reset port is drawn as the register's reset value, and one that feeds the register's own
  output back is drawn as its enable pin. The multiplexers stay in the netlist (the
  evaluator computes them); the caption counts them.
- **Folds.** Cells made by one loop (same type, parameters and ``src`` location) are drawn
  once when there are at least ``FOLD_MIN`` of them: side by side as ``×N`` when none
  reads another, as one ``chain ×N`` (or ``tree``) when each feeds the next and only the
  last is read outside. Members whose connections differ (other driving cells, other
  readers) are split off and drawn separately, so a fold never hides a slice that is
  wired differently. Every fold is listed under the figure.
- **Wires.** A connection carries a run of bits of one driver; its label is the name of
  the net those bits form in the source (``row[1][8:4]``), or the replication
  (``{8{mag_b[0]}}``). An input built from several runs, or from bits and a non-zero
  constant, goes through a concatenation node listing the bit ranges; an input that is
  all constant is written beside its pin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import diagram, logic, symbols
from .diagram import GLOBAL, DEdge, Diagram, Node, Row

FOLD_MIN = 3
MAX_CELLS = 6000  # word-level cells of a module above which no operator view is drawn
MAX_ITEMS = 220  # drawn nodes (after folding) above which the drawing is left out
PIN_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "EN": 4, "S": 9}
FF_SKIP = {"CLK", "ARST", "SRST", "CE", "CLR", "SET", "AD", "ALOAD", "EN"}
MEM_SKIP = {"RD_CLK", "WR_CLK", "RD_ARST", "RD_SRST"}


@dataclass
class RegInfo:
    d: list[Any]  # the bits drawn into the register's D pin
    en: list[Any] = field(default_factory=list)
    en_low: bool = False
    reset: str = ""  # value as written
    reset_kind: str = ""  # sync, async
    hidden: list[int] = field(default_factory=list)  # absorbed multiplexers


@dataclass
class Item:
    id: str
    kind: str  # port, op, inst, join
    cells: list[int] = field(default_factory=list)
    fold: str = ""  # "", "parallel", "chain", "tree"
    name: str = ""  # port name / instance name
    side: str = ""


@dataclass
class Conn:
    src: tuple[str, str]
    dst: tuple[str, str]
    label: str
    width: int
    bits: list[Any]
    tip: str = ""
    net: tuple[str, int, int, int] | None = None  # (net, low, high, net width) of the bits


@dataclass
class OpView:
    module: str
    diagram: Diagram | None = None
    unfolded: Diagram | None = None
    cells: int = 0
    folds: list[str] = field(default_factory=list)
    absorbed: int = 0
    note: str = ""  # why there is no drawing
    data: dict[str, Any] = field(default_factory=dict)  # for the page's evaluator
    unevaluated: dict[str, int] = field(default_factory=dict)
    nets: dict[str, list[Any]] = field(default_factory=dict)  # named nets drawn -> bits
    edge_nets: dict[str, list[str]] = field(default_factory=dict)  # edge id -> net names


# ── registers ───────────────────────────────────────────────────────────────────────────


def _is_reset_bit(mod: logic.Module, b: Any) -> bool:
    if not isinstance(b, int):
        return False
    d = mod.driver.get(b)
    if d is None:
        return False
    if d[0].startswith("port:"):
        name = d[0][5:]
        return bool(GLOBAL.match(name)) and "rst" in name
    c = mod.cells[int(d[0][2:])]
    if c.type in ("$not", "$logic_not", "$_NOT_") and len(c.ins.get("A", [])) == 1:
        return _is_reset_bit(mod, c.ins["A"][0])
    return False


def _const_text(bits: list[Any]) -> str | None:
    if not bits or any(isinstance(b, int) for b in bits):
        return None
    s = "".join(str(b) for b in reversed(bits))
    if set(s) <= {"0", "1"}:
        v = int(s, 2)
        return str(v) if v < 1024 else f"'h{v:x}"
    return "x" if set(s) <= {"x"} else f"'b{s}"


def registers(mod: logic.Module) -> dict[int, RegInfo]:
    """Reset and hold multiplexers in front of each register, absorbed for drawing."""
    out: dict[int, RegInfo] = {}
    for f in mod.cells:
        if f.kind not in ("ff", "latch"):
            continue
        q = f.outs.get("Q", [])
        info = RegInfo(d=list(f.ins.get("D", [])))
        for key, kind in (("SRST_VALUE", "sync"), ("ARST_VALUE", "async")):
            if key in f.params:
                v = f.params[key]
                bits = list(reversed(format(v, f"0{len(q)}b"))) if isinstance(v, int) else \
                    list(reversed(str(v)))
                info.reset, info.reset_kind = _const_text(bits) or str(v), kind
        if "EN" in f.ins:
            info.en = list(f.ins["EN"])
            info.en_low = not bool(f.p("EN_POLARITY", 1))
        cur = info.d
        while cur and isinstance(cur[0], int):
            d = mod.driver.get(cur[0])
            if d is None or not d[0].startswith("c:"):
                break
            m = mod.cells[int(d[0][2:])]
            if m.type != "$mux" or m.outs.get("Y") != cur:
                break
            readers = {s[0] for b in cur if isinstance(b, int) for s in mod.sinks.get(b, [])}
            if not readers or not readers <= {f"c:{f.id}"} | {f"c:{h}" for h in info.hidden}:
                break
            a, b, s = m.ins["A"], m.ins["B"], m.ins["S"]
            ka, kb = _const_text(a), _const_text(b)
            if not info.reset and not info.en and len(s) == 1 and _is_reset_bit(mod, s[0]) \
                    and (ka is not None) != (kb is not None):
                info.reset, info.reset_kind = (ka if ka is not None else kb) or "", "sync"
                cur = b if ka is not None else a
            elif not info.en and (a == q or b == q):
                info.en, info.en_low = list(s), b == q
                cur = b if a == q else a
            else:
                break
            info.hidden.append(m.id)
        info.d = cur
        out[f.id] = info
    return out


def _hidden(mod: logic.Module, regs: dict[int, RegInfo]) -> set[int]:
    """Absorbed multiplexers, and cells read only by hidden cells (a reset's inverter)."""
    hidden = {m for r in regs.values() for m in r.hidden}
    drawn = {b for r in regs.values() for b in [*r.d, *r.en] if isinstance(b, int)}
    changed = True
    while changed:
        changed = False
        for c in mod.comb:
            if c.id in hidden or any(b in drawn for bits in c.outs.values() for b in bits):
                continue
            readers = {s[0] for bits in c.outs.values() for b in bits if isinstance(b, int)
                       for s in mod.sinks.get(b, [])}
            if readers and all(r.startswith("c:") and int(r[2:]) in hidden for r in readers):
                hidden.add(c.id)
                changed = True
    return hidden


# ── folding ─────────────────────────────────────────────────────────────────────────────


def _key(c: logic.Cell, regs: dict[int, RegInfo]) -> tuple | None:
    if c.kind == "comb":
        if not c.src:
            return None
        # A constant operand's width is what wreduce left of the loop index (``b == 5``
        # needs 3 bits, ``b == 100`` 7): it does not make the operator different.
        const = {p for p, b in c.ins.items() if b and not any(isinstance(x, int) for x in b)}
        widths = tuple(sorted((p, len(b)) for p, b in [*c.ins.items(), *c.outs.items()]
                              if p not in const))
        params = tuple(sorted((k, str(v)) for k, v in c.params.items()
                              if k[0] not in const or not k.endswith("_WIDTH")))
        return ("comb", c.type, params, widths, c.src)
    if c.kind in ("ff", "latch"):
        r = regs.get(c.id)
        return ("ff", c.type, len(c.outs.get("Q", [])), c.src, r.reset if r else "",
                bool(r and r.en))
    if c.kind == "inst":
        return ("inst", c.type, re.sub(r"\[\d+\]", "[]", c.name))
    return None


def _reads(mod: logic.Module, c: logic.Cell, regs: dict[int, RegInfo]) -> dict[str, list[Any]]:
    """The input pins of a cell as drawn (registers: D and EN after absorption)."""
    if c.kind in ("ff", "latch"):
        r = regs[c.id]
        pins = {"D": r.d}
        if r.en:
            pins["EN"] = r.en
        return pins
    if c.kind == "mem":
        return {p: b for p, b in c.ins.items() if p not in MEM_SKIP}
    if c.kind == "inst":
        return {p: b for p, b in c.ins.items() if not GLOBAL.match(p)}
    return dict(c.ins)


def fold(mod: logic.Module, visible: list[int], regs: dict[int, RegInfo]
         ) -> tuple[dict[int, str], dict[str, tuple[str, list[int]]]]:
    """Group the visible cells: cell -> item id, item id -> (fold kind, members)."""
    keys = {cid: _key(mod.cells[cid], regs) for cid in visible}
    groups: dict[tuple, list[int]] = {}
    for cid in visible:
        if keys[cid] is not None:
            groups.setdefault(keys[cid], []).append(cid)
    item: dict[int, str] = {cid: f"op:{cid}" for cid in visible}
    kinds: dict[str, tuple[str, list[int]]] = {f"op:{cid}": ("", [cid]) for cid in visible}

    def reader_cells(cid: int) -> set[int]:
        c = mod.cells[cid]
        return {int(s[0][2:]) for bits in c.outs.values() for b in bits if isinstance(b, int)
                for s in mod.sinks.get(b, []) if s[0].startswith("c:")}

    def assign(members: list[int], kind: str) -> None:
        gid = f"op:{min(members)}"
        for m in members:
            kinds.pop(item[m], None)
            item[m] = gid
        kinds[gid] = (kind, sorted(members))

    parallel: list[list[int]] = []
    for _k, members in sorted(groups.items(), key=lambda kv: min(kv[1])):
        if len(members) < FOLD_MIN:
            continue
        mset = set(members)
        succ = {m: reader_cells(m) & mset for m in members}
        if not any(succ.values()):
            parallel.append(sorted(members))
            continue
        outside = [m for m in members if reader_cells(m) - mset or _drives_port(mod, m)]
        if len(outside) == 1 and all(len(x) <= 1 for x in succ.values()):
            preds = {m: [p for p in members if m in succ[p]] for m in members}
            kind = "chain" if all(len(p) <= 1 for p in preds.values()) else "tree"
            assign(members, kind)
            continue
        # Several chains side by side (one per loop index): fold each depth as a layer.
        depth: dict[int, int] = {}
        for m in sorted(members, key=lambda m: m):
            _depth(m, succ, members, depth)
        layers: dict[int, list[int]] = {}
        for m, d in depth.items():
            layers.setdefault(d, []).append(m)
        for layer in layers.values():
            if len(layer) >= FOLD_MIN and not any(succ[m] & set(layer) for m in layer):
                parallel.append(sorted(layer))
    for members in parallel:
        assign(members, "parallel")

    def who(cid: int) -> Any:
        it = item.get(cid)
        if it is None:
            return "hidden"
        if kinds.get(it, ("",))[0]:
            return it
        return ("loop", str(keys[cid])) if keys.get(cid) is not None else it

    # Refine: members of a parallel fold wired differently are split off.
    for _ in range(8):
        changed = False
        for gid, (kind, members) in sorted(kinds.items()):
            if kind != "parallel":
                continue
            sigs: dict[tuple, list[int]] = {}
            for m in members:
                sigs.setdefault(_signature(mod, m, who, regs), []).append(m)
            if len(sigs) == 1:
                continue
            changed = True
            for m in members:
                item[m] = f"op:{m}"
            del kinds[gid]
            for sub in sigs.values():
                if len(sub) >= FOLD_MIN:
                    sid = f"op:{min(sub)}"
                    for m in sub:
                        item[m] = sid
                    kinds[sid] = ("parallel", sorted(sub))
                else:
                    for m in sub:
                        kinds[f"op:{m}"] = ("", [m])
        if not changed:
            break
    return item, kinds


def _depth(m: int, succ: dict[int, set[int]], members: list[int], memo: dict[int, int]
           ) -> int:
    """Members before ``m`` along the group's internal edges (its layer)."""
    if m in memo:
        return memo[m]
    memo[m] = 0  # a cycle stops here
    preds = [p for p in members if m in succ[p]]
    memo[m] = 1 + max((_depth(p, succ, members, memo) for p in preds), default=-1)
    return memo[m]


def _drives_port(mod: logic.Module, cid: int) -> bool:
    c = mod.cells[cid]
    return any(s[0].startswith("port:") for bits in c.outs.values() for b in bits
               if isinstance(b, int) for s in mod.sinks.get(b, []))


def _signature(mod: logic.Module, cid: int, who: Any, regs: dict[int, RegInfo]) -> tuple:
    c = mod.cells[cid]
    ins = []
    for pin, bits in sorted(_reads(mod, c, regs).items()):
        src = set()
        for b in bits:
            if not isinstance(b, int):
                src.add("const")
                continue
            d = mod.driver.get(b)
            if d is None:
                src.add("x")
            elif d[0].startswith("c:"):
                src.add(str(who(int(d[0][2:]))))
            else:
                src.add(d[0])
        ins.append((pin, tuple(sorted(src))))
    outs = set()
    for bits in c.outs.values():
        for b in bits:
            if isinstance(b, int):
                for snk in mod.sinks.get(b, []):
                    outs.add(str(who(int(snk[0][2:]))) if snk[0].startswith("c:") else snk[0])
    return (tuple(ins), tuple(sorted(outs)))


# ── labels ──────────────────────────────────────────────────────────────────────────────


def pattern(labels: list[str]) -> str:
    """One label for a fold's members: integers that differ become ``lo..hi``
    (``row[0][7:4]``, ``row[1][8:4]`` -> ``row[0..1][7..8:4]``)."""
    labels = [x for x in labels if x]
    if not labels:
        return ""
    if len(set(labels)) == 1:
        return labels[0]
    parts = [re.split(r"(\d+)", x) for x in labels]
    if len({len(p) for p in parts}) != 1 or any(
            len({p[i] for p in parts}) != 1 for i in range(0, len(parts[0]), 2)):
        return f"{labels[0]} …"
    out = []
    for i in range(len(parts[0])):
        vals = [p[i] for p in parts]
        if i % 2 == 0 or len(set(vals)) == 1:
            out.append(vals[0])
        else:
            nums = sorted({int(v) for v in vals})
            if nums == list(range(nums[0], nums[-1] + 1)):
                out.append(f"{nums[0]}..{nums[-1]}")
            else:
                out.append(",".join(map(str, nums)) if len(nums) <= 6 else
                           f"{nums[0]},…,{nums[-1]}")
    return "".join(out)


def _wire_label(namer: logic.Namer, bits: list[int]) -> tuple[str, str]:
    """(label, net) of a run of driver bits: ``mag_a /8``, a slice, or the width."""
    name = namer.run(bits)
    w = len(bits)
    if not name:
        return (f"/{w}" if w > 1 else ""), ""
    net = re.sub(r"\[\d+(:\d+)?\]$", "", name) if name not in namer.mod.names else name
    if name in namer.mod.names and w > 1:
        return f"{name} /{w}", name
    return name, net


# ── building ────────────────────────────────────────────────────────────────────────────


def _pin_order(pins: list[str]) -> list[str]:
    return sorted(pins, key=lambda p: (PIN_ORDER.get(p, 5), p))


class _Builder:
    def __init__(self, mod: logic.Module, module_name: str, design_names: dict[str, str],
                 fold_on: bool = True) -> None:
        self.mod = mod
        self.name = module_name
        self.namer = logic.Namer(mod)
        self.regs = registers(mod)
        self.hidden = _hidden(mod, self.regs)
        self.design_names = design_names  # yosys key -> module name (instances)
        visible = [c.id for c in mod.cells if c.kind in ("comb", "ff", "latch", "mem", "inst")
                   and c.id not in self.hidden]
        if fold_on:
            self.item_of, self.kinds = fold(mod, visible, self.regs)
        else:
            self.item_of = {cid: f"op:{cid}" for cid in visible}
            self.kinds = {f"op:{cid}": ("", [cid]) for cid in visible}
        self.conns: list[Conn] = []
        self.joins: dict[str, list[tuple[str, str, str]]] = {}  # join id -> rows
        self.notes: dict[tuple[str, str], list[str]] = {}  # (item, pin) -> constants
        self.used_ports: set[str] = set()

    # drivers
    def drv(self, b: Any) -> tuple[str, str, int, int] | None:
        """(item, pin, member cell or -1, index) of the driver of bit ``b``."""
        if not isinstance(b, int):
            return None
        d = self.mod.driver.get(b)
        if d is None:
            return None
        if d[0].startswith("port:"):
            return (d[0], d[1], -1, d[2])
        cid = int(d[0][2:])
        it = self.item_of.get(cid)
        if it is None:
            return None
        return (it, d[1], cid, d[2])

    def runs(self, bits: list[Any]) -> list[tuple[str, Any, int, int, list[Any]]]:
        """[(kind, driver, lo, hi, bits)]: ``drv`` runs of one driver pin in order, ``rep``
        runs of one bit repeated, ``const`` runs."""
        out: list[list[Any]] = []
        for i, b in enumerate(bits):
            d = self.drv(b)
            if d is None:
                kind, key = "const", None
            else:
                kind, key = "drv", d
            if out:
                last = out[-1]
                if kind == "const" and last[0] == "const":
                    last[3] = i
                    last[4].append(b if not isinstance(b, int) else "x")
                    continue
                if kind == "drv" and last[0] in ("drv", "rep") and isinstance(b, int):
                    lk = last[1]
                    if last[4][-1] == b and (last[0] == "rep" or len(last[4]) == 1):
                        last[0] = "rep"
                        last[3] = i
                        last[4].append(b)
                        continue
                    if last[0] == "drv" and lk[:3] == key[:3] and key[3] == lk[3] + (
                            i - last[2]):
                        last[3] = i
                        last[4].append(b)
                        continue
            first = b if kind != "const" else (b if not isinstance(b, int) else "x")
            out.append([kind, key, i, i, [first]])
        return [tuple(r) for r in out]  # type: ignore[misc]

    def connect(self, dst: tuple[str, str], bit_lists: list[list[Any]], *, single: bool
                ) -> None:
        for bits in bit_lists:
            runs = self.runs(bits)
            live = [r for r in runs if r[0] != "const"]
            consts = [r for r in runs if r[0] == "const"]
            if not live:
                text = _const_text(list(bits))
                self.notes.setdefault(dst, []).append(text if text is not None else "const")
                continue
            zero_pad = all(set(r[4]) <= {"0"} for r in consts)
            segs = self._segments(runs)
            nlive = sum(1 for g in segs if g[0][0] != "const")
            if not single or (nlive == 1 and zero_pad):
                for r in live:
                    self._conn(r, dst, len(bits), consts)
                continue
            # a concatenation node: one row per run (runs of one fold's members merge)
            jid = f"join:{dst[0]}:{dst[1]}:{len(self.joins)}"
            rows = []
            for k, g in enumerate(sorted(segs, key=lambda g: -g[0][2])):
                lo, hi = min(r[2] for r in g), max(r[3] for r in g)
                rng = f"{hi}:{lo}" if hi != lo else f"{lo}"
                if g[0][0] == "const":
                    text = _const_text([b for r in g for b in r[4]]) or "x"
                    rows.append((f"i{k}", rng, f"= {text}"))
                    self.notes[(jid, f"i{k}")] = [text]
                else:
                    rows.append((f"i{k}", rng + (f" ×{len(g)}" if len(g) > 1 else ""), ""))
                    for r in g:
                        self._conn(r, (jid, f"i{k}"), r[3] - r[2] + 1, [])
            self.joins[jid] = rows
            label, _ = _wire_label(self.namer, [b for b in bits if isinstance(b, int)]) \
                if all(isinstance(b, int) for b in bits) else ("", "")
            self.conns.append(Conn((jid, "Y"), dst, label or f"/{len(bits)}", len(bits),
                                   list(bits), "concatenation"))

    def _segments(self, runs: list[tuple]) -> list[list[tuple]]:
        """Consecutive runs grouped: one group per run, except that runs from the members
        of one fold (same item and pin) form one group."""
        out: list[list[tuple]] = []
        for r in runs:
            if out and r[0] != "const" and out[-1][0][0] != "const":
                p = out[-1][-1]
                same = p[1][:2] == r[1][:2]
                folded = len(self.kinds.get(r[1][0], ("", [0]))[1]) > 1
                if same and folded:
                    out[-1].append(r)
                    continue
            if out and r[0] == "const" and out[-1][0][0] == "const":
                out[-1].append(r)
                continue
            out.append([r])
        return out

    def _conn(self, r: tuple, dst: tuple[str, str], sink_w: int, consts: list) -> None:
        kind, d, lo, hi, bits = r
        item, pin = d[0], d[1]
        if item.startswith("port:"):
            self.used_ports.add(item[5:])
        net = None
        if kind == "rep":
            name = self.namer.run([bits[0]])
            label = f"{{{len(bits)}{{{name}}}}}" if name else f"{{{len(bits)}{{·}}}}"
            tip = f"one bit repeated {len(bits)} times"
        else:
            label, _ = _wire_label(self.namer, list(bits))
            tip = ""
            hit = self.namer.where(list(bits))
            if hit:
                net = (hit[0], hit[1], hit[2], len(self.mod.names[hit[0]]))
        if consts and sink_w > len(bits):
            tip = (tip + "; " if tip else "") + f"into bits {hi}:{lo} of {sink_w}; the " \
                f"other bits are 0"
        self.conns.append(Conn((item, pin), dst, label, len(bits), list(bits), tip, net))


def build(mod: logic.Module, module_name: str, design_names: dict[str, str],
          headers: dict[str, dict[str, Any]], *, fold_on: bool = True) -> OpView:
    view = OpView(module_name, cells=sum(1 for c in mod.cells if c.kind != "ignored"))
    view.unevaluated = logic.unevaluated(mod)
    if view.cells > MAX_CELLS:
        view.note = (f"{view.cells:,} word-level cells: above the operator view's limit of "
                     f"{MAX_CELLS:,}")
        return view
    b = _Builder(mod, module_name, design_names, fold_on)
    view.absorbed = len({m for r in b.regs.values() for m in r.hidden})
    items: dict[str, Item] = {}
    for gid, (kind, members) in b.kinds.items():
        c0 = mod.cells[members[0]]
        items[gid] = Item(gid, "inst" if c0.kind == "inst" else "op", members, kind)
    # sinks of every item pin
    for gid, it in sorted(items.items()):
        kind = it.fold
        pins: dict[str, list[list[Any]]] = {}
        for cid in it.cells:
            c = mod.cells[cid]
            for pin, bits in b_reads(b, c).items():
                if kind in ("chain", "tree"):
                    ext = [x for x in bits if not (isinstance(x, int) and _from_members(
                        mod, x, it.cells))]
                    if not ext:
                        continue
                pins.setdefault(pin, []).append(bits)
        for pin in _pin_order(list(pins)):
            b.connect((gid, pin), pins[pin], single=len(it.cells) == 1)
    for p in mod.ports:
        if p.direction in ("output", "inout"):
            b.connect((f"port:{p.name}", p.name), [p.bits], single=True)
    if len(items) + len(b.joins) > MAX_ITEMS:
        view.note = (f"{len(items) + len(b.joins)} nodes after folding: above the drawing's "
                     f"limit of {MAX_ITEMS}")
        view.data = _data(b, {}, {})
        return view
    dg, edge_bits = _diagram(b, items, headers)
    view.diagram = dg
    view.folds = _fold_notes(b, items)
    view.data = _data(b, dg, edge_bits)
    for e in dg.edges:
        nets = sorted({n for n in _edge_nets(b, e)})
        if nets:
            view.edge_nets[e.id] = nets
    return view


def b_reads(b: _Builder, c: logic.Cell) -> dict[str, list[Any]]:
    return _reads(b.mod, c, b.regs)


def _from_members(mod: logic.Module, bit: int, members: list[int]) -> bool:
    d = mod.driver.get(bit)
    return bool(d and d[0].startswith("c:") and int(d[0][2:]) in members)


def _edge_nets(b: _Builder, e: DEdge) -> list[str]:
    out = []
    for bits in getattr(e, "_bits", []):
        nm = b.namer.run([x for x in bits if isinstance(x, int)])
        if nm:
            out.append(re.sub(r"\[\d+(:\d+)?\]$", "", nm) if nm not in b.mod.names else nm)
    return out


def _fold_notes(b: _Builder, items: dict[str, Item]) -> list[str]:
    out = []
    for _gid, it in sorted(items.items(), key=lambda kv: int(kv[0][3:])):
        if not it.fold:
            continue
        c0 = b.mod.cells[it.cells[0]]
        names = [_out_name(b, b.mod.cells[c]) for c in it.cells]
        what = {"parallel": "side by side", "chain": "a chain, each feeding the next",
                "tree": "a tree feeding one result"}[it.fold]
        line = f" from line {c0.line}" if c0.line else ""
        out.append(f"{len(it.cells)} × `{c0.type.lstrip('$')}`{line}, {what}"
                   + (f": {pattern(names)}" if any(names) else ""))
    return out


def _out_name(b: _Builder, c: logic.Cell) -> str:
    if c.kind == "inst":
        return c.name
    q = c.outs.get("Q") if c.kind in ("ff", "latch") else c.y
    bits = [x for x in (q or []) if isinstance(x, int)]
    if not bits:
        return ""
    return b.namer.exact(q or []) or b.namer.container(bits) or b.namer.run(bits)


def _diagram(b: _Builder, items: dict[str, Item], headers: dict[str, dict[str, Any]]
             ) -> tuple[Diagram, dict[str, list[list[Any]]]]:
    mod = b.mod
    nodes: dict[str, Node] = {}
    # boundary ports: inputs that something reads, every output
    for p in mod.ports:
        if p.direction in ("input", "inout") and p.name not in b.used_ports:
            continue
        side = "l" if p.direction == "input" else "r"
        w = len(p.bits)
        n = Node(id=f"port:{p.name}", kind="port", title=p.name, side=side,
                 subtitle=str(w) if w > 1 else "",
                 tooltip=f"{p.direction} {p.name}" + (f" [{w - 1}:0]" if w > 1 else ""))
        diagram.size(n)
        nodes[n.id] = n
    for gid, it in items.items():
        nodes[gid] = _item_node(b, it, headers)
    for jid, rows in b.joins.items():
        n = Node(id=jid, kind="op", title="concatenation", shape="join",
                 tooltip="concatenation: bit ranges of the result, most significant first")
        n.rows = [Row(pid, rng, "l", note=note) for pid, rng, note in rows] + [
            Row("Y", "", "r")]
        symbols.size(n)
        nodes[jid] = n
    for (nid, pin), texts in b.notes.items():
        n = nodes.get(nid)
        r = n.row(pin) if n else None
        if r is not None:
            r.note = "= " + (texts[0] if len(set(texts)) == 1 else pattern(texts)
                             if all(t.isdigit() for t in texts) else "const")
    # edges, merged per pin pair
    merged: dict[tuple, list[Conn]] = {}
    for c in b.conns:
        if c.src[0] not in nodes or c.dst[0] not in nodes:
            continue
        merged.setdefault((c.src, c.dst), []).append(c)
    edges: list[DEdge] = []
    edge_bits: dict[str, list[list[Any]]] = {}
    for k, ((src, dst), cs) in enumerate(sorted(merged.items(), key=lambda kv: (
            _order(kv[0][0][0]), kv[0][0][1], _order(kv[0][1][0]), kv[0][1][1]))):
        eid = f"e{k}"
        label = _merged_label(cs)
        width = max(c.width for c in cs)
        tips = sorted({c.tip for c in cs if c.tip})
        lines = [c.label or f"{c.width} bit(s)" for c in cs]
        tip = (f"{len(cs)} connections: " if len(cs) > 1 else "") + ", ".join(lines[:16]) + (
            " …" if len(lines) > 16 else "") + ("\n" + "; ".join(tips) if tips else "")
        e = DEdge(eid, src, dst, width, "wire", text=label, tip=tip,
                  signals=[tip], src_width=width)
        e._bits = [c.bits for c in cs]  # type: ignore[attr-defined]
        edges.append(e)
        edge_bits[eid] = [c.bits for c in cs]
    for n in nodes.values():
        diagram._finish_rows({n.id: n})
    clusters: list[tuple[str, list[str]]] = []
    dg = Diagram(b.name, sorted(nodes.values(), key=diagram._node_order), edges, "", [],
                 clusters)
    return dg, edge_bits


def _merged_label(cs: list[Conn]) -> str:
    """One label for the connections an edge stands for: the nets' name pattern with the
    union of their bit ranges (``row[0..3][3:0]``), else a pattern of the labels."""
    if len(cs) == 1:
        return cs[0].label
    if all(c.net for c in cs):
        nets = [c.net for c in cs if c.net]
        base = pattern([n[0] for n in nets])
        if all(n[1] == 0 and n[2] == n[3] - 1 for n in nets):
            w = max(n[3] for n in nets)
            return f"{base} /{w}" if w > 1 else base
        lo, hi = min(n[1] for n in nets), max(n[2] for n in nets)
        return f"{base}[{hi}:{lo}]" if hi != lo else f"{base}[{lo}]"
    return pattern([c.label for c in cs])


def _order(nid: str) -> tuple:
    if nid.startswith("op:"):
        return (1, int(nid[3:]), "")
    return (0 if nid.startswith("port:") else 2, 0, nid)


def _item_node(b: _Builder, it: Item, headers: dict[str, dict[str, Any]]) -> Node:
    mod = b.mod
    c0 = mod.cells[it.cells[0]]
    nmem = len(it.cells)
    badge = f"×{nmem}" if nmem > 1 else ""
    line = f"line {c0.line}" if c0.line else ""
    if c0.kind == "inst":
        module = b.design_names.get(c0.type, c0.type.lstrip("\\"))
        names = [mod.cells[c].name for c in it.cells]
        sub = pattern(names) + (f"  ×{nmem}" if nmem > 1 else "")
        n = Node(id=it.id, kind="inst", title=module, subtitle=sub, href=f"#m-{module}",
                 tooltip=headers.get(module, {}).get("function", ""))
        n.rows = [Row(p, p, "l", len(bits)) for p, bits in c0.ins.items()
                  if not GLOBAL.match(p)] + [Row(p, p, "r", len(bits))
                                              for p, bits in c0.outs.items()]
        n.clocked = any(GLOBAL.match(p) and p.startswith("clk") for p in c0.ins)
        diagram._finish_rows({n.id: n})
        diagram.size(n)
        return n
    names = [_out_name(b, mod.cells[c]) for c in it.cells]
    if c0.kind in ("ff", "latch"):
        r = b.regs[c0.id]
        title = pattern(names) or "register"
        w = len(c0.outs.get("Q", []))
        sub = f"{w}b" + (f" · rst {r.reset}" if r.reset else "") + (" · latch" if c0.kind ==
                                                                    "latch" else "")
        n = Node(id=it.id, kind="op", title=title, subtitle=sub, shape="reg", badge=badge,
                 href=f"#src-{b.name}-L{c0.line}" if c0.line else "",
                 tooltip=f"register {title}: {w} bits"
                 + (f", {r.reset_kind} reset to {r.reset}" if r.reset else ", no reset")
                 + (", enable" + (" (active low)" if r.en_low else "") if r.en else "")
                 + (f", {nmem} registers" if nmem > 1 else "") + (f"; {line}" if line else ""))
        n.rows = [Row("D", "d", "l")] + ([Row("EN", "en" + ("̄" if r.en_low else ""), "l")]
                                         if r.en else []) + [Row("Q", "q", "r")]
        n.clocked = c0.kind == "ff"
        symbols.size(n)
        return n
    if c0.kind == "mem":
        memid = str(c0.params.get("MEMID", c0.name)).lstrip("\\")
        depth, width = c0.p("SIZE"), c0.p("WIDTH")
        n = Node(id=it.id, kind="op", title=memid, subtitle=f"{depth} × {width}", shape="mem",
                 tooltip=f"memory {memid}: {depth} words of {width} bits; {line}")
        ins = [p for p in c0.ins if p not in MEM_SKIP]
        n.rows = [Row(p, p.lower().replace("_", " "), "l") for p in _mem_order(ins)] + [
            Row(p, p.lower().replace("_", " "), "r") for p in c0.outs]
        symbols.size(n)
        return n
    shape, glyph = symbols.shape_of(c0.type)
    reads = b_reads(b, c0)
    pins = _pin_order(list(reads))
    if it.fold in ("chain", "tree"):
        pins = _pin_order(sorted({p for c in it.cells for p, bits in b_reads(
            b, mod.cells[c]).items() if any(not (isinstance(x, int) and _from_members(
                mod, x, it.cells)) for x in bits)}))
    labels = {}
    if shape == "mux":
        labels = {"A": "0", "B": "1", "S": "s"}
    rows = [Row(p, labels.get(p, ""), "l") for p in pins] + [Row(p, "", "r") for p in c0.outs]
    what = symbols.WORDS.get(c0.type, c0.type.lstrip("$"))
    cap = []
    if it.fold:
        out = pattern(names) if any(names) else ""
        cap = [f"{it.fold if it.fold != 'parallel' else ''} {out}".strip()]
    elif names[0] and shape not in ("circle",):
        cap = []
    w_out = len(c0.y)
    tip = (f"{what}" + (f", {w_out} bits" if w_out > 1 else "")
           + (f"; {nmem} cells ({it.fold})" if nmem > 1 else "")
           + (f"; {line}" if line else "") + (f"; output {names[0]}" if names and names[0]
                                              and nmem == 1 else ""))
    n = Node(id=it.id, kind="op", title=what, shape=shape, glyph=glyph, badge=badge,
             lines=cap, tooltip=tip, href=f"#src-{b.name}-L{c0.line}" if c0.line else "")
    n.rows = rows
    symbols.size(n)
    return n


def _mem_order(pins: list[str]) -> list[str]:
    order = ["WR_ADDR", "WR_DATA", "WR_EN", "RD_ADDR", "RD_EN"]
    return sorted(pins, key=lambda p: (order.index(p) if p in order else 9, p))


# ── the page's data ─────────────────────────────────────────────────────────────────────


PARAMS = ("A_SIGNED", "B_SIGNED", "WIDTH", "S_WIDTH", "LUT")


def pack(bits: list[Any]) -> list[Any]:
    """A bit list with runs of consecutive bit ids written ``first, -(n-1)`` (bit ids are
    never negative): ``[5, 6, 7, 8, "0"]`` -> ``[5, -3, "0"]``. The page's script unpacks."""
    out: list[Any] = []
    i = 0
    while i < len(bits):
        b = bits[i]
        j = i
        if isinstance(b, int):
            while j + 1 < len(bits) and isinstance(bits[j + 1], int) and bits[j + 1] == bits[j] + 1:
                j += 1
        out.append(b)
        if j > i:
            out.append(-(j - i))
        i = j + 1
    return out


def unpack(packed: list[Any]) -> list[Any]:
    out: list[Any] = []
    for x in packed:
        if isinstance(x, int) and x < 0:
            first = out[-1]
            out.extend(range(first + 1, first + 1 - x))
        else:
            out.append(x)
    return out


def _packed(obj: Any) -> Any:
    """Every bit list inside the page's data, packed."""
    if isinstance(obj, list) and obj and all(isinstance(x, (int, str)) for x in obj):
        return pack(obj)
    if isinstance(obj, list):
        return [_packed(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _packed(v) for k, v in obj.items()}
    return obj


def _data(b: _Builder, dg: Diagram | dict, edge_bits: dict[str, list[list[Any]]]
          ) -> dict[str, Any]:
    """What the page's evaluator needs: the combinational cells in evaluation order, the
    sources, and the bits behind every drawn pin and edge."""
    mod = b.mod
    cells = []
    for c in logic.topo(mod):
        params = {k: c.params[k] for k in PARAMS if k in c.params and isinstance(
            c.params[k], int)}
        cells.append([c.type, params, c.ins, c.outs])
    srcs = [[s.label, s.bits, s.kind, s.trace] for s in logic.sources(mod)]
    pins: dict[str, dict[str, list[list[Any]]]] = {}
    nodes = dg.nodes if isinstance(dg, Diagram) else []
    for n in nodes:
        if n.kind == "port":
            p = mod.port(n.title)
            if p is not None:
                pins[n.id] = {"_": [p.bits]}
            continue
        if not n.id.startswith("op:"):
            if n.id.startswith("join:"):
                y = next((c.bits for c in b.conns if c.src == (n.id, "Y")), None)
                if y is not None:
                    pins[n.id] = {"Y": [y]}
            continue
        _kind, members = b.kinds.get(n.id, ("", []))
        if _kind in ("chain", "tree"):
            last = _root(mod, members)
            pins[n.id] = {p: [bits] for p, bits in mod.cells[last].outs.items()}
            continue
        per: dict[str, list[list[Any]]] = {}
        for cid in members:
            for p, bits in mod.cells[cid].outs.items():
                per.setdefault(p, []).append(bits)
        pins[n.id] = per
    names = {nm: bits for nm, bits in sorted(mod.names.items())
             if any(isinstance(x, int) for x in bits)}
    cells_p = [[t, prm, _packed(ins), _packed(outs)] for t, prm, ins, outs in cells]
    srcs_p = [[lbl, pack(bits), kind, tr] for lbl, bits, kind, tr in srcs]
    return {"cells": cells_p, "srcs": srcs_p, "pins": _packed(pins),
            "edges": _packed(edge_bits), "nets": _packed(names), "packed": 1}


def _root(mod: logic.Module, members: list[int]) -> int:
    mset = set(members)
    for m in members:
        c = mod.cells[m]
        readers = {int(s[0][2:]) for bits in c.outs.values() for x in bits if isinstance(x, int)
                   for s in mod.sinks.get(x, []) if s[0].startswith("c:")}
        if not readers & mset:
            return m
    return members[-1]


# ── checking the evaluator against a trace ──────────────────────────────────────────────


def check_trace(mod: logic.Module, sigs: list[Any], tests: list[Any], *, limit: int = 256
                ) -> dict[str, Any]:
    """Evaluate the module at the kept cycles of each test from the traced sources and
    compare with every traced signal the netlist names (outputs and internal nets).

    Returns ``{"compared", "cycles", "mismatches": [(test, cycle, name, evaluated,
    traced)], "sources_missing": [...]}``."""
    from . import wave

    idx = {s.path: i for i, s in enumerate(sigs)}
    srcs = logic.sources(mod)
    missing = sorted(s.label for s in srcs if s.trace not in idx)
    order = logic.topo(mod)
    names = {nm: bits for nm, bits in mod.names.items()}
    src_bits = {b for s in srcs for b in s.bits if isinstance(b, int)}
    targets = [(path, names[path]) for path in idx if path in names
               and not any(isinstance(b, int) and b in src_bits for b in names[path])]
    out: dict[str, Any] = {"compared": 0, "cycles": 0, "mismatches": [],
                           "sources_missing": missing, "signals": [p for p, _ in targets]}
    if not targets:
        return out
    for t in tests:
        changes = [wave.decode_changes(v) for v in t.vals]
        ks = [k for a, bnd in t.segs for k in range(a, bnd)][:limit]
        for k in ks:
            vals = logic.new_values(mod)
            for s in srcs:
                i = idx.get(s.trace)
                if i is None:
                    continue
                v = wave.decode_value(wave._val(changes[i], k)) if changes[i] else None
                if v is not None:
                    vals.set_word(s.bits, v)
            logic.evaluate(mod, vals, order)
            out["cycles"] += 1
            for path, bits in targets:
                traced = wave.decode_value(wave._val(changes[idx[path]], k)) \
                    if changes[idx[path]] else None
                ev = _known(vals, bits)
                if traced is None or ev is None:
                    continue
                emask, evalue = ev
                out["compared"] += 1
                if (traced & emask) != evalue:
                    out["mismatches"].append((t.name, k, path, evalue, traced & emask))
    return out


def _known(vals: logic.Values, bits: list[Any]) -> tuple[int, int] | None:
    """(mask, value) over the bits of a net the evaluator knows (constants included)."""
    mask = value = 0
    for i, b in enumerate(bits):
        if isinstance(b, int):
            v = vals.bits.get(b)
            if v is None:
                continue
            mask |= 1 << i
            value |= int(v[0]) << i
        elif b in ("0", "1"):
            mask |= 1 << i
            value |= int(b) << i
    return (mask, value) if mask else None
