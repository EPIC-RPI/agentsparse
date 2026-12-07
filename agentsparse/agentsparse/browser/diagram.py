"""The block diagram of one module, built from its elaborated view.

Nodes: the module's ports on the boundary (inputs left, outputs right), its child
instances (module, instance name, the first sentence of their ``Function:`` tag), its
registers and its memories. Edges: the elaborated connections (``elab.Edge``). Clock and
reset nets are not drawn; the caption names who receives them. Two simplifications, both
decided by the netlist and never by prose:

- the edges between one pair of endpoints are one edge, labelled with the bus width;
- the ports of one ``Interfaces:`` group (hardware-style S2) become one row and one edge
  when every one of them connects to the same peer node, so a valid/ready/payload stream
  or a request/response port reads as one interface.

The geometry here (box sizes, row positions) is shared by the layout engines and the SVG
renderer, so a box is drawn exactly where the layout placed it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from agentsparse.hwdoc import interfaces
from agentsparse.hwdoc.elab import Design, Edge, ModuleView
from agentsparse.hwdoc.interfaces import GLOBAL  # noqa: E402,F401 - re-exported

# Geometry, in SVG user units (px). Monospaced text for names: width = CHAR * len.
CHAR = 6.62  # 11px monospace advance (DejaVu Sans Mono, Menlo: 0.6 em)
CHAR_SMALL = 5.4  # 9px monospace
CHAR_TITLE = 7.4  # 12.5px bold sans, conservative
ROW = 18.0
PAD = 10.0
TITLE_H = 20.0
LINE_H = 14.0
FUNC_CHARS = 38
FUNC_LINES = 2


@dataclass
class Row:
    port: str  # port id inside the node (a port name or ``g:<group>``)
    label: str
    side: str  # "l" or "r"
    width: int = 0  # bits (0: a group)
    note: str = ""  # "= 0" for a constant, "unused"
    members: list[str] = field(default_factory=list)  # a group's ports
    index: int = 0  # row number on its side
    y: float | None = None  # pin offset from the node's top (operator symbols), else by index


@dataclass
class Node:
    id: str
    kind: str  # "port", "inst", "mem", "reg", "libmem"
    title: str
    subtitle: str = ""
    lines: list[str] = field(default_factory=list)  # function text, wrapped
    rows: list[Row] = field(default_factory=list)
    href: str = ""  # module page this box opens
    tooltip: str = ""
    side: str = ""  # for boundary ports: "l" (input) or "r" (output)
    clocked: bool = False
    w: float = 0.0
    h: float = 0.0
    share: float | None = None  # area share in the parent, when a record gives it
    shape: str = ""  # operator symbol (symbols.py) of a ``kind == "op"`` node
    glyph: str = ""  # text inside the symbol (``+``, ``==``, ``case``)
    badge: str = ""  # a fold's count (``×8``)
    body: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # symbol box in the node

    def row(self, port: str) -> Row | None:
        return next((r for r in self.rows if r.port == port), None)

    def header_h(self) -> float:
        if self.kind in ("port", "op"):
            return 0.0
        return TITLE_H + (LINE_H if self.subtitle else 0) + LINE_H * len(self.lines) + 4

    def anchor(self, port: str) -> tuple[float, float, str]:
        """Offset of a port's attachment point from the node's top-left, and its side."""
        if self.kind == "port":
            return (self.w if self.side == "l" else 0.0), self.h / 2, \
                ("r" if self.side == "l" else "l")
        if self.kind == "reg":
            return (0.0 if port == "d" else self.w), self.h / 2, ("l" if port == "d" else "r")
        r = self.row(port)
        if r is None:
            return self.w / 2, self.h / 2, "r"
        if r.y is not None:
            return (0.0 if r.side == "l" else self.w), r.y, r.side
        y = self.header_h() + r.index * ROW + ROW / 2
        return (0.0 if r.side == "l" else self.w), y, r.side


@dataclass
class DEdge:
    id: str
    src: tuple[str, str]  # (node, port id)
    dst: tuple[str, str]
    width: int
    kind: str  # wire, logic, mixed
    bidir: bool = False
    group: str = ""  # interface name when it carries a collapsed group
    signals: list[str] = field(default_factory=list)  # "src.port -> dst.port" lines
    src_width: int = 0  # width of the source signal
    bundle: int = 0  # >1: this edge stands for that many connections between two boxes
    members: list[DEdge] = field(default_factory=list)  # a bundle's own edges
    ctl: bool = False  # control: a one-bit source, or a state register (see _classify)
    text: str = ""  # an explicit label (operator view: the signal's name or slice)
    tip: str = ""  # an explicit tooltip line (operator view)

    @property
    def short(self) -> str:
        """The label without its width (``mag_a`` for ``mag_a /8``), tried when the full
        label finds no place."""
        return self.text.split(" /")[0] if " /" in self.text else ""

    @property
    def label(self) -> str:
        if self.text:
            return self.text
        if self.bundle > 1:
            return f"{self.bundle} signals"
        """The bits a wire carries. Edges through logic are not labelled: their sink may
        be wider than the source (a counter), and in a state machine the labels crowd."""
        if self.group or self.kind != "wire":
            return ""  # an edge through logic: thickness says bus, the tooltip says width
        return str(self.width) if self.width > 1 else ""


@dataclass
class Diagram:
    module: str
    nodes: list[Node]
    edges: list[DEdge]
    globals_note: str = ""
    warnings: list[str] = field(default_factory=list)
    clusters: list[tuple[str, list[str]]] = field(default_factory=list)  # generate scopes

    @property
    def control_count(self) -> int:
        return sum(1 for e in self.edges if e.ctl)

    def node(self, nid: str) -> Node:
        return next(n for n in self.nodes if n.id == nid)


def first_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    m = re.search(r"(?<=[a-z0-9)\]])[.:;](\s|$)", text)
    return (text[:m.start()] if m else text).strip()


def wrap(text: str, width: int, lines: int) -> list[str]:
    words, out, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) <= width:
            cur = f"{cur} {w}".strip()
            continue
        out.append(cur)
        cur = w
        if len(out) == lines:
            break
    if len(out) < lines and cur:
        out.append(cur)
        cur = ""
    if (cur or len(" ".join(out)) < len(text)) and out:
        last = out[-1]
        out[-1] = (last[:width - 1].rstrip() if len(last) >= width else last) + "…"
    return [line for line in out if line]


def _port_label(name: str, width: int) -> str:
    return name


def is_library(view: ModuleView | None) -> bool:
    return bool(view and view.file and "harness/lib/rtl/" in view.file.replace("\\", "/"))


def memory_shape(view: ModuleView | None) -> str:
    """``depth × width`` of a library memory, from its elaborated memory or array."""
    if view is None:
        return ""
    if view.memories:
        m = view.memories[0]
        return f"{m.depth} × {m.width}"
    arrays = [r for r in view.registers if r.count > 1]
    if arrays:
        return f"{arrays[0].count} × {arrays[0].width}"
    return ""


def build(design: Design, key: str, headers: dict[str, dict[str, Any]],
          share: dict[str, float] | None = None) -> Diagram:
    view = design.modules[key]
    own_hdr = headers.get(view.name, {})
    nodes: dict[str, Node] = {}
    warnings: list[str] = []
    glob_dst: dict[str, set[str]] = {}

    # Boundary.
    for p in view.ports:
        if GLOBAL.match(p.name):
            continue
        side = "l" if p.direction == "input" else "r"
        nodes[f"port:{p.name}"] = Node(
            id=f"port:{p.name}", kind="port", title=p.name, side=side,
            subtitle=str(p.width) if p.width > 1 else "",
            tooltip=f"{p.direction} {p.name}" + (f" [{p.width - 1}:0]" if p.width > 1 else ""))

    # Instances.
    for inst in view.instances:
        child = design.modules.get(inst.key)
        hdr = headers.get(inst.module, {})
        lib = is_library(child)
        shape = memory_shape(child) if lib else ""
        kind = "libmem" if lib and shape else "inst"
        n = Node(id=f"inst:{inst.name}", kind=kind, title=inst.module,
                 subtitle=inst.name + (f"  {shape}" if shape else ""),
                 lines=[] if kind == "libmem" else wrap(first_sentence(hdr.get("function", "")),
                                                        FUNC_CHARS, FUNC_LINES),
                 href=f"#m-{inst.module}", tooltip=hdr.get("function", ""))
        n.clocked = bool(child and any(GLOBAL.match(p.name) and p.name.startswith("clk")
                                       for p in child.ports))
        if share and inst.name in share:
            n.share = share[inst.name]
        rows = []
        for p in child.ports if child else []:
            if GLOBAL.match(p.name):
                continue
            note = ""
            if p.name in inst.consts:
                note = f"= {inst.consts[p.name]}"
            elif p.name in inst.unused:
                note = "unused"
            rows.append(Row(p.name, _port_label(p.name, p.width),
                            "l" if p.direction == "input" else "r", p.width, note))
        n.rows = rows
        nodes[n.id] = n

    # Registers and memories.
    for r in view.registers:
        dims = f"{r.count} × {r.width}b" if r.count > 1 else f"{r.width}b"
        rst = f"rst {r.reset}" if r.reset is not None else "no reset"
        if r.latch:
            rst = "LATCH"
        nodes[f"reg:{r.name}"] = Node(
            id=f"reg:{r.name}", kind="reg", title=r.name, subtitle=f"{dims} · {rst}",
            rows=[Row("d", "", "l"), Row("q", "", "r")], clocked=not r.latch,
            tooltip=f"register {r.name}: {dims}, {r.reset_kind} reset"
                    + (f" to {r.reset}" if r.reset is not None else "")
                    + (", enable" if r.enable else ""))
    for m in view.memories:
        nodes[f"mem:{m.name}"] = Node(
            id=f"mem:{m.name}", kind="mem", title=m.name, subtitle=f"{m.depth} × {m.width}",
            rows=[Row("wr", "wr", "l"), Row("rd", "rd", "l"), Row("rd_data", "rd_data", "r")],
            clocked=True, tooltip=f"memory {m.name}: {m.depth} words of {m.width} bits")

    # Edges without clock and reset.
    raw: list[Edge] = []
    for e in view.edges:
        if (GLOBAL.match(e.src[1]) and e.src[0].startswith(("port:", "inst:"))) or (
                GLOBAL.match(e.dst[1]) and e.dst[0].startswith(("port:", "inst:"))):
            dst = e.dst[1] if e.dst[0].startswith("port:") else e.dst[0].split(":", 1)[1]
            glob_dst.setdefault(_fmt(e.src), set()).add(dst)
            continue
        if e.src[0] not in nodes or e.dst[0] not in nodes:
            continue
        raw.append(e)

    groups = _collapse(view, design, headers, nodes, raw, warnings)
    edges = _merge(raw, groups, nodes)
    for de in edges:
        if not de.group:
            de.src_width = _width_of(view, design, de.src)
    _classify(edges, view)
    if len(edges) > BUNDLE_ABOVE:
        edges = _bundle(edges, nodes)
    _finish_rows(nodes)
    for n in nodes.values():
        size(n)
    note = "; ".join(f"{src} → " + ", ".join(sorted(dsts)) for src, dsts in
                     sorted(glob_dst.items()))
    from agentsparse.hwdoc.check import interface_warnings

    warnings += interface_warnings(view, own_hdr)
    ordered = sorted(nodes.values(), key=_node_order)
    return Diagram(view.name, ordered, edges, note, warnings, _scopes(view, nodes))


GEN_SCOPE = re.compile(r"^(?P<scope>[A-Za-z_]\w*)\[\d+\]\.")


def _scopes(view: ModuleView, nodes: dict[str, Node]) -> list[tuple[str, list[str]]]:
    """Instances made by one generate loop (``g_lane[0].u_lane``, ``g_lane[1].u_lane``):
    drawn inside one frame labelled with the scope and its index range."""
    scopes: dict[str, list[tuple[int, str]]] = {}
    for inst in view.instances:
        m = GEN_SCOPE.match(inst.name)
        nid = f"inst:{inst.name}"
        if m and nid in nodes:
            idx = int(inst.name[len(m.group("scope")) + 1:].split("]")[0])
            scopes.setdefault(m.group("scope"), []).append((idx, nid))
    out = []
    for scope, members in sorted(scopes.items()):
        if len(members) < 2:
            continue
        idx = sorted(i for i, _ in members)
        out.append((f"{scope}[{idx[0]}..{idx[-1]}]", [n for _, n in sorted(members)]))
    return out


def _classify(edges: list[DEdge], view: ModuleView) -> None:
    """Data or control, from the netlist: an interface edge is data; an edge whose source
    is a single bit (a valid, a start, a flag) or a state register (an enum-typed
    register, S7) is control; everything else (buses, through logic or not) is data."""
    fsm_regs = {f"reg:{r.name}" for r in view.registers if r.states}
    for e in edges:
        if e.group:
            e.ctl = False
        else:
            e.ctl = e.src[0] in fsm_regs or (e.src_width or e.width) <= 1


def _node_order(n: Node) -> tuple:
    rank = {"port": 0, "inst": 1, "libmem": 1, "op": 1, "mem": 2, "reg": 3}[n.kind]
    return (rank, n.id)


def _collapse(view: ModuleView, design: Design, headers: dict[str, dict[str, Any]],
              nodes: dict[str, Node], edges: list[Edge], warnings: list[str]
              ) -> dict[tuple[str, str], str]:
    """(node, port) -> group port id, for every port folded into an interface row.
    Boundary ports of one group fold into one boundary node ``port:g:<name>``."""
    mapping: dict[tuple[str, str], str] = {}
    node_alias: dict[str, str] = {}

    def peer_nodes(nid: str, ports: set[str]) -> set[str]:
        out = set()
        for e in edges:
            for a, b in ((e.src, e.dst), (e.dst, e.src)):
                if a[0] == nid and a[1] in ports:
                    out.add(node_alias.get(b[0], b[0]))
        return out

    # 1. The module's own boundary groups.
    own = headers.get(view.name, {})
    chk = interfaces.parse(own.get("interfaces", []), [p.name for p in view.ports],
                           ignore={p.name for p in view.ports if GLOBAL.match(p.name)})
    for g in chk.groups:
        members = [p for p in g.ports if f"port:{p}" in nodes]
        if len(members) < 2:
            continue
        peers: set[str] = set()
        for p in members:
            peers |= peer_nodes(f"port:{p}", {p})
        # Only towards a child: a leaf's ports into its own logic keep their widths.
        if len(peers) != 1 or not next(iter(peers)).startswith("inst:"):
            continue
        gid = f"port:g:{g.name}"
        outs = sum(1 for p in members if nodes[f"port:{p}"].side == "r")
        side = "r" if outs * 2 >= len(members) else "l"
        nodes[gid] = Node(id=gid, kind="port", title=g.name, side=side,
                          subtitle=f"{len(members)} signals", tooltip=g.text)
        nodes[gid].rows = [Row(p, p, side) for p in members]
        for p in members:
            node_alias[f"port:{p}"] = gid
            mapping[(f"port:{p}", p)] = gid
            del nodes[f"port:{p}"]

    # 1b. Boundary ports a child's group owns: when every port of a child's interface
    # group connects to boundary ports only, and those boundary ports connect to nothing
    # else, the boundary ports fold into one boundary interface named after the child's
    # group (a wrapper that passes an AXI bundle straight through).
    for inst in view.instances:
        nid = f"inst:{inst.name}"
        child = design.modules.get(inst.key)
        if nid not in nodes or child is None:
            continue
        hdr = headers.get(inst.module, {})
        chk = interfaces.parse(hdr.get("interfaces", []), [p.name for p in child.ports],
                               ignore={p.name for p in child.ports if GLOBAL.match(p.name)})
        for g in chk.groups:
            members = set(g.ports)
            bports: set[str] = set()
            ok = True
            for e in edges:
                for a, b in ((e.src, e.dst), (e.dst, e.src)):
                    if a[0] == nid and a[1] in members:
                        if b[0].startswith("port:") and b[0] in nodes and \
                                b[0] not in node_alias:
                            bports.add(b[0])
                        else:
                            ok = False
            if not ok or len(bports) < 2:
                continue
            for e in edges:
                for a, b in ((e.src, e.dst), (e.dst, e.src)):
                    if a[0] in bports and not (b[0] == nid and b[1] in members):
                        ok = False
            gid = f"port:g:{g.name}"
            if not ok or gid in nodes:
                continue
            names = sorted(b.split(":", 1)[1] for b in bports)
            outs = sum(1 for b in bports if nodes[b].side == "r")
            side = "r" if outs * 2 >= len(bports) else "l"
            nodes[gid] = Node(id=gid, kind="port", title=_boundary_name(names, g.name),
                              side=side, subtitle=f"{len(names)} signals",
                              tooltip="boundary ports of the child's interface " + g.name
                              + ": " + ", ".join(names))
            nodes[gid].rows = [Row(n, n, side) for n in names]
            for b in bports:
                node_alias[b] = gid
                mapping[(b, b.split(":", 1)[1])] = gid
                del nodes[b]

    # 2. Child interface groups: a group folds when, with every other folded group
    # applied, all its connections end at one endpoint (one port, one folded group, or one
    # boundary interface). Candidates that fail are dropped until the set is stable.
    cands: dict[tuple[str, str], tuple[list[str], str, str]] = {}
    for inst in view.instances:
        nid = f"inst:{inst.name}"
        child = design.modules.get(inst.key)
        if nid not in nodes or child is None:
            continue
        hdr = headers.get(inst.module, {})
        chk = interfaces.parse(hdr.get("interfaces", []), [p.name for p in child.ports],
                               ignore={p.name for p in child.ports if GLOBAL.match(p.name)})
        for g in chk.groups:
            members = [p for p in g.ports if nodes[nid].row(p)]
            connected = [p for p in members if peer_nodes(nid, {p})]
            if len(members) < 2 or len(connected) < 2:
                continue
            if len(peer_nodes(nid, set(members))) != 1:
                continue
            cands[(nid, g.name)] = (members, f"g:{g.name}", g.text)

    def endpoint(e: tuple[str, str], accepted: dict[tuple[str, str], str]) -> tuple[str, str]:
        if e[0] in node_alias:
            return node_alias[e[0]], "_"
        return e[0], accepted.get(e, e[1])

    while True:
        accepted = {(nid, p): pid for (nid, _), (ms, pid, _) in cands.items() for p in ms}
        drop = []
        for (nid, gname), (ms, _, _) in cands.items():
            ends = set()
            for e in edges:
                for a, b in ((e.src, e.dst), (e.dst, e.src)):
                    if a[0] == nid and a[1] in ms:
                        ends.add(endpoint(b, accepted))
            if len(ends) != 1:
                drop.append((nid, gname))
        if not drop:
            break
        for k in drop:
            del cands[k]
    for (nid, gname), (members, port_id, _text) in sorted(cands.items()):
        n = nodes[nid]
        outs = sum(1 for p in members if n.row(p) and n.row(p).side == "r")
        side = "r" if outs * 2 >= len(members) else "l"
        first = min(n.rows.index(n.row(p)) for p in members)
        keep = [r for r in n.rows if r.port not in members]
        keep.insert(min(first, len(keep)), Row(port_id, gname, side, 0, "", members))
        n.rows = keep
        for p in members:
            mapping[(nid, p)] = port_id
    # boundary node ports map to the group node, port id = group port
    for (nid, p), target in list(mapping.items()):
        if nid.startswith("port:") and target.startswith("port:g:"):
            mapping[(nid, p)] = target
    return mapping


BUNDLE_ABOVE = 40  # edges in a diagram before parallel connections are bundled
BUNDLE_MIN = 3  # connections between one pair of boxes that make a bundle


def _bundle(edges: list[DEdge], nodes: dict[str, Node]) -> list[DEdge]:
    """In a dense diagram, draw the plain connections between one pair of boxes (three or
    more, same direction) as one edge labelled with their count; it attaches to the first
    of the rows involved at each end, and its tooltip and the connection table list them
    all."""
    pairs: dict[tuple[str, str, bool], list[DEdge]] = {}
    for e in edges:
        if not e.group and e.src[0] != e.dst[0]:
            pairs.setdefault((e.src[0], e.dst[0], e.ctl), []).append(e)
    out = [e for e in edges if e.group or e.src[0] == e.dst[0]]
    for _pair, grp in sorted(pairs.items()):
        if len(grp) < BUNDLE_MIN:
            out += grp
            continue

        def order(node: str, port: str) -> int:
            r = nodes[node].row(port)
            return r.index if r else 0

        # Draw it in the direction most of its bits flow.
        fwd = sum(e.width for e in grp if e.src[0] == _pair[0])
        back = sum(e.width for e in grp if e.src[0] != _pair[0])
        head = _pair[0] if fwd >= back else _pair[1]
        same = [e for e in grp if e.src[0] == head] or grp
        first_s = min(same, key=lambda e: order(*e.src)).src
        first_d = min(same, key=lambda e: order(*e.dst)).dst
        kinds = {e.kind for e in grp}
        kind = "wire" if kinds == {"wire"} else "logic" if "wire" not in kinds else "mixed"
        out.append(DEdge(min(grp, key=lambda e: int(e.id[1:])).id, first_s, first_d,
                         sum(e.width for e in grp), kind, bidir=bool(fwd and back),
                         signals=sorted(x for e in grp for x in e.signals),
                         bundle=sum(max(1, len(e.signals)) for e in grp),
                         members=sorted(grp, key=lambda e: int(e.id[1:])), ctl=_pair[2]))
    out.sort(key=lambda e: int(e.id[1:]))
    return out


def _boundary_name(names: list[str], fallback: str) -> str:
    prefix = interfaces._common_prefix(names) if len(names) > 1 else ""
    return prefix + "_*" if len(prefix) >= 2 else fallback


def _merge(edges: list[Edge], mapping: dict[tuple[str, str], str],
           nodes: dict[str, Node]) -> list[DEdge]:
    def end(e: tuple[str, str]) -> tuple[str, str]:
        t = mapping.get(e)
        if t is None:
            return e
        if t.startswith("port:g:"):
            return t, "_"
        return e[0], t

    merged: dict[tuple, dict[str, Any]] = {}
    for e in edges:
        s, d = end(e.src), end(e.dst)
        grouped = s[1].startswith("g:") or d[1].startswith("g:") or s[0].startswith(
            "port:g:") or d[0].startswith("port:g:")
        key = tuple(sorted((s, d))) if grouped else (s, d)
        m = merged.setdefault(key, {"dirs": set(), "width": 0, "kinds": set(), "sig": [],
                                    "grouped": grouped, "fwd": None})
        m["dirs"].add((s, d))
        m["width"] += e.width
        m["kinds"].add(e.kind)
        m["sig"].append(f"{_fmt(e.src)} → {_fmt(e.dst)}")
    out = []
    for i, (_key, m) in enumerate(sorted(merged.items(), key=lambda kv: kv[0])):
        dirs = sorted(m["dirs"])
        s, d = _orient(dirs, nodes) if m["grouped"] else dirs[0]
        kinds = m["kinds"]
        kind = "wire" if kinds == {"wire"} else "logic" if "wire" not in kinds else "mixed"
        group = ""
        if m["grouped"]:
            group = s[1][2:] if s[1].startswith("g:") else d[1][2:] if d[1].startswith(
                "g:") else nodes[s[0] if s[0].startswith("port:g:") else d[0]].title
        out.append(DEdge(f"e{i}", s, d, m["width"], kind, bidir=len(dirs) > 1, group=group,
                         signals=sorted(m["sig"])))
    return out


def _width_of(view: ModuleView, design: Design, end: tuple[str, str]) -> int:
    nid, port = end
    kind, name = nid.split(":", 1)
    if kind == "port":
        p = view.port(port)
        return p.width if p else 0
    if kind == "reg":
        r = next((r for r in view.registers if r.name == name), None)
        return r.width * r.count if r else 0
    if kind == "mem":
        m = next((m for m in view.memories if m.name == name), None)
        return m.width if m else 0
    inst = next((i for i in view.instances if i.name == name), None)
    child = design.modules.get(inst.key) if inst else None
    p = child.port(port) if child else None
    return p.width if p else 0


def _fmt(end: tuple[str, str]) -> str:
    nid, port = end
    kind, name = nid.split(":", 1)
    if kind == "port":
        return port
    if kind == "reg":
        return name
    return f"{name}.{port}"


def _orient(dirs: list[tuple[tuple[str, str], tuple[str, str]]],
            nodes: dict[str, Node]) -> tuple[tuple[str, str], tuple[str, str]]:
    """Draw a two-way interface edge from the end whose row is on its right side."""
    s, d = dirs[0]

    def side(e: tuple[str, str]) -> str:
        n = nodes.get(e[0])
        if n is None:
            return "r"
        if n.kind == "port":
            return "r" if n.side == "l" else "l"
        r = n.row(e[1])
        return r.side if r else "r"

    if side(s) == "l" and side(d) == "r":
        return d, s
    return s, d


def _finish_rows(nodes: dict[str, Node]) -> None:
    for n in nodes.values():
        for side in ("l", "r"):
            for k, r in enumerate([r for r in n.rows if r.side == side]):
                r.index = k


def size(n: Node) -> None:
    if n.kind == "port":
        n.w = float(round(max(48.0, CHAR * len(n.title) + 2 * PAD + 10,
                              CHAR_SMALL * len(n.subtitle) + 2 * PAD + 10)))
        n.h = 24.0 if not n.subtitle else 30.0
        return
    left = [r for r in n.rows if r.side == "l"]
    right = [r for r in n.rows if r.side == "r"]

    def row_w(r: Row) -> float:
        extra = CHAR_SMALL * (len(str(r.width)) + 1) if r.width > 1 else 0
        note = CHAR_SMALL * (len(r.note) + 1) if r.note else 0
        mark = CHAR * 2 if r.members else 0
        return CHAR * len(r.label) + extra + note + mark

    lw = max((row_w(r) for r in left), default=0)
    rw = max((row_w(r) for r in right), default=0)
    body = lw + rw + (3 * PAD if lw and rw else PAD)
    head = max(CHAR_TITLE * len(n.title), CHAR * len(n.subtitle),
               max((CHAR * 0.92 * len(x) for x in n.lines), default=0))
    if n.kind == "reg":
        n.w = max(64.0, head + 2 * PAD)
    else:
        n.w = max(90.0, body + 2 * PAD, head + 2 * PAD)
    n.w = float(round(n.w))
    rows = max(len(left), len(right), 1 if n.kind == "reg" else 0)
    n.h = n.header_h() + rows * ROW + (6 if rows else 4)
    if n.kind == "reg":
        n.h = TITLE_H + LINE_H + 10
