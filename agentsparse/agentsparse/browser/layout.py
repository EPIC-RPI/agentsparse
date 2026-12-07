"""Placement of a block diagram: Graphviz ``dot`` when the site has it, else a plain
layered layout written here. Either way the result is coordinates; the SVG is drawn by
``svg.py`` with the page's own styles, so both engines give the same look.

``dot`` gets every node as an HTML table of fixed-size cells with the geometry of
``diagram.size``, one cell per port row, so its port positions are the ones the renderer
draws. Its spline control points are used as they come.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field

from .diagram import CHAR_SMALL, ROW, Diagram, Node

MARGIN = 16.0


@dataclass
class Placed:
    width: float
    height: float
    pos: dict[str, tuple[float, float]]  # node id -> top-left
    paths: dict[str, list[tuple[float, float]]]  # edge id -> cubic Bezier points (3n+1)
    labels: dict[str, tuple[float, float]] = field(default_factory=dict)  # edge id -> centre
    engine: str = ""
    clusters: list[tuple[str, tuple[float, float, float, float]]] = field(
        default_factory=list)  # (label, x, y, w, h) of each generate scope
    ortho: bool = False  # paths are orthogonal polylines (route.py), not Bezier points
    junctions: list[tuple[tuple[float, float], list[str]]] = field(default_factory=list)
    short: set[str] = field(default_factory=set)  # edges labelled with their short form


def dot_binary() -> str | None:
    try:
        from agentsparse.hwtools.site import tool_path

        found = tool_path("dot")
    except Exception:
        found = None
    return found or shutil.which("dot") or (shutil.which("dot", path="/usr/bin"))


RANKSEP = 0.75  # inches between columns, before the router asks for more
# State diagrams keep curved transitions: Graphviz's splines=ortho detaches the condition
# labels from their edges and stacks self-loops into boxes (tried on topk_select, rejected).
FSM_ORTHO = False


def place(dg: Diagram, engine: str = "auto", *, ortho: bool = True,
          ranksep: float = RANKSEP) -> Placed:
    """Place the boxes and route the connections: orthogonally (route.py) by default,
    else with Graphviz's splines (``ortho=False``)."""
    if engine in ("auto", "dot"):
        binary = dot_binary()
        if binary:
            try:
                pl = _dot(dg, binary, labels=not ortho, ranksep=ranksep)
                if not ortho:
                    return pl
                r = _ortho(dg, pl)
                if r.need > 0:  # a channel too narrow for its tracks: widen and redo
                    pl = _dot(dg, binary, labels=False, ranksep=ranksep + r.need / 72 + 0.1)
                    r = _ortho(dg, pl)
                return _apply(pl, r)
            except (ValueError, KeyError, OSError):
                if engine == "dot":
                    raise
        elif engine == "dot":
            raise RuntimeError("Graphviz dot not found")
    pl = layered(dg)
    return _apply(pl, _ortho(dg, pl)) if ortho else pl


def _ortho(dg: Diagram, pl: Placed):  # noqa: ANN202 (route.Routed)
    from . import route

    nodes = {n.id: n for n in dg.nodes}
    reqs = []
    members = [m for b in dg.edges for m in b.members]
    for e in [*dg.edges, *members]:
        s, d = nodes[e.src[0]], nodes[e.dst[0]]
        sx, sy = _anchor(nodes, pl.pos, e.src)
        dx, dy = _anchor(nodes, pl.pos, e.dst)
        _, _, sside = s.anchor(e.src[1])
        _, _, dside = d.anchor(e.dst[1])
        lw = len(e.label) * CHAR_SMALL + 4 if e.label and e not in members else 0.0
        sw = len(e.short) * CHAR_SMALL + 4 if e.text and e.short and e not in members else 0.0
        reqs.append(route.Request(e.id, (sx, sy), sside, (dx, dy), dside,
                                  f"{e.src[0]}|{e.src[1]}", f"{e.dst[0]}|{e.dst[1]}", lw,
                                  e.label if e.text else "", sw))
    boxes = [(pl.pos[n.id][0], pl.pos[n.id][1], pl.pos[n.id][0] + n.w, pl.pos[n.id][1] + n.h)
             for n in dg.nodes if n.id in pl.pos]
    return route.route(reqs, boxes)


def _apply(pl: Placed, r) -> Placed:  # noqa: ANN001 (route.Routed)
    """Use the router's paths; shift everything so lanes above or left fit the canvas."""
    x0, y0, x1, y1 = r.bounds
    dx = max(0.0, MARGIN - x0)
    dy = max(0.0, MARGIN - y0)

    def sh(p: tuple[float, float]) -> tuple[float, float]:
        return (round(p[0] + dx, 1), round(p[1] + dy, 1))

    pl.pos = {k: sh(v) for k, v in pl.pos.items()}
    pl.paths = {k: [sh(p) for p in v] for k, v in r.paths.items()}
    pl.labels = {k: sh(v) for k, v in r.labels.items()}
    pl.junctions = [(sh(p), ids) for p, ids in r.junctions]
    pl.short = set(r.short)
    pl.clusters = [(lbl, (cx + dx, cy + dy, cw, ch)) for lbl, (cx, cy, cw, ch) in pl.clusters]
    ends = [x1 + dx] + [cx + cw for _, (cx, _, cw, _) in pl.clusters]  # clusters shifted
    bottoms = [y1 + dy] + [cy + ch for _, (_, cy, _, ch) in pl.clusters]
    pl.width = max(ends) + MARGIN
    pl.height = max(bottoms) + MARGIN
    pl.ortho = True
    return pl


# ── Graphviz ────────────────────────────────────────────────────────────────────────────


def _pt(x: float) -> str:
    return f"{x:.2f}"


def _cell(port: str | None, w: float, h: float, colspan: int = 1) -> str:
    attr = f' PORT="{port}"' if port else ""
    span = f' COLSPAN="{colspan}"' if colspan > 1 else ""
    return (f'<TD{attr}{span} FIXEDSIZE="TRUE" WIDTH="{round(w)}" '
            f'HEIGHT="{max(1, round(h))}"></TD>')


def _ids(n: Node) -> dict[str, str]:
    return {r.port: f"{r.side}{r.index}" for r in n.rows}


def _table(n: Node) -> str:
    if n.kind in ("port", "op"):
        return ('<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0"><TR>'
                + _cell("p", n.w, n.h) + "</TR></TABLE>")
    if n.kind == "reg":
        return ('<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0"><TR>'
                + _cell("l0", n.w / 2, n.h) + _cell("r0", n.w / 2, n.h) + "</TR></TABLE>")
    left = [r for r in n.rows if r.side == "l"]
    right = [r for r in n.rows if r.side == "r"]
    rows = max(len(left), len(right))
    head = n.header_h()
    out = ['<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0">',
           "<TR>" + _cell(None, n.w, head, 2) + "</TR>"]
    for k in range(rows):
        out.append("<TR>" + _cell(f"l{k}" if k < len(left) else None, n.w / 2, ROW)
                   + _cell(f"r{k}" if k < len(right) else None, n.w / 2, ROW) + "</TR>")
    rest = n.h - head - rows * ROW
    if rest >= 1:
        out.append("<TR>" + _cell(None, n.w, rest, 2) + "</TR>")
    out.append("</TABLE>")
    return "".join(out)


def to_dot(dg: Diagram, *, labels: bool = True, ranksep: float = RANKSEP
           ) -> tuple[str, dict[str, str]]:
    names = {n.id: f"n{k}" for k, n in enumerate(dg.nodes)}
    lines = ["digraph G {",
             f'  graph [rankdir=LR, nodesep=0.28, ranksep={ranksep:.2f}, splines=true, '
             'newrank=true,'
             ' pad=0, margin=0, fontname="DejaVu Sans Mono", fontsize=9];',
             '  node [shape=plain, fontname="DejaVu Sans Mono", fontsize=9];',
             '  edge [fontname="DejaVu Sans Mono", fontsize=9, arrowsize=0.6, '
             'arrowhead=normal];']
    clustered = {nid for _, members in dg.clusters for nid in members}
    for n in dg.nodes:
        if n.id not in clustered:
            lines.append(f'  {names[n.id]} [label=<{_table(n)}>];')
    for k, (_label, members) in enumerate(dg.clusters):
        lines.append(f'  subgraph cluster_{k} {{ id="c{k}"; label=""; margin=14; '
                     'style=invis;')
        for nid in members:
            lines.append(f'    {names[nid]} [label=<{_table(dg.node(nid))}>];')
        lines.append("  }")
    ins = [names[n.id] for n in dg.nodes if n.kind == "port" and n.side == "l"]
    outs = [names[n.id] for n in dg.nodes if n.kind == "port" and n.side == "r"]
    if ins:
        lines.append("  { rank=source; " + "; ".join(ins) + "; }")
    if outs:
        lines.append("  { rank=sink; " + "; ".join(outs) + "; }")
    nodes = {n.id: n for n in dg.nodes}
    for e in dg.edges:
        t, h = nodes[e.src[0]], nodes[e.dst[0]]
        tp, ts = _port_ref(t, e.src[1])
        hp, hs = _port_ref(h, e.dst[1])
        attrs = [f'id="{e.id}"']
        if e.label and labels:
            attrs.append(f'label="{e.label}"')
        if e.bidir:
            attrs.append("dir=both")
        if e.ctl:
            attrs.append("weight=0, minlen=0")  # data flow sets the left-to-right order
        elif e.width > 1 or e.group:
            attrs.append("weight=3")
        lines.append(f"  {names[t.id]}:{tp}:{ts} -> {names[h.id]}:{hp}:{hs} "
                     f"[{', '.join(attrs)}];")
        for m in e.members:  # routed for the bundle's in-place expansion, not placed by
            mt, mh = nodes[m.src[0]], nodes[m.dst[0]]
            mtp, mts = _port_ref(mt, m.src[1])
            mhp, mhs = _port_ref(mh, m.dst[1])
            lines.append(f"  {names[mt.id]}:{mtp}:{mts} -> {names[mh.id]}:{mhp}:{mhs} "
                         f'[id="{m.id}", constraint=false, style=invis];')
    lines.append("}")
    return "\n".join(lines) + "\n", names


def _port_ref(n: Node, port: str) -> tuple[str, str]:
    if n.kind == "port":
        return "p", ("e" if n.side == "l" else "w")
    if n.kind == "op":  # one cell: the router attaches the pins, dot only places the box
        r = n.row(port)
        return "p", ("w" if r is None or r.side == "l" else "e")
    if n.kind == "reg":
        return ("l0", "w") if port == "d" else ("r0", "e")
    ids = _ids(n)
    pid = ids.get(port)
    if pid is None:
        return "l0" if n.rows else "p", "w"
    return pid, ("w" if pid.startswith("l") else "e")


def _points(text: str) -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a, b in (p.split(",")[:2] for p in text.split())]


def _dot(dg: Diagram, binary: str, *, labels: bool = True, ranksep: float = RANKSEP
         ) -> Placed:
    src, names = to_dot(dg, labels=labels, ranksep=ranksep)
    from agentsparse.hwtools import launch

    proc = launch.tool("dot", ["-y", "-Tjson"], exe=binary, input=src, timeout=120)
    if proc.returncode != 0:
        raise ValueError((proc.stderr or proc.why())[-500:])
    data = json.loads(proc.stdout)
    a, b, c, d = (float(v) for v in data["bb"].split(","))
    x0, y0, x1, y1 = min(a, c), min(b, d), max(a, c), max(b, d)  # -y flips the bb's y
    by_name = {v: k for k, v in names.items()}
    nodes = {n.id: n for n in dg.nodes}
    pos: dict[str, tuple[float, float]] = {}
    for obj in data.get("objects", []):
        nid = by_name.get(obj.get("name"))
        if nid is None or "pos" not in obj:
            continue
        cx, cy = (float(v) for v in obj["pos"].split(","))
        n = nodes[nid]
        pos[nid] = (cx - n.w / 2 - x0 + MARGIN, cy - n.h / 2 - y0 + MARGIN)
    paths: dict[str, list[tuple[float, float]]] = {}
    labels: dict[str, tuple[float, float]] = {}
    for e in data.get("edges", []):
        eid = e.get("id")
        if not eid or "pos" not in e:
            continue
        pts = []
        for tok in e["pos"].split():
            if tok.startswith(("e,", "s,")):
                continue
            x, y = (float(v) for v in tok.split(",")[:2])
            pts.append((x - x0 + MARGIN, y - y0 + MARGIN))
        paths[eid] = pts
        if "lp" in e:
            lx, ly = (float(v) for v in e["lp"].split(","))
            labels[eid] = (lx - x0 + MARGIN, ly - y0 + MARGIN)
    clusters = []
    for obj in data.get("objects", []):
        cid = str(obj.get("id", ""))
        if cid.startswith("c") and cid[1:].isdigit() and "bb" in obj:
            a, b, c, d = (float(v) for v in obj["bb"].split(","))
            label = dg.clusters[int(cid[1:])][0]
            clusters.append((label, (min(a, c) - x0 + MARGIN, min(b, d) - y0 + MARGIN,
                                     abs(c - a), abs(d - b))))
    # Snap each path's ends onto the port anchors, so the arrow touches the box edge.
    for de in [*dg.edges, *(m for b in dg.edges for m in b.members)]:
        pts = paths.get(de.id)
        if not pts:
            continue
        sx, sy = _anchor(nodes, pos, de.src)
        hx, hy = _anchor(nodes, pos, de.dst)
        _, _, sside = nodes[de.src[0]].anchor(de.src[1])
        _, _, hside = nodes[de.dst[0]].anchor(de.dst[1])
        pts[0] = (sx, sy)
        pts[-1] = (hx, hy)
        if len(pts) >= 4:  # leave and enter ports horizontally: arrowheads line up
            k = 14.0
            pts[1] = (sx + (k if sside == "r" else -k), sy)
            pts[-2] = (hx + (-k if hside == "l" else k), hy)
    return Placed(x1 - x0 + 2 * MARGIN, y1 - y0 + 2 * MARGIN, pos, paths, labels,
                  engine="dot", clusters=sorted(clusters))


def _anchor(nodes: dict[str, Node], pos: dict[str, tuple[float, float]],
            end: tuple[str, str]) -> tuple[float, float]:
    n = nodes[end[0]]
    ox, oy, _ = n.anchor(end[1])
    x, y = pos[n.id]
    return x + ox, y + oy


# ── the fallback: a plain layered layout ────────────────────────────────────────────────


def layered(dg: Diagram) -> Placed:
    """Longest-path layers (cycles broken by a depth-first search), three barycentre
    sweeps for the order within a layer, straight-ish Bezier edges between port anchors."""
    nodes = {n.id: n for n in dg.nodes}
    ids = [n.id for n in dg.nodes]
    succ: dict[str, list[str]] = {i: [] for i in ids}
    for e in dg.edges:
        if e.src[0] != e.dst[0]:
            succ[e.src[0]].append(e.dst[0])
    # Break cycles: drop back edges found by DFS in node order.
    state: dict[str, int] = {}
    fwd: dict[str, set[str]] = {i: set() for i in ids}

    def dfs(u: str) -> None:
        state[u] = 1
        for v in succ[u]:
            if state.get(v) == 1:
                continue  # back edge
            fwd[u].add(v)
            if v not in state:
                dfs(v)
        state[u] = 2

    starts = [i for i in ids if nodes[i].kind == "port" and nodes[i].side == "l"] + ids
    for i in starts:
        if i not in state:
            dfs(i)
    layer: dict[str, int] = {}

    def depth(u: str, seen: frozenset[str] = frozenset()) -> int:
        if u in layer:
            return layer[u]
        preds = [p for p in ids if u in fwd[p] and p not in seen]
        layer[u] = 0 if not preds else 1 + max(depth(p, seen | {u}) for p in preds)
        return layer[u]

    for i in ids:
        depth(i)
    inner = [i for i in ids if nodes[i].kind != "port"]
    for i in inner:
        layer[i] = max(1, layer[i])
    top = max((layer[i] for i in inner), default=0)
    for i in ids:
        n = nodes[i]
        if n.kind == "port":
            layer[i] = 0 if n.side == "l" else top + 1
    nlayers = max(layer.values(), default=0) + 1
    rows: list[list[str]] = [[i for i in ids if layer[i] == k] for k in range(nlayers)]
    rows = [r for r in rows if r]
    index = {i: k for r in rows for k, i in enumerate(r)}
    preds_all: dict[str, list[str]] = {i: [] for i in ids}
    for e in dg.edges:
        preds_all[e.dst[0]].append(e.src[0])
        preds_all[e.src[0]].append(e.dst[0])
    for _ in range(3):
        for r in rows[1:] + rows[::-1]:
            def bary(i: str) -> float:
                ps = [index[p] for p in preds_all[i] if p in index]
                return sum(ps) / len(ps) if ps else index[i]

            r.sort(key=lambda i: (bary(i), i))
            for k, i in enumerate(r):
                index[i] = k
    gap_x, gap_y = 70.0, 18.0
    pos: dict[str, tuple[float, float]] = {}
    x = MARGIN
    heights = [sum(nodes[i].h for i in r) + gap_y * (len(r) - 1) for r in rows]
    total_h = max(heights, default=0)
    for r, hh in zip(rows, heights, strict=True):
        wmax = max(nodes[i].w for i in r)
        y = MARGIN + (total_h - hh) / 2
        for i in r:
            n = nodes[i]
            pos[i] = (x + (wmax - n.w) / 2, y)
            y += n.h + gap_y
        x += wmax + gap_x
    paths: dict[str, list[tuple[float, float]]] = {}
    labels: dict[str, tuple[float, float]] = {}
    for e in [*dg.edges, *(m for b in dg.edges for m in b.members)]:
        sx, sy = _anchor(nodes, pos, e.src)
        hx, hy = _anchor(nodes, pos, e.dst)
        _, _, sside = nodes[e.src[0]].anchor(e.src[1])
        _, _, hside = nodes[e.dst[0]].anchor(e.dst[1])
        d = max(40.0, abs(hx - sx) / 2)
        c1 = (sx + (d if sside == "r" else -d), sy)
        c2 = (hx + (-d if hside == "l" else d), hy)
        paths[e.id] = [(sx, sy), c1, c2, (hx, hy)]
        labels[e.id] = ((sx + hx) / 2, (sy + hy) / 2 - 6)
    return Placed(x - gap_x + MARGIN, total_h + 2 * MARGIN, pos, paths, labels,
                  engine="layered")


# ── state diagrams ──────────────────────────────────────────────────────────────────────


@dataclass
class FsmPlaced:
    width: float
    height: float
    nodes: dict[str, tuple[float, float, float, float]]  # state -> x, y, w, h
    paths: list[list[tuple[float, float]]]  # per transition (in order), Bezier points
    labels: list[tuple[float, float] | None]
    reset: tuple[float, float] | None = None  # the reset dot
    engine: str = ""
    tips: list[tuple[float, float] | None] = field(default_factory=list)  # arrow tips
    reset_path: list[tuple[float, float]] = field(default_factory=list)
    reset_tip: tuple[float, float] | None = None


def fsm_size(name: str) -> tuple[float, float]:
    from .diagram import CHAR

    return float(round(max(64.0, CHAR * len(name) + 28))), 30.0


def place_fsm(states: list[str], edges: list[tuple[str, str, str]], reset: str | None,
              engine: str = "auto") -> FsmPlaced:
    binary = dot_binary() if engine in ("auto", "dot") else None
    if binary:
        try:
            return _dot_fsm(states, edges, reset, binary)
        except (ValueError, KeyError, OSError):
            if engine == "dot":
                raise
    return _ring_fsm(states, edges, reset)


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _dot_fsm(states: list[str], edges: list[tuple[str, str, str]], reset: str | None,
             binary: str) -> FsmPlaced:
    lines = ["digraph F {" if not FSM_ORTHO else "digraph F { graph [splines=ortho];",
             '  graph [rankdir=LR, nodesep=0.45, ranksep=0.6, pad=0, margin=0];',
             '  node [shape=box, fixedsize=true, fontname="DejaVu Sans Mono", fontsize=11];',
             '  edge [fontname="DejaVu Sans Mono", fontsize=9, arrowsize=0.6];']
    for k, s in enumerate(states):
        w, h = fsm_size(s)
        lines.append(f'  s{k} [label="", width={w / 72:.3f}, height={h / 72:.3f}];')
    if reset in states:
        lines.append('  rst [shape=point, width=0.08, label=""];')
        lines.append(f"  rst -> s{states.index(reset)} [id=\"rst\"];")
    for i, (a, b, cond) in enumerate(edges):
        lines.append(f"  s{states.index(a)} -> s{states.index(b)} [id=\"t{i}\", "
                     f"label={_q(cond)}];")
    lines.append("}")
    from agentsparse.hwtools import launch

    proc = launch.tool("dot", ["-y", "-Tjson"], exe=binary, input="\n".join(lines),
                       timeout=120)
    if proc.returncode != 0:
        raise ValueError((proc.stderr or proc.why())[-300:])
    data = json.loads(proc.stdout)
    a, b, c, d = (float(v) for v in data["bb"].split(","))
    x0, y0, x1, y1 = min(a, c), min(b, d), max(a, c), max(b, d)
    nodes: dict[str, tuple[float, float, float, float]] = {}
    rdot = None
    for obj in data.get("objects", []):
        if "pos" not in obj:
            continue
        cx, cy = (float(v) for v in obj["pos"].split(","))
        cx, cy = cx - x0 + MARGIN, cy - y0 + MARGIN
        if obj["name"] == "rst":
            rdot = (cx, cy)
            continue
        k = int(obj["name"][1:])
        w, h = fsm_size(states[k])
        nodes[states[k]] = (cx - w / 2, cy - h / 2, w, h)
    paths: list[list[tuple[float, float]]] = [[] for _ in edges]
    labels: list[tuple[float, float] | None] = [None for _ in edges]
    tips: list[tuple[float, float] | None] = [None for _ in edges]
    rpath: list[tuple[float, float]] = []
    rtip = None
    for e in data.get("edges", []):
        pts = []
        tip = None
        for tok in e.get("pos", "").split():
            x, y = (float(v) for v in tok.split(",")[-2:])
            pt = (x - x0 + MARGIN, y - y0 + MARGIN)
            if tok.startswith("e,"):
                tip = pt
            elif not tok.startswith("s,"):
                pts.append(pt)
        if e.get("id") == "rst":
            rpath, rtip = pts, tip
            continue
        i = int(e["id"][1:])
        paths[i] = pts
        tips[i] = tip
        if "lp" in e:
            lx, ly = (float(v) for v in e["lp"].split(","))
            labels[i] = (lx - x0 + MARGIN, ly - y0 + MARGIN)
    return FsmPlaced(x1 - x0 + 2 * MARGIN, y1 - y0 + 2 * MARGIN, nodes, paths, labels,
                     rdot, "dot", tips, rpath, rtip)


def _ring_fsm(states: list[str], edges: list[tuple[str, str, str]], reset: str | None
              ) -> FsmPlaced:
    """Without Graphviz: the states on a circle, transitions as gentle arcs."""
    import math

    n = max(1, len(states))
    r = 60.0 + 28.0 * n
    cx = cy = r + 60.0
    nodes = {}
    for k, s in enumerate(states):
        w, h = fsm_size(s)
        a = -math.pi / 2 + 2 * math.pi * k / n
        nodes[s] = (cx + r * math.cos(a) - w / 2, cy + r * math.sin(a) - h / 2, w, h)
    paths, labels = [], []
    for a, b, _ in edges:
        ax, ay, aw, ah = nodes[a]
        bx, by, bw, bh = nodes[b]
        p0 = (ax + aw / 2, ay + ah / 2)
        p3 = (bx + bw / 2, by + bh / 2)
        if a == b:
            p0 = (ax + aw, ay + ah / 2)
            p3 = (ax + aw - 8, ay)
            c1, c2 = (p0[0] + 30, p0[1]), (p3[0], p3[1] - 30)
        else:
            mx, my = (p0[0] + p3[0]) / 2, (p0[1] + p3[1]) / 2
            c1 = c2 = (mx + (cy - my) * 0.15, my + (mx - cx) * 0.15)
        paths.append([p0, c1, c2, p3])
        labels.append(((p0[0] + p3[0] + c1[0]) / 3, (p0[1] + p3[1] + c1[1]) / 3))
    return FsmPlaced(2 * cx, 2 * cy, nodes, paths, labels, None, "ring",
                     [None for _ in edges])
