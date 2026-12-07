"""SVG rendering of a placed block diagram. Colours, fonts and line styles are CSS classes
(``page.css`` defines them for the light and the dark theme), so one SVG serves both.
Line style carries meaning, never colour alone: solid is a wire, dashed passes through the
module's own combinational logic, thick is a bus, a wide pale band is an interface.
"""

from __future__ import annotations

import math
from html import escape

from .diagram import CHAR, CHAR_SMALL, LINE_H, PAD, ROW, TITLE_H, DEdge, Diagram, Node
from .layout import Placed

ARROW_L = 7.0
ARROW_W = 3.6


def _f(x: float) -> str:
    s = f"{x:.1f}"
    return s[:-2] if s.endswith(".0") else s


def _path(pts: list[tuple[float, float]]) -> str:
    if not pts:
        return ""
    out = [f"M{_f(pts[0][0])},{_f(pts[0][1])}"]
    if (len(pts) - 1) % 3 == 0:
        for k in range(1, len(pts), 3):
            (a, b), (c, d), (e, f) = pts[k], pts[k + 1], pts[k + 2]
            out.append(f"C{_f(a)},{_f(b)} {_f(c)},{_f(d)} {_f(e)},{_f(f)}")
    else:
        out += [f"L{_f(x)},{_f(y)}" for x, y in pts[1:]]
    return " ".join(out)


def _arrow(tip: tuple[float, float], frm: tuple[float, float]) -> str:
    dx, dy = tip[0] - frm[0], tip[1] - frm[1]
    d = math.hypot(dx, dy) or 1.0
    ux, uy = dx / d, dy / d
    bx, by = tip[0] - ux * ARROW_L, tip[1] - uy * ARROW_L
    px, py = -uy * ARROW_W, ux * ARROW_W
    return (f"{_f(tip[0])},{_f(tip[1])} {_f(bx + px)},{_f(by + py)} "
            f"{_f(bx - px)},{_f(by - py)}")


def _direction_point(pts: list[tuple[float, float]], end: bool) -> tuple[float, float]:
    seq = pts[::-1] if end else pts
    tip = seq[0]
    for p in seq[1:]:
        if math.hypot(p[0] - tip[0], p[1] - tip[1]) > 2:
            return p
    return (tip[0] - 1, tip[1])


def _rounded(pts: list[tuple[float, float]], r: float = 4.0) -> str:
    """An orthogonal polyline with small rounded corners."""
    if len(pts) < 3:
        return "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in pts)
    out = [f"M{_f(pts[0][0])},{_f(pts[0][1])}"]
    for k in range(1, len(pts) - 1):
        (ax, ay), (bx, by), (cx, cy) = pts[k - 1], pts[k], pts[k + 1]
        d1 = math.hypot(bx - ax, by - ay)
        d2 = math.hypot(cx - bx, cy - by)
        rr = min(r, d1 / 2, d2 / 2)
        p1 = (bx - (bx - ax) / (d1 or 1) * rr, by - (by - ay) / (d1 or 1) * rr)
        p2 = (bx + (cx - bx) / (d2 or 1) * rr, by + (cy - by) / (d2 or 1) * rr)
        out.append(f"L{_f(p1[0])},{_f(p1[1])} Q{_f(bx)},{_f(by)} {_f(p2[0])},{_f(p2[1])}")
    out.append(f"L{_f(pts[-1][0])},{_f(pts[-1][1])}")
    return " ".join(out)


def _lean_edge(pts: list[tuple[float, float]], ortho: bool) -> str:
    """A connection with no metadata (gate drawings: hundreds of one-bit wires)."""
    d = _rounded(pts) if ortho else _path(pts)
    head = _arrow(pts[-1], _direction_point(pts, True))
    return (f'<g class="edge"><path class="line" d="{d}"/>'
            f'<polygon class="head" points="{head}"/></g>')


def _edge(e: DEdge, pts: list[tuple[float, float]], label: tuple[float, float] | None,
          ortho: bool = False, short: bool = False) -> str:
    cls = ["edge"]
    if e.group:
        cls.append("iface")
    elif e.bundle > 1:
        cls.append("bundle")
    elif e.width > 1:
        cls.append("bus")
    if e.kind != "wire":
        cls.append("logic")
    cls.append("ctl" if e.ctl else "data")
    title = escape("\n".join(e.signals[:12]) + ("\n…" if len(e.signals) > 12 else ""))
    if e.text:
        title = escape(e.text + ("\n" + e.tip if e.tip else ""))
    kind = {"wire": "wire", "logic": "through logic", "mixed": "wire and through logic"}[
        e.kind]
    head = f"{e.group} interface, " if e.group else (
        f"{e.bundle} connections, " if e.bundle > 1 else "")
    bits = e.src_width if e.kind != "wire" and e.src_width else e.width
    ends = escape(f"{e.src[0]} {e.dst[0]}")
    extra = f' data-bundle="{e.id}" tabindex="0"' if e.bundle > 1 else ""
    extra += f' data-e="{e.id}" data-src="{escape(_end_path(e.src))}"'
    plural = "s" if bits != 1 else ""
    parts = [f'<g class="{" ".join(cls)}" data-ends="{ends}"{extra}><title>{head}{bits} '
             f'bit{plural}'
             f", {kind}\n{title}</title>"]
    d = _rounded(pts) if ortho else _path(pts)
    if e.group:
        parts.append(f'<path class="band" d="{d}"/>')
    parts.append(f'<path class="line" d="{d}"/>')
    head = _arrow(pts[-1], _direction_point(pts, True))
    parts.append(f'<polygon class="head" points="{head}"/>')
    if e.bidir:
        tail = _arrow(pts[0], _direction_point(pts, False))
        parts.append(f'<polygon class="head" points="{tail}"/>')
    if e.label and label:
        text = e.short if short and e.short else e.label
        parts.append(f'<text class="elabel" x="{_f(label[0])}" y="{_f(label[1] + 3)}">'
                     f"{escape(text)}</text>")
    parts.append("</g>")
    return "".join(parts)


def _end_path(end: tuple[str, str]) -> str:
    """The signal an edge starts from, as the waveform names it (``u_hist.rd_count``)."""
    nid, port = end
    kind, name = nid.split(":", 1)
    if kind == "port":
        return name if name.startswith("g:") else port
    if kind in ("reg", "mem"):
        return name
    return f"{name}.{port}"


def _text(x: float, y: float, cls: str, text: str, anchor: str = "start") -> str:
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text class="{cls}" x="{_f(x)}" y="{_f(y)}"{a}>{escape(text)}</text>'


def _clock(x: float, y: float) -> str:
    """The flip-flop clock wedge on a box's bottom edge, centred at ``x``."""
    return (f'<polyline class="clk" points="{_f(x - 5)},{_f(y)} {_f(x)},{_f(y - 6)} '
            f'{_f(x + 5)},{_f(y)}"/>')


def _node(n: Node, x: float, y: float, badges: dict[str, str]) -> str:
    if n.kind == "op":
        from . import symbols

        return symbols.render(n, x, y, href=n.href, cls=badges.get(n.id, ""))
    out: list[str] = []
    tip = escape(n.tooltip or n.title)
    if n.kind == "port":
        w, h = n.w, n.h
        tipx = 8.0
        if n.side == "l":
            pts = [(x, y), (x + w - tipx, y), (x + w, y + h / 2), (x + w - tipx, y + h),
                   (x, y + h)]
        else:
            pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x + tipx, y + h / 2)]
        poly = " ".join(f"{_f(a)},{_f(b)}" for a, b in pts)
        cls = "node port" + (" group" if n.rows else "")
        out.append(f'<g class="{cls}" data-node="{escape(n.id)}"><title>{tip}</title>')
        out.append(f'<polygon class="box" points="{poly}"/>')
        cx = x + (w - tipx) / 2 if n.side == "l" else x + tipx + (w - tipx) / 2
        if n.subtitle:
            out.append(_text(cx, y + 13, "pname", n.title, "middle"))
            out.append(_text(cx, y + 24, "psub", n.subtitle, "middle"))
        else:
            out.append(_text(cx, y + h / 2 + 4, "pname", n.title, "middle"))
        if n.subtitle and not n.rows:  # the bus value in the waveform's cycle (script)
            out.append(f'<text class="live" x="{_f(cx)}" y="{_f(y + 24)}" '
                       f'text-anchor="middle" data-live="{escape(n.title)}"></text>')
        out.append("</g>")
        return "".join(out)

    w, h = n.w, n.h
    cls = f"node {n.kind}"
    if badges.get(n.id):
        cls += " " + badges[n.id]
    link_open = f'<a href="{escape(n.href)}" class="nodelink">' if n.href else ""
    out.append(f'<g class="{cls}" data-node="{escape(n.id)}">{link_open}<title>{tip}</title>')
    if n.kind in ("mem", "libmem"):
        for k in (2, 1):
            out.append(f'<rect class="stack" x="{_f(x + 3 * k)}" y="{_f(y - 3 * k)}" '
                       f'width="{_f(w)}" height="{_f(h)}" rx="5"/>')
    rx = 3 if n.kind == "reg" else 6
    out.append(f'<rect class="box" x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" '
               f'rx="{rx}"/>')
    if n.kind == "reg":
        out.append(_text(x + w / 2, y + 16, "rname", n.title, "middle"))
        out.append(_text(x + w / 2, y + 30, "rsub", n.subtitle, "middle"))
        out.append(f'<text class="live" x="{_f(x + w / 2)}" y="{_f(y + 30)}" '
                   f'text-anchor="middle" data-live="{escape(n.title)}"></text>')
        out.append(_clock(x + w / 2, y + h))
        out.append(f'<circle class="pin" cx="{_f(x)}" cy="{_f(y + h / 2)}" r="2"/>')
        out.append(f'<circle class="pin" cx="{_f(x + w)}" cy="{_f(y + h / 2)}" r="2"/>')
        out.append("</a></g>" if n.href else "</g>")
        return "".join(out)
    ty = y + 15
    out.append(_text(x + PAD, ty, "title", n.title))
    if n.href:
        out.append(_text(x + w - 8, ty, "open", "›", "end"))
    yy = ty
    if n.subtitle:
        yy += LINE_H
        out.append(_text(x + PAD, yy, "inst", n.subtitle))
    for line in n.lines:
        yy += LINE_H
        out.append(_text(x + PAD, yy, "func", line))
    head = n.header_h()
    if n.rows:
        out.append(f'<line class="sep" x1="{_f(x)}" y1="{_f(y + head - 2)}" x2="{_f(x + w)}" '
                   f'y2="{_f(y + head - 2)}"/>')
    for r in n.rows:
        ry = y + head + r.index * ROW + ROW / 2
        px = x if r.side == "l" else x + w
        anchor = "start" if r.side == "l" else "end"
        tx = x + 7 if r.side == "l" else x + w - 7
        rcls = "port grp" if r.members else "port"
        if r.note == "unused":
            rcls += " unused"
        label = r.label
        out.append(f'<rect class="pin{" grp" if r.members else ""}" x="{_f(px - 2.5)}" '
                   f'y="{_f(ry - 2.5)}" width="5" height="5"/>')
        pieces = []
        if r.members:
            pieces.append(("gmark", "⇄ "))
        pieces.append((rcls, label))
        if r.width > 1:
            pieces.append(("pw", f" {r.width}"))
        if r.note:
            pieces.append(("pnote", f" {r.note}"))
        if anchor == "end":
            pieces = pieces  # same order, right-aligned as one text element
        spans = "".join(f'<tspan class="{c}">{escape(t)}</tspan>' for c, t in pieces)
        a = ' text-anchor="end"' if anchor == "end" else ""
        out.append(f'<text x="{_f(tx)}" y="{_f(ry + 3.8)}"{a}>{spans}'
                   + (f"<title>{escape(', '.join(r.members))}</title>" if r.members else "")
                   + "</text>")
    if n.clocked:
        out.append(_clock(x + w / 2, y + h))
    if n.share is not None:
        bw = max(2.0, (w - 2 * PAD) * n.share)
        out.append(f'<rect class="sharebg" x="{_f(x + PAD)}" y="{_f(y + h - 9)}" '
                   f'width="{_f(w - 2 * PAD)}" height="3"/>')
        out.append(f'<rect class="share" x="{_f(x + PAD)}" y="{_f(y + h - 9)}" '
                   f'width="{_f(bw)}" height="3"/>')
    out.append("</a></g>" if n.href else "</g>")
    return "".join(out)


def render(dg: Diagram, pl: Placed, *, title: str, badges: dict[str, str] | None = None,
           style: str = "", cls: str = "blk", attrs: str = "", lean: bool = False) -> str:
    badges = badges or {}
    w, h = pl.width, pl.height
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" class="{cls}"{attrs} '
             f'viewBox="0 0 {_f(w)} {_f(h)}"'
             f' width="{_f(w)}" height="{_f(h)}" role="img" aria-label="{escape(title)}">']
    if style:
        parts.append(f"<style>{style}</style>")
    parts.append(f"<title>{escape(title)}</title>")
    for label, (cx, cy, cw, ch) in pl.clusters:
        parts.append(f'<g class="scope"><rect x="{_f(cx)}" y="{_f(cy)}" width="{_f(cw)}" '
                     f'height="{_f(ch)}" rx="8"/><text class="scopelabel" x="{_f(cx + 8)}" '
                     f'y="{_f(cy + 12)}">generate {escape(label)}</text></g>')
    parts.append('<g class="edges">')
    # Control first, then through-logic, then wires on top: a shared stub reads solid.
    for e in sorted(dg.edges, key=lambda e: (not e.ctl, e.kind == "wire", bool(e.group))):
        pts = pl.paths.get(e.id)
        if pts and lean:
            parts.append(_lean_edge(pts, pl.ortho))
        elif pts:
            parts.append(_edge(e, pts, pl.labels.get(e.id), pl.ortho, e.id in pl.short))
        if e.members:
            parts.append(f'<g class="members" data-of="{e.id}">')
            for m in e.members:
                mp = pl.paths.get(m.id)
                if mp:
                    parts.append(_edge(m, mp, None, pl.ortho))
            parts.append("</g>")
    ctl = {e.id for e in dg.edges if e.ctl} | {m.id for e in dg.edges for m in e.members
                                                 if m.ctl}
    member = {m.id for e in dg.edges for m in e.members}
    for (jx, jy), ids in pl.junctions:
        if all(i in member for i in ids):
            continue  # a junction of a collapsed bundle's members
        cls = "junction ctl" if all(i in ctl for i in ids) else "junction"
        parts.append(f'<circle class="{cls}" cx="{_f(jx)}" cy="{_f(jy)}" r="2.6"/>')
    parts.append("</g><g class=\"nodes\">")
    for n in dg.nodes:
        if n.id in pl.pos:
            x, y = pl.pos[n.id]
            parts.append(_node(n, x, y, badges))
    parts.append("</g></svg>")
    return "".join(parts)


# Not used by the page (it styles diagrams from page.css); kept so a diagram can be
# exported on its own (``asp doc --svg-dir``) and checked with an SVG rasteriser.
__all__ = ["CHAR", "CHAR_SMALL", "TITLE_H", "render"]


def render_fsm(machine, pl, *, title: str) -> str:  # noqa: ANN001 (fsm.Machine, FsmPlaced)
    """A state diagram: states as rounded boxes (the reset state with a double outline
    and an arrow from a dot), transitions labelled with their condition."""
    w, h = pl.width, pl.height
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" class="blk fsm" viewBox="0 0 {_f(w)} '
           f'{_f(h)}" width="{_f(w)}" height="{_f(h)}" role="img" aria-label="{escape(title)}"'
           f' data-reg="{escape(machine.register)}">',
           f"<title>{escape(title)}</title>", '<g class="edges">']
    if pl.reset and pl.reset_path:
        rp = pl.reset_path
        out.append(f'<g class="edge reset"><path class="line" d="{_path(rp)}"/>')
        tip = pl.reset_tip or rp[-1]
        frm = rp[-1] if tip != rp[-1] else _direction_point(rp, True)
        out.append(f'<polygon class="head" points="{_arrow(tip, frm)}"/>')
        out.append(f'<circle class="rdot" cx="{_f(pl.reset[0])}" cy="{_f(pl.reset[1])}" r="4"/>'
                   f'<text class="elabel" x="{_f(pl.reset[0])}" y="{_f(pl.reset[1] - 8)}">'
                   "reset</text></g>")
    for i, t in enumerate(machine.transitions):
        pts = pl.paths[i]
        if not pts:
            continue
        loop = " loop" if t.src == t.dst else ""
        out.append(f'<g class="edge tr{loop}" data-tr="{escape(t.src)}>{escape(t.dst)}">'
                   f'<title>{escape(t.src)} → {escape(t.dst)} when '
                   f"{escape(t.condition)}</title>")
        out.append(f'<path class="line" d="{_path(pts)}"/>')
        tip = pl.tips[i] if pl.tips and pl.tips[i] else None
        frm = pts[-1] if tip else _direction_point(pts, True)
        out.append(f'<polygon class="head" points="{_arrow(tip or pts[-1], frm)}"/>')
        if pl.labels[i]:
            lx, ly = pl.labels[i]
            out.append(f'<text class="elabel cond" x="{_f(lx)}" y="{_f(ly + 3)}">'
                       f"{escape(t.condition)}</text>")
        out.append("</g>")
    out.append('</g><g class="nodes">')
    for s in machine.states:
        if s not in pl.nodes:
            continue
        x, y, nw, nh = pl.nodes[s]
        cls = "node state" + (" reset" if s == machine.reset else "")
        code = machine.codes.get(s, "")
        out.append(f'<g class="{cls}" data-state="{escape(s)}"><title>{escape(s)} = '
                   f'{len(code)}\'b{escape(code)}'
                   "</title>")
        out.append(f'<rect class="box" x="{_f(x)}" y="{_f(y)}" width="{_f(nw)}" '
                   f'height="{_f(nh)}" rx="{_f(nh / 2)}"/>')
        if s == machine.reset:
            out.append(f'<rect class="box inner" x="{_f(x + 3)}" y="{_f(y + 3)}" '
                       f'width="{_f(nw - 6)}" height="{_f(nh - 6)}" rx="{_f(nh / 2 - 3)}"/>')
        out.append(_text(x + nw / 2, y + nh / 2 + 4, "sname", s, "middle"))
        out.append("</g>")
    out.append("</g></svg>")
    return "".join(out)
