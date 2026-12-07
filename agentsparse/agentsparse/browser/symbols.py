"""Schematic symbols for the logic views: the cell shapes of the operator and gate
netlists, their geometry (shared with the layout, so pins are where the router attaches
them) and their SVG.

Conventions (as schematic editors and netlistsvg's default skin draw them): inputs on the
left, outputs on the right; AND, OR, XOR and NOT in the distinctive IEEE shapes (a bubble
for an inverted output), a reduction as the gate with one bus input, a multiplexer as a
trapezoid with its ``0`` and ``1`` inputs marked and the select last, arithmetic and
comparison as a circle with the operator, registers as a box with a clock wedge, memories
as stacked boxes, a concatenation as a narrow bracket listing the bit ranges. Nothing here
is copied from those tools; the shapes are drawn from their geometry.
"""

from __future__ import annotations

from html import escape

from .diagram import CHAR, CHAR_SMALL, Node, Row

PIN = 16.0  # spacing between input pins
GATE_W = 36.0
CIRCLE = 30.0
CAP_H = 12.0  # one caption line under a symbol

GATE = {"$and": "and", "$or": "or", "$xor": "xor", "$xnor": "xnor", "$not": "not",
        "$pos": "buf", "$logic_and": "and", "$logic_or": "or", "$logic_not": "not",
        "$reduce_and": "and", "$reduce_or": "or", "$reduce_bool": "or", "$reduce_xor": "xor",
        "$reduce_xnor": "xnor", "$_AND_": "and", "$_OR_": "or", "$_XOR_": "xor",
        "$_XNOR_": "xnor", "$_NAND_": "nand", "$_NOR_": "nor", "$_NOT_": "not",
        "$_BUF_": "buf", "$_ANDNOT_": "and", "$_ORNOT_": "or"}
GLYPH = {"$logic_and": "&&", "$logic_or": "||", "$logic_not": "!", "$reduce_and": "&",
         "$reduce_or": "|", "$reduce_bool": "|", "$reduce_xor": "^", "$reduce_xnor": "~^",
         "$add": "+", "$sub": "−", "$mul": "×", "$div": "÷", "$mod": "%", "$divfloor": "÷",
         "$modfloor": "%", "$neg": "−", "$eq": "==", "$ne": "!=", "$eqx": "===",
         "$nex": "!==", "$lt": "<", "$le": "≤", "$gt": ">", "$ge": "≥", "$shl": "<<",
         "$sshl": "<<<", "$shr": ">>", "$sshr": ">>>", "$shift": "<>", "$pmux": "case",
         "$bmux": "bmux", "$bwmux": "bw", "$_ANDNOT_": "b̄", "$_ORNOT_": "b̄"}
CIRCLES = {"$add", "$sub", "$mul", "$div", "$mod", "$divfloor", "$modfloor", "$neg", "$eq",
           "$ne", "$eqx", "$nex", "$lt", "$le", "$gt", "$ge", "$shl", "$sshl", "$shr",
           "$sshr", "$shift"}
MUXES = {"$mux", "$pmux", "$bmux", "$bwmux", "$_MUX_", "$_NMUX_"}
WORDS = {"$add": "add", "$sub": "subtract", "$mul": "multiply", "$div": "divide",
         "$mod": "remainder", "$neg": "negate", "$eq": "equal", "$ne": "not equal",
         "$lt": "less than", "$le": "at most", "$gt": "greater than", "$ge": "at least",
         "$shl": "shift left", "$sshl": "shift left", "$shr": "shift right",
         "$sshr": "arithmetic shift right", "$mux": "2:1 multiplexer", "$pmux":
         "parallel (case) multiplexer", "$and": "bitwise AND", "$or": "bitwise OR",
         "$xor": "bitwise XOR", "$xnor": "bitwise XNOR", "$not": "bitwise NOT",
         "$logic_and": "logical AND", "$logic_or": "logical OR", "$logic_not": "logical NOT",
         "$reduce_and": "AND of all bits", "$reduce_or": "OR of all bits",
         "$reduce_bool": "OR of all bits", "$reduce_xor": "XOR of all bits (parity)",
         "$shiftx": "indexed part-select", "$pos": "buffer"}


def shape_of(ctype: str) -> tuple[str, str]:
    """(shape, glyph) for a yosys cell type."""
    if ctype in MUXES:
        return "mux", GLYPH.get(ctype, "")
    if ctype in GATE:
        return GATE[ctype], GLYPH.get(ctype, "")
    if ctype in CIRCLES:
        return "circle", GLYPH[ctype]
    if ctype == "$shiftx":
        return "box", "[+:]"
    return "box", ctype.lstrip("$").strip("_")


def _f(x: float) -> str:
    s = f"{x:.1f}"
    return s[:-2] if s.endswith(".0") else s


def size(n: Node) -> None:
    """Width, height and pin offsets of an operator node (``n.shape`` set)."""
    left = [r for r in n.rows if r.side == "l"]
    right = [r for r in n.rows if r.side == "r"]
    shape = n.shape
    nin = max(1, len(left))
    if shape in ("and", "or", "xor", "xnor", "nand", "nor", "not", "buf"):
        body_w = GATE_W if shape not in ("not", "buf") else 28.0
        body_h = max(28.0, PIN * nin + 4)
    elif shape == "circle":
        body_w = body_h = max(CIRCLE, PIN * nin)
        body_w = max(body_w, CHAR * len(n.glyph) + 14)
    elif shape == "mux":
        body_w = 26.0 if not n.glyph else max(30.0, CHAR_SMALL * len(n.glyph) + 14)
        body_h = PIN * nin + 12
    elif shape == "join":
        body_w = max(30.0, max((CHAR_SMALL * len(r.label) for r in left), default=0) + 14)
        body_h = PIN * nin + 6
    elif shape in ("reg", "mem"):
        body_w = max(64.0, CHAR * len(n.title) + 20,
                     CHAR_SMALL * len(n.subtitle) + 20,
                     max((CHAR_SMALL * len(r.label) for r in n.rows), default=0) * 2 + 24)
        body_h = max(TITLE_H_REG + PIN * max(len(left), len(right)) + 6, 44.0)
    else:  # box
        body_w = max(44.0, CHAR * len(n.glyph) + 16)
        body_h = max(28.0, PIN * nin + 6)
    cap = [line for line in n.lines if line]
    cap_w = max((CHAR_SMALL * len(c) for c in cap), default=0) + 4
    w = max(body_w + 8, cap_w)
    n.body = (round((w - body_w) / 2, 1), 0.0, body_w, body_h)
    n.w = float(round(w))
    n.h = float(round(body_h + CAP_H * len(cap) + (2 if cap else 0)))
    bx, by, bw, bh = n.body
    if shape in ("reg", "mem"):
        top = TITLE_H_REG
        for k, r in enumerate(left):
            r.y = top + PIN * k + PIN / 2
        for k, r in enumerate(right):
            r.y = top + PIN * k + PIN / 2
        return
    if len(left) == 1:
        left[0].y = bh / 2
    else:
        span = PIN * (len(left) - 1)
        y0 = (bh - span) / 2
        for k, r in enumerate(left):
            r.y = y0 + PIN * k
    for k, r in enumerate(right):
        r.y = bh / 2 + (k - (len(right) - 1) / 2) * PIN


TITLE_H_REG = 30.0


def _gate_path(shape: str, x: float, y: float, w: float, h: float) -> str:
    if shape in ("and", "nand"):
        r = h / 2
        return (f"M{_f(x)},{_f(y)} H{_f(x + w - r)} A{_f(r)},{_f(r)} 0 0 1 {_f(x + w - r)},"
                f"{_f(y + h)} H{_f(x)} Z")
    if shape in ("or", "nor", "xor", "xnor"):
        x0 = x + (5 if shape in ("xor", "xnor") else 0)
        ww = w - (x0 - x)
        return (f"M{_f(x0)},{_f(y)} Q{_f(x0 + ww * 0.62)},{_f(y)} {_f(x0 + ww)},{_f(y + h / 2)} "
                f"Q{_f(x0 + ww * 0.62)},{_f(y + h)} {_f(x0)},{_f(y + h)} "
                f"Q{_f(x0 + ww * 0.28)},{_f(y + h / 2)} {_f(x0)},{_f(y)} Z")
    # not, buf: a triangle
    tip = w - (6 if shape == "not" else 0)
    return f"M{_f(x)},{_f(y)} L{_f(x + tip)},{_f(y + h / 2)} L{_f(x)},{_f(y + h)} Z"


def _inner_x(shape: str, bx: float, bw: float, bh: float, py: float) -> float:
    """Where an input stub meets the symbol's left outline."""
    if shape in ("or", "nor", "xor", "xnor"):
        x0 = bx + (5 if shape in ("xor", "xnor") else 0)
        ww = bw - (x0 - bx)
        t = py / bh  # quadratic back curve: x = 2t(1-t) * 0.28ww
        return x0 + 2 * t * (1 - t) * ww * 0.28
    if shape == "circle":
        r = bh / 2
        cx = bx + bw / 2
        dy = abs(py - r)
        rr = min(r, bw / 2)
        return cx - (rr * rr - min(dy, rr) ** 2) ** 0.5 if dy < rr else cx - 2
    if shape == "mux":
        return bx
    return bx


def render(n: Node, x: float, y: float, *, href: str = "", cls: str = "") -> str:
    """One operator node as SVG (positioned at ``x``, ``y``)."""
    bx, by, bw, bh = n.body
    bx, by = x + bx, y + by
    shape = n.shape
    out = [f'<g class="node op {escape(shape)}{(" " + cls) if cls else ""}" '
           f'data-node="{escape(n.id)}">']
    if href:
        out.append(f'<a href="{escape(href)}" class="nodelink">')
    out.append(f"<title>{escape(n.tooltip or n.title)}</title>")
    # pin stubs from the node's edge to the outline
    for r in n.rows:
        py = y + (r.y or 0)
        if r.side == "l":
            ix = _inner_x(shape, bx, bw, bh, py - by) if shape not in ("reg", "mem") else bx
            if ix > x + 0.5:
                out.append(f'<line class="stub" x1="{_f(x)}" y1="{_f(py)}" x2="{_f(ix)}" '
                           f'y2="{_f(py)}"/>')
        else:
            ox = bx + bw
            if x + n.w > ox + 0.5:
                out.append(f'<line class="stub" x1="{_f(ox)}" y1="{_f(py)}" x2="{_f(x + n.w)}" '
                           f'y2="{_f(py)}"/>')
    if shape in ("and", "or", "xor", "xnor", "nand", "nor", "not", "buf"):
        out.append(f'<path class="sym" d="{_gate_path(shape, bx, by, bw, bh)}"/>')
        if shape in ("xor", "xnor"):
            out.append(f'<path class="sym line" d="M{_f(bx)},{_f(by)} Q{_f(bx + bw * 0.26)},'
                       f'{_f(by + bh / 2)} {_f(bx)},{_f(by + bh)}"/>')
        if shape in ("not", "nand", "nor", "xnor"):
            cx = bx + bw - 3 if shape == "not" else bx + bw + 3
            out.append(f'<circle class="sym" cx="{_f(cx)}" cy="{_f(by + bh / 2)}" r="3"/>')
        if n.glyph:
            gx = bx + bw * (0.36 if shape in ("not", "buf") else 0.42)
            out.append(f'<text class="glyph" x="{_f(gx)}" y="{_f(by + bh / 2 + 3.5)}" '
                       f'text-anchor="middle">{escape(n.glyph)}</text>')
    elif shape == "circle":
        r = min(bw, bh) / 2
        cx, cy = bx + bw / 2, by + bh / 2
        if bw > bh + 1:
            out.append(f'<rect class="sym" x="{_f(bx)}" y="{_f(by)}" width="{_f(bw)}" '
                       f'height="{_f(bh)}" rx="{_f(r)}"/>')
        else:
            out.append(f'<circle class="sym" cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r)}"/>')
        out.append(f'<text class="glyph big" x="{_f(cx)}" y="{_f(cy + 4)}" '
                   f'text-anchor="middle">{escape(n.glyph)}</text>')
    elif shape == "mux":
        s = min(8.0, bh * 0.2)
        out.append(f'<path class="sym" d="M{_f(bx)},{_f(by)} L{_f(bx + bw)},{_f(by + s)} '
                   f'L{_f(bx + bw)},{_f(by + bh - s)} L{_f(bx)},{_f(by + bh)} Z"/>')
        for r in n.rows:
            if r.side == "l" and r.label:
                out.append(f'<text class="pinl" x="{_f(bx + 3)}" y="{_f(y + (r.y or 0) + 3)}">'
                           f"{escape(r.label)}</text>")
        if n.glyph:
            out.append(f'<text class="glyph" x="{_f(bx + bw / 2 + 2)}" y="{_f(by + bh / 2 + 3)}" '
                       f'text-anchor="middle">{escape(n.glyph)}</text>')
    elif shape == "bus":
        out.append(f'<rect class="sym bus" x="{_f(bx)}" y="{_f(by)}" width="{_f(bw)}" '
                   f'height="{_f(bh)}" rx="3"/>')
        out.append(f'<text class="rname" x="{_f(bx + bw / 2)}" y="{_f(by + 12)}" '
                   f'text-anchor="middle">{escape(n.title)}</text>')
        for r in n.rows:
            py = y + (r.y or 0) + 3
            if r.side == "r":
                out.append(f'<text class="pinl" x="{_f(bx + bw - 4)}" y="{_f(py)}" '
                           f'text-anchor="end">{escape(r.label)}</text>')
            else:
                out.append(f'<text class="pinl" x="{_f(bx + 4)}" y="{_f(py)}">'
                           f"{escape(r.label)}</text>")
    elif shape == "join":
        out.append(f'<rect class="sym join" x="{_f(bx)}" y="{_f(by)}" width="{_f(bw)}" '
                   f'height="{_f(bh)}" rx="3"/>')
        for r in n.rows:
            if r.side == "l" and r.label:
                out.append(f'<text class="pinl" x="{_f(bx + 3)}" y="{_f(y + (r.y or 0) + 3)}">'
                           f"{escape(r.label)}</text>")
    elif shape in ("reg", "mem"):
        if shape == "mem":
            for k in (2, 1):
                out.append(f'<rect class="stack" x="{_f(bx + 3 * k)}" y="{_f(by - 3 * k)}" '
                           f'width="{_f(bw)}" height="{_f(bh)}" rx="4"/>')
        out.append(f'<rect class="sym {shape}" x="{_f(bx)}" y="{_f(by)}" width="{_f(bw)}" '
                   f'height="{_f(bh)}" rx="3"/>')
        out.append(f'<text class="rname" x="{_f(bx + bw / 2)}" y="{_f(by + 13)}" '
                   f'text-anchor="middle">{escape(n.title)}</text>')
        if n.subtitle:
            out.append(f'<text class="rsub" x="{_f(bx + bw / 2)}" y="{_f(by + 24)}" '
                       f'text-anchor="middle">{escape(n.subtitle)}</text>')
        for r in n.rows:
            if not r.label:
                continue
            py = y + (r.y or 0) + 3
            if r.side == "l":
                out.append(f'<text class="pinl" x="{_f(bx + 4)}" y="{_f(py)}">'
                           f"{escape(r.label)}</text>")
            else:
                out.append(f'<text class="pinl" x="{_f(bx + bw - 4)}" y="{_f(py)}" '
                           f'text-anchor="end">{escape(r.label)}</text>')
        if shape == "reg":
            cx = bx + bw / 2
            out.append(f'<polyline class="clk" points="{_f(cx - 5)},{_f(by + bh)} {_f(cx)},'
                       f'{_f(by + bh - 6)} {_f(cx + 5)},{_f(by + bh)}"/>')
    else:
        out.append(f'<rect class="sym" x="{_f(bx)}" y="{_f(by)}" width="{_f(bw)}" '
                   f'height="{_f(bh)}" rx="4"/>')
        out.append(f'<text class="glyph" x="{_f(bx + bw / 2)}" y="{_f(by + bh / 2 + 3.5)}" '
                   f'text-anchor="middle">{escape(n.glyph)}</text>')
    # inversion bubbles and notes beside input pins (constants)
    for r in n.rows:
        if r.side == "l" and r.note == "inv":
            py = y + (r.y or 0)
            ix = _inner_x(shape, bx, bw, bh, py - by)
            out.append(f'<circle class="sym" cx="{_f(ix - 3)}" cy="{_f(py)}" r="3"/>')
        elif r.side == "l" and r.note:
            out.append(f'<text class="pnote" x="{_f(x - 3)}" y="{_f(y + (r.y or 0) - 3)}" '
                       f'text-anchor="end">{escape(r.note)}</text>')
    cy = by + bh + 2
    for line in n.lines:
        if not line:
            continue
        cy += CAP_H
        out.append(f'<text class="cap" x="{_f(x + n.w / 2)}" y="{_f(cy - 2)}" '
                   f'text-anchor="middle">{escape(line)}</text>')
    if n.badge:
        out.append(f'<text class="fold" x="{_f(bx + bw)}" y="{_f(by - 2)}" '
                   f'text-anchor="middle">{escape(n.badge)}</text>')
    # the value at each output pin, filled by the page's script
    for r in n.rows:
        if r.side == "r":
            out.append(f'<text class="opv" x="{_f(x + n.w + 3)}" y="{_f(y + (r.y or 0) - 3)}" '
                       f'data-pin="{escape(r.port)}"></text>')
    if href:
        out.append("</a>")
    out.append("</g>")
    return "".join(out)


def legend() -> str:
    """Small symbol samples for the figure legend."""
    def sample(shape: str, glyph: str, label: str, w: float = 26, h: float = 16) -> str:
        n = Node(id="", kind="op", title="")
        n.shape, n.glyph = shape, glyph
        n.rows = [Row("A", "", "l"), Row("Y", "", "r")]
        size(n)
        sc = h / max(n.h, 1)
        inner = render(n, 0, 0)
        return (f'<span><svg width="{_f(n.w * sc + 2)}" height="{_f(h + 2)}" '
                f'class="blk logic"><g transform="translate(1,1) scale({sc:.3f})">{inner}</g>'
                f"</svg>{escape(label)}</span>")

    return "".join([sample("and", "", "AND"), sample("or", "", "OR"),
                    sample("xor", "", "XOR"), sample("not", "", "NOT"),
                    sample("or", "|", "reduction (one bus input)"),
                    sample("mux", "", "multiplexer (0, 1, select)"),
                    sample("circle", "+", "arithmetic / compare")])
