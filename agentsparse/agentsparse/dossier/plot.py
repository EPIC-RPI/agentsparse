"""The brief's trade-off plot, drawn as SVG by hand (no plotting library).

One series: the task metric (y) of each canonical design point against the cost or
behaviour quantity it is traded for (x, as a ratio to the baseline when the baseline has
one). The baseline is a hollow reference marker. Points are labelled with their design
point; hovering one shows its values and records. Colours are CSS custom properties with
light and dark values, so the same file reads in both themes, inline or standalone.
"""

from __future__ import annotations

import html
import math

from . import present
from .tradeoff import PlotData

W, H = 560, 300
LEFT, RIGHT, TOP, BOTTOM = 64, 24, 18, 52

STYLE = """
.tp { --ink:#0b0b0b; --ink2:#52514e; --grid:#e3e2de; --s1:#2a78d6; --surf:#fcfcfb; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .tp {
  --ink:#f0efec; --ink2:#c3c2b7; --grid:#3a3936; --s1:#3987e5; --surf:#1a1a19; } }
:root[data-theme="dark"] .tp { --ink:#f0efec; --ink2:#c3c2b7; --grid:#3a3936;
  --s1:#3987e5; --surf:#1a1a19; }
.tp text { font: 12px system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--ink2); }
.tp .lab { fill: var(--ink); }
.tp .ax { stroke: var(--ink2); stroke-width: 1; }
.tp .gr { stroke: var(--grid); stroke-width: 1; }
.tp .ln { stroke: var(--s1); stroke-width: 2; fill: none; }
.tp .pt { fill: var(--s1); stroke: var(--surf); stroke-width: 2; }
.tp .bp { fill: var(--surf); stroke: var(--ink2); stroke-width: 2; }
.tp .hit { fill: transparent; }
"""


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + (abs(lo) or 1.0)
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    v = math.floor(lo / step + 1e-9) * step
    out = [round(v, 12)]
    while out[-1] < hi - step * 1e-9:  # the last tick at or above the highest value
        v += step
        out.append(round(v, 12))
    return out


def _tick_text(v: float) -> str:
    return f"{v:g}" if abs(v) < 1e5 else f"{v:.2g}"


def svg(p: PlotData) -> str:
    """The plot as a standalone SVG document (also embeddable inline)."""
    xs = [x for x, _, _, _ in p.points]
    ys = [y for _, y, _, _ in p.points]
    xt, yt = _ticks(min(xs), max(xs)), _ticks(min(ys), max(ys))
    x0, x1, y0, y1 = xt[0], xt[-1], yt[0], yt[-1]
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def sx(v: float) -> float:
        return LEFT + (v - x0) / ((x1 - x0) or 1) * pw

    def sy(v: float) -> float:
        return TOP + ph - (v - y0) / ((y1 - y0) or 1) * ph

    xm, ym = present.metric(p.x_metric), present.metric(p.y_metric)
    xlabel = (f"{xm.label} ÷ baseline" if p.x_ratio else xm.header().split(" ↓")[0]
              .split(" ↑")[0]) + f"  ({p.x_tier}; {present.better_word(p.x_metric)})"
    ylabel = f"{ym.label} ({p.y_tier}; {present.better_word(p.y_metric)})"
    e = html.escape
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" class="tp" viewBox="0 0 {W} {H}" '
           f'role="img" aria-label="{e(ylabel)} against {e(xlabel)}">',
           f"<style>{STYLE}</style>",
           f"<title>{e(ym.label)} against {e(xm.label)} per design point</title>"]
    for v in yt:
        out.append(f'<line class="gr" x1="{LEFT}" x2="{W - RIGHT}" y1="{sy(v):.1f}" '
                   f'y2="{sy(v):.1f}"/>')
        out.append(f'<text x="{LEFT - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">'
                   f"{_tick_text(v)}</text>")
    for v in xt:
        out.append(f'<line class="ax" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{TOP + ph}" '
                   f'y2="{TOP + ph + 4}"/>')
        out.append(f'<text x="{sx(v):.1f}" y="{TOP + ph + 17}" text-anchor="middle">'
                   f"{_tick_text(v)}</text>")
    out.append(f'<line class="ax" x1="{LEFT}" x2="{W - RIGHT}" y1="{TOP + ph}" '
               f'y2="{TOP + ph}"/>')
    out.append(f'<text x="{LEFT + pw / 2:.1f}" y="{H - 10}" text-anchor="middle">'
               f"{e(xlabel)}</text>")
    out.append(f'<text transform="translate(14 {TOP + ph / 2:.1f}) rotate(-90)" '
               f'text-anchor="middle">{e(ylabel)}</text>')
    cands = sorted([q for q in p.points if not q[3]], key=lambda q: q[0])
    if len(cands) > 1:
        path = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}"
                        for i, (x, y, _, _) in enumerate(cands))
        out.append(f'<path class="ln" d="{path}"/>')
    placed: list[tuple[float, float, float]] = []  # label boxes: x0, x1, baseline y

    def free(x0: float, x1: float, ly: float) -> bool:
        return all(x1 < a or x0 > b or abs(ly - c) > 14 for a, b, c in placed)

    for x, y, label, base in sorted(p.points, key=lambda q: q[3]):  # baseline last
        cx, cy = sx(x), sy(y)
        xt_ = f"×{x:.3g}" if p.x_ratio else present.value_text(p.x_metric, x)
        tip = f"{label}: {ym.label} {present.value_text(p.y_metric, y)}, {xm.label} {xt_}"
        out.append(f"<g><title>{e(tip)}</title>")
        out.append(f'<circle class="hit" cx="{cx:.1f}" cy="{cy:.1f}" r="12"/>')
        if base:
            out.append(f'<rect class="bp" x="{cx - 5:.1f}" y="{cy - 5:.1f}" width="10" '
                       f'height="10" rx="1"/>')
        else:
            out.append(f'<circle class="pt" cx="{cx:.1f}" cy="{cy:.1f}" r="5"/>')
        anchor = "end" if cx > LEFT + pw * 0.75 else "start"
        dx = -9 if anchor == "end" else 9
        width = 7.0 * len(label)
        lx = cx + dx
        bx0, bx1 = (lx - width, lx) if anchor == "end" else (lx, lx + width)
        ly = next((v for v in (cy - 8, cy + 18, cy - 22, cy + 32) if free(bx0, bx1, v)),
                  cy - 8)
        placed.append((bx0, bx1, ly))
        out.append(f'<text class="lab" x="{lx:.1f}" y="{ly:.1f}" '
                   f'text-anchor="{anchor}">{e(label)}</text></g>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
