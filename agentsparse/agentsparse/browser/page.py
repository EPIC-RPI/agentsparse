"""The single-file HTML page: inline CSS, JS and SVG, no external request."""

from __future__ import annotations

import re
from html import escape
from importlib import resources
from typing import Any

from agentsparse.hwdoc import highlight

from . import behaviour, logicpage
from .build import ModuleDoc, Site
from .diagram import GLOBAL

PRIVATE_STAMP = ("PRIVATE: unpublished work. Do not distribute, and do not use in any "
                 "public report.")


def _data(name: str) -> str:
    return resources.files("agentsparse.browser").joinpath("data", name).read_text()


def _e(x: Any) -> str:
    return escape(str(x), quote=True)


def _fmt_param(v: Any) -> str:
    return f"{v:,}".replace(",", " ") if isinstance(v, int) and abs(v) >= 10000 else str(v)


def _badge(text: str, cls: str, title: str = "") -> str:
    t = f' title="{_e(title)}"' if title else ""
    return f'<span class="badge {cls}"{t}>{_e(text)}</span>'


def _status(md: ModuleDoc, study: bool) -> str:
    if md.origin == "package":
        return _badge("framework module", "dim", "from the installed agentsparse package; "
                      "its tests live in the package, not in this study's records")
    if not study:
        return ""
    e = md.evidence
    if e and e.tested_fresh:
        return _badge("tested alone", "ok", "a hardware run of this module's own testbench "
                      "is recorded and nothing it consumed changed since")
    if e and e.tested_alone:
        return _badge("tested alone (stale)", "warn", "recorded hardware runs of this module "
                      "predate a change to what they consumed")
    return _badge("not tested alone", "warn", "no record of a hardware run (simulation, "
                  "gate level, equivalence, card, mutation) names this module")


# ── pieces ──────────────────────────────────────────────────────────────────────────────


LEGEND_ITEMS = (
    ("wire", '<span><svg width="34" height="10"><line x1="1" y1="5" x2="33" y2="5" '
     'stroke="var(--wire)" stroke-width="1.2"/></svg>wire</span>'),
    ("logic", '<span><svg width="34" height="10"><line x1="1" y1="5" x2="33" y2="5" '
     'stroke="var(--wire-soft)" stroke-width="1.2" stroke-dasharray="5 3"/></svg>'
     "through logic</span>"),
    ("bus", '<span><svg width="34" height="10"><line x1="1" y1="5" x2="33" y2="5" '
     'stroke="var(--wire)" stroke-width="2.2"/></svg>bus</span>'),
    ("band", '<span><svg width="34" height="12"><line x1="3" y1="6" x2="31" y2="6" '
     'stroke="var(--band)" stroke-width="7" stroke-linecap="round"/><line x1="1" y1="6" '
     'x2="33" y2="6" stroke="var(--wire)" stroke-width="1.6"/></svg>interface (⇄)</span>'),
    ("bundle", '<span><svg width="34" height="10"><line x1="2" y1="5" x2="32" y2="5" '
     'stroke="var(--wire)" stroke-width="3.2" stroke-linecap="round"/></svg>bundle</span>'),
    ("reg", '<span><svg width="22" height="14"><rect x="1" y="1" width="20" height="12" rx="2" '
     'fill="var(--reg-bg)" stroke="var(--reg-stroke)"/></svg>register</span>'),
    ("mem", '<span><svg width="24" height="16"><rect x="5" y="1" width="18" height="11" rx="2" '
     'fill="var(--mem-bg)" stroke="var(--mem-stroke)"/><rect x="1" y="4" width="18" '
     'height="11" rx="2" fill="var(--mem-bg)" stroke="var(--mem-stroke)"/></svg>memory</span>'),
    ("clocked", '<span><svg width="16" height="10"><polyline points="2,9 8,2 14,9" fill="none" '
     'stroke="var(--node-stroke)"/></svg>clocked</span>'),
)
LEGEND = "".join(html for _, html in LEGEND_ITEMS)


def _diagram_legend(svg_text: str) -> str:
    """Only include legend glyphs for element types actually present in ``svg_text``."""
    def edge(kind: str) -> bool:  # svg.py's edge classes; page.css draws their style
        return re.search(r'class="edge[^"]*\b' + kind + r'\b', svg_text) is not None

    present = {
        "wire": 'class="edge' in svg_text,
        "logic": edge("logic"),
        "bus": edge("bus"),
        "band": 'class="band"' in svg_text,
        "bundle": "data-bundle=" in svg_text,
        "reg": 'class="node reg' in svg_text,
        "mem": 'class="stack"' in svg_text,  # the stacked box of a memory or library FIFO
        "clocked": 'class="clk"' in svg_text,
    }
    return "".join(html for key, html in LEGEND_ITEMS if present.get(key))


ZOOM = ('<button type="button" data-act="out" aria-label="zoom out">−</button>'
        '<button type="button" data-act="in" aria-label="zoom in">+</button>'
        '<button type="button" data-act="fit">fit</button>')


def figure(svg_text: str, legend: str, *, control: tuple[int, int] | None = None) -> str:
    """A diagram fitted to the column; script adds pan (drag), zoom (buttons, ctrl/pinch)
    and, for block diagrams, the control-edge toggle with its count."""
    tools = ""
    cls = "figure"
    if control and control[0]:
        n, total = control
        cls += " ctl-dim"
        tools += (f'<button type="button" data-act="ctl" title="{n} of {total} connections '
                  'are 1-bit or state control signals">control: dimmed '
                  f'({n}/{total})</button>')
    tools += ZOOM
    return (f'<div class="{cls}"><div class="scroll">{svg_text}</div>'
            f'<div class="legend">{legend}<span class="tools noprint">{tools}</span></div></div>')


def _figure(md: ModuleDoc, site: Site) -> str:
    if not md.diagram_svg:
        return '<p class="meta">No elaborated view of this module.</p>'
    dg = md.diagram
    assert dg is not None
    cap = []
    if dg.globals_note:
        cap.append("Clock/reset (not drawn): " + _e(dg.globals_note) + ".")
    if "untested" in md.diagram_svg and site.root is not None:
        cap.append("Dashed box = no standalone hardware test on record.")
    if any(e.bundle > 1 for e in dg.edges):
        cap.append("Click a thick bundle edge to expand it.")
    if dg.clusters:
        cap.append("Dotted frames are generate loops.")
    cap.append("Hover a box for connections; click to open; Shift+click a wire to isolate it.")
    return (figure(md.diagram_svg, _diagram_legend(md.diagram_svg),
                   control=(dg.control_count, len(dg.edges)))
            + f'<p class="caption">{" ".join(cap)}</p>')


def _fsm_figures(md: ModuleDoc) -> str:
    out = []
    for m, svg_text in md.machines:
        if m.derived:
            note = (f"Derived by yosys (<code>fsm_detect; fsm_extract</code>) from the "
                    f"next-state logic of <code>{_e(m.register)}</code>: every transition and "
                    "condition below is the extracted table, reset handling drawn as the reset "
                    "arrow. Conditions name the control inputs yosys found: "
                    + ", ".join(f"<code>{_e(i)}</code>" for i in m.inputs) + ".")
        else:
            note = (f"States of <code>{_e(m.register)}</code> from its enum type; transitions "
                    f"<b>not derived</b>: {_e(m.why_not)}. Read them in the source.")
        rows = "".join(f"<tr><td><code>{_e(t.src)}</code></td><td><code>{_e(t.dst)}</code></td>"
                       f"<td><code>{_e(t.condition)}</code></td></tr>" for t in m.transitions)
        table = ('<div class="tablewrap"><table><thead><tr><th>from</th><th>to</th><th>when'
                 f"</th></tr></thead><tbody>{rows}</tbody></table></div>") if rows else ""
        out.append(f'<h3 id="fsm-{_e(md.name)}-{_e(m.register)}">State machine '
                   f"<code>{_e(m.register)}</code></h3>"
                   + figure(svg_text, FSM_LEGEND) + f'<p class="caption">{note}</p>' + table)
    return "".join(out)


FSM_LEGEND = ('<span>states from the enum type; double outline: the reset state; a grey '
              "loop: stays while its condition holds</span>")


def _who(end: tuple[str, str]) -> str:
    nid, port = end
    kind, name = nid.split(":", 1)
    if kind == "port":
        return f"<code>{_e(port)}</code>"
    if kind == "reg":
        return f"<code>{_e(name)}</code>"
    if kind == "mem":
        return f"<code>{_e(name)}</code> (memory)"
    return f"<code>{_e(name)}.{_e(port)}</code>"


def _connections(md: ModuleDoc) -> str:
    """Text equivalent of the diagram: every instance port, port and register with what
    it connects to (from the netlist, not from the drawing)."""
    if not md.views:
        return ""
    view = md.views[0][1]
    out = []
    by_dst: dict[tuple[str, str], list[str]] = {}
    by_src: dict[tuple[str, str], list[str]] = {}
    for e in view.edges:
        tag = "" if e.kind == "wire" else " (logic)"
        by_dst.setdefault(e.dst, []).append(_who(e.src) + tag)
        by_src.setdefault(e.src, []).append(_who(e.dst) + tag)
    if view.instances:
        rows = []
        for inst in view.instances:
            conns = []
            nid = f"inst:{inst.name}"
            ports = sorted({p for (n, p) in list(by_dst) + list(by_src) if n == nid})
            for p in ports:
                if GLOBAL.match(p):
                    continue
                ins = by_dst.get((nid, p), [])
                outs = by_src.get((nid, p), [])
                if ins:
                    conns.append(f"<code>{_e(p)}</code> ← " + ", ".join(ins))
                if outs:
                    conns.append(f"<code>{_e(p)}</code> → " + ", ".join(outs))
            for p, v in sorted(inst.consts.items()):
                conns.append(f"<code>{_e(p)}</code> = {_e(v)} (constant)")
            for p in inst.unused:
                conns.append(f"<code>{_e(p)}</code> unused")
            params = ", ".join(f"{k}={_fmt_param(v)}" for k, v in inst.params.items())
            hdr = f'<a href="#m-{_e(inst.module)}"><code>{_e(inst.module)}</code></a>'
            line = (f' <a class="meta" href="#src-{_e(md.name)}-L{inst.line}">line '
                    f"{inst.line}</a>") if inst.line else ""
            rows.append(f"<tr><td><code>{_e(inst.name)}</code>{line}</td><td>{hdr}"
                        + (f'<div class="meta pv">{_e(params)}</div>' if params else "")
                        + "</td><td>" + "<br>".join(conns) + "</td></tr>")
        out.append('<h3>Instances</h3><div class="tablewrap"><table><thead><tr><th>instance'
                   "</th><th>module</th><th>connections (from the netlist)</th></tr></thead>"
                   "<tbody>" + "".join(rows) + "</tbody></table></div>")
    prow = []
    groups = {p: g["name"] for g in md.interfaces for p in g["ports"]}
    for p in view.ports:
        nid = f"port:{p.name}"
        if GLOBAL.match(p.name):
            conn = "clock / reset"
        elif p.direction == "input":
            conn = ", ".join(by_src.get((nid, p.name), [])) or "<em>not read</em>"
        else:
            conn = ", ".join(by_dst.get((nid, p.name), [])) or "<em>not driven</em>"
        prow.append(f'<tr><td><code class="sig" data-sig="{_e(p.name)}">{_e(p.name)}</code>'
                    f"</td><td>{_e(p.direction)}</td>"
                    f'<td class="num">{p.width}</td><td class="livecol" data-live="{_e(p.name)}">'
                    f'</td><td>{_e(groups.get(p.name, ""))}</td><td>{conn}</td></tr>')
    out.append('<h3>Ports</h3><div class="tablewrap"><table><thead><tr><th>port</th><th>dir'
               '</th><th class="num">bits</th><th class="livecol">at cursor</th><th>interface'
               "</th><th>connects to</th></tr>"
               "</thead><tbody>" + "".join(prow) + "</tbody></table></div>")
    if view.registers or view.memories:
        rrow = []
        for r in view.registers:
            size = f"{r.count} × {r.width}" if r.count > 1 else str(r.width)
            reset = "latch" if r.latch else (f"{r.reset} ({r.reset_kind})" if r.reset
                                             is not None else "none")
            line = (f'<a href="#src-{_e(md.name)}-L{r.line}">{r.line}</a>' if r.line else "")
            ins = ", ".join(by_dst.get((f"reg:{r.name}", "d"), []))
            rrow.append(f'<tr><td><code class="sig" data-sig="{_e(r.name)}">{_e(r.name)}</code>'
                        f'</td><td class="num">{size}</td>'
                        f'<td class="livecol" data-live="{_e(r.name)}"></td>'
                        f"<td>{_e(reset)}</td><td>{'yes' if r.enable else ''}</td>"
                        f"<td>{ins}</td><td>{line}</td></tr>")
        for m in view.memories:
            rrow.append(f"<tr><td><code>{_e(m.name)}</code> (memory)</td><td class=\"num\">"
                        f'{m.depth} × {m.width}</td><td class="livecol"></td><td></td><td></td>'
                        "<td></td>"
                        f"<td>{m.line or ''}</td></tr>")
        out.append('<h3>State</h3><div class="tablewrap"><table><thead><tr><th>register</th>'
                   '<th class="num">bits</th><th class="livecol">at cursor</th><th>reset</th>'
                   '<th>enable</th><th>next state from'
                   "</th><th>line</th></tr></thead><tbody>" + "".join(rrow)
                   + "</tbody></table></div>")
    if view.logic_cells:
        cells = ", ".join(f"{n} {k.lstrip('$')}" for k, n in view.logic_cells.items())
        out.append(f'<p class="meta">Combinational cells of this module itself (yosys, '
                   f"before mapping): {_e(cells)}.</p>")
    if not out:
        return ""
    parts = []
    if view.instances:
        parts.append(f"{len(view.instances)} instances")
    if view.ports:
        parts.append(f"{len(view.ports)} ports")
    if view.registers or view.memories:
        parts.append(f"{len(view.registers) + len(view.memories)} state")
    summary = "Netlist tables (" + ", ".join(parts) + ")" if parts else "Netlist tables"
    return f'<details class="netlist-tables"><summary>{summary}</summary>{"".join(out)}</details>'


def _tag_card(md: ModuleDoc, site: Site) -> str:
    h = md.header
    if not h:
        return ('<div class="warnbox">This file has no header tags (hardware-style S2).</div>'
                if md.origin == "study" else "")
    rows = []

    def tag(name: str, html: str, key: str) -> None:
        line = md.header_lines.get(key)
        ln = (f' <a class="meta" href="#src-{_e(md.name)}-L{line}" title="where the tag is '
              f'written">L{line}</a>' if line else "")
        rows.append(f"<dt>{_e(name)}{ln}</dt><dd>{html}</dd>")

    g = md.golden
    if g:
        if g.get("error"):
            tag("Golden", f'<code>{_e(h.get("golden"))}</code> {_badge(g["error"], "warn")}',
                "Golden")
        else:
            tag("Golden", f'<a href="#gold-{_e(md.name)}"><code>{_e(g["rel"])}::'
                          f'{_e(g["function"])}</code></a>', "Golden")
    elif h.get("golden"):
        tag("Golden", _e(h.get("golden")), "Golden")
    gt = md.golden_timing
    if gt:
        tag("Golden-timing", f"<code>{_e(gt['rel'])}::{_e(gt['function'])}</code>"
            + (f" {_badge(gt['error'], 'warn')}" if gt.get("error") else ""), "Golden-timing")
    tag("Latency", _e(h.get("latency", "")), "Latency")
    if h.get("loops"):
        tag("Loops", f'<code>{_e(h["loops"])}</code>', "")
    if md.interfaces:
        items = []
        for grp in md.interfaces:
            ports = ", ".join(f"<code>{_e(p)}</code>" for p in grp["ports"])
            items.append(f"<li><b>{_e(grp['name'])}</b>: {ports}"
                         f'<div class="meta">“{_e(grp["text"])}”</div></li>')
        extra = ""
        if md.unlisted_ports:
            shown = md.unlisted_ports[:12]
            more = len(md.unlisted_ports) - len(shown)
            extra = ('<div class="meta">Ports the tag does not name: '
                     + ", ".join(f"<code>{_e(p)}</code>" for p in shown)
                     + (f" and {more} more" if more else "") + "</div>")
        tag("Interfaces", "<ul>" + "".join(items) + "</ul>" + extra, "Interfaces")
    elif h.get("interfaces"):
        tag("Interfaces", "; ".join(_e(i) for i in h["interfaces"]), "Interfaces")
    names = h.get("parameters") or []
    if names:
        vals = []
        for n in names:
            v = site.point.get(n)
            vals.append(f'<span class="pv">{_e(n)} = <b>{_e(_fmt_param(v))}</b></span>'
                        if v is not None else f'<span class="pv">{_e(n)}</span>')
        tag("Parameters", " · ".join(vals), "Parameters")
    if md.views:
        mp = md.views[0][1].params
        if mp:
            tag("Elaborated at", " · ".join(f'<span class="pv">{_e(k)} = <b>'
                                            f"{_e(_fmt_param(v))}</b></span>"
                                            for k, v in mp.items()), "")
    if md.testbench:
        tag("Testbench", f'<a href="#tb-{_e(md.name)}"><code>{_e(md.testbench["rel"])}'
                         "</code></a>", "Testbench")
    elif md.origin == "study" and h.get("golden_ref"):
        tag("Testbench", _badge("no testbench found", "warn"), "Testbench")
    if md.parents:
        tag("Instantiated in", ", ".join(f'<a href="#m-{_e(p)}"><code>{_e(p)}</code></a> as '
                                         f"<code>{_e(i)}</code>" for p, i in md.parents), "")
    return ('<div class="card"><dl class="tags">' + "".join(rows) + "</dl>"
            '<p class="meta" style="margin:.6rem 0 0">Tags are the author\'s words from the file '
            "header; the port lists, values and instantiations beside them are derived.</p>"
            "</div>")


def _evidence(md: ModuleDoc, site: Site) -> str:
    if site.root is None:
        return ""
    e = md.evidence
    if e is None or not (e.function or e.cost):
        note = ("No record names this module." if md.origin != "package" else
                "No record of this study names this framework module.")
        return f'<h2>Evidence</h2><p class="meta">{note}</p>'

    def table(items: list, title: str) -> str:
        if not items:
            return ""
        rows = []
        for i in items:
            flags = []
            if i.stale:
                flags.append(_badge("stale", "warn", i.stale_why))
            if i.estimated:
                flags.append(_badge("estimated", "dim"))
            if i.gap:  # neither ok nor failed (a proof whose vacuity was not checked)
                flags.append(_badge(i.gap, "warn"))
            elif not i.ok:
                flags.append(_badge("failed", "warn"))
            label = " ".join(x for x in (i.role if i.role != "candidate" else "", i.variant)
                             if x)
            where = f'<div class="meta">at another point: {_e(i.elsewhere)}</div>' \
                if i.elsewhere else ""
            if i.via:
                where += f'<div class="meta">{_e(i.via)}</div>'
            rid = _e(i.rid)
            href = record_href(site, i.full_id)
            if href:
                rid = f'<a href="{_e(href)}" title="this record in the dossier">{rid}</a>'
            rows.append(f"<tr><td><code>{_e(i.tier)}</code></td><td>{_e(label)}</td>"
                        f"<td>{_e(i.text)}{where}</td><td>{' '.join(flags)}</td>"
                        f'<td class="mono" title="{_e(i.full_id)}">{rid}</td></tr>')
        return (f"<h3>{title}</h3><div class=\"tablewrap\"><table><thead><tr><th>tier</th>"
                "<th>role / variant</th><th>result</th><th></th><th>record</th></tr></thead>"
                "<tbody>" + "".join(rows) + "</tbody></table></div>")

    return ("<h2>Evidence</h2><p class=\"meta\">The latest record per tier, role and variant "
            "whose unit is this module, at this page's point when one exists. Retracted "
            "records are left out; stale ones are marked.</p>"
            + table(e.function, "Function") + table(e.cost, "Cost"))


def _source(md: ModuleDoc) -> str:
    parts = []
    if md.source:
        parts.append(f'<div class="src" id="src-{_e(md.name)}"><div class="head"><span>'
                     f"{_e(md.rel)}</span><span>{md.source.count(chr(10))} lines</span></div>"
                     + highlight.block(md.source, md.rel, f"src-{md.name}") + "</div>")
    g = md.golden
    gold = ""
    if g and not g.get("error"):
        gold = (f'<div class="src" id="gold-{_e(md.name)}"><div class="head"><span>golden: '
                f'{_e(g["rel"])}::{_e(g["function"])}</span><span>line {g["line"]}</span></div>'
                + highlight.block(g["text"], g["rel"], f"gold-{md.name}", g["line"]) + "</div>")
    if g and not g.get("error") and md.golden_timing and not md.golden_timing.get("error"):
        t = md.golden_timing
        gold += (f'<div class="src" style="margin-top:1rem"><div class="head"><span>timing: '
                 f'{_e(t["rel"])}::{_e(t["function"])}</span></div>'
                 + highlight.block(t["text"], t["rel"], f"goldt-{md.name}", t["line"])
                 + "</div>")
    if gold:
        parts = [f'<div class="split">{parts[0] if parts else ""}<div>{gold}</div></div>']
    tb = ""
    if md.testbench:
        tb = (f'<details id="tb-{_e(md.name)}"><summary>Testbench {_e(md.testbench["rel"])} '
              f'({md.testbench["text"].count(chr(10))} lines)</summary><div class="src">'
              + highlight.block(md.testbench["text"], md.testbench["rel"], f"tb-{md.name}")
              + "</div></details>")
    return "<h2>Source</h2>" + "".join(parts) + tb


def _crumbs(md: ModuleDoc) -> str:
    if not md.path:
        return '<div class="crumbs"><a href="#overview">overview</a></div>'
    bits = ['<a href="#overview">overview</a>']
    for name, inst in md.path[:-1]:
        lbl = f"{inst} ({name})" if inst else name
        bits.append(f'<a href="#m-{_e(name)}">{_e(lbl)}</a>')
    name, inst = md.path[-1]
    bits.append(_e(f"{inst} ({name})" if inst else name))
    return '<div class="crumbs">' + '<span class="sep">›</span>'.join(bits) + "</div>"


def module_view(md: ModuleDoc, site: Site) -> str:
    h = md.header
    stamp = f'<p class="stamp">{PRIVATE_STAMP}</p>' if site.private else ""
    kind = {"study": "module", "package": "framework module", "generated": "generated module",
            "other": "module"}[md.origin]
    if md.header.get("kind") == "stage":
        kind = "HLS stage"
    warn = ""
    if md.warnings:
        warn = ('<div class="warnbox"><b>Checks on this module</b><ul>'
                + "".join(f"<li>{_inline_code(w)}</li>" for w in md.warnings) + "</ul></div>")
    if not md.reached and md.views and "alone" in md.views[0][0]:
        warn += ('<div class="warnbox">Not instantiated in the study\'s top at this '
                 "page's point; elaborated on its own.</div>")
    elif not md.reached and md.views:
        warn += (f'<p class="meta">Part of a second elaborated design: '
                 f"{_e(md.views[0][0])}.</p>")
    prose = ""
    if md.prose_html:
        prose = (f'<h2>Walkthrough</h2><div class="prose">{md.prose_html}<p class="src-note">'
                 f"From walkthrough.md, section “{_e(md.prose_heading)}” (the author's prose; "
                 "every name in code style is checked against the design).</p></div>")
    wave = behaviour.viewer(md, site)
    facts = behaviour.script_json(behaviour.signal_facts(md), f"sf-{md.name}", "sf-data")
    return (f'<section class="view module" id="m-{_e(md.name)}" data-title="{_e(md.name)} · '
            f'{_e(site.title)}">' + _crumbs(md)
            + f'<h1>{_e(md.name)}<span class="kind">{kind}</span> '
            + _status(md, site.root is not None) + "</h1>"
            + stamp
            + (f'<p class="lede">{_e(h.get("function", ""))}</p>' if h.get("function") else "")
            + warn + _tag_card(md, site) + behaviour.tests_card(md)
            + '<h2 class="with-tools">Structure' + _export_button(md, site) + "</h2>"
            + logicpage.structure(md, site, _figure(md, site), figure)
            + _fsm_figures(md) + wave
            + _connections(md) + prose + _evidence(md, site) + _source(md) + facts
            + "</section>")


def _inline_code(text: str) -> str:
    import re

    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`", text):
        out.append(_e(text[pos:m.start()]))
        out.append(f"<code>{_e(m.group(1))}</code>")
        pos = m.end()
    out.append(_e(text[pos:]))
    return "".join(out)


def overview(site: Site) -> str:
    stamp = f'<p class="stamp">{PRIVATE_STAMP}</p>' if site.private else ""
    top = site.modules.get(site.top)
    out = [f'<section class="view" id="overview" data-title="{_e(site.title)} · design">',
           f'<h1>{_e(site.title)}<span class="kind">design browser</span></h1>', stamp]
    if site.unit_text:
        out.append(f'<p class="lede">{site.unit_text}</p><p class="meta">The unit, from '
                   "brief.md.</p>")
    if site.dossier:
        out.append(_numbers_card(site))
    pt = ", ".join(f"{k}={_fmt_param(v)}" for k, v in site.point.items())
    if pt:
        over = (" (overridden: " + ", ".join(f"{k}={v}" for k, v in site.overrides.items())
                + ")") if site.overrides else ""
        items = ", ".join(f'<span class="pv">{_e(k)}={_e(_fmt_param(v))}</span>'
                          for k, v in site.point.items())
        out.append(f'<p class="meta">Point: {items}{_e(over)}</p>')
    if top is not None:
        out.append(f'<h2>Top level: <a href="#m-{_e(top.name)}"><code>{_e(top.name)}</code>'
                   "</a></h2>")
        if top.header.get("function"):
            out.append(f"<p>{_e(top.header['function'])}</p>")
        out.append(_figure(top, site))
    if site.reading:
        out.append("<h2>Reading order</h2><p class=\"meta\">Derived from the netlist: the top "
                   "first, then each module's children in the order data reaches them from "
                   "its inputs (buses before control).</p><ol class=\"reading\">")
        for name, why in site.reading:
            md = site.modules.get(name)
            fn = md.header.get("function", "") if md else ""
            from .diagram import first_sentence

            out.append(f'<li><a href="#m-{_e(name)}"><code>{_e(name)}</code></a> '
                       f"{_status(md, site.root is not None) if md else ''}"
                       f"<div>{_e(first_sentence(fn))}</div><div class=\"why\">{_e(why)}</div>"
                       "</li>")
        out.append("</ol>")
    rows = []
    for depth, name in site.tree:
        md = site.modules[name]
        h = md.header
        g = md.golden
        gold = (f'<code>{_e(g["function"])}</code>' if g and not g.get("error") else
                _e(h.get("golden", "")))
        rows.append(f'<tr><td style="padding-left:{0.6 + depth * 1.1:.1f}rem"><a href="#m-'
                    f'{_e(name)}"><code>{_e(name)}</code></a></td><td>{_e(h.get("latency", ""))}'
                    f"</td><td>{gold}</td><td>{_status(md, site.root is not None)}</td>"
                    f"<td>{'yes' if md.prose_html else ''}</td></tr>")
    out.append("<h2>Modules</h2><div class=\"tablewrap\"><table><thead><tr><th>module</th>"
               "<th>latency (tag)</th><th>golden</th><th>evidence</th><th>walkthrough</th>"
               "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
    if site.walk_preamble:
        out.append("<h2>The author's overview</h2><div class=\"prose\">" + site.walk_preamble
                   + '<p class="src-note">From the top of walkthrough.md (prose).</p></div>')
    notes = list(site.notes)
    if site.unattached:
        notes.append("walkthrough.md sections that name no module of the design: "
                     + ", ".join(site.unattached) + ".")
    if len(site.designs) > 1:
        notes.append("Elaborated designs: " + "; ".join(f"{lbl} (top {t})"
                                                       for lbl, t in site.designs) + ".")
    if notes:
        out.append("<h2>Notes</h2><ul>" + "".join(f"<li>{_inline_code(n)}</li>" for n in notes)
                   + "</ul>")
    out.append("</section>")
    return "".join(out)


# ── links to the dossier, the tour, the standard viewers ────────────────────────────────


def record_href(site: Site, full_id: str) -> str:
    """Where a record is listed: the audit beside the dossier when there is one."""
    if site.audit:
        return f"{site.audit}#r-{full_id}"
    if site.dossier:
        return f"{site.dossier}#r-{full_id}"
    return ""


def _numbers_card(site: Site) -> str:
    audit = (f' · <a href="{_e(site.audit)}">every record (audit)</a>' if site.audit else "")
    return ('<div class="card bridge"><b>The numbers</b> are in the dossier: '
            f'<a href="{_e(site.dossier)}#tradeoff">the trade-off table</a>{audit}. This page '
            "is the hardware behind them; record ids here link there.</div>")


def _where_href(where: str) -> str:
    if where == "overview":
        return "overview"
    if where.startswith("tour.toml"):
        step = where.partition(":")[2]
        return "tour/" + _e(step) if step else "tour"
    return "m-" + _e(where)


def _plain(text: str) -> str:
    return text.replace("`", "")


def _code_title(text: str) -> str:
    """A title with ``code`` spans, escaped."""
    out, pos = [], 0
    import re

    for m in re.finditer(r"`([^`]+)`", text):
        out.append(_e(text[pos:m.start()]))
        out.append(f"<code>{_e(m.group(1))}</code>")
        pos = m.end()
    out.append(_e(text[pos:]))
    return "".join(out)


def _export_button(md: ModuleDoc, site: Site) -> str:
    if not md.views or site.export is None and not site.export_rel:
        return ""
    return (f' <button type="button" class="exp-btn noprint" data-export="{_e(md.name)}" '
            'title="open this module in GTKWave, Surfer or a schematic viewer">'
            "standard viewers ↗</button>")


def _export_data(site: Site) -> dict[str, Any]:
    if not site.export_rel:
        return {}
    from pathlib import Path

    from agentsparse.hwdoc import export

    page_dir = site.page_dir or (site.root if site.root is not None else Path.cwd())
    return export.page_data(site, site.export_rel, page_dir)


def tour_view(site: Site) -> str:
    """The guided tour: one step at a time, each borrowing one view of a module."""
    from . import tour as tour_mod

    t = site.tour
    stamp = f'<p class="stamp">{PRIVATE_STAMP}</p>' if site.private else ""
    n = len(t.steps)
    links = []
    if site.dossier:
        links.append(f'<a href="{_e(site.dossier)}#tradeoff">← the trade-off table '
                     "(dossier)</a>")
    if site.audit:
        links.append(f'<a href="{_e(site.audit)}">every record (audit)</a>')
    pt_items = t.point or site.point
    pt = ", ".join(f"{k} = {_fmt_param(v)}" for k, v in pt_items.items())
    if pt:
        links.append(f'<details class="tour-params"><summary>parameters ({len(pt_items)})'
                     f"</summary><span>{_e(pt)}</span></details>")
    links.append(f'{n}-step tour, or <a href="#overview">browse all {len(site.modules)} '
                 "modules</a>")
    dots = "".join(f'<a href="#tour/{_e(s.id)}" data-step="{s.index}" title="'
                   f'{_e(_plain(s.title))}">{s.index + 1}</a>' for s in t.steps)
    arts = []
    for s in t.steps:
        c = {"ok": 0, "bad": 0, "trace": 0}
        for cl in s.claims:
            key = "ok" if cl.status == "ok" else "trace" if cl.status in ("trace", "pending") \
                else "bad"
            c[key] += 1
        pills = []
        if c["ok"]:
            pills.append(f'<span class="pill ok">✓ {c["ok"]} claim{"s" if c["ok"] > 1 else ""} '
                         "checked</span>")
        if c["bad"]:
            pills.append(f'<span class="pill bad">✗ {c["bad"]} failing</span>')
        if c["trace"]:
            pills.append(f'<span class="pill dim" title="build the page with --waves to check '
                         f'them">{c["trace"]} on the trace, not checked here</span>')
        if s.at and s.k is not None:
            pills.append(f'<span class="pill"><code>{_e(s.at.get("test"))}</code> @ cycle '
                         f"{s.k:,}</span>")
        elif s.at:
            pills.append(f'<span class="pill dim"><code>{_e(s.at.get("test"))}</code></span>')
        if s.operands:
            ops = ", ".join(f"{k} = {v}" for k, v in s.operands.items())
            pills.append(f'<span class="pill"><code>{_e(ops)}</code></span>')
        for short, full in s.records:
            href = record_href(site, full)
            inner = f'<a href="{_e(href)}">{_e(short)}</a>' if href else _e(short)
            pills.append(f'<span class="pill rec mono" title="record {_e(full)}">{inner}</span>')
        claims = ""
        if s.claims:
            claims = ('<details class="claims"><summary>What the checker verified</summary>'
                      '<ul>' + "".join(tour_mod.claim_html(cl) for cl in s.claims) + "</ul>"
                      "</details>")
        view = {"blocks": "block diagram", "fsm": "state machine", "operators": "operators",
                "gates": "gates", "columns": "column profile", "waveform": "waveform"}.get(
                    s.view, s.view)
        arts.append(
            f'<article class="tour-step" id="tour-{_e(s.id)}" data-step="{s.index}">'
            f'<p class="step-meta">Step {s.index + 1} of {n} · <a href="#m-{_e(s.module)}">'
            f"<code>{_e(s.module)}</code></a> · {_e(view)}</p>"
            f'<h2 class="step-title">{_code_title(s.title)}</h2>'
            f'<p class="notice">{s.notice_html}</p>'
            f'<p class="pills">{"".join(pills)}</p>{claims}</article>')
    data = tour_mod.page_data(t)
    notes = "".join(f"<li>{_e(x)}</li>" for x in t.notes)
    return (f'<section class="view tour" id="tour" data-title="{_e(t.title)} · '
            f'{_e(site.title)}">{stamp}'
            f'<div class="tour-head"><p class="kicker">Guided tour</p><h1>{_code_title(t.title)}'
            f"</h1>" + (f'<p class="lede">{t.summary_html}</p>' if t.summary_html else "")
            + f'<p class="bridge meta">{" · ".join(links)}</p></div>'
            '<div class="tour-bar noprint" role="navigation" aria-label="tour steps">'
            '<button type="button" data-tour="prev" aria-label="previous step">◀ prev</button>'
            f'<span class="dots">{dots}</span>'
            '<button type="button" data-tour="next" aria-label="next step">next ▶</button>'
            "</div>" + "".join(arts)
            + '<div id="tour-stage" class="tour-stage noprint"></div>'
            '<p class="tour-actions noprint"><a class="inspect" href="#overview">Inspect the '
            'full module ›</a><button type="button" class="spot-btn" aria-pressed="true">'
            'spotlight: on</button><button type="button" class="exp-btn" data-export="">'
            "standard viewers ↗</button></p>"
            '<p class="caption">Steps are the author\'s (tour.toml); each one shows a view '
            "derived from the design, and every name, number and claim in it is checked "
            "against the design and the records by <code>asp doc --check</code>"
            + (" (trace claims with <code>--waves</code>)" if not t.traced else "") + ".</p>"
            + (f"<ul class=\"meta\">{notes}</ul>" if notes else "")
            + behaviour.script_json(data, "tour-data") + "</section>")


def csp(js: str) -> str:
    """A content-security policy that lets only the page's own script run (its hash) and
    the page load nothing: no network, no other script, data: images only."""
    import base64
    import hashlib

    h = base64.b64encode(hashlib.sha256(js.encode()).digest()).decode()
    return ('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            f"script-src 'sha256-{h}'; style-src 'unsafe-inline'; img-src data:; "
            "base-uri 'none'; form-action 'none'\">")


def checks_view(site: Site) -> str:
    if not site.problems:
        body = "<p>Every backticked reference in the prose resolves, and every header tag " \
               "agrees with the elaborated ports.</p>"
    else:
        rows = "".join(
            f'<tr><td><a href="#{_where_href(p.where)}">'
            f"{_e(p.where)}</a></td><td>{('<code>' + _e(p.text) + '</code>') if p.text else ''}"
            f"</td><td>{_inline_code(p.reason)}</td></tr>" for p in site.problems)
        body = ("<p>What <code>asp doc --check</code> reports (exit 1 while any remain).</p>"
                '<div class="tablewrap"><table><thead><tr><th>where</th><th>text</th><th>'
                "problem</th></tr></thead><tbody>" + rows + "</tbody></table></div>")
    return (f'<section class="view" id="checks" data-title="checks · {_e(site.title)}">'
            f"<h1>Checks<span class=\"kind\">prose against structure</span></h1>{body}</section>")


def nav(site: Site) -> str:
    items = []
    for depth, name in site.tree:
        md = site.modules[name]
        tag = ""
        if site.root is not None and md.origin == "study" and not (
                md.evidence and md.evidence.tested_alone):
            tag = '<span class="tag" title="not tested alone">untested</span>'
        items.append(f'<li class="d{min(depth, 4)}"><a href="#m-{_e(name)}" data-view="m-'
                     f'{_e(name)}"><span class="mono">{_e(name)}</span>{tag}</a></li>')
    n = len(site.problems)
    tour = ""
    if site.tour is not None and site.tour.steps:
        steps = "".join(f'<li class="d1"><a href="#tour/{_e(st.id)}" data-step="{st.index}">'
                        f"{st.index + 1} {_e(_plain(st.title))}</a></li>"
                        for st in site.tour.steps)
        tour = (f'<li><a href="#tour" data-view="tour"><b>Guided tour</b> '
                f"({len(site.tour.steps)})</a></li>{steps}")
    checks_li = (f'<li><a href="#checks" data-view="checks">Checks ({n})</a></li>'
                 if n else "")
    return ('<nav class="side" id="side" aria-label="modules"><ul>' + tour
            + '<li><a href="#overview" data-view="overview">Overview</a></li>'
            + checks_li + '</ul>'
            '<div class="label">Hierarchy</div><ul class="tree">' + "".join(items)
            + "</ul></nav>")


def footer(site: Site) -> str:
    bits = []
    where = site.root.name if site.root else "sources"
    if site.commit:
        dirty = (f' <span class="dirty">uncommitted changes: {_e(", ".join(site.dirty_files[:8]))}'
                 f"{' …' if len(site.dirty_files) > 8 else ''}</span>" if site.dirty else "")
        bits.append(f"Generated by <code>asp doc</code> from {_e(where)} at commit "
                    f"<code>{_e(site.commit)}</code>{dirty}.")
    else:
        bits.append(f"Generated by <code>asp doc</code> from {_e(where)} (not a git "
                    "checkout: not reproducible from a commit).")
    if site.pins:
        bits.append("Pinned from other studies: " + _e("; ".join(site.pins)) + ".")
    if site.point:
        bits.append("Parameters: " + ", ".join(f'<span class="pv">{_e(k)}={_e(v)}</span>'
                                               for k, v in site.point.items()) + ".")
    bits.append("Tools: " + _e(", ".join(f"{k} {v}" for k, v in site.tools.items() if v)) + ".")
    if site.records:
        bits.append(f"{site.records} active records read.")
    return '<footer class="foot">' + " ".join(bits) + "</footer>"


def render(site: Site) -> str:
    css = _data("page.css")
    js = _data("page.js")
    banner = f'<div class="private">{PRIVATE_STAMP}</div>' if site.private else ""
    views = ([tour_view(site)] if site.tour is not None else []) + [overview(site)] \
        + [module_view(site.modules[n], site) for n in site.order] + [checks_view(site)]
    point = ", ".join(f"{k}={v}" for k, v in site.overrides.items())
    return (
        '<!doctype html>\n<html lang="en" class="nojs"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(site.title)} · design</title>"
        f'<meta name="generator" content="asp doc">{csp(js)}<style>{css}</style></head><body>'
        + banner
        + '<header class="topbar"><button id="nav-btn" type="button" class="noprint" '
        'aria-controls="side" aria-expanded="false">☰ contents</button>'
        '<span class="brand">' + _e(site.title)
        + f'<small>design browser{(" · " + _e(point)) if point else ""}</small></span>'
        '<span class="spacer"></span>'
        '<div class="search noprint" role="search"><input id="q" type="search" '
        'placeholder="search modules, signals, tests  ( / )" aria-label="search modules, '
        'signals, registers and tests" autocomplete="off" aria-controls="qres" '
        'aria-expanded="false"><ul id="qres" role="listbox" hidden></ul></div>'
        '<button id="theme" type="button" class="noprint" '
        'aria-label="switch light and dark theme">theme</button></header>'
        '<div class="layout">' + nav(site) + "<main>" + "".join(views) + footer(site)
        + "</main></div>"
        '<div id="sigcard" class="sigcard" role="dialog" aria-label="signal" hidden></div>'
        + behaviour.script_json(behaviour.search_index(site), "search-index")
        + behaviour.script_json(_export_data(site), "export-data")
        + f"<script>{js}</script></body></html>\n")
