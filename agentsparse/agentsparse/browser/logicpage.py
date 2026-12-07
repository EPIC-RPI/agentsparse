"""Page fragments of the logic views: the tabs over a module's structure (blocks,
operators, gates, columns), the operand panel that drives the evaluator, and each view's
caption stating what it is derived from."""

from __future__ import annotations

import json
from html import escape
from typing import Any

from . import symbols

# The views' modules (logic, gates) need NumPy; they are imported where a page with logic
# views is rendered, so `asp --help` and pages without them work on a host without it.


def _e(x: Any) -> str:
    return escape(str(x), quote=True)


def _code_list(names: list[str]) -> str:
    return ", ".join(f"<code>{_e(n)}</code>" for n in names)


OPS_LEGEND = symbols.legend() + (
    '<span><svg width="22" height="14"><rect x="1" y="1" width="20" height="12" rx="2" '
    'fill="var(--reg-bg)" stroke="var(--reg-stroke)"/></svg>register (clocked)</span>'
    '<span><b class="fl">×N</b> N cells of one loop, drawn once</span>')


def structure(md: Any, site: Any, blocks_html: str, figure: Any) -> str:
    """The Structure section's figures: tabs when the module has logic views."""
    ld = md.logic
    if ld is None:
        note = (f'<p class="meta">No logic view: {_e(md.logic_note)}.</p>'
                if md.logic_note else "")
        return blocks_html + note
    tabs = [("blocks", "blocks"), ("ops", "operators")]
    if ld.gates is not None:
        tabs.append(("gates", "gates"))
    if ld.arith is not None:
        tabs.append(("cols", "columns"))
    default = ld.default
    bar = "".join(
        f'<button type="button" role="tab" data-lt="{k}" aria-selected='
        f'"{"true" if k == default else "false"}">{_e(label)}</button>' for k, label in tabs)
    panels = [_panel("blocks", default, blocks_html), _panel("ops", default, ops(ld, figure))]
    if ld.gates is not None:
        panels.append(_panel("gates", default, gates_panel(md, ld, figure, site)))
    if ld.arith is not None:
        panels.append(_panel("cols", default, cols_panel(ld, figure)))
    data = json.dumps(ld.page_data(), separators=(",", ":"), ensure_ascii=False)
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--")
    return (f'<div class="lviews" data-mod="{_e(md.name)}" data-default="{default}">'
            f'<div class="ltabs noprint" role="tablist" aria-label="views of the structure">'
            f"{bar}</div>" + "".join(panels)
            + f'<script type="application/json" class="lg-data">{data}</script></div>')


def _panel(key: str, default: str, body: str) -> str:
    hidden = "" if key == default else " data-off"
    return f'<div class="lpanel" data-lp="{key}"{hidden}>{body}</div>'


def _operands(ld: Any) -> str:
    srcs = ld.sources
    if not srcs:
        return ""
    from .diagram import GLOBAL

    fields = []
    for i, s in enumerate(srcs):
        if s.kind == "in" and GLOBAL.match(s.label) and "clk" in s.label:
            continue  # a clock has no value to type
        w = len(s.bits)
        kind = {"in": "input", "reg": "register", "mem": "memory read", "child": "child"}[
            s.kind]
        fields.append(f'<label class="lsrc-f" title="{_e(kind)} {_e(s.label)}, {w} bit'
                      f'{"s" if w != 1 else ""}"><code>{_e(s.label)}</code><input type="text" '
                      f'data-src="{i}" spellcheck="false" autocomplete="off" '
                      f'placeholder="{w}b" aria-label="{_e(s.label)}"></label>')
    many = len(srcs) > 10
    body = "".join(fields)
    if many:
        body = (f"<details><summary>set source values ({len(srcs)} sources: inputs, "
                f"register outputs, memory and child outputs)</summary>{body}</details>")
    hint = ("Type operand values (decimal, <code>-5</code>, <code>0x1f</code>, "
            "<code>0b101</code>) and every wire shows its value."
            if ld.combinational else
            "Pick a cycle in the waveform below, or type values for the inputs and register "
            "outputs, and every wire shows its value.")
    return ('<div class="lsrc noprint"><div class="lsrc-h">'
            f'<span>{hint}</span><span class="lsrc-t">'
            f'<button type="button" data-l="radix" title="number format">{ld.radix}</button>'
            '<button type="button" data-l="clear">clear</button></span></div>'
            f'<div class="lsrc-fs">{body}</div><div class="lsrc-st" aria-live="polite"></div>'
            "</div>")


def ops(ld: Any, figure: Any) -> str:
    from . import logic

    ov = ld.op
    if not ld.op_svg:
        return (f'<p class="meta">No operator drawing: {_e(ov.note)}. The gate view and the '
                "tables still describe it.</p>" + _operands(ld))
    def with_button(fig: str, label: str) -> str:
        return fig.replace('<span class="tools noprint">', '<span class="tools noprint">'
                           f'<button type="button" data-act="unfold">{label}</button>', 1)

    fig = figure(ld.op_svg, OPS_LEGEND)
    if ld.unfolded_svg:  # two figures, each with its own pan and zoom
        fig = (f'<div class="lfold" data-f="folded">{with_button(fig, "unfold loops")}</div>'
               f'<div class="lfold" data-f="unfolded" data-off>'
               f'{with_button(figure(ld.unfolded_svg, OPS_LEGEND), "fold loops")}</div>')
    cap = [f"Derived from yosys's word-level netlist of this module (<code>"
           f"{_e(logic.OP_PASSES)}</code>, no mapping): {ov.cells} cells. Each cell links to "
           "its source line; wires carry the source's names (a slice of a net is written "
           "<code>net[hi:lo]</code>, a width as <code>/n</code>)."]
    if ov.absorbed:
        cap.append(f"{ov.absorbed} reset or hold multiplexer(s) in front of registers are "
                   "drawn as the register's reset value and enable pin (they stay in the "
                   "netlist and the evaluator computes them).")
    if ov.folds:
        cap.append("Cells made by one loop are drawn once with their count; members wired "
                   "differently are drawn separately. Click a wire to see the gates that "
                   "compute it.")
    else:
        cap.append("Click a wire to see the gates that compute it.")
    if ov.unevaluated:
        cap.append("Not evaluated (no value shown): " + ", ".join(
            f"{n} × <code>{_e(t)}</code>" for t, n in ov.unevaluated.items()) + ".")
    if ld.trace is not None:
        t = ld.trace
        if t["mismatches"]:
            cap.append(f'<span class="bad">The evaluator disagrees with the trace on '
                       f"{len(t['mismatches'])} of {t['compared']:,} values.</span>")
        elif t["compared"]:
            cap.append(f"Checked against the waveform: {t['compared']:,} traced values of "
                       f"{_code_list(t['signals'][:6])} at {t['cycles']:,} kept "
                       f"{'cycles' if not ld.combinational else 'steps'} agree with the "
                       "evaluator.")
    folds = ""
    if ov.folds:
        items = "".join(f"<li>{_inline(f)}</li>" for f in ov.folds)
        folds = (f'<details class="lfolds"><summary>{len(ov.folds)} fold(s)</summary><ul>'
                 f"{items}</ul></details>")
    return _operands(ld) + fig + f'<p class="caption">{" ".join(cap)}</p>' + folds


def _inline(text: str) -> str:
    import re

    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`", text):
        out.append(_e(text[pos:m.start()]))
        out.append(f"<code>{_e(m.group(1))}</code>")
        pos = m.end()
    out.append(_e(text[pos:]))
    return "".join(out)


COST_TIERS = ("route_fpga", "synth_fpga", "est_fpga", "est_hls", "route_asic", "synth_asic")


def _cost_lines(md: Any, site: Any) -> str:
    """One record per cost tier (at this page's point when there is one), beside the gate
    counts; every record is listed under Evidence."""
    e = md.evidence
    none = ('<p class="meta">No cost record of this module at this point, so no LUT or area '
            "figure stands beside the gate counts" + (" (other points and variants are under "
                                                       "Evidence)" if e and e.cost else "")
            + ".</p>")
    if e is None or not e.cost:
        return none
    picked = []
    for tier in COST_TIERS:
        items = [i for i in e.cost if i.tier == tier and not i.stale]
        here = [i for i in items if not i.elsewhere and not i.variant]
        if here:
            picked.append(here[0])
    if not picked:
        return none
    rows = []
    for i in picked:
        rid = _e(i.rid)
        if site.dossier:
            rid = f'<a href="{_e(site.dossier)}#r-{_e(i.full_id)}">{rid}</a>'
        where = f" <span class=\"meta\">(at {_e(i.elsewhere)})</span>" if i.elsewhere else ""
        var = f" <span class=\"meta\">{_e(i.variant)}</span>" if i.variant else ""
        rows.append(f"<li><code>{_e(i.tier)}</code>{var} {_e(i.text)}{where} "
                    f'<span class="mono meta">{rid}</span></li>')
    return ('<div class="lcost"><b>What the tools report for this module at this point</b> '
            f"(the study's records, the latest per tier; all {len(e.cost)} cost records are "
            "under Evidence):<ul>" + "".join(rows)
            + "</ul></div>")


def gates_panel(md: Any, ld: Any, figure: Any, site: Any) -> str:
    from . import gates as gates_mod
    from . import logic

    gv = ld.gates
    head = (f"<p><b>{gv.total:,} gates</b> in yosys's generic library after <code>"
            f"{_e(logic.GATE_PASSES)}</code>: {_e(gates_mod.counts_text(gv.counts))}"
            + (f"; {gv.flops:,} flip-flop bits" if gv.flops else "") + ".")
    if gv.abc_total:
        head += (f" After <code>{_e(logic.ABC_PASSES.split(';')[0])}</code>: "
                 f"{gv.abc_total:,} gates, depth {gv.abc_depth}.")
    head += ('</p><p class="lwarn">This is yosys\'s generic gate mapping of the source: it '
             "is neither Vivado's LUT mapping nor the ASAP7 netlist, and its counts are "
             "not a cost.</p>")
    sel = []
    panes = []
    first = True
    for nm, c in gv.cones.items():
        stat = (f"{c.gates} gate{'s' if c.gates != 1 else ''}, depth {c.depth}"
                if c.gates else "no gates")
        sel.append(f'<option value="{_e(nm)}">{_e(nm)} ({stat}'
                   f'{"" if c.svg else ", counts only"})</option>')
        info = (f'<p class="meta"><code>{_e(nm)}</code> ({c.width} bit'
                f'{"s" if c.width != 1 else ""}): <b>{stat}</b>'
                + (f" ({_e(gates_mod.counts_text(c.counts))})" if c.counts else "")
                + (f", computed from {_code_list(c.inputs)}" if c.inputs else "")
                + f". Its full cone back to the module's inputs and registers: "
                f"{c.full_gates} gates, depth {c.full_depth}."
                + (f" {_e(c.note)}." if c.note else "") + "</p>")
        fig = figure(c.svg, GATE_LEGEND) if c.svg else ""
        panes.append(f'<div class="lcone" data-net="{_e(nm)}"{"" if first else " data-off"}>'
                     f"{info}{fig}</div>")
        first = False
    picker = ""
    if sel:
        picker = ('<label class="lpick noprint">gates computing <select class="lcone-sel">'
                  + "".join(sel) + "</select></label>")
    whole = ""
    if gv.whole_svg:
        whole = (f"<details class=\"lwhole\"><summary>all {gv.total} gates of the module"
                 f"</summary>{figure(gv.whole_svg, GATE_LEGEND)}</details>")
    cap = ("A cone is drawn from the named nets that feed it (the local cone: the walk stops at "
           "every other named net and at the module's inputs and registers); inverters that "
           "only feed gates are drawn as input bubbles, and one that only follows an AND, OR "
           "or XOR as NAND, NOR or XNOR. Each gate links to the source line of the operator "
           f"it was mapped from. Cones above {gates_mod.GATE_DRAW} gates are given by their "
           "counts only.")
    return (head + _cost_lines(md, site) + picker + "".join(panes) + whole
            + f'<p class="caption">{cap}</p>')


GATE_LEGEND = ('<span>gates: AND, OR, XOR, MUX (0, 1, select); a bubble inverts; boxes on '
               "the left are the named nets the cone starts from (one pin per bit), on the "
               "right the computed net</span>")


def cols_panel(ld: Any, figure: Any) -> str:
    av = ld.arith
    out = [f'<p class="meta">Arithmetic on bit columns ({_e(av.why)}). Elaborated at '
           + (" · ".join(f"<span class=\"pv\">{_e(k)} = <b>{_e(v)}</b></span>"
                         for k, v in ld.params.items()) or "its defaults") + ".</p>"]
    if av.profiles:
        sel = "".join(f'<option value="{_e(p["net"])}">{_e(p["net"])} '
                      f'({len(p["bits"])} bits)</option>' for p in av.profiles)
        out.append('<label class="lpick noprint">column profile of <select class="lprof-sel">'
                   + sel + "</select></label>")
        for k, p in enumerate(av.profiles):
            off = "" if k == 0 else " data-off"
            out.append(f'<div class="lprof" data-net="{_e(p["net"])}"{off}>'
                       + figure(av.svgs[p["net"]], PROFILE_LEGEND) + "</div>")
        out.append('<p class="caption">Derived from the gate netlist (yosys generic gates, '
                   "the same as the gate view): for every bit of the chosen word, its full cone "
                   "back to the module's inputs. Rows: depth; gates; how many of those gates "
                   "each operator of the source contributes (gates keep the source location of "
                   "the operator they were mapped from); the input bits the bit depends on. "
                   "Bit 0 is on the right, as the columns of a multiplier array are "
                   "written.</p>")
    em = av.errmap
    if em is not None:
        out.append(_errmap(em))
    return "".join(out)


PROFILE_LEGEND = ('<span>shade: gates of that operator in the bit\'s cone (log scale); dot: '
                  "the bit depends on that input bit</span>")


def _errmap(em: Any) -> str:
    s = em.stats
    if not em.agrees:
        return (f'<h3>Error map</h3><div class="warnbox">No error map: {_e(em.note)}. Tried: '
                + "; ".join(_e(t) for t in em.tried) + "</div>")
    (alo, ahi), (blo, bhi) = em.a_range, em.b_range
    ticks = []
    for v in sorted({alo, alo // 2, 0, ahi // 2 + 1, ahi}):
        if alo <= v <= ahi:
            f = (v - alo) / (ahi - alo + 1)
            ticks.append(f'<span class="ty" style="top:{f * 100:.2f}%">{v}</span>')
    for v in sorted({blo, blo // 2, 0, bhi // 2 + 1, bhi}):
        if blo <= v <= bhi:
            f = (v - blo) / (bhi - blo + 1)
            ticks.append(f'<span class="tx" style="left:{f * 100:.2f}%">{v}</span>')
    stats = (f"Uniform over all {s['pairs']:,} pairs (not a workload): error on "
             f"{s['error_rate'] * 100:.1f} %, mean |e| "
             f"{s['med']:.3g}, worst {s['wce']:,} (from {s['min']:,} to {s['max']:,}), mean e "
             f"{s['bias']:+.3g}, mean relative |e| {s['mred'] * 100:.2f} %")
    return (f'<h3>Error map <code>{_e(em.y)} − {_e(em.a)}·{_e(em.b)}</code></h3>'
            f'<div class="lerr"><div class="lerr-plot"><img alt="error of every operand pair" '
            f'src="{em.png}" width="{bhi - blo + 1}" height="{ahi - alo + 1}">'
            f'<div class="lerr-ax">{"".join(ticks)}</div><span class="lerr-xl">{_e(em.b)} →'
            f'</span><span class="lerr-yl">{_e(em.a)} ↓</span></div>'
            f'<div class="lerr-side"><p class="lerr-key"><span class="kn"></span>result below '
            f'the exact value <span class="kp"></span>above <span class="kz"></span>exact</p>'
            f'<p class="meta">{_e(stats)}.</p><p class="lerr-read meta noprint" aria-live='
            '"polite">Hover the map for one pair.</p></div></div>'
            f'<p class="caption">Measured from the cell\'s twin <code>{_e(em.twin)}</code> as the '
            f"sidecar <code>{_e(em.sidecar)}</code> binds it at this point "
            f"(<code>{_e(em.cell)}</code>), on every operand pair with the replay harness's "
            "<code>cells.product_table</code>; the operator netlist evaluated on the same "
            f"{s['pairs']:,} pairs gives the same results (checked when the page was "
            "generated), so the map is also the RTL's. Hover values are computed by the "
            "page's evaluator from the netlist.</p>")
