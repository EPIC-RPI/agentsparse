"""Page fragments that tie time to structure: the per-module test list ("start here"),
the waveform viewer with its data, the signal facts behind the signal card (driver, loads,
source line), and the search index. The viewer itself is ``data/page.js``; everything it
draws is in the JSON written here, which comes from the trace (``wave``), the netlist
(``elab``) and the source (``lint.sv``)."""

from __future__ import annotations

import json
from html import escape
from typing import Any

from . import wave
from .diagram import GLOBAL, _fmt


def _e(x: Any) -> str:
    return escape(str(x), quote=True)


def script_json(obj: Any, ident: str, cls: str = "") -> str:
    text = json.dumps(obj, separators=(",", ":"), sort_keys=False, ensure_ascii=False)
    text = text.replace("</", "<\\/").replace("<!--", "<\\!--")
    c = f' class="{cls}"' if cls else ""
    return f'<script type="application/json" id="{_e(ident)}"{c}>{text}</script>'


def _first_line(doc: str) -> str:
    return " ".join(doc.strip().split("\n\n")[0].split())


# ── start here: the tests ───────────────────────────────────────────────────────────────


def tests_card(md: Any) -> str:
    if not md.testbench:
        return ""
    text = md.testbench["text"]
    summary = wave.tb_summary(text)
    waves = {t.name: (i, t) for i, t in enumerate(md.wave.tests)} if md.wave else {}
    skipped = set(md.wave.skipped) if md.wave else set()
    rows = []
    for t in md.tests:
        status = ""
        if t.name in waves:
            st = waves[t.name][1].status
            status = (f'<span class="badge {"ok" if st == "pass" else "warn"}">'
                      f'{"passed" if st == "pass" else "failed"}</span>')
        elif t.name in skipped:
            status = '<span class="badge dim">skipped</span>'
        elif t.skip:
            status = f'<span class="badge dim" title="skip={_e(t.skip)}">may skip</span>'
        doc = (f"<div>{_e(_first_line(t.doc))}</div>" if t.doc else
               '<div class="meta">no docstring</div>')
        links = [f'<a href="#tb-{_e(md.name)}-L{t.line}">source, line {t.line}</a>']
        if t.name in waves:
            i, tw = waves[t.name]
            unit = md.wave.unit
            links.insert(0, f'<a href="#wave-{_e(md.name)}/{i}" data-wtest="{i}">waveform '
                            f'({tw.cycles:,} {unit}s)</a>')
        rows.append(f'<li><code>{_e(t.name)}</code> {status}{doc}<div class="meta">'
                    + " · ".join(links) + "</div></li>")
    if not rows:
        rows.append('<li class="meta">No <code>@cocotb.test</code> found in the file.</li>')
    timing = ""
    if md.wave and md.wave.timing_golden:
        timing = (f'<p class="meta">The testbench checks cycle timing against '
                  f"<code>{_e(md.wave.timing_golden)}</code> (the header's "
                  "<code>Golden-timing:</code>).</p>")
    checks = wave.timing_checks(text)
    if checks:
        timing += ('<p class="meta">Cycle counts asserted in the testbench: '
                   + "; ".join(f'<a href="#tb-{_e(md.name)}-L{n}">line {n}</a> '
                               f"<code>{_e(s)}</code>" for n, s in checks[:3]) + "</p>")
    lead = f"<p>{_e(summary)}</p>" if summary else ""
    return (f'<div class="card start" id="tests-{_e(md.name)}"><div class="clabel">Start here: '
            f'what the testbench checks</div>{lead}<ol class="tests">' + "".join(rows)
            + f"</ol>{timing}<p class=\"meta\" style=\"margin:.4rem 0 0\">Derived from "
            f"<a href=\"#tb-{_e(md.name)}\"><code>{_e(md.testbench['rel'])}</code></a>: every "
            "cocotb test in the order cocotb runs it, with the first paragraph of its "
            "docstring.</p></div>")


# ── the waveform viewer ─────────────────────────────────────────────────────────────────


VIEWER_BAR = (
    '<div class="wv-bar noprint" role="toolbar" aria-label="waveform controls">'
    '<span class="grp"><button type="button" data-w="prev-ev" title="previous event '
    '(shift+←)" aria-label="previous event">◀◀ event</button>'
    '<button type="button" data-w="prev-chg" disabled title="select a signal to jump to '
    'its previous change (p)" aria-label="previous signal change">‹Δ</button>'
    '<button type="button" data-w="prev" title="previous cycle (←)" '
    'aria-label="previous cycle">◀</button>'
    '<button type="button" data-w="next" title="next cycle (→)" aria-label="next cycle">▶'
    '</button><button type="button" data-w="next-chg" disabled title="select a signal to '
    'jump to its next change (n)" aria-label="next signal change">Δ›</button>'
    '<button type="button" data-w="next-ev" title="next event (shift+→)" '
    'aria-label="next event">event ▶▶</button></span>'
    '<span class="wv-at-wrap"><span class="wv-at" aria-hidden="true"></span>'
    '<button type="button" class="wv-clr" data-w="clear" hidden title="clear cycle cursor '
    '(Esc)" aria-label="clear cycle cursor">×</button></span>'
    '<input type="text" class="wv-goto" inputmode="numeric" placeholder="go to…" '
    'title="jump to cycle number (Enter)" aria-label="jump to cycle">'
    '<span class="grp"><button type="button" data-w="out" aria-label="zoom out">−</button>'
    '<button type="button" data-w="in" aria-label="zoom in">+</button>'
    '<button type="button" data-w="fit">fit</button></span>'
    '<span class="grp"><button type="button" data-w="radix" title="global number format '
    '(click any signal value to override per signal)">hex</button>'
    '<button type="button" data-w="mark" disabled aria-pressed="false" title="drop or clear '
    'reference cursor A (shift+click waveform) to measure Δ cycles">A/B</button>'
    '<button type="button" data-w="dock" aria-pressed="false" title="pin the waveform to '
    'the bottom of the window while you read the diagrams">pin bottom</button></span></div>')


def viewer(md: Any, site: Any) -> str:
    mw = md.wave
    if mw is None:
        if md.wave_note:
            return (f'<h2 id="wave-{_e(md.name)}">Behaviour in simulation</h2><p class="meta">'
                    f"No waveform: {_e(md.wave_note)}.</p>")
        if md.testbench and site.root is not None and md.origin == "study":
            return (f'<h2 id="wave-{_e(md.name)}">Behaviour in simulation</h2><p class="meta">'
                    "Generate the page with <code>asp doc --waves</code> to run this testbench "
                    "with a trace and step through each test here.</p>")
        return ""
    tabs = []
    for i, t in enumerate(mw.tests):
        bad = "" if t.status == "pass" else ' <span class="badge warn">failed</span>'
        tabs.append(f'<button type="button" role="tab" data-t="{i}" aria-selected='
                    f'"{"true" if i == 0 else "false"}"><code>{_e(t.name)}</code>{bad}</button>')
    data = mw.as_json()
    data["module"] = md.name
    size = len(json.dumps(data, separators=(",", ":")))
    first = mw.tests[0] if mw.tests else None
    static = (f'<div class="wv-static">{wave.static_svg(mw, first)}<p class="caption">The '
              f"first {min(wave.STATIC_CYCLES, first.segs[0][1] - first.segs[0][0])} "
              f"{mw.unit}s of <code>{_e(first.name)}</code> (the interactive viewer replaces "
              "this drawing when script runs).</p></div>") if first else ""
    unit = mw.unit
    caption = [f"From a fresh simulation of <code>{_e(mw.source)}</code> (Verilator with a VCD "
               f"trace, <code>COCOTB_RANDOM_SEED={_e(mw.seed)}</code>), split at the test "
               "boundaries cocotb records."]
    if unit == "cycle":
        caption.append("A cycle's value is the one sampled at the rising clock edge that ends "
                       "it.")
    else:
        caption.append("Combinational: no clock, so each step is one change of the inputs, "
                       "and its value is the settled response.")
    caption.append("Long tests keep windows around their events (markers, the first input "
                   "transfer, state changes, the first output of each burst) at full "
                   "resolution; a hatched gap keeps only how often each signal changed.")
    caption.append(f"Waveform data: {size / 1024:,.0f} KiB of this page (budget "
                   f"{wave.TEST_BYTES // 1024} KiB per test, {wave.MODULE_BYTES // 1024} KiB "
                   f"per module, {wave.PAGE_BYTES // 1024 // 1024} MiB per page).")
    if mw.skipped:
        caption.append("Not traced (skipped): " + ", ".join(f"<code>{_e(s)}</code>"
                                                          for s in mw.skipped) + ".")
    if mw.signals.hidden:
        caption.append(f"{mw.signals.hidden} more internal nets are in the trace but not "
                       "shown.")
    if mw.truncated:
        caption.append("The trace was longer than the reader's change budget; its end is "
                       "not shown.")
    return (f'<h2 id="wave-{_e(md.name)}">Behaviour in simulation</h2>'
            '<p class="meta noprint">Click a cycle to inspect values on the diagrams above '
            "(green = transfer, amber = stall). Keys: <code>←/→</code> step, "
            "<code>Shift+←/→</code> event, <code>n/p</code> selected signal change, "
            "<code>Shift+click</code> A/B delta.</p>"
            f'<div class="wv" data-mod="{_e(md.name)}"'
            + (' data-truncated=""' if mw.truncated else "")  # for the state-machine jump
            + '><div class="wv-tests" role="tablist" '
            f'aria-label="tests">{"".join(tabs)}</div><p class="wv-doc"></p>{VIEWER_BAR}'
            '<div class="wv-body"><div class="wv-names-col">'
            '<input type="search" class="wv-filter noprint" placeholder="filter (a|b)…" '
            'title="filter signals by substring or | terms" aria-label="filter signals">'
            '<div class="wv-names"></div></div><div class="wv-plot">'
            '<canvas class="wv-canvas" tabindex="0" aria-label="waveform: click a cycle; '
            'arrow keys step"></canvas></div></div><div class="wv-read" aria-live="polite">'
            '</div><div class="wv-lat"></div>'
            + static + script_json(data, f"wd-{md.name}", "wv-data") + "</div>"
            + '<details class="wv-prov"><summary>Trace &amp; budget details</summary>'
            + f'<p class="caption">{" ".join(caption)}</p></details>')


# ── signal facts and search ─────────────────────────────────────────────────────────────


def signal_facts(md: Any) -> dict[str, list[Any]]:
    """name -> [kind, width, line, drivers, loads, interface] for the module's ports,
    registers, its children's ports and its declared nets, from the netlist and the
    source."""
    out: dict[str, list[Any]] = {}
    if not md.views:
        return out
    view = md.views[0][1]
    drv: dict[str, list[str]] = {}
    ld: dict[str, list[str]] = {}
    for e in view.edges:
        if GLOBAL.match(e.src[1]) or GLOBAL.match(e.dst[1]):
            continue
        tag = "" if e.kind == "wire" else " (logic)"
        drv.setdefault(_fmt(e.dst), []).append(_fmt(e.src) + tag)
        ld.setdefault(_fmt(e.src), []).append(_fmt(e.dst) + tag)
    groups = {p: g["name"] for g in md.interfaces for p in g["ports"]}
    lines = md.decl_lines
    for p in view.ports:
        out[p.name] = [f"{p.direction} port", p.width, lines.get(p.name, 0),
                       sorted(set(drv.get(p.name, []))), sorted(set(ld.get(p.name, []))),
                       groups.get(p.name, "")]
    for r in view.registers:
        kind = "state register" if r.states else "register"
        size = r.width * r.count
        out[r.name] = [kind, size, r.line or lines.get(r.name, 0),
                       sorted(set(drv.get(r.name, []))), sorted(set(ld.get(r.name, []))), ""]
    for inst in view.instances:
        for key in {k for k in list(drv) + list(ld) if k.startswith(inst.name + ".")}:
            out.setdefault(key, [f"port of {inst.name} ({inst.module})", 0, inst.line or 0,
                                 sorted(set(drv.get(key, []))), sorted(set(ld.get(key, []))),
                                 ""])
    for name, line in lines.items():
        out.setdefault(name, ["net", 0, line, [], [], ""])
    for name in list(out):
        if GLOBAL.match(name.split(".")[-1]):
            del out[name]
    return dict(sorted(out.items()))


def search_index(site: Any) -> list[list[str]]:
    """[label, kind, module, anchor]: modules, instances, tests and states of every module.
    The page's script adds every port, register and net from the modules' signal facts
    (``sf-<module>``), whose entries open the signal card."""
    out: list[list[str]] = []
    for name in site.order:
        md = site.modules[name]
        out.append([name, "module", name, f"#m-{name}"])
        if md.views:
            view = md.views[0][1]
            for inst in view.instances:
                out.append([inst.name, f"instance of {inst.module}", name, f"#m-{inst.module}"])
            for r in view.registers:
                for s in sorted(set(r.states.values())):
                    out.append([s, f"state of {r.name}", name, f"#fsm-{name}-{r.name}"])
        for t in md.tests:
            i = next((k for k, tw in enumerate(md.wave.tests) if tw.name == t.name), None) \
                if md.wave else None
            out.append([t.name, "test", name, f"#wave-{name}/{i}" if i is not None else
                        f"#tb-{name}-L{t.line}"])
    return out  # signals are added by the page's script from each module's facts
