"""Hand-offs to standard viewers: the design browser teaches, analysis happens elsewhere.

``asp doc`` writes, beside its working files (``build/hwdoc/export/`` in a study):

- ``netlist/<module>.yosys.json``: the module's elaborated netlist (yosys ``write_json``
  after ``proc; memory_collect; opt_expr; opt_clean``), alone and with parameterised child
  types renamed to their module names, for ``netlistsvg``, ``yosys -p "read_json ...;
  show"`` or any JSON netlist viewer;
- with ``--waves``, per module and test: ``waves/<module>__<test>.gtkw`` (GTKWave save
  file: the page's signal groups, radices, an enum translation filter
  ``<module>__<register>.gtkw_filter`` per state register, the cursor on the first tour
  anchor and named markers A..Z for the tour's steps, the testbench's marks and the
  measured latency's ends), ``<module>__<test>.sucl`` (Surfer command file: dividers,
  variables, formats, cursor) and ``<module>__<test>.surf.ron`` (Surfer state file);
- ``schematics/<module>.netlistsvg.svg`` only when the site config names a ``netlistsvg``
  binary under ``tools`` (nothing is bundled or installed; the page links the file and
  never inlines it, so the page is the same on every host).

A page opened from ``file://`` cannot start a program, so the page shows the commands to
copy and links to these files; nothing pretends to open a viewer.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAFE = re.compile(r"[^A-Za-z0-9_.-]")
MAX_MARKERS = 26
NETLISTSVG_TIMEOUT = 60


class ExportError(RuntimeError):
    """An export path would leave the export directory."""


@dataclass
class ModuleExport:
    module: str
    netlist: str = ""  # relative to the export directory
    vcd: str = ""  # absolute path of the trace, when kept
    schematic: str = ""  # relative, when rendered on this host
    tests: list[dict[str, str]] = field(default_factory=list)  # name, gtkw, sucl, ron
    markers: dict[str, list[tuple[str, int]]] = field(default_factory=dict)  # test -> (n, k)


@dataclass
class Export:
    root: Path
    modules: dict[str, ModuleExport] = field(default_factory=dict)
    netlistsvg: str = ""  # the binary used, when configured
    notes: list[str] = field(default_factory=list)


def slug(name: str) -> str:
    return SAFE.sub("_", name) or "_"


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ExportError(f"{rel} leaves {root}")
    return p


def _write(root: Path, rel: str, text: str) -> str:
    p = _inside(root, rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return rel


# ── netlists ────────────────────────────────────────────────────────────────────────────


def module_json(data: dict[str, Any], key: str) -> dict[str, Any]:
    """One module of a yosys JSON netlist, standalone: the module under its clean name
    and every child cell typed by its module's name (``$paramod$..\\child`` -> ``child``),
    with the children it instantiates kept as (empty) module declarations of their
    ports so a reader that resolves types finds them."""
    from . import elab

    mods = data.get("modules", {})
    names = {k: elab._base_name(k, m) for k, m in mods.items()}
    mod = json.loads(json.dumps(mods[key]))
    kids: dict[str, dict[str, Any]] = {}
    for cell in mod.get("cells", {}).values():
        t = cell.get("type", "")
        if t in mods:
            cell["type"] = names[t]
            ports = mods[t].get("ports", {})
            kids.setdefault(names[t], {"attributes": {"blackbox": "1".zfill(32)},
                                       "ports": json.loads(json.dumps(ports)), "cells": {},
                                       "netnames": {}})
    out = {"creator": data.get("creator", "yosys") + " (asp doc export)",
           "modules": {names[key]: mod}}
    for n, m in sorted(kids.items()):
        if n != names[key]:
            out["modules"][n] = m
    return out


def write_netlists(site: Any, ex: Export) -> None:
    done: set[str] = set()
    for name in site.order:
        md = site.modules[name]
        if not md.views or name in done:
            continue
        label, view = md.views[0]
        src = (getattr(site, "netlists", {}) or {}).get(label)
        if src is None or not Path(src).is_file():
            continue
        data = json.loads(Path(src).read_text())
        if view.key not in data.get("modules", {}):
            continue
        rel = _write(ex.root, f"netlist/{slug(name)}.yosys.json",
                     json.dumps(module_json(data, view.key), indent=1, sort_keys=True) + "\n")
        ex.modules.setdefault(name, ModuleExport(name)).netlist = rel
        done.add(name)


def netlistsvg_binary() -> tuple[str | None, list[str]]:
    """The site's ``netlistsvg`` (``tools.netlistsvg`` in site.json; never ``$PATH``) and
    its skin arguments (``tools.netlistsvg_skin``)."""
    from agentsparse.hwtools.site import load_site

    tools = load_site().get("tools", {}) or {}
    b = tools.get("netlistsvg")
    if not b or not Path(b).is_file() or not os.access(b, os.X_OK):
        return None, []
    skin = tools.get("netlistsvg_skin")
    return str(b), (["--skin", str(skin)] if skin else [])


def render_schematics(ex: Export) -> None:
    from agentsparse.hwtools import launch

    binary, skin = netlistsvg_binary()
    if binary is None:
        return
    ex.netlistsvg = binary
    for name, me in sorted(ex.modules.items()):
        if not me.netlist:
            continue
        rel = f"schematics/{slug(name)}.netlistsvg.svg"
        out = _inside(ex.root, rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        src = _inside(ex.root, me.netlist)
        p = launch.tool("netlistsvg", [str(src), "-o", str(out), *skin], exe=binary,
                        timeout=NETLISTSVG_TIMEOUT)
        if not p.ran:
            ex.notes.append(f"netlistsvg failed on {name}: {p.why()}")
            continue
        if p.returncode != 0 or not out.is_file():
            tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
            ex.notes.append(f"netlistsvg failed on {name}: {tail[0]}")
            continue
        me.schematic = rel


# ── waveform save files ─────────────────────────────────────────────────────────────────


def _ticks(t: Any, k: int, unit_ns: float) -> int:
    return round((t.t0_ns + k * t.period_ns) / unit_ns) if unit_ns else k


def markers(site: Any, name: str, t: Any) -> list[tuple[str, int]]:
    """(label, cycle) for one test: the tour's anchors on it, the testbench's marks, the
    measured latency's ends; at most 26 (A..Z)."""
    out: list[tuple[str, int]] = []
    tour = getattr(site, "tour", None)
    for s in (tour.steps if tour else []):
        if s.module == name and (s.at or {}).get("test") == t.name and s.k is not None:
            out.append((f"Tour_S{s.index + 1}_{s.id}", s.k))
    for k, label in t.marks:
        out.append((f"mark_{label}", k))
    lat = t.latency or {}
    if "from" in lat and "to" in lat:
        out.append((f"lat_from_{lat['from'][1]}", lat["from"][0]))
        out.append((f"lat_to_{lat['to'][1]}", lat["to"][0]))
    return [(re.sub(r"\s+", "_", n), k) for n, k in out[:MAX_MARKERS]]


def _full(mw: Any, path: str) -> str:
    raw = mw.raw.get(path, path)
    return f"{mw.scope}.{raw}" if mw.scope else raw


def _signed_ports(md: Any) -> set[str]:
    return {p.name for p in md.views[0][1].ports if p.signed} if md.views else set()


def gtkw(site: Any, md: Any, mw: Any, t: Any, vcd_rel: str, filters: dict[str, str]
         ) -> str:
    """A GTKWave save file for one test of ``md``."""
    marks = markers(site, md.name, t)
    tour_k = [k for n, k in marks if n.startswith("Tour_")]
    lat = t.latency or {}
    primary = tour_k[0] if tour_k else (lat["from"][0] if "from" in lat else 0)
    unit = mw.unit_ns
    named = [str(_ticks(t, k, unit)) for _, k in marks] + ["-1"] * (MAX_MARKERS - len(marks))
    lines = ["[*] written by asp doc: open with  gtkwave <dump.vcd> <this file>",
             f'[dumpfile] "{vcd_rel}"', "[timestart] 0", "[size] 1400 820",
             f"*-6.000000 {_ticks(t, primary, unit)} " + " ".join(named)]
    for i, (n, _k) in enumerate(marks):
        lines.append(f"[markername] {chr(65 + i)} {n}")
    signed = _signed_ports(md)
    for gi, g in enumerate(mw.signals.groups):
        members = [s for s in mw.signals.sigs if s.group == gi]
        if not members:
            continue
        label = re.sub(r"\s+", "_", g.label)
        lines += ["@800200" if g.open else "@c00200", f"-{label}"]
        for s in members:
            full = _full(mw, s.path)
            vec = f"{full}[{s.width - 1}:0]" if s.width > 1 and not full.endswith("]") else full
            if s.states and s.path in filters:
                lines += ["@2028", f"^1 {filters[s.path]}", vec]
            elif s.width == 1:
                lines += ["@28", full]
            elif s.path in signed:
                lines += ["@424", vec]
            else:
                lines += ["@22", vec]
        lines += ["@1000200" if g.open else "@1401200", f"-{label}"]
    return "\n".join(lines) + "\n"


def gtkw_filter(states: dict[str, str]) -> str:
    """``code label`` lines (the code as GTKWave writes the value in binary)."""
    return "".join(f"{code} {name}\n" for code, name in sorted(states.items()))


def sucl(md: Any, mw: Any, t: Any, primary: int) -> str:
    """A Surfer command file (``surfer <vcd> --command-file <this>``)."""
    signed = _signed_ports(md)
    lines = []
    for gi, g in enumerate(mw.signals.groups):
        members = [s for s in mw.signals.sigs if s.group == gi]
        if not members or not g.open:
            continue
        lines.append("divider_add " + re.sub(r"\s+", "_", g.label))
        for s in members:
            lines.append(f"variable_add {_full(mw, s.path)}")
            if s.width == 1:
                lines.append("item_set_format Binary")
            elif s.path in signed:
                lines.append("item_set_format Signed")
    lines.append(f"cursor_set {_ticks(t, primary, mw.unit_ns)}")
    return "\n".join(lines) + "\n"


def surf_ron(md: Any, mw: Any, t: Any, vcd_abs: str, marks: list[tuple[str, int]],
             primary: int) -> str:
    """A Surfer state file (RON). Surfer's state format changes between releases; the
    command file (``.sucl``) is the stable hand-off and this is a convenience."""
    items, order = [], []
    k = 0
    for gi, g in enumerate(mw.signals.groups):
        members = [s for s in mw.signals.sigs if s.group == gi]
        if not members or not g.open:
            continue
        items.append(f'        {k}: Divider((name: Some({json.dumps(g.label)}))),')
        order.append(str(k))
        k += 1
        for s in members:
            parts = _full(mw, s.path).split(".")
            strs = ", ".join(json.dumps(p) for p in parts[:-1])
            fmt = "Binary" if s.width == 1 else "Hexadecimal"
            items.append(f'        {k}: Variable((variable_ref: (path: (strs: [{strs}]), '
                         f'name: {json.dumps(parts[-1])}), format: Some("{fmt}"))),')
            order.append(str(k))
            k += 1
    ms = ", ".join(f"{i}: {_ticks(t, kk, mw.unit_ns)}" for i, (_n, kk) in enumerate(marks[:10]))
    return ("// Surfer state written by asp doc; if this Surfer release rejects it, use the "
            ".sucl command file\n(\n    waves: Some((\n"
            f"        source: File({json.dumps(vcd_abs)}),\n        format: Vcd,\n"
            "        displayed_items: {\n" + "\n".join(items) + "\n        },\n"
            f"        displayed_items_order: [{', '.join(order)}],\n"
            f"        cursor: Some({_ticks(t, primary, mw.unit_ns)}),\n"
            f"        markers: {{{ms}}},\n    )),\n)\n")


def write_waves(site: Any, ex: Export) -> None:
    for name in site.order:
        md = site.modules[name]
        mw = md.wave
        if mw is None or not mw.tests:
            continue
        me = ex.modules.setdefault(name, ModuleExport(name))
        if mw.vcd is None or not Path(mw.vcd).is_file():
            ex.notes.append(f"{name}: the trace was too large to keep; no save files")
            continue
        me.vcd = str(Path(mw.vcd).resolve())
        filters: dict[str, str] = {}
        for s in mw.signals.sigs:
            if s.states:
                rel = _write(ex.root, f"waves/{slug(name)}__{slug(s.path)}.gtkw_filter",
                             gtkw_filter(s.states))
                filters[s.path] = str(_inside(ex.root, rel))
        for t in mw.tests:
            base = f"waves/{slug(name)}__{slug(t.name)}"
            marks = markers(site, name, t)
            tour_k = [k for n, k in marks if n.startswith("Tour_")]
            lat = t.latency or {}
            primary = tour_k[0] if tour_k else (lat["from"][0] if "from" in lat else 0)
            g = _write(ex.root, base + ".gtkw", gtkw(site, md, mw, t, me.vcd, filters))
            c = _write(ex.root, base + ".sucl", sucl(md, mw, t, primary))
            r = _write(ex.root, base + ".surf.ron", surf_ron(md, mw, t, me.vcd, marks, primary))
            me.tests.append({"name": t.name, "gtkw": g, "sucl": c, "ron": r})
            me.markers[t.name] = marks


def write(site: Any, root: Path, *, schematics: bool = True) -> Export:
    """Every export of ``site`` into ``root``."""
    ex = Export(root)
    root.mkdir(parents=True, exist_ok=True)
    write_netlists(site, ex)
    write_waves(site, ex)
    if schematics:
        render_schematics(ex)
    return ex


def page_data(site: Any, export_rel: str, page_dir: Path) -> dict[str, Any]:
    """What the page's export dialog shows, the same on every host: paths relative to the
    page, the commands to copy (independent of whether netlistsvg exists here)."""
    out: dict[str, Any] = {"dir": export_rel, "mods": {}}
    for name in site.order:
        md = site.modules[name]
        if not md.views:
            continue
        d: dict[str, Any] = {"json": f"{export_rel}/netlist/{slug(name)}.yosys.json",
                             "svg": f"{export_rel}/schematics/{slug(name)}.netlistsvg.svg"}
        mw = md.wave
        if mw is not None and mw.tests:
            if mw.vcd is not None:
                d["vcd"] = os.path.relpath(Path(mw.vcd).resolve(),
                                           page_dir.resolve()).replace(os.sep, "/")
            d["tests"] = [{"n": t.name,
                           "base": f"{export_rel}/waves/{slug(name)}__{slug(t.name)}",
                           "marks": [[n, k] for n, k in markers(site, name, t)]}
                          for t in mw.tests]
        out["mods"][name] = d
    return out
