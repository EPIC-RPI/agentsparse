"""Assemble everything the page shows, from the source tree at one parameter point.

Derived (from the elaborated source, the records and the files): hierarchy, block
diagrams, port groups, registers and memories, where each module is instantiated, line
numbers, effective parameters, evidence and staleness, reference resolution, the reading
order. Authored and shown as such: header tags, walkthrough prose, brief and verdict text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwdoc import check as core_check
from agentsparse.hwdoc import elab, refs
from agentsparse.hwdoc.inputs import (  # noqa: F401 - re-exported for hls.py and old callers
    PACKAGE_ROOT,
    DocError,
    Inputs,
    NoHardware,
    ToolAbsent,
    _func_source,
    _golden,
    _origin,
    no_hardware_text,
    study_inputs,
    unique_sources,
)
from agentsparse.study import build_root

from . import diagram, fsm, layout, svg
from . import evidence as ev_mod


@dataclass
class ModuleDoc:
    name: str
    file: Path | None = None  # absolute
    rel: str = ""  # as shown
    line: int = 0
    header: dict[str, Any] = field(default_factory=dict)
    header_lines: dict[str, int] = field(default_factory=dict)
    source: str = ""
    origin: str = "study"  # study, package, generated, other
    views: list[tuple[str, elab.ModuleView]] = field(default_factory=list)  # (design, view)
    diagram_svg: str = ""
    diagram: diagram.Diagram | None = None
    engine: str = ""
    parents: list[tuple[str, str]] = field(default_factory=list)  # (parent, instance)
    golden: dict[str, Any] | None = None  # {"rel", "function", "text", "line", "error"}
    golden_timing: dict[str, Any] | None = None
    testbench: dict[str, Any] | None = None  # {"rel", "text"}
    prose_html: str = ""
    prose_heading: str = ""
    warnings: list[str] = field(default_factory=list)
    evidence: ev_mod.ModEvidence | None = None
    interfaces: list[dict[str, Any]] = field(default_factory=list)  # groups as derived
    unlisted_ports: list[str] = field(default_factory=list)
    reached: bool = True  # instantiated in the primary design at this point
    path: list[tuple[str, str]] = field(default_factory=list)  # [(module, instance)] from top
    wave_note: str = ""
    wave: Any = None  # wave.ModuleWave: per-test waveforms (``--waves``)
    tests: list[Any] = field(default_factory=list)  # wave.TbTest of the testbench
    machines: list[tuple[Any, str]] = field(default_factory=list)  # (fsm.Machine, svg)
    decl_lines: dict[str, int] = field(default_factory=dict)  # port/net/param -> line
    logic: Any = None  # logicdoc.LogicDoc: operator, gate and arithmetic views
    logic_note: str = ""  # why there are none


@dataclass
class Site:
    title: str
    subtitle: str
    root: Path | None
    top: str
    point: dict[str, Any]
    overrides: dict[str, Any]
    modules: dict[str, ModuleDoc]
    order: list[str]  # module names, top-down (navigation tree order)
    tree: list[tuple[int, str]]  # (depth, module) for the navigation
    reading: list[tuple[str, str]]  # (module, why)
    designs: list[tuple[str, str]]  # (label, top)
    unit_text: str = ""
    questions: list[str] = field(default_factory=list)  # unused: the dossier answers them
    answers: dict[int, dict[str, Any]] = field(default_factory=dict)  # unused (hls.py)
    walk_preamble: str = ""
    unattached: list[str] = field(default_factory=list)  # walkthrough sections, no module
    problems: list[refs.Unresolved] = field(default_factory=list)
    commit: str = ""
    dirty: bool = False
    dirty_files: list[str] = field(default_factory=list)
    pins: list[str] = field(default_factory=list)  # files pinned from other studies
    tools: dict[str, str] = field(default_factory=dict)
    private: bool = False
    visibility: str = "open"
    notes: list[str] = field(default_factory=list)
    records: int = 0
    flavor: str = "rtl"
    dossier: str = ""  # relative link to the study's dossier.html when it exists
    audit: str = ""  # relative link to its audit.html (the record appendix) when it exists
    tour: Any = None  # tour.Tour, from tour.toml beside the study
    netlists: dict[str, Path] = field(default_factory=dict)  # design label -> yosys JSON
    export: Any = None  # export.Export, once written
    export_rel: str = ""  # the export directory relative to the page
    work: Path | None = None  # the working directory (``build/hwdoc`` in a study)
    page_dir: Path | None = None  # where the page is written (relative links start here)


# ── inputs ──────────────────────────────────────────────────────────────────────────────


def _git(root: Path, *args: str) -> str | None:
    from agentsparse.hwtools import launch

    p = launch.git(["-C", str(root), *args], timeout=60)
    return p.stdout if p.returncode == 0 else None


def git_state(root: Path, ignore: list[str]) -> tuple[str, bool, list[str]]:
    top = (_git(root, "rev-parse", "--show-toplevel") or "").strip()
    if not top:
        return "", False, []
    commit = (_git(root, "rev-parse", "--short=12", "HEAD") or "").strip()
    status = _git(root, "status", "--porcelain") or ""
    files = []
    for line in status.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        full = (Path(top) / path).resolve()
        if any(full == Path(i).resolve() or str(full).startswith(str(Path(i).resolve()) + "/")
               for i in ignore):
            continue
        files.append(path)
    return commit, bool(files), sorted(files)


def _testbench(name: str, hdr: dict[str, Any], module_file: Path | None, root: Path | None
               ) -> dict[str, Any] | None:
    bases = []
    if root is not None:
        bases.append(root)
    if module_file is not None:
        bases += [module_file.parent.parent, module_file.parent.parent.parent]
    for base in bases:
        d = base / (hdr.get("testbench") or f"tb/{name}")
        if not d.is_dir():
            continue
        files = sorted(d.glob(f"test_{name}.py")) or sorted(d.glob("test_*.py"))
        if files:
            return {"rel": _origin(files[0], root)[1], "text": files[0].read_text(
                errors="replace"), "path": files[0]}
    return None


# ── the build ───────────────────────────────────────────────────────────────────────────


def build(inp: Inputs) -> Site:
    from agentsparse.hwdoc import inputs as core_inputs

    st, private = core_inputs.privacy(inp)
    if st is not None and st.flavor == "hls":
        from . import hls

        return hls.build(inp, st)
    el = core_check.elaborate(inp)
    primary, designs, netlists, recipe = el.primary, el.designs, el.netlists, el.recipe
    svfiles, alone, work = el.svfiles, el.alone, inp.work / "elab"

    # State machines (a second yosys run per design that has an enum-typed register).
    machines: dict[str, list[fsm.Machine]] = {}
    for label, d in designs:
        if not fsm.state_registers(d):
            continue
        srcs, top, incs = recipe[label]
        for mod, ms in fsm.derive(srcs, top, incs, work / "fsm", d).items():
            machines.setdefault(mod, ms)

    headers, header_lines = core_check.header_records(svfiles)

    # Module documents.
    mods: dict[str, ModuleDoc] = {}
    for label, d in designs:
        for name in d.order():
            if name in mods:
                continue
            f, parsed = svfiles.get(name, (None, None))
            origin, rel = _origin(f, inp.root) if f else ("other", "")
            md = ModuleDoc(name=name, file=f, rel=rel, origin=origin,
                           header=headers.get(name, {}),
                           header_lines=header_lines.get(name, {}),
                           source=f.read_text(errors="replace") if f else "",
                           reached=label == "at this point")
            md.views = [(lbl, mv) for lbl, dd in designs for mv in dd.by_name(name)]
            md.parents = sorted({p for _, dd in designs for p in dd.parents(name)})
            if parsed and parsed.modules:
                md.line = next((m.line for m in parsed.modules if m.name == name), 1)
                pm = next((m for m in parsed.modules if m.name == name), None)
                if pm is not None:
                    for x in [*pm.params, *pm.decls, *pm.ports]:
                        md.decl_lines[x.name] = x.line
            mods[name] = md

    # Paths from the top (breadcrumbs).
    for label, d in designs:
        _paths(d, mods, label)

    # Golden functions, testbenches.
    for md in mods.values():
        md.golden = _golden(md.header.get("golden_ref"), md.file, inp.root)
        md.golden_timing = _golden(md.header.get("golden_timing_ref"), md.file, inp.root)
        md.testbench = _testbench(md.name, md.header, md.file, inp.root)
        if md.testbench:
            from . import wave

            md.tests = wave.tb_tests(md.testbench["text"])

    # Evidence.
    evid: dict[str, ev_mod.ModEvidence] = {}
    info: dict[str, Any] = {"records": 0, "notes": []}
    if inp.root is not None:
        aliases = ev_mod.sidecar_aliases(inp.root, set(mods))
        evid, info = ev_mod.collect(inp.root, inp.point, set(mods), check_stale=inp.check_stale,
                                    aliases=aliases)
        for name, e in evid.items():
            mods[name].evidence = e

    for name, ms in machines.items():
        if name in mods:
            for m in ms:
                edges = [(t.src, t.dst, t.condition) for t in m.transitions]
                fpl = layout.place_fsm(m.states, edges, m.reset, inp.engine)
                mods[name].machines.append(
                    (m, svg.render_fsm(m, fpl, title=f"State machine {m.register} of {name}")))

    # Diagrams.
    for md in mods.values():
        if not md.views:
            continue
        label, view = md.views[0]
        design = next(d for lbl, d in designs if lbl == label)
        dg = diagram.build(design, view.key, headers)
        pl = layout.place(dg, inp.engine)
        badges = {}
        for n in dg.nodes:
            if n.kind == "inst" and inp.root is not None:
                child = n.title
                e = mods.get(child).evidence if child in mods else None
                if mods.get(child) and mods[child].origin == "study" and not (
                        e and e.tested_alone):
                    badges[n.id] = "untested"
        md.diagram = dg
        md.engine = pl.engine
        md.diagram_svg = svg.render(dg, pl, title=f"Block diagram of {md.name}", badges=badges)
        md.warnings += dg.warnings
        from agentsparse.hwdoc import interfaces as ifc

        chk = ifc.parse(md.header.get("interfaces", []), [p.name for p in view.ports],
                        ignore={p.name for p in view.ports if diagram.GLOBAL.match(p.name)})
        md.interfaces = [{"name": g.name, "ports": g.ports, "text": g.text}
                         for g in chk.groups]
        md.unlisted_ports = chk.unlisted if md.header else []

    # Logic views (a module's own logic: operators, gates, columns).
    try:
        from . import logicdoc
    except ImportError as exc:  # the evaluator needs NumPy
        for md in mods.values():
            md.logic_note = f"the logic views need NumPy ({exc})"
    else:
        from . import tour as tour_mod

        logicdoc.attach(mods, designs, recipe, inp, headers,
                        keep=tour_mod.quick_cone_nets(inp.root))

    # Prose.
    res = core_check.resolver(mods, svfiles, inp)
    problems: list[refs.Unresolved] = []
    preamble, unattached, walk = core_check.prose(inp, mods, res, problems)
    core_check.module_problems(mods, walk, problems)

    # The unit, from the brief (the questions and their answers are the dossier's).
    unit_text = _unit_text(inp.root, res) if inp.root is not None else ""

    tree = _tree(designs, mods)
    order = [n for _, n in tree]
    commit, dirty, dirty_files = ("", False, [])
    git_root = inp.root or (Path(inp.sources[0]).parent if inp.sources else Path.cwd())
    ignore = [str(inp.out)] if inp.out else []
    if inp.root is not None:
        ignore.append(str(inp.root / "design.html"))  # this command's own default output
    if inp.root is not None:
        ignore.append(str(build_root(inp.root)))
    commit, dirty, dirty_files = git_state(git_root, ignore)
    tools = {"yosys": primary.tool}
    dot = layout.dot_binary()
    engines = sorted({m.engine for m in mods.values() if m.engine})
    if dot and "dot" in engines:
        tools["graphviz"] = _dot_version(dot)
    notes = list(info.get("notes", []))
    if alone:
        notes.append("Not instantiated at this point and elaborated on their own: "
                     + ", ".join(alone) + ".")
    site = Site(
        title=inp.title or inp.top, subtitle="design browser", root=inp.root, top=inp.top,
        point=inp.point, overrides=inp.overrides, modules=mods, order=order, tree=tree,
        reading=_reading(primary, mods), designs=[(lbl, d.modules[d.top].name)
                                                   for lbl, d in designs],
        unit_text=unit_text, walk_preamble=preamble,
        unattached=unattached, problems=problems, commit=commit, dirty=dirty,
        dirty_files=dirty_files, tools=tools, private=private,
        visibility=st.visibility if st else "open", notes=notes,
        records=int(info.get("records", 0)), flavor=st.flavor if st else "rtl",
        dossier=_study_link(inp, "dossier.html"), audit=_study_link(inp, "audit.html"))
    from . import tour as tour_mod

    site.netlists = netlists
    site.work = inp.work
    if inp.root is not None and st is not None:  # provenance: pinned files of other studies
        from agentsparse.flow import depends

        site.pins = depends.summary(inp.root, st.raw)
    _export_link(site, inp)
    site.tour = tour_mod.prepare(site, res)
    return site


def _export_link(site: Site, inp: Inputs) -> None:
    """Where the page will find the standard-viewer exports (``export.write``): the same
    on every host and whether or not they were written yet."""
    import os

    page_dir = (inp.out or (inp.root / "design.html" if inp.root else Path.cwd() / "doc.html")
                ).resolve().parent
    site.page_dir = page_dir
    site.export_rel = os.path.relpath((inp.work / "export").resolve(), page_dir).replace(
        os.sep, "/")


def _study_link(inp: Inputs, name: str) -> str:
    """``name`` (``dossier.html``, ``audit.html``) relative to the page, when the study has
    one beside it."""
    if inp.root is None or not (inp.root / name).is_file():
        return ""
    import os

    base = (inp.out or inp.root / "design.html").resolve().parent
    return os.path.relpath(inp.root / name, base).replace(os.sep, "/")


def _dot_version(binary: str) -> str:
    from agentsparse.hwtools import launch

    p = launch.tool("dot", ["-V"], exe=binary, timeout=30)
    m = re.search(r"version\s+(\S+)", p.stderr + p.stdout)
    return m.group(1) if m else ""


def _paths(d: elab.Design, mods: dict[str, ModuleDoc], label: str) -> None:
    top = d.modules[d.top]
    if top.name in mods and not mods[top.name].path:
        mods[top.name].path = [(top.name, "")]
    queue = [(d.top, [(top.name, "")])]
    while queue:
        key, path = queue.pop(0)
        for inst in d.modules[key].instances:
            child = d.modules.get(inst.key)
            if child is None:
                continue
            p = path + [(child.name, inst.name)]
            if child.name in mods and not mods[child.name].path:
                mods[child.name].path = p
            queue.append((inst.key, p))


def _tree(designs: list[tuple[str, elab.Design]], mods: dict[str, ModuleDoc]
          ) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    seen: set[str] = set()

    def visit(d: elab.Design, key: str, depth: int) -> None:
        mv = d.modules[key]
        if mv.name in seen:
            return
        seen.add(mv.name)
        out.append((depth, mv.name))
        for inst in mv.instances:
            if inst.key in d.modules:
                visit(d, inst.key, depth + 1)

    for _, d in designs:
        visit(d, d.top, 0)
    return out


def _reading(d: elab.Design, mods: dict[str, ModuleDoc]) -> list[tuple[str, str]]:
    """Top first, then each module's children in the order the data reaches them: by the
    number of steps from the module's inputs along buses (then along any connection)."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def steps(view: elab.ModuleView, bus_only: bool) -> dict[str, int]:
        dist: dict[str, int] = {}
        frontier = [f"port:{p.name}" for p in view.ports if p.direction == "input"
                    and not diagram.GLOBAL.match(p.name)]
        for f in frontier:
            dist[f] = 0
        while frontier:
            nxt = []
            for node in frontier:
                for e in view.edges:
                    if e.src[0] != node or (bus_only and e.width < 2):
                        continue
                    if e.dst[0] not in dist:
                        dist[e.dst[0]] = dist[node] + 1
                        nxt.append(e.dst[0])
            frontier = nxt
        return dist

    def visit(key: str, why: str) -> None:
        view = d.modules[key]
        if view.name in seen:
            return
        seen.add(view.name)
        out.append((view.name, why))
        bus, anyd = steps(view, True), steps(view, False)
        kids = sorted(view.instances, key=lambda i: (bus.get(f"inst:{i.name}", 99),
                                                     anyd.get(f"inst:{i.name}", 99),
                                                     i.line or 0, i.name))
        for i in kids:
            if i.key not in d.modules:
                continue
            b = bus.get(f"inst:{i.name}")
            a = anyd.get(f"inst:{i.name}")
            if b is not None:
                w = f"in {view.name}, {b} step{'s' if b != 1 else ''} from its inputs along buses"
            elif a is not None:
                w = f"in {view.name}, {a} step{'s' if a != 1 else ''} from its inputs (control)"
            else:
                w = f"in {view.name}, fed only by its own state"
            visit(i.key, f"{i.name}: {w}")

    visit(d.top, "the top: start here for the whole picture")
    return out


def _unit_text(root: Path, res: refs.Resolver) -> str:
    from agentsparse.dossier import docs

    brief = docs.read(root / "brief.md")
    unit = docs.first_paragraph(brief.section("unit")) if brief.exists else ""
    # The brief is the researcher's text about the algorithm: names in it are linked when
    # they resolve, never reported (only the walkthrough must name the design).
    return refs.inline(unit, res, None, "overview", [], report_unresolved=False) if unit else ""


def _study_texts(root: Path, mods: dict[str, ModuleDoc], info: dict[str, Any],
                 res: refs.Resolver, problems: list[refs.Unresolved]
                 ) -> tuple[str, list[str], dict[int, dict[str, Any]]]:
    """The unit text only: the questions and the author's answers moved to the dossier's
    first page (kept with this signature for the HLS page builder)."""
    return _unit_text(root, res), [], {}
