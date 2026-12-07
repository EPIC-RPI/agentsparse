"""``asp doc --check`` in the core: the design elaborated by yosys (:mod:`.elab`), the
modules' header tags read by lint, and every backticked reference of ``walkthrough.md``
resolved against them (:mod:`.refs`). No page is drawn and nothing of the design browser
(``agentsparse.browser``) is needed; when the browser is installed, ``asp doc --check``
runs its build instead, which adds the guided tour's claims and, with ``--waves``, the
traces (:func:`agentsparse.hwdoc.check_study`).

The browser's build calls the same functions, so the problems the two report agree on
everything the core checks (``tests/test_hwdoc_core.py``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.lint import sv as lint_sv
from agentsparse.lint.headers import as_record

from . import elab, interfaces, refs
from .inputs import DocError, Inputs, ToolAbsent, _golden, _origin


@dataclass
class Elaborated:
    """The designs at one point: the primary one, the extra views (a replay harness), and
    every study module not reached at this point, elaborated alone."""

    primary: elab.Design
    designs: list[tuple[str, elab.Design]]
    netlists: dict[str, Path]  # design label -> yosys JSON
    recipe: dict[str, tuple[list[Path], str, list[Path]]]  # label -> (sources, top, incs)
    svfiles: dict[str, tuple[Path, lint_sv.SvFile]]  # module -> (file, parsed)
    alone: list[str]


def elaborate(inp: Inputs) -> Elaborated:
    """Elaborate the design (and its extra views and unreached study modules) with yosys
    and read the header tags of every source file."""
    designs: list[tuple[str, elab.Design]] = []
    work = inp.work / "elab"
    try:
        primary = elab.elaborate(inp.sources, inp.top, inp.include_dirs, work,
                                 root=inp.root)
    except elab.ToolMissing as exc:
        raise ToolAbsent(str(exc)) from exc
    except elab.ElabError as exc:
        raise DocError(str(exc)) from exc
    designs.append(("at this point", primary))
    netlists = {"at this point": work / f"{inp.top}.json"}
    recipe: dict[str, tuple[list[Path], str, list[Path]]] = {
        "at this point": (list(inp.sources), inp.top, list(inp.include_dirs))}
    for label, srcs, top, incs in inp.extra:
        try:
            designs.append((label, elab.elaborate(srcs, top, incs, work / "extra", root=inp.root)))
            netlists[label] = work / "extra" / f"{top}.json"
        except elab.ElabError as exc:
            raise DocError(f"{label}: {exc}") from exc
        recipe[label] = (list(srcs), top, list(incs))

    # Header tags and parsed source of every file of every design.
    files = list(dict.fromkeys([*inp.sources, *(s for _, ss, _, _ in inp.extra for s in ss)]))
    svfiles: dict[str, tuple[Path, lint_sv.SvFile]] = {}
    for f in files:
        f = Path(f)
        if not f.is_file() or f.suffix not in (".sv", ".v"):
            continue
        parsed = lint_sv.load(f, _origin(f, inp.root)[1], inp.include_dirs)
        names = [m.name for m in parsed.modules] or [n for n, _ in
                                                     lint_sv.module_names_light(parsed)]
        for n in names:
            svfiles.setdefault(n, (f, parsed))

    # Modules defined in the study but not reached at this point: elaborate them alone.
    reached = {mv.name for mv in primary.modules.values()}
    for _, d in designs[1:]:
        reached |= {mv.name for mv in d.modules.values()}
    alone: list[str] = []
    for name, (f, _) in sorted(svfiles.items()):
        if name in reached or _origin(f, inp.root)[0] != "study":
            continue
        try:
            d = elab.elaborate(inp.sources, name, inp.include_dirs, work / "alone",
                               root=inp.root)
        except elab.ElabError:
            continue
        label = f"{name} alone (not instantiated at this point)"
        designs.append((label, d))
        netlists[label] = work / "alone" / f"{name}.json"
        recipe[label] = (list(inp.sources), name, list(inp.include_dirs))
        alone.append(name)
    return Elaborated(primary, designs, netlists, recipe, svfiles, alone)


def header_records(svfiles: dict[str, tuple[Path, lint_sv.SvFile]]
                   ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    """(module -> header record, module -> tag lines)."""
    headers = {n: as_record(p.header, n, "module", p.rel, 1) for n, (_, p) in svfiles.items()}
    lines = {n: dict(p.header.lines) for n, (_, p) in svfiles.items()}
    return headers, lines


@dataclass
class ModuleRef:
    """What the check knows of one module (the browser's ``ModuleDoc`` has the same
    fields and many more)."""

    name: str
    file: Path | None = None
    rel: str = ""
    line: int = 0
    header: dict[str, Any] = field(default_factory=dict)
    origin: str = "study"
    views: list[tuple[str, elab.ModuleView]] = field(default_factory=list)
    golden: dict[str, Any] | None = None
    golden_timing: dict[str, Any] | None = None
    prose_html: str = ""
    prose_heading: str = ""
    warnings: list[str] = field(default_factory=list)
    reached: bool = True
    wave: Any = None  # the exports read it (none without the browser's --waves)


def module_refs(el: Elaborated, inp: Inputs,
                headers: dict[str, dict[str, Any]]) -> dict[str, ModuleRef]:
    mods: dict[str, ModuleRef] = {}
    for label, d in el.designs:
        for name in d.order():
            if name in mods:
                continue
            f, parsed = el.svfiles.get(name, (None, None))
            origin, rel = _origin(f, inp.root) if f else ("other", "")
            md = ModuleRef(name=name, file=f, rel=rel, origin=origin,
                           header=headers.get(name, {}), reached=label == "at this point")
            md.views = [(lbl, mv) for lbl, dd in el.designs for mv in dd.by_name(name)]
            if parsed and parsed.modules:
                md.line = next((m.line for m in parsed.modules if m.name == name), 1)
            md.golden = _golden(md.header.get("golden_ref"), md.file, inp.root)
            md.golden_timing = _golden(md.header.get("golden_timing_ref"), md.file, inp.root)
            mods[name] = md
    return mods


def interface_warnings(view: elab.ModuleView, header: dict[str, Any]) -> list[str]:
    """An ``Interfaces:`` name that is not a port of the elaborated module."""
    if not header:
        return []
    chk = interfaces.parse(header.get("interfaces", []), [p.name for p in view.ports],
                           ignore={p.name for p in view.ports
                                   if interfaces.GLOBAL.match(p.name)})
    return [f"`Interfaces:` names `{name}`, which is not a port of {view.name}"
            for name in chk.unknown]


def resolver(mods: dict[str, Any], svfiles: dict[str, tuple[Path, lint_sv.SvFile]],
             inp: Inputs) -> refs.Resolver:
    """What a backticked name of the prose may resolve to: modules, their ports, signals,
    registers, parameters and states, instances, files of the study, golden functions."""
    res = refs.Resolver()
    for name, md in mods.items():
        res.modules[name] = f"#m-{name}"
        names: dict[str, refs.Target] = {}
        anchor = f"#src-{name}"
        parsed = svfiles.get(name, (None, None))[1]
        mod = next((m for m in (parsed.modules if parsed else []) if m.name == name), None)
        if mod is not None:
            for p in mod.ports:
                names[p.name] = refs.Target(f"{anchor}-L{p.line}", f"port {p.name} of {name}")
            for dcl in mod.decls:
                kind = "register" if dcl.name.endswith("_q") else "signal"
                names.setdefault(dcl.name, refs.Target(f"{anchor}-L{dcl.line}",
                                                       f"{kind} {dcl.name} of {name}"))
            for prm in mod.params:
                names.setdefault(prm.name, refs.Target(f"{anchor}-L{prm.line}",
                                                       f"parameter {prm.name} of {name}"))
            for s in sorted(mod.enum_members):
                line = next((t.line for t in mod.tokens if t.text == s), md.line)
                names.setdefault(s, refs.Target(f"{anchor}-L{line}", f"state {s} of {name}"))
        for _, view in md.views[:1]:
            for p in view.ports:
                names.setdefault(p.name, refs.Target(f"#m-{name}", f"port {p.name} of {name}"))
            for r in view.registers:
                names.setdefault(r.name, refs.Target(
                    f"{anchor}-L{r.line}" if r.line else f"#m-{name}",
                    f"register {r.name} of {name}"))
            res.instances[name] = {i.name.split(".")[-1]: i.module for i in view.instances}
            res.instances[name].update({i.name: i.module for i in view.instances})
            for i in view.instances:  # a library cell it instantiates (asp_fifo)
                if i.module not in mods:
                    res.modules.setdefault(i.module, "")
        if md.file is not None and md.file.is_file():
            # named blocks (generate blocks: `gen_max`), from the source
            src = md.file.read_text(errors="replace")
            for m in re.finditer(r"\bbegin\s*:\s*([A-Za-z_]\w*)", src):
                line = src.count("\n", 0, m.start()) + 1
                names.setdefault(m.group(1), refs.Target(f"{anchor}-L{line}",
                                                         f"block {m.group(1)} of {name}"))
        res.names[name] = names
        if md.file is not None:
            res.files[md.rel] = md.file
            res.file_href[md.rel] = f"#src-{name}"
    for k in sorted(inp.point):
        res.params[k] = refs.Target("", f"parameter {k} = {inp.point[k]} at this point")
    if inp.root is not None:
        root = inp.root
        for f in sorted(root.rglob("*")):
            if not f.is_file() or any(p in (".git", "build", "__pycache__", "node_modules")
                                      for p in f.relative_to(root).parts):
                continue
            res.files.setdefault(str(f.relative_to(root)), f)
        model_files = sorted((root / "model").glob("*.py"))
        for f in model_files:
            for fn, line in refs.py_defs(f.read_text(errors="replace")).items():
                href = ""
                for md in mods.values():
                    g = md.golden
                    if g and g.get("path") == f and g.get("function") == fn:
                        href = f"#gold-{md.name}"
                        break
                res.python.setdefault(fn, refs.Target(href, f"model/{f.name}:{line} {fn}"))
        local = {f.stem for f in model_files}
        for f in model_files:
            for fn, (line, how) in refs.py_uses(f.read_text(errors="replace"),
                                                local).items():
                # a name the golden model imports, or calls on a module it loaded (the
                # injector's reference: `sf.attend_frame`): code the golden model runs
                res.python.setdefault(fn, refs.Target("", f"model/{f.name}:{line} {how}"))
    for f in _package_docs():  # the framework's own pages (`hardware-style.md`)
        res.files.setdefault(f"agentsparse/{f.relative_to(_PKG_ROOT).as_posix()}", f)
    for md in mods.values():
        for g in (md.golden, md.golden_timing):
            if g and g.get("path"):
                res.files.setdefault(g["rel"], g["path"])
                if g.get("function") and g["function"] not in res.python:
                    res.python[g["function"]] = refs.Target(f"#gold-{md.name}",
                                                            f"{g['rel']}::{g['function']}")
    return res


_PKG_ROOT = Path(__file__).resolve().parents[2]  # the agentsparse checkout


def _package_docs() -> list[Path]:
    """The framework's documentation pages (``docs/**/*.md``) a walkthrough may cite; none
    when the package is installed without them."""
    docs = _PKG_ROOT / "docs"
    return sorted(docs.rglob("*.md")) if docs.is_dir() else []


def prose(inp: Inputs, mods: dict[str, Any], res: refs.Resolver,
          problems: list[refs.Unresolved]) -> tuple[str, list[str], Path | None]:
    """Every section of ``walkthrough.md`` resolved (attached to its module), then its
    preamble; (preamble HTML, sections naming no module, the file or None)."""
    preamble, unattached = "", []
    walk = inp.root / "walkthrough.md" if inp.root else None
    if walk and walk.is_file():
        preamble, secs = refs.sections(walk.read_text())
        for heading, body in secs:
            name = heading.split()[0].strip("`") if heading else ""
            if name in mods:
                mods[name].prose_heading = heading
                mods[name].prose_html = refs.markdown(body, res, name, name, problems)
            else:
                unattached.append(heading)
        preamble = refs.markdown(preamble, res, None, "overview", problems,
                                 fence_note="A drawing written in walkthrough.md (prose, "
                                            "not derived; compare it with the diagram above)")
    return preamble, unattached, walk


def module_problems(mods: dict[str, Any], walk: Path | None,
                    problems: list[refs.Unresolved]) -> None:
    """A study module without its walkthrough section, and every module's warnings."""
    for md in mods.values():
        if md.origin == "study" and md.rel.startswith("hw/") and not md.prose_html and \
                walk and walk.is_file():
            md.warnings.append("walkthrough.md has no `## " + md.name + "` section")
        for w in md.warnings:
            problems.append(refs.Unresolved(md.name, "", w))


@dataclass
class Report:
    """What ``asp doc --check`` found. ``modules`` and ``order`` and ``netlists`` serve
    the exports (:mod:`.export`) as a page's site does."""

    modules: dict[str, Any]
    order: list[str]
    problems: list[refs.Unresolved]
    netlists: dict[str, Path] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    work: Path | None = None
    tour: Any = None


def check(inp: Inputs) -> Report:
    """The core check of an RTL design (no browser): prose references, missing
    walkthrough sections, ``Interfaces:`` names that are not ports."""
    el = elaborate(inp)
    headers, _ = header_records(el.svfiles)
    mods = module_refs(el, inp, headers)
    for md in mods.values():
        if md.views:
            md.warnings += interface_warnings(md.views[0][1], headers.get(md.views[0][1].name,
                                                                          {}))
    res = resolver(mods, el.svfiles, inp)
    problems: list[refs.Unresolved] = []
    _, _, walk = prose(inp, mods, res, problems)
    module_problems(mods, walk, problems)
    notes = []
    if inp.root is not None and (inp.root / "tour.toml").is_file():
        notes.append("tour.toml not checked: the design browser (agentsparse.browser) is not "
                     "installed")
    if el.alone:
        notes.append("Not instantiated at this point and elaborated on their own: "
                     + ", ".join(el.alone) + ".")
    return Report(mods, list(mods), problems, el.netlists, notes, inp.work)
