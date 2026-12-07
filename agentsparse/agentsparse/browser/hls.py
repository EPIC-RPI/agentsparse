"""HLS studies, reduced first version: the C++ is the description, so a stage page shows
the stage's header tags (with its ``Loops:`` targets and the loop labels found in its
body), its source, golden function, the C testbench, prose and records; the overview lists
the stages in the order the top function calls them, then the slot wrapper
(``hw/rtl/*.sv``: the hand-written module around the generated core, with its header,
source, testbench and walkthrough section). No block diagram is drawn: the dataflow
between stages (which stream each call reads and writes) is not derived yet.

The walkthrough's references resolve as the core check resolves them
(:func:`agentsparse.hwdoc.check.resolver`: every file of the study, the golden model's
definitions and the names it imports, the framework's pages, the point's parameters),
plus what an HLS design names: each stage's identifiers (parameters, locals, loop
labels), the macros of ``hw/hls`` and its generated headers, and the wrapper's ports,
signals and parameters.
"""

from __future__ import annotations

import re
from typing import Any

from agentsparse.hwdoc import refs
from agentsparse.lint import cxx
from agentsparse.lint import sv as lint_sv
from agentsparse.lint.headers import as_record

from . import evidence as ev_mod


def build(inp: Any, st: Any) -> Any:
    from .build import ModuleDoc, Site, _golden, _study_texts, git_state

    root = inp.root
    hls = root / "hw" / "hls"
    files = [cxx.load(p, str(p.relative_to(root))) for p in sorted(hls.rglob("*"))
             if p.suffix in (".h", ".hpp", ".hh", ".cpp", ".cc") and "gen" not in
             p.relative_to(hls).parts[:-1]]
    stages = {fn.name: (f, fn) for f in files if f.path.suffix in (".h", ".hpp", ".hh")
              and not f.is_compat for fn in f.functions if fn.has_header}
    top_fn = next((fn for f in files for fn in f.functions if fn.name == st.top), None)
    calls: list[str] = []
    if top_fn is not None:
        f = next(f for f in files if top_fn in f.functions)
        body = "\n".join(f.path.read_text().splitlines()[top_fn.decl_line - 1:top_fn.end_line])
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:<[^;()]*>)?\s*\(", body):
            if m.group(1) in stages and m.group(1) not in calls:
                calls.append(m.group(1))
    mods: dict[str, ModuleDoc] = {}
    tb = next(iter(sorted((root / "tb" / "hls").glob("tb_*.cpp"))), None) \
        if (root / "tb" / "hls").is_dir() else None
    for name, (f, fn) in sorted(stages.items()):
        hdr = as_record(fn.header, name, "stage", f.rel, fn.decl_line)
        loops_tag = " ".join(t for _, t in fn.header.text if t.startswith("Loops:"))
        if loops_tag:
            hdr["loops"] = loops_tag.split(":", 1)[1].strip()
        labels = [lp.label for lp in fn.loops if lp.label]
        if labels:
            hdr["loops"] = (hdr.get("loops", "") + "  (labels in the body: "
                            + ", ".join(labels) + ")").strip()
        md = ModuleDoc(name=name, file=f.path, rel=f.rel, line=fn.decl_line, header=hdr,
                       header_lines=dict(fn.header.lines), source=f.path.read_text(),
                       origin="study", reached=name in calls)
        md.golden = _golden(hdr.get("golden_ref"), f.path, root)
        if tb is not None:
            md.testbench = {"rel": str(tb.relative_to(root)), "text": tb.read_text(),
                            "path": tb}
        if top_fn is not None and name not in calls:
            md.warnings.append(f"not called by the top function `{st.top}`")
        mods[name] = md
    wrappers = _wrappers(root, mods, ModuleDoc, _golden)
    evid, info = ev_mod.collect(root, inp.point, set(mods) | {st.top},
                                check_stale=inp.check_stale)
    for name, e in evid.items():
        if name in mods:
            mods[name].evidence = e
    res = _resolver(inp, root, mods, stages, wrappers, files)
    problems: list[refs.Unresolved] = []
    walk = root / "walkthrough.md"
    preamble = ""
    unattached: list[str] = []
    if walk.is_file():
        pre, secs = refs.sections(walk.read_text())
        preamble = refs.markdown(pre, res, None, "overview", problems)
        for heading, body in secs:
            name = heading.split()[0].strip("`") if heading else ""
            if name in mods:
                mods[name].prose_heading = heading
                mods[name].prose_html = refs.markdown(body, res, name, name, problems)
            else:
                unattached.append(heading)
    unit, questions, answers = _study_texts(root, mods, info, res, problems)
    order = calls + sorted(n for n in mods if n not in calls and n not in wrappers) + [
        n for n in wrappers if n not in calls]
    commit, dirty, dirty_files = git_state(root, [str(inp.out)] if inp.out else [])
    return Site(
        title=st.name, subtitle="design browser", root=root, top=st.top, point=inp.point,
        overrides=inp.overrides, modules=mods, order=order,
        tree=[(0, n) for n in order],
        reading=[(n, f"call {k + 1} in {st.top}" if n in calls else
                  "the slot wrapper around the generated core" if n in wrappers else
                  "not called by the top") for k, n in enumerate(order)],
        designs=[], unit_text=unit, questions=questions, answers=answers,
        walk_preamble=preamble, unattached=unattached, problems=problems, commit=commit,
        dirty=dirty, dirty_files=dirty_files, tools={}, private=st.visibility == "private",
        visibility=st.visibility, records=int(info.get("records", 0)), flavor="hls",
        notes=["HLS study, reduced first version: stages, their tags, sources and records; "
               "no block diagram (the dataflow between stages is not derived yet)."])


def _wrappers(root: Any, mods: dict[str, Any], module_doc: Any, golden: Any
              ) -> dict[str, tuple[Any, Any]]:
    """The hand-written modules of ``hw/rtl`` (the slot wrapper around the generated
    core), each added to ``mods`` as a page: name -> (file, parsed)."""
    rtl = root / "hw" / "rtl"
    out: dict[str, tuple[Any, Any]] = {}
    if not rtl.is_dir():
        return out
    for f in sorted(rtl.glob("*.sv")):
        rel = str(f.relative_to(root))
        parsed = lint_sv.load(f, rel, [rtl / "gen"])
        for m in parsed.modules:
            if m.name in mods and m.name in out:
                continue
            hdr = as_record(parsed.header, m.name, "module", rel, 1)
            md = module_doc(name=m.name, file=f, rel=rel, line=m.line, header=hdr,
                            header_lines=dict(parsed.header.lines),
                            source=f.read_text(errors="replace"), origin="study",
                            reached=True)
            md.golden = golden(hdr.get("golden_ref"), f, root)
            tb = root / "tb" / m.name / f"test_{m.name}.py"
            if tb.is_file():
                md.testbench = {"rel": str(tb.relative_to(root)), "text": tb.read_text(),
                                "path": tb}
            mods[m.name] = md
            out[m.name] = (f, parsed)
    return out


def _resolver(inp: Any, root: Any, mods: dict[str, Any], stages: dict[str, Any],
              wrappers: dict[str, tuple[Any, Any]], files: list[Any]) -> refs.Resolver:
    """The core check's resolver (study files, golden model, framework pages, the point's
    parameters) with the HLS design's names added (module docstring)."""
    from agentsparse.hwdoc import check as core

    res = core.resolver({}, {}, inp)
    for k, v in inp.point.items():
        res.params.setdefault(k, refs.Target("", f"parameter {k} = {v}"))
    for n, md in mods.items():
        res.modules[n] = f"#m-{n}"
        res.files[md.rel] = md.file
        res.file_href.setdefault(md.rel, f"#src-{n}")
    for name, (f, fn) in stages.items():
        anchor = f"#src-{name}"
        names: dict[str, refs.Target] = {}
        toks = f.lexed.tokens[fn.sig[0]:fn.body[1]]
        for t in toks:
            if t.kind == "id" and t.text not in cxx.CXX_KEYWORDS:
                names.setdefault(t.text, refs.Target(f"{anchor}-L{t.line}",
                                                     f"{t.text} in stage {name}"))
        for lp in fn.loops:
            if lp.label:
                names[lp.label] = refs.Target(f"{anchor}-L{lp.line}",
                                              f"loop {lp.label} of {name}")
        res.names[name] = names
    for f in files:  # macros of the stage headers and the generated params.h
        for t in f.lexed.tokens:
            m = re.match(r"#\s*define\s+([A-Za-z_]\w*)", t.text) if t.kind == "pp" else None
            if m:
                res.params.setdefault(m.group(1), refs.Target(
                    "", f"macro {m.group(1)} ({f.rel}:{t.line})"))
    gen = root / "hw" / "hls" / "gen"
    for h in sorted(gen.glob("*.h")) if gen.is_dir() else []:
        for m in re.finditer(r"^\s*#\s*define\s+([A-Za-z_]\w*)", h.read_text(errors="replace"),
                             re.M):
            res.params.setdefault(m.group(1), refs.Target(
                "", f"macro {m.group(1)} ({h.relative_to(root)})"))
    for name, (_, parsed) in wrappers.items():
        anchor = f"#src-{name}"
        names = res.names.setdefault(name, {})
        mod = next((m for m in parsed.modules if m.name == name), None)
        if mod is None:
            continue
        for p in mod.ports:
            names.setdefault(p.name, refs.Target(f"{anchor}-L{p.line}", f"port {p.name} of {name}"))
        for d in mod.decls:
            kind = "register" if d.name.endswith("_q") else "signal"
            names.setdefault(d.name, refs.Target(f"{anchor}-L{d.line}",
                                                 f"{kind} {d.name} of {name}"))
        for prm in mod.params:
            names.setdefault(prm.name, refs.Target(f"{anchor}-L{prm.line}",
                                                   f"parameter {prm.name} of {name}"))
    return res
