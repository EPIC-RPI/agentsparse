"""Drivers: lint a study (``lint_study``), lint loose files (``lint_files``), and read the
header tags (``headers``)."""

from __future__ import annotations

import dataclasses
import fnmatch
import re
from pathlib import Path
from typing import Any

from agentsparse import harness as harness_hook
from agentsparse import study as study_mod
from agentsparse.study import build_root

from . import cone, cxx, golden, pkgs, semantic, sv, tools, versions, vtree
from . import headers as hdrs
from .report import LintReport, Violation
from .rules import BY_ID

# Verilog-2005 files (`.v`, what a foreign generator writes) are read as SystemVerilog,
# as Verilator and slang read them (Verilator's default language is 1800 for every
# extension); a `.v` given to `--files` was skipped unseen before (0 modules, ok: a false
# pass on generated RTL)
SV_SUFFIXES = (".sv", ".v")
HEADER_SUFFIXES = (".svh", ".vh")
PROFILES = ("house", "foreign")
# what the foreign profile runs (generated or third-party RTL: no style rules): parse,
# signedness/carry, and the interface and protocol rules on yosys's netlist
FOREIGN_RULES = ("P1", "S6", "S13", "S14", "S15")
CXX_SUFFIXES = (".h", ".hpp", ".hh", ".cpp", ".cc", ".cxx")
GEN_MARKER = re.compile(r"GENERATED", re.IGNORECASE)
HAND_MARKER = re.compile(r"GENERATED.*do not edit|do not edit.*GENERATED", re.IGNORECASE)


class LintInputError(ValueError):
    """The ``--files`` arguments hold nothing lint reads (exit 2, never a pass)."""


def _harness_lib_dirs() -> list[Path]:
    """Where a study's instantiated library modules and headers are found: the library,
    its ``rtl/``, and the vendored cells' source and include directories (a study names a
    vendored cell, it never copies it; ``agentsparse.harness.lib``)."""
    from agentsparse.harness import lib

    base = Path(__file__).resolve().parent.parent / "harness" / "lib"
    dirs = [base, base / "rtl", *lib.library_dirs()[1:], *lib.VENDOR_INCLUDE_DIRS]
    return [d for d in dict.fromkeys(dirs) if d.is_dir()]


def _in_gen(path: Path, base: Path) -> bool:
    try:
        parts = path.relative_to(base).parts
    except ValueError:
        parts = path.parts
    return "gen" in parts[:-1]


def _resolve_study(st: study_mod.Study | str | Path | None) -> study_mod.Study:
    return st if isinstance(st, study_mod.Study) else study_mod.load(st)


# -- shared pieces ---------------------------------------------------------------------------------


_LINE_KEYS = {"golden_line": "Golden", "golden_timing_line": "Golden-timing",
              "testbench_line": "Testbench"}


def _lines(rec: dict, header: hdrs.Header, default: int) -> None:
    """Where each golden-mirror tag sits, for the violations G2/G3 report (not public)."""
    for key, tag in _LINE_KEYS.items():
        rec[key] = header.lines.get(tag, default)


def _sv_entries(files: list[sv.SvFile]) -> list[dict]:
    out = []
    for f in files:
        if not f.modules and not sv.module_names_light(f):
            continue
        name, line = (f.modules[0].name, f.modules[0].line) if f.modules else \
            sv.module_names_light(f)[0]
        ports = [p.name for p in f.modules[0].ports] if f.modules else None
        rec = hdrs.as_record(f.header, name, "module", f.rel, line, ports)
        _lines(rec, f.header, line)
        out.append(rec)
    return out


def _stage_entries(stages: list[cxx.Function],
                   files: list[cxx.CxxFile] | None = None) -> list[dict]:
    by_rel = {f.rel: f for f in files or []}
    out = []
    for fn in stages:
        infos = cxx.port_infos(by_rel[fn.file], fn) if fn.file in by_rel else None
        ports = [p.name for p in infos] if infos is not None else None
        rec = hdrs.as_record(fn.header, fn.name, "stage", fn.file, fn.decl_line, ports)
        _lines(rec, fn.header, fn.decl_line)
        out.append(rec)
    return out


def _public(entries: list[dict]) -> dict[str, dict]:
    return {e["name"]: {k: val for k, val in e.items() if k not in _LINE_KEYS} for e in entries}


def free_form_note(entries: list[dict]) -> str | None:
    """The deprecation note for headers whose ``Interfaces:`` tag is free-form prose
    instead of the structured group grammar; None when every header uses the grammar."""
    old = sorted({e["file"] for e in entries if e.get("interface_groups") is None
                  and e.get("interfaces")})
    if not old:
        return None
    shown = ", ".join(old[:8]) + (f", ... ({len(old) - 8} more)" if len(old) > 8 else "")
    return (f"deprecated: {len(old)} file(s) write `Interfaces:` as free prose; hardware-style.md "
            "asks for groups `<label> [<kind>]: <port>, ... (<note>)` (still accepted, "
            f"not a violation): {shown}")


def check_generated(base: Path, rel_of) -> list[Violation]:
    """S12 under ``base``."""
    out: list[Violation] = []
    if not base.is_dir():
        return out
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix not in (*SV_SUFFIXES, ".svh", ".vh", *CXX_SUFFIXES):
            continue
        head = "\n".join(path.read_text(errors="replace").splitlines()[:5])
        if _in_gen(path, base):
            if not GEN_MARKER.search(head):
                out.append(Violation(rel_of(path), 1, "S12", "file under gen/ has no GENERATED "
                                                             "marker; generated files are "
                                                             "written by the flow, not by hand"))
        else:
            if HAND_MARKER.search(head):
                out.append(Violation(rel_of(path), 1, "S12", "generated file outside gen/"))
            elif path.name in ("params.svh", "params.h"):
                out.append(Violation(rel_of(path), 1, "S12", f"{path.name} outside gen/; the "
                                                             "generated header lives in gen/"))
    return out


def _run_tools(report: LintReport, files: list[Path], incdirs_of, libdirs_of, rel_of,
               packages: pkgs.Packages | None = None) -> None:
    findings: list[tuple[Path, int, str]] = []
    groups: dict[tuple[tuple[Path, ...], tuple[Path, ...]], list[Path]] = {}
    for f in files:
        groups.setdefault((tuple(incdirs_of(f)), tuple(libdirs_of(f))), []).append(f)
    exe = None
    for (inc, lib), members in groups.items():
        found, notes, exe = tools.verilator(members, list(inc), list(lib),
                                            packages.for_verilator if packages else None,
                                            packages.below if packages else None)
        findings += found
        for note in notes:
            if note not in report.notes:
                report.notes.append(note)
    report.tools["verilator"] = tools.version(exe) if exe else "absent"
    found, notes, vexe = tools.verible_format(files)
    findings += found
    report.notes += notes
    report.tools["verible_format"] = tools.version(vexe) if vexe else "absent"
    for path, line, msg in findings:
        rel = rel_of(path)
        if rel is None:
            report.notes.append(f"S11 outside the checked files: {path}:{line}: {msg}")
            continue
        report.violations.append(Violation(rel, line, "S11", msg))


def _run_cone(report: LintReport, files: list[sv.SvFile], design: list[Path],
              incdirs: list[Path], libdirs: list[Path] | None = None,
              foreign: bool = False) -> None:
    """S6 across the hierarchy and S14 (:mod:`.cone`, yosys) for every module with a
    stream or a ``Latency:`` that says registered; S15 for every module when the design
    holds a vendored cell. ``libdirs``: where slang looks for a module (or package) the
    design names but does not hold (``-y``; files mode: every ``-y DIR`` and the
    directories of the arguments, as for Verilator). ``foreign`` (the foreign profile):
    every module of every file, not only the first (a generator writes several to a
    file), S15 for every module, and no S15 finding for an asynchronous reset driven
    straight by a module input (foreign code has no header to declare it registered)."""
    libdirs = [Path(d) for d in libdirs or [] if Path(d).is_dir()]
    from agentsparse.harness import lib as harness_lib
    exe = tools.find("yosys", "yosys")
    report.tools["yosys"] = tools.version(exe) if exe else "absent"  # absent: a gap (exit 3)
    if exe is None:
        report.notes.append("S6 (hierarchy): yosys not found; paths from ready to valid or "
                            "payload through the hierarchy not checked")
        return
    srcs = harness_lib.with_library(design)
    incdirs = [*incdirs, *harness_lib.include_dirs(srcs)]  # vendored cells' packages
    # S15 looks at asynchronous resets: only the vendored cells have them (S5)
    vendored = foreign or any(harness_lib.is_vendored(p) for p in srcs)
    # module -> the module types it instantiates (S6's HLS-internal handshakes, foreign)
    instances = {m.name: [i.type_name for i in m.instances] for f in files for m in f.modules}
    internal: dict[str, dict[str, str]] = {}
    todo = []
    for f in files:
        if f.parse_error or not f.modules:
            continue
        for mod in (f.modules if foreign else f.modules[:1]):
            ports = {p.name: p.direction for p in mod.ports}
            if not (cone.streams_of(f.header, ports, driven_only=False)
                    or cone.REGISTERED.search(f.header.value("Latency")) or vendored):
                continue
            if foreign:
                internal[mod.name] = cone.hls_internal_prefixes(mod.name, ports, instances)
            todo.append((f, mod))

    def check(item: tuple[sv.SvFile, Any]) -> tuple[list[cone.Finding], str | None]:
        f, mod = item  # one yosys run per module, cached on every source it reads
        skip = sorted(internal.get(mod.name, {}))
        key = tools.cache_key("cone", files=_closure(srcs, f.path), dirs=[*incdirs, *libdirs],
                              tool=exe, extra=[mod.name, foreign, skip])  # header: in bytes
        return tools.cached(
            "cone", key, lambda: cone.check_module(srcs, mod.name, f.header, incdirs,
                                                   libdirs=libdirs, relaxed=foreign,
                                                   internal=skip),
            dump=lambda v: [[dataclasses.asdict(x) for x in v[0]], v[1]],
            load=lambda v: ([cone.Finding(**x) for x in v[0]], v[1]))

    dropped = 0
    flushed: list[str] = []
    for (f, mod), (found, note) in zip(todo, tools.pmap(check, todo), strict=True):
        if note:
            report.notes.append(note)
            if foreign:  # these rules are all the profile checks: one not run is a gap
                report.gaps.append(note)
        for x in found:
            if foreign and x.rule == "S15" and x.kind == "input":
                dropped += 1
                continue
            if x.kind == "flushed":
                flushed.append(f"{f.rel}: {mod.name}.{x.ready} -> {x.port} "
                               f"({x.via[0]} cycle{'s' if x.via[0] != '1' else ''})")
                continue
            if x.kind == "internal":
                pre = next(p for p in internal[mod.name] if x.port.startswith(p))
                note = (f"S6 (foreign profile): {f.rel}: {mod.name}'s {pre}* handshakes are "
                        f"not paired as a bus: {mod.name} holds no AXI adapter of that bundle "
                        f"and its parent {internal[mod.name][pre]} does (*_{pre[6:]}m_axi, "
                        "the HLS tool's own: they meet its I_* side; the bus side is checked "
                        "at the parent and the adapter)")
                if note not in report.notes:
                    report.notes.append(note)
                continue
            line = mod.port_names[x.port].line if x.port in mod.port_names else mod.line
            report.violations.append(Violation(f.rel, line, x.rule, cone.message(x)))
    if flushed:
        report.notes.append(
            f"S14 (foreign profile): {len(flushed)} reset-less register(s) not reported: no "
            "feedback path (no enable, no loop: a relay station or pipeline register), each "
            "defined that many cycles after its inputs are; hold the reset at least that "
            "long: " + "; ".join(sorted(set(flushed))[:12])
            + (f"; and {len(set(flushed)) - 12} more" if len(set(flushed)) > 12 else ""))
    if dropped:
        report.notes.append(f"S15 (foreign profile): {dropped} asynchronous reset(s) driven "
                            "straight by a module input not reported (no header can declare "
                            "the input registered); check what drives those inputs")


def _closure(srcs: list[Path], top: Path) -> list[Path]:
    """The sources a netlist of the module in ``top`` reads: its own file, the study files
    it instantiates (transitively, by name: one module per file), every library file; a
    cache key on these is unchanged by an edit to a module it does not use."""
    from agentsparse.flow.regress import module_closure

    own = [p for p in srcs if p.parent == top.parent]
    try:
        inside = {p.resolve() for p in module_closure(top.parent, top.stem)}
    except (FileNotFoundError, OSError):
        return srcs
    return [p for p in srcs if p not in own or p.resolve() in inside]


TREE_RULE_NAMES = "S1, S3-S7, S9 and S10"


def _trees(report: LintReport, files: list[sv.SvFile], incdirs_of, libdirs_of,
           packages: pkgs.Packages | None = None, parse_rule: bool = False
           ) -> dict[str, vtree.Tree] | None:
    """Verilator's trees of every file (:mod:`.vtree`), one run each, with the packages
    it needs ahead of it (:mod:`.pkgs`); None when Verilator is absent or does not run:
    the rules on the tree are then a gap (exit 3), never a pass and never a finding in the
    study's files. ``parse_rule`` (the foreign profile): a Verilator error on a file is a
    P1 finding there (no S11 reports it), not a gap."""
    names = "P1 and S13" if parse_rule else TREE_RULE_NAMES
    exe = tools.find("verilator", "verilator")
    broken = tools.verilator_broken(exe) if exe else None
    if exe is None or broken:
        why = "not found (site config `verilator`, PATH)" if exe is None else \
            f"at {exe} does not run ({broken})"
        report.tools.setdefault("verilator", "absent")
        report.gaps.append(f"verilator {why}: {names} not checked")
        report.notes.append(f"{names}: verilator {why}; these rules read its tree "
                            "and were not checked")
        return None
    out: dict[str, vtree.Tree] = {}

    def tree(f: sv.SvFile) -> vtree.Tree:  # one Verilator run per file, cached (tools.py)
        inc, libs = incdirs_of(f.path), libdirs_of(f.path)
        pk = packages.for_verilator(f.path) if packages else None
        key = tools.cache_key("vtree", files=[f.path, *(pk or [])], dirs=[*inc, *libs],
                              tool=exe)
        return tools.cached("vtree", key, lambda: vtree.run(f.path, inc, libs, exe, pk),
                            dump=dataclasses.asdict, load=lambda v: vtree.Tree(**v))

    vendor: dict[str, list[str]] = {}  # missing vendor IP module -> files naming it
    for f, t in zip(files, tools.pmap(tree, files), strict=True):
        out[f.rel] = t
        missing, other = vtree.missing_modules(t.errors or ([t.error] if t.error else []))
        if (parse_rule and t.error and t.error.startswith("%Error") and missing
                and not other and all(vtree.VENDOR_IP.match(m) for m in missing)):
            for m in missing:
                vendor.setdefault(m, []).append(f.rel)
            report.gaps.append(f"{f.rel}: S13 not checked (it instantiates vendor IP no "
                               f"file holds: {', '.join(missing)})")
        elif parse_rule and t.error and t.error.startswith("%Error"):
            own = [m for m in missing if not vtree.VENDOR_IP.match(m)]
            first = next((e for e in t.errors if own and f"'{own[0]}'" in e), t.error)
            v = _parse_violation(f, first)
            if own and len(own) < len(missing):
                v.message += (" (vendor IP no file holds as well: "
                              f"{', '.join(m for m in missing if m not in own)})")
            report.violations.append(v)
        elif t.link is None:
            report.gaps.append(f"{f.rel}: {names} not checked")
            report.notes.append(f"{names} not checked for {f.rel}: Verilator wrote "
                                f"no tree ({t.error})")
    if vendor:
        report.notes.append(
            "P1 (foreign profile): vendor IP modules not in the files, not an error of the "
            "design: " + ", ".join(f"{m} ({len(fs)} file{'s' if len(fs) > 1 else ''})"
                                   for m, fs in sorted(vendor.items()))
            + "; the files that instantiate them are not elaborated (give the IP's "
            "simulation sources with -y to check them)")
    return out


_VL_ERROR = re.compile(r"^%Error(?:-[A-Z0-9_]+)?: ([^:\n]+):(\d+):(?:\d+:)?\s*(.*)$")


def _parse_violation(f: sv.SvFile, error: str) -> Violation:
    """P1: Verilator's first error on ``f`` (its line when the error is in that file)."""
    m = _VL_ERROR.match(error)
    line, msg = 1, error
    if m:
        where, ln, text = m.groups()
        msg = text if Path(where).name == f.path.name else f"{where}:{ln}: {text}"
        line = int(ln) if Path(where).name == f.path.name else 1
    return Violation(f.rel, line, "P1", f"Verilator cannot elaborate the file as its own "
                                        f"top: {msg.strip()}")


def _check_sv(report: LintReport, files: list[sv.SvFile], ctx: sv.Ctx,
              trees: dict[str, vtree.Tree] | None) -> None:
    for f in files:
        t = (trees or {}).get(f.rel)
        mods = vtree.modules(t.link, f.path, t.meta) if t is not None and t.link else None
        final = vtree.TreeIndex(t.final) if t is not None and t.final else None
        report.violations += sv.check(f, ctx, mods, final)


def _run_tree(report: LintReport, files: list[sv.SvFile],
              trees: dict[str, vtree.Tree] | None) -> None:
    """S13 (:mod:`.semantic`) on Verilator's elaborated tree of every module file."""
    if trees is None:
        return  # Verilator absent or broken: already a gap
    for f in files:
        if not f.modules:
            continue
        t = trees.get(f.rel)
        if t is None or t.final is None or t.meta is None:
            report.notes.append(f"S13 not checked for {f.rel}: "
                                f"{t.error if t is not None else 'no tree'}")
            continue
        for line, msg in semantic.check(t.final, t.meta, f.path):
            report.violations.append(Violation(f.rel, line, "S13", msg))


def _apply_waivers(report: LintReport, waivers: list, rel_file: str = "study.toml") -> None:
    valid = []
    for k, w in enumerate(waivers):
        if not isinstance(w, dict):
            report.violations.append(Violation(rel_file, 1, "WAIVER", f"waiver #{k + 1} is not a "
                                                                      "table"))
            continue
        # `rule` is the documented key (study.md); `rules`, the key the report prints its
        # waivers under, is accepted too so a waiver copied from `asp lint --json` works.
        rules = w.get("rule", w.get("rules", []))
        rules = [rules] if isinstance(rules, str) else list(rules)
        problems = []
        if not w.get("file"):
            problems.append("no file")
        if not rules or any(r not in BY_ID for r in rules):
            problems.append(f"unknown rule {rules!r}" if rules else "no `rule`")
        if not str(w.get("reason", "")).strip():
            problems.append("no reason")
        if problems:
            report.violations.append(Violation(rel_file, 1, "WAIVER", f"waiver #{k + 1} "
                                               f"({w.get('file')}, {rules or None}) is not in "
                                               "force: " + ", ".join(problems)
                                               + "; write { file = \"...\", rule = \"S9\""
                                               " (or [\"S9\", \"S3\"]), reason = \"...\" }"))
            continue
        valid.append({"file": str(w["file"]), "rules": rules, "reason": str(w["reason"]),
                      "matched": 0})
    for viol in report.violations:
        if viol.rule == "WAIVER":
            continue
        for w in valid:
            if viol.rule in w["rules"] and (viol.file == w["file"] or fnmatch.fnmatch(viol.file,
                                                                                    w["file"])):
                viol.waived, viol.waiver_reason = True, w["reason"]
                w["matched"] += 1
                break
    report.waivers = valid
    for w in valid:
        if not w["matched"]:
            report.notes.append(f"waiver {w['file']} rule={','.join(w['rules'])} matched nothing")


# -- study mode ------------------------------------------------------------------------------------


def _s16_settings(table: Any, ctx: sv.Ctx, notes: list[str]) -> None:
    """``study.toml [style] s16 = {function_words = 120, signs = 3, ...}``: the study's own
    S16 thresholds (lint/responsibility.py THRESHOLDS) and the signs a finding needs."""
    from . import responsibility as resp

    if not table:
        return
    if not isinstance(table, dict):
        notes.append("study.toml [style] s16 is not a table; S16 runs with its defaults")
        return
    known = {*resp.THRESHOLDS, "signs"}
    bad = sorted(set(table) - known)
    if bad:
        notes.append(f"study.toml [style] s16: unknown key(s) {bad} (known: {sorted(known)}); "
                     "they are ignored")
    for k, val in table.items():
        if k not in known:
            continue
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            notes.append(f"study.toml [style] s16: {k} = {val!r} is not a positive integer; "
                         "ignored")
        elif k == "signs":
            ctx.responsibility_signs = val
        else:
            ctx.responsibility[k] = val


def lint_study(st: study_mod.Study | str | Path | None = None, *, run_tools: bool = True
               ) -> LintReport:
    """Every rule over a study laid out per study.md. ``report.ok`` is the verdict."""
    st = _resolve_study(st)
    root = st.root
    tools.use_cache(build_root(root) / "lint-cache")  # tool results by content (tools.py)
    report = LintReport(root=str(root))
    params = golden.config_params(root)
    if params is None:
        report.notes.append("model/config.py PARAMS is not a literal dict (or is missing); "
                            "Parameters tags are not checked against it")
    macros = None
    if params is not None:
        hmacros = harness_hook.parameter_macros(st.harness.get("name"))
        if hmacros:
            # A harness study: the harness's parameters are valid too (study.md [harness]).
            macros = {**hmacros, **{n: n for n in params}}
            params = params | set(hmacros.values())
    ctx = sv.Ctx(params=params, notes=report.notes, macros=macros)
    ceiling = st.style.get("max_module_statements", sv.Ctx.max_module_statements)
    if isinstance(ceiling, int) and not isinstance(ceiling, bool) and ceiling >= 0:
        ctx.max_module_statements = ceiling
    else:
        report.notes.append(f"study.toml [style] max_module_statements = {ceiling!r} is not a "
                            "whole number of statements; the default "
                            f"{sv.Ctx.max_module_statements} is used")
    if "max_module_lines" in st.style:
        report.notes.append(
            f"study.toml [style] max_module_lines = {st.style['max_module_lines']!r} is no "
            "longer read: since hardware-style 1.4 S10 counts statements "
            f"(max_module_statements, default {sv.Ctx.max_module_statements})")
    _s16_settings(st.style.get("s16"), ctx, report.notes)

    def rel_of(path: Path) -> str | None:
        try:
            return path.resolve().relative_to(root).as_posix()
        except ValueError:
            return None

    entries: list[dict] = []
    if st.flavor == "rtl":
        rtl = root / "hw" / "rtl"
        paths = sorted(p for p in rtl.rglob("*.sv") if not _in_gen(p, rtl)) if rtl.is_dir() else []
        if not paths:
            report.notes.append("no SystemVerilog sources under hw/rtl/")
        lib = _harness_lib_dirs()
        files = [sv.load(p, rel_of(p) or str(p), [rtl / "gen", *lib]) for p in paths]
        packages = pkgs.Packages(paths, [rtl, *lib])
        trees = _trees(report, files, lambda p: [rtl / "gen", p.parent, *lib],
                       lambda p: [rtl, *lib], packages)
        _check_sv(report, files, ctx, trees)
        entries = _sv_entries(files)
        report.modules = len(entries)
        if run_tools and paths:
            _run_tools(report, paths, lambda f: [rtl / "gen", f.parent, *lib],
                       lambda f: [rtl, *lib], rel_of, packages)
            _run_cone(report, files, paths, [rtl / "gen"])
            _run_tree(report, files, trees)
    else:
        hls = root / "hw" / "hls"
        paths = sorted(p for p in hls.rglob("*") if p.suffix in CXX_SUFFIXES
                       and not _in_gen(p, hls)) if hls.is_dir() else []
        if not paths:
            report.notes.append("no HLS sources under hw/hls/")
        files = [cxx.load(p, rel_of(p) or str(p)) for p in paths]
        directives = sorted(hls.rglob("directives.tcl")) if hls.is_dir() else []
        viols, stages, tops = cxx.check(files, st.top, directives, lambda p: rel_of(p) or str(p),
                                        params)
        report.violations += viols
        if not tops and paths:
            report.notes.append(f"top function `{st.top}` not found in hw/hls/*.cpp; H4 not "
                                "checked")
        entries = _stage_entries(stages, files)
        report.modules = len(entries)
    report.headers = _public(entries)
    note = free_form_note(entries)
    if note:
        report.notes.append(note)
    report.violations += check_generated(root / "hw", lambda p: rel_of(p) or str(p))
    gviol, report.golden_found = golden.check_golden(root, entries)
    report.violations += gviol
    report.violations += golden.check_testbenches(root, entries, st.flavor, st.top)
    wviol, report.walkthrough_sections = golden.check_walkthrough(root, [e["name"]
                                                                         for e in entries])
    report.violations += wviol
    _apply_waivers(report, list(st.style.get("waivers", []) or []))
    report.notes += synthesis_notes(st)
    report.sort()
    versions.annotate(report, st)  # findings under rules newer than the study's framework
    return report


def synthesis_notes(st: study_mod.Study) -> list[str]:
    """The placement warnings of the study's last out-of-context synthesis (asp synth at
    the default point; flow/fitwarn.py), as lint notes: lint sees the source, the synthesis
    sees what it became (LUTRAM, fan-out of a read address, share of the region). Advisory,
    never failing; nothing when there is no synthesis yet or it is older than the RTL."""
    try:
        from agentsparse.flow import fitwarn

        synth = build_root(st.root) / "default" / "synth"
        dirs = [d for d in [synth / "vivado", *synth.glob("*/vivado")]
                if (d / "synth_fanout.tsv").is_file()]
        rtl = [p.stat().st_mtime for p in (st.root / "hw").rglob("*.sv")]
        out = []
        for d in dirs:
            age = (d / "synth_fanout.tsv").stat().st_mtime
            stale = bool(rtl) and max(rtl) > age
            util = d / "synth_utilization.rpt"
            lut = None
            if util.is_file():
                from agentsparse.hwtools import vivado

                v = vivado.parse_utilization(util.read_text(errors="replace")).get("lut")
                lut = v if isinstance(v, int) else None
            for w in fitwarn.warnings(d, lut=lut, region=fitwarn.load_region_quiet(),
                                      harness=st.harness.get("name")):
                out.append(f"{w} (from {d.relative_to(st.root)}"
                           + (", older than the RTL: asp synth again" if stale else "") + ")")
        return out
    except Exception:  # noqa: BLE001 - an advisory must never break lint
        return []


# -- loose files -----------------------------------------------------------------------------------


def _expand(paths: list[str | Path], notes: list[str] | None = None
            ) -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    """(sv files, c++ files, directives.tcl files, directories given). A file of a kind
    lint does not read raises :class:`LintInputError` (it was skipped unseen before, a
    pass with nothing checked); a header (``.svh``, ``.vh``) given alone is read through
    the files that include it (a note); nothing lintable at all raises too."""
    svs, cxxs, tcls, dirs = [], [], [], []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            dirs.append(p)
            for q in sorted(p.rglob("*")):
                rel = q.relative_to(p).parts
                # third_party/: vendored cells, copied unmodified, are not house style
                # (Verilator lint still covers them in any design that uses them).
                if not q.is_file() or "gen" in rel[:-1] or "tb" in rel[:-1] \
                        or "third_party" in rel[:-1]:
                    continue
                if q.suffix in SV_SUFFIXES:
                    svs.append(q)
                elif q.suffix in CXX_SUFFIXES:
                    cxxs.append(q)
                elif q.name == "directives.tcl":
                    tcls.append(q)
        elif p.is_file():
            if p.suffix in SV_SUFFIXES:
                svs.append(p)
            elif p.suffix in CXX_SUFFIXES:
                cxxs.append(p)
            elif p.name.endswith(".tcl"):
                tcls.append(p)
            elif p.suffix in HEADER_SUFFIXES:
                if notes is not None:
                    notes.append(f"{p}: a header, checked through the files that include it")
            else:
                raise LintInputError(
                    f"{p}: not a file lint reads (SystemVerilog or Verilog "
                    f"{', '.join(SV_SUFFIXES)}, C++ {', '.join(CXX_SUFFIXES)}, directives.tcl)")
        else:
            raise FileNotFoundError(str(p))
    if not (svs or cxxs or tcls):
        raise LintInputError(
            "nothing to lint in " + ", ".join(str(x) for x in paths) + f": no "
            f"{'/'.join(SV_SUFFIXES)}, C++ or directives.tcl file (gen/, tb/ and third_party/ "
            "inside a directory are skipped)")
    return svs, cxxs, tcls, dirs


def lint_files(paths: list[str | Path], *, max_module_statements: int | None = None,
               run_tools: bool = True,
               include_dirs: list[str | Path] | None = None,
               profile: str = "house") -> LintReport:
    """The per-file rules (S1-S12, H1-H6, G1) over files or directories outside a study
    layout. Directories are searched recursively, skipping gen/ and tb/ (gen/ is checked for
    S12 only). Golden resolution, testbenches and the walkthrough (G2-G4) need a study.

    Modules and headers a file uses are looked up in its own directory (and its gen/), in
    every ``include_dirs`` entry (``asp lint --files ... -y DIR``), in the directories of the
    other files and directories given, and in the harness library; so a generated wrapper
    that instantiates a module from elsewhere lints clean when that module is given too.

    ``profile="foreign"``: generated or third-party RTL (a tool's Verilog, a vendor's
    cells), where house style means nothing: only P1 (Verilator elaborates each file),
    S13 (signedness, lost carries) and the interface and protocol rules on yosys's netlist
    (S6's combinational ready-to-valid paths, S14, S15), every module of every file;
    no header, naming, style, format or S11 rule, no C++ rule (C++ files are not read).
    The report says which profile ran (``report.profile``, ``report.rules``)."""
    if profile not in PROFILES:
        raise LintInputError(f"unknown lint profile {profile!r} (known: {', '.join(PROFILES)})")
    foreign = profile == "foreign"
    tools.use_cache(None)  # no study build directory: cached only with ASP_LINT_CACHE=DIR
    report = LintReport(root=None, profile=profile,
                        rules=list(FOREIGN_RULES) if foreign else [])
    svs, cxxs, tcls, dirs = _expand(paths, report.notes)
    for d in include_dirs or []:
        if not Path(d).is_dir():
            raise FileNotFoundError(f"include directory {d}")
    if foreign:
        report.notes.append(f"profile foreign: {', '.join(FOREIGN_RULES)} only (no header, "
                            "naming, style, format or S11 rule)")
        if cxxs or tcls:
            report.notes.append(f"profile foreign: {len(cxxs) + len(tcls)} C++/Tcl file(s) "
                                "not read (the H rules are house style)")
            cxxs, tcls = [], []
        if not svs:
            raise LintInputError("profile foreign reads RTL only: no "
                                 f"{'/'.join(SV_SUFFIXES)} file among the arguments")
    else:
        report.notes.append("files mode: G2-G4 need a study and are not checked")
    ctx = sv.Ctx(params=None, notes=report.notes)
    if max_module_statements is not None:
        ctx.max_module_statements = max_module_statements
    cwd = Path.cwd().resolve()

    def rel_of(path: Path) -> str:
        path = path.resolve()
        return path.relative_to(cwd).as_posix() if path.is_relative_to(cwd) else str(path)

    search = list(dict.fromkeys(
        [Path(d).resolve() for d in include_dirs or []]
        + [p.parent.resolve() for p in svs] + [d.resolve() for d in dirs]))
    lib = [*search, *_harness_lib_dirs()]
    files = [sv.load(p, rel_of(p), lib) for p in svs]
    packages = pkgs.Packages(svs, lib)  # the files given first, then the search directories
    trees = _trees(report, files, lambda p: [p.parent, p.parent / "gen", *lib],
                   lambda p: [p.parent, *lib], packages, parse_rule=foreign) if files else None
    if foreign:
        report.modules = sum(len(f.modules) or len(sv.module_names_light(f)) for f in files)
    else:
        _check_sv(report, files, ctx, trees)
        entries = _sv_entries(files)
        cfiles = [cxx.load(p, rel_of(p)) for p in cxxs]
        viols, stages, _ = cxx.check(cfiles, None, tcls, rel_of)
        report.violations += viols
        entries += _stage_entries(stages, cfiles)
        report.modules = len(entries)
        report.golden_found = sum(1 for e in entries if e["golden_ref"])
        report.headers = _public(entries)
        note = free_form_note(entries)
        if note:
            report.notes.append(note)
        for d in dirs:
            report.violations += check_generated(d, rel_of)
    if svs and not report.modules:
        report.gaps.append(f"no module found in {len(svs)} RTL file(s): nothing was checked")
    if run_tools and svs:
        if not foreign:
            _run_tools(report, svs, lambda f: [f.parent, f.parent / "gen", *lib],
                       lambda f: [f.parent, *lib], lambda p: rel_of(p), packages)
        _run_cone(report, files, svs, list(dict.fromkeys(
            [d for p in svs for d in (p.parent, p.parent / "gen") if d.is_dir()]
            + [Path(d) for d in include_dirs or []])), libdirs=search, foreign=foreign)
        _run_tree(report, files, trees)
    elif foreign:
        report.gaps.append("--no-tools: S6, S13, S14 and S15 not checked")
    report.sort()
    return report


def headers(st: study_mod.Study | str | Path | None = None) -> dict[str, dict]:
    """``{name: {kind, name, function, golden, golden_ref, structural, latency, interfaces,
    parameters, file, line}}`` for every module (rtl) or stage function (hls) of a study."""
    st = _resolve_study(st)
    root = st.root

    def rel_of(path: Path) -> str:
        return path.resolve().relative_to(root).as_posix()

    if st.flavor == "rtl":
        rtl = root / "hw" / "rtl"
        paths = sorted(p for p in rtl.rglob("*.sv") if not _in_gen(p, rtl)) if rtl.is_dir() else []
        return _public(_sv_entries([sv.load(p, rel_of(p), [rtl / "gen"]) for p in paths]))
    hls = root / "hw" / "hls"
    paths = sorted(p for p in hls.rglob("*") if p.suffix in CXX_SUFFIXES
                   and not _in_gen(p, hls)) if hls.is_dir() else []
    files = [cxx.load(p, rel_of(p)) for p in paths]
    stages = [fn for f in files if f.path.suffix in (".h", ".hpp", ".hh") and not f.is_compat
              for fn in f.functions]
    return _public(_stage_entries(stages, files))
