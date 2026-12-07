"""``asp export rtl``: a unit's RTL closure as files a third-party packer reads.

The closure is decided by Verilator, not by a file glob: the unit's sources (an operator
unit's, a study module's instantiation closure, a library cell with what it uses) and every
directory a header may come from are given to ``verilator --json-only``; the files it read
(its tree's file table) and the modules and packages its elaborated design holds decide
what is exported. Written under ``OUT``:

- ``rtl/``: the sources, flat, each a copy (``--inline``: each with its includes inlined);
- ``include/``: the headers at the paths their `` `include`` directives name
  (``common_cells/registers.svh`` keeps its directory), generated ones included; absent
  with ``--inline``;
- ``LICENSES/``: the licence file of every vendored repository a file comes from;
- ``files.txt`` (one path per line, compile order: packages first, then every module after
  the modules it instantiates) and ``filelist.f`` (the same with ``+incdir+include``);
- ``ports.json``: the top's ports (name, direction, width, from Verilator's width-resolved
  tree) with its header's interface groups and the valid/ready streams;
- ``manifest.json``: the unit, where it came from, every file's role, origin, licence and
  sha256 (and the source's sha256 when the copy differs), the include directories and the
  check: Verilator elaborating the exported files alone (``--lint-only``, errors only).

Pitfall encoded here: a packer with no include path (``tapa pack --custom-rtl``, an XO)
needs the headers inlined (``--inline``); a header named by two files under two paths is
written once per path.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch, site

FORMAT = "asp-rtl-export"
VERSION = "1"
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_DECL = re.compile(r"^\s*(module|macromodule|package|interface)\s+(?:automatic\s+|static\s+)?"
                   r"(\w+)", re.M)
_INCLUDE = re.compile(r'^([ \t]*)`include[ \t]+"([^"]+)"[^\n]*$', re.M)
_PKG_USE = r"\b{name}\s*::"
_INST_USE = r"\b{name}\b\s*(?:#|[A-Za-z_]\w*\s*[\(\[])"


class ExportError(RuntimeError):
    """The unit cannot be exported (exit 1 from the command)."""


class ExportUsage(ExportError):
    """The request itself is wrong: an unknown unit, ``--set`` where it does not apply,
    an output directory that is not ours (exit 2)."""


@dataclass
class Closure:
    """What a unit's RTL is made of before Verilator has looked at it."""

    name: str  # what was asked for
    top: str  # the top module
    kind: str  # operator unit | study module | framework unit | library cell
    sources: list[Path]
    include_dirs: list[Path]
    root: Path | None = None  # the study, when the unit is a study's
    unit: Any = None  # the OperatorUnit, when it is one
    params: dict[str, Any] = field(default_factory=dict)  # build parameters (--set)
    notes: list[str] = field(default_factory=list)


# -- resolving a name ------------------------------------------------------------------------


def _study_root(root: str | Path | None) -> Path | None:
    from agentsparse import study as _study

    if root is not None:
        return Path(root).resolve()
    try:
        return _study.find_root()
    except _study.StudyError:
        return None


def resolve(name: str, root: str | Path | None = None, params: dict[str, Any] | None = None,
            build_dir: Path | None = None) -> Closure:
    """The closure of ``name``: ``"<study dir>::<unit>"``; inside a study (``root``, else
    the study at the working directory) its operator unit of that name, else its module
    ``hw/rtl/<name>.sv`` and what it instantiates; a framework operator unit
    (``op_dense_small``, ``topk_matvec``); a harness-library cell (``asp_fifo``) or a
    vendored one (``fifo_v3``, ``stream_fifo``). ``params``: build parameters of an
    operator unit (its headers rendered into ``build_dir``)."""
    from agentsparse.harness import lib
    from agentsparse.harness.operator import units

    params = dict(params or {})
    if units.STUDY_REF in name:
        sroot, _, uname = name.rpartition(units.STUDY_REF)
        return _of_unit(name, units.from_study(Path(sroot).expanduser(), uname), params,
                        build_dir)
    sroot = _study_root(root)
    if sroot is not None and units.defines(sroot, name):
        return _of_unit(name, units.resolve(name, sroot), params, build_dir)
    if sroot is not None and (sroot / "hw" / "rtl" / f"{name}.sv").is_file():
        rtl = sroot / "hw" / "rtl"
        closure = units.rtl_closure(rtl, name)
        srcs = lib.with_library(closure)
        gen = [rtl / "gen"] if (rtl / "gen").is_dir() else []
        notes = []
        if params:  # the study's headers at that point, ahead of the committed ones
            gen = [_module_point(sroot, params, build_dir), *gen]
            notes.append(f"headers rendered at {params} (the study's params.svh at that "
                         "point; its other generated headers are the base point's)")
        return Closure(name, name, "study module", srcs, [*gen, rtl], root=sroot,
                       params=params, notes=notes)
    try:
        unit = units.get(name)
    except KeyError:
        unit = None
    if unit is not None:
        return _of_unit(name, unit, params, build_dir)
    cell = lib.SOURCES.get(name)
    vend = lib.vendored().get(name)
    path = cell if cell is not None and cell.is_file() else (
        vend[1] if vend is not None and vend[0] == "module" else None)
    if path is not None:
        if params:
            raise ExportUsage(f"{name} is a library cell: set its SV parameters in the "
                              "instantiating design, not with --set")
        srcs = lib.with_library([path])
        return Closure(name, name, "library cell", srcs, [path.parent])
    where = f" (study {sroot})" if sroot is not None else " (no study here: -C or --study)"
    raise ExportUsage(f"unknown unit {name!r}{where}: not an operator unit, a study module, "
                      "a library cell or a vendored cell")


def _module_point(root: Path, params: dict[str, Any], build_dir: Path | None) -> Path:
    """A study module's export at a point (``--set``, 2026-11-27: the kernel exported the
    linear engine at NP = 3 from a clone with config.py edited): the study's ``params.svh``
    (and the harness header that follows it) rendered at that point into the build
    directory, checked as the flow checks a point; a header the study's own script
    generates is refused when the point changes what it depends on."""
    from agentsparse.flow import params as fp

    if build_dir is None:
        raise ExportError("--set needs a build directory for the rendered headers")
    gen = Path(build_dir) / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    try:
        values = fp.mirror_check(root, "rtl", dict(params), gen)
        problems = fp.gen_header_check(root, values)
    except fp.ParamError as exc:
        raise ExportUsage(f"--set {params}: {exc}") from None
    if problems:
        raise ExportUsage(f"--set {params}: " + "; ".join(problems))
    return gen


def _of_unit(name: str, unit: Any, params: dict[str, Any], build_dir: Path | None) -> Closure:
    from agentsparse.harness import lib

    up = unit.params(params) if params else dict(unit.param_defaults)
    # a framework unit lists its own files only; the library cells it uses come with them
    sources = lib.with_library([Path(s) for s in unit.sources_for(up if params else None)])
    incs = [Path(d) for d in unit.include_dirs]
    notes = []
    if params:
        if unit.headers is None:
            raise ExportUsage(f"{unit.name} renders no headers for other parameters; "
                              "export it at its defaults")
        if build_dir is None:
            raise ExportError("--set needs a build directory for the rendered headers")
        incs = [Path(d) for d in unit.headers(Path(build_dir), up)]
        built = {k: v for k, v in params.items() if k not in unit.per_call}
        call = {k: v for k, v in params.items() if k in unit.per_call}
        if built:
            notes.append(f"headers rendered at the build parameters {built}")
        if call:
            notes.append(f"per-call parameters {call}: no header changes; the example's "
                         "call carries them")
    # framework units find the slot headers (op_params.svh, mp_params.svh) beside them
    extra = [d for s in sources for d in (s.parent / "gen", s.parent) if d.is_dir()]
    kind = "operator unit" if unit.root is not None else "framework unit"
    return Closure(name, unit.name, kind, sources, list(dict.fromkeys([*incs, *extra])),
                   root=unit.root, unit=unit, params=params, notes=notes)


# -- what Verilator read -----------------------------------------------------------------------


@dataclass
class Elaborated:
    files: list[Path]  # every file Verilator read (sources and headers), real paths
    units: dict[str, Path]  # module / package / interface name -> its file (used ones)
    ports: list[dict[str, Any]]
    tool: str


def _verilator() -> str:
    exe = site.tool_path("verilator") or launch.find("verilator")
    if not exe:
        raise ExportError("verilator not found (site config `verilator`, PATH): the closure "
                          "is what Verilator reads, so the export needs it")
    return str(exe)


def elaborate(c: Closure) -> Elaborated:
    """Run ``verilator --json-only`` on the closure; the files it read, the units of the
    elaborated design and the top's ports."""
    from agentsparse.harness import lib

    exe = _verilator()
    incs = list(dict.fromkeys([*c.include_dirs, *lib.include_dirs(c.sources)]))
    config = [str(p) for p in lib.verilator_config(c.sources)]
    with tempfile.TemporaryDirectory(prefix="asp-export-") as tmp:
        args = ["--json-only", "-Wno-fatal", "-Wno-lint", "-Wno-style", "-DSYNTHESIS",
                "--Mdir", tmp, "--top-module", c.top, *[f"-I{Path(i).resolve()}" for i in incs],
                *config, *[str(Path(s).resolve()) for s in c.sources]]
        r = launch.verilator(args, exe=exe, timeout=600)
        if not r.ok:
            first = next((ln for ln in r.output.splitlines() if ln.startswith("%Error")),
                         r.why() or r.tail(5))
            raise ExportError(f"Verilator cannot elaborate {c.top}: {first}")
        tree = json.loads((Path(tmp) / f"V{c.top}.tree.json").read_text())
        meta = json.loads((Path(tmp) / f"V{c.top}.tree.meta.json").read_text())
    ids = {k: Path(v["realpath"]) for k, v in meta["files"].items()
           if not str(v["filename"]).startswith("<") and Path(v["realpath"]).is_file()}
    units_: dict[str, Path] = {}
    for m in tree.get("modulesp", []):
        loc = str(m.get("loc", "")).split(",")[0]
        if loc in ids and m.get("origName"):
            units_.setdefault(m["origName"], ids[loc])
    top = next((m for m in tree.get("modulesp", []) if m.get("origName") == c.top
                and m.get("type") == "MODULE"), None)
    if top is None:
        raise ExportError(f"{c.top} is not in Verilator's elaborated design")
    return Elaborated(sorted(set(ids.values())), units_, _ports(tree, top),
                      _version(exe))


def _version(exe: str) -> str:
    r = launch.verilator(["--version"], exe=exe, timeout=30)
    return r.output.strip().splitlines()[0] if r.ok and r.output.strip() else "verilator"


def _dtypes(tree: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    todo: list[Any] = [tree]
    while todo:
        n = todo.pop()
        if isinstance(n, dict):
            if "DTYPE" in str(n.get("type", "")) and "addr" in n:
                out[n["addr"]] = n
            todo.extend(v for v in n.values() if isinstance(v, dict | list))
        elif isinstance(n, list):
            todo.extend(n)
    return out


def _width(d: dict[str, Any] | None, types: dict[str, dict[str, Any]]) -> int | None:
    if d is None:
        return None
    rng = d.get("range")
    if d.get("type") == "BASICDTYPE":
        if not rng:
            return 1
        hi, _, lo = str(rng).partition(":")
        return abs(int(hi) - int(lo)) + 1
    if d.get("type") == "REFDTYPE" or d.get("type") == "TYPEDEFDTYPE":
        return _width(types.get(str(d.get("dtypep"))), types)
    return None  # a packed struct or array port: the width is not read here


def _ports(tree: dict[str, Any], top: dict[str, Any]) -> list[dict[str, Any]]:
    types = _dtypes(tree)
    out = []
    for n in top.get("stmtsp", []):
        if n.get("type") == "VAR" and n.get("varType") == "PORT":
            d = types.get(str(n.get("dtypep")))
            w = _width(d, types)
            out.append({"name": n["name"], "direction": str(n.get("direction", "")).lower(),
                        "width": w, **({"type": d.get("type")} if w is None and d else {})})
    return out


# -- compile order --------------------------------------------------------------------------


def _declares(text: str) -> list[tuple[str, str]]:
    return [(k, n) for k, n in _DECL.findall(text)]


def compile_order(files: list[Path], top: str) -> list[Path]:
    """``files`` (the sources the design uses) in an order every tool accepts: packages
    first, each after the packages it names; then every module after the modules it
    instantiates, the top's file last."""
    text = {f: _COMMENT.sub(" ", f.read_text(errors="replace")) for f in files}
    decl = {f: _declares(text[f]) for f in files}
    pkgs = [f for f in files if any(k == "package" for k, _ in decl[f])]
    by_name = {n: f for f in files for _, n in decl[f]}

    def uses(f: Path, kinds: tuple[str, ...]) -> list[Path]:
        out = []
        own = {n for _, n in decl[f]}
        for name, g in by_name.items():
            if g == f or name in own:
                continue
            kind = next(k for k, n in decl[g] if n == name)
            if kind not in kinds:
                continue
            pat = _PKG_USE if kind == "package" else _INST_USE
            if re.search(pat.format(name=re.escape(name)), text[f]):
                out.append(g)
        return out

    order: list[Path] = []
    seen: set[Path] = set()

    def visit(f: Path, kinds: tuple[str, ...]) -> None:
        seen.add(f)
        for g in uses(f, kinds):
            if g not in seen:
                visit(g, kinds)
        order.append(f)

    for p in pkgs:
        if p not in seen:
            visit(p, ("package",))
    top_file = by_name.get(top)
    for f in [*(x for x in files if x != top_file), *([top_file] if top_file else [])]:
        if f not in seen:
            visit(f, ("module", "macromodule", "interface"))
    return order


# -- origins and licences ---------------------------------------------------------------------


def _licence_name(path: Path) -> str:
    try:
        head = " ".join(path.read_text(errors="replace").split()[:40]).lower()
    except OSError:
        return "unknown"
    for needle, name in (("apache license", "Apache-2.0"), ("solderpad hardware license",
                         "SHL-0.51" if "0.51" in head else "Solderpad"),
                         ("mit license", "MIT"), ("bsd", "BSD"), ("isc license", "ISC")):
        if needle in head:
            return name
    return f"see {path.name}"


def _package_licence() -> str:
    import tomllib

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        lic = tomllib.loads(pyproject.read_text()).get("project", {}).get("license", {})
        return str(lic.get("text") or lic) if lic else "Apache-2.0"
    except (OSError, ValueError):
        return "Apache-2.0"  # the package's LICENSE


def origin(path: Path, root: Path | None) -> dict[str, Any]:
    """Where ``path`` comes from and under which licence: a vendored repository (its
    pin), the agentsparse package, the study, or elsewhere (licence not stated)."""
    from agentsparse.harness import lib

    path = Path(path).resolve()
    third = lib.THIRD_PARTY.resolve()
    if path.is_relative_to(third):
        repo = path.relative_to(third).parts[0]
        pin = json.loads((third / "pin.json").read_text())["repos"].get(repo, {})
        return {"origin": "vendored", "repository": repo, "url": pin.get("url"),
                "tag": pin.get("tag"), "commit": pin.get("commit"),
                "licence": pin.get("license", "unknown"),
                "licence_file": f"LICENSES/{repo}.LICENSE"}
    pkg = Path(__file__).resolve().parents[1]
    if path.is_relative_to(pkg):
        return {"origin": "agentsparse", "licence": _package_licence()}
    if root is not None and path.is_relative_to(Path(root).resolve()):
        lic = Path(root) / "LICENSE"
        return {"origin": "study", "study": Path(root).name,
                "licence": _licence_name(lic) if lic.is_file() else "not stated"}
    return {"origin": "external", "licence": "not stated"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _generated(path: Path) -> bool:
    head = "\n".join(path.read_text(errors="replace").splitlines()[:5])
    return "gen" in path.parts[:-1] or "GENERATED" in head


# -- includes ------------------------------------------------------------------------------


def _find_include(name: str, where: Path, incdirs: list[Path]) -> Path | None:
    for d in [where, *incdirs]:
        f = Path(d) / name
        if f.is_file():
            return f.resolve()
    return None


def _include_names(files: list[Path], incdirs: list[Path]) -> dict[Path, list[str]]:
    """header real path -> the names `` `include`` directives give it, over ``files`` and
    the headers they reach."""
    out: dict[Path, list[str]] = {}
    todo, seen = list(files), set(files)
    while todo:
        f = todo.pop()
        for _, name in _INCLUDE.findall(f.read_text(errors="replace")):
            hit = _find_include(name, f.parent, incdirs)
            if hit is None:
                continue
            names = out.setdefault(hit, [])
            if name not in names:
                names.append(name)
            if hit not in seen:
                seen.add(hit)
                todo.append(hit)
    return out


_DEFINE = re.compile(r"^[ \t]*`define[ \t]+([A-Za-z_]\w*)(\([^)]*\))?[ \t]*((?:[^\n]*\\\n)*[^\n]*)",
                     re.M)
_GUARD = re.compile(r"\A(?:\s|//[^\n]*\n|/\*.*?\*/|`(?:timescale|default_nettype)[^\n]*\n)*"
                    r"`ifndef[ \t]+(\w+)\s*`define[ \t]+\1\b", re.S)


def defines(text: str) -> dict[str, str]:
    """The macros ``text`` defines: name -> its definition (arguments and body, comments
    and blank space folded); a name defined more than once (in two branches of an
    `` `ifdef``) maps to every definition in order, joined by `` | ``, so two texts that
    differ in any branch differ here."""
    out: dict[str, list[str]] = {}
    for name, args, body in _DEFINE.findall(text):
        body = _COMMENT.sub(" ", body.replace("\\\n", " "))
        d = " ".join(f"{args or ''} {body}".split())
        if d not in out.setdefault(name, []):
            out[name].append(d)
    return {n: " | ".join(v) for n, v in out.items()}


def _uses(text: str, name: str) -> bool:
    """``text`` tests or uses macro ``name`` (`` `NAME``, `` `ifdef NAME`` ...)."""
    return re.search(rf"`(?:(?:ifdef|ifndef|elsif|undef)[ \t]+)?{re.escape(name)}\b",
                     text) is not None


_DEFAULT = re.compile(r"`ifndef[ \t]+(\w+)\s*`define[ \t]+\1[ \t]+\S")


def unit_macros(prefix: str, own: list[Path], study_headers: list[Path],
                others: list[Path]) -> tuple[dict[str, str], dict[str, str]]:
    """The macros a study defines (in its headers and its own sources) -> the name they
    take in an inlined export, ``<PREFIX>__<NAME>`` (``prefix``: the study's name, so two
    units of one study export the files they share identically), and the names kept as
    they are, with the reason: one a file left untouched (``others``: vendored and library
    sources and headers) tests or uses (an assertion switch such as
    ``COMMON_CELLS_ASSERTS_OFF``: renamed in the study's files only, the cell would no
    longer see it), and one defined as an overridable default (`` `ifndef X `define X
    <value>``: a ``+define+X=`` on a tool's command line would stop reaching it).

    Why rename: a TAPA project (and any tool that reads several files as one compilation
    unit) keeps macros from file to file. Before 2026-11-27 two studies' exports inlined
    their ``params.svh`` under one guard ``PARAMS_SVH``, so the second study's macros were
    never defined (its files fell out of the packed ``.xo``), and macros of one name with
    other values (``ACC_W`` 64 and 48) would have set one study's widths in the other's
    modules. A kept name is left to ``asp export pack``'s check across units."""
    names: set[str] = set()
    texts = [f.read_text(errors="replace") for f in [*study_headers, *own]]
    for t in texts:
        names |= set(defines(t))
    outside = [f.read_text(errors="replace") for f in others]
    kept: dict[str, str] = {}
    for n in sorted(names):
        user = next((f.name for f, t in zip(others, outside, strict=True) if _uses(t, n)),
                    None)
        if user is not None:
            kept[n] = f"read by {user}, which the export does not rewrite"
        elif any(m.group(1) == n for t in texts for m in _DEFAULT.finditer(t)):
            kept[n] = ("an overridable default (`ifndef / `define with a value): a "
                       "+define+ on the command line must still reach it")
    pfx = re.sub(r"\W", "_", prefix).upper()
    return {n: f"{pfx}__{n}" for n in sorted(names) if n not in kept}, kept


def rename_macros(text: str, names: dict[str, str]) -> str:
    """``text`` with each macro of ``names`` renamed where it is defined, tested or
    used (`` `NAME``, `` `define/ifdef/ifndef/elsif/undef NAME``)."""
    if not names:
        return text
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    text = re.sub(rf"(`(?:define|ifdef|ifndef|elsif|undef)[ \t]+)({alt})\b",
                  lambda m: m.group(1) + names[m.group(2)], text)
    return re.sub(rf"`({alt})\b", lambda m: "`" + names[m.group(1)], text)


def inline(path: Path, incdirs: list[Path], read: set[Path], unresolved: list[str],
           stack: tuple[Path, ...] = ()) -> str:
    """``path``'s text with every `` `include`` it (and what it includes) names replaced
    by the file's text, between marker comments; an include not found on disk is left as
    written and listed in ``unresolved`` (one under an ``ifdef`` the design never takes,
    such as a UVM macro file)."""
    def sub(m: re.Match[str]) -> str:
        indent, name = m.group(1), m.group(2)
        hit = _find_include(name, path.parent, incdirs)
        if hit is None or hit in stack:
            if hit is None and name not in unresolved:
                unresolved.append(name)
            return m.group(0)
        read.add(hit)
        body = inline(hit, incdirs, read, unresolved, (*stack, path))
        return (f'{indent}// ---- `include "{name}" inlined by asp export rtl\n{body}'
                f"{'' if body.endswith(chr(10)) else chr(10)}{indent}// ---- end of {name}")
    return _INCLUDE.sub(sub, path.read_text(errors="replace"))


# -- data files a source reads ($readmemh) ----------------------------------------------------

_READMEM = re.compile(r"\$readmem[hb]\s*\(\s*(?:\"([^\"]+)\"|(\w+))")


def data_files(sources: list[Path]) -> list[dict[str, Any]]:
    """The files the sources read with ``$readmemh`` / ``$readmemb``: a literal path, or a
    parameter's string default; found beside the source, in its ``roms/``, or under the
    vendored repository it belongs to. An instance may override the parameter; the
    manifest says so."""
    from agentsparse.harness import lib

    out: list[dict[str, Any]] = []
    for src in sources:
        text = _COMMENT.sub(" ", src.read_text(errors="replace"))
        for lit, ident in _READMEM.findall(text):
            name = lit
            if ident:
                m = re.search(rf"parameter\s+(?:string\s+)?{re.escape(ident)}\s*=\s*\"([^\"]+)\"",
                              text)
                name = m.group(1) if m else ""
            if not name:
                out.append({"source": src.name, "parameter": ident, "found": None})
                continue
            cands = [src.parent / name, src.parent / "roms" / name]
            third = lib.THIRD_PARTY.resolve()
            if src.resolve().is_relative_to(third):
                repo = third / src.resolve().relative_to(third).parts[0]
                cands += sorted(repo.rglob(Path(name).name))
            hit = next((c for c in cands if c.is_file()), None)
            out.append({"source": src.name, "parameter": ident or None, "name": name,
                        "found": hit.resolve() if hit else None})
    return out


# -- the export ------------------------------------------------------------------------------


def _outside_study(name: str, root: str | Path | None, out: Path) -> None:
    """Refuse an ``out`` inside the study whose unit is exported: an export never writes
    into the study (2026-11-27: ``asp -C <study> export --out x`` wrote ``<study>/x``)."""
    from agentsparse.harness.operator import units

    sroot = (Path(name.rpartition(units.STUDY_REF)[0]).expanduser()
             if units.STUDY_REF in name else _study_root(root))
    if sroot is not None and out.is_relative_to(Path(sroot).resolve()):
        raise ExportUsage(f"--out {out} is inside the study {sroot}: an export never writes "
                          "into the study (choose a directory outside it)")


def _prepare_out(out: Path) -> None:
    if out.exists():
        if not out.is_dir():
            raise ExportUsage(f"{out} is not a directory")
        if any(out.iterdir()):
            prev = out / "manifest.json"
            try:
                ours = json.loads(prev.read_text()).get("format") == FORMAT
            except (OSError, ValueError):
                ours = False
            if not ours:
                raise ExportUsage(f"{out} is not empty and holds no earlier export "
                                  "(manifest.json): choose an empty or new directory")
            for sub in ("rtl", "include", "LICENSES", "data", "cmodel", "example", "tapa"):
                shutil.rmtree(out / sub, ignore_errors=True)
            for f in ("files.txt", "filelist.f", "ports.json", "manifest.json", "wrap.json"):
                (out / f).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    # claimed at once, so an export that stops half way can be written again
    (out / "manifest.json").write_text(json.dumps({"format": FORMAT, "complete": False}) + "\n")


def _interfaces(top_file: Path, ports: list[dict[str, Any]]) -> dict[str, Any]:
    """The top header's ``Interfaces:`` groups (lint's reading; none for a free-form or
    absent tag) and its valid/ready streams (from the groups, else paired by name)."""
    from agentsparse.lint import cone
    from agentsparse.lint.headers import Header, _file_header, interfaces

    try:
        hdr, _ = _file_header(top_file)
        groups = interfaces(top_file) or []
    except Exception:  # noqa: BLE001 - a file lint cannot read: ports only
        hdr, groups = Header(), []
    dirs = {p["name"]: p["direction"] for p in ports}
    streams = cone.streams_of(hdr, dirs, driven_only=False)
    return {"groups": [{k: g.get(k) for k in ("label", "kind", "ports", "note", "count")}
                       for g in groups],
            "streams": [{"label": s.label, "valid": s.valid, "ready": s.ready,
                         "payload": s.payload,
                         "direction": "out" if dirs.get(s.valid) == "output" else "in"}
                        for s in streams]}


# where a header rendered at a point stands in the study (its committed copy)
HEADER_REL = {"params.svh": "hw/rtl/gen/params.svh", "st_params.svh": "hw/rtl/gen/st_params.svh"}


def _study_origin(root: Path) -> dict[str, Any]:
    lic = Path(root) / "LICENSE"
    return {"origin": "study", "study": Path(root).name,
            "licence": _licence_name(lic) if lic.is_file() else "not stated"}


def _study_name(root: Path | None) -> str | None:
    """``[study] name`` of the study at ``root`` (the macro prefix of its exports)."""
    if root is None:
        return None
    try:
        import tomllib

        return str(tomllib.loads((Path(root) / "study.toml").read_text())["study"]["name"])
    except (OSError, KeyError, ValueError):
        return Path(root).name


def _macro_table(out: Path, order_rel: list[str]) -> dict[str, Any]:
    """Every macro the exported RTL defines (name -> definition) and every include guard
    (name -> the sha256 of the text it guards), for ``asp export pack`` to refuse two
    units whose macros or guards collide."""
    macros: dict[str, str] = {}
    guards: dict[str, str] = {}
    for rel in order_rel:
        text = (out / rel).read_text(errors="replace")
        for n, d in defines(text).items():  # every definition, from every file
            have = macros.get(n)
            if have is None:
                macros[n] = d
            elif d not in have.split(" | "):
                macros[n] = f"{have} | {d}"
        for m in re.finditer(r"// ---- `include \"([^\"]+)\" inlined by asp export rtl\n(.*?)"
                             r"// ---- end of \1", text, re.S):
            g = _GUARD.match(m.group(2))
            if g:
                guards.setdefault(g.group(1), _sha(m.group(2).encode()))
    return {"macros": macros, "guards": guards}


def _bundles(top_file: Path | None, top: str,
             values: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The top header's ``[stream x N]`` groups: valid port -> ``{"count": N as written,
    "value": its value at the export's point or None}``. A member whose declared range
    does not name N is refused (``lint.sv.bundle_unnamed``). A header lint cannot read
    gives no bundles, and the wrap then refuses any vector valid (``tapa._split``)."""
    if top_file is None:
        return {}
    from agentsparse.lint import sv
    from agentsparse.lint.headers import interfaces

    try:
        groups = interfaces(top_file) or []
        mod = next((m for m in sv.load(top_file, top_file.name).modules if m.name == top),
                   None)
    except Exception:  # noqa: BLE001 - a file lint cannot read: no bundles
        return {}
    out = {}
    for g in groups:
        if g.get("kind") == "stream" and g.get("count"):
            count, members = str(g["count"]), list(g.get("ports") or [])
            miss = sv.bundle_unnamed(mod, members, count) if mod is not None else []
            if miss:
                raise ExportUsage(f"--wrap tapa: {top}: "
                                  + sv.bundle_unnamed_message(g["label"], count, miss))
            valid = [q for q in members if q.endswith("valid")]
            if len(valid) == 1:
                v = count if count.isdigit() else values.get(count)
                try:
                    value = int(v) if v is not None else None
                except (TypeError, ValueError):
                    value = None
                out[valid[0]] = {"count": count, "value": value}
    return out


WRAPS = ("tapa",)


def export_rtl(name: str, out: str | Path, *, root: str | Path | None = None,
               inline_includes: bool = False, params: dict[str, Any] | None = None,
               check: bool = True, wrap: str | None = None, task: str | None = None,
               stream_names: dict[str, str] | None = None,
               wrap_mode: str = "call") -> dict[str, Any]:
    """Export unit ``name``'s RTL closure into ``out`` (module doc); returns the manifest.
    ``inline_includes``: headers inlined into each source (no ``include/``); ``params``: an
    operator unit's build parameters; ``check``: elaborate the exported files alone.
    ``wrap="tapa"``: also the top a TAPA task's custom RTL needs around the unit
    (:mod:`.tapa`; ``task`` its module name, ``stream_names`` stream label -> FIFO name,
    ``wrap_mode`` ``call``, ``detached`` or ``frames``): ``rtl/<task>_core.sv`` and the
    Verilog-2001 shell ``rtl/<task>.v``, last in the compile order and the top the check
    elaborates."""
    if wrap is not None and wrap not in WRAPS:
        raise ExportUsage(f"--wrap {wrap}: known wraps are {', '.join(WRAPS)}")
    from . import vouch

    vouch.environment()  # before anything is written
    out = Path(out).resolve()
    _outside_study(name, root, out)
    _prepare_out(out)
    build = out / ".build"
    c = resolve(name, root, params, build if params else None)
    el = elaborate(c)
    from agentsparse.harness import lib

    incdirs = [Path(d).resolve() for d in [*c.include_dirs, *lib.include_dirs(c.sources)]]
    srcset = {Path(s).resolve() for s in c.sources}
    used_files = set(el.units.values())
    sources = [Path(s).resolve() for s in c.sources if Path(s).resolve() in used_files]
    dropped = sorted(s.name for s in srcset - used_files)
    order = compile_order(sources, c.top)
    headers_read = [f for f in el.files if f not in srcset and f.suffix != ".vlt"]
    # what the export vouches for, before anything is packaged (vouch.py)
    state: dict[str, Any] = {}
    if c.root is not None:
        state.update(vouch.pin(c.root))
        state.update(vouch.headers(c.root, c.unit, c.params, headers_read, sources,
                                   build if params else None))
        state.update(vouch.tree(c.root))
    state.update(vouch.packaged_params(headers_read, c.unit, c.params, c.root))
    names = _include_names(order, incdirs)
    vlt = [f for f in el.files if f.suffix == ".vlt"]

    files: list[dict[str, Any]] = []
    seen_names: dict[str, Path] = {}
    (out / "rtl").mkdir()
    # inlined: the study's macros take unit-prefixed names in the study's own files, so
    # the export leaves no macro another unit's files could see or redefine
    study_headers = [h for h in headers_read
                     if origin(h, c.root)["origin"] not in ("vendored", "agentsparse")]
    own_sources = [s for s in order if origin(s, c.root)["origin"] not in ("vendored",
                                                                           "agentsparse")]
    others = [*(s for s in order if s not in own_sources),
              *(h for h in headers_read if h not in study_headers)]
    prefix = _study_name(c.root) or c.top
    renamed, kept = (unit_macros(prefix, own_sources, study_headers, others)
                     if inline_includes else ({}, {}))
    unresolved: list[str] = []
    for s in order:
        if s.name in seen_names:
            raise ExportError(f"two sources named {s.name}: {seen_names[s.name]} and {s}")
        seen_names[s.name] = s
        raw = s.read_bytes()
        if inline_includes:
            read: set[Path] = set()
            text = inline(s, incdirs, read, unresolved)
            if s in own_sources:
                text = rename_macros(text, renamed)
            data = text.encode()
        else:
            data = raw
        (out / "rtl" / s.name).write_bytes(data)
        files.append({"path": f"rtl/{s.name}", "role": "source", "from": str(s),
                      "sha256": _sha(data),
                      **({"source_sha256": _sha(raw)} if data != raw else {}),
                      "declares": [n for _, n in _declares(_COMMENT.sub(" ", raw.decode(
                          errors="replace")))],
                      **origin(s, c.root)})
    header_paths: list[str] = []
    for h in headers_read:
        role = "generated header" if _generated(h) else "header"
        entry = {"role": role, "from": str(h), "sha256": _sha(h.read_bytes()), **origin(h, c.root)}
        if h.resolve().is_relative_to(build.resolve()) and c.root is not None:
            # rendered at the --set point into the export's build directory (removed at the
            # end): the study's own header, from its model/config.py
            entry.update(_study_origin(c.root), **{
                "from": f"{HEADER_REL.get(h.name, h.name)} rendered at {c.params}"})
        if inline_includes:
            files.append({"path": None, "inlined": True, **entry})
            continue
        for nm in names.get(h, [h.name]):
            dst = out / "include" / nm
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(h, dst)
            header_paths.append(f"include/{nm}")
            files.append({"path": f"include/{nm}", **entry})
    reads = []
    for d in data_files(order):
        entry = {k: v for k, v in d.items() if k != "found"}
        if d["found"] is not None:
            dst = out / "data" / Path(d["name"]).name
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(d["found"], dst)
            files.append({"path": f"data/{dst.name}", "role": "data", "from": str(d["found"]),
                          "sha256": _sha(dst.read_bytes()), **origin(d["found"], c.root)})
            entry["path"] = f"data/{dst.name}"
        entry["note"] = ("read by $readmem at elaboration: the path is the parameter's default "
                         "(relative to the tool's run directory) unless an instance overrides "
                         "it" if d.get("parameter") else "read by $readmem at elaboration")
        reads.append(entry)
    licences = {}
    for f in files:
        if f["origin"] == "vendored" and f["repository"] not in licences:
            lic = lib.THIRD_PARTY / f["repository"] / "LICENSE"
            if lic.is_file():
                (out / "LICENSES").mkdir(exist_ok=True)
                shutil.copyfile(lic, out / "LICENSES" / f"{f['repository']}.LICENSE")
                licences[f["repository"]] = f"LICENSES/{f['repository']}.LICENSE"
    order_rel = [f"rtl/{s.name}" for s in order]
    wrapped = None
    if wrap == "tapa":
        from . import tapa

        wrapped = tapa.plan(el.ports, c.top, task, stream_names, mode=wrap_mode,
                            bundles=_bundles(el.units.get(c.top), c.top,
                                             state.get("params") or {}))
        t = wrapped["task"]
        modules = {n for f in files for n in f.get("declares", [])}
        clash = sorted({t, wrapped["core"]} & modules) + sorted(
            n for n in (f"{t}.sv", f"{t}.v", f"{wrapped['core']}.sv") if n in seen_names)
        if clash:
            raise ExportUsage(f"--task {t}: a source of the unit has that name ({clash})")
        for name, text, role, mod in (
                (f"{wrapped['core']}.sv", tapa.render(wrapped), "wrapper", wrapped["core"]),
                (f"{t}.v", tapa.shell(wrapped), "wrapper shell", t)):
            data = text.encode()
            (out / "rtl" / name).write_bytes(data)
            files.append({"path": f"rtl/{name}", "role": role, "from": None,
                          "sha256": _sha(data), "declares": [mod],
                          "origin": "generated", "licence": _package_licence()})
            order_rel.append(f"rtl/{name}")
        (out / "tapa").mkdir()
        for name, text, role in (
                (f"{t}_words.h", tapa.words_header(wrapped), "wrapper header"),
                (f"{t}_task.h", tapa.task_header(wrapped), "task definition"),
                (f"{t}_placeholder.h", tapa.placeholder_header(wrapped),
                 "task definition (placeholder form)")):
            data = text.encode()
            (out / "tapa" / name).write_bytes(data)
            files.append({"path": f"tapa/{name}", "role": role, "from": None,
                          "sha256": _sha(data), "origin": "generated",
                          "licence": _package_licence()})
        wrapped["ports"] = tapa.wrapper_ports(wrapped)
        (out / "wrap.json").write_text(json.dumps(wrapped, indent=1) + "\n")
    (out / "files.txt").write_text("\n".join(order_rel) + "\n")
    incs = [] if inline_includes else ["include"]
    (out / "filelist.f").write_text("".join(f"+incdir+{d}\n" for d in incs)
                                    + "\n".join(order_rel) + "\n")
    top_file = el.units.get(c.top)
    ports = {"top": c.top, "ports": el.ports,
             **(_interfaces(top_file, el.ports) if top_file else {"groups": [], "streams": []})}
    (out / "ports.json").write_text(json.dumps(ports, indent=1) + "\n")
    manifest: dict[str, Any] = {
        "format": FORMAT, "version": VERSION, "complete": True, "unit": name, "top": c.top,
        "kind": c.kind,
        "study": str(c.root) if c.root else None,
        "study_commit": _commit(c.root), "agentsparse_commit": _commit(
            Path(__file__).resolve().parents[2]),
        **state,  # params read back from the packaged headers, pin, tree (vouch.py)
        "inline": inline_includes,
        "compile_order": order_rel, "include_dirs": incs,
        "macro_prefix": prefix if inline_includes else None,
        "macros_renamed": renamed, "macros_kept": kept, **_macro_table(out, order_rel),
        "files": files, "licences": licences, "unresolved_includes": unresolved,
        "not_used": dropped, "data_reads": reads,
        "tool_config": [{"from": str(v), "note": "Verilator waiver file of the vendored "
                         "cells (Verilator command lines only; not exported)"} for v in vlt],
        "closure_by": el.tool, "notes": c.notes,
        "created": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
    }
    if c.root is not None:
        manifest["visibility"] = _visibility(c.root)
    if wrapped is not None:
        t = wrapped["task"]
        manifest["wrap"] = {"kind": wrap, "top": t, "unit": c.top, "mode": wrap_mode,
                            "file": f"rtl/{t}.v", "core": f"rtl/{wrapped['core']}.sv",
                            "layout": "wrap.json",
                            "words_header": f"tapa/{t}_words.h",
                            "task_header": f"tapa/{t}_task.h",
                            "placeholder_header": f"tapa/{t}_placeholder.h",
                            "unconnected_outputs": wrapped["unconnected_outputs"]}
    top = wrapped["task"] if wrapped is not None else c.top
    manifest["check"] = check_export(out, top) if check else {"ran": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    shutil.rmtree(build, ignore_errors=True)
    return manifest


def _commit(path: Path | None) -> str | None:
    if path is None:
        return None
    r = launch.git(["rev-parse", "HEAD"], cwd=path)
    if not r.ok:
        return None
    dirty = launch.git(["status", "--porcelain", "--untracked-files=no"], cwd=path)
    return r.stdout.strip() + ("-dirty" if dirty.ok and dirty.stdout.strip() else "")


def _visibility(root: Path) -> str | None:
    from agentsparse import study as _study

    try:
        return _study.load(root).visibility
    except Exception:  # noqa: BLE001 - informative only
        return None


def check_export(out: Path, top: str) -> dict[str, Any]:
    """Verilator elaborates the exported files alone (``filelist.f`` in ``out``, errors
    only): the export is self-contained."""
    exe = _verilator()
    r = launch.verilator(["--lint-only", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                          "-DSYNTHESIS", "--top-module", top, "-f", "filelist.f"],
                         exe=exe, timeout=600, cwd=out)
    first = next((ln for ln in r.output.splitlines() if ln.startswith("%Error")), None)
    return {"ran": True, "ok": r.ok, "tool": _version(exe),
            "command": f"verilator --lint-only -DSYNTHESIS --top-module {top} -f filelist.f",
            **({"error": first or r.why()} if not r.ok else {})}
