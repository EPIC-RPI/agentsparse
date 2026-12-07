"""Whether a record still describes the current source (dossier "What was not done").

A record carries the commit it was produced at (``source.commit``). It is *stale* when
something it **consumed** changed between that commit and HEAD in a way that can change
behaviour (contract ``results.md``, "Staleness"; ``docs/dossier.md``). What a record
consumed (:meth:`Checker.consumed`):

- **The effective parameters of its point.** ``params`` holds them. A change to
  ``model/config.py`` or to ``spec.json``'s ``params`` stales the record only when the
  current configuration gives a different value, at the record's point, for a parameter
  the record carries (``derive()`` now computes a width differently, a parameter became
  derived). A changed default describes another point, not this one. The generated
  parameter headers (:data:`GENERATED`) are a render of the parameters and are never
  compared as files.
- **The study.toml keys its tier reads** (:data:`STUDY_KEYS`: the target clock and part
  for synthesis, place and route, gate level and the card; the ASIC library for ASIC
  tiers; the harness for harness runs; ``[baseline] params`` for baseline records that
  were run through it). Every other key (name, visibility, top, package, style, seam,
  the baseline's variant label, command-option defaults such as ``[harness] cell``) is
  not consumed: :data:`NOT_CONSUMED`.
- **spec.json's numerics** (``format``, ``quant``, ``arithmetic``) for records that ran
  on data (golden model, simulation, card; an evaluation only when it cites spec.json).
  The linear law (``quant.law``) is compared as the law each end *means*
  (:func:`effective_law`): a fixed-point spec without a law meant ``div`` until the
  injector's default became ``vllm`` (:data:`LAW_DEFAULT_SINCE`), so a record made before
  that from such a spec ran ``div``, and the same text read now means ``vllm``. Writing the
  law a record ran into the spec stales nothing; a change of the effective law, written
  or by the default, stales the records that ran on data, reported as input
  :data:`LAW_INPUT` ("old law", cause :data:`CAUSE_LAW`).
- **The law of an injector run.** A record citing an injector result document (one with
  ``injector.shared_spec``, fixed point) ran the law the document names
  (``shared_spec.law``; a document without one was made under ``div``); it is "old law"
  when the spec file that document ran (``shared_spec.path``: relative to the document's
  directory since 2026-12-02, absolute before, none in an imported copy:
  ``bridge.docpaths``; else a spec the record
  cites, else the document's copy of it) now means another law. A record citing a spec
  file and no document ran that file's effective law at its commit. A cited spec file whose
  text changed only in how its law is written is not a change.
- **The source files of its design**, not whole directories: the HDL files reachable by
  module instantiation and ``include`` from the modules the record names (its ``unit`` and
  ``variant``), each module's sidecar (``<module>.toml``) and the sidecar's twin; for
  simulation, the testbench directory ``tb/<module>/`` and the conftest files above it;
  for a run on the hls C testbench (``sim_c``, ``cosim``, the stall step's records),
  ``tb/hls/`` and ``model/gen_vectors.py`` with what it imports; for a golden-test run (a
  ``model`` record citing ``golden.log`` or the agreement report), ``model/test_*.py`` and
  ``model/check_agreement.py``; for another ``model`` record, what made it: the twins of
  the cells it names, its ``tools.model`` / ``tools.script``, ``model/<unit>.py`` (a
  record of a package module consumes no study model file). A ``model`` record naming none
  of these *may* have run the golden tests' imports: those are its shared inputs
  (``Finding.shared``), not stale on their own, and the dossier states once how many
  records share a changed one. For an evaluation, the files it cites; then every study
  Python file these import, transitively. A record whose unit is a package module (a
  harness core, a library cell) consumes no study HDL; a record naming nothing the study
  or the package defines consumes the whole of ``hw/`` (and ``tb/`` for simulation), as
  before. The file list is taken at both ends (the record's commit and HEAD), so a file a
  module now instantiates counts.
- **A projection** consumed records, not files: it is stale when a record it cites
  (``record:<id>``) is stale or retracted.
- **The package HDL its run used** (``source.package_sources``, written since
  2026-11-23: :mod:`agentsparse.results.pkgsrc`): stale when one of those files of the
  installed package now has another digest (comments and layout ignored for HDL) or is
  gone. A record without the list is compared on the study's files only.
- **The unit an engine in the loop ran**: a record of a model run with an engine in the
  loop (``params.engine``, ``tools.engine_backend``) is stale when an engine-run record of
  the same document (``tools.document_sha256``) ran another revision of the unit
  (``unit_matches_study`` false) or is stale itself.
- **A card run of another design** (``harness = foreign``, ``asp xclbin run``) consumed
  no study file: it is never stale (what ran is its xclbin's sha256 and its inputs'
  digests, in its ``tools``).

Changes that cannot change behaviour are ignored (:func:`change_kind` returns ``None``):
for HDL and C/C++ (``.sv .svh .v .vh .c .cc .cpp .cxx .h .hh .hpp``), the same token
stream once ``//`` and ``/* */`` comments are removed (strings kept; a comment that is a
synthesis or simulation directive, ``// synopsys translate_off``, ``/* synthesis
full_case */``, ``/* verilator public */``, is code); for Python, the same
AST once docstrings are removed and the module's leading import block is put in a
canonical order (an import *reordering*, as ruff/isort make); for ``.toml`` and ``.json``,
the same parsed value. Adding or removing an import is not ignored (an import runs code);
it is reported as "imports changed" so the reader can judge. A file that does not parse at
either commit, was added or deleted, or has any other suffix counts as changed.
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
import sys
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from agentsparse.bridge.docpaths import named_path
from agentsparse.harness.stall.step import DEFAULTS as STALL_DEFAULTS
from agentsparse.harness.stall.step import HARNESS as STALL_HARNESS

Row = dict[str, Any]

IMPL_TIERS = ("est_fpga", "est_hls", "synth_fpga", "route_fpga", "synth_asic", "route_asic")
FPGA_IMPL = ("est_fpga", "est_hls", "synth_fpga", "route_fpga")
ASIC_TIERS = ("synth_asic", "route_asic")
SIM_TIERS = ("sim_rtl", "sim_gate", "sim_c", "cosim")
# Rendered from the parameters (study.md): compared through the point, never as files.
GENERATED = ("hw/rtl/gen/params.svh", "hw/hls/gen/params.h")
CONFIG = "model/config.py"
SPEC = "spec.json"
SPEC_NUMERICS = ("format", "quant", "arithmetic")
HDL = (".sv", ".v")
HDL_HEADERS = (".svh", ".vh")
IMPL_EXTRA = (".xdc", ".sdc", ".tcl")  # constraint and script files under hw/

# The linear law (spec.json ``quant.law``, torch_model_injector.sharedspec.LAWS). The
# injector's default became ``vllm`` on 2026-11-24;
# a fixed-point spec without a law read by anything before then meant ``div``.
LAW_DEFAULT_SINCE = "2026-11-24T11:51:42-05:00"
DEFAULT_LAW = "vllm"  # sharedspec.DEFAULT_LAW (kept here: staleness needs no injector)
LEGACY_LAW = "div"  # sharedspec.LEGACY_LAW
LAW_INPUT = "quant.law"  # the input name of a law finding (Finding.real)
UNIT_INPUT = "the unit that ran"  # an engine run of another design (Finding.real)
_LAW_SINCE = datetime.fromisoformat(LAW_DEFAULT_SINCE)


def effective_law(spec: Any, *, made_before: bool) -> str | None:
    """The linear law a shared spec object means: its ``quant.law``; for a fixed-point spec
    (``quant`` with ``input`` and ``weight``) without one, :data:`LEGACY_LAW` when read by a
    record made before :data:`LAW_DEFAULT_SINCE` (``made_before``), else
    :data:`DEFAULT_LAW`. ``None`` when the spec is not fixed point (no law applies)."""
    quant = spec.get("quant") if isinstance(spec, dict) else None
    if not isinstance(quant, dict) or not {"input", "weight"} <= set(quant):
        return None
    if quant.get("law"):
        return str(quant["law"])
    return LEGACY_LAW if made_before else DEFAULT_LAW


def made_before_law_default(rec: Row) -> bool:
    """Whether ``rec`` was made before the injector's default law changed (its ``ts``); a
    timestamp that does not parse counts as after (the default then is today's)."""
    try:
        ts = datetime.fromisoformat(str(rec.get("ts") or ""))
        return ts.tzinfo is not None and ts < _LAW_SINCE
    except ValueError:
        return False


def _without_law(spec: Any) -> Any:
    """``spec`` with ``quant.law`` removed (to compare everything but the law)."""
    if not isinstance(spec, dict) or not isinstance(spec.get("quant"), dict):
        return spec
    return {**spec, "quant": {k: v for k, v in spec["quant"].items() if k != "law"}}


def _is_spec(obj: Any) -> bool:
    """A shared spec object (not a result document)."""
    return isinstance(obj, dict) and "quant" in obj and "format" in obj \
        and "injector" not in obj


def _old_law(ran: str, why: str, where: str, now: str) -> tuple[str, str]:
    return (LAW_INPUT, f"old law: ran under {ran!r} ({why}), {where} now means {now!r}")


# Files a golden-test run cites (flow/regress.py, bridge/agreement.py): a model record that
# cites one ran the golden tests.
GOLDEN_RUN_ARTIFACTS = ("golden.log", "agreement.log", "agreement.json")


def golden_test_run(r: Row) -> bool:
    """Whether a ``model`` record was made by running the study's golden tests (or the
    agreement check): it cites their log (:data:`GOLDEN_RUN_ARTIFACTS`)."""
    return any(PurePosixPath(str(a).split("::", 1)[0]).name in GOLDEN_RUN_ARTIFACTS
               for a in r.get("artifacts") or [])


def _harness_run(r: Row) -> bool:
    return r.get("link") == "behaviour" or r.get("tier") == "fpga"


# the stall check's records (harness.stall.step): a check of the design that reads its own
# study.toml section and no [harness] key
STALL = STALL_HARNESS


VECTOR_WRITER = "model/gen_vectors.py"


def c_testbench_run(r: Row) -> bool:
    """A record of a run on the hls flavor's C testbench and its vectors (``tb/hls/``,
    ``model/gen_vectors.py``): C simulation, co-simulation, the stall step (its words are
    the testbench's). A change to either stales it (2026-11-29, a review: a frame the
    vectors gained deadlocked the design while the earlier pass stayed fresh)."""
    return r.get("tier") in ("sim_c", "cosim") or r.get("harness") == STALL


def _in_harness(r: Row) -> bool:
    return r.get("harness", "none") not in ("none", STALL)


# study.toml keys a record consumes, by what the record is. A tool that starts reading
# another key adds it here (or to NOT_CONSUMED); tests check every documented key is in
# one of the two.
STUDY_KEYS: dict[tuple[str, str], Callable[[Row], bool]] = {
    ("target", "clk_mhz"): lambda r: r["tier"] in (*IMPL_TIERS, "sim_gate", "fpga"),
    ("target", "part"): lambda r: r["tier"] in (*FPGA_IMPL, "sim_gate", "fpga"),
    ("target", "asic"): lambda r: r["tier"] in ASIC_TIERS,
    ("harness", "name"): lambda r: _in_harness(r) or _harness_run(r),
    ("harness", "unit"): _harness_run,
    ("harness", "sources"): _harness_run,
    ("harness", "baseline"): lambda r: r["role"] == "baseline" and _in_harness(r),
    ("harness", "baseline_job"): lambda r: r["role"] == "baseline" and _in_harness(r),
    ("harness", "rsp_policy"): lambda r: r.get("link") == "behaviour"
    and r["tier"] == "sim_rtl",
    ("harness", "operator"): lambda r: r.get("harness") == "operator" and _harness_run(r),
    ("sim", "stream_waivers"): lambda r: r["tier"] == "sim_rtl" and r.get("link") == "function",
    # only by a baseline record run while [baseline] existed (Checker._study_changes)
    ("baseline", "params"): lambda r: r["role"] == "baseline",
    # asp prove's budget (verify.prove.BUDGET_KEYS): the clock and reset name what is
    # proven, the depths and the engine what a bounded or inductive verdict means, the
    # timeout whether it completed; compared as study.toml says at both ends
    **{("prove", k): (lambda r: r["tier"] == "formal")
       for k in ("clock", "reset", "depth", "cover_depth", "engine", "timeout")},
    # which golden-test skips are declared, not a gap (a golden-test run's verdict)
    ("golden", "expected_skips"): lambda r: golden_test_run(r),
    # the stall step's settings: what was driven and what a verdict means
    **{("stall", k): (lambda r: r.get("harness") == STALL)
       for k in ("stall", "seeds", "calls", "watchdog", "max_cycles", "gates", "frames",
                 "producers", "scalars", "streams", "spec", "cases")},
}
NOT_CONSUMED: dict[str, str] = {
    "study.name": "copied into the record",
    "study.visibility": "copied into the record",
    "study.flavor": "the record's files say what was built",
    "study.top": "the record names its unit",
    "study.units": "the record names its unit",
    "study.package": "the record carries the package version",
    "study.framework": "a pin; the record carries the framework version it ran on",
    "study.framework_pin": "how a record off the pin is taken; it carries "
                           "tools.framework_off_pin",
    "prove.jobs": "how many proofs run at once; not what is proven",
    "build.*": "where build outputs go; what is built does not depend on it",
    "gen.*": "a guard that refuses a build at a point; the headers are sources",
    "style.*": "lint only; no record",
    "seam.*": "the seam check writes no record",
    "cosim.*": "the co-simulation watchdog's limits: a run that finished is unchanged by "
               "them, and a run they ended states its limit (metrics.watchdog_s)",
    "dossier.*": "what the dossier shows; no record is made with it",
    "baseline.variant": "a label; the record carries its own",
    "baseline.match": "how the dossier pairs records; no record is made with it",
    "baseline.tolerance": "how the dossier pairs records; no record is made with it",
    "target.io_delay_ns": "default of asp synth --io-delay; the record states the delays "
                          "(params.io_delay_ns, tools.io_timing)",
    "negative_control.*": "how the records of a planted fault are read; no record is made "
                          "with it",
    "depends.*": "the pins the golden step checks; its record names them (tools.depends) "
                 "and the vendored copies are sources",
    "kernel.*": "a kernel study's layout file and units, read and reported (asp kernel, asp "
                "next); no record is made with it",
    "harness.cell": "default of --cell; the record names its cell",
    "harness.capture": "default of --capture; the record's workload names it",
    "harness.eval_*": "defaults of asp replay eval; the record's workload states them",
}
_DEFAULTS: dict[str, dict[str, Any]] = {
    "target": {"clk_mhz": 300, "part": "site", "asic": "asap7"},
    "harness": {"name": "none", "baseline": "none", "baseline_job": None, "unit": None,
                "sources": [], "rsp_policy": None, "operator": None},
    "baseline": {"params": None},
    "prove": {"clock": "clk", "reset": "rst_n", "depth": 20, "cover_depth": None,
              "engine": "pdr", "timeout": 300},  # verify.prove.Budget
    "golden": {"expected_skips": None},
    "stall": dict(STALL_DEFAULTS),  # harness.stall.step: a default written out is no change
}


C_LIKE = (".sv", ".svh", ".v", ".vh", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp")
_C_LEX = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.S)
_C_CHAR = re.compile(r"'(?:\\.|[^'\\\n])'")
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\w+|\S')


# A comment a tool reads: one that starts with a tool's directive word (``// synopsys
# translate_off``, ``/* synthesis full_case */``, ``/* verilator public */``, ``// pragma
# ...``) changes what the tool builds; prose that mentions synthesis and Verilator's lint
# waivers do not.
_DIRECTIVE = re.compile(r"(?i)^(?://|/\*)\s*(?:synopsys|synthesis|pragma|translate_(?:off|on)|"
                        r"cadence|ambit|verilator(?!\s+lint_))\b")


def c_tokens(text: str, suffix: str = ".sv", *, directives: bool = False) -> list[str]:
    """Tokens of HDL or C/C++ source with comments removed. Double-quoted strings are
    kept whole (a ``//`` inside one is not a comment); in C/C++ a character literal is
    too. Verilog's ``'`` (``8'hFF``, ``'0``) is an ordinary token. ``directives``: keep a
    comment that is a tool directive (:data:`_DIRECTIVE`) as one token, its words
    normalised (the staleness comparison; package digests, results.pkgsrc, keep the
    default)."""
    if suffix in (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp"):
        text = _C_CHAR.sub(lambda m: f'"{m.group(0)}"', text)

    def keep(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.startswith('"'):
            return s
        if directives and _DIRECTIVE.search(s):
            words = " ".join(s.strip("/*").replace("\\", " ").replace('"', " ").split())
            return f' "//{words}" '
        return " "

    return _TOKEN.findall(_C_LEX.sub(keep, text))


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value,
                                                                      ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]


def _canonical_imports(tree: ast.Module) -> None:
    """Sort the module's leading run of import statements (after the docstring)."""
    n = 0
    while n < len(tree.body) and isinstance(tree.body[n], ast.Import | ast.ImportFrom):
        n += 1
    tree.body[:n] = sorted(tree.body[:n], key=ast.dump)


def py_shape(text: str, *, imports: bool = True) -> str:
    """The AST of Python source without docstrings, comments or layout, with the leading
    import block in canonical order; ``imports=False`` drops every import statement."""
    tree = ast.parse(text)
    _strip_docstrings(tree)
    _canonical_imports(tree)
    if not imports:
        for node in ast.walk(tree):
            for name in ("body", "orelse", "finalbody"):
                stmts = getattr(node, name, None)
                if isinstance(stmts, list) and stmts and isinstance(stmts[0], ast.stmt):
                    kept = [s for s in stmts if not isinstance(s, ast.Import | ast.ImportFrom)]
                    setattr(node, name, kept or [ast.Pass()])
    return ast.dump(tree, include_attributes=False)


def _bound(node: ast.Import | ast.ImportFrom) -> list[tuple[str, str]]:
    """(module, bound name) of each alias of an import statement."""
    out = []
    for a in node.names:
        if isinstance(node, ast.Import):
            out.append((a.name, a.asname or a.name.split(".")[0]))
        else:
            mod = "." * node.level + (node.module or "")
            out.append((f"{mod}.{a.name}" if mod else a.name, a.asname or a.name))
    return out


def unused_imports_removed(old: str, new: str) -> list[str] | None:
    """The modules of the import statements ``new`` drops from ``old``, when that is the
    only import change and none of the names they bound is used in ``old`` (ruff F401
    fixes); ``None`` otherwise (an import added, or a removed name was used)."""
    def imports(tree: ast.AST) -> set[tuple[str, str]]:
        return {b for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)
                for b in _bound(n)}

    t_old, t_new = ast.parse(old), ast.parse(new)
    a, b = imports(t_old), imports(t_new)
    if b - a or not a - b:
        return None
    used = {n.id for n in ast.walk(t_old) if isinstance(n, ast.Name)}
    removed = a - b
    if any(name in used or name == "*" for _, name in removed):
        return None
    return sorted({m for m, _ in removed})


def change_kind(path: str, old: str | None, new: str | None,
                outside: Callable[[str], bool] | None = None) -> str | None:
    """``None`` when the change from ``old`` to ``new`` cannot change behaviour (module
    docstring), else a few words saying what changed. ``None`` text means the file is
    absent at that commit. ``outside(module)``: whether an imported module comes from
    outside the study; with it, removing an unused import of such a module is ignored
    too (without it, any import change is reported)."""
    if old is None or new is None:
        return "added" if old is None else "deleted"
    if old == new:
        return None
    suffix = Path(path).suffix.lower()
    try:
        if suffix in C_LIKE:
            same = c_tokens(old, suffix, directives=True) == \
                c_tokens(new, suffix, directives=True)
            return None if same else "code changed"
        if suffix == ".py":
            if py_shape(old) == py_shape(new):
                return None
            if py_shape(old, imports=False) == py_shape(new, imports=False):
                gone = unused_imports_removed(old, new) if outside is not None else None
                if gone and all(not m.startswith(".") and outside(m) for m in gone):
                    return None
                return "imports changed"
            return "code changed"
        if suffix == ".toml":
            return None if tomllib.loads(old) == tomllib.loads(new) else "values changed"
        if suffix == ".json":
            return None if json.loads(old) == json.loads(new) else "values changed"
    except (SyntaxError, ValueError, tomllib.TOMLDecodeError):
        return "changed (does not parse)"
    return "changed"


def _git(root: Path, *args: str) -> Any:
    """The finished ``git`` (an ``hwtools.launch.Run``: ``returncode`` None when it did
    not run)."""
    from agentsparse.hwtools import launch

    return launch.git(["-C", str(root), *args], timeout=20)


# ── source indexes at one revision ──────────────────────────────────────────────────────

_INCLUDE = re.compile(r'`include\s+"([^"]+)"')
_IDENT = re.compile(r"[A-Za-z_]\w*")
_DECL = ("module", "interface", "package", "macromodule")


@dataclass
class _Hdl:
    defines: set[str]
    names: set[str]  # every identifier: an instantiation is a name another file defines
    includes: list[str]


def _hdl_info(text: str, suffix: str) -> _Hdl:
    try:
        toks = c_tokens(text, suffix)
    except re.error:
        toks = text.split()
    defines = {toks[i + 1] for i, t in enumerate(toks[:-1]) if t in _DECL
               and _IDENT.fullmatch(toks[i + 1])}
    names = {t for t in toks if _IDENT.fullmatch(t)}
    stripped = _C_LEX.sub(lambda m: m.group(0) if m.group(0).startswith('"') else " ", text)
    return _Hdl(defines, names, [PurePosixPath(m).name for m in _INCLUDE.findall(stripped)])


def _py_imports(text: str, path: str) -> list[str]:
    """Dotted module names a Python file imports (relative imports made absolute against
    the file's directory, as a path-like dotted name)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    here = list(PurePosixPath(path).parent.parts)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = here[: len(here) - (node.level - 1)] if node.level > 1 else here
                base = ".".join([*up, *([base] if base else [])])
            out.append(base)
            out += [f"{base}.{a.name}" if base else a.name for a in node.names]
    return [n for n in out if n]


class _Tree:
    """The tracked files of one revision, with HDL and Python indexes (blob-cached)."""

    def __init__(self, files: dict[str, str], read: Callable[[str], str | None]) -> None:
        self.files = files  # path -> blob id
        self._read = read
        self._hdl: dict[str, _Hdl] = {}
        self._py: dict[str, list[str]] = {}
        self.defines: dict[str, list[str]] = {}
        for p in files:
            if p.endswith(HDL):
                for name in self.hdl(p).defines:
                    self.defines.setdefault(name, []).append(p)
        self.py_files = [p for p in files if p.endswith(".py")]
        self._py_index: dict[str, list[str]] = {}
        for p in self.py_files:
            stem = p[:-3]
            key = stem[: -len("/__init__")] if stem.endswith("/__init__") else stem
            parts = key.split("/")
            for i in range(len(parts)):
                self._py_index.setdefault(".".join(parts[i:]), []).append(p)

    def text(self, path: str) -> str | None:
        blob = self.files.get(path)
        return None if blob is None else self._read(blob)

    def hdl(self, path: str) -> _Hdl:
        if path not in self._hdl:
            self._hdl[path] = _hdl_info(self.text(path) or "", PurePosixPath(path).suffix)
        return self._hdl[path]

    def imports(self, path: str) -> list[str]:
        if path not in self._py:
            self._py[path] = _py_imports(self.text(path) or "", path)
        return self._py[path]

    def module_files(self, dotted: str) -> list[str]:
        """Study Python files a dotted import name can resolve to (``from a import b``
        may name module ``a.b`` or attribute ``b`` of ``a``): over-approximated by path
        suffix, which is the safe direction."""
        parts = dotted.split(".")
        for n in range(len(parts), 0, -1):
            hit = self._py_index.get(".".join(parts[:n]))
            if hit:
                return hit
        return []

    def under(self, prefix: str, suffixes: tuple[str, ...] | None = None) -> list[str]:
        pre = prefix.rstrip("/") + "/"
        return [p for p in self.files if p.startswith(pre)
                and (suffixes is None or p.endswith(suffixes))]


def _package_modules() -> set[str]:
    """Modules the package's own RTL defines (harness cores, library cells): a record of
    one of them consumes no study HDL."""
    here = Path(__file__).resolve().parent.parent / "harness"
    out: set[str] = set()
    for f in here.rglob("*.sv"):
        try:
            out |= _hdl_info(f.read_text(), ".sv").defines
        except OSError:
            continue
    return out


_PACKAGE_MODULES: set[str] | None = None


def package_modules() -> set[str]:
    global _PACKAGE_MODULES
    if _PACKAGE_MODULES is None:
        _PACKAGE_MODULES = _package_modules()
    return _PACKAGE_MODULES


# ── the checker ─────────────────────────────────────────────────────────────────────────


@dataclass
class Finding:
    """What changed among a record's inputs since its commit. ``unknown``: the commit is
    not in the history (nothing could be compared)."""

    real: list[tuple[str, str]] = field(default_factory=list)  # (input, what changed)
    cosmetic: list[str] = field(default_factory=list)  # changed in comments/layout only
    unknown: bool = False
    # (input, what changed) among the inputs a record only *may* have consumed: a model
    # record whose producer the record does not name shares the golden tests' imports
    # with every such record. Not stale on its own; the dossier says it in one line.
    shared: list[tuple[str, str]] = field(default_factory=list)

    @property
    def stale(self) -> bool:
        return bool(self.real)


# What made a stale record stale, as the brief's health line counts it.
CAUSE_SOURCE = "source"  # a source file of its design (HDL, model, testbench, sidecar)
CAUSE_SETTINGS = "settings"  # its parameters or settings (config.py, spec.json, study.toml)
CAUSE_RECORD = "record"  # a record it cites (a projection's input) is stale or retracted
CAUSE_LAW = "law"  # the linear law its data was quantized by is not the one its spec means
CAUSE_CHECKER = "checker"  # only a package property or checker file it bound changed
CHECKER_INPUT = "checker "  # the input name of such a file: "checker <path in the package>"
SUPERSEDED = "superseded by"  # the kind of a cited record superseded by a later revision
SETTINGS_FILES = (CONFIG, SPEC, "study.toml")


def cause(f: Finding) -> str | None:
    """Why a finding is stale: a source file of the design changed (:data:`CAUSE_SOURCE`)
    if any did, else its parameters or settings (:data:`CAUSE_SETTINGS`), else the linear
    law (:data:`CAUSE_LAW`, "old law"), else a record it cites (:data:`CAUSE_RECORD`),
    else only a package property or checker file it bound (:data:`CAUSE_CHECKER`: what it
    checked changed, not its design); ``None`` when it is not stale."""
    if not f.stale:
        return None
    inputs = [what for what, _ in f.real]
    if any(not w.startswith(("record ", CHECKER_INPUT))
           and w not in (*SETTINGS_FILES, LAW_INPUT) for w in inputs):
        return CAUSE_SOURCE
    if any(w in SETTINGS_FILES for w in inputs):
        return CAUSE_SETTINGS
    if LAW_INPUT in inputs:
        return CAUSE_LAW
    if any(w.startswith("record ") for w in inputs):
        return CAUSE_RECORD
    return CAUSE_CHECKER


def _artifact_path(tree: _Tree, root: Path, art: str) -> str | None:
    """A record artifact as a tracked path of ``tree`` (absolute paths of the study,
    or of a copy of it elsewhere, are matched by their longest tracked suffix)."""
    if art.startswith(("record:", "retracts:")):
        return None
    if art.startswith("~/"):  # a record's home-directory path (results.md, "Host paths")
        art = str(Path(art).expanduser())
    p = PurePosixPath(art.split("::", 1)[0])
    if not p.is_absolute():
        return str(p) if str(p) in tree.files else None
    try:
        rel = str(PurePosixPath(Path(art).resolve().relative_to(root.resolve())))
        if rel in tree.files:
            return rel
    except ValueError:
        pass
    parts = p.parts
    for i in range(1, len(parts)):
        cand = "/".join(parts[i:])
        if cand in tree.files:
            return cand
    return None


class Checker:
    """Stale-record checks for one study repository (cached per revision and record
    shape). ``rows``: every record of the study, so a projection's cited records and
    retractions can be looked up. ``retracted``: the ids a projection must not cite
    (``results.withdrawn``); ``superseded``: id -> the later design revision that
    superseded it (``results.superseded``), so a projection citing one is told "superseded
    by REV" rather than "retracted" (a caller that passes ``results.retractions``, which
    includes supersessions, gets "retracted" for both, as before)."""

    def __init__(self, root: Path, rows: list[Row] | None = None,
                 retracted: set[str] | None = None,
                 superseded: dict[str, str] | None = None, head: str = "HEAD") -> None:
        self.root = root
        # the revision records are judged at: HEAD, or (a kernel study reading a unit study
        # at its pin, kernel.units, 2026-11-27) a commit; then nothing on disk is read
        self.head = head
        self.by_id = {r["id"]: r for r in rows or []}
        self.retracted = set(retracted or ())
        self.superseded = dict(superseded or {})
        self._blobs: dict[str, str | None] = {}
        self._trees: dict[str, _Tree | None] = {}
        self._names: dict[str, list[str] | None] = {}
        self._kinds: dict[tuple[str, str], str | None] = {}
        self._consumed: dict[tuple, set[str]] = {}
        self._findings: dict[str, Finding] = {}
        self._jsons: dict[tuple[str, str], Any] = {}
        self._docs: dict[tuple[str, str], Any] = {}
        self._digests: dict[str, str | None] = {}  # package file -> its digest now
        self._checker_files: set[str] | None = None  # verify.prove.checker_sources()
        self._designs: dict[str, str | None] = {}  # revision -> Checker.design
        self._tomls: dict[str, Any] = {}  # revision -> its study.toml, parsed
        self._config_rests: dict[str, str | None] = {}  # revision -> _config_rest
        self._engine_runs: dict[str, list[Row]] | None = None  # document sha -> engine runs
        self._head_config: Any = None
        self._head_config_error: str | None = None
        self._loaded_config = False
        self._config_dir: Any = None  # tempfile.TemporaryDirectory of HEAD's model/
        self._batch: Any = None  # git cat-file --batch (hwtools.launch.git_batch)

    # .. git ..............................................................................

    def _read(self, blob: str) -> str | None:
        if blob in self._blobs:
            return self._blobs[blob]
        text: str | None = None
        try:
            if self._batch is None:
                from agentsparse.hwtools import launch

                self._batch = launch.git_batch(["-C", str(self.root), "cat-file", "--batch"],
                                               cwd=self.root)
                if self._batch is None:
                    raise OSError("git not found")
            assert self._batch.stdin is not None and self._batch.stdout is not None
            self._batch.stdin.write(blob.encode() + b"\n")
            self._batch.stdin.flush()
            head = self._batch.stdout.readline().split()
            if len(head) == 3:
                data = self._batch.stdout.read(int(head[2]))
                self._batch.stdout.read(1)
                text = data.decode("utf-8", errors="replace")
        except (OSError, ValueError):
            text = None
        self._blobs[blob] = text
        return text

    def close(self) -> None:
        if self._batch is not None:
            from agentsparse.hwtools import launch

            launch.finish(self._batch)
            self._batch = None
        if self._config_dir is not None:
            # what config.py imported from there is forgotten, so the next checker (another
            # HEAD, another study) imports its own copies
            tmp = self._config_dir.name
            for name, mod in list(sys.modules.items()):
                if str(getattr(mod, "__file__", None) or "").startswith(tmp):
                    del sys.modules[name]
            sys.path[:] = [p for p in sys.path if not str(p).startswith(tmp)]
            self._config_dir.cleanup()
            self._config_dir = None

    def __del__(self) -> None:
        self.close()

    def tree(self, rev: str) -> _Tree | None:
        if rev not in self._trees:
            out = _git(self.root, "ls-tree", "-r", rev)
            if out is None or out.returncode != 0:
                self._trees[rev] = None
            else:
                files = {}
                for line in out.stdout.splitlines():
                    meta, _, path = line.partition("\t")
                    bits = meta.split()
                    if len(bits) == 3 and bits[1] == "blob":
                        files[path] = bits[2]
                self._trees[rev] = _Tree(files, self._read)
        return self._trees[rev]

    def design(self, rev: str, model: bool = False) -> str | None:
        """The hardware design at ``rev``: a digest of the blob ids under ``hw/`` (property
        files ``hw/fv/`` and the generated parameter headers left out: a record's point
        gives its parameters), with ``model/`` too when ``model`` (a record of the golden
        model or an evaluation); ``None`` when ``rev`` cannot be read."""
        key = f"{rev}\0{model}"
        if key in self._designs:
            return self._designs[key]
        tree = self.tree(rev)
        out = None
        if tree is not None:
            import hashlib

            h = hashlib.sha256()
            dirs = ("hw/", "model/") if model else ("hw/",)
            for path in sorted(p for p in tree.files if p.startswith(dirs)
                               and not p.startswith("hw/fv/") and p not in GENERATED):
                h.update(f"{path}\0{tree.files[path]}\n".encode())
            out = h.hexdigest()[:12]
        self._designs[key] = out
        return out

    def _show(self, rev: str, path: str) -> str | None:
        t = self.tree(rev)
        return None if t is None else t.text(path)

    def changed_files(self, commit: str) -> list[str] | None:
        """Every tracked file that differs between ``commit`` and HEAD; ``None`` when the
        commit is not in the history."""
        if commit not in self._names:
            out = _git(self.root, "diff", "--name-only", "--no-renames", commit, self.head)
            self._names[commit] = (None if out is None or out.returncode != 0
                                   else out.stdout.split())
        return self._names[commit]

    def kind(self, commit: str, path: str) -> str | None:
        key = (commit, path)
        if key not in self._kinds:
            self._kinds[key] = change_kind(path, self._show(commit, path),
                                           self._show(self.head, path),
                                           lambda m: self._outside(commit, m))
        return self._kinds[key]

    def _outside(self, commit: str, module: str) -> bool:
        """An imported module that no study file provides, at either end."""
        trees = [t for t in (self.tree(commit), self.tree(self.head)) if t is not None]
        return all(not t.module_files(module) for t in trees)

    # .. what a record consumed ...........................................................

    def consumed(self, rec: Row, rev: str, *, artifacts: bool = True) -> set[str]:
        """The study files ``rec`` consumed, as they are listed at ``rev`` (module docs).
        ``artifacts``: include the tracked files the record cites (taken at the record's
        own commit only: a file it cites that did not exist then is one it wrote, such as
        an evaluation's result document committed afterwards)."""
        return self._inputs(rec, rev, artifacts=artifacts)[0]

    def shared(self, rec: Row, rev: str) -> set[str]:
        """The study files ``rec`` may have consumed but its record cannot tell: for a
        ``model`` record that names no producer (no golden-test log, no script, no twin or
        package module), the golden tests and what they import (:meth:`_files`)."""
        return self._inputs(rec, rev, artifacts=False)[1]

    def _inputs(self, rec: Row, rev: str, *, artifacts: bool = True
                ) -> tuple[set[str], set[str]]:
        tree = self.tree(rev)
        if tree is None:
            return set(), set()
        tools = rec.get("tools") or {}
        names = tuple(sorted({str(rec.get("unit") or ""), str(rec.get("variant") or "")}
                             - {""}))
        scripts = tuple(sorted({str(tools[k]).split("::", 1)[0] for k in ("model", "script")
                                if isinstance(tools.get(k), str)}))
        arts = tuple(sorted(str(a) for a in rec.get("artifacts") or [])) if artifacts else ()
        ran_tests = golden_test_run(rec)
        c_bench = c_testbench_run(rec)
        key = (rev, rec["tier"], rec["link"], names, scripts, arts, ran_tests, c_bench)
        if key not in self._consumed:
            self._consumed[key] = self._files(tree, rec["tier"], names, scripts, arts,
                                              ran_tests, c_bench)
        return self._consumed[key]

    def _files(self, tree: _Tree, tier: str, names: tuple[str, ...],
               scripts: tuple[str, ...], arts: tuple[str, ...], ran_tests: bool = True,
               c_bench: bool = False) -> tuple[set[str], set[str]]:
        """``(consumed, shared)``: the files the record consumed, and for a model record
        whose producer cannot be told (no golden-test log, script, twin or package
        module) the golden tests' files it may have, which are not counted as consumed."""
        impl = tier in IMPL_TIERS
        sim = tier in SIM_TIERS
        golden = tier == "model"
        evaluation = tier == "eval"
        other = not (impl or sim or golden or evaluation)  # card, harness runs, unknown
        package = set(names) & package_modules()
        out: set[str] = set()
        py_entries: list[str] = []
        shared_entries: list[str] = []
        twins: list[str] = []
        # hardware files: the modules the record names and what they instantiate; a cell's
        # sidecar (and, for tiers that run Python, its twin) whatever the tier
        roots = [p for n in names for p in tree.defines.get(n, [])]
        builds = impl or sim or other
        hdl: set[str] = set()
        if builds:
            hdl |= set(tree.under("hw/hls"))  # HLS: the whole kernel directory
            if roots:
                hdl |= self._hdl_closure(tree, roots)
            elif not package:
                hdl |= set(tree.under("hw", (*HDL, *HDL_HEADERS)))
            out |= hdl
            if impl:
                out |= set(tree.under("hw", IMPL_EXTRA))
        for p in sorted(hdl | set(roots)):
            side = str(PurePosixPath(p).with_suffix(".toml"))
            if p.endswith(HDL) and side in tree.files:
                out.add(side)
                twins += self._twin(tree, side)
        py_entries += twins
        # Python the record ran
        if sim or other:
            tb = [p for n in names for p in tree.under(f"tb/{n}", (".py",))]
            if not tb and not package:
                tb = tree.under("tb", (".py",))
            py_entries += tb
        if golden:
            # The golden tests were run by the records that cite their log (asp regress
            # --through golden, the agreement check); a record made by a harness (a twin
            # or a package module) or a named script did not run them. A model record
            # naming none of these may have run anything: the golden tests' files are
            # its *shared* inputs, reported once for all such records, not as stale.
            tests = [p for p in tree.under("model", (".py",))
                     if PurePosixPath(p).name.startswith("test_")
                     or PurePosixPath(p).name in ("check_agreement.py", "conftest.py")]
            known = bool(twins or package or [s for s in scripts if s in tree.files])
            if ran_tests:
                py_entries += tests
            elif not known:
                shared_entries += tests
            py_entries += [f"model/{n}.py" for n in names if f"model/{n}.py" in tree.files]
        if other:
            py_entries += tree.under("model", (".py",))
        if c_bench:  # the C testbench and the vector writer made what it ran on
            out |= set(tree.under("tb/hls"))
            py_entries += [p for p in (VECTOR_WRITER,) if p in tree.files]
        py_entries += [s for s in scripts if s in tree.files]
        for a in arts:
            p = _artifact_path(tree, self.root, a)
            if p is None or p == "results/records.jsonl":
                continue
            if p.endswith(".py"):
                py_entries.append(p)
            else:
                out.add(p)
        shared: set[str] = set()
        if not impl:
            out |= self._py_closure(tree, py_entries)
            shared = self._py_closure(tree, shared_entries) - out
        drop = set(GENERATED) | {CONFIG, SPEC, "study.toml"}
        return out - drop, shared - drop

    @staticmethod
    def _hdl_closure(tree: _Tree, roots: list[str]) -> set[str]:
        headers = {}
        for p in tree.files:
            if p.endswith((*HDL_HEADERS, ".h")) and p not in GENERATED:
                headers.setdefault(PurePosixPath(p).name, []).append(p)
        seen: set[str] = set()
        todo = list(roots)
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            seen.add(p)
            info = tree.hdl(p)
            for name in info.names - info.defines:
                todo += tree.defines.get(name, [])
            for inc in info.includes:
                todo += headers.get(inc, [])
        return seen

    @staticmethod
    def _twin(tree: _Tree, sidecar: str) -> list[str]:
        try:
            meta = tomllib.loads(tree.text(sidecar) or "")
        except tomllib.TOMLDecodeError:
            return []
        target = str(meta.get("twin") or "").rpartition(":")[0]
        if not target:
            return []
        if target.endswith(".py"):  # relative to the sidecar (``../../model/x.py``)
            p = posixpath.normpath(str(PurePosixPath(sidecar).parent / target))
            return [p] if p in tree.files else []
        return tree.module_files(target)

    @staticmethod
    def _py_closure(tree: _Tree, entries: list[str]) -> set[str]:
        seen: set[str] = set()
        todo = [p for p in entries if p in tree.files]
        # pytest loads every conftest.py above a test file
        for p in list(todo):
            parent = PurePosixPath(p).parent
            while str(parent) not in ("", "."):
                c = f"{parent}/conftest.py"
                if c in tree.files:
                    todo.append(c)
                parent = parent.parent
        while todo:
            p = todo.pop()
            if p in seen:
                continue
            seen.add(p)
            for name in tree.imports(p):
                todo += tree.module_files(name)
        return seen

    # .. what changed .....................................................................

    def check(self, rec: Row) -> Finding:
        """Which of ``rec``'s inputs changed since its commit (module docs)."""
        if rec["id"] in self._findings:
            return self._findings[rec["id"]]
        self._findings[rec["id"]] = Finding()  # a cycle of projections ends here
        commit = (rec.get("source") or {}).get("commit")
        f = Finding()
        if rec.get("harness") == "foreign":
            # a card run of another design (asp xclbin run): it consumed no study file;
            # what ran is its xclbin's sha256 and its inputs' digests, in its tools
            self._findings[rec["id"]] = f
            return f
        projection = rec.get("link") == "projection" or rec.get("tier") == "projection"
        # a record without a commit cannot be compared with anything: unknown, not fresh
        # (a projection consumed records, not files: its cited records are still checked)
        changed = self.changed_files(commit) if commit else ([] if projection else None)
        if changed is None:
            f.unknown = True
        elif projection:
            f = self._projection(rec)
        elif changed:
            f = self._sources(rec, commit, changed)
        if rec.get("link") != "projection" and rec.get("tier") != "projection":
            if commit and changed is not None:
                f.real += self._law_changes(rec, commit, changed)
            f.real += self._package_changes(rec)
        f.real += self._engine_in_the_loop(rec)
        ran = str((rec.get("tools") or {}).get("unit_matches_study", ""))
        if ran.startswith("false"):
            # an engine run of a unit (a bitstream, a clone) that is not this study's design
            # (bridge.engine_run.study_match): never fresh evidence for it
            f.real.append((UNIT_INPUT, "differs from this study's"
                           + (f" ({ran[len('false: '):]})" if ran.startswith("false: ")
                              else "")))
        self._findings[rec["id"]] = f
        return f

    def _engine_in_the_loop(self, rec: Row) -> list[tuple[str, str]]:
        """A record of a model run with an engine in the loop (``params.engine`` or
        ``tools.engine_backend``, not an engine-run block itself) computed with the unit
        the document's engine-run records name: when one of those ran another revision
        or one that cannot be told (``unit_matches_study`` false or unknown) or is stale,
        so is this record."""
        t = rec.get("tools") or {}
        sha = t.get("document_sha256")
        if not sha or t.get("engine_run") or not (
                t.get("engine_backend") or isinstance((rec.get("params") or {}).get("engine"),
                                                      dict)):
            return []
        if self._engine_runs is None:
            self._engine_runs = {}
            for r in self.by_id.values():
                rt = r.get("tools") or {}
                if rt.get("engine_run") and rt.get("document_sha256"):
                    self._engine_runs.setdefault(str(rt["document_sha256"]), []).append(r)
        for sib in self._engine_runs.get(str(sha), []):
            other = str((sib.get("tools") or {}).get("unit_matches_study", "")).startswith(
                ("false", "unknown"))
            if other or self.check(sib).stale:
                return [(UNIT_INPUT, f"the engine of its run ran another revision, or one "
                                     f"that cannot be told (engine run {sib['id']} of the "
                                     "same document)")]
        return []

    def _package_changes(self, rec: Row) -> list[tuple[str, str]]:
        """Package HDL the run used (``source.package_sources``) that differs now: a
        harness shell or library cell changed under the study (results.pkgsrc). Records
        written before 2026-11-23 carry no list and are compared on study files only."""
        from agentsparse.results import pkgsrc

        used = (rec.get("source") or {}).get("package_sources")
        if not isinstance(used, dict) or not used:
            return []
        if self._checker_files is None:
            from agentsparse.verify.prove import checker_sources

            self._checker_files = checker_sources()
        out = []
        for rel, old in sorted(used.items()):  # pkgsrc.changes, each file digested once
            if rel not in self._digests:
                self._digests[rel] = pkgsrc.digest(pkgsrc.PACKAGE_ROOT / rel)
            now = self._digests[rel]
            # a property or checker file: what the run checked changed, not what it ran
            name, what = ((f"{CHECKER_INPUT}{rel}", "property or checker file changed")
                          if rel in self._checker_files else
                          (f"package {rel}", "package source changed"))
            if now is None:
                out.append((name, "removed from the package"))
            elif now != old:
                out.append((name, what))
        return out

    def _projection(self, rec: Row) -> Finding:
        f = Finding()
        for art in rec.get("artifacts") or []:
            if not str(art).startswith("record:"):
                continue
            rid = str(art)[len("record:"):]
            if rid in self.retracted:
                f.real.append((f"record {rid}", "retracted"))
                continue
            if rid in self.superseded:
                f.real.append((f"record {rid}", f"{SUPERSEDED} {self.superseded[rid]}"))
                continue
            up = self.by_id.get(rid)
            if up is None:
                continue
            sub = self.check(up)
            if sub.stale:
                what, kind = sub.real[0]
                f.real.append((f"record {rid}", f"stale ({what}: {kind})"))
        return f

    def _sources(self, rec: Row, commit: str, changed: list[str]) -> Finding:
        f = Finding()
        files = self.consumed(rec, commit) | self.consumed(rec, self.head, artifacts=False)
        maybe = (self.shared(rec, commit) | self.shared(rec, self.head)) - files
        for path in changed:
            if path not in files and path not in maybe:
                continue
            k = self.kind(commit, path)
            if k is not None and path.endswith(".json") and self._law_only(commit, path):
                k = None  # a cited spec file: only how its law is written (_law_changes)
            if k is None:
                f.cosmetic.append(path)
            else:
                (f.real if path in files else f.shared).append((path, k))
        if CONFIG in changed or SPEC in changed:
            f.real += self._point_changes(rec)
        if CONFIG in changed and self._imports_config(commit, files):
            f.real += self._config_code_changes(commit)
        if SPEC in changed and self._reads_spec(rec):
            f.real += self._spec_changes(rec, commit)
        if "study.toml" in changed:
            f.real += self._study_changes(rec, commit)
        return f

    def _imports_config(self, commit: str, files: set[str]) -> bool:
        """Whether a Python file ``files`` holds imports ``model/config.py`` (at the
        record's commit or at HEAD): its constants and helpers are then code it ran."""
        for rev in (commit, self.head):
            tree = self.tree(rev)
            if tree is None:
                continue
            for p in files:
                if p.endswith(".py") and p in tree.files and any(
                        CONFIG in tree.module_files(name) for name in tree.imports(p)):
                    return True
        return False

    def _config_code_changes(self, commit: str) -> list[tuple[str, str]]:
        """``model/config.py`` outside ``PARAMS`` and ``derive`` (which
        :meth:`_point_changes` compares at the record's point): a constant or a helper
        the study's Python imports changed."""
        for rev in (commit, self.head):  # parsed once per revision
            if rev not in self._config_rests:
                self._config_rests[rev] = _config_rest(self._show(rev, CONFIG))
        if self._config_rests[commit] == self._config_rests[self.head]:
            return []
        return [(CONFIG, "code outside PARAMS and derive changed")]

    # .. the linear law ...................................................................

    def _law_only(self, commit: str, path: str) -> bool:
        """Whether ``path`` is a spec file both ends of which are equal but for
        ``quant.law`` (whether the law differs in effect is :meth:`_law_changes`' call)."""
        old, new = self._json(commit, path), self._json(self.head, path)
        return _is_spec(old) and _is_spec(new) and _without_law(old) == _without_law(new)

    def _doc(self, rec: Row, art: str, commit: str) -> dict[str, Any] | None:
        """The ``injector.shared_spec`` of a cited injector result document (fixed point
        only): the tracked file at HEAD, else at the record's commit, else on disk."""
        key = (str(art), commit)
        if key in self._docs:
            return self._docs[key]
        out = None
        where: str | None = None
        if str(art).endswith(".json"):
            obj = None
            for rev in (self.head, commit):
                tree = self.tree(rev)
                p = None if tree is None else _artifact_path(tree, self.root, str(art))
                if p is not None:
                    obj = self._json(rev, p)
                    where = p  # the document's tracked path: its names are read from it
                    break
            else:
                if self.head != "HEAD":  # judged at a commit: git objects only
                    self._docs[key] = None
                    return None
                from agentsparse.results.records import local_path

                # a record's neutral path (~/..., build/..., <user>) read where it is
                disk = local_path(str(art), self.root)
                where = str(disk.resolve())
                try:
                    if disk.is_file() and \
                            disk.stat().st_size < 64 * 2**20:
                        obj = json.loads(disk.read_text())
                except (OSError, ValueError):
                    obj = None
            inj = obj.get("injector") if isinstance(obj, dict) else None
            shared = inj.get("shared_spec") if isinstance(inj, dict) else None
            if isinstance(shared, dict) and shared.get("fixed_point") is not False and \
                    effective_law(shared.get("content"), made_before=True) is not None:
                # the spec it names, as a path git or the disk knows (bridge.docpaths:
                # relative to the document since 2026-12-02, none in an imported copy)
                out = {**shared, "path": named_path(where or str(art), shared.get("path"))}
        self._docs[key] = out
        return out

    def _law_changes(self, rec: Row, commit: str, changed: list[str]) -> list[tuple[str, str]]:
        """The linear law ``rec``'s data was quantized by against the law its spec means
        now (module docs): spec.json for a record that ran on data (when its text did not
        change: :meth:`_spec_changes` covers a changed one), and the spec of an injector
        run or of a cited spec file. At most one finding."""
        if SPEC not in changed and self._reads_spec(rec):
            out = self._spec_changes(rec, commit)
            if out:
                return out
        head = self.tree(self.head)
        if head is None:
            return []
        before = made_before_law_default(rec)
        arts = [str(a) for a in rec.get("artifacts") or []
                if not str(a).startswith(("record:", "retracts:"))]
        cited = [p for p in (_artifact_path(head, self.root, a) for a in arts)
                 if p is not None and p != SPEC and p.endswith(".json")
                 and _is_spec(self._json(self.head, p))]
        documents = False
        for a in arts:  # every cited result document: one that ran an old law is enough
            shared = self._doc(rec, a, commit)
            if shared is None:
                continue
            documents = True
            ran = str(shared.get("law") or LEGACY_LAW)
            p = _artifact_path(head, self.root, str(shared.get("path") or ""))
            p = p if p is not None and _is_spec(self._json(self.head, p)) else \
                (cited[0] if cited else None)
            now = effective_law(self._json(self.head, p) if p else shared.get("content"),
                                made_before=False)
            if now is not None and now != ran:
                where = f"its spec {p}" if p else "the spec in its result document"
                return [_old_law(ran, "its result document", where, now)]
        if documents:
            return []  # the documents say which law ran: the cited specs' dates do not
        for p in cited:
            then = self._json(commit, p)
            ran = effective_law(then if then is not None else self._json(self.head, p),
                                made_before=before)
            now = effective_law(self._json(self.head, p), made_before=False)
            if ran is not None and now is not None and ran != now:
                return [_old_law(ran, self._why(then, before), f"its spec {p}", now)]
        return []

    @staticmethod
    def _why(then: Any, before: bool) -> str:
        quant = then.get("quant") if isinstance(then, dict) else None
        if isinstance(quant, dict) and quant.get("law"):
            return "the law its spec named at its commit"
        return ("made before 2026-11-24 from a spec without a law" if before
                else "a spec without a law, after 2026-11-24")

    def _reads_spec(self, rec: Row) -> bool:
        if rec["tier"] in (*IMPL_TIERS, "projection"):
            return False
        if rec["tier"] == "eval":
            tree = self.tree(self.head)
            return tree is not None and any(
                _artifact_path(tree, self.root, str(a)) == SPEC
                for a in rec.get("artifacts") or [])
        return True

    def _spec_changes(self, rec: Row, commit: str) -> list[tuple[str, str]]:
        """spec.json's numerics at ``rec``'s commit against HEAD, the linear law compared
        as each end means it (module docs): a law-only difference is one
        :data:`LAW_INPUT` finding ("old law"), any other numerics change a spec.json
        one."""
        old, new = self._json(commit, SPEC), self._json(self.head, SPEC)
        diff = [k for k in SPEC_NUMERICS
                if _without_law(old or {}).get(k) != _without_law(new or {}).get(k)]
        if diff:
            return [(SPEC, f"{', '.join(diff)} changed")]
        before = made_before_law_default(rec)
        ran = effective_law(old, made_before=before)
        now = effective_law(new, made_before=False)
        if ran == now:
            return []
        return [_old_law(str(ran), self._why(old, before), SPEC, str(now))]

    def _json(self, rev: str, path: str) -> dict[str, Any] | None:
        key = (rev, path)
        if key in self._jsons:
            return self._jsons[key]
        text = self._show(rev, path)
        try:
            out = json.loads(text) if text is not None else None
        except ValueError:
            out = {"<unparsed>": text}
        out = out if isinstance(out, dict) else None
        self._jsons[key] = out
        return out

    def _toml(self, rev: str) -> dict[str, Any] | None:
        if rev not in self._tomls:  # read once per revision (every record asks)
            text = self._show(rev, "study.toml")
            try:
                self._tomls[rev] = tomllib.loads(text) if text is not None else None
            except tomllib.TOMLDecodeError:
                self._tomls[rev] = None
        return self._tomls[rev]

    def _study_changes(self, rec: Row, commit: str) -> list[tuple[str, str]]:
        old, new = self._toml(commit), self._toml(self.head)
        if old is None or new is None:
            return [("study.toml", "changed (does not parse)")]
        out = []
        for (sec, key), reads in STUDY_KEYS.items():
            if not reads(rec):
                continue
            default = _DEFAULTS.get(sec, {}).get(key)
            a = (old.get(sec) or {}).get(key, default)
            b = (new.get(sec) or {}).get(key, default)
            if (sec, key) == ("baseline", "params") and a is None:
                continue  # run before [baseline] existed: it did not consume it
            if (sec, key) == ("harness", "operator"):
                unit = str(rec.get("unit") or "")
                ua = (a or {}).get(unit) if isinstance(a, dict) else None
                ub = (b or {}).get(unit) if isinstance(b, dict) else None
                if ua != ub:
                    out.append(("study.toml",
                                f"[harness.operator.{unit}] {_short(ua)} -> {_short(ub)}"))
                continue
            if a != b:
                out.append(("study.toml", f"[{sec}] {key} {_short(a)} -> {_short(b)}"))
        return out

    # .. the point's parameters ...........................................................

    def _config(self) -> Any:
        """HEAD's ``model/config.py`` (with HEAD's spec.json beside it), imported once."""
        if self._loaded_config:
            return self._head_config
        self._loaded_config = True
        text = self._show(self.head, CONFIG)
        if text is None:
            return None
        from agentsparse.flow import params as flow_params

        # kept until close(): derive() may import a sibling module of model/ when called
        self._config_dir = tempfile.TemporaryDirectory(prefix="asp-stale-")
        tmp = self._config_dir.name
        (Path(tmp) / "model").mkdir()
        head = self.tree(self.head)
        # the model files of HEAD beside it (a study's derive may import a sibling module of model/)
        for rel in (head.under("model", (".py", ".json", ".toml")) if head else []):
            body = head.text(rel) if head else None
            if body is not None and rel != CONFIG:
                (Path(tmp) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / rel).write_text(body)
        (Path(tmp) / CONFIG).write_text(text)
        spec = self._show(self.head, SPEC)
        if spec is not None:
            (Path(tmp) / SPEC).write_text(spec)
        try:
            self._head_config = flow_params.load_config(tmp)
        except Exception as exc:  # noqa: BLE001 - study code: any failure is reported
            self._head_config_error = f"{type(exc).__name__}: {exc}"
        return self._head_config

    def _point_changes(self, rec: Row) -> list[tuple[str, str]]:
        params = rec.get("params") or {}
        if not params:
            return []
        module = self._config()
        if module is None:
            if self._head_config_error is None:
                return []  # no config.py at HEAD: nothing defines the parameters
            return [(CONFIG, f"cannot be evaluated at HEAD ({self._head_config_error})")]
        from agentsparse.flow import params as flow_params

        base = dict(module.PARAMS)
        derive = getattr(module, "derive", None)
        try:
            derived = set(derive(dict(base))) if derive else set()
            over = {k: v for k, v in params.items() if k in base and k not in derived}
            now = flow_params.resolve(base, [("record", over)], derive)
        except Exception as exc:  # noqa: BLE001 - study code
            return [(CONFIG, f"cannot be evaluated at this point ({type(exc).__name__}: "
                             f"{exc})")]
        diff = [k for k in params if k in now and now[k] != params[k]]
        if not diff:
            return []
        k = diff[0]
        more = f" (+{len(diff) - 1} more)" if len(diff) > 1 else ""
        return [(CONFIG, f"at this point {k} is now {_short(now[k])}, was "
                         f"{_short(params[k])}{more}")]


def _config_rest(text: str | None) -> str | None:
    """``model/config.py`` without its ``PARAMS`` (and ``TB_ONLY``) assignment, its
    ``derive`` function and docstrings, as a comparable shape (the text itself when it
    does not parse)."""
    if text is None:
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    _strip_docstrings(tree)

    def kept(node: ast.stmt) -> bool:
        if isinstance(node, ast.FunctionDef) and node.name == "derive":
            return False
        targets = (node.targets if isinstance(node, ast.Assign) else
                   [node.target] if isinstance(node, ast.AnnAssign) else [])
        return not any(isinstance(t, ast.Name) and t.id in ("PARAMS", "TB_ONLY")
                       for t in targets)

    tree.body = [n for n in tree.body if kept(n)]
    _canonical_imports(tree)
    return ast.dump(tree)


def _short(v: Any) -> str:
    text = json.dumps(v, sort_keys=True) if not isinstance(v, str) else repr(v)
    return text if len(text) <= 60 else text[:57] + "..."


#: the revision :func:`revisions` gives a record that still describes HEAD
CURRENT = "current"


def revisions(check: Checker) -> Callable[[Row], str]:
    """Which design revision a record measured, for pairing two of them
    (``results.query.fidelity``): :data:`CURRENT` when nothing it consumed changed since
    its commit (:meth:`Checker.check`), or when what changed is only study files outside
    the design and the design at its commit is HEAD's; else the design at its commit
    (:meth:`Checker.design`: the blobs of ``hw/`` by path, property files and generated
    headers left out, and of ``model/`` for a model, evaluation or projection record), so
    two records of one old design pair whatever commits they came from. A stale input
    that is not a study file (package HDL, a study.toml key, spec.json or config.py, the
    law, a cited record, the unit that ran; not a package property or checker file,
    :data:`CHECKER_INPUT`, which changes what a run checked, not its design) is part of
    the key: such a record pairs only
    with records stale in the same way. A changed testbench or golden model of a hardware
    record is not its design (each tier consumes its own set of those). A record whose
    commit cannot be read, an engine run of another (or an untold) unit and a card run
    whose identity is unverified pair with nothing (a key of their own)."""
    seen: dict[str, str] = {}

    def rev(r: Row) -> str:
        if r["id"] not in seen:
            seen[r["id"]] = _revision(check, r)
        return seen[r["id"]]

    return rev


def _revision(check: Checker, r: Row) -> str:
    import hashlib

    t = r.get("tools") or {}
    if str(t.get("unit_matches_study", "")).startswith(("false", "unknown")) or \
            t.get("identity_unverified") or str(t.get("identity_verified")) == "false":
        # an engine run of another unit, a card run not known to have run the bitstream
        # it names: no revision of this design pairs with it
        return f"unit of {r['id']}"
    f = check.check(r)
    if not (f.stale or f.unknown):
        return CURRENT
    commit = (r.get("source") or {}).get("commit")
    model = r.get("tier") in ("model", "eval", "projection")
    design = check.design(commit, model) if commit and not f.unknown else None
    if design is None:
        return f"commit ? of {r['id']}"  # nothing to compare: alone
    # what else it ran on that changed: package HDL, settings, the law, a cited record,
    # another unit (a study file outside the digest, a testbench or the golden model of a
    # hardware record, is not the design: each tier consumes its own set of them)
    # (a package property or checker file is not the design either: CHECKER_INPUT)
    other = sorted(f"{w}: {k}" for w, k in f.real
                   if w.startswith(("package ", "record "))
                   or w in (*SETTINGS_FILES, LAW_INPUT, UNIT_INPUT))
    if not other:
        # stale only by study files outside the design: the design at its commit is
        # HEAD's when the digests agree
        return CURRENT if design == check.design("HEAD", model) else f"design {design}"
    return (f"design {design} + "
            + hashlib.sha256("\n".join(other).encode()).hexdigest()[:10])


