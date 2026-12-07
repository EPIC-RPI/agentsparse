"""Verilator's own tree of a SystemVerilog file, for the style rules (S1, S3-S7, S9, S10)
and S13. One Verilator run per file serves both.

The style rules need the design as written: the statements of a process, the branches of
an ``if``, a ``for`` loop and its variable, the literal ``'0`` of a reset. Verilator's
``--json-only`` tree is taken after parameters, widths and constant folding: there an
``if (!rst_n) x_q <= '0; else x_q <= x_d;`` has become ``x_q <= rst_n ? x_d : 0`` and every
generate loop is unrolled, so the shape rules cannot read it. The same run with
``--dump-tree-json`` also writes the tree after each stage; the one after linking
(``linkinc``: names resolved, every reference pointing at its declaration, nothing folded
or unrolled) is the design as written. S13 reads the final, width-resolved tree.

Pitfall encoded here: Verilator rejects a module whose port is an interface as the top of
``--json-only`` ("Unsupported: Interfaced port on top level module") before it writes any
tree, while ``--lint-only`` accepts it. Such a file is run again with ``--lint-only
--dump-tree-json`` for the link-stage tree (S13 then has no final tree for it).

Pitfall encoded here: a module Verilator cannot find (a vendor primitive with no model, a
module from a directory not on the search path) is an error (MODMISSING) and no final tree
is written, but the link-stage tree is: the instance is there with a ``NOTFOUNDMODULE``,
so S9 still names the primitive. The error itself is S11's finding.

``SYNTHESIS`` is defined, as the lexer does (svlex.py), so both see the synthesizable
branch of an ``ifdef``.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch

Node = dict[str, Any]
LINK_STAGE = "linkinc"
_TOP_MISSING = re.compile(r"--top-module .* was not found|Specified --top-module")
_DUMP = re.compile(r"_(\d+)_([A-Za-z0-9_-]+)\.tree\.json$")  # after V<top>
SIGNAL_TYPES = {"PORT", "VAR", "WIRE", "TRIWIRE", "WREAL", "SUPPLY0", "SUPPLY1", "TRI0",
                "TRI1"}
CONST_TYPES = {"GPARAM", "LPARAM", "GENVAR"}
CONTAINERS = ("GENBLOCK", "GENFOR", "GENIF", "GENCASE", "GENCASEITEM", "BEGIN")


@dataclass
class Tree:
    """What one Verilator run gave for a file: the link-stage tree (style rules), the
    final tree with its meta (S13), and the first error when Verilator rejected the file
    (with a link-stage tree, the error is S11's finding; without one, the rules are a gap)."""

    link: Node | None = None
    final: Node | None = None
    meta: dict[str, Any] | None = None
    error: str | None = None
    errors: list[str] = field(default_factory=list)  # every %Error line (at most 50)


def _dumps(tmp: Path, stem: str) -> dict[str, Path]:
    """stage name -> dump file, in stage order."""
    found = []
    for p in tmp.glob(f"V{stem}_*.tree.json"):
        m = _DUMP.match(p.name[len(f"V{stem}"):])  # the stem may end in _<digits> itself
        if m:
            found.append((int(m.group(1)), m.group(2), p))
    return {name: p for _, name, p in sorted(found)}


def _prefix(tmp: Path) -> str:
    """The top Verilator chose, from the name of its meta file (``V<top>.tree.meta.json``)."""
    metas = sorted(tmp.glob("V*.tree.meta.json"))
    if metas:
        return metas[0].name[1:-len(".tree.meta.json")]
    dumps = sorted(tmp.glob("V*_*.tree.json"))
    m = re.match(r"V(.*)_\d+_", dumps[0].name) if dumps else None
    return m.group(1) if m else ""


def _link_dump(stages: dict[str, Path]) -> Path | None:
    """The tree after linking: ``linkinc``, or (another Verilator version) the last stage
    before ``param``."""
    if LINK_STAGE in stages:
        return stages[LINK_STAGE]
    names = list(stages)
    if "param" in names and names.index("param") > 0:
        return stages[names[names.index("param") - 1]]
    return None


def run(file: Path, incdirs: list[Path], libdirs: list[Path], exe: str,
        packages: list[Path] | None = None) -> Tree:
    """Verilator's trees of ``file`` (as the top) with its search directories.
    ``packages``: the package files to give ahead of it, in order (lint/pkgs.py; default:
    the vendored packages it needs)."""
    file = Path(file).resolve()
    from agentsparse.harness import lib

    # packages first: -y finds modules by file name, never a package in order (pkgs.py)
    pkgs = [str(p) for p in (lib.packages_for([file]) if packages is None else packages)]
    flags = ["-DSYNTHESIS", "-Wno-fatal", "-Wno-lint", "-Wno-style",
             *[f"-I{Path(d).resolve()}" for d in incdirs],
             *[a for d in libdirs for a in ("-y", str(Path(d).resolve()))], *pkgs, str(file)]
    out = Tree()
    top = ["--top-module", file.stem]
    for mode in ("--json-only", "--lint-only"):
        with tempfile.TemporaryDirectory() as tmpd:
            tmp = Path(tmpd)
            p = launch.verilator([mode, "--dump-tree-json", "--Mdir", tmpd, *top, *flags],
                                 exe=exe, timeout=120, cwd=file.parent)
            if p.ran and top and _TOP_MISSING.search(p.stdout + p.stderr):
                # the module is not named after the file (S1): let Verilator choose the top
                top = []
                p = launch.verilator([mode, "--dump-tree-json", "--Mdir", tmpd, *flags],
                                     exe=exe, timeout=120, cwd=file.parent)
            if not p.ran:
                out.error = f"verilator did not run: {p.why()}"
                return out
            text = p.stdout + p.stderr
            if p.returncode != 0:
                out.errors = [ln for ln in text.splitlines() if ln.startswith("%Error")][:50]
                out.error = next(iter(out.errors),
                                 f"verilator exited {p.returncode} without a diagnostic")
            stem = file.stem if top else _prefix(tmp)
            link = _link_dump(_dumps(tmp, stem))
            final, meta = tmp / f"V{stem}.tree.json", tmp / f"V{stem}.tree.meta.json"
            if mode == "--json-only" and p.returncode == 0 and final.is_file():
                out.final = json.loads(final.read_text())
            if meta.is_file():
                out.meta = json.loads(meta.read_text())
            if link is not None:
                out.link = json.loads(link.read_text())
                return out
    out.error = out.error or "no tree after linking among Verilator's dumps"
    return out


# -- reading the tree --------------------------------------------------------------------------


_MISSING = re.compile(r"Cannot find file containing module: '([^']+)'")
_TRAILER = re.compile(r"^%Error: Exiting due to \d+ error")
# Modules a vendor's tools provide outside the design's files: Xilinx IP cores (a
# version in the name, floating_point_v7_1_16, fifo_generator_v13_2_9), XPM macros,
# UNISIM primitives, Vitis HLS's wrappers of such IP (<top>_<op>_..._ip), Intel IP
VENDOR_IP = re.compile(
    r"^(?:\w+_v\d+_\d+(?:_\d+)?(?:_\w+)?|xpm_\w+|\w+_ip|altera_\w+|altsyncram|alt\w+_mf|"
    r"lpm_\w+|[sd]cfifo|"
    r"(?:FD[CPRS]E?|LUT[1-6](?:_2)?|SRL(?:16E|C32E)|CARRY[48]|MUXF[789]|DSP48E[12]|"
    r"RAMB(?:18|36)E[12]|URAM288(?:_BASE)?|RAM(?:32|64|128|256)[XM]\w*|BUFG\w*|IBUF\w*|"
    r"OBUF\w*|IOBUF\w*))$")


def missing_modules(errors: list[str]) -> tuple[list[str], list[str]]:
    """(modules Verilator could not find, the other errors) of one run's ``%Error``
    lines (the "Exiting due to" trailer is neither)."""
    missing, other = [], []
    for ln in errors:
        m = _MISSING.search(ln)
        if m:
            if m.group(1) not in missing:
                missing.append(m.group(1))
        elif not _TRAILER.match(ln):
            other.append(ln)
    return missing, other


def kids(n: Node | None, key: str) -> list[Node]:
    v = n.get(key) if n else None
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def kid(n: Node | None, key: str) -> Node | None:
    k = kids(n, key)
    return k[0] if k else None


def walk(n: Any, stop: tuple[str, ...] = ()) -> Iterator[Node]:
    """Every node under ``n`` (pre-order), not entering nodes whose type is in ``stop``
    (the stopping node itself is yielded)."""
    if isinstance(n, dict):
        yield n
        if n.get("type") in stop:
            return
        for v in n.values():
            if isinstance(v, (list, dict)):
                yield from walk(v, stop)
    elif isinstance(n, list):
        for x in n:
            yield from walk(x, stop)


def _loc(n: Node | None) -> tuple[str, int, int, int, int] | None:
    """(file letter, first line, first column, last line, last column)."""
    try:
        letter, rest = str(n.get("loc", "")).split(",", 1) if n else ("", "")
        a, b = rest.split(",")
        l1, c1 = (int(x) for x in a.split(":"))
        l2, c2 = (int(x) for x in b.split(":"))
    except ValueError:
        return None
    return letter, l1, c1, l2, c2


def line(n: Node | None) -> int:
    loc = _loc(n)
    return loc[1] if loc else 0


def extent(n: Node) -> tuple[int, int, int, int] | None:
    """(first line, first column, last line, last column) over ``n`` and every node under
    it: the source an expression was written as (a node's own location is its operator)."""
    locs = [x for x in (_loc(m) for m in walk(n)) if x and x[1] > 0]
    if not locs:
        return None
    first = min((x[1], x[2]) for x in locs)
    last = max((x[3], x[4]) for x in locs)
    return first[0], first[1], last[0], last[1]


@dataclass
class Var:
    name: str
    line: int
    kind: str  # varType: PORT, VAR, WIRE, GPARAM, LPARAM, GENVAR, ...
    direction: str  # INPUT, OUTPUT, INOUT, NONE
    node: Node
    loop_index: bool = False


@dataclass
class Cell:
    name: str
    line: int
    module: str  # the instantiated module, found or not


@dataclass
class Module:
    """One module defined in the file, from the link-stage tree."""

    name: str
    line: int
    node: Node
    tree: TreeIndex
    dead: bool = False  # not instantiated under the top (a second module in the file)
    vars: list[Var] = field(default_factory=list)  # module level, generate blocks included
    processes: list[Node] = field(default_factory=list)  # ALWAYS (cont_assign too), INITIAL, FINAL
    cells: list[Cell] = field(default_factory=list)

    @property
    def ports(self) -> list[Var]:
        return [v for v in self.vars if v.kind == "PORT"]

    @property
    def signals(self) -> set[str]:
        return {v.name for v in self.vars if v.kind in SIGNAL_TYPES}

    @property
    def constants(self) -> set[str]:
        return {v.name for v in self.vars if v.kind in CONST_TYPES}

    def always(self, *keywords: str) -> list[Node]:
        return [p for p in self.processes if p.get("type") == "ALWAYS"
                and p.get("keyword") in keywords]


class TreeIndex:
    """Addresses of a tree, to follow ``varp``, ``modp`` and ``typedefp`` links."""

    def __init__(self, root: Node):
        self.root = root
        self.by_addr: dict[str, Node] = {}
        for n in walk(root):
            a = n.get("addr")
            if isinstance(a, str):
                self.by_addr.setdefault(a, n)

    def get(self, ref: Any) -> Node | None:
        return self.by_addr.get(ref) if isinstance(ref, str) else None

    def var_of(self, ref: Node) -> Node | None:
        return self.get(ref.get("varp"))

    def is_enum(self, var: Node) -> bool:
        """The variable's type is an enum (directly, or a typedef of one)."""
        dt = kid(var, "childDTypep")
        for _ in range(8):
            if dt is None:
                return False
            if dt.get("type") == "ENUMDTYPE":
                return True
            if dt.get("type") == "REFDTYPE":
                td = self.get(dt.get("typedefp")) or self.get(dt.get("refDTypep"))
                dt = kid(td, "childDTypep") if td and td.get("type") == "TYPEDEF" else td
            else:
                return False
        return False


def modules(tree: Node, file: Path, meta: dict[str, Any] | None = None) -> list[Module]:
    """The modules defined in ``file``, in source order."""
    idx = TreeIndex(tree)
    mods = kids(tree, "modulesp")
    want = str(Path(file).resolve())
    letter = None
    for k, f in (meta or {}).get("files", {}).items():
        if (f.get("realpath") or f.get("filename")) == want:
            letter = k
    if letter is None:  # no meta: the file of the top module (Verilator runs it as the top)
        top = next((m for m in mods if m.get("name") == Path(file).stem
                    and m.get("type") == "MODULE"), None)
        letter = (_loc(top) or ("",))[0] if top else None
    out = []
    for m in mods:
        loc = _loc(m)
        if m.get("type") != "MODULE" or not loc or loc[0] != letter:
            continue
        mod = Module(m.get("origName") or m.get("name", ""), loc[1], m, idx,
                     dead=bool(m.get("dead")))
        _collect(mod, kids(m, "stmtsp"))
        out.append(mod)
    return sorted(out, key=lambda m: m.line)


def _collect(mod: Module, items: list[Node]) -> None:
    for n in items:
        typ = n.get("type")
        if typ == "VAR":
            mod.vars.append(Var(n.get("origName") or n.get("name", ""), line(n),
                                n.get("varType", ""), n.get("direction", "NONE"), n,
                                bool(n.get("isUsedLoopIdx"))))
        elif typ in ("ALWAYS", "INITIAL", "FINAL", "INITIALSTATIC"):
            mod.processes.append(n)
        elif typ == "CELL":
            target = mod.tree.get(n.get("modp"))
            name = (target.get("origName") or target.get("name", "")) if target else ""
            mod.cells.append(Cell(n.get("origName") or n.get("name", ""), line(n), name))
        elif typ in CONTAINERS:
            for key in ("genforp", "stmtsp", "itemsp", "thensp", "elsesp"):
                _collect(mod, kids(n, key))
