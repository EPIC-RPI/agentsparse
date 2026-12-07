"""Compile order of SystemVerilog packages for lint's Verilator runs (S11, the rules on
Verilator's tree, S13).

Lint runs Verilator once per file, the file as its top, and lets Verilator find the modules
it instantiates by file name in the search directories (``-y``). Modules are left to
Verilator; packages cannot be.

Pitfall encoded here (Verilator 5.050): a package that ``-y`` finds is parsed after the file
that imports it, so every type the file takes from it is "Reference to 't' before
declaration (IEEE 1800-2023 6.18)"; a scoped name ``p::x`` with no ``import`` is not looked
up through ``-y`` at all ("Package/class for ':: reference' not found"). Verilator has no
option that orders files. So lint finds every package a file names (``p::``, which an
``import`` also writes), directly or through another package, among the files it was given
and the ``*.sv`` files of its search directories, and puts them on the command line before
the file, each package after the packages it names. The vendored cells' packages keep their
own lookup (:func:`agentsparse.harness.lib.packages_for`) and come first. slang (S6 across
the hierarchy) orders a design by itself and finds packages through ``-y``.

The packages are those of the file and of every module of ours below it: Verilator
elaborates the whole hierarchy under the top, so a vendored cell two levels down
(``op_seq`` -> ``op_seq_shadow`` -> ``lzc``) needs its package (``cf_math_pkg``) on the
command line of every file above it, though none of them names it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from agentsparse.harness import lib

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_PACKAGE = re.compile(r"^[ \t]*package\s+(?:automatic\s+|static\s+)?(\w+)\s*;", re.M)
_SCOPED = re.compile(r"\b([A-Za-z_]\w*)\s*::")
_MODULE = re.compile(r"^[ \t]*module\s+(?:automatic\s+|static\s+)?(\w+)", re.M)


class Packages:
    """Where each package is declared: first the files lint was given, then the ``*.sv``
    files of ``dirs`` in order (a directory's own files, not its subdirectories, as ``-y``
    searches); the first declaration of a name wins. Vendored files are left to the
    library's own lookup."""

    def __init__(self, files: Iterable[Path], dirs: Iterable[Path]) -> None:
        self._text: dict[Path, str] = {}
        self.where: dict[str, Path] = {}
        self.modules: dict[str, Path] = {}  # our own modules (not vendored), by name
        candidates = [Path(f) for f in files]
        for d in dirs:
            d = Path(d)
            if d.is_dir():
                candidates += sorted(d.glob("*.sv"))
        for path in candidates:
            path = path.resolve()
            if lib.is_vendored(path) or not path.is_file():
                continue
            for name in _PACKAGE.findall(self.text(path)):
                self.where.setdefault(name, path)
            for name in _MODULE.findall(self.text(path)):
                self.modules.setdefault(name, path)

    def text(self, path: Path) -> str:
        path = Path(path).resolve()
        if path not in self._text:
            try:
                self._text[path] = _COMMENT.sub(" ", path.read_text(errors="replace"))
            except OSError:
                self._text[path] = ""
        return self._text[path]

    def named_in(self, path: Path) -> list[Path]:
        """The package files ``path`` names directly (``p::``), in order of first use."""
        own = Path(path).resolve()
        out: list[Path] = []
        for name in _SCOPED.findall(self.text(own)):
            where = self.where.get(name)
            if where is not None and where != own and where not in out:
                out.append(where)
        return out

    def before(self, path: Path) -> list[Path]:
        """Every package file ``path`` needs, directly or through another package, in an
        order Verilator accepts (each after the packages it names); not ``path`` itself."""
        own = Path(path).resolve()
        order: list[Path] = []
        seen: set[Path] = {own}

        def visit(p: Path) -> None:  # depth first, a package after what it names
            seen.add(p)
            for q in self.named_in(p):
                if q not in seen:
                    visit(q)
            order.append(p)

        for q in self.named_in(own):
            if q not in seen:
                visit(q)
        return order

    def below(self, path: Path) -> list[Path]:
        """The files of our own modules ``path`` instantiates, directly or through another
        of ours (found where packages are found), in order of first use; not ``path``."""
        own = Path(path).resolve()
        out: list[Path] = []
        todo = [own]
        while todo:
            text = self.text(todo.pop(0))
            for name, where in self.modules.items():
                if where != own and where not in out and lib._instantiates(text, name):
                    out.append(where)
                    todo.append(where)
        return out

    def for_verilator(self, path: Path) -> list[Path]:
        """The files to give Verilator ahead of ``path``: the vendored packages it, a
        package it names or a module of ours below it needs, then the packages of ours
        they need, in order."""
        under = self.below(path)
        local: list[Path] = []
        for f in [Path(path), *under]:
            local += [p for p in self.before(f) if p not in local and p != Path(path).resolve()]
        vendored = lib.packages_for([Path(path), *under, *local])
        return [*vendored, *[p for p in local if p not in vendored]]
