"""The top's ports and the instance tree of generated RTL, from Verilator's own elaborated
tree (one ``verilator --json-only`` run of every source with the top named): what
``asp harness stall`` needs to derive a task's interface description (spec.py) and to find
its internal FIFOs (fifos.py). Nothing here parses Verilog.

Pitfall encoded here: Verilator renames identifiers it cannot use in C++
(``__tapa_fsm_unit`` becomes ``___05Ftapa_fsm_unit``); ``origName`` keeps the name as
written, which is what a hierarchical reference in the bench must use.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch

SOURCE_SUFFIXES = (".v", ".sv")
_CONST = re.compile(r"^\d*'s?([bdho])([0-9a-fA-F_xXzZ]+)$")


class StallError(RuntimeError):
    """Bad inputs to the stall check (exit code 2 of the command)."""


@dataclass
class Port:
    name: str
    direction: str  # "in" | "out" | "inout"
    width: int


@dataclass
class Instance:
    path: str  # dotted, from the top's instance (the top itself is "")
    module: str  # the module's name as written (a parameterised copy's origName)
    ports: list[Port] = field(default_factory=list)
    params: dict[str, int] = field(default_factory=dict)

    def port(self, name: str) -> Port | None:
        return next((p for p in self.ports if p.name == name), None)


@dataclass
class Design:
    top: str
    ports: list[Port]
    instances: list[Instance]  # every instance under the top, depth first

    def port(self, name: str) -> Port | None:
        return next((p for p in self.ports if p.name == name), None)


def _export(p: Path) -> dict[str, Any] | None:
    """The manifest of an ``asp export rtl`` directory, else None."""
    try:
        m = json.loads((p / "manifest.json").read_text())
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) and m.get("compile_order") else None


def include_dirs(paths: list[str | Path]) -> list[Path]:
    """The include directories the sources need: those of each ``asp export rtl``
    directory among ``paths`` (its manifest's ``include_dirs``; 2026-11-27: an export
    that keeps its headers could not be read, no include directory was passed)."""
    out: list[Path] = []
    for p in map(Path, paths):
        m = _export(p) if p.is_dir() else None
        for d in (m or {}).get("include_dirs") or []:
            d = (p / d).resolve()
            if d not in out:
                out.append(d)
    return out


def sources(paths: list[str | Path]) -> list[Path]:
    """The ``.v``/``.sv`` files among ``paths`` (a directory: the files directly in it,
    sorted; an ``asp export rtl`` directory: its compile order), each once, in order."""
    out: list[Path] = []
    for p in map(Path, paths):
        m = _export(p) if p.is_dir() else None
        if m is not None:
            found = [p / f for f in m["compile_order"]]
        elif p.is_dir():
            found = sorted(f for f in p.iterdir() if f.suffix in SOURCE_SUFFIXES)
        elif p.is_file():
            found = [p]
        else:
            raise StallError(f"no such file or directory: {p}")
        out += [f.resolve() for f in found if f.resolve() not in out]
    if not out:
        raise StallError(f"no .v or .sv file in {', '.join(map(str, paths))}")
    return out


def _width(dtype: dict[str, Any] | None) -> int:
    if dtype is None or dtype.get("type") != "BASICDTYPE":
        kind = dtype.get("type") if dtype else "no type"
        raise StallError(f"port type {kind} is not a plain vector (generated RTL has only "
                         "those)")
    rng = dtype.get("range")
    if not rng:
        return 1
    hi, lo = (int(x) for x in str(rng).split(":"))
    return abs(hi - lo) + 1


def const_value(node: Any) -> int | None:
    """The integer of a folded ``CONST`` node (``32'sh2`` -> 2), None otherwise."""
    if isinstance(node, list):
        node = node[0] if len(node) == 1 else None
    if not isinstance(node, dict) or node.get("type") != "CONST":
        return None
    m = _CONST.match(str(node.get("name", "")))
    if not m or re.search(r"[xXzZ]", m.group(2)):
        return None
    base = {"b": 2, "d": 10, "h": 16, "o": 8}[m.group(1)]
    return int(m.group(2).replace("_", ""), base)


def _index(tree: Any) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    stack = [tree]
    while stack:
        n = stack.pop()
        if isinstance(n, dict):
            a = n.get("addr")
            if isinstance(a, str):
                idx.setdefault(a, n)
            stack.extend(n.values())
        elif isinstance(n, list):
            stack.extend(n)
    return idx


def _items(stmts: list[Any], prefix: str = ""):
    """(name prefix, node) of a module's statements, generate blocks opened."""
    for n in stmts or []:
        if not isinstance(n, dict):
            continue
        if n.get("type") in ("BEGIN", "GENBLOCK") and n.get("stmtsp"):
            name = n.get("origName") or n.get("name") or ""
            yield from _items(n["stmtsp"], f"{prefix}{name}." if name else prefix)
        else:
            yield prefix, n


def _module(mod: dict[str, Any], idx: dict[str, dict[str, Any]]) -> tuple[list[Port],
                                                                         dict[str, int]]:
    ports, params = [], {}
    for _, n in _items(mod.get("stmtsp", [])):
        if n.get("type") != "VAR":
            continue
        name = n.get("origName") or n.get("name", "")
        # a port: varType PORT in a non-ANSI header, WIRE/VAR with a direction in an ANSI one
        if n.get("direction", "NONE") != "NONE" or n.get("varType") == "PORT":
            d = {"INPUT": "in", "OUTPUT": "out"}.get(n.get("direction", ""), "inout")
            ports.append(Port(name, d, _width(idx.get(n.get("dtypep")))))
        elif n.get("varType") == "GPARAM":
            v = const_value(n.get("valuep"))
            if v is not None:
                params[name] = v
    return ports, params


def from_tree(tree: dict[str, Any], top: str, *, stop=None) -> Design:
    """The design under ``top`` in a Verilator ``--json-only`` tree. ``stop(instance)``
    True: do not descend below that instance (a FIFO's own insides)."""
    idx = _index(tree)
    mods = [m for m in tree.get("modulesp", []) if m.get("type") == "MODULE"]
    root = next((m for m in mods if (m.get("origName") or m.get("name")) == top
                 and m.get("level") == 1), None)
    root = root or next((m for m in mods if m.get("name") == top), None)
    if root is None:
        raise StallError(f"top module {top} not in Verilator's tree")
    ports, _ = _module(root, idx)
    insts: list[Instance] = []

    def descend(mod: dict[str, Any], path: str, depth: int) -> None:
        if depth > 64:
            raise StallError(f"instance tree deeper than 64 under {top}")
        for prefix, n in _items(mod.get("stmtsp", [])):
            if n.get("type") != "CELL":
                continue
            target = idx.get(n.get("modp"))
            if target is None:
                continue
            name = prefix + (n.get("origName") or n.get("name", ""))
            ipath = f"{path}.{name}" if path else name
            p, params = _module(target, idx)
            inst = Instance(ipath, target.get("origName") or target.get("name", ""), p,
                            params)
            insts.append(inst)
            if stop is None or not stop(inst):
                descend(target, ipath, depth + 1)

    descend(root, "", 0)
    return Design(top, ports, insts)


def elaborate(srcs: list[Path], top: str, *, timeout: float = 300, stop=None,
              incdirs: list[Path] | None = None) -> Design:
    """One Verilator ``--json-only`` run of ``srcs`` with ``top`` as the top."""
    with tempfile.TemporaryDirectory(prefix="asp-stall-") as tmpd:
        p = launch.verilator(["--json-only", "--Mdir", tmpd, "--top-module", top,
                              "-Wno-fatal", "-Wno-lint", "-Wno-style", "--no-timing",
                              *(f"-I{d}" for d in incdirs or []),
                              *map(str, srcs)], timeout=timeout, cwd=tmpd)
        if p.missing:
            raise FileNotFoundError(p.why())
        out = Path(tmpd) / f"V{top}.tree.json"
        if not p.ok or not out.is_file():
            errs = [ln for ln in p.output.splitlines() if ln.startswith("%Error")][:8]
            raise StallError("verilator could not elaborate the sources: "
                             + ("\n".join(errs) or p.why() or "no tree written"))
        tree = json.loads(out.read_text())
    return from_tree(tree, top, stop=stop)
