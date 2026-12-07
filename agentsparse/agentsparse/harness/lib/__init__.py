"""Harness library: hardware modules shared by every harness and study.

Two kinds of module live here:

- our own (``rtl/``: ``asp_fifo``, ``asp_ram_sdp``, ``asp_width``, ...), in house style,
  each with a golden model in ``model/`` and a cocotb bench in ``tb/``;
- vendored open cells (``third_party/``: PULP ``common_cells`` and ``axi``, copied
  unmodified at a pinned release; ``third_party/THIRD_PARTY.md``, :mod:`.vendor`).

A study's RTL instantiates either kind without copying it: :func:`with_library` adds the
library sources a design instantiates (directly or through another library module, and the
packages they import) to its source list, :func:`include_dirs` the include directories
the vendored cells need, and :func:`verilator_config` the Verilator waiver file that
silences warnings inside vendored files only. The flows (simulation, lint, synthesis,
gate-level simulation, the ASIC flow) call these.

The catalogue of every library module (ports, parameters, handshake, latency, measured
cost, source, licence) is ``catalogue/<module>.json``, read by :mod:`.catalogue` and
``asp lib``.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from pathlib import Path

RTL_DIR = Path(__file__).parent / "rtl"
TB_DIR = Path(__file__).parent / "tb"
THIRD_PARTY = Path(__file__).parent / "third_party"
OWN_MODULES = ("asp_fifo", "asp_ram_sdp", "asp_width", "asp_adder_tree", "asp_mac_lanes", "asp_rom",
               "asp_histogram", "asp_kth_scan", "asp_tie_select", "asp_burst_cut",
               "asp_rst_bridge", "asp_fx_stream", "asp_silu")
SOURCES = {name: RTL_DIR / f"{name}.sv" for name in OWN_MODULES}
# Include directories of the vendored cells (`include "common_cells/registers.svh"`,
# `include "axi/typedef.svh"`), added to a design's include path when it uses one.
VENDOR_INCLUDE_DIRS = (THIRD_PARTY / "common_cells" / "include", THIRD_PARTY / "axi" / "include")
# Verilator configuration: lint_off for warnings raised inside vendored files only.
VERILATOR_WAIVERS = THIRD_PARTY / "verilator_waivers.vlt"

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_DECL = re.compile(r"^\s*(module|package|interface)\s+(?:automatic\s+|static\s+)?(\w+)", re.M)


def _instantiates(text: str, module: str) -> bool:
    """``module`` is instantiated in ``text`` (comments ignored): its name followed by a
    parameter list ``#(`` or an instance name."""
    return re.search(rf"\b{re.escape(module)}\b\s*(?:#|[A-Za-z_]\w*\s*\()",
                     _COMMENT.sub(" ", text)) is not None


def _references(text: str, name: str, kind: str) -> bool:
    """``text`` (comments removed) instantiates module ``name``, uses package ``name`` or
    names interface ``name``."""
    if kind == "package":
        return re.search(rf"\b{re.escape(name)}\s*::", text) is not None
    if kind == "interface":  # a port `AXI_BUS.Slave slv` or an instance
        return re.search(rf"\b{re.escape(name)}\b\s*(?:\.|#|[A-Za-z_]\w*\s*\()",
                         text) is not None
    return re.search(rf"\b{re.escape(name)}\b\s*(?:#|[A-Za-z_]\w*\s*\()", text) is not None


@functools.cache
def vendored() -> dict[str, tuple[str, Path]]:
    """Every module, package and interface the vendored sources declare: ``{name: (kind, file)}``
    (a file may declare several, such as ``cdc_fifo_gray`` and its two halves)."""
    out: dict[str, tuple[str, Path]] = {}
    # PULP keeps its sources in src/, fable5_llm in rtl/
    for path in sorted([*THIRD_PARTY.glob("*/src/*.sv"), *THIRD_PARTY.glob("*/rtl/*.sv")]):
        for kind, name in _DECL.findall(_COMMENT.sub(" ", path.read_text(errors="replace"))):
            out.setdefault(name, (kind, path))
    return out


def is_vendored(path: str | Path) -> bool:
    """``path`` is a vendored third-party file (decided by location, never by name)."""
    return Path(path).resolve().is_relative_to(THIRD_PARTY.resolve())


def _library_units() -> dict[str, tuple[str, Path]]:
    units = {name: ("module", path) for name, path in SOURCES.items() if path.is_file()}
    for name, (kind, path) in vendored().items():
        units.setdefault(name, (kind, path))
    return units


_INCLUDE = re.compile(r'^[ \t]*`include[ \t]+"([^"]+)"', re.M)


def _vendor_header_text(text: str) -> str:
    """The text (comments removed) of the vendored headers ``text`` includes, directly
    or through another vendored header."""
    out: list[str] = []
    seen: set[Path] = set()
    todo = _INCLUDE.findall(text)
    while todo:
        inc = todo.pop()
        for root in VENDOR_INCLUDE_DIRS:
            path = root / inc
            if path.is_file() and path not in seen:
                seen.add(path)
                body = _COMMENT.sub(" ", path.read_text(errors="replace"))
                out.append(body)
                todo += _INCLUDE.findall(body)
                break
    return "\n".join(out)


def used_by(sources: Iterable[str | Path]) -> list[Path]:
    """Library sources that ``sources`` instantiate or import (directly or through another
    library file) and do not already contain. Order: vendored packages first, then the
    other files with every file after the files it depends on (a compile order Verilator,
    yosys and Vivado accept). A package named only inside a vendored header's macros
    counts as used by the file that includes the header (``AXI_TYPEDEF_ALL`` from
    ``axi/typedef.svh`` names ``axi_pkg``)."""
    srcs = [Path(s) for s in sources]
    have_paths = {s.resolve() for s in srcs}
    have_stems = {s.stem for s in srcs}
    units = _library_units()
    texts = {s: _COMMENT.sub(" ", s.read_text(errors="replace")) for s in srcs if s.is_file()}
    deps: dict[Path, list[Path]] = {}

    def needed(text: str, own: Path | None) -> list[Path]:
        hdr = _vendor_header_text(text)
        hits: list[Path] = []
        for name, (kind, path) in units.items():
            if path == own or path in hits:
                continue
            if _references(text, name, kind) or (kind == "package"
                                                 and _references(hdr, name, kind)):
                hits.append(path)
        return hits

    roots: list[Path] = []
    for text in texts.values():
        roots += [p for p in needed(text, None) if p not in roots]
    order: list[Path] = []
    seen: set[Path] = set()

    def visit(path: Path) -> None:
        seen.add(path)
        if path not in deps:
            deps[path] = needed(_COMMENT.sub(" ", path.read_text(errors="replace")), path)
        for child in deps[path]:
            if child not in seen:
                visit(child)
        order.append(path)

    for path in roots:
        if path not in seen:
            visit(path)
    order = [p for p in order if p.resolve() not in have_paths and p.stem not in have_stems]
    kinds = {path: kind for kind, path in units.values() if kind == "package"}
    return [p for p in order if p in kinds] + [p for p in order if p not in kinds]


def with_library(sources: Iterable[str | Path]) -> list[Path]:
    """``sources`` with the library sources they use (:func:`used_by`): vendored packages
    first (a module importing a package must be compiled after it), every other library
    file after the design's own files."""
    srcs = [Path(s) for s in sources]
    extra = used_by(srcs)
    pkgs = [p for p in extra if _is_package_file(p)]
    out = pkgs + srcs + [p for p in extra if p not in pkgs]
    from agentsparse.results import pkgsrc  # records name the package files a run used

    pkgsrc.use(out)
    return out


def packages_for(sources: Iterable[str | Path]) -> list[Path]:
    """The vendored package files ``sources`` need, directly or through a library cell
    they instantiate, in compile order. A tool that finds modules by name (Verilator
    ``-y``) does not find packages that way: lint puts these ahead of the file it checks
    (``lzc.sv`` imports ``cf_math_pkg``)."""
    return [p for p in used_by(sources) if _is_package_file(p)]


def _is_package_file(path: Path) -> bool:
    return any(kind == "package" and p == path for kind, p in vendored().values())


def include_dirs(sources: Iterable[str | Path]) -> list[Path]:
    """Include directories the vendored files among ``sources`` need (none when the design
    uses no vendored cell)."""
    return list(VENDOR_INCLUDE_DIRS) if any(is_vendored(s) for s in sources) else []


def verilator_config(sources: Iterable[str | Path]) -> list[Path]:
    """The Verilator waiver file (``third_party/verilator_waivers.vlt``) when ``sources``
    hold a vendored file, for Verilator command lines only (yosys and Vivado do not read
    ``.vlt`` files)."""
    return [VERILATOR_WAIVERS] if any(is_vendored(s) for s in sources) else []


LIB_REF = "lib:"  # a parameter value naming a file of the library, relative to its root


def param_value(value: object) -> object:
    """A parameter value as a tool reads it: ``lib:<path>`` (a file of this library, such
    as the ROM a vendored fable5_llm cell reads with ``$readmemh``) becomes the quoted
    absolute path of this installation; any other value is returned as it is. Data
    sheets and property files keep the ``lib:`` form, so no host path is written down."""
    if isinstance(value, str) and value.startswith(LIB_REF):
        path = (RTL_DIR.parent / value[len(LIB_REF):]).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{value}: no such library file ({path})")
        return f'"{path}"'
    return value


def library_dirs() -> list[Path]:
    """Directories a Verilator ``-y`` search needs to find every library module by name."""
    return [RTL_DIR, *sorted({p.parent for _, p in vendored().values()})]
