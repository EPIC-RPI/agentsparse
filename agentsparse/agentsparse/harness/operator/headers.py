"""The include directory of a kernel whose units come from several studies.

Every study generates headers of the same names (``hw/rtl/gen/params.svh`` with the
guard ``PARAMS_SVH``, the slot's ``op_params.svh`` and ``mp_params.svh``). One compile of
the kernel (Verilator for ``sim``/``fastsim``, the IP packager for the card) has one
include path, so ``include "params.svh"`` in one study's RTL could find the other
study's file. :func:`merge` resolves each header a unit's sources include as that unit's
own include directories would, and makes one directory of copies holding, for each name,
the file every unit that includes it means; a name two units include in different
contents (in macros their sources use) is a conflict the kernel cannot hold, and is
refused naming both files. A header no unit's sources include is left out.

A kernel of one study keeps its old include path (``fpga.build.merge_headers``, the
runtime's ``include_dirs``): this module is used only when units of two or more studies
(two include groups) are in one kernel.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

INCLUDE = re.compile(r'`include\s+"([^"]+)"')
DEFINE = re.compile(r"^\s*`define\s+(\w+)(.*)$", re.M)
SUFFIXES = (".svh", ".vh")


class HeaderConflict(ValueError):
    """Two units of one kernel include one header name meaning different files."""


def _defines(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in DEFINE.finditer(text)}


def _included(texts: Sequence[str]) -> set[str]:
    return {m.group(1) for t in texts for m in INCLUDE.finditer(t)}


def resolve(name: str, dirs: Sequence[Path]) -> Path | None:
    """The file ``include "name"`` finds on the include path ``dirs`` (first match)."""
    for d in dirs:
        p = Path(d) / name
        if p.is_file():
            return p
    return None


def needs(sources: Sequence[Path], dirs: Sequence[Path]) -> dict[str, Path | None]:
    """Every header name ``sources`` include (and the headers they reach include), with the
    file each resolves to on ``dirs`` (None: not on them; the shell's own headers)."""
    texts = [Path(s).read_text(errors="replace") for s in sources if Path(s).is_file()]
    out: dict[str, Path | None] = {}
    todo = sorted(_included(texts))
    while todo:
        n = todo.pop()
        if n in out:
            continue
        p = resolve(n, dirs)
        out[n] = p
        if p is not None:
            todo += sorted(_included([p.read_text(errors="replace")]) - set(out))
    return out


def merge(out: Path, groups: Sequence[tuple[str, Sequence[Path], Sequence[Path]]],
          shell: Path | None = None) -> list[Path]:
    """One include directory for a kernel of several units: ``groups`` is ``(label,
    include dirs, sources)`` per unit (the label names it in errors: unit and study).
    ``shell``: the kernel's own generated include directory, which wins for its names
    (as in ``fpga.build.merge_headers``: a unit's copy may differ from it only in macros
    no source of that unit uses). Returns ``[out]`` (or ``[]`` when no unit needs a
    header outside the shell's)."""
    shell_files = {h.name: h for h in Path(shell).glob("*") if h.suffix in SUFFIXES} \
        if shell is not None else {}
    chosen: dict[str, tuple[Path, str, str]] = {}  # name -> (file, label, its sources' text)
    for label, dirs, sources in groups:
        used = "".join(Path(s).read_text(errors="replace") for s in sources
                       if Path(s).is_file())
        for name, path in sorted(needs(sources, dirs).items()):
            if path is None:
                continue
            if name in shell_files:
                a, b = _defines(path.read_text()), _defines(shell_files[name].read_text())
                bad = [k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)
                       and f"`{k}" in used]
                if bad:
                    raise HeaderConflict(f"{label}: {path} differs from the kernel's "
                                         f"{shell_files[name]} in {bad}, which its sources "
                                         "use: regenerate the unit's copy")
                continue
            if name not in chosen:
                chosen[name] = (path, label, used)
                continue
            prev, plabel, pused = chosen[name]
            if prev.resolve() == path.resolve() or prev.read_bytes() == path.read_bytes():
                continue
            a, b = _defines(prev.read_text()), _defines(path.read_text())
            bad = [k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)
                   and (f"`{k}" in used or f"`{k}" in pused)]
            if bad or not (a or b):
                raise HeaderConflict(
                    f"one kernel cannot hold {plabel} and {label}: both include "
                    f"\"{name}\", {prev} and {path}, which differ"
                    + (f" in {bad}" if bad else "") + " (one include path for the whole "
                    "kernel; a study's generated header has a fixed name, so two studies "
                    "whose RTL both read a header of one name with other contents cannot share "
                    "a kernel today)")
    if not chosen:
        return []
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*"):
        if old.suffix in SUFFIXES and old.name not in chosen:
            old.unlink()
    for name, (path, _, _) in chosen.items():
        dst = out / name
        data = path.read_bytes()
        if not dst.is_file() or dst.read_bytes() != data:
            dst.write_bytes(data)
    return [out]
