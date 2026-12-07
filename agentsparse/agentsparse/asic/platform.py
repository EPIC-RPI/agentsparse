"""Where the ASAP7 flow's pieces live on this host, and what each corner means.

Site keys (``~/.config/agentsparse/site.json``): ``orfs_root`` (an
OpenROAD-flow-scripts checkout, used read-only), ``tools.openroad``, ``tools.sta``,
``tools.yosys_asic`` (falls back to ``tools.yosys``), and optionally ``fakeram_root``
(a FakeRAM2.0 checkout; defaults to ``<orfs_root>/../tools/FakeRAM2.0``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..hwtools import launch
from ..hwtools.site import load_site, tool_path

DEFAULT_CORNER = "tt"  # the corner `asp asic` runs when none is named; readers prefer it
LIB_CATEGORIES = ("AO", "INVBUF", "OA", "SEQ", "SIMPLE")


@dataclass(frozen=True)
class Corner:
    name: str  # what users type: tt, ss, ff
    orfs: str  # the ORFS asap7 CORNER value
    lib: str  # the liberty file tag
    voltage_v: float
    temperature_c: int


# ASAP7 liberty headers: TT 0.70 V 25 C, SS 0.63 V 100 C, FF 0.70 V 25 C (nom_* fields).
# Pitfall: the ORFS asap7 platform defaults to CORNER=BC (the FF libraries) when CORNER
# is unset, so every flow invocation passes CORNER explicitly.
CORNERS: dict[str, Corner] = {
    "tt": Corner("tt", "TC", "TT", 0.70, 25),
    "ss": Corner("ss", "WC", "SS", 0.63, 100),
    "ff": Corner("ff", "BC", "FF", 0.70, 25),
}


def corners(spec: str) -> list[Corner]:
    """``"tt"``, ``"ss"``, ``"both"`` (tt and ss) or a comma list."""
    names = ["tt", "ss"] if spec == "both" else [c.strip() for c in spec.split(",") if c.strip()]
    unknown = [n for n in names if n not in CORNERS]
    if unknown:
        raise ValueError(f"unknown corner(s) {unknown}; valid: {sorted(CORNERS)} or 'both'")
    return [CORNERS[n] for n in names]


@dataclass
class Platform:
    orfs_flow: Path
    openroad: str
    yosys: str
    sta: str | None
    fakeram: Path | None

    @property
    def asap7(self) -> Path:
        return self.orfs_flow / "platforms" / "asap7"

    def lefs(self) -> list[Path]:
        """Technology and standard-cell LEFs of the platform (1x, RVT), as ORFS uses them."""
        return [self.asap7 / "lef" / "asap7_tech_1x_201209.lef",
                self.asap7 / "lef" / "asap7sc7p5t_27_R_1x_201211.lef"]

    def libs(self, corner: Corner, vt: str = "RVT") -> list[Path]:
        return [self.asap7 / "lib" / f"asap7sc7p5t_{c}_{vt}_{corner.lib}_nldm_201020.lib"
                for c in LIB_CATEGORIES]


# ── liberty areas ─────────────────────────────────────────────────────────────────────
# Pitfall, measured on this host's ORFS checkout: asap7sc7p5t_INVBUF_RVT_TT_nldm_201020.lib
# states every INV/BUF/HB area 16 times the 1x LEF footprint (the 4x-scaled units) and
# every CKINVDC area as 0, while the SS and FF files and the other TT files agree with
# the LEF. ABC, mapping by liberty area, then built TT inverters from the zero-area
# CKINVDC clock inverters, eight times an INVx1's footprint: the TT pre-layout area of a
# sparse-attention unit came out 1.7 times the SS one at about the same cell count. The
# flows read a corrected copy instead (``corrected_libs``).
LEF_AREA_FACTOR = 2.0  # a liberty area off its LEF footprint by more than this is wrong
_CELL = re.compile(r"^\s*cell\s*\(\s*\"?([\w$]+)\"?\s*\)")
_AREA = re.compile(r"^(\s*area\s*:\s*)([-+0-9.eE]+)(\s*;.*)$")


def lef_areas(lef: Path) -> dict[str, float]:
    """``{macro: width * height}`` of a standard-cell LEF (um2)."""
    out: dict[str, float] = {}
    name = None
    for line in Path(lef).read_text(errors="replace").splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] == "MACRO":
            name = words[1]
        elif name and len(words) >= 4 and words[0] == "SIZE" and words[2] == "BY":
            out[name] = float(words[1]) * float(words[3])
            name = None
    return out


def liberty_area_errors(text: str, footprint: dict[str, float],
                        factor: float = LEF_AREA_FACTOR) -> dict[str, tuple[float, float]]:
    """Cells whose liberty ``area`` is zero or off the LEF footprint by more than
    ``factor``: ``{cell: (liberty area, LEF area)}``."""
    bad: dict[str, tuple[float, float]] = {}
    cell = None
    for line in text.splitlines():
        m = _CELL.match(line)
        if m:
            cell = m.group(1)
            continue
        a = _AREA.match(line)
        if a and cell is not None:
            lib, lef = float(a.group(2)), footprint.get(cell)
            if lef and (lib <= 0 or not 1 / factor <= lib / lef <= factor):
                bad[cell] = (lib, lef)
            cell = None
    return bad


def with_lef_areas(text: str, fixes: dict[str, tuple[float, float]]) -> str:
    """``text`` with the area of each cell in ``fixes`` replaced by its LEF area."""
    out, cell = [], None
    for line in text.splitlines(keepends=True):
        m = _CELL.match(line)
        if m:
            cell = m.group(1)
        else:
            a = _AREA.match(line.rstrip("\n"))
            if a and cell in fixes:
                line = f"{a.group(1)}{fixes[cell][1]:.6g}{a.group(3)}\n"
                cell = None
            elif a:
                cell = None
        out.append(line)
    return "".join(out)


def corrected_libs(plat: Platform, corner: Corner, dest: Path) -> tuple[list[Path], str]:
    """The corner's standard-cell liberty files, each one whose cell areas disagree with
    the LEF (``liberty_area_errors``) replaced by a copy under ``dest`` carrying the LEF
    areas (the ORFS checkout is never written), and a note naming what was corrected
    (empty when nothing was)."""
    footprint: dict[str, float] = {}
    for lef in plat.lefs()[1:]:
        if lef.is_file():
            footprint.update(lef_areas(lef))
    libs, notes = [], []
    for lib in plat.libs(corner):
        if not lib.is_file() or not footprint:
            libs.append(lib)
            continue
        text = lib.read_text(errors="replace")
        bad = liberty_area_errors(text, footprint)
        if not bad:
            libs.append(lib)
            continue
        fixed = Path(dest) / lib.name  # same name: ORFS keys its dont-use copies on it
        body = with_lef_areas(text, bad)
        fixed.parent.mkdir(parents=True, exist_ok=True)
        if not fixed.is_file() or fixed.read_text(errors="replace") != body:
            fixed.write_text(body)
        libs.append(fixed)
        zero = sum(1 for a, _ in bad.values() if a <= 0)
        notes.append(f"{lib.name}: {len(bad)} cell area(s) off the LEF footprint "
                     f"({zero} zero) replaced by the LEF area")
    note = ("liberty areas corrected for synthesis and placement: " + "; ".join(notes)
            if notes else "")
    return libs, note


# ── one corner's libraries, for both ASAP7 synthesis paths ────────────────────────────
# Pitfall, measured on this host's ORFS checkout (2022-03 platform files): the only flop
# with an asynchronous clear or preset in the ASAP7 release, ASYNC_DFFHx1_ASAP7_75t_R,
# matches the platform's DONT_USE_CELLS pattern ``*x1_ASAP7*``, so yosys' dfflibmap,
# reading the dont-use-marked libraries, finds no cell for an async-reset flop and stops
# ("dffs with async set or reset are not supported"). ORFS's own async-reset designs
# (designs/asap7/{ibex,jpeg,sha3,ethmac}/config.mk) set ``DFF_LIB_FILE`` to the corner's
# SEQ liberty as shipped, which lifts the whole dont-use list for flops. Both paths here
# use ORFS's knob, ``DFF_LIB_FILE``, with a narrower library: the corner's SEQ liberty
# with the platform's dont-use cells marked *except* the flops with an asynchronous clear
# or preset (found in the liberty, not by name). A design without async-reset flops maps
# exactly as before; one with them gets the platform's async flop, whose recovery and
# removal checks the sign-off reports.


def async_flops(text: str) -> list[str]:
    """Cells of a liberty file whose ``ff`` group has an asynchronous ``clear`` or
    ``preset``."""
    out: list[str] = []
    cells = re.split(r"^[\t ]*cell\s*\(", text, flags=re.M)[1:]
    for body in cells:
        name = body.split(")", 1)[0].strip().strip('"')
        ff = re.search(r"\bff\s*\([^)]*\)\s*\{([^}]*)\}", body)
        if ff and re.search(r"^\s*(clear|preset)\s*:", ff.group(1), re.M):
            out.append(name)
    return out


@dataclass(frozen=True)
class CornerLibraries:
    """The liberty files one ASAP7 corner maps, sizes and times with (both paths)."""

    corner: Corner
    vt: str
    files: list[Path]  # the platform's per-category liberties, as shipped
    sta: list[Path]  # what maps and times: corrected copies where cell areas were wrong
    corrected: str  # what was corrected ("" when nothing was)
    dont_use: list[str]  # the platform's DONT_USE_CELLS patterns
    dont_use_from: str  # where they came from
    flops: Path  # DFF_LIB_FILE: SEQ liberty, dont-use marked except the async flops
    async_flops: list[str]  # flops left usable although a dont-use pattern matches

    @property
    def flops_note(self) -> str:
        return ("flops mapped from the corner's SEQ liberty with the platform's dont-use "
                "cells marked except the asynchronous clear/preset flop(s) "
                f"{', '.join(self.async_flops) or 'none'} (ORFS DFF_LIB_FILE)")


FLOP_LIB_FORMAT = 1  # bump when the flop liberty's preparation changes


def corner_libraries(plat: Platform, corner: Corner, dest: Path,
                     vt: str = "RVT") -> CornerLibraries:
    """The libraries of ``corner`` for ORFS synthesis and the pre-layout step alike:
    per-category liberties (area-corrected copies under ``dest`` where needed, RVT only:
    the corrections compare with the RVT LEF), the platform's dont-use list, and the flop
    liberty (written under ``dest``). The ORFS checkout is never written."""
    from ..hwtools import synth as hw_synth

    raw = plat.libs(corner, vt)
    dest = Path(dest)
    if vt == "RVT":
        sta, corrected = corrected_libs(plat, corner, dest)
    else:
        sta, corrected = raw, f"{vt} liberties used as shipped (areas not checked)"
    patterns, origin = hw_synth.asap7_dont_use(plat.asap7)
    seq = next((p for p in sta if f"_SEQ_{vt}_" in p.name), None)
    if seq is None or not seq.is_file():
        raise FileNotFoundError(f"no SEQ liberty for {vt}/{corner.lib} under {plat.asap7}")
    text = seq.read_text(errors="replace")
    keep = async_flops(text)
    body, _ = hw_synth.mark_dont_use(text, patterns, keep=keep)
    flops = dest / f"asap7sc7p5t_SEQ_{vt}_{corner.lib}_flops.lib"
    flops.parent.mkdir(parents=True, exist_ok=True)
    stamp = f"/* agentsparse flop liberty, format {FLOP_LIB_FORMAT} */\n"
    if not flops.is_file() or flops.read_text(errors="replace") != stamp + body:
        tmp = flops.with_suffix(f".{id(body)}.tmp")
        tmp.write_text(stamp + body)
        tmp.replace(flops)
    return CornerLibraries(corner, vt, raw, sta, corrected, patterns, origin, flops, keep)


def find() -> tuple[Platform | None, str]:
    """The platform, or None and the reason it is unavailable."""
    site = load_site()
    root = site.get("orfs_root")
    if not root:
        return None, "site config has no orfs_root (an OpenROAD-flow-scripts checkout)"
    flow = Path(root).expanduser() / "flow"
    if not (flow / "Makefile").is_file() or not (flow / "platforms" / "asap7").is_dir():
        return None, f"{flow} has no Makefile or platforms/asap7"
    openroad = tool_path("openroad")
    yosys = tool_path("yosys_asic") or tool_path("yosys")
    if openroad is None or yosys is None:
        return None, "need tools.openroad and tools.yosys_asic (or yosys) in the site config"
    fake = site.get("fakeram_root")
    fakeram = Path(fake).expanduser() if fake else Path(root).expanduser().parent / "tools" / \
        "FakeRAM2.0"
    if not (fakeram / "run.py").is_file():
        fakeram = None
    return Platform(flow, openroad, yosys, tool_path("sta"), fakeram), ""


def versions(plat: Platform) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, exe, args in (("openroad", plat.openroad, ["-version"]),
                            ("yosys", plat.yosys, ["-V"])):
        r = launch.run(name, args, exe=exe, timeout=60)
        if not r.ran:
            continue
        text = r.stdout
        m = re.search(r"(Yosys \S+|[0-9a-f]{7,40}|\d+\.\d+\S*)", text)
        out[name] = m.group(1) if m else text.strip()[:60]
    orfs = launch.git(["-C", str(plat.orfs_flow), "rev-parse", "--short", "HEAD"],
                      timeout=30).stdout.strip()
    if orfs:
        out["orfs"] = orfs
    return out
