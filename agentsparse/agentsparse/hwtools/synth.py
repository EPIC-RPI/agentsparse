"""T2 tool: synthesis feedback with structured results.

``yosys_stats`` gives fast, technology-neutral structural feedback (cell
counts, hierarchy checks, lint-grade errors). ``vivado_ooc`` is the FPGA
verdict — utilization and timing on the site part — and ``vivado_fmax`` the
clock search; both delegate to :mod:`agentsparse.hwtools.vivado`.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from . import launch, vivado
from ._probe import probe
from .site import load_site, tool_path

LOG_TAIL_LINES = 40


def yosys_reads(sources: list[str | Path], top: str, include_dirs: list[str | Path] | None = None,
                *, defer: bool = False, defines: dict[str, Any] | None = None,
                slang: bool = False, keep_hierarchy: bool = False,
                library_dirs: list[str | Path] | None = None) -> str:
    """The yosys commands that read ``sources``: one ``read_verilog -sv`` per file, or,
    when a vendored library cell is among them (``agentsparse.harness.lib``), one
    ``read_slang`` over all of them with the vendored include directories (``slang``: always
    ``read_slang``, for a check that needs slang's elaboration). ``defines``
    (``{name: value}``, value None for a bare define) become ``-D`` options of either.
    Every place that reads a design into yosys calls this (``docs/tools.md``).

    Pitfall encoded here: yosys' own SystemVerilog parser rejects the vendored PULP cells
    (``cf_math_pkg.sv:58: syntax error, unexpected '?'``; ``parameter type``, packages and
    the AXI typedef macros), so a design that uses one is read through slang. slang
    defines ``SYNTHESIS``, which keeps the cells' simulation assertions out. Only a yosys
    built with the slang front end has ``read_slang`` (the ``asparse-hw`` yosys does; the
    ASIC yosys may not: :func:`reader_yosys` picks the binary). slang elaborates into one
    flat module unless ``keep_hierarchy`` (``--keep-hierarchy``: one module per instance,
    named ``<module>$<instance path>``), which a reader of the structure needs.
    ``library_dirs``: where ``read_slang`` looks for a module or package the sources name
    but do not hold (``-y``; ``read_verilog`` has no such search, it is ignored there)."""
    from agentsparse.harness import lib

    srcs = [Path(s) for s in sources]
    incdirs = [Path(d) for d in include_dirs or []]
    defs = defines or {}
    if slang or needs_slang(srcs):
        incdirs += [d for d in lib.include_dirs(srcs) if d not in incdirs]
        incs = "".join(f" -I {d.resolve()}" for d in incdirs)
        dflags = "".join(f" -D {k}" if v is None else f" -D {k}={v}" for k, v in defs.items())
        files = " ".join(str(s.resolve()) for s in srcs)
        keep = " --keep-hierarchy" if keep_hierarchy else ""
        ydirs = "".join(f" -y {Path(d).resolve()}" for d in library_dirs or [])
        return f"read_slang{keep}{dflags}{incs}{ydirs} --top {top} {files}"
    incs = "".join(f" -I{d}" for d in incdirs)
    dflags = "".join(f" -D{k}" if v is None else f" -D{k}={v}" for k, v in defs.items())
    flag = " -defer" if defer else ""
    return "; ".join(f"read_verilog -sv{flag}{dflags}{incs} {s}" for s in srcs)


def needs_slang(sources: list[str | Path]) -> bool:
    """``sources`` hold a vendored library cell, so :func:`yosys_reads` reads them with
    ``read_slang``."""
    from agentsparse.harness import lib

    # Vitis HLS output (flow.hls: a generated.json beside it) is read through slang too:
    # yosys' own parser stops at its AXI master ("2nd expression of procedural for-loop
    # is not constant")
    return any(lib.is_vendored(s) or (Path(s).parent / "generated.json").is_file()
               for s in sources)


def reader_yosys(sources: list[str | Path], preferred: str | None = None) -> str | None:
    """The yosys binary that can read ``sources``: ``preferred`` (an ASIC flow's yosys,
    say) unless the design needs ``read_slang``, then the site's ``yosys`` (the one built
    with the slang front end)."""
    if preferred and not needs_slang(sources):
        return preferred
    return tool_path("yosys") or preferred


def slang_elaborate(sources: list[str | Path], top: str, out: str | Path,
                    include_dirs: list[str | Path] | None = None,
                    timeout: int = 600, *, blackbox: list[str] | None = None
                    ) -> dict[str, Any]:
    """Elaborate ``top`` through slang with the site's ``yosys`` and write it as plain
    Verilog (``out``), for a downstream yosys that has no ``read_slang`` (the ASIC yosys).
    slang flattens the hierarchy; modules named in ``blackbox`` stay parameterised
    instances, not defined in ``out`` (``--blackboxed-module``: the reader must supply
    them). Returns ``{"ok", "path"|"log_tail"}``. Wraps the tool; nothing is
    re-implemented."""
    yosys = tool_path("yosys")
    if yosys is None:
        return {"ok": False, "log_tail": "yosys not found (PATH or site config)"}
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    reads = yosys_reads(list(sources), top, include_dirs)
    if blackbox and reads.startswith("read_slang"):
        reads = "read_slang" + "".join(f" --blackboxed-module {m}" for m in blackbox) \
            + reads[len("read_slang"):]
    # Pitfall, measured with the ASIC yosys 0.65: slang emits $bwmux (and can emit $bmux,
    # $demux) cells, which write_verilog prints as instances of modules that reader
    # does not know; they are lowered to plain logic first.
    script = (f"{reads}; hierarchy -check -top {top}; proc; bwmuxmap; bmuxmap; demuxmap; "
              f"opt_clean; write_verilog -noattr {out}")
    proc = launch.yosys(["-Q", "-T", "-p", script], exe=yosys, timeout=timeout)
    if proc.returncode != 0 or not out.exists():
        return {"ok": False, "log_tail": proc.why() + "\n" + proc.tail(LOG_TAIL_LINES)}
    return {"ok": True, "path": out}


def check() -> dict[str, Any]:
    yosys = probe("yosys", ["--version"], pattern=r"Yosys")
    return {"ok": yosys["ok"], "yosys": yosys}


def yosys_stats(
    sources: list[str | Path],
    top: str,
    *,
    include_dirs: list[str | Path] | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """Synthesize ``top`` from SystemVerilog ``sources``; return cell statistics.

    Uses yosys generic ``synth`` (no PDK): the numbers are technology-neutral
    relative complexity, good for comparing design variants, not absolute area.
    """
    missing = [str(s) for s in sources if not Path(s).exists()]
    if missing:
        return {"ok": False, "error": f"missing sources: {missing}"}

    yosys = tool_path("yosys")
    if yosys is None:
        return {"ok": False, "error": "yosys not found (PATH or site config)"}

    with tempfile.TemporaryDirectory() as tmp:
        stats_json = Path(tmp) / "stats.json"
        reads = yosys_reads(list(sources), top, include_dirs)
        script = (
            f"{reads}; hierarchy -check -top {top}; synth -top {top}; "
            f"tee -o {stats_json} stat -json"
        )
        proc = launch.yosys(["-Q", "-T", "-p", script], exe=yosys, timeout=timeout)
        log_tail = proc.tail(LOG_TAIL_LINES)
        if proc.returncode != 0 or not stats_json.exists():
            return {"ok": False, "returncode": proc.returncode, "log_tail": log_tail}
        stats = json.loads(stats_json.read_text())

    design = stats.get("design", {})
    return {
        "ok": True,
        "top": top,
        "num_cells": design.get("num_cells"),
        "num_wires": design.get("num_wires"),
        "num_memories": design.get("num_memories"),
        "cell_counts": design.get("num_cells_by_type", {}),
        "tools": {"yosys": check()["yosys"]["version"]},
    }


YOSYS_XILINX_CALIBRATION = (
    "yosys synth_xilinx vs Vivado 2023.2 OOC on xcu280: FF within 1-2 %; the LUT ratio "
    "depends on the design and has no fixed sign: 25-45 % high on the attention core "
    "(2026-09-04), 46 % low on a multiplier-heavy top-k matvec (3969 vs 7409, 2026-11-19); "
    "multiplier mapping (LUT vs DSP) and MUXF7/8 usage differ. Compare variants of one "
    "design only; never quote it as a Vivado number"
)


# LUTs a distributed-RAM or shift-register primitive occupies (UltraScale+ CLB, UG574):
# what Vivado counts as "LUT as Memory". Block RAM (RAMB18*/RAMB36*) and UltraRAM are not
# LUT memory: before 2026-11-23 a "RAM" prefix match counted them here too.
_LUTRAM_LUTS = {"RAM16X1S": 1, "RAM32X1S": 1, "RAM64X1S": 1, "RAM16X1D": 2, "RAM32X1D": 2,
                "RAM64X1D": 2, "RAM128X1S": 2, "RAM128X1D": 4, "RAM256X1S": 4,
                "RAM256X1D": 8, "RAM512X1S": 8, "RAM32M": 4, "RAM64M": 4, "RAM32M16": 8,
                "RAM64M8": 8, "SRL16E": 1, "SRLC16E": 1, "SRLC32E": 1}


def lut_as_memory(cells: dict[str, int]) -> int:
    """LUTs used as memory (distributed RAM, shift registers) in a yosys cell count."""
    return sum(n * _LUTRAM_LUTS[k] for k, n in cells.items() if k in _LUTRAM_LUTS)


def bram_tiles(cells: dict[str, int]) -> float | int:
    """Block-RAM tiles in a yosys cell count, as Vivado reports ``bram_tiles``: a RAMB36
    is one tile, a RAMB18 half of one."""
    tiles = sum(n * (0.5 if k.startswith("RAMB18") else 1.0)
                for k, n in cells.items() if k.startswith("RAMB"))
    return int(tiles) if float(tiles).is_integer() else tiles


def yosys_xilinx(
    sources: list[str | Path],
    top: str,
    *,
    family: str = "xcup",
    include_dirs: list[str | Path] | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """Open FPGA utilization *estimate* via ``synth_xilinx`` (no timing).

    Returns LUT/FF/CARRY/DSP/BRAM counts labelled ``estimated`` with the
    calibration note; the shape mirrors ``vivado.ooc``'s utilization block so
    variants can be compared before spending Vivado time.
    """
    missing = [str(s) for s in sources if not Path(s).exists()]
    if missing:
        return {"ok": False, "error": f"missing sources: {missing}"}
    yosys = tool_path("yosys")
    if yosys is None:
        return {"ok": False, "error": "yosys not found (PATH or site config)"}

    with tempfile.TemporaryDirectory() as tmp:
        stats_json = Path(tmp) / "stats.json"
        reads = yosys_reads(list(sources), top, include_dirs)
        script = (
            f"{reads}; hierarchy -check -top {top}; synth_xilinx -family {family} -top {top}; "
            f"tee -o {stats_json} stat -json"
        )
        proc = launch.yosys(["-Q", "-T", "-p", script], exe=yosys, timeout=timeout)
        log_tail = proc.tail(LOG_TAIL_LINES)
        if proc.returncode != 0 or not stats_json.exists():
            return {"ok": False, "returncode": proc.returncode, "log_tail": log_tail}
        cells = json.loads(stats_json.read_text()).get("design", {}).get("num_cells_by_type", {})

    def count(prefix: str) -> int:
        return sum(v for k, v in cells.items() if k.startswith(prefix))

    return {
        "ok": True,
        "estimated": True,
        "calibration": YOSYS_XILINX_CALIBRATION,
        "top": top,
        "family": family,
        "utilization": {
            "lut": count("LUT"),
            "ff": count("FD"),
            "carry": count("CARRY"),
            "dsp": count("DSP"),
            "bram_tiles": bram_tiles(cells),
            "uram": count("URAM"),
            "lut_as_memory": lut_as_memory(cells),
        },
        "cell_counts": cells,
        "tools": {"yosys": check()["yosys"]["version"]},
    }


vivado_ooc = vivado.ooc
vivado_fmax = vivado.find_fmax


# ── A7: ASIC timing/area via yosys + ABC + OpenSTA on ASAP7 (secondary backend) ────
# Pitfall, measured on this host 2026-11-21: this step used to map, and take its area
# from, the site's ``asap7_merged_lib`` (the ORFS gcd example's merge, made at ORFS's
# default corner: the FF libraries, 0.77 V, 0 C) while OpenSTA timed the netlist on the TT
# liberties, and the result said "ASAP7 RVT TT". It now maps, takes area and times at one
# corner, from the per-category liberties ``agentsparse.asic`` uses (with its liberty-area
# corrections), merged the way ORFS merges them into the build directory; the site key is
# no longer read.

ASAP7_LIB_CATEGORIES = ("AO", "INVBUF", "OA", "SEQ", "SIMPLE")  # ORFS's order (asic.platform)
# The ASAP7 platform's DONT_USE_CELLS (platforms/asap7/config.mk), the fallback when the
# file cannot be read; ORFS marks these dont_use in the libraries yosys and ABC map with.
ASAP7_DONT_USE = ("*x1_ASAP7*", "*x1p*_ASAP7*", "*xp*_ASAP7*", "SDF*", "ICG*", "DFFH*")
MERGED_LIB_FORMAT = 1  # bump when merge_liberties or mark_dont_use change their output
_DONT_USE_LINE = re.compile(r"^export\s+DONT_USE_CELLS\s*(\+?=)\s*(.*?)\s*$")


def asap7_dont_use(platform_dir: str | Path) -> tuple[list[str], str]:
    """The platform's ``DONT_USE_CELLS`` patterns and where they came from (its
    ``config.mk``, top-level ``export`` lines; :data:`ASAP7_DONT_USE` when unreadable)."""
    mk = Path(platform_dir) / "config.mk"
    out: list[str] = []
    try:
        for line in mk.read_text(errors="replace").splitlines():
            m = _DONT_USE_LINE.match(line)
            if m:
                out = (out if m.group(1) == "+=" else []) + m.group(2).split()
    except OSError:
        pass
    return (out, "platforms/asap7/config.mk") if out else (list(ASAP7_DONT_USE), "built in")


def mark_dont_use(text: str, patterns: list[str],
                  keep: list[str] | None = None) -> tuple[str, int]:
    """A liberty file as ORFS's ``util/markDontUse.py`` prepares it for yosys and ABC:
    ``dont_use : true;`` in every cell matching a pattern (``*`` wildcards) and not named
    in ``keep``, ``original_pin`` lines commented out, and ``: !expr ;`` values quoted."""
    alts = "|".join(re.escape(p).replace(r"\*", ".*") for p in patterns)
    skip = "".join(f'(?!"*{re.escape(k)}"*\\))' for k in keep or [])
    count = 0
    if alts:
        text, count = re.subn(r'(^\s*cell\s*\(\s*' + skip + r'"*(?:' + alts
                              + r')"*\)\s*\{)', r"\1\n    dont_use : true;", text, flags=re.M)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"(.*original_pin.*)", r"/* \1 */;", text)
    text = re.sub(r":\s+(!.*)\s+;", r': "\1" ;', text)
    return text, count


def merge_liberties(texts: list[str], name: str) -> str:
    """One liberty library from several, as ORFS's ``util/mergeLib.pl``: the first file's
    header (renamed ``name``) up to its first cell, then every cell of every file."""
    out: list[str] = []
    for line in texts[0].splitlines(keepends=True):
        if re.match(r"^[\t ]*cell\s*\(", line):
            break
        out.append(f"library ({name}) {{\n" if re.search(r"library\s*\(", line) else line)
    for text in texts:
        depth = 0
        for line in text.splitlines(keepends=True):
            if re.match(r"^[\t ]*cell\s*\(", line):
                if depth:
                    raise ValueError(f"{name}: a cell starts before the previous one ends")
                out.append("\n" + line)
                depth = 1
            elif depth:
                depth += line.count("{") > 0
                depth -= line.count("}") > 0
                out.append(line)
    out.append("\n}\n")
    return "".join(out)


def _asap7_flow(site: dict[str, Any]) -> Path | None:
    """The ORFS ``flow`` directory: ``orfs_root/flow``, else three levels above
    ``asap7_lib_dir`` (``flow/platforms/asap7/lib``)."""
    if site.get("orfs_root"):
        flow = Path(site["orfs_root"]).expanduser() / "flow"
        if (flow / "platforms" / "asap7" / "lib").is_dir():
            return flow
    if site.get("asap7_lib_dir"):
        lib = Path(site["asap7_lib_dir"]).expanduser()
        if lib.is_dir():
            return lib.parent.parent.parent
    return None


def asap7_corner(corner: str | None):  # -> asic.platform.Corner
    """The :class:`agentsparse.asic.platform.Corner` named ``corner`` (``tt``, ``ss``,
    ``ff``, or a liberty tag ``TT``/``SS``/``FF``); ``None`` is
    ``asic.platform.DEFAULT_CORNER``."""
    from agentsparse.asic import platform

    name = (corner or platform.DEFAULT_CORNER).strip()
    for c in platform.CORNERS.values():
        if name.lower() == c.name or name.upper() == c.lib:
            return c
    raise ValueError(f"unknown ASAP7 corner {corner!r}; valid: {sorted(platform.CORNERS)}")


def asap7_libraries(corner: str | None = None, vt: str = "RVT",
                    lib_dir: str | Path | None = None) -> dict[str, Any]:
    """The libraries of one corner for pre-layout mapping and timing, from the setup ORFS
    synthesis uses too (``asic.platform.corner_libraries``): ``sta`` (the per-category
    liberties, each one with wrong cell areas replaced by a corrected copy), ``flops``
    (the flop-mapping liberty, ORFS's ``DFF_LIB_FILE``: async-reset flops usable) and
    ``map`` (the merge of ``sta`` with the platform's dont-use cells marked, built under
    ``lib_dir`` once per content). ``{"error": ...}`` when the platform is not found."""
    from agentsparse.asic import platform

    c = asap7_corner(corner)
    flow = _asap7_flow(load_site())
    if flow is None:
        return {"error": "site config needs orfs_root (or asap7_lib_dir): the ASAP7 "
                         "platform of an OpenROAD-flow-scripts checkout"}
    plat = platform.Platform(flow, "", "", None, None)
    lib_dir = Path(lib_dir or Path.cwd() / "build" / "asap7_lib").resolve()
    if plat.asap7.resolve() in (lib_dir, *lib_dir.parents):
        return {"error": f"library directory {lib_dir} is inside the ORFS tree; refusing"}
    if not all(lb.is_file() for lb in plat.libs(c, vt)):
        return {"error": f"ASAP7 {vt}/{c.lib} liberties not found under {plat.asap7 / 'lib'}"}
    lib_dir.mkdir(parents=True, exist_ok=True)
    with _dir_lock(lib_dir):
        cl = platform.corner_libraries(plat, c, lib_dir / f"corrected_{c.name}", vt)
        libs, patterns = cl.sta, cl.dont_use
        key = json.dumps([MERGED_LIB_FORMAT, patterns, *[(str(p), p.stat().st_size,
                                                         p.stat().st_mtime) for p in libs]])
        import hashlib

        digest = hashlib.sha256(key.encode()).hexdigest()[:10]
        merged = lib_dir / f"asap7_{vt}_{c.lib}_merged_{digest}.lib"
        marked = 0
        if not merged.is_file():
            texts = []
            for p in libs:
                text, n = mark_dont_use(p.read_text(errors="replace"), patterns)
                texts.append(text)
                marked += n
            tmp = merged.with_suffix(".tmp")
            tmp.write_text(merge_liberties(texts, f"asap7_{vt}_{c.lib}_merged"))
            tmp.replace(merged)
            (merged.with_suffix(".json")).write_text(json.dumps({"dont_use_marked": marked}))
        else:
            try:
                marked = json.loads(merged.with_suffix(".json").read_text())["dont_use_marked"]
            except (OSError, ValueError, KeyError):
                marked = None
    hdr = liberty_header(merged)
    return {
        "corner": c.name, "vt": vt, "lib_tag": c.lib, "name": hdr.get("library"),
        "voltage_v": _num(hdr.get("nom_voltage"), c.voltage_v),
        "temperature_c": _num(hdr.get("nom_temperature"), c.temperature_c),
        "files": [p.name for p in cl.files],
        "sta": [str(p) for p in libs],
        "map": str(merged),
        "flops": str(cl.flops), "async_flops": list(cl.async_flops),
        "corrected": cl.corrected,
        "dont_use": patterns, "dont_use_from": cl.dont_use_from, "dont_use_marked": marked,
    }


_LIB_HEADER = re.compile(r"^\s*(library|nom_voltage|nom_temperature)\s*[(:]\s*\(?\s*"
                         r"\"?([-\w.]+)\"?")


def liberty_header(path: str | Path) -> dict[str, str]:
    """``library``, ``nom_voltage`` and ``nom_temperature`` from a liberty header."""
    out: dict[str, str] = {}
    try:
        with open(path, errors="replace") as fh:
            for i, line in enumerate(fh):
                m = _LIB_HEADER.match(line)
                if m and m.group(1) not in out:
                    out[m.group(1)] = m.group(2)
                if len(out) == 3 or i > 400:
                    break
    except OSError:
        pass
    return out


def _num(text: str | None, default: float) -> float:
    try:
        return float(text) if text is not None else default
    except ValueError:
        return default


class _dir_lock:  # noqa: N801 (used as a context manager)
    """An exclusive ``flock`` on ``<dir>/.lock``: parallel jobs build a library once."""

    def __init__(self, d: Path) -> None:
        self.path = d / ".lock"
        self.fh: Any = None

    def __enter__(self) -> None:
        import fcntl

        self.fh = open(self.path, "w")  # noqa: SIM115 (closed in __exit__)
        fcntl.flock(self.fh, fcntl.LOCK_EX)

    def __exit__(self, *exc: object) -> None:
        import fcntl

        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def liberty_text(lib: dict[str, Any]) -> str:
    """One phrase naming the libraries of :func:`asap7_libraries` (for notes)."""
    corr = "; " + lib["corrected"] if lib.get("corrected") else ""
    return (f"ASAP7 {lib['vt']} {lib['lib_tag']} ({lib['voltage_v']:g} V, "
            f"{lib['temperature_c']:g} C) per-category liberties "
            f"{', '.join(ASAP7_LIB_CATEGORIES)}, merged for mapping with the platform's "
            f"dont-use cells marked{corr}")


# Reset recovery (max) and removal (min) checks of the asynchronous set/reset pins, in
# OpenSTA's **async_default** path group: printed as ``ASYNC <key> <slack>`` lines, never
# folded silently into the clock group (the worst slack is over all checks, so a recovery
# violation fails it too). Guarded by the async-flop count: asked for an unknown group,
# find_timing_paths returns other paths instead (measured, OpenSTA 2.3.1).
ASYNC_CHECKS_TCL = """set asp_async 0
foreach asp_ref {@CELLS@} {
  incr asp_async [llength [get_cells -hierarchical -quiet -filter "ref_name == $asp_ref"]]
}
puts "ASYNC async_flops $asp_async"
if {$asp_async > 0} {
  foreach {asp_key asp_delay} {recovery_ps max removal_ps min} {
    set asp_ends [find_timing_paths -path_group {**async_default**} -path_delay $asp_delay \\
                      -group_count 1]
    if {[llength $asp_ends] > 0} {
      puts "ASYNC $asp_key [get_property [lindex $asp_ends 0] slack]"
    }
  }
  report_checks -path_group {**async_default**} -path_delay max -digits 2
  report_checks -path_group {**async_default**} -path_delay min -digits 2
}
"""


def parse_sta_log(text: str) -> dict[str, Any]:
    slack = re.search(r"worst slack\s+(-?[\d.]+)", text)
    tns = re.search(r"tns\s+(-?[\d.]+)", text)
    arrival = re.findall(r"^\s*(-?[\d.]+)\s+data arrival time", text, re.M)
    start = re.search(r"^Startpoint:\s*(\S+)", text, re.M)
    end = re.search(r"^Endpoint:\s*(\S+)", text, re.M)
    asyn = {k: float(v) for k, v in re.findall(r"^ASYNC (\w+) (-?[\d.eE+-]+)\s*$", text, re.M)}
    out_async: dict[str, Any] = {}
    if asyn.get("async_flops"):
        out_async = {"async_flops": int(asyn["async_flops"]),
                     **{k: round(asyn[k], 2) for k in ("recovery_ps", "removal_ps")
                        if k in asyn}}
    return {
        **out_async,
        "worst_slack_ps": float(slack.group(1)) if slack else None,
        "tns_ps": float(tns.group(1)) if tns else None,
        "critical_path_ps": float(arrival[0]) if arrival else None,
        "startpoint": start.group(1) if start else None,
        "endpoint": end.group(1) if end else None,
    }


def parse_yosys_area(text: str) -> dict[str, Any]:
    area = re.findall(r"Chip area for (?:top )?module '[^']*':\s*([\d.]+)", text)
    cells = re.findall(r"^\s*(\d+)\s+(?:[\d.E+-]+\s+)?cells$", text, re.M)
    return {
        "area_um2": float(area[-1]) if area else None,
        "cells": int(cells[-1]) if cells else None,
    }


def asap7_sta(
    sources: list[str | Path],
    top: str,
    clk_port: str,
    clk_mhz: float,
    *,
    include_dirs: list[str | Path] | None = None,
    corner: str | None = None,
    vt: str = "RVT",
    workdir: str | Path | None = None,
    lib_dir: str | Path | None = None,
    timeout: int = 7200,
) -> dict[str, Any]:
    """Pre-layout ASAP7 area and timing at one corner: yosys+ABC mapping, then OpenSTA.

    ``corner`` (``tt``, ``ss``, ``ff``; default ``asic.platform.DEFAULT_CORNER``) and
    ``vt`` pick the per-category liberties (:func:`asap7_libraries`): the netlist is
    mapped, and its area taken, with their merge (built under ``lib_dir``, default
    ``<workdir>/../asap7_lib``, so the jobs of one build share it) and timed with OpenSTA
    on the same files; ``liberty`` in the result names them. Site config: ``orfs_root``
    (or ``asap7_lib_dir``), tools ``yosys_asic`` (falls back to ``yosys``) and ``sta``.

    Gotchas encoded here, measured 2026-09-04: ASAP7 liberties are in
    picoseconds; the merged lib drops the SEQ templates, so STA reads the
    per-category libs; ``read_verilog -defer`` for HLS-emitted RTL with
    per-instance ``$readmemb``; ABC gets ``-D`` and a driving-cell/load
    constraint; flops are mapped from the flop liberty (``asap7_libraries``
    ``flops``), which keeps the platform's async-reset flop usable, and their
    reset recovery/removal slack is reported (``recovery_ps``, ``removal_ps``,
    ``async_flops``). Zero wire parasitics: optimistic; relative comparisons only.
    """
    sources = [Path(s).resolve() for s in sources]
    missing = [str(s) for s in sources if not s.exists()]
    if missing:
        return {"ok": False, "error": f"missing sources: {missing}"}
    yosys = tool_path("yosys_asic") or tool_path("yosys")
    sta = tool_path("sta")
    if yosys is None or sta is None:
        return {"ok": False, "error": "need yosys (or yosys_asic) and sta (PATH or site config)"}
    workdir = Path(workdir) if workdir else Path.cwd() / "build" / f"asap7_{top}"
    workdir = workdir.resolve()
    lib = asap7_libraries(corner, vt, lib_dir or workdir.parent / "asap7_lib")
    if "error" in lib:
        return {"ok": False, "error": lib["error"]}
    merged = lib["map"]
    libs = lib["sta"]

    period_ps = round(1e6 / clk_mhz)
    workdir.mkdir(parents=True, exist_ok=True)
    constr = workdir / "abc.constr"
    constr.write_text("set_driving_cell BUFx2_ASAP7_75t_R\nset_load 3.898\n")
    netlist = workdir / "netlist.v"
    from agentsparse.harness import lib as harness_lib

    if any(harness_lib.is_vendored(s) for s in sources):
        # Vendored cells: the ASIC yosys may lack read_slang, so the design is elaborated
        # through slang by the site yosys first and read back as plain Verilog.
        elab = slang_elaborate(sources, top, workdir / "elaborated.v", include_dirs)
        if not elab["ok"]:
            return {"ok": False, "stage": "slang", "error": "slang elaboration failed",
                    "log_tail": elab["log_tail"], "workdir": str(workdir), "liberty": lib}
        sources, include_dirs = [elab["path"]], []
    reads = yosys_reads(sources, top, [Path(d).resolve() for d in include_dirs or []],
                        defer=True)
    script = (
        f"{reads}; hierarchy -check -top {top}; synth -flatten -top {top}; "
        f"dfflibmap -liberty {lib['flops']}; "
        f"abc -liberty {merged} -D {period_ps} -constr {constr}; "
        f"opt_clean; write_verilog -noattr {netlist}; stat -liberty {merged}"
    )
    started = time.monotonic()
    cwd = sources[0].parent  # HLS-emitted RTL reads its .mem files relative to here
    proc = launch.yosys(["-Q", "-T", "-l", str(workdir / "synth.log"), "-p", script],
                        asic=True, exe=yosys, cwd=cwd, timeout=timeout)
    t_yosys = round(time.monotonic() - started, 1)
    ylog = proc.output if proc.ran else proc.why()
    if proc.returncode != 0 or not netlist.exists():
        hint = ""
        if "async set or reset are not supported" in ylog:
            hint = (" (an async-reset flop the flop liberty has no cell for: "
                    f"{lib['flops']} keeps {lib['async_flops'] or 'none'} usable)")
        return {"ok": False, "stage": "yosys", "error": f"yosys/ABC mapping failed{hint}",
                "log_tail": "\n".join(ylog.splitlines()[-LOG_TAIL_LINES:]), "workdir": str(workdir),
                "liberty": lib}

    tcl = workdir / "sta.tcl"
    tcl.write_text(
        "".join(f"read_liberty {lb}\n" for lb in libs)
        + f"read_verilog {netlist}\nlink_design {top}\n"
        f"create_clock -name clk -period {period_ps} [get_ports {clk_port}]\n"
        "set_input_delay 0 -clock clk [all_inputs]\nset_output_delay 0 -clock clk [all_outputs]\n"
        "report_checks -path_group clk -path_delay max -digits 2\n"
        "report_worst_slack -max -digits 2\nreport_tns -digits 2\n"
        + ASYNC_CHECKS_TCL.replace("@CELLS@", " ".join(lib["async_flops"]))
    )
    t1 = time.monotonic()
    proc = launch.sta(["-exit", str(tcl)], exe=sta, cwd=workdir, timeout=timeout)
    slog = proc.output if proc.ran else proc.why()
    (workdir / "sta.log").write_text(slog)
    if proc.returncode != 0:
        return {"ok": False, "stage": "sta", "error": "OpenSTA failed",
                "log_tail": "\n".join(slog.splitlines()[-LOG_TAIL_LINES:]), "workdir": str(workdir),
                "liberty": lib}
    timing = parse_sta_log(slog)
    return {
        "ok": True,
        "tool": "yosys+abc+opensta",
        "pdk": f"ASAP7 {vt} {lib['lib_tag']}",
        "corner": lib["corner"],
        "liberty": lib,
        "top": top,
        "clk_mhz": clk_mhz,
        "period_ps": period_ps,
        "timing_met": timing["worst_slack_ps"] is not None and timing["worst_slack_ps"] >= 0,
        "pre_layout": True,
        **parse_yosys_area(ylog),
        **timing,
        "seconds": {"yosys": t_yosys, "sta": round(time.monotonic() - t1, 1)},
        "tools": {"yosys": _version(yosys), "sta": _version(sta, ["-version"])},
        "workdir": str(workdir),
    }


def _version(path: str, args: list[str] | None = None) -> str | None:
    r = launch.run(Path(path).name, args or ["--version"], exe=path, timeout=30)
    return next((ln.strip() for ln in r.stdout.splitlines() if re.search(r"\d+\.\d+", ln)),
                None)
