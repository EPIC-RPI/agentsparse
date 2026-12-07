"""Drive OpenROAD-flow-scripts on one design at one corner and one clock, read-only.

The ORFS checkout is never written: ``WORK_HOME`` (logs, objects, reports, results) and
the design's ``config.mk`` and SDC live in a private work directory, and make runs with
that directory as its cwd (ORFS writes ``versions.txt`` and yosys temporaries to cwd).

Pitfalls encoded here (measured on this host, ORFS 2022-03 + OpenROAD f12e2f4):
- no KLayout: the ``finish`` target needs it for GDS, so the flow stops at
  ``6_report.log``, which already writes ``6_final.{v,def,spef}``;
- the asap7 platform's default CORNER is BC (FF), so CORNER is always passed;
- ``DFFH*`` is in the platform's DONT_USE list: positive-edge flops map to ``DFFLQN``
  plus a clock inverter per flop (in the area, and visible in timing reports as clk');
- the only async-reset flop (``ASYNC_DFFHx1``) matches the list's ``*x1_ASAP7*``, so the
  flops are mapped from ``DFF_LIB_FILE`` (``platform.corner_libraries``), which keeps it
  usable and everything else as the platform says.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..hwtools import launch
from ..hwtools.site import subprocess_env
from .design import Design
from .platform import Corner, Platform, corner_libraries

# ORFS stage logs in flow order: (log file stem, stage name).
STAGES = (
    ("1_1_yosys", "synth"), ("2_1_floorplan", "floorplan"), ("2_2_floorplan_io", "io"),
    ("2_3_tdms_place", "tdms"), ("2_4_mplace", "macro_place"), ("2_5_tapcell", "tapcell"),
    ("2_6_pdn", "pdn"), ("3_1_place_gp_skip_io", "gpl_skip_io"), ("3_2_place_iop", "iop"),
    ("3_3_place_gp", "global_place"), ("3_4_resizer", "resize"), ("3_5_opendp", "detail_place"),
    ("4_1_cts", "cts"), ("4_2_cts_fillcell", "cts_fill"), ("5_1_fastroute", "global_route"),
    ("5_2_TritonRoute", "detail_route"), ("6_report", "report"),
)
ELAPSED = re.compile(r"Elapsed time:\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)")
LOG_TAIL_LINES = 40
SYNTH_NAMED = Path(__file__).resolve().parent / "tcl" / "synth_named.tcl"
FASTROUTE_MACROS = Path(__file__).resolve().parent / "tcl" / "fastroute_macros.tcl"


@dataclass
class FlowConfig:
    clk_mhz: float
    corner: Corner
    utilization: float = 40.0  # CORE_UTILIZATION, percent of core area
    place_density: float | None = None  # default: utilization + 20 points, at most 0.9
    io_delay_pct: float = 0.2  # input and output delay as a fraction of the period
    aspect_ratio: float = 1.0
    core_margin_um: float = 2.0
    abc_area: bool = False
    # CTS hold repair over-fixes by this much (ps): it runs on placement-estimated
    # parasitics and routing can take a few ps back (measured: -3.5 ps after routing at 0).
    hold_margin_ps: float = 10.0
    macro_hold: bool = True  # False: hold not checked at FakeRAM macro inputs (a fallback)
    extra: dict[str, str] = field(default_factory=dict)  # raw ORFS variables

    @property
    def period_ps(self) -> float:
        return round(1e6 / self.clk_mhz, 1)

    @property
    def density(self) -> float:
        if self.place_density is not None:
            return self.place_density
        return round(min(0.9, self.utilization / 100 + 0.2), 2)


MACRO_HOLD_FREE_SDC = (
    "# FakeRAM macro inputs: hold not checked (the generator's hold figure is a placeholder;\n"
    "# repairing against it inserted thousands of buffers that could not be placed)\n"
    "set asp_macros [get_cells -hierarchical -filter \"ref_name =~ asp_sram_*\"]\n"
    "if {[llength $asp_macros] > 0} {\n"
    "  set_false_path -hold -to [get_pins -of_objects $asp_macros -filter "
    "\"direction == input\"]\n"
    "}\n"
)


def sdc_text(clk_port: str, period_ps: float, io_pct: float,
             macro_hold: bool = True) -> str:
    return (
        f"set clk_period {period_ps}\n"
        f"create_clock -name clk -period $clk_period [get_ports {clk_port}]\n"
        f"set non_clock_inputs [lsearch -inline -all -not -exact [all_inputs] "
        f"[get_ports {clk_port}]]\n"
        f"set_input_delay [expr $clk_period * {io_pct}] -clock clk $non_clock_inputs\n"
        f"set_output_delay [expr $clk_period * {io_pct}] -clock clk [all_outputs]\n"
        + ("" if macro_hold else MACRO_HOLD_FREE_SDC)
    )


FLOW_DIRS = ("logs", "objects", "reports", "results")


def inputs_digest(design: Design, cfg: FlowConfig, macro_lefs: list[Path],
                  macro_libs: list[Path], dff_lib: Path | None = None) -> str:
    """Hash of everything a run depends on, headers in the include path included (ORFS's
    make rules do not list them, so a header-only change would not re-synthesize)."""
    h = hashlib.sha256()
    files = [*design.sources, *macro_lefs, *macro_libs, *([dff_lib] if dff_lib else [])]
    for d in design.include_dirs:
        files += sorted(p for p in Path(d).glob("*") if p.is_file())
    for f in files:
        h.update(str(f).encode())
        h.update(Path(f).read_bytes() if Path(f).is_file() else b"<missing>")
    h.update(repr(sorted(cfg.__dict__.items(), key=lambda kv: kv[0])).encode())
    h.update(design.top.encode() + design.clk_port.encode())
    # the flow's own settings too, so a change in this package's defaults never resumes
    # a run made under the old ones
    h.update(config_text(design, cfg, Path("constraint.sdc"), macro_lefs=macro_lefs,
                         macro_libs=macro_libs, dff_lib=dff_lib).encode())
    h.update(sdc_text(design.clk_port, cfg.period_ps, cfg.io_delay_pct, cfg.macro_hold).encode())
    h.update(SYNTH_NAMED.read_bytes() + FASTROUTE_MACROS.read_bytes())
    h.update(Path(__file__).read_bytes())  # floorplan and macro rules live here
    h.update(repr((MACRO_HALO_UM, MACRO_CHANNEL_UM, MACRO_GRID_X_UM, MACRO_GRID_Y_UM)).encode())
    return h.hexdigest()


def _invalidate_if_inputs_changed(workdir: Path, design: Design, cfg: FlowConfig,
                                  macro_lefs: list[Path], macro_libs: list[Path],
                                  dff_lib: Path | None = None) -> None:
    """A rerun in the same directory resumes only when every input is unchanged;
    otherwise the previous flow products are removed first."""
    stamp = workdir / "inputs.sha256"
    digest = inputs_digest(design, cfg, macro_lefs, macro_libs, dff_lib)
    if stamp.is_file() and stamp.read_text().strip() == digest:
        return
    for name in FLOW_DIRS:
        shutil.rmtree(workdir / name, ignore_errors=True)
    stamp.write_text(digest + "\n")


def _write_if_changed(path: Path, text: str) -> None:
    """Rewrite only on change: the SDC is a make prerequisite, so an identical rewrite
    would restart the flow; unchanged inputs let a rerun in the same directory resume."""
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)


def _make(cmd: list[str], cwd: Path, out: Any, env: dict[str, str], timeout: int) -> int:
    """ORFS's make (``cmd[0]``) with its output in ``out``; -1 when it did not finish."""
    r = launch.make(cmd[1:], exe=cmd[0], cwd=cwd, stdout=out, stderr=launch.STDOUT, env=env,
                    timeout=timeout)
    return r.returncode if r.returncode is not None else -1


def synth_area(stat_text: str) -> float | None:
    """The last ``Chip area for module`` of a yosys stat report (macros included)."""
    found = re.findall(r"Chip area for (?:top )?module '[^']*':\s*([\d.]+)", stat_text)
    return float(found[-1]) if found else None


def lef_size(lef: Path) -> tuple[float, float]:
    m = re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", Path(lef).read_text(errors="replace"))
    if not m:
        raise ValueError(f"{lef}: no SIZE statement")
    return float(m.group(1)), float(m.group(2))


MACRO_HALO_UM = 5.0  # measured: 2 um between stacked macros left 8 routing DRCs at their pins
PIN_ESCAPE_UM = 30.0  # IO-pin keep-out in front of a macro's pin edge, along the die edge
MACRO_CHANNEL_UM = 6.0  # routing room in front of a macro's pin edge
# Macro origins snap to a grid that puts FakeRAM's M4 pins on ASAP7 routing tracks
# (M4 y: 0.012 + 0.048 k, M5 x: 0.012 + 0.048 k from the die origin) and keeps them on
# the placement grid (site 0.054 x 0.270): lcm(0.048, 0.054) and lcm(0.048, 0.270).
# Pitfall, measured: off-grid macro pins make detailed route fail (DRT-0255).
MACRO_GRID_X_UM = 0.432
MACRO_GRID_Y_UM = 2.16


def _snap(v: float, grid: float, up: bool) -> float:
    steps = v / grid
    steps = math.ceil(steps - 1e-9) if up else math.floor(steps + 1e-9)
    return round(steps * grid, 3)


def macro_instances(netlist_text: str, masters: set[str]) -> list[tuple[str, str]]:
    """``(instance, master)`` of every macro in a yosys netlist (escapes removed)."""
    found = re.findall(r"^\s*(\w+)\s+\\?(\S+)\s*\(", netlist_text, re.M)
    return [(inst, master) for master, inst in found if master in masters]


def pack_macros(macros: list[tuple[str, float, float]], side: float, margin: float
                ) -> list[tuple[str, str, float, float]] | None:
    """Two columns of macros, against the core's right edge (orientation R0) and its left
    edge (MY, mirrored), stacked bottom to top. FakeRAM puts its pins on the macro's left
    edge, so both columns face the core: no pin edge faces another macro's back across a
    narrow channel (measured: four 2**7 x 128 macros in adjacent columns with a 6 um
    channel overflowed global routing). Returns ``(name, orientation, x, y)`` with x, y
    the lower-left corner, or None when the columns do not fit the core's height or take
    more than 60 % of its width."""
    cols: dict[str, list[tuple[str, float, float]]] = {"R0": [], "MY": []}
    heights = {"R0": 0.0, "MY": 0.0}
    for name, w, h in sorted(macros, key=lambda m: (-m[2], m[0])):
        side_key = min(heights, key=lambda k: (heights[k], k != "R0"))
        cols[side_key].append((name, w, h))
        heights[side_key] += h + MACRO_HALO_UM
    widths = {k: max((w for _, w, _ in v), default=0.0) for k, v in cols.items()}
    if sum(widths.values()) + 2 * MACRO_HALO_UM > 0.6 * side:
        return None
    placed: list[tuple[str, str, float, float]] = []
    for orient, col in cols.items():
        y = margin + MACRO_HALO_UM
        for name, w, h in col:
            y = _snap(y, MACRO_GRID_Y_UM, up=True)
            if y + h > margin + side - MACRO_HALO_UM:
                return None
            if orient == "R0":
                x = _snap(margin + side - MACRO_HALO_UM - w, MACRO_GRID_X_UM, up=False)
            else:
                x = _snap(margin + MACRO_HALO_UM, MACRO_GRID_X_UM, up=True)
            placed.append((name, orient, x, y))
            y += h + MACRO_HALO_UM
    return placed


def macro_floorplan(area_um2: float, macros: list[tuple[str, float, float]],
                    utilization: float, margin_um: float
                    ) -> tuple[str, str, list[tuple[str, float, float]]]:
    """DIE_AREA, CORE_AREA and macro positions: a square core of ``area / utilization``,
    grown until the macro columns fit."""
    side = (area_um2 / (utilization / 100)) ** 0.5 if area_um2 > 0 else 10.0
    tallest = max((h for _, _, h in macros), default=0.0)
    side = max(side, tallest + 2 * MACRO_HALO_UM + 1.0)
    for _ in range(40):
        placed = pack_macros(macros, round(side, 2), margin_um)
        if placed is not None:
            break
        side *= 1.15
    else:
        raise ValueError("macros do not fit a reasonable core")
    side = round(side, 2)
    die = round(side + 2 * margin_um, 2)
    return (f"0 0 {die:g} {die:g}",
            f"{margin_um:g} {margin_um:g} {die - margin_um:g} {die - margin_um:g}", placed)


def pin_excludes(placed: list[tuple[str, str, float, float]],
                 sizes: dict[str, tuple[float, float]], die_um: float | None = None) -> str:
    """``place_pins -exclude`` arguments keeping IO pins off the die edges a macro stands
    against. A macro obstructs M1-M4 over its area, so an edge pin beside or under it has
    only the halo strip to escape through (measured: DRT-0255 on such pins at the left,
    right and bottom edges, at every utilization)."""
    spans: dict[str, list[tuple[float, float]]] = {"left": [], "right": [], "bottom": [],
                                                    "top": []}
    pad = 2 * MACRO_HALO_UM
    for name, orient, x, y in placed:
        w, h = sizes[name]
        spans["right" if orient == "R0" else "left"].append((max(0.0, y - pad), y + h + pad))
        # Along the bottom and top edges, also the strip in front of the macro's pin edge,
        # where its own pins fan out (measured: an IO pin 12 um in front of a macro's pin
        # edge still failed, DRT-0255).
        lo = x - (PIN_ESCAPE_UM if orient == "R0" else pad)
        hi = x + w + (pad if orient == "R0" else PIN_ESCAPE_UM)
        if y < 3 * MACRO_HALO_UM + 2.2:  # standing on the bottom of the core
            spans["bottom"].append((max(0.0, lo), hi))
        if die_um is not None and y + h > die_um - 3 * MACRO_HALO_UM - 2.2:
            spans["top"].append((max(0.0, lo), hi))
    args = []
    for edge, ranges in spans.items():
        merged: list[list[float]] = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        args += [f"-exclude {edge}:{lo:.2f}-{hi:.2f}" for lo, hi in merged]
    return " ".join(args)


def odb_name(netlist_name: str) -> str:
    """An instance name as ORFS's ``read_macro_placement`` must spell it.

    OpenDB stores the brackets of an escaped Verilog name (a generate-loop scope such as
    ``u_bank.gen_buf[0].u_ram``) escaped, ``gen_buf\\[0\\]``, and the ORFS script reads
    each line with Tcl ``lindex``, which removes one level of backslashes: so the file
    carries two (measured: unescaped, "Cannot find instance")."""
    return netlist_name.replace("[", "\\\\[").replace("]", "\\\\]")


def placement_text(placed: list[tuple[str, str, float, float]],
                   widths: dict[str, float] | None = None) -> str:
    """ORFS MACRO_PLACEMENT lines: ``instance orientation x y`` (um). ORFS sets the
    instance *origin*, which for a mirrored (MY) macro is its lower-right corner, so the
    lower-left x of the plan is shifted by the macro's width there."""
    lines = []
    for name, orient, x, y in placed:
        ox = x + (widths or {}).get(name, 0.0) if orient == "MY" else x
        lines.append(f"{odb_name(name)} {orient} {round(ox, 3):g} {y:g}\n")
    return "".join(lines)


def config_text(design: Design, cfg: FlowConfig, sdc: Path, *, macro_lefs: list[Path],
                macro_libs: list[Path], die: str | None = None, core: str | None = None,
                placement: Path | None = None, pins_args: str = "",
                dff_lib: Path | None = None) -> str:
    lines = {
        "PLATFORM": "asap7",
        "DESIGN_NAME": design.top,
        "DESIGN_NICKNAME": design.top,
        "VERILOG_FILES": " ".join(str(s) for s in design.sources),
        "SDC_FILE": str(sdc),
        "CORE_UTILIZATION": f"{cfg.utilization:g}",
        "CORE_ASPECT_RATIO": f"{cfg.aspect_ratio:g}",
        "CORE_MARGIN": f"{cfg.core_margin_um:g}",
        "PLACE_DENSITY": f"{cfg.density:g}",
        "ABC_AREA": "1" if cfg.abc_area else "0",
        "HOLD_SLACK_MARGIN": f"{cfg.hold_margin_ps:g}",
        "SYNTH_SCRIPT": str(SYNTH_NAMED),
    }
    if dff_lib is not None:
        # ORFS's flop-mapping knob (platform.corner_libraries: async-reset flops usable)
        lines["DFF_LIB_FILE"] = str(dff_lib)
    if design.include_dirs:
        lines["VERILOG_INCLUDE_DIRS"] = " ".join(str(d) for d in design.include_dirs)
    if die and core:
        for key in ("CORE_UTILIZATION", "CORE_ASPECT_RATIO", "CORE_MARGIN"):
            del lines[key]
        lines["DIE_AREA"], lines["CORE_AREA"] = die, core
    if macro_lefs:
        lines["ADDITIONAL_LEFS"] = " ".join(str(p) for p in macro_lefs)
        lines["ADDITIONAL_LIBS"] = " ".join(str(p) for p in macro_libs)
        # ORFS blocks placement this far around each macro. Kept equal to the packer's
        # gap, so the space between stacked macros is blocked whole rather than leaving a
        # sliver of rows (measured: a cell left in such a sliver failed detailed
        # placement, DPL-0036).
        lines["MACRO_PLACE_HALO"] = f"{MACRO_HALO_UM:g} {MACRO_HALO_UM:g}"
        lines["MACRO_PLACE_CHANNEL"] = f"{2 * MACRO_HALO_UM:g} {2 * MACRO_HALO_UM:g}"
    if placement is not None:
        lines["MACRO_PLACEMENT"] = str(placement)
    if macro_lefs:
        lines["FASTROUTE_TCL"] = str(FASTROUTE_MACROS)
    lines.update(cfg.extra)
    if pins_args:
        lines["PLACE_PINS_ARGS"] = pins_args
    return "".join(f"export {k} = {v}\n" for k, v in lines.items())


@dataclass
class FlowRun:
    ok: bool
    workdir: Path
    results: Path
    reports: Path
    logs: Path
    seconds: float
    stage_seconds: dict[str, float]
    failed_stage: str | None = None
    log_tail: str = ""
    notes: list[str] = field(default_factory=list)


def stage_seconds(log_dir: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for stem, name in STAGES:
        log = log_dir / f"{stem}.log"
        if not log.is_file():
            continue
        m = ELAPSED.findall(log.read_text(errors="replace"))
        if m:
            h, mi, s = m[-1]
            out[name] = round(int(h or 0) * 3600 + int(mi) * 60 + float(s), 2)
    return out


def last_stage(log_dir: Path) -> str | None:
    seen = None
    for stem, name in STAGES:
        if (log_dir / f"{stem}.log").is_file():
            seen = name
    return seen


def run(plat: Platform, design: Design, cfg: FlowConfig, workdir: Path, *,
        macro_lefs: list[Path] | None = None, macro_libs: list[Path] | None = None,
        timeout: int = 4 * 3600, jobs: int | None = None, stop: str = "route") -> FlowRun:
    """One ORFS run through detailed route and the final report (``stop="route"``), or
    through synthesis only (``stop="synth"``: ``1_synth.v`` and ``1_synth.sdc``)."""
    if stop not in ("route", "synth"):
        raise ValueError("stop must be 'route' or 'synth'")
    workdir = Path(workdir).resolve()
    if plat.orfs_flow.resolve() in (workdir, *workdir.parents):
        raise ValueError(f"work directory {workdir} is inside the ORFS tree; refusing")
    workdir.mkdir(parents=True, exist_ok=True)
    # One library setup for both ASAP7 paths (platform.corner_libraries): area-corrected
    # liberties and the flop liberty ORFS maps flops with (DFF_LIB_FILE).
    corner_libs = corner_libraries(plat, cfg.corner, workdir / "lib_corrected")
    dff_lib = corner_libs.flops
    _invalidate_if_inputs_changed(workdir, design, cfg, macro_lefs or [], macro_libs or [],
                                  dff_lib)
    sdc = workdir / "constraint.sdc"
    _write_if_changed(sdc, sdc_text(design.clk_port, cfg.period_ps, cfg.io_delay_pct,
                                    cfg.macro_hold))
    config = workdir / "config.mk"
    _write_if_changed(config, config_text(design, cfg, sdc, macro_lefs=macro_lefs or [],
                                          macro_libs=macro_libs or [], dff_lib=dff_lib))
    sub = Path("asap7") / design.top / "base"
    logs = workdir / "logs" / sub
    results = workdir / "results" / sub
    target = logs / "6_report.log" if stop == "route" else results / "1_synth.sdc"
    cmd = [
        "make", "-f", str(plat.orfs_flow / "Makefile"),
        f"FLOW_HOME={plat.orfs_flow}", f"WORK_HOME={workdir}", f"DESIGN_CONFIG={config}",
        f"CORNER={cfg.corner.orfs}", f"OPENROAD_EXE={plat.openroad}",
        f"YOSYS_CMD={plat.yosys}", "KLAYOUT_CMD=true", str(target),
    ]
    # A liberty file with wrong cell areas (platform.corrected_libs) is replaced by a
    # corrected copy on make's command line, which wins over the platform's assignment.
    libs, lib_note = corner_libs.sta, corner_libs.corrected
    if lib_note:
        cmd.insert(1, f"{cfg.corner.orfs}_LIB_FILES="
                      + " ".join(str(p) for p in [*libs, *(macro_libs or [])]))
    env = subprocess_env()
    env["PATH"] = os.pathsep.join([str(Path(plat.openroad).parent), env.get("PATH", "")])
    if jobs:
        env["NPROC"] = str(jobs)
        cmd.insert(1, f"NPROC={jobs}")
    started = time.monotonic()
    rc = 0
    with open(workdir / "make.log", "w") as out:
        if stop == "synth":
            rc = _make([*cmd[:-1], str(results / "1_synth.v"), str(target)], workdir, out,
                       env, timeout)
        elif macro_lefs:
            # Macros: synthesize first, then size a square core that holds the largest
            # macro (a utilization-only floorplan can be shorter than a tall macro).
            synth_target = str(workdir / "results" / sub / "1_synth.v")
            rc = _make([*cmd[:-1], synth_target], workdir, out, env, timeout)
            if rc == 0:
                stat = workdir / "reports" / sub / "synth_stat.txt"
                area = synth_area(stat.read_text(errors="replace")) if stat.is_file() else None
                sizes = {Path(p).stem: lef_size(p) for p in macro_lefs}
                netlist = (workdir / synth_target).read_text(errors="replace")
                macros = [(inst, *sizes[m]) for inst, m in macro_instances(netlist, set(sizes))]
                # The core's origin goes on the same grid as the macros, so the macro
                # grid (from the die origin) is also the rows' site grid (measured: a
                # 2.0 um margin put a macro off the site grid by a fraction of a site,
                # and tap cells overlapped the macro end caps, DPL-0033).
                margin = _snap(cfg.core_margin_um, MACRO_GRID_Y_UM, up=True)
                die, core, placed = macro_floorplan(area or 0.0, macros, cfg.utilization,
                                                    margin)
                place = workdir / "macro_placement.txt"
                _write_if_changed(place, placement_text(
                    placed, {name: w for name, w, _ in macros}))
                excl = pin_excludes(placed, {name: (w, h) for name, w, h in macros},
                                    float(die.split()[2]))
                pins_args = " ".join(a for a in (cfg.extra.get("PLACE_PINS_ARGS", ""), excl)
                                     if a)
                _write_if_changed(config, config_text(
                    design, cfg, sdc, macro_lefs=macro_lefs, macro_libs=macro_libs or [],
                    die=die, core=core, placement=place, pins_args=pins_args,
                    dff_lib=dff_lib))
        notes: list[str] = [lib_note] if lib_note else []
        if rc == 0 and stop == "route":
            rc = _make(cmd, workdir, out, env, timeout)
            skip_io_log = logs / "3_1_place_gp_skip_io.log"
            if rc != 0 and skip_io_log.is_file() and "GPL-0305" in skip_io_log.read_text(
                    errors="replace"):
                # Measured: the IO-less initial placement can diverge (GPL-0305) on a unit
                # with wide ports, at every utilization tried. It only seeds IO pin
                # placement, so run its quadratic initial placement alone; the placement
                # that counts (3_3, with the IOs placed) runs after. ORFS passes
                # GLOBAL_PLACEMENT_ARGS as one word, so only a bare flag fits.
                skip_io = results / "3_1_place_gp_skip_io.odb"
                rc = _make([*cmd[:-1], "GLOBAL_PLACEMENT_ARGS=-skip_nesterov_place",
                            str(skip_io)], workdir, out, env, timeout)
                if rc == 0:
                    notes.append("IO-less seed placement diverged (GPL-0305); seeded with "
                                 "initial placement only")
                    rc = _make(cmd, workdir, out, env, timeout)
    seconds = round(time.monotonic() - started, 1)
    text = (workdir / "make.log").read_text(errors="replace")
    ok = rc == 0 and target.is_file()
    return FlowRun(
        ok=ok, workdir=workdir, results=workdir / "results" / sub,
        reports=workdir / "reports" / sub, logs=logs, seconds=seconds,
        stage_seconds=stage_seconds(logs), failed_stage=None if ok else last_stage(logs),
        log_tail="" if ok else "\n".join(text.splitlines()[-LOG_TAIL_LINES:]), notes=notes,
    )


def summary(flow: FlowRun) -> dict[str, Any]:
    return {"ok": flow.ok, "workdir": str(flow.workdir), "seconds": flow.seconds,
            "stage_seconds": flow.stage_seconds, "failed_stage": flow.failed_stage,
            "notes": flow.notes}
