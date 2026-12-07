"""``asp fit``: will a unit meant for a shell place, route, and at what clock, before a
link of several hours says so (calibration: ``docs/fit.md``).

**What it runs.** The kernel a bitstream link would build (the operator shell with the
study's units, the same generated top and staged sources ``asp deploy build`` packages),
synthesized out of context and placed and routed by Vivado with the implementation
defaults the link uses, confined to the region the platform gives a kernel: the U280
platform's dynamic region of the HBM SLR (``pblock_dynamic_SLR0``) with routing contained
in it (a reconfigurable partition's routing is), the sites the platform's own logic takes
in it prohibited (read from a routed link: :data:`REGION_FILE`), and the platform kernel
clock's uncertainty. Then the physical reports of ``hwtools/tcl/fit_phys.tcl``.

**What it reports** (text, JSON, and a ``route_fpga`` record with ``params.fit``):
routed or not, the router's congestion level per direction and the share of tiles at it,
node overlaps after the first routing pass, LUT/FF/RAM/DSP use of the region left to the
kernel, WNS with the worst paths grouped by module (``asp synth explain``'s grouping), the
widest nets, and a verdict: likely to route, and at what clock, with the method's measured
error on the links it was calibrated against (:data:`CALIBRATION`).

**Time.** Routing a congested design takes hours (the failed engine link spent 4 h 38 min
in ``route_design``); a fit run is bounded (``budget_s``): past it Vivado is stopped and
the verdict rests on placement and the router's first pass, which come within minutes.

``calibrate(dcp)`` reads a link's checkpoint the same way (``fit_link.tcl``), for the
calibration note and for :data:`REGION_FILE`.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from agentsparse.hwtools import vivado

from . import explain, fitparse

TCL_DIR = Path(__file__).resolve().parent.parent / "hwtools" / "tcl"
FIT_TCL = TCL_DIR / "fit_ooc.tcl"
LINK_TCL = TCL_DIR / "fit_link.tcl"
REGION_FILE = Path(__file__).resolve().parent / "data" / "fit_u280_region.json"
DEFAULT_BUDGET_S = 3600
# A unit above this many LUT (out-of-context synthesis) should have a fit record before a
# link: in the calibration (CALIBRATION) kernels of 11k to 13k LUT linked at their clock and
# kernels above 70k LUT lost from 0 to 3.8 ns of slack in the link or did not route.
FIT_LUT_THRESHOLD = 30000
# The harnesses whose study kernel asp fit prepares (fitcli._kernel); the deploy gate asks
# for a fit record only there, and the advice to run asp fit is given only there. Another
# harness's packaged kernel is fitted with --kernel, which its deploy build cannot make
# without linking.
FIT_HARNESSES = ("operator",)

# Measured (docs/fit.md, "Calibration"): each row one ``asp fit`` run of an
# operator-harness kernel at 300 MHz on the U280 (``name``: a neutral id, in the order the
# rows were measured) and, unless ``fit_only``, the U280 link of the same sources.
# ``fit_region_use``: the kernel's LUT over the LUT positions of the clock regions it
# occupied (the footprint's ``lut_density``); ``fit_level`` / ``fit_tiles_pct``: the
# router's initial congestion (None: no table printed, Route 35-449 comes from level 4
# up); ``fit_place_wns_ns`` the placed WNS (``place_timing_summary.rpt``, after
# phys_opt_design: the record's ``place_wns_ns``); ``link_level`` / ``link_tiles_pct`` the
# link's own; ``link_kernel_wns_ns`` the link's routed WNS on the kernel clock
# (``clk_kernel_00``, the intra-clock table of its routed timing summary; not the design's
# WNS, which a platform clock may set). ``fit_from``: ``kernel`` (``asp fit --kernel`` on the
# link's packaged IP) or ``sources`` (``asp fit`` in the study at the commit the link was
# built from). ``synth_lutram_loads`` / ``synth_fanout``: the most LUTRAM cells one net
# drives and the widest data or enable net (resets left out) in the fit's synthesis
# (``synth_fanout.tsv``; the readings of fitwarn's early warnings). A ``fit_only`` row has
# no link: it shows how far a fit moves when the design barely changes, and is counted in no
# class.
CALIBRATION: list[dict[str, Any]] = [
    {"name": "L1", "lut": 13392, "fit_level": None, "fit_tiles_pct": None,
     "fit_overlaps": 4761, "fit_wns_ns": 0.327, "fit_place_wns_ns": 0.558, "fit_mhz": 300.0,
     "fit_region_use": 0.1993, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": 0.199,
     "link_mhz": 300.0, "link_level": 4, "link_tiles_pct": 0.18,
     "synth_lutram_loads": 304, "synth_fanout": 1039},
    {"name": "L2", "lut": 110738, "fit_level": 4, "fit_tiles_pct": 0.85,
     "fit_overlaps": 39155, "fit_wns_ns": -0.676, "fit_place_wns_ns": -0.611, "fit_mhz": 249.4,
     "fit_region_use": 0.484, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": -3.657,
     "link_mhz": 143.0, "link_level": 6, "link_tiles_pct": 2.91,
     "synth_lutram_loads": 888, "synth_fanout": 24835},
    {"name": "L3", "lut": 115028, "fit_level": 4, "fit_tiles_pct": 0.86,
     "fit_overlaps": 36528, "fit_wns_ns": -0.57, "fit_place_wns_ns": -0.54, "fit_mhz": 256.2,
     "fit_region_use": 0.4573, "fit_from": "kernel",
     "link_routed": False, "link_kernel_wns_ns": None,
     "link_mhz": None, "link_level": 6, "link_tiles_pct": 2.62,
     "synth_lutram_loads": 888, "synth_fanout": 24836},
    {"name": "L4", "lut": 77512, "fit_level": None, "fit_tiles_pct": None,
     "fit_overlaps": 26595, "fit_wns_ns": 0.007, "fit_place_wns_ns": 0.21, "fit_mhz": 300.0,
     "fit_region_use": 0.3919, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": 0.046,
     "link_mhz": 300.0, "link_level": 5, "link_tiles_pct": 0.78,
     "synth_lutram_loads": 1184, "synth_fanout": 24836},
    {"name": "L5", "lut": 71346, "fit_level": 5, "fit_tiles_pct": 0.53,
     "fit_overlaps": 29558, "fit_wns_ns": 0.027, "fit_place_wns_ns": 0.165, "fit_mhz": 300.0,
     "fit_region_use": 0.3803, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": 0.044,
     "link_mhz": 300.0, "link_level": 5, "link_tiles_pct": 0.94,
     "synth_lutram_loads": 1184, "synth_fanout": 24836},
    {"name": "L6", "lut": 11163, "fit_level": None, "fit_tiles_pct": None,
     "fit_overlaps": 4549, "fit_wns_ns": 0.234, "fit_place_wns_ns": 0.501, "fit_mhz": 300.0,
     "fit_region_use": 0.1881, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": 0.048,
     "link_mhz": 300.0, "link_level": None, "link_tiles_pct": None,
     "synth_lutram_loads": 304, "synth_fanout": 1025},
    {"name": "L7", "lut": 80195, "fit_level": 5, "fit_tiles_pct": 0.39,
     "fit_overlaps": 29107, "fit_wns_ns": 0.019, "fit_place_wns_ns": 0.186, "fit_mhz": 300.0,
     "fit_region_use": 0.3637, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": 0.038,
     "link_mhz": 300.0, "link_level": 5, "link_tiles_pct": 0.86,
     "synth_lutram_loads": 1184, "synth_fanout": 24836},
    # fitted from an earlier package of the same unit (the unit's files identical, five
    # shell files older)
    {"name": "L8", "lut": 127124, "fit_level": None, "fit_tiles_pct": None,
     "fit_overlaps": 69147, "fit_wns_ns": 0.004, "fit_place_wns_ns": 0.19, "fit_mhz": 300.0,
     "fit_region_use": 0.4806, "fit_from": "kernel",
     "link_routed": True, "link_kernel_wns_ns": -1.02,
     "link_mhz": 229.7, "link_level": 5, "link_tiles_pct": 2.99,
     "synth_lutram_loads": 1184, "synth_fanout": 32769},
    {"name": "L9", "lut": 71547, "fit_level": None, "fit_tiles_pct": None,
     "fit_overlaps": 26420, "fit_wns_ns": 0.022, "fit_place_wns_ns": 0.065, "fit_mhz": 300.0,
     "fit_region_use": 0.3714, "fit_from": "sources",
     "link_routed": True, "link_kernel_wns_ns": -0.507,
     "link_mhz": 260.4, "link_level": 5, "link_tiles_pct": 0.85,
     "synth_lutram_loads": 1032, "synth_fanout": 24836},
    # fit only: L9's design after a refactor, the same synthesized counts in every class
    {"name": "L10", "lut": 71547, "fit_level": 5, "fit_tiles_pct": 0.53,
     "fit_overlaps": 36131, "fit_wns_ns": 0.024, "fit_place_wns_ns": 0.026, "fit_mhz": 300.0,
     "fit_region_use": 0.4002, "fit_from": "sources", "fit_only": True, "link_routed": None,
     "link_kernel_wns_ns": None, "link_mhz": None, "link_level": None, "link_tiles_pct": None},
    # fit only: L7's design with 4 LUT and 1 FF fewer
    {"name": "L11", "lut": 80191, "fit_level": 5, "fit_tiles_pct": 0.5,
     "fit_overlaps": 30234, "fit_wns_ns": -0.013, "fit_place_wns_ns": 0.172, "fit_mhz": 300.0,
     "fit_region_use": 0.4137, "fit_from": "sources", "fit_only": True, "link_routed": None,
     "link_kernel_wns_ns": None, "link_mhz": None, "link_level": None, "link_tiles_pct": None},
]
# What the classes (link_class) may say, from the linked rows (2026-11-25). One fit and
# one link per row: the rows are cases, counted, not samples of a boundary. A fit is
# deterministic for identical sources, but near-twins (L10 against L9, L11 against L7)
# cross the met/missed line near zero and the 40 % region use by a few LUT of change, and a
# router stops when timing is met, so the routed slack of a large kernel that met (+0.004
# to +0.027 ns in every such fit) says only that the router got there.
# - ``meets``: met with at least MEETS_MARGIN_NS (the two small kernels, L1 and L6: 11k and
#   13k LUT at 19 to 20 % region use, both linked at 300 MHz). It says that and no more: a
#   link clock is given only for a kernel no larger and no more crowded than they were.
# - ``thin``: met with less (the four kernels of 71k to 80k LUT at 36 to 39 %: three linked
#   at 300 MHz, one at 260 MHz). No link clock. Their placed WNS put L9 (+0.065 ns) below
#   the three that closed (+0.165 to +0.210), one point and no rule (L10, L9's twin, read
#   +0.026; L8, +0.190, missed).
# - ``misses``: the fit missed or did not route; both such links (L2, L3) did worse.
# - ``uncalibrated``: met beyond the range counted (region use above MEETS_REGION_USE, the
#   largest counted 39.2 % rounded; router level above MEETS_ROUTER_LEVEL).
MEETS_MARGIN_NS = 0.2
MEETS_REGION_USE = 0.40
MEETS_ROUTER_LEVEL = 5
THIN_LEVEL = 5
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
           8: "eight", 9: "nine", 10: "ten"}


class FitError(RuntimeError):
    """The fit run could not be set up (no kernel, no region, no Vivado)."""


# ── the region ───────────────────────────────────────────────────────────────────────────


def load_region(path: str | Path | None = None) -> dict[str, Any]:
    """One region of a platform model (``agentsparse.floorplan.platform``): pblock ranges,
    prohibited sites, clock uncertainty. ``path``: the model file (default
    :data:`REGION_FILE`), its default region, or ``FILE:NAME`` for region ``NAME``
    (``FILE:SLR1``)."""
    from agentsparse.floorplan import FloorplanError
    from agentsparse.floorplan import platform as pm

    text = str(path) if path else str(REGION_FILE)
    name = None
    if not Path(text).is_file() and ":" in text:
        text, name = text.rsplit(":", 1)
    p = Path(text)
    if not p.is_file():
        raise FitError(f"no region model at {p} (asp fit link <routed .dcp> --write-region "
                       "writes one from a link)")
    try:
        return pm.region(pm.load(p), name)
    except FloorplanError as exc:
        raise FitError(f"{p}: {exc}") from exc


def region_tcl(region: dict[str, Any], out: Path, *, prohibit_slices: bool = False) -> Path:
    """The Tcl that confines the run: pblock ``pb_fit`` over the region's ranges holding
    the whole top, routing contained, the platform's RAM, DSP and URAM sites prohibited.
    Its slice sites are not (``prohibit_slices``): scattered PROHIBITs on slices made
    place_design fail on a ~110k-LUT kernel ("Shape Builder 18-150: Failed to create
    CARRY shape ... Site SLICE_X1Y4 has a PROHIBIT constraint", docs/fit.md), so the slices
    the platform holds stay offered (about 7 % of the region's)."""
    lines = ["create_pblock pb_fit",
             f"resize_pblock pb_fit -add {{{' '.join(region['ranges'])}}}",
             "add_cells_to_pblock pb_fit -top",
             "set_property CONTAIN_ROUTING true [get_pblocks pb_fit]"]
    sites = [s for s in region.get("prohibit") or []
             if prohibit_slices or not s.startswith("SLICE")]
    for i in range(0, len(sites), 500):
        chunk = " ".join(sites[i:i + 500])
        lines.append(f"set_property PROHIBIT true [get_sites -quiet {{{chunk}}}]")
    lines.append(f"puts \"AGENTSPARSE_FIT_REGION {len(region['ranges'])} ranges, "
                 f"{len(sites)} sites prohibited\"")
    out.write_text("\n".join(lines) + "\n")
    return out


def range_regions(ranges: list[str]) -> set[str]:
    """The clock regions a pblock's ``CLOCKREGION_XaYb:CLOCKREGION_XcYd`` ranges cover."""
    out = set()
    for r in ranges:
        m = re.fullmatch(r"CLOCKREGION_X(\d+)Y(\d+):CLOCKREGION_X(\d+)Y(\d+)", r)
        if m:
            x0, y0, x1, y1 = map(int, m.groups())
            out |= {f"X{x}Y{y}" for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    return out


def region_from_link(phys: dict[str, Any], *, pblock: str = "pblock_dynamic_SLR0",
                     lut_min: int = 2, ff_min: int = 4) -> dict[str, Any]:
    """A region model from a link's physical picture (:func:`calibrate`): the ranges of
    ``pblock`` and, in its clock regions, the slice sites the platform's logic holds (a
    site counts when other cells take ``lut_min`` LUTs or ``ff_min`` flip-flops of it: a
    site with one stray flop is still mostly free) and every block RAM, DSP and URAM site
    it holds. ``free_lut`` is the slice capacity of those clock regions less 8 LUT per
    prohibited slice."""
    ranges = next((r["ranges"] for r in phys["pblocks"] if r["name"] == pblock), None)
    if not ranges:
        raise FitError(f"no pblock {pblock} in the link's checkpoint")
    crs = range_regions(ranges)
    prohibit = []
    for site, occ in phys.get("other_sites", {}).items():
        if occ.get("region") not in crs:
            continue
        if site.startswith("SLICE"):
            if occ.get("lut", 0) + occ.get("lutram", 0) + occ.get("srl", 0) >= lut_min \
                    or occ.get("ff", 0) >= ff_min:
                prohibit.append(site)
        elif site.startswith(("RAMB", "DSP", "URAM")):
            prohibit.append(site)
    regions = phys.get("regions") or {}
    slices = sum(regions.get(cr, {}).get("sites", {}).get("dynamic_slices", 0) for cr in crs)
    n_slice = sum(1 for s in prohibit if s.startswith("SLICE"))
    return {"pblock": pblock, "ranges": ranges, "prohibit": sorted(prohibit),
            "clock_uncertainty_ns": phys.get("clock_uncertainty_ns"),
            "part": phys.get("part"), "from": phys.get("dcp"),
            "free_lut": 8 * (slices - n_slice) if slices else None,
            "rule": f"slice sites where the platform holds >= {lut_min} LUT or >= {ff_min} "
                    "FF, and its RAM/DSP sites, in the pblock's clock regions"}


def platform_from_link(phys: dict[str, Any], shell: str | None = None) -> dict[str, Any]:
    """The platform model a link's physical picture implies: a region per dynamic-region
    pblock of the shell (``pblock_dynamic_SLR<n>``, every SLR), each as
    :func:`region_from_link` reads it; the default region the lowest SLR's (the HBM SLR on
    the U280). The format is ``asp floorplan calibrate``'s (``floorplan.platform``)."""
    from agentsparse.floorplan import platform as pm

    regions = {}
    for pb in sorted(p["name"] for p in phys.get("pblocks") or []
                     if pm.REGION_PBLOCK.match(p["name"])):
        r = region_from_link(phys, pblock=pb)
        regions[pm.region_name(pb)] = {"slr": int(pm.REGION_PBLOCK.match(pb).group(1)),
                                       **{k: v for k, v in r.items()
                                          if k not in ("part", "clock_uncertainty_ns")}}
    if not regions:
        raise FitError("no dynamic-region pblock (pblock_dynamic_SLR<n>) in the link's "
                       "checkpoint")
    return {"format": pm.FORMAT, "part": phys.get("part"), "shell": shell,
            "clock_uncertainty_ns": phys.get("clock_uncertainty_ns"),
            "default_region": min(regions, key=lambda n: regions[n]["slr"]),
            "regions": regions}


# ── the memory a checkpoint reading needs ──────────────────────────────────────────────
# Vivado's peak ("Memory (MB): peak", its log) reading a routed U280 link checkpoint with
# fit_link.tcl, against the checkpoint's size (MB of 10^6 bytes), on this host's links
# 2026-11: (size MB, peak GB). A 764 MB checkpoint was killed by the host's out-of-memory
# killer under the impl kind's 16 GB after its peak had reached 18.7 GB. The peaks are
# 4.7 GB + 0.019 GB per MB within 3 %; a job declares 1.5 times that (the reports after the
# last one logged, and other jobs' growth), never less than the impl kind's figure.
CHECKPOINT_PEAKS = ((174.1, 7.97), (229.3, 9.04), (229.5, 9.05), (229.7, 9.06),
                    (245.2, 9.19), (245.2, 9.60), (246.3, 9.24), (298.6, 10.41),
                    (674.7, 17.12), (674.7, 17.43))
CHECKPOINT_GB_BASE = 4.7
CHECKPOINT_GB_PER_MB = 0.019
CHECKPOINT_HEADROOM = 1.5


def checkpoint_mem_gb(dcp: str | Path) -> float:
    """The memory (GB) a Vivado job opening ``dcp`` declares: from its size
    (:data:`CHECKPOINT_PEAKS`), at least the ``impl`` kind's figure (site ``slot_mem_gb``,
    else ``slots.MEM_GB``). ``ASP_SLOT_MEM_GB`` still overrides it (``slots.mem_need``)."""
    from agentsparse.hwtools import slots

    floor = slots.mem_table().get("impl", slots.MEM_GB["impl"])
    try:
        mb = Path(dcp).stat().st_size / 1e6
    except OSError:
        return float(floor)
    need = CHECKPOINT_HEADROOM * (CHECKPOINT_GB_BASE + CHECKPOINT_GB_PER_MB * mb)
    return float(max(floor, math.ceil(need)))


# ── the kernel ───────────────────────────────────────────────────────────────────────────


def ip_sources(path: str | Path) -> dict[str, Any]:
    """The sources of a packaged kernel: ``<build>/kernel_pkg/ip`` (an ``asp deploy
    build`` directory, or the ``ip`` directory itself): every ``src/*.sv`` in the order of
    the packaging's ``sources.txt``, the ``include/`` root, top ``op_krnl``-style name
    from ``build.json``."""
    p = Path(path).resolve()
    ip = p / "kernel_pkg" / "ip" if (p / "kernel_pkg" / "ip").is_dir() else p
    if not (ip / "src").is_dir():
        raise FitError(f"{path}: no packaged kernel (kernel_pkg/ip/src)")
    listed = ip.parent / "sources.txt"
    srcs = ([Path(s) for s in listed.read_text().split()] if listed.is_file() else [])
    srcs = [ip / "src" / s.name for s in srcs if (ip / "src" / s.name).is_file()] \
        or sorted((ip / "src").glob("*.sv"))
    build = ip.parent.parent / "build.json"
    name = json.loads(build.read_text()).get("name", "op_krnl") if build.is_file() \
        else "op_krnl"
    return {"top": name, "clk_port": "ap_clk", "sources": [str(s) for s in srcs],
            "include_dirs": [str(ip / "include")], "from": str(ip)}


# ── the run ──────────────────────────────────────────────────────────────────────────────


def run(kernel: dict[str, Any], workdir: str | Path, *, clk_mhz: float,
        region: dict[str, Any] | None, budget_s: float = DEFAULT_BUDGET_S,
        part: str | None = None, uncertainty_ns: float | None = None) -> dict[str, Any]:
    """Synthesize, place and route ``kernel`` in ``region`` (None: unconfined), at most
    ``budget_s`` seconds of Vivado; then read everything (:func:`read_run`)."""
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import load_site, tool_path
    from agentsparse.hwtools.slots import vendor_slot
    from agentsparse.results import pkgsrc

    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for stale in [*work.glob("*.rpt"), *work.glob("phys/*"), *work.glob("*_clocks.txt"),
                  work / "fit_seconds.txt"]:
        if stale.is_file():
            stale.unlink()
    exe = tool_path("vivado")
    if exe is None:
        raise FitError("vivado not found (PATH or site config): asp fit needs Vivado")
    part = part or (region or {}).get("part") or load_site().get("part")
    if not part:
        raise FitError("no FPGA part (site config 'part')")
    unc = uncertainty_ns if uncertainty_ns is not None else \
        (region or {}).get("clock_uncertainty_ns") or 0.0
    period = round(1000.0 / clk_mhz, 3)
    rtcl = region_tcl(region, work / "region.tcl") if region else None
    where = str(rtcl) if rtcl else "-"
    pkgsrc.use([Path(s) for s in kernel["sources"]])
    args = [str(work), kernel["top"], kernel["clk_port"], f"{period:.3f}", f"{unc:g}", part,
            ",".join(kernel.get("include_dirs") or []) or "-", "-",
            where, *kernel["sources"]]
    with vendor_slot("vivado", kind="impl"):
        t0 = time.monotonic()
        r = launch.vivado(FIT_TCL, args, log=work / "vivado.log", exe=exe, cwd=work,
                          timeout=budget_s)
        wall = time.monotonic() - t0
    log = (work / "vivado.log").read_text(errors="replace") if (work / "vivado.log").is_file() \
        else (r.output if r.ran else "")
    res = read_run(work, log)
    res["log_text"] = "\n".join(ln for ln in log.splitlines() if ln.startswith("ERROR"))
    res.update(top=kernel["top"], kernel_from=kernel.get("from"), clk_mhz=clk_mhz,
               period_ns=period, uncertainty_ns=unc, part=part, workdir=str(work),
               wall_seconds=round(wall, 1), budget_s=budget_s, timed_out=bool(r.timed_out),
               region=_region_label(region),
               vivado_version=vivado._log_version(log))
    killed = vivado.killed_note(getattr(r, "returncode", None))
    if killed:
        res["killed"] = killed
    if not res["stage"]:
        errs = [ln for ln in log.splitlines() if ln.startswith("ERROR")][:10]
        res["error"] = killed or "; ".join(errs) or r.why() or \
            "vivado stopped before synthesis ended"
    from . import fitwarn

    lut = (res.get("synth_utilization") or {}).get("lut")
    res["warnings"] = fitwarn.warnings(work, lut=lut if isinstance(lut, int) else None,
                                       region=region, harness="operator")
    res["verdict"] = verdict(res)
    return res


def _region_label(region: dict[str, Any] | None) -> str:
    if not region:
        return "unconfined"
    held = len(region.get("prohibit") or [])
    return f"{region.get('pblock', 'region')} (the platform holds {held} of its sites; its " \
        "RAM/DSP sites prohibited)"


STAGES = ("synth", "placed", "routed", "done")
#: what each stage marker of fit_ooc.tcl says was finished
STAGE_TEXT = {"synth": "synthesis finished", "placed": "placement finished",
              "routed": "routing finished", "done": "routed, physical reports written"}


def read_run(work: Path, log: str) -> dict[str, Any]:
    """Everything a fit run left: the stage it reached, the log's placement and routing
    messages, reports by stage, the physical picture."""
    stage = None
    for s, marker in (("synth", "AGENTSPARSE_FIT_SYNTH"), ("placed", "AGENTSPARSE_FIT_PLACED"),
                      ("routed", "AGENTSPARSE_FIT_ROUTED"), ("done", "AGENTSPARSE_FIT_DONE")):
        if re.search(rf"^{marker}\b", log, re.M):  # not Vivado's echo of the Tcl
            stage = s
    out: dict[str, Any] = {"stage": stage, "log": fitparse.run_log(log)}
    cmds = re.findall(r"^Command: (\w+)", log, re.M)  # the last Vivado command started
    out["last_command"] = cmds[-1] if cmds else None

    def rpt(name: str) -> str:
        f = work / name
        return f.read_text(errors="replace") if f.is_file() else ""

    if rpt("synth_utilization.rpt"):
        out["synth_utilization"] = vivado.parse_utilization(rpt("synth_utilization.rpt"))
    if rpt("place_timing_summary.rpt"):
        out["place_timing"] = vivado.parse_timing_summary(rpt("place_timing_summary.rpt"))
    if rpt("place_congestion.rpt"):
        out["place_congestion"] = fitparse.congestion_report(rpt("place_congestion.rpt"))
    if rpt("place_pblock_utilization.rpt"):
        out["region_use"] = pblock_use(rpt("place_pblock_utilization.rpt"))
    if rpt("route_timing_summary.rpt"):
        out["route_timing"] = vivado.parse_timing_summary(rpt("route_timing_summary.rpt"))
    for pre in ("synth", "route"):  # the latest stage with a reading (asp_clocks.tcl)
        if not rpt(f"{pre}_timing_summary.rpt") and not (work / f"{pre}_clocks.txt").is_file():
            continue
        cover = vivado.clock_reading(work, pre, rpt(f"{pre}_timing_summary.rpt"), log)
        if cover["clock_coverage"]["ok"] is not None or cover["clock_reading_due"] \
                or "clock_coverage" not in out:  # the later stage's attempt decides
            out["clock_coverage"] = cover["clock_coverage"]
    if (work / "route_paths.rpt").is_file():
        e = explain.analyse(work / "route_paths.rpt", None, work / "route_timing_summary.rpt",
                            work / "route_utilization_hier.rpt", limit=200, prefix="")
        out["paths"] = {"groups": {k: v[:15] for k, v in e["groups"].items()},
                        "worst": e["paths"][:10], "hierarchy": e["hierarchy"][:20]}
    phys = work / "phys"
    if phys.is_dir():
        scope = (phys / "phys_scope.txt").read_text().strip() \
            if (phys / "phys_scope.txt").is_file() else ""
        out["phys"] = read_phys(phys, scope)
        out["phys"]["failed_sections"] = failed_sections(work / "vivado.log")
    return out


def pblock_use(text: str) -> dict[str, Any]:
    """``report_utilization -pblocks``: per resource (``lut``, ``ff``, ``lut_as_memory``,
    ``bram_tiles``, ``dsp``, ``clb``) the used, prohibited and available counts and the
    utilization in the pblock, from the columns its header names (Vivado: Site Type,
    Parent, Child, Non-Assigned, Used, Fixed, Prohibited, Available, Util%)."""
    keys = {"CLB LUTs": "lut", "CLB Registers": "ff", "LUT as Memory": "lut_as_memory",
            "Block RAM Tile": "bram_tiles", "DSPs": "dsp", "CLB": "clb", "URAM": "uram"}
    out: dict[str, Any] = {}
    header: list[str] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Site Type":
            header = cells
            continue
        if not header or len(cells) != len(header):
            continue
        key = keys.get(cells[0].rstrip("*").strip())
        if key is None or key in out:
            continue
        row = dict(zip(header, cells, strict=True))
        out[key] = {k.lower().rstrip("%").replace("util", "util_pct"): fitparse._num(v)
                    for k, v in row.items() if k in ("Used", "Prohibited", "Available",
                                                     "Util%")}
    return out


def read_phys(d: Path, scope: str = "", depth: int = 4) -> dict[str, Any]:
    """The physical picture ``fit_phys.tcl`` wrote into ``d`` (``depth``: the levels of
    the failing-endpoint table)."""
    def text(name: str) -> str:
        f = d / name
        return f.read_text(errors="replace") if f.is_file() else ""

    regions = fitparse.regions(d / "phys_regions.tsv")
    pbl = []
    for row in fitparse._tsv(d / "phys_pblocks.tsv"):
        if len(row) >= 4:
            pbl.append({"name": row[0], "parent": row[1], "cells": int(row[2] or 0),
                        "ranges": row[3].split()})
    out = {"regions": regions, "pblocks": pbl,
           "congestion": fitparse.congestion_report(text("phys_congestion.rpt")),
           "complexity": fitparse.complexity(text("phys_complexity.rpt")),
           "route_status": fitparse.route_status(text("phys_route_status.rpt")),
           "unrouted": fitparse.unrouted(d / "phys_unrouted.txt", scope),
           "fanout": fitparse.fanout(d / "phys_fanout.tsv"),
           "windows": fitparse.windows(d / "phys_windows.tsv"),
           "bbox": text("phys_bbox.txt").strip()}
    if (d / "phys_failing.tsv").is_file():
        out["failing"] = fitparse.failing(d / "phys_failing.tsv", scope, depth)
    if (d / "phys_other_sites.tsv").is_file():
        out["other_sites"] = fitparse.other_sites(d / "phys_other_sites.tsv")
    out["footprint"] = footprint(regions)
    return out


def footprint(regions: dict[str, dict[str, Any]], share: float = 0.01) -> dict[str, Any]:
    """The clock regions holding at least ``share`` of the scope's LUTs, and in them: the
    scope's cells by class and the LUT positions, slices, RAM and DSP sites it occupies;
    everyone else's; the slice capacity (8 LUT per slice); the occupied share of LUT
    positions and slices; the scope's share of what the others leave."""
    def lut_of(r: dict[str, int]) -> int:
        return r.get("lut_bels") or sum(r.get(c, 0) for c in ("lut", "lutram", "srl"))

    luts = {cr: lut_of(r["scope"]) for cr, r in regions.items()}
    total = sum(luts.values()) or 1
    used = sorted((cr for cr, n in luts.items() if n >= share * total), key=_cr_key)
    agg: dict[str, Any] = {"regions": used, "slrs": sorted({regions[c]["slr"] for c in used})}
    for who in ("scope", "other"):
        keys = {k for cr in used for k in regions[cr][who]}
        agg[who] = {k: sum(regions[cr][who].get(k, 0) for cr in used) for k in sorted(keys)}
        for c in fitparse.CLASSES:
            agg[who].setdefault(c, 0)
    sites = {k: sum(regions[cr]["sites"].get(k, 0) for cr in used)
             for k in ("SLICEL", "SLICEM", "RAMB36", "DSP48E2", "URAM288", "dynamic_slices",
                       "slices_used")}
    agg["sites"] = sites
    slices = sites["SLICEL"] + sites["SLICEM"]
    cap = 8 * slices
    s_lut, o_lut = lut_of(agg["scope"]), lut_of(agg["other"])
    agg["lut_capacity"] = cap
    agg["scope_lut"] = s_lut
    agg["other_lut"] = o_lut
    agg["scope_share_of_free"] = round(s_lut / (cap - o_lut), 4) if cap > o_lut else None
    agg["lut_density"] = round((s_lut + o_lut) / cap, 4) if cap else None
    # the kernel's own LUT over the same capacity: asp fit's region use (its fit has no
    # platform logic, so there it equals lut_density); in a link it leaves the others out
    agg["kernel_density"] = round(s_lut / cap, 4) if cap else None
    used_slices = sum(regions[cr]["sites"].get("slices_used", 0) for cr in used)
    agg["slice_density"] = round(used_slices / slices, 4) if slices and used_slices else None
    agg["ff_density"] = round((agg["scope"]["ff"] + agg["other"]["ff"]) / (2 * cap), 4) \
        if cap else None
    agg["scope_lut_in_footprint"] = round(s_lut / total, 4)
    return agg


def _cr_key(cr: str) -> tuple[int, int]:
    m = re.match(r"X(\d+)Y(\d+)", cr)
    return (int(m.group(2)), int(m.group(1))) if m else (0, 0)


# ── the verdict ──────────────────────────────────────────────────────────────────────────


def achievable_mhz(period_ns: float, wns_ns: float | None, target_mhz: float) -> float | None:
    """The clock a routed WNS allows: ``1000 / (period - WNS)`` (how v++ scales a kernel
    clock that misses), never above the target."""
    if wns_ns is None:
        return None
    if wns_ns >= 0:
        return target_mhz
    return round(min(target_mhz, 1000.0 / (period_ns - wns_ns)), 1)


def verdict(res: dict[str, Any]) -> dict[str, Any]:
    """Routed or not, at what clock, how congested, with the calibration's error."""
    log = res.get("log") or {}
    rt = res.get("route_timing") or {}
    pt = res.get("place_timing") or {}
    routed = log.get("routed")
    level = log.get("max_router_level")
    wns = rt.get("wns_ns") if routed else None
    est_wns = pt.get("wns_ns")
    clk = achievable_mhz(res["period_ns"], wns, res["clk_mhz"]) if routed else None
    v: dict[str, Any] = {"routed": routed, "router_level": level,
                         "router_tiles_pct": log.get("router_tiles_pct"),
                         "overlaps_first": log.get("overlaps_first"),
                         "failed_signals": log.get("failed_signals"),
                         "wns_ns": wns, "place_wns_ns": est_wns, "clock_mhz": clk,
                         "lut": (res.get("synth_utilization") or {}).get("lut"),
                         "region_use": (((res.get("phys") or {}).get("footprint") or {})
                                        .get("lut_density"))}
    if res.get("stage") is None:
        v["call"] = "no result"
        v["why"] = res.get("error") or "Vivado did not finish synthesis"
        return v
    if res.get("killed") and res.get("stage") != "done":  # stopped by the host, not the design
        v["call"] = "no result"
        v["why"] = f"{res['killed']} (stage reached: {STAGE_TEXT.get(res['stage'])})"
        return v
    cover = res.get("clock_coverage") or {}
    if cover.get("ok") is False:  # a register no constrained clock reaches: WNS is partial
        v["call"] = "not timed"
        v["clock_mhz"] = None
        v["why"] = f"timing not verified: {cover['why']}"
        return v
    congested = level is not None and level >= 5
    if res.get("stage") == "synth" and res.get("timed_out"):
        # stopped before placement ended: routing never ran, so there is nothing to call
        v["call"] = "no verdict"
        v["why"] = (f"stopped by the budget of {res['budget_s'] / 60:.0f} min in "
                    f"{res.get('last_command') or 'placement'}: placement did not finish "
                    "and routing never started (--budget-min gives it longer)")
        return v
    if res.get("stage") == "synth" and not res.get("timed_out"):
        errs = re.findall(r"^ERROR: (.*)$", res.get("log_text", ""), re.M)
        v["call"] = "no result"
        v["why"] = "placement failed: " + ("; ".join(errs[:3]) or "see vivado.log")
        return v
    if routed is False:
        v["call"] = "does not route"
    elif routed is None:
        v["call"] = "at the edge" if congested or res.get("timed_out") else "not routed"
    elif wns is not None and wns < 0:
        v["call"] = "routes below the target clock" + (", congested" if congested else "")
    elif congested:
        v["call"] = "routes, congested"
    else:
        v["call"] = "fits"
    v["why"] = _why(res, v, congested)
    if cover.get("note"):  # readings that disagree, incomplete facts, or none at all
        v["why"] = "; ".join(x for x in (v["why"], cover["note"]) if x)
    if "clock check not finished" in str(cover.get("note")):
        v["clock_unverified"] = True  # the record is then not ok (fitcli.record)
    v.update(link_class(v, res["period_ns"], res["clk_mhz"]))
    v["calibration"] = calibration_note()
    return v


def _why(res: dict[str, Any], v: dict[str, Any], congested: bool) -> str:
    parts = []
    if v["routed"] is None and res.get("timed_out"):
        parts.append(f"route_design did not finish within the budget of "
                     f"{res['budget_s'] / 60:.0f} min")
    if v["router_level"] is not None:
        parts.append(f"router congestion level {v['router_level']}"
                     + (f" on {v['router_tiles_pct']} % of tiles"
                        if v.get("router_tiles_pct") is not None else "")
                     + (" (5 and above: routability and timing at risk)" if congested else ""))
    if v.get("overlaps_first"):
        parts.append(f"{v['overlaps_first']:,} node overlaps after the first routing pass")
    if v.get("failed_signals"):
        parts.append(f"{v['failed_signals']:,} signals unroutable")
    if v.get("wns_ns") is not None:
        parts.append(f"routed WNS {v['wns_ns']} ns at {res['clk_mhz']:g} MHz -> "
                     f"{v['clock_mhz']:g} MHz achievable")
    elif v.get("place_wns_ns") is not None:
        parts.append(f"placed (estimated) WNS {v['place_wns_ns']} ns")
    return "; ".join(parts)


def large_links_note() -> str:
    """What the calibration's linked kernels at or above :data:`FIT_LUT_THRESHOLD` did,
    counted (for the fit gate and asp next: the count, never one study's history)."""
    rows = [c for c in linked_rows() if c["lut"] >= FIT_LUT_THRESHOLD]
    return (f"of the {_count(rows)} calibration kernels of {FIT_LUT_THRESHOLD:,} LUT or more "
            f"that were linked, {_outcomes(rows)} (docs/fit.md)")


def linked_rows() -> list[dict[str, Any]]:
    """The calibration rows with a link (``fit_only`` rows are counted in no class)."""
    return [c for c in CALIBRATION if not c.get("fit_only")]


def calibration_note() -> str:
    """The calibration in one line: how many links it rests on and what the links of each
    class did (the rows are in :data:`CALIBRATION` and docs/fit.md, "Calibration")."""
    parts = []
    for cls in ("meets", "thin", "misses", "uncalibrated"):
        rows = [c for c in linked_rows() if row_class(c) == cls]
        if rows:
            parts.append(f"{_count(rows)} {cls} ({', '.join(c['name'] for c in rows)}): "
                         + _outcomes(rows))
    only = [c["name"] for c in CALIBRATION if c.get("fit_only")]
    return (f"rests on {_count(linked_rows())} links of operator-harness kernels at 300 MHz "
            "on the U280, one fit and one link each: " + "; ".join(parts)
            + (f"; fit-only rows (no link): {', '.join(only)}" if only else ""))


def _count(rows: list[Any]) -> str:
    return NUMBERS.get(len(rows), str(len(rows)))


def _met(c: dict[str, Any]) -> bool:
    return c["fit_wns_ns"] is not None and c["fit_wns_ns"] >= 0


def _in_bounds(use: float | None, level: int | None) -> bool:
    return use is not None and use <= MEETS_REGION_USE and \
        (level is None or level <= MEETS_ROUTER_LEVEL)


def _within(c: dict[str, Any]) -> bool:
    """A calibration fit that met its clock inside the region and router range counted
    (``meets`` or ``thin``)."""
    return _met(c) and _in_bounds(c["fit_region_use"], c["fit_level"])


def row_class(c: dict[str, Any]) -> str:
    """The class :func:`link_class` gives a calibration row's fit."""
    return link_class({"routed": True, "router_level": c["fit_level"], "lut": c["lut"],
                       "wns_ns": c["fit_wns_ns"], "region_use": c["fit_region_use"]},
                      1000.0 / c["fit_mhz"] if c["fit_mhz"] else 3.333, 300.0)["link_class"]


def _linked(c: dict[str, Any]) -> str:
    return f"{c['name']} {c['link_mhz']:g} MHz" if c["link_routed"] else f"{c['name']} no route"


def _outcome(c: dict[str, Any]) -> str:
    return f"at {c['link_mhz']:.0f} MHz" if c["link_routed"] else "did not route"


def _outcomes(rows: list[dict[str, Any]]) -> str:
    """What the links of ``rows`` did, counted: "three linked at 300 MHz and one at 260
    MHz", "both linked at 300 MHz", "one did not route"."""
    groups: dict[str, int] = {}
    for c in sorted(rows, key=lambda c: -(c["link_mhz"] or 0)):
        groups[_outcome(c)] = groups.get(_outcome(c), 0) + 1
    if len(groups) == 1:
        (what, n), = groups.items()
        many = "both" if n == 2 else "all" if n > 2 else "it"
        return f"{many} linked {what}" if what.startswith("at") else f"{many} {what}"
    out = []
    for i, (what, n) in enumerate(groups.items()):
        word = NUMBERS.get(n, str(n))
        if what.startswith("at"):
            out.append(f"{word} linked {what}" if i == 0 else f"{word} {what}")
        else:
            out.append(f"{word} {what}")
    return ", ".join(out[:-1]) + " and " + out[-1]


def _lut_band(rows: list[dict[str, Any]]) -> str:
    ks = sorted({round(c["lut"] / 1000) for c in rows})
    return f"{ks[0]}k" if len(ks) == 1 else (f"{ks[0]}k and {ks[1]}k" if len(ks) == 2
                                              else f"{ks[0]}k to {ks[-1]}k")


def _use_band(rows: list[dict[str, Any]]) -> str:
    lo = min(c["fit_region_use"] for c in rows)
    hi = max(c["fit_region_use"] for c in rows)
    return f"{100 * lo:.0f} to {100 * hi:.0f} %"


def _worse(missed: list[dict[str, Any]], detail: bool = False) -> str:
    """What the calibration's missed fits were followed by, counted: every calibration fit
    routed (``fit_mhz`` set), so it says nothing of a fit that did not route or ran out of
    budget."""
    worse = [c for c in missed if not c["link_routed"] or (c["link_mhz"] or 0) < c["fit_mhz"]]
    many = "both" if len(missed) == 2 else "all" if len(missed) > 2 else "the"
    unrouted = [c for c in linked_rows() if not c.get("fit_mhz")]
    return (f"{many} calibration fit{'s' if len(missed) > 1 else ''} that missed "
            f"({', '.join(c['name'] for c in missed)}) "
            + ("were" if len(worse) == len(missed) and len(missed) > 1 else
               "was" if len(worse) == len(missed) else
               f"{_count(worse)} of them were")
            + " followed by worse links"
            + (f" ({'; '.join(_linked(c) for c in missed)})" if detail else "")
            + ("; no calibration fit failed to route or ran out of budget" if not unrouted
               else ""))


def link_class(v: dict[str, Any], period_ns: float, target_mhz: float) -> dict[str, Any]:
    """What the calibration lets a fit say about the link (:data:`CALIBRATION`, linked
    rows only), counted on the kernels it rests on, never as a threshold:

    - ``meets``: met with at least :data:`MEETS_MARGIN_NS`: the small kernels that did so
      linked at the target clock; the link clock is given only when this kernel is no
      larger (LUT) and no more crowded (region use) than they were;
    - ``thin``: met inside the range counted with less: of the large kernels there some
      linked at the target clock and some below it; no link clock;
    - ``misses``: routed below the target clock, or not routed (failed, or not finished in
      the budget): every such fit was followed by a worse link; the fit's clock is an upper
      bound;
    - ``uncalibrated``: met beyond the region use (:data:`MEETS_REGION_USE`) or router
      level (:data:`MEETS_ROUTER_LEVEL`) counted, or region use unknown.

    ``v["lut"]``: the kernel's synthesized LUT (None: unknown, so no link clock)."""
    routed = v.get("routed")
    wns = v.get("wns_ns")
    use = v.get("region_use")
    level = v.get("router_level")
    lut = v.get("lut")
    rows = linked_rows()
    met = [c for c in rows if _met(c)]
    missed = [c for c in rows if not _met(c)]
    if routed is not True or wns is None or wns < 0:
        if routed is True:
            return {"link_class": "misses", "link_mhz": None,
                    "link_note": f"the fit missed the clock in the confined route; "
                    f"{_worse(missed, detail=True)}; the fit's clock is an upper bound, the "
                    "link's is not predicted"}
        what = "did not route" if routed is False else "did not finish routing"
        return {"link_class": "misses", "link_mhz": None,
                "link_note": f"the fit {what} in the confined route; no calibration fit did "
                "so, so the calibration says nothing of this link; the link's clock is not "
                "predicted"}
    inside = [c for c in met if _within(c)]
    router = (f"; router level {level}: Vivado warns of routability and timing there "
              "(Route 35-448)") if level is not None and level >= THIN_LEVEL else ""
    if _in_bounds(use, level):
        assert use is not None
        if wns >= MEETS_MARGIN_NS:
            small = [c for c in inside if c["fit_wns_ns"] >= MEETS_MARGIN_NS]
            basis = (f"{_count(small).capitalize()} kernels of {_lut_band(small)} LUT at "
                     f"{_use_band(small)} region use met in the fit and "
                     f"{_outcomes(small).replace('both linked', 'linked')}; that is the "
                     "whole basis")
            like = isinstance(lut, int | float) and lut <= max(c["lut"] for c in small) \
                and use <= max(c["fit_region_use"] for c in small)
            if like:
                note = f"The fit met {target_mhz:g} MHz. {basis}{router}"
                return {"link_class": "meets", "link_mhz": target_mhz,
                        "link_thin": bool(router), "link_note": note}
            size = f"{lut:,} LUT" if isinstance(lut, int | float) else "size unknown"
            note = (f"The fit met {target_mhz:g} MHz. {basis}. This kernel ({size}, "
                    f"{100 * use:.1f} % region use) is larger or more crowded than they "
                    f"were: treat the link clock as not predicted{router}")
            return {"link_class": "meets", "link_mhz": None, "link_thin": True,
                    "link_note": note}
        large = [c for c in inside if c["fit_wns_ns"] < MEETS_MARGIN_NS]
        note = (f"The fit met {target_mhz:g} MHz; of the {_count(large)} calibration kernels "
                f"of {_lut_band(large)} LUT that also met at {_use_band(large)} region use, "
                f"{_outcomes(large)}, and no fit quantity reliably told them apart. Treat "
                f"the link clock as not predicted; {_worse(missed)}{router}")
        return {"link_class": "thin", "link_mhz": None, "link_thin": True, "link_note": note}
    counted = max(c["fit_region_use"] for c in inside)
    why = ("region use unknown" if use is None else
           f"region use {100 * use:.1f} %, beyond the range counted for fits that met (up to "
           f"{100 * counted:.1f} %)" if use > MEETS_REGION_USE else
           f"router level {level}, beyond the range counted (up to {MEETS_ROUTER_LEVEL})")
    there = [c for c in met if not _within(c) and (
        (use is not None and use > MEETS_REGION_USE and c["fit_region_use"] > MEETS_REGION_USE)
        or (level is not None and level > MEETS_ROUTER_LEVEL
            and (c["fit_level"] or 0) > MEETS_ROUTER_LEVEL))]
    seen = ("; ".join(f"{c['name']} (fit met at {100 * c['fit_region_use']:.1f} %) linked "
                      + _outcome(c) for c in there))
    return {"link_class": "uncalibrated", "link_mhz": None,
            "link_note": f"The fit met {target_mhz:g} MHz with {why}: "
            + (f"the calibration counted {_count(there)} kernel{'s' if len(there) > 1 else ''}"
               f" that met there: {seen}" if there
               else "the calibration counted no kernel that met there")
            + f". Treat the link clock as not predicted; {_worse(missed)}"}


# ── where it sits in the flow ────────────────────────────────────────────────────────────


#: fit verdicts that are no evidence of a fit (a budget stop before placement, a design
#: with an untimed clock, a run the host stopped): their records leave a trace and open no
#: gate
NO_VERDICT_CALLS = ("no verdict", "not timed", "no result")


def fit_evidence(r: dict[str, Any]) -> bool:
    """A fit record (``route_fpga`` with ``params.fit``) that carries a verdict: not one of
    :data:`NO_VERDICT_CALLS` (``tools.fit_call``), not class ``none``."""
    t = r.get("tools") or {}
    return r.get("tier") == "route_fpga" and "fit" in (r.get("params") or {}) \
        and str(t.get("fit_class")) != "none" and str(t.get("fit_call")) not in NO_VERDICT_CALLS


def at_point(r: dict[str, Any], point: dict[str, Any] | None) -> bool:
    """The record was made at ``point`` (build parameters: name -> value): every name of
    the point the record's ``params`` hold has the point's value (None: any point)."""
    if not point:
        return True
    have = r.get("params") or {}
    return all(have[k] == v for k, v in point.items() if k in have)


def build_point(root: str | Path, values: dict[str, Any]) -> dict[str, Any]:
    """The build parameters of ``values`` (a study's effective parameters): every name but
    those a call carries at run time (``flow.params.per_call``), for :func:`at_point`."""
    from . import params

    calls = set(params.per_call(root, values))
    return {k: v for k, v in values.items() if k not in calls}


def status(root: str | Path, unit: str | None = None,
           point: dict[str, Any] | None = None) -> dict[str, Any]:
    """For ``asp next`` and ``asp deploy build``: the unit's LUT in its latest out-of-context
    synthesis record, whether that is above :data:`FIT_LUT_THRESHOLD`, and the latest fit
    record with a verdict (:func:`fit_evidence`) at ``point`` (the build's parameters;
    None: any) as ``fit``; ``unverdicted``: the latest fit record without one (a budget
    stop, an untimed clock), which is no evidence of a fit."""
    from agentsparse import results

    try:
        rows = results.active(results.load(root, check=False))
    except (OSError, ValueError):
        rows = []
    def held(r: dict[str, Any]) -> bool:  # a fit names its kernel's units (tools.fit_units)
        named = str((r.get("tools") or {}).get("fit_units") or "")
        return not unit or (unit in named.split(",") if named else r.get("unit") == unit)

    tried = [r for r in rows if r.get("tier") == "route_fpga"
             and "fit" in (r.get("params") or {}) and held(r) and at_point(r, point)]
    fits = [r for r in tried if fit_evidence(r)]
    if unit:
        rows = [r for r in rows if r.get("unit") == unit]
    synth = [r for r in rows if r.get("tier") in ("synth_fpga", "route_fpga") and r.get("ok")
             and "fit" not in (r.get("params") or {})
             and results.value(r, "lut") is not None and r.get("role") != "baseline"]
    lut = results.value(synth[-1], "lut") if synth else None
    last = fits[-1] if fits else None
    loose = [r for r in tried if not fit_evidence(r)]
    return {"lut": lut, "large": bool(lut and lut >= FIT_LUT_THRESHOLD),
            "threshold": FIT_LUT_THRESHOLD, "fit": last,
            "unverdicted": loose[-1] if loose and (not last or loose[-1] is tried[-1])
            else None,
            "fit_routed": results.value(last, "routed") if last else None,
            "fit_clock_mhz": results.value(last, "fit_clock_mhz") if last else None}


# ── the link side ────────────────────────────────────────────────────────────────────────


#: how many levels below the kernel the failing-endpoint table goes (``--depth``)
FAILING_DEPTH = 4


def instances_of_xclbin_xml(text: str) -> list[str]:
    """The compute-unit instance names of a v++ link's ``xclbin_orig.xml`` (``<kernel>``
    with ``<instance name=...>`` children; a kernel without one: its own name)."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    out: list[str] = []
    for k in root.iter("kernel"):
        insts = [i.get("name") for i in k.iter("instance") if i.get("name")]
        for n in insts or ([k.get("name")] if k.get("name") else []):
            if n not in out:
                out.append(n)
    return out


def instances_of_info(text: str) -> list[str]:
    """The ``Instance:`` names of an ``xclbinutil --info`` text (``*.xclbin.info``)."""
    out: list[str] = []
    for m in re.finditer(r"^Instance:\s*(\S+)", text, re.M):
        if m.group(1) not in out:
            out.append(m.group(1))
    return out


def kernel_instances(dcp: str | Path, xclbin: str | Path | None = None,
                     levels: int = 10) -> tuple[list[str], str | None]:
    """The compute-unit instance names of the link ``dcp`` belongs to, and where they were
    read: ``xclbin`` (``xclbinutil --info``) when given, else the link's own metadata,
    walking up from the checkpoint: ``int/xclbin_orig.xml`` of the link's temporary
    directory (``_x/link``), then a ``*.xclbin.info`` v++ wrote beside its output. A
    platform link names a kernel's cell ``level0_i/ulp/<instance>/inst``: our kernels'
    instance is ``<kernel>_1``, a framework's may be the kernel's own name (a TAPA link
    names its compute unit after the kernel)."""
    if xclbin is not None:
        from agentsparse.hwtools import xclbin as xb

        inf = xb.info(xclbin, digest=False)
        names = [i["name"] for k in inf.get("kernels") or [] for i in k.get("instances") or []]
        return names or [k["name"] for k in inf.get("kernels") or []], str(xclbin)
    here = Path(dcp).resolve().parent
    for _ in range(levels):
        xml = here / "int" / "xclbin_orig.xml"
        if xml.is_file():
            names = instances_of_xclbin_xml(xml.read_text(errors="replace"))
            if names:
                return names, str(xml)
        for info in sorted(here.glob("*.xclbin.info")):
            names = instances_of_info(info.read_text(errors="replace"))
            if names:
                return names, str(info)
        if here.parent == here:
            break
        here = here.parent
    return [], None


def scope_arg(scope: str, names: list[str]) -> str:
    """``fit_link.tcl``'s scope argument: a cell path as given (it holds a ``/``); a bare
    instance name, or the instances of the metadata for ``auto``, as ``auto:A,B``; plain
    ``auto`` when nothing names the kernel (the Tcl's fallback guess)."""
    if scope != "auto":
        return scope if "/" in scope else f"auto:{scope}"
    return f"auto:{','.join(names)}" if names else "auto"


def calibrate(dcp: str | Path, out: str | Path, *, scope: str = "auto",
              windows: list[tuple[int, int, int, int]] | None = None,
              timeout: float = 7200, xclbin: str | Path | None = None,
              depth: int = FAILING_DEPTH, log: str | Path | None = None) -> dict[str, Any]:
    """The physical picture of a link from its checkpoint: Vivado runs ``fit_link.tcl``
    in a host slot (minutes: opening a platform checkpoint is most of it), its reports are
    reused while the checkpoint is unchanged. The link's own log (``runme.log`` beside
    the checkpoint) gives the placer's and router's congestion, overlaps and failures.
    ``scope``: the kernel's cell (a path), a compute-unit instance name, or ``auto``: the
    instances the link's metadata names (:func:`kernel_instances`; ``xclbin`` to read them
    from a bitstream instead). ``depth``: levels of the failing-endpoint table."""
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path
    from agentsparse.hwtools.slots import vendor_slot

    dcp = Path(dcp).resolve()
    out = Path(out).resolve()
    if log is not None and not Path(log).is_file():
        raise FitError(f"--log {log}: no such log (the link's impl_1/runme.log)")
    # the link's own log: beside the checkpoint in impl_1; a checkpoint a link hook wrote
    # elsewhere (or one copied out) has none beside it, and --log names it
    runme = Path(log).resolve() if log is not None else dcp.parent / "runme.log"
    out.mkdir(parents=True, exist_ok=True)
    run_log = fitparse.run_log(runme.read_text(errors="replace")) if runme.is_file() else {}
    wins = windows if windows is not None else run_log.get("windows", [])[:4]
    names, names_from = kernel_instances(dcp, xclbin) if scope == "auto" else ([], None)
    arg = scope_arg(scope, names)
    key = {"dcp": str(dcp), "mtime": dcp.stat().st_mtime, "scope": arg,
           "windows": [list(w) for w in wins], "tcl": _tcl_digest()}
    stamp = out / "fit_link.json"
    fresh = stamp.is_file() and json.loads(stamp.read_text()) == key \
        and (out / "phys_regions.tsv").is_file()
    if not fresh:
        exe = tool_path("vivado")
        if exe is None:
            raise FitError("vivado not found: reading a checkpoint needs Vivado")
        wtxt = ";".join(",".join(str(c) for c in w) for w in wins) or "-"
        for stale in ("phys_scope.txt", "phys_scope_all.txt", "phys_scope_candidates.txt"):
            (out / stale).unlink(missing_ok=True)
        mem = checkpoint_mem_gb(dcp)  # a large foreign checkpoint needs more than impl's
        with vendor_slot("vivado", kind="impl", mem_gb=mem):  # a routed platform checkpoint
            r = launch.vivado(LINK_TCL, [str(dcp), str(out), arg, wtxt],
                              log=out / "vivado.log", exe=exe, cwd=out, timeout=timeout)
        # a marker on a line of its own: Vivado echoes the sourced Tcl (`puts "..."`)
        if re.search(r"^AGENTSPARSE_FIT_LINK_NOSCOPE\b", r.output, re.M):
            cands = (out / "phys_scope_candidates.txt").read_text().split() \
                if (out / "phys_scope_candidates.txt").is_file() else []
            kernels = [c for c in cands if not _platform_block(c)]
            raise FitError(
                f"no kernel cell for scope {arg!r} in {dcp.name}"
                + (f" (instances named by {names_from}: {', '.join(names)})" if names else
                   " (no xclbin metadata beside the checkpoint: --xclbin FILE names it)")
                + f"; children of level0_i/ulp that are no platform block: "
                f"{', '.join(kernels) or 'none'}; give --scope <cell or instance>")
        if not re.search(r"^AGENTSPARSE_FIT_LINK_DONE\s*$", r.output, re.M):
            raise FitError(f"Vivado could not read {dcp}: "
                           f"{vivado.killed_note(r.returncode, mem) or r.why() or r.tail(8)}")
        stamp.write_text(json.dumps(key) + "\n")
    scope_name = (out / "phys_scope.txt").read_text().strip()
    phys = read_phys(out, scope_name, depth=depth)
    phys["failed_sections"] = failed_sections(out / "vivado.log")
    allf = out / "phys_scope_all.txt"
    others = [c for c in allf.read_text().split() if c != scope_name] if allf.is_file() else []
    phys.update(dcp=str(dcp), scope=scope_name, log=run_log,
                log_file=str(runme) if runme.is_file() else None, log_looked=str(runme),
                part=_part(out / "vivado.log"),
                scope_from=(f"instances {', '.join(names)} ({names_from})" if names else
                            "given" if scope != "auto" else "guessed: the one *_1 child of "
                            "level0_i/ulp that is no platform block (no metadata found)"),
                other_kernels=others)
    # the link's own reports: beside the checkpoint, else beside the given runme.log (a
    # checkpoint a hook wrote elsewhere)
    impl_dir = dcp.parent
    if log is not None and not list(dcp.parent.glob("*timing_summary_routed.rpt")):
        impl_dir = runme.parent
    phys["reports_from"] = str(impl_dir)
    phys["clock_uncertainty_ns"] = _uncertainty(impl_dir)
    phys["routed_timing"] = routed_timing(impl_dir)
    lc = vivado.link_clocks(impl_dir)
    kc = vivado.kernel_clock(lc["clocks"]) if lc["clocks"] else None
    if kc:
        phys["requested_mhz"], phys["achieved_mhz"] = kc["requested_mhz"], kc["achieved_mhz"]
    return phys


def _tcl_digest() -> str:
    """The Tcl a link reading runs (a changed script reads the checkpoint again)."""
    import hashlib

    h = hashlib.sha256()
    for f in (LINK_TCL, TCL_DIR / "fit_phys.tcl", TCL_DIR / "fit_scope.tcl"):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


#: the Alveo shells' platform blocks below level0_i/ulp (``fit_scope.tcl``'s list)
PLATFORM_BLOCKS = ("hmss_", "ii_level", "memory_subsystem", "ulp_ucs", "ulp_cmp", "axi_",
                   "regslice", "xbar", "slr", "ss_", "blp_")


def _platform_block(cell: str) -> bool:
    return cell.rsplit("/", 1)[-1].startswith(PLATFORM_BLOCKS)


def failed_sections(log: Path) -> list[str]:
    """The physical reports fit_phys.tcl could not write (``AGENTSPARSE_PHYS_FAILED``)."""
    text = log.read_text(errors="replace") if log.is_file() else ""
    return [ln.split(" ", 1)[1] for ln in text.splitlines()
            if ln.startswith("AGENTSPARSE_PHYS_FAILED ")]


def _part(log: Path) -> str | None:
    text = log.read_text(errors="replace") if log.is_file() else ""
    m = re.search(r"\b(xc\w+-\w+-\w+-\w)\b", text)
    return m.group(1) if m else None


def routed_timing(impl_dir: Path) -> dict[str, Any] | None:
    """The link's routed WNS as its own routed timing summary gives it (the report beside
    the checkpoint, the one ``asp deploy status`` reads): the signoff timing of the routed
    design. The router's last ``Estimated Timing Summary`` (Route 35-57, ``runme.log``) is
    the router's estimate before that and differs by some picoseconds."""
    for f in sorted(impl_dir.glob("*timing_summary_routed.rpt")):
        t = vivado.parse_timing_summary(f.read_text(errors="replace"))
        if t.get("wns_ns") is not None:
            return {**t, "source": f.name}
    return None


def _uncertainty(impl_dir: Path, clock: str = "clk_kernel_00") -> float | None:
    """The kernel clock's setup uncertainty in the link's routed timing summary: the
    first path report timed on ``clock`` (other clocks have their own)."""
    for f in sorted(impl_dir.glob("*timing_summary_routed.rpt")):
        for block in f.read_text(errors="replace").split("\nSlack")[1:]:
            req = re.search(r"Requirement:.*", block)
            m = re.search(r"Clock Uncertainty:\s+([\d.]+)ns", block)
            if req and clock in req.group(0) and m:
                return float(m.group(1))
    return None


# ── text ─────────────────────────────────────────────────────────────────────────────────


def _n(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1000 else f"{v:,.0f}"
    return f"{v:,}" if isinstance(v, int) else str(v)


def render_footprint(fp: dict[str, Any]) -> list[str]:
    """The footprint in three lines. RAM and DSP are counted by the sites taken (a
    DSP48E2 is eight primitives on one site: the cell count read 2,592 for 324 DSPs)."""
    s, o = fp["scope"], fp["other"]
    return [f"  clock regions holding >= 1 % of the kernel's LUTs: {len(fp['regions'])} "
            f"({', '.join(fp['regions'])}) in {', '.join(fp['slrs'])}; "
            f"{_pct(fp['scope_lut_in_footprint'])} of its LUTs",
            f"  there: the kernel's LUT {_n(fp['scope_lut'])} (LUTRAM {_n(s['lutram'])}, SRL "
            f"{_n(s['srl'])}), FF {_n(s['ff'])}, RAMB sites {_n(s.get('bram_sites', s['bram']))}, "
            f"DSP sites {_n(s.get('dsp_sites', s['dsp']))}; "
            f"everyone else's LUT {_n(fp['other_lut'])}, FF {_n(o['ff'])}",
            f"  LUT positions there {_n(fp['lut_capacity'])}: the kernel's LUT take "
            f"{_pct(fp.get('kernel_density', _kernel_density(fp)))} (asp fit's region use, "
            "the scale its calibration counts on)",
            f"  all logic there (the kernel's and everyone else's): "
            f"{_pct(fp['lut_density'])} of the LUT positions, "
            f"{_pct(fp.get('slice_density'))} of the slices, {_pct(fp['ff_density'])} of the "
            f"FF; the kernel's LUT take {_pct(fp['scope_share_of_free'])} of the LUT "
            "positions the others leave (neither is on asp fit's scale)"]


def _kernel_density(fp: dict[str, Any]) -> float | None:
    """``kernel_density`` of a footprint stored before it was kept."""
    cap = fp.get("lut_capacity")
    return round(fp["scope_lut"] / cap, 4) if cap and fp.get("scope_lut") is not None \
        else None


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def render_run(res: dict[str, Any]) -> list[str]:
    v = res.get("verdict") or {}
    lines = [f"asp fit: {res['top']} at {res['clk_mhz']:g} MHz in {res['region']} on "
             f"{res['part']} (clock uncertainty {res['uncertainty_ns']} ns)",
             f"  stage reached: {STAGE_TEXT.get(res.get('stage'), 'none')} in "
             f"{res['wall_seconds']:.0f} s"
             + (f" (stopped by the budget of {res['budget_s'] / 60:.0f} min"
                + (f" in {res['last_command']}" if res.get("last_command") else "") + ")"
                if res.get("timed_out") else "")]
    u = res.get("synth_utilization") or {}
    if u:
        lines.append(f"  synthesized: LUT {_n(u.get('lut'))} FF {_n(u.get('ff'))} LUTRAM "
                     f"{_n(u.get('lut_as_memory'))} BRAM {_n(u.get('bram_tiles'))} "
                     f"DSP {_n(u.get('dsp'))}")
    lg = res.get("log") or {}
    rc = lg.get("router_congestion")
    if rc:
        lines.append("  router's initial congestion (level / % of tiles), global long short:")
        for d in fitparse.DIRECTIONS:
            if d in rc:
                lines.append(f"    {d:<5} " + "  ".join(
                    f"{rc[d][k]['level']}/{rc[d][k]['tiles_pct']}" for k in fitparse.KINDS))
    phys = res.get("phys") or {}
    if phys.get("footprint", {}).get("regions"):
        lines.append("Region use (routed):")
        lines += render_footprint(phys["footprint"])
    paths = res.get("paths") or {}
    mods = (paths.get("groups") or {}).get("module") or []
    if mods:
        lines.append("Worst paths by module holding the endpoint:")
        for r in mods[:8]:
            lines.append(f"  {r['name']:<50} {r['paths']:>4} paths {r['failing']:>4} failing "
                         f"worst {r['worst_slack_ns']:+.3f} ns")
    fo = phys.get("fanout") or []
    if fo:
        lines.append("Widest nets:")
        for f in fo[:6]:
            lines.append(f"  fan-out {f['fanout']:>6} over {f['regions']} clock regions: "
                         f"{f['net']}")
    for w in res.get("warnings") or []:
        lines.append(f"  {w}")
    lines.append(f"VERDICT: {v.get('call', '-').upper()}" +
                 (f", {v['clock_mhz']:g} MHz" if v.get("clock_mhz") else "") +
                 (f" ({v['why']})" if v.get("why") else ""))
    if v.get("link_note"):
        lines.append(f"  IN A LINK ({v['link_class']}): {v['link_note']}")
    if v.get("calibration"):
        lines.append(f"  calibration (docs/fit.md): {v['calibration']}")
    return lines


def render_link(phys: dict[str, Any]) -> list[str]:
    lg = phys.get("log") or {}
    lines = [f"asp fit link: {phys['dcp']}",
             f"  kernel instance {phys['scope']}"
             + (f" ({phys['scope_from']})" if phys.get("scope_from") else "")]
    if phys.get("other_kernels"):
        lines.append(f"  other compute units (not read; --scope names one): "
                     f"{', '.join(phys['other_kernels'])}")
    for f in phys.get("failed_sections") or []:
        lines.append(f"  NOTE: report not written: {f}")
    if phys.get("achieved_mhz"):
        lines.append(f"  kernel clock: requested {phys.get('requested_mhz')} MHz, achieved "
                     f"{phys['achieved_mhz']} MHz")
    lines += _render_route_state(phys, lg)
    rt = phys.get("routed_timing") or {}
    if rt.get("wns_ns") is not None:
        lines.append(f"  routed WNS {rt['wns_ns']} ns, {_n(rt.get('failing_endpoints'))} of "
                     f"{_n(rt.get('total_endpoints'))} endpoints failing ({rt['source']}, the "
                     "link's own timing summary)"
                     + (f"; the router's last estimate (Route 35-57) was "
                        f"{lg['route_wns_ns']} ns" if lg.get("route_wns_ns") is not None
                        and lg["route_wns_ns"] != rt["wns_ns"] else ""))
    elif lg.get("route_wns_ns") is not None:
        lines.append(f"  routed WNS {lg['route_wns_ns']} ns: the router's last estimate "
                     "(Route 35-57, runme.log); no routed timing summary beside the checkpoint")
    if phys.get("footprint", {}).get("regions"):
        lines.append("Where the kernel sits:")
        lines += render_footprint(phys["footprint"])
    if phys.get("bbox"):
        lines.append(f"  slice bounding box: {phys['bbox']}")
    for sec in ("router", "placer"):
        rows = (phys.get("congestion") or {}).get(sec) or []
        if rows:
            lines.append(f"Congestion windows ({sec}), level and top cells:")
            for r in rows[:8]:
                cells = ", ".join(f"{explain._below(n, phys['scope'])} {p:g} %"
                                  for n, p in r["cells"][:3])
                lines.append(f"  {r['direction']:<5} {r['type']:<6} level {r['level']} "
                             f"{r['window']}: LUT {r['lut_pct']} %, LUTRAM {r['lutram_pct']} %;"
                             f" {cells}")
    un = phys.get("unrouted") or {}
    if un.get("total"):
        lines.append(f"Unrouted nets: {un['total']:,} " + str(un["by_status"]))
        for g, n in list(un["by_group"].items())[:8]:
            lines.append(f"  {n:>6}  {g}")
    for w in phys.get("windows") or []:
        tot = {g: sum(c.values()) for g, c in w["groups"].items()}
        top = sorted(tot.items(), key=lambda kv: -kv[1])[:6]
        lines.append(f"Cells in congestion window {w['window']} ({w['slices']} slices): "
                     + ", ".join(f"{g} {n}" for g, n in top))
    lines += render_failing(phys.get("failing") or {})
    fo = phys.get("fanout") or []
    if fo:
        lines.append("Widest nets of the kernel:")
        for f in fo[:8]:
            lines.append(f"  fan-out {f['fanout']:>6} over {f['regions']} clock regions "
                         f"({f['driver']}): {explain._below(f['net'], phys['scope'])}")
    return lines


def _render_route_state(phys: dict[str, Any], lg: dict[str, Any]) -> list[str]:
    """Routed or not, the router's congestion and the placed WNS: from the link's
    ``runme.log`` where it has them, the route state else from the checkpoint's own route
    status; what is unavailable is said with the reason, never printed as None."""
    log_file = phys.get("log_file") if "log_file" in phys else ("runme.log" if lg else None)
    rs = phys.get("route_status") or {}
    routable, full = rs.get("routable_nets"), rs.get("fully_routed_nets")
    errors, unrouted = rs.get("nets_with_routing_errors"), rs.get("unrouted_nets")
    if lg.get("routed") is not None:
        state = f"{'yes' if lg['routed'] else 'no'} (runme.log)"
    elif routable is not None and full is not None:
        done = full == routable and not errors and not unrouted
        state = (f"{'yes' if done else 'no'} (the checkpoint's route status: {full:,} of "
                 f"{routable:,} routable nets fully routed"
                 + (f", {errors:,} with routing errors" if errors else "")
                 + (f", {unrouted:,} unrouted" if unrouted else "") + ")")
    else:
        state = "unknown (no router summary in a runme.log, no route status read)"
    out = [f"  routed: {state}"]
    if not log_file:
        out.append(f"  the placer's and router's summaries (congestion level, overlaps, "
                   f"placed WNS): unavailable: no runme.log at {phys.get('log_looked')} (a "
                   "checkpoint a link hook wrote, or one copied out of impl_1, has none "
                   "beside it); --log <impl_1/runme.log> reads them")
        return out
    parts = []
    if lg.get("max_router_level") is not None:
        parts.append(f"router level {lg['max_router_level']}"
                     + (f" on {lg['router_tiles_pct']} % of tiles"
                        if lg.get("router_tiles_pct") is not None else ""))
    if lg.get("overlaps_first") is not None:
        parts.append(f"overlaps after the first pass {_n(lg['overlaps_first'])}")
    if lg.get("failed_signals") is not None:
        parts.append(f"unroutable {_n(lg['failed_signals'])}")
    parts.append(f"placed WNS {lg['place_wns_ns']} ns (placer's estimate)"
                 if lg.get("place_wns_ns") is not None else
                 f"placed WNS: not in {log_file} (no placer timing summary there)")
    out[0] += "; " + "; ".join(parts)
    return out


def render_failing(f: dict[str, Any], limit: int = 40) -> list[str]:
    """The failing-endpoint table (:func:`fitparse.failing`): one row per instance, its
    children indented below it while it holds a tenth of the failing endpoints."""
    if not f or not f.get("paths"):
        return ["Failing setup endpoints: none" + (f" (of {f['read']} paths read)"
                                                   if f.get("read") is not None else "")] \
            if f else []
    head = (f"Failing setup endpoints by instance: {f['paths']:,}"
            + (f" (the {f['limit']:,} worst read: there are more)" if f.get("truncated")
               else "") + f", worst {f['worst_ns']:+.3f} ns; by path group: "
            + ", ".join(f"{g} {n:,}" for g, n in list(f["groups"].items())[:4]))
    lines = [head, f"  {'endpoints':>9} {'worst ns':>8} {'cross SLR':>9} {'net share':>9} "
             f"{'levels':>6}  instance (below {f['scope'] or 'the top'})"]
    for r in f["rows"][:limit]:
        lines.append(f"  {r['endpoints']:>9,} {r['worst_ns']:>+8.3f} {r['slr_crossing']:>9,} "
                     f"{_pct(r['net_share']):>9} {r['levels_max']:>6}  "
                     f"{'  ' * (r['depth'] - 1)}{r['name']}")
    if len(f["rows"]) > limit:
        lines.append(f"  ... {len(f['rows']) - limit} more rows in link_phys.json")
    return lines


def math_level(size: int) -> int:
    return int(math.log2(size))
