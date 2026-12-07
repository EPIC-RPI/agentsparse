"""``asp floorplan calibrate``: the platform model of a (board, shell) and each task's
routed area, read by Vivado from any routed checkpoint of a link on that platform
(``hwtools/tcl/floorplan_calibrate.tcl``, in a host slot of the ``link`` kind: opening a
routed checkpoint of a large design peaked at 16.9 GB, above the ``impl`` kind's 16 GB).

The kernel is found as ``asp fit link`` finds it (the link's own metadata names the
compute unit; ``scope`` names it otherwise). Everything placed in the dynamic region that
is not under the kernel's cell counts as the platform's, other compute units included.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import FloorplanError
from . import platform as pm

TCL = Path(__file__).resolve().parent.parent / "hwtools" / "tcl" / "floorplan_calibrate.tcl"
REGIONS = "pblock_dynamic_SLR*"


OWN_FILES = ("floorplan_meta.tsv", "floorplan_pblocks.tsv", "floorplan_cr.tsv",
             "floorplan_tasks.rpt", "floorplan_scope_candidates.txt", "vivado.log")
SHELL_IN_INFO = re.compile(r"^\s*Platform VBNV:\s*(\S+)", re.M)
SHELL_IN_CMD = re.compile(r"--platform[ =](\S+?)(?:\.xpfm)?[\s\"]")


def shell_of_link(dcp: str | Path, levels: int = 10) -> str | None:
    """The Vitis platform (shell) a link checkpoint was built on, from the link's own files
    walking up from it: a ``*.xclbin.info`` (``Platform VBNV:``), else the v++ command line
    in ``_x/link/int/systemDiagramModel.json``; None when neither is found."""
    here = Path(dcp).resolve().parent
    for _ in range(levels):
        for info in sorted(here.glob("*.xclbin.info")):
            m = SHELL_IN_INFO.search(info.read_text(errors="replace"))
            if m:
                return m.group(1)
        for f in (here / "int" / "systemDiagramModel.json",
                  here / "_x" / "link" / "int" / "systemDiagramModel.json"):
            if f.is_file():
                m = SHELL_IN_CMD.search(f.read_text(errors="replace"))
                if m:
                    return Path(m.group(1)).name
        if here.parent == here:
            break
        here = here.parent
    return None


def run(dcp: str | Path, out: str | Path, *, scope: str = "auto",
        xclbin: str | Path | None = None, regions: str = REGIONS,
        shell: str | None = None, timeout: float = 7200) -> dict[str, Any]:
    """Run the Tcl on ``dcp`` into ``out`` and :func:`read` what it wrote. The Tcl's files
    of an earlier run in ``out`` are removed first (never read as this run's). ``shell``:
    the Vitis platform, default read from the link's files (:func:`shell_of_link`)."""
    from agentsparse.flow import fit
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path
    from agentsparse.hwtools.slots import vendor_slot

    dcp, out = Path(dcp).resolve(), Path(out).resolve()
    if not dcp.is_file():
        raise FloorplanError(f"no checkpoint {dcp}")
    shell = shell or shell_of_link(dcp)
    if not shell:
        raise FloorplanError(f"no shell (Vitis platform) named beside {dcp.name}: give "
                             "--shell <platform name, as v++ --platform takes it>")
    out.mkdir(parents=True, exist_ok=True)
    for name in OWN_FILES:
        (out / name).unlink(missing_ok=True)
    if scope == "-":
        arg, names, names_from = "-", [], None
    else:
        names, names_from = fit.kernel_instances(dcp, xclbin) if scope == "auto" else ([], None)
        arg = fit.scope_arg(scope, names)
    exe = tool_path("vivado")
    if exe is None:
        raise FloorplanError("vivado not found: reading a checkpoint needs Vivado (site "
                             "file tools.vivado)")
    # a routed checkpoint of a whole link (16.9 GB peak on a 679 MB one): the link kind,
    # its memory sized from the checkpoint as asp fit link sizes it
    with vendor_slot("vivado", kind="link", mem_gb=fit.checkpoint_mem_gb(dcp)):
        r = launch.vivado(TCL, [str(dcp), str(out), arg, regions, shell],
                          log=out / "vivado.log",
                          exe=exe, cwd=out, timeout=timeout)
    if re.search(r"^AGENTSPARSE_FLOORPLAN_NOSCOPE\b", r.output, re.M):
        cands = (out / "floorplan_scope_candidates.txt").read_text().split() \
            if (out / "floorplan_scope_candidates.txt").is_file() else []
        raise FloorplanError(f"no kernel cell for scope {arg!r} in {dcp.name}"
                             + (f" (instances named by {names_from}: {', '.join(names)})"
                                if names else "")
                             + f"; children of level0_i/ulp: {', '.join(cands) or 'none'}; "
                             "give --scope <cell or instance> (--scope - counts every "
                             "placed cell as the platform's)")
    failed = re.findall(r"^AGENTSPARSE_FLOORPLAN_FAILED (.*)$", r.output, re.M)
    if failed:
        raise FloorplanError(f"the calibration Tcl could not write: {'; '.join(failed)} "
                             f"({out / 'vivado.log'})")
    if not re.search(r"^AGENTSPARSE_FLOORPLAN_CAL_DONE\s*$", r.output, re.M):
        raise FloorplanError(f"Vivado could not read {dcp}: {r.why() or r.tail(8)}")
    res = read(out, source=str(dcp), shell=shell)
    res["uncertainty_ns"] = fit._uncertainty(dcp.parent)
    if res["uncertainty_ns"] is not None:
        res["platform"]["clock_uncertainty_ns"] = res["uncertainty_ns"]
    return res


def read(out: str | Path, *, source: str | None = None, shell: str | None = None,
         memory: dict[str, int] | None = None) -> dict[str, Any]:
    """The platform model and the task areas from the Tcl's files in ``out``. ``source``
    and ``shell`` default to what the Tcl recorded (``floorplan_meta.tsv``: the checkpoint
    it opened; the shell :func:`run` was given). Task areas are read only when the Tcl
    found a kernel cell, and then there must be some."""
    out = Path(out)
    crs = pm.parse_cr(out / "floorplan_cr.tsv")
    if not crs:
        raise FloorplanError(f"{out}: no clock regions in floorplan_cr.tsv")
    meta = pm.parse_meta(out / "floorplan_meta.tsv")
    source = source or meta.get("dcp")
    shell = shell or meta.get("shell")
    if not shell:
        raise FloorplanError(f"{out}: the reading names no shell (--shell)")
    model = pm.from_calibration(crs, pm.parse_pblocks(out / "floorplan_pblocks.tsv"),
                                part=meta.get("part"), shell=shell, source=source,
                                memory=memory)
    if not model["regions"]:
        raise FloorplanError(f"{out}: no dynamic region pblock holds a clock region (the "
                             f"--regions glob matched none)")
    rpt = out / "floorplan_tasks.rpt"
    tasks: dict[str, dict[str, int]] = {}
    if meta.get("scope"):
        if not rpt.is_file():
            raise FloorplanError(f"{out}: a kernel cell ({meta['scope']}) and no task report")
        tasks = pm.parse_tasks(rpt.read_text(errors="replace"))
        if not tasks:
            raise FloorplanError(f"0 task areas read below {meta['scope']} ({rpt}): a cell "
                                 "path without its /inst wrapper stops the depth-2 report "
                                 "at the wrapper")
    kernel = {k: sum(r["kernel"][k] for r in crs.values()) for k in pm.RESOURCES}
    return {"platform": model, "tasks": tasks, "scope": meta.get("scope") or None,
            "kernel_placed": kernel}


def render(res: dict[str, Any]) -> list[str]:
    model = res["platform"]
    free, sites, plat = pm.slr_free(model), pm.slr_sites(model), pm.slr_platform(model)
    regs = ", ".join(f"{n} ({r['pblock']})" for n, r in model["regions"].items())
    lines = [f"asp floorplan calibrate: {model.get('clock_regions_from')} ({model.get('part')}, "
             f"shell {model.get('shell')}), kernel "
             f"cell {res.get('scope') or 'none (every placed cell counted as the platform)'}",
             f"  dynamic regions: {regs}",
             f"  {'SLR':<4} {'sites LUT':>10} {'platform':>9} {'(cells)':>9} {'free LUT':>9} "
             f"{'free FF':>9} {'BRAM18':>7} {'URAM':>5} {'DSP':>5}"]
    cells: dict[int, int] = {}
    for r in (model.get("clock_regions") or {}).values():
        cells[r["slr"]] = cells.get(r["slr"], 0) + int(r.get("platform_lut_cells") or 0)
    for s in free:
        f = free[s]
        lines.append(f"  {s:<4} {sites[s]['LUT']:>10,} {plat[s]['LUT']:>9,} "
                     f"{cells.get(s, 0):>9,} {f['LUT']:>9,} {f['FF']:>9,} {f['BRAM']:>7,} "
                     f"{f['URAM']:>5,} {f['DSP']:>5,}")
    lines.append("  (platform: LUT positions its logic takes, the capacity's unit; cells: its "
                 "LUT cells, a fractured LUT's two halves counted twice)")
    tot = {k: sum(v[k] for v in free.values()) for k in pm.RESOURCES}
    lines.append(f"  all  free LUT {tot['LUT']:,}, FF {tot['FF']:,}, BRAM18 {tot['BRAM']:,}, "
                 f"URAM {tot['URAM']:,}, DSP {tot['DSP']:,}")
    if res.get("tasks"):
        lines.append(f"  routed areas of {len(res['tasks'])} instances below the kernel cell")
    if not model.get("memory"):
        lines.append("  NOTE: no memory map (--memory HBM=0,DDR[0]=0,...): solve needs the SLR "
                     "of each memory the connectivity binds")
    return lines


def write(res: dict[str, Any], out: Path, platform_file: Path | None = None) -> dict[str, Path]:
    """``platform.json`` (merged into ``platform_file`` when given) and ``tasks.json``."""
    pf = pm.save(res["platform"], platform_file or out / "platform.json",
                 merge_into=platform_file is not None)
    tf = out / "tasks.json"
    tf.write_text(json.dumps(res["tasks"], indent=1) + "\n")
    return {"platform": pf, "tasks": tf}
