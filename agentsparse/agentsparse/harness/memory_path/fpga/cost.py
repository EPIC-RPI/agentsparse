"""Per-unit cost inside a linked memory-path bitstream (``asp deploy cost``).

The routed full-device checkpoint the link keeps (``--save-temps``) is opened in Vivado
(``kernel_util.tcl``: about 10 minutes, through the host-wide vendor-job slots); the
hierarchical utilisation of the kernel instance gives each unit instance (``u_unit<k>`` =
``build.json`` unit k) and the wrapper (the kernel minus its units: control, datapath,
unit select). Recorded as ``cost`` records at tier ``fpga`` (the routed bitstream that ran
on the card): every unit asked for as ``candidate``, the pass-through (unit 0) as
``baseline`` with the candidates' params, the wrapper as ``baseline`` with variant
``wrapper`` and its own scope, so ``asp results vs-baseline --metric lut --tier fpga``
gives unit / pass-through inside the same kernel.

    costs = measure(build_dir)              # runs Vivado unless a report exists
    record(study_dir, build_info, costs)    # appends the records
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path
from agentsparse.hwtools.slots import vendor_slot
from agentsparse.hwtools.vivado import hier_table, parse_critical_path

HERE = Path(__file__).parent
KERNEL_UTIL_TCL = HERE / "kernel_util.tcl"
HIER_REPORT = "kernel_util_hier_routed.rpt"
WORST_PATH = "kernel_worst_path.rpt"
COLUMNS = {"Total LUTs": "lut", "LUTRAMs": "lut_as_memory", "SRLs": "srl", "FFs": "ff",
           "RAMB36": "ramb36", "RAMB18": "ramb18", "URAM": "uram", "DSP Blocks": "dsp"}
BASELINE_UNIT = "mp_passthrough"


def routed_checkpoint(build_dir: str | Path) -> Path | None:
    """The link's routed full-device checkpoint, if ``--save-temps`` kept it."""
    build = Path(build_dir)
    cands = sorted(build.glob("_x/link/vivado/vpl/prj/prj.runs/impl_1/*_routed.dcp"))
    pref = [c for c in cands if c.name == "level0_wrapper_routed.dcp"]
    return (pref or cands or [None])[0]


def parse_hierarchy(text: str) -> dict[str, dict[str, float]]:
    """Rows of ``report_utilization -hierarchical`` (``hwtools.vivado.hier_table``):
    instance name -> metrics (the first row of each name, so the top instance and its
    same-named wrapper collapse)."""
    rows: dict[str, dict[str, float]] = {}
    for _, name, _, cells in hier_table(text):
        if not name.startswith("("):
            rows.setdefault(name, columns_of(cells))
    return rows


def columns_of(cells: dict[str, str]) -> dict[str, float]:
    """The :data:`COLUMNS` of one hierarchy row as numbers (a cell that is no number: 0)."""
    return {key: float(cells[col]) if re.fullmatch(r"[\d.]+", cells[col]) else 0.0
            for col, key in COLUMNS.items() if col in cells}


def _metrics(v: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {k: int(v.get(k, 0)) for k in ("lut", "lut_as_memory", "ff", "uram",
                                                        "dsp")}
    out["bram_tiles"] = v.get("ramb36", 0) + v.get("ramb18", 0) / 2
    return out


def unit_costs(rows: dict[str, dict[str, float]], units: list[str]) -> dict[str, Any]:
    """``{"units": {name: metrics}, "kernel": metrics, "wrapper": metrics}`` from the
    hierarchy rows; the wrapper is the kernel minus the unit instances."""
    kernel = rows.get("inst")
    if kernel is None:
        raise ValueError("no kernel instance 'inst' in the utilisation hierarchy")
    per: dict[str, Any] = {}
    for k, unit in enumerate(units):
        row = rows.get(f"u_unit{k}")
        if row is None:
            raise ValueError(f"no instance u_unit{k} ({unit}) in the utilisation hierarchy")
        per[unit] = _metrics(row)
    km = _metrics(kernel)
    wrapper = {key: km[key] - sum(m[key] for m in per.values()) for key in km}
    return {"units": per, "kernel": km, "wrapper": wrapper}


def worst_slack(text: str) -> float | None:
    """The slack of the first path of a ``report_timing`` (``hwtools.vivado``)."""
    path = parse_critical_path(text)
    return path["slack_ns"] if path else None


def run_vivado(dcp: Path, out_dir: Path, cu_name: str, timeout: int = 7200) -> dict[str, Any]:
    """Open the routed checkpoint and write the kernel's reports into ``out_dir``."""
    vivado = tool_path("vivado")
    if not vivado:
        return {"ok": None, "skipped": "vivado not found (PATH or site config)"}
    out_dir.mkdir(parents=True, exist_ok=True)
    from agentsparse.flow.fit import checkpoint_mem_gb

    # a routed link checkpoint: the memory its size needs (as asp fit link), not impl's 16 GB
    with vendor_slot("vivado", kind="impl", mem_gb=checkpoint_mem_gb(dcp)):
        started = time.monotonic()
        proc = launch.vivado(KERNEL_UTIL_TCL, [str(dcp), str(out_dir), cu_name],
                             log=out_dir / "kernel_util.log", exe=vivado, cwd=out_dir,
                             timeout=timeout)
    ok = proc.returncode == 0 and (out_dir / HIER_REPORT).is_file()
    out: dict[str, Any] = {"ok": ok, "duration_s": round(time.monotonic() - started, 1)}
    if not ok:
        out["log_tail"] = "\n".join((proc.output or proc.why()).splitlines()[-30:])
    return out


def measure(build_dir: str | Path, build_info: dict[str, Any], *,
            dcp: str | Path | None = None, out_dir: str | Path | None = None,
            rerun: bool = False) -> dict[str, Any]:
    """Costs of every unit of the bitstream in ``build_dir`` (Vivado runs only when the
    reports are not there yet, or with ``rerun``)."""
    build = Path(build_dir)
    out = Path(out_dir or build / "cost")
    report = out / HIER_REPORT
    run: dict[str, Any] = {"ok": True, "reused": True}
    if rerun or not report.is_file():
        ckpt = Path(dcp) if dcp else routed_checkpoint(build)
        if ckpt is None or not ckpt.is_file():
            return {"ok": False, "error": f"no routed checkpoint under {build}/_x (the link "
                    "keeps it with --save-temps; pass --dcp)"}
        run = run_vivado(ckpt, out, f"{build_info['name']}_1")
        if not run.get("ok"):
            return run
    costs = unit_costs(parse_hierarchy(report.read_text(errors="replace")),
                       build_info["units"])
    wp = out / WORST_PATH
    costs["kernel"]["wns_ns"] = worst_slack(wp.read_text(errors="replace")) \
        if wp.is_file() else None
    costs.update(ok=True, report=str(report), run=run)
    return costs


def _clk_of(info: dict[str, Any]) -> float | None:
    raw = info.get("achieved_mhz")
    if raw is None and info.get("build_dir"):
        from . import build

        try:
            raw = build.status(info["build_dir"]).get("achieved_mhz")
        except (OSError, ValueError, KeyError):
            raw = None
    if raw is None:
        raw = info.get("clk_mhz")
    if raw is None:
        raw = (info.get("params") or {}).get("CLK_MHZ")
    return float(raw) if raw is not None else None


def cost_params(p: dict[str, Any], scope: str, clk_mhz: float | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"BEAT_W": p["BEAT_W"], "MAX_BURST": p["MAX_BURST"], "scope": scope}
    if p.get("OUT_BEATS", 1) != 1:
        out["OUT_BEATS"] = p["OUT_BEATS"]
    clk = clk_mhz if clk_mhz is not None else (float(p["CLK_MHZ"]) if "CLK_MHZ" in p else None)
    if clk is not None:
        out["clk_mhz"] = float(clk)
    return out


def record(study_dir: str | Path, build_info: dict[str, Any], costs: dict[str, Any], *,
           units: list[str] | None = None, tools: dict[str, str] | None = None
           ) -> list[dict[str, Any]]:
    """Append the cost records (module doc); returns them."""
    from agentsparse import results

    from ..records import HARNESS

    p = build_info["params"]
    clk = _clk_of(build_info)
    names = list(units or [u for u in build_info["units"] if u != BASELINE_UNIT])
    unknown = sorted(set(names) - set(costs["units"]))
    if unknown:
        raise ValueError(f"unit(s) {unknown} are not in this bitstream "
                         f"({build_info['units']})")
    kernel = build_info["name"]
    xclbin = Path(build_info.get("xclbin", f"{kernel}.xclbin")).name
    tools = {"vivado": "routed checkpoint, report_utilization", "bitstream": xclbin,
             **(tools or {})}
    arts = [costs["report"]]
    where = f"inside the routed kernel {kernel} ({xclbin}; units {build_info['units']})"
    out = []
    # the build's study parameters (a --set point of the study) are the units' point too,
    # as its card runs record them (cost records once dropped them)
    unit_params = {**cost_params(p, "unit", clk), **(build_info.get("study_params") or {})}
    for name in names:
        out.append(results.record(
            study_dir, link="cost", tier="fpga", role="candidate", params=unit_params,
            metrics=costs["units"][name], tools=tools, unit=name, harness=HARNESS,
            artifacts=arts, note=f"unit instance {where}"))
    if BASELINE_UNIT in costs["units"] and names:
        out.append(results.record(
            study_dir, link="cost", tier="fpga", role="baseline", params=unit_params,
            metrics=costs["units"][BASELINE_UNIT], tools=tools, unit=BASELINE_UNIT,
            harness=HARNESS, artifacts=arts,
            note=f"pass-through instance {where}; stands for {names}"))
    out.append(results.record(
        study_dir, link="cost", tier="fpga", role="baseline", variant="wrapper",
        params=cost_params(p, "wrapper", clk), metrics=costs["wrapper"], tools=tools,
        unit=kernel, harness=HARNESS, artifacts=arts,
        note=f"harness wrapper (kernel minus its units) {where}; kernel total "
             f"{costs['kernel']['lut']} LUT / {costs['kernel']['ff']} FF, worst kernel "
             f"path slack {costs['kernel'].get('wns_ns')} ns"))
    for rec in out:
        results.append(study_dir, rec)
    return out
