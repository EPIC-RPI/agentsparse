"""``asp synth explain``: what limits the clock and where the area goes, from the reports
of the last out-of-context Vivado run (the FPGA side of ``asp asic explain``).

It reads, without running Vivado again, ``build/<point>/synth/[<unit>/]vivado/``:
``<stage>_paths.rpt`` (``report_timing -max_paths 50 -nworst 1 -unique_pins``: the worst
path to each of 50 distinct endpoint pins, written by every run since this command
exists; an older run has only the three paths of ``<stage>_critical_paths.rpt``, which is
then read and said), ``<stage>_timing_summary.rpt`` and ``<stage>_utilization_hier.rpt``.

- **Paths by top-level instance and by endpoint register.** An endpoint is the cell the
  path ends at (a register, a DSP or a RAM), its pin and bit dropped and generate
  indices folded (``u_dot/gen_q[*].u_mac/g_lane[*].acc_d0``), so 32 lanes of one MAC are
  one row. Each row: paths, failing paths, worst slack, logic and route delay of the worst
  path and their mean shares, logic levels, the sources seen.
- **The worst paths** one per line: slack, source cell -> endpoint cell, levels, logic and
  route delay.
- **Hierarchical shares**: every instance two levels deep with its LUT, FF, BRAM tiles and
  DSP and their share of the top's (``report_utilization -hierarchical`` of the same run).

Out of context, before placement (``synth``) the route delays are Vivado's estimates;
``--stage impl`` reads the routed reports of ``asp synth --impl``.

``--from-link`` reads a platform link instead: setup paths only (a timing summary also
lists hold paths), sorted by slack with the failing ones first; the paths grouped by the
module holding the endpoint below the kernel instance (``level0_i/ulp/<kernel>_1/inst``)
with the widest net on the data path (fan-out) and the paths crossing an SLR; the clock
the design was routed at and, from the link's ``.xclbin.info`` or log, the clock v++ gave
the bitstream (it scales a kernel clock down when routed timing fails).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from agentsparse.hwtools import vivado
from agentsparse.study import build_root

RESOURCES = ("lut", "ff", "bram_tiles", "dsp")


def _cell(pin: str | None) -> str:
    """The cell a timing pin belongs to: ``a/b/x_q_reg[3]/D`` -> ``a/b/x_q_reg[3]``; a DSP
    or RAM's internal sub-block (``.../acc_d0/DSP_C_DATA_INST/C[17]``) -> the macro."""
    if not pin:
        return "?"
    parts = pin.split("/")
    if len(parts) > 1:
        parts = parts[:-1]  # the pin
    while len(parts) > 1 and re.search(r"_INST$|^(RAMB|DSP)\w*$", parts[-1]):
        parts = parts[:-1]
    return "/".join(parts)


def fold(cell: str) -> str:
    """Generate indices and register bit indices folded: ``g_lane[3].x_reg[7]`` ->
    ``g_lane[*].x_reg``."""
    cell = re.sub(r"(_reg)(\[\d+\])+(?=/|$)", r"\1", cell)
    cell = re.sub(r"(_reg)_\d+(?=/|$)", r"\1", cell)  # Vivado's x_reg_12 replicas
    return re.sub(r"\[\d+\]", "[*]", cell)


def _top_instance(cell: str) -> str:
    return cell.split("/")[0] if "/" in cell else "(top)"


def locate(root: Path, overrides: dict[str, Any] | None, unit: str | None,
           multi_unit: bool) -> Path:
    """The Vivado work directory of the last ``asp synth`` at this point."""
    from . import params

    point = params.point_name(dict(overrides or {}))
    synth = build_root(root) / point / "synth"
    return synth / (unit if multi_unit and unit else "") / "vivado"


def explain(workdir: Path, *, stage: str = "synth", limit: int = 50) -> dict[str, Any]:
    """The grouped paths and hierarchical shares of one out-of-context Vivado run."""
    workdir = Path(workdir)
    paths_file = workdir / f"{stage}_paths.rpt"
    note = ""
    if not paths_file.is_file():
        old = workdir / f"{stage}_critical_paths.rpt"
        if not old.is_file():
            raise FileNotFoundError(
                f"no {stage} timing reports in {workdir}: run asp synth"
                + (" --impl" if stage == "impl" else "") + " first")
        note = (f"{paths_file.name} is missing (a run before asp synth explain existed): "
                f"read the {old.name} it has; run asp synth again for 50 paths")
        paths_file = old
    e = analyse(paths_file, workdir / f"{stage}_paths_by_instance.rpt",
                workdir / f"{stage}_timing_summary.rpt",
                workdir / f"{stage}_utilization_hier.rpt", limit=limit, prefix="")
    e.update(workdir=str(workdir), stage=stage, note=note, context="ooc")
    return e


def analyse(paths_file: Path, by_instance: Path | None, summary_rpt: Path | None,
            hier_rpt: Path | None, *, limit: int = 50, prefix: str | None = None,
            kernel_prefix: bool = False) -> dict[str, Any]:
    """Paths grouped by instance, by module and by endpoint, with hierarchical shares,
    from report files (any may be missing but the paths). Only setup (max-delay) paths
    count: a timing summary also lists hold paths, whose slack says nothing about the
    clock. They are sorted by slack, failing first, before ``limit`` applies (a timing
    summary lists its paths clock by clock). ``prefix``: the instance path the groups are
    taken below (default: the kernel instance of a platform link when ``kernel_prefix``,
    else the longest one every endpoint shares, so a unit linked deep in a platform is
    grouped by its own children, not by ``level0_i``)."""
    text = paths_file.read_text(errors="replace")
    every = vivado.parse_paths(text)
    setup = sorted((p for p in every if p.get("path_type") != "hold"),
                   key=lambda p: p["slack_ns"])
    hold = [p for p in every if p.get("path_type") == "hold"]
    paths = setup[:limit]
    per_instance = (vivado.parse_paths(by_instance.read_text(errors="replace"))
                    if by_instance is not None and by_instance.is_file() else [])
    summary_text = (summary_rpt.read_text(errors="replace")
                    if summary_rpt is not None and summary_rpt.is_file() else "")
    summary = vivado.parse_timing_summary(summary_text) if summary_text else {}
    clocks = vivado.parse_clock_summary(summary_text or text)
    for p in [*paths, *per_instance]:
        p["source_cell"] = _cell(p.get("source"))
        p["endpoint_cell"] = _cell(p.get("destination"))
        p["endpoint"] = fold(p["endpoint_cell"])
    if prefix is None and kernel_prefix:
        prefix = _kernel_instance([p["endpoint_cell"] for p in paths])
    if prefix is None:
        prefix = _common_prefix([p["endpoint_cell"] for p in paths])
    hier_text = (hier_rpt.read_text(errors="replace")
                 if hier_rpt is not None and hier_rpt.is_file() else "")
    modules = _module_names(hier_text) if hier_text else {}
    for p in [*paths, *per_instance]:
        below = _below(p["endpoint_cell"], prefix)
        p["endpoint"] = fold(below)
        p["instance"] = _top_instance(below)
        parent = p["endpoint_cell"].rsplit("/", 1)[0] if "/" in p["endpoint_cell"] else ""
        p["module_instance"] = fold(_below(parent, prefix)) if parent else "(top)"
        p["module"] = modules.get(parent)
    per_instance.sort(key=lambda p: p["slack_ns"])
    groups = {"instance": _group(paths, "instance"),
              "module": _group(paths, "module_instance"),
              "endpoint": _group(paths, "endpoint")}
    hier = None
    if hier_text:
        hier = (_rooted_hier(hier_text, prefix) if kernel_prefix and prefix
                else vivado.parse_utilization_hier(hier_text))
    shares = _shares(hier) if hier else []
    worst = paths[0] if paths else None
    clock = worst.get("clock") if worst else None
    period = (worst or {}).get("requirement_ns") or next(
        (p["requirement_ns"] for p in paths if p.get("requirement_ns")), None)
    clk_info = clocks.get(clock or "", {})
    return {"paths_file": str(paths_file), "note": "", "wns_ns": summary.get("wns_ns"),
            "failing_endpoints": summary.get("failing_endpoints"),
            "total_endpoints": summary.get("total_endpoints"), "period_ns": period,
            "clock": clock, "clock_period_ns": clk_info.get("period_ns"),
            "clock_mhz": clk_info.get("mhz"),
            "paths": paths, "paths_in_report": len(setup), "hold_paths_skipped": len(hold),
            "failing": sum(1 for p in paths if p["slack_ns"] < 0),
            "groups": groups, "hierarchy": shares, "per_instance": per_instance,
            "prefix": prefix, "top": (hier or {}).get("top"),
            "total": (hier or {}).get("total")}


def _kernel_instance(cells: list[str]) -> str | None:
    """The kernel instance of a platform link the most endpoints are below
    (``level0_i/ulp/op_krnl_1/inst``), None when no endpoint is in a kernel."""
    found: dict[str, int] = defaultdict(int)
    for c in cells:
        m = re.match(r"^(.*?/ulp/[^/]+_\d+/inst)/", c)
        if m:
            found[m.group(1)] += 1
    return max(found, key=lambda k: found[k]) if found else None


def _hier_paths(text: str) -> list[tuple[str, str, dict[str, Any]]]:
    """Every instance of a hierarchical utilization table as ``(path below the top,
    module, resources)``, the ``(name)`` own-logic rows dropped."""
    rows = []
    names: dict[int, str] = {}
    for depth, name, module, cells in vivado.hier_table(text):
        if name.startswith("(") and name.endswith(")"):
            continue
        names = {k: v for k, v in names.items() if k < depth}
        names[depth] = name
        path = "/".join(names[k] for k in range(1, depth + 1) if k in names)
        rows.append((path, _module_name(module),
                     vivado._hier_row(list(cells.values()), list(cells))))
    return rows


def _module_name(vivado_module: str) -> str:
    """The source module of a Vivado cell's module: the ``__parameterizedN`` (and its
    ``_M`` copy) suffix dropped, and the prefix a Vitis link gives every module of a kernel
    (``ulp_op_krnl_1_0_spa_vacc`` -> ``spa_vacc``)."""
    m = re.sub(r"__parameterized\d+(_\d+)?$", "", vivado_module)
    return re.sub(r"^ulp_\w+?_\d+_\d+_", "", m)


def _module_names(text: str) -> dict[str, str]:
    """Instance path (below the top, as timing reports name cells) -> source module."""
    return {path: module for path, module, _ in _hier_paths(text) if path}


def _rooted_hier(text: str, root: str, depth: int = 2) -> dict[str, Any] | None:
    """The hierarchical shares of a link taken below ``root`` (the kernel instance):
    the root's totals and its instances ``depth`` levels down."""
    rows = _hier_paths(text)
    total = next((res for path, _, res in rows if path == root), None)
    if total is None:
        return None
    base = root.count("/") + 1
    inst = []
    for path, module, res in rows:
        if not path.startswith(root + "/"):
            continue
        level = path.count("/") + 1 - base
        if 1 <= level <= depth:
            inst.append({"path": path[len(root) + 1:], "instance": path.rsplit("/", 1)[-1],
                         "module": module, "depth": level, **res})
    return {"top": root, "total": total, "instances": inst}


def _common_prefix(cells: list[str]) -> str:
    """The instance path every cell is below (``a/b`` for ``a/b/c/x`` and ``a/b/d/y``)."""
    parts = [c.split("/")[:-1] for c in cells if "/" in c]
    if not parts or len(parts) < len(cells):
        return ""
    common = parts[0]
    for p in parts[1:]:
        n = 0
        while n < min(len(common), len(p)) and common[n] == p[n]:
            n += 1
        common = common[:n]
    # keep one level of grouping: a prefix that is a whole endpoint's parent groups nothing
    return "/".join(common[:-1]) if len(set(map(tuple, parts))) == 1 else "/".join(common)


def _below(cell: str, prefix: str) -> str:
    return cell[len(prefix) + 1:] if prefix and cell.startswith(prefix + "/") else cell


LINK_TIMING = ("*timing_summary_routed*.rpt", "*timing_summary_postroute_physopted*.rpt",
               "*timing_summary_route*.rpt", "*timing_summary*.rpt")
LINK_HIER = ("*utilization_hierarchical*.rpt", "*util*hier*.rpt")
DCP_PATHS = 200
DCP_TCL = """open_checkpoint [lindex $argv 0]
set out [lindex $argv 1]
set n [lindex $argv 2]
report_timing_summary -no_detailed_paths -file $out/link_timing_summary.rpt
report_timing -setup -sort_by slack -max_paths $n -nworst 1 -unique_pins \\
    -file $out/link_paths.rpt
report_utilization -hierarchical -hierarchical_depth 8 -file $out/link_utilization_hier.rpt
report_route_status -file $out/link_route_status.rpt
puts AGENTSPARSE_EXPLAIN_DONE
"""

UNROUTED_NOTE = ("the slack and path delays below are Vivado's estimates on detoured or "
                 "unrouted nets: they show which modules hold the worst paths, not by how "
                 "much a routed design would miss")


def route_reading(status: Path | None, log: Path | None) -> dict[str, Any]:
    """Whether the design a link report or checkpoint holds is fully routed: from
    ``report_route_status`` (``status``; nets with routing errors) and the link's
    ``runme.log`` (``log``: the router's own verdict, unroutable signals, node overlaps).
    ``routed``: True, False, or None (neither says)."""
    from . import fitparse

    rs = fitparse.route_status(status.read_text(errors="replace")) \
        if status is not None and status.is_file() else {}
    lg = fitparse.run_log(log.read_text(errors="replace")) \
        if log is not None and log.is_file() else {}
    errors = rs.get("nets_with_routing_errors")
    routed: bool | None = None
    if errors is not None:
        routed = errors == 0
    if lg.get("routed") is False or (lg.get("node_overlaps") or 0) > 0:
        routed = False
    elif routed is None and lg.get("routed") is True:
        routed = True
    why = []
    if errors:
        why.append(f"{errors:,} nets with routing errors (report_route_status)")
    if lg.get("failed_signals"):
        why.append(f"{lg['failed_signals']:,} signals failed to route")
    if lg.get("node_overlaps"):
        why.append(f"{lg['node_overlaps']:,} node overlaps left")
    if routed is False and not why:
        why.append("the router did not complete (runme.log)")
    return {"routed": routed, "route_why": "; ".join(why)}


def from_link(source: Path, out: Path, *, prefix: str | None = None,
              limit: int | None = None) -> dict[str, Any]:
    """The failing paths of a platform link (``v++ --link``), by module below the kernel
    instance: from the routed reports Vivado left in ``source`` (a directory, searched
    recursively for the newest routed timing summary, which holds ten paths per clock),
    or from a routed or placed checkpoint ``source`` (``.dcp``: Vivado opens it in a host
    slot and writes the 200 worst unique setup paths and the hierarchical utilization
    under ``out``). The clock the link asked for and the one the bitstream runs at (v++
    scales a failing kernel clock down) come from the link's ``.xclbin.info`` or log."""
    source = Path(source)
    if source.suffix == ".dcp":
        e = _from_dcp(source, out, prefix=prefix, limit=limit or DCP_PATHS)
    else:
        if not source.is_dir():
            raise FileNotFoundError(f"{source}: a link directory or a .dcp checkpoint")
        timing = _newest(source, LINK_TIMING)
        if timing is None:
            raise FileNotFoundError(
                f"no timing summary report under {source} (a link still placing or routing "
                "has none yet; a checkpoint .dcp of it can be read: asp synth explain "
                "--from-link <file>.dcp)")
        e = analyse(timing, None, timing, _newest(source, LINK_HIER), limit=limit or 50,
                    prefix=prefix, kernel_prefix=True)
        dcp = _newest(source, ("*_routed.dcp",))
        e.update(workdir=str(source), stage="link", context="link",
                 note=f"paths from {timing.name}: a timing summary holds ten paths per "
                 "clock; the routed checkpoint gives 200 grouped by module"
                 + (f" (asp synth explain --from-link {dcp})" if dcp else ""))
        e.update(route_reading(_newest(source, ("*route_status.rpt",)),
                               _newest(source, ("runme.log",))))
    _link_clock(e, source)
    return e


def _link_clock(e: dict[str, Any], source: Path) -> None:
    """Requested and achieved clock of the routed clock of the worst path."""
    lc = vivado.link_clocks(source)
    kc = vivado.kernel_clock(lc["clocks"], e.get("clock")) if lc["clocks"] else None
    e["link_clocks"] = lc["clocks"]
    e["link_clocks_source"] = lc["source"]
    if kc:
        e["requested_mhz"] = kc["requested_mhz"]
        e["achieved_mhz"] = kc["achieved_mhz"]
        e["kernel_clock"] = kc["name"]
    elif e.get("clock_mhz"):
        e["requested_mhz"] = e["clock_mhz"]


def _newest(root: Path, patterns: tuple[str, ...]) -> Path | None:
    for pat in patterns:
        found = sorted(root.rglob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
        if found:
            return found[0]
    return None


def _from_dcp(dcp: Path, out: Path, *, prefix: str | None, limit: int) -> dict[str, Any]:
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path
    from agentsparse.hwtools.slots import vendor_slot

    out.mkdir(parents=True, exist_ok=True)
    reports = (out / "link_paths.rpt", out / "link_timing_summary.rpt",
               out / "link_utilization_hier.rpt", out / "link_route_status.rpt")
    stamp = out / "explain_dcp.json"
    key = {"dcp": str(dcp.resolve()), "mtime": dcp.stat().st_mtime, "paths": limit}
    fresh = (stamp.is_file() and all(r.is_file() for r in reports)
             and json.loads(stamp.read_text()) == key)
    if not fresh:  # opening a platform checkpoint takes minutes: reuse its reports
        exe = tool_path("vivado")
        if exe is None:
            raise FileNotFoundError("vivado not found: a checkpoint needs Vivado to read")
        tcl = out / "explain_dcp.tcl"
        tcl.write_text(DCP_TCL)
        from . import fit

        mem = fit.checkpoint_mem_gb(dcp)  # from the checkpoint's size (fit.CHECKPOINT_PEAKS)
        with vendor_slot("vivado", kind="impl", mem_gb=mem):  # a routed platform checkpoint
            r = launch.vivado(tcl, [str(dcp.resolve()), str(out.resolve()), str(limit)],
                              log=out / "vivado.log", exe=exe, cwd=out, timeout=7200)
        if "AGENTSPARSE_EXPLAIN_DONE" not in r.output:
            raise FileNotFoundError(
                f"Vivado could not report {dcp}: "
                f"{vivado.killed_note(r.returncode, mem) or r.why() or r.tail(8)}")
        stamp.write_text(json.dumps(key) + "\n")
    e = analyse(reports[0], None, reports[1], reports[2], limit=limit, prefix=prefix,
                kernel_prefix=True)
    e.update(workdir=str(dcp), stage="link", context="link",
             note="" if fresh is False else f"reports of an earlier read of this checkpoint "
             f"in {out}")
    e.update(route_reading(reports[3], dcp.parent / "runme.log"))
    return e


def _group(paths: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in paths:
        by[p[key]].append(p)
    rows = []
    for name, ps in by.items():
        worst = min(ps, key=lambda p: p["slack_ns"])
        shares = [p["logic_ns"] / p["data_path_ns"] for p in ps
                  if p.get("logic_ns") is not None and p.get("data_path_ns")]
        levels = [p["logic_levels"] for p in ps if p.get("logic_levels") is not None]
        rows.append({
            "name": name, "paths": len(ps), "failing": sum(1 for p in ps if p["slack_ns"] < 0),
            "worst_slack_ns": worst["slack_ns"], "worst_logic_ns": worst.get("logic_ns"),
            "worst_route_ns": worst.get("route_ns"),
            "logic_share": round(sum(shares) / len(shares), 3) if shares else None,
            "levels": [min(levels), max(levels)] if levels else None,
            "module": next((p.get("module") for p in ps if p.get("module")), None),
            "max_fanout": max((p.get("max_fanout") or 0 for p in ps), default=0) or None,
            "slr_crossing_paths": sum(1 for p in ps if p.get("slr_crossings")),
            "sources": sorted({fold(p["source_cell"]) for p in ps})[:5]})
    return sorted(rows, key=lambda r: (r["worst_slack_ns"], -r["paths"]))


def _shares(hier: dict[str, Any]) -> list[dict[str, Any]]:
    total = hier.get("total") or {}
    out = []
    for inst in hier.get("instances", []):
        row = {"path": inst["path"], "module": inst["module"], "depth": inst["depth"]}
        for r in RESOURCES:
            v = inst.get(r)
            row[r] = v
            row[f"{r}_share"] = round(v / total[r], 4) if v is not None and total.get(r) \
                else None
        out.append(row)
    return out


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f} %"


def _clock_line(e: dict[str, Any]) -> str:
    """WNS with the clock it was timed at and, for a link, the clock the bitstream got."""
    wns = e.get("wns_ns")
    line = f"  WNS {wns if wns is not None else 'n/a'} ns"
    period = e.get("clock_period_ns") or e.get("period_ns")
    if period:
        mhz = e.get("clock_mhz") or round(1000 / period, 1)
        line += (f" on {e['clock']}" if e.get("clock") else "") \
            + f" (timed at {period} ns, {_num(mhz)} MHz)"
    if e.get("failing_endpoints") is not None:
        line += f", {e['failing_endpoints']} of {e['total_endpoints']} endpoints failing"
    return line


def render(e: dict[str, Any], *, top_n: int = 15) -> list[str]:
    lines = [f"synth explain ({e['stage']}): {e['workdir']}"]
    unrouted = e.get("context") == "link" and e.get("routed") is False
    if unrouted:  # first: every number below reads differently
        lines.append(f"  NOT FULLY ROUTED: {e.get('route_why') or 'routing incomplete'}; "
                     f"{UNROUTED_NOTE}")
    lines.append(_clock_line(e) + (" (estimated: not routed)" if unrouted else ""))
    if e.get("context") == "link":
        req, ach = e.get("requested_mhz"), e.get("achieved_mhz")
        if ach is not None and req is not None:
            what = ("met" if ach >= req else
                    "the link scaled it down because routed timing failed")
            lines.append(f"  kernel clock {e.get('kernel_clock')}: requested "
                         f"{_num(req)} MHz, achieved {_num(ach)} MHz ({what}; from "
                         f"{Path(e['link_clocks_source']).name})")
        elif req is not None and unrouted:
            lines.append(f"  kernel clock: requested {_num(req)} MHz; no achieved clock: the "
                         "link did not route, so there is no bitstream")
        elif req is not None:
            lines.append(f"  kernel clock: requested {_num(req)} MHz; achieved clock "
                         "unknown (no .xclbin.info or link log scaling message found)")
    skipped = e.get("hold_paths_skipped")
    lines.append(f"  {len(e['paths'])} worst setup paths read ({e['failing']} failing)"
                 + (f" of {e['paths_in_report']} in the report" if e.get("paths_in_report")
                    and e["paths_in_report"] > len(e["paths"]) else "")
                 + (f"; {skipped} hold paths left out" if skipped else ""))
    if e.get("note"):
        lines.append(f"  NOTE: {e['note']}")
    if e.get("context") == "ooc":
        lines.append("  NOTE: out of context: no platform, no other kernel, no SLR crossing and "
                     "no congestion around the unit. Out-of-context slack is not a bound for "
                     "a large unit linked into a shell (a ~100k-LUT unit met 300 MHz out "
                     "of context and missed it in its link); read the link with "
                     "asp synth explain --from-link <link dir or .dcp>")
    if e.get("prefix"):
        lines.append(f"  instances below {e['prefix']} (--prefix to choose)")
    link = e.get("context") == "link"
    for key, title in (("instance", "by top-level instance of the endpoint"),
                       ("module", "by module holding the endpoint (generate indices folded)"),
                       ("endpoint", "by endpoint cell (generate and bit indices folded)")):
        rows = e["groups"].get(key) or []
        if not rows or (key == "module" and not link):
            continue
        lines.append(f"Paths {title}:")
        names = [r["name"] + (f" ({r['module']})" if key == "module" and r.get("module")
                              else "") for r in rows[:top_n]]
        w = max([4, *(len(n) for n in names)])
        lines.append(f"  {'name':<{w}}  paths fail  worst ns  logic/route ns  logic share "
                     "levels" + ("  max fo  SLR-crossing" if link else ""))
        for name, r in zip(names, rows[:top_n], strict=False):
            lr = (f"{r['worst_logic_ns']:.3f}/{r['worst_route_ns']:.3f}"
                  if r.get("worst_logic_ns") is not None else "-")
            lv = f"{r['levels'][0]}..{r['levels'][1]}" if r.get("levels") else "-"
            extra = (f"  {_num(r.get('max_fanout')):>6}  {r['slr_crossing_paths']:>12}"
                     if link else "")
            lines.append(f"  {name:<{w}}  {r['paths']:>5} {r['failing']:>4} "
                         f"{r['worst_slack_ns']:>9.3f}  {lr:>14}  {_pct(r['logic_share']):>11} "
                         f"{lv:<6}{extra}")
        if len(rows) > top_n:
            lines.append(f"  ... {len(rows) - top_n} more (--json)")
    if e.get("per_instance"):
        lines.append("Worst path into each top-level instance:")
        w = max(len(p["instance"]) for p in e["per_instance"])
        for p in e["per_instance"]:
            lines.append(f"  {p['instance']:<{w}} {p['slack_ns']:+.3f} ns  "
                         f"{p.get('logic_levels')} levels, logic {p.get('logic_ns')} route "
                         f"{p.get('route_ns')} ns: {p['source_cell']} -> {p['endpoint_cell']}")
    failing = [p for p in e["paths"] if p["slack_ns"] < 0]
    shown = failing or e["paths"]
    lines.append("Worst paths" + (" (failing only)" if failing else " (none fails)") + ":")
    for i, p in enumerate(shown[:min(top_n, 10)], 1):
        extra = (f", fo {p.get('max_fanout')}, {p.get('slr_crossings')} SLR crossings"
                 if link else "")
        pre = e.get("prefix") or ""
        lines.append(f"  {i:>2}. {p['slack_ns']:+.3f} ns  {_below(p['source_cell'], pre)}"
                     f" -> {_below(p['endpoint_cell'], pre)}  "
                     f"({p.get('logic_levels')} levels, logic {p.get('logic_ns')} route "
                     f"{p.get('route_ns')} ns{extra})")
    if len(shown) > 10:
        lines.append(f"  ... {len(shown) - 10} more {'failing ' if failing else ''}paths "
                     "(--json)")
    if e["hierarchy"]:
        tot = e.get("total") or {}
        lines.append(f"Hierarchy of {e.get('top')} (share of its "
                     + ", ".join(f"{r.upper()} {tot.get(r)}" for r in RESOURCES) + "):")
        rows = _tree_order(e["hierarchy"])
        w = max([4, *(len("  " * (r["depth"] - 1) + r["path"].split("/")[-1])
                      for r in rows[:top_n])])
        lines.append(f"  {'instance':<{w}} {'module':<14} "
                     + "  ".join(f"{k.upper():>7} share" for k in RESOURCES))
        for r in rows[:top_n]:
            name = "  " * (r["depth"] - 1) + r["path"].split("/")[-1]
            vals = "  ".join(f"{_num(r.get(k)):>7} {_pct(r.get(f'{k}_share')):>5}"
                             for k in RESOURCES)
            lines.append(f"  {name:<{w}} {r['module']:<14} {vals}")
        if len(rows) > top_n:
            lines.append(f"  ... {len(rows) - top_n} more instances (--json)")
    return lines


def _tree_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Instances as a tree: each level by LUT, every child right below its parent."""
    kids: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    paths = {r["path"] for r in rows}
    for r in rows:
        parent = r["path"].rsplit("/", 1)[0] if "/" in r["path"] else None
        kids[parent if parent in paths else None].append(r)
    out: list[dict[str, Any]] = []

    def walk(parent: str | None) -> None:
        for r in sorted(kids.get(parent, []), key=lambda r: -(r.get("lut") or 0)):
            out.append(r)
            walk(r["path"])

    walk(None)
    return out


def _num(v: Any) -> str:
    if v is None:
        return "-"
    return f"{v:g}" if isinstance(v, float) else str(v)


def write_json(e: dict[str, Any], path: Path) -> Path:
    path.write_text(json.dumps(e, indent=2, default=str) + "\n")
    return path
