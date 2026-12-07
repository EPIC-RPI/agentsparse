"""Readers for what Vivado says about placement and routing, for ``asp fit``: the
placer's and router's congestion tables in a run log (``runme.log`` of a link,
``vivado.log`` of a fit run), ``report_design_analysis -congestion`` and the physical
reports ``fit_phys.tcl`` writes (``phys_*``). Pure text in, dictionaries out: no Vivado.

Vivado names a congestion window by its size, 2^level tiles a side ("64x64" is level 6);
the router says a level of 5 or more "can reduce routability and impact timing
closure" (Route 35-448).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

DIRECTIONS = ("north", "south", "east", "west")
KINDS = ("global", "long", "short")
CLASSES = ("lut", "ff", "lutram", "srl", "carry", "bram", "dsp", "uram", "muxf", "other")


def level(size: str | None) -> int | None:
    """``"64x64"`` -> 6; ``"1x1"`` -> 0; None for anything else."""
    m = re.fullmatch(r"\s*(\d+)x\1\s*", size or "")
    return int(math.log2(int(m.group(1)))) if m and int(m.group(1)) > 0 else None


def _num(s: str) -> float | int | None:
    s = s.strip().rstrip("%")
    try:
        return int(s) if re.fullmatch(r"-?\d+", s) else float(s)
    except ValueError:
        return None


# ── run logs ─────────────────────────────────────────────────────────────────────────────


def _table_after(text: str, marker: str) -> list[list[str]]:
    """The rows (cells split on ``|``) of the first box table after ``marker``, up to the
    first blank line after it."""
    i = text.find(marker)
    if i < 0:
        return []
    rows = []
    started = False
    for line in text[i:].splitlines()[1:]:
        if line.startswith("|"):
            started = True
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif started and not line.strip().startswith(("_", "|")):
            break
    return rows


def placer_congestion(text: str) -> dict[str, dict[str, int | None]] | None:
    """The placer's post-placement estimated congestion of the whole device
    (``Place 30-612``): direction -> kind -> level."""
    rows = _table_after(text, "Post-Placement Estimated Congestion")
    out: dict[str, dict[str, int | None]] = {}
    for r in rows:
        if len(r) == 4 and r[0].lower() in DIRECTIONS:
            out[r[0].lower()] = {k: level(v) for k, v in zip(KINDS, r[1:], strict=True)}
    return out or None


def router_congestion(text: str) -> dict[str, dict[str, dict[str, Any]]] | None:
    """The router's initial estimated congestion (``Route 35-449``): direction -> kind ->
    ``{"level", "tiles_pct"}`` (the share of the device's tiles at that level)."""
    rows = _table_after(text, "Initial Estimated Congestion")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if len(r) == 7 and r[0].lower() in DIRECTIONS:
            out[r[0].lower()] = {
                k: {"level": level(r[1 + 2 * i]), "tiles_pct": _num(r[2 + 2 * i])}
                for i, k in enumerate(KINDS)}
    return out or None


def congestion_windows(text: str, limit: int = 8) -> list[tuple[int, int, int, int]]:
    """The router's congestion windows in INT tile coordinates, most often listed first
    (the ``Congestion Report`` after ``Route 35-449``)."""
    i = text.find("Initial Estimated Congestion")
    if i < 0:
        return []
    j = text.find("Route 35-448", i)
    seg = text[i:j if j > 0 else i + 20000]
    count: dict[tuple[int, int, int, int], int] = defaultdict(int)
    for m in re.finditer(r"INT_X(\d+)Y(\d+)->INT_X(\d+)Y(\d+)", seg):
        count[tuple(int(g) for g in m.groups())] += 1  # type: ignore[index]
    return [w for w, _ in sorted(count.items(), key=lambda kv: -kv[1])][:limit]


def run_log(text: str) -> dict[str, Any]:
    """What a placement-and-routing log says about routability and timing."""
    out: dict[str, Any] = {}

    def last(pattern: str, cast: Any = float) -> Any:
        found = re.findall(pattern, text)
        return cast(found[-1]) if found else None

    out["place_wns_ns"] = last(r"Post Placement Timing Summary WNS=(-?\d+(?:\.\d+)?)")
    out["placer_congestion"] = placer_congestion(text)
    out["router_congestion"] = router_congestion(text)
    out["router_level"] = last(r"Estimated Global/Short routing congestion is level (\d+)", int)
    out["timing_congestion_level"] = last(r"Estimated Timing congestion is level (\d+)", int)
    out["high_pin_clbs"] = last(r"At least (\d+) CLBs have high pin utilization", int)
    i = text.find("Global Iteration 0")
    ov = [int(n) for n in re.findall(r"Number of Nodes with overlaps = (\d+)", text[i:])] \
        if i >= 0 else []
    out["overlaps_first"] = ov[0] if ov else None
    out["overlaps_last"] = ov[-1] if ov else None
    out["failed_signals"] = last(r"(\d+) signals failed to route", int)
    out["node_overlaps"] = last(r"There are (\d+) node overlaps", int)
    out["route_wns_ns"] = last(r"Route 35-57\] Estimated Timing Summary \| WNS=(-?\d+(?:\.\d+)?)")
    if "Router Completed Successfully" in text:
        out["routed"] = True
    elif "Router completed with failures" in text or out["failed_signals"]:
        out["routed"] = False
    else:
        out["routed"] = None  # the router did not finish (or never ran)
    out["windows"] = congestion_windows(text)
    out["max_router_level"] = _max_level(out["router_congestion"])
    out["max_placer_level"] = _max_level(out["placer_congestion"])
    out["router_tiles_pct"] = _max_pct(out["router_congestion"])
    return out


def _max_level(table: dict[str, Any] | None) -> int | None:
    if not table:
        return None
    vals = [v["level"] if isinstance(v, dict) else v
            for kinds in table.values() for v in kinds.values()]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def _max_pct(table: dict[str, Any] | None) -> float | None:
    if not table:
        return None
    vals = [v.get("tiles_pct") for kinds in table.values() for v in kinds.values()
            if isinstance(v, dict) and v.get("tiles_pct") is not None]
    return max(vals) if vals else None


# ── report_design_analysis -congestion ───────────────────────────────────────────────────


def congestion_report(text: str) -> dict[str, list[dict[str, Any]]]:
    """``report_design_analysis -congestion``: the placer's final and the router's initial
    congestion windows, each with its level, the cell mix in it and the top cells
    (hierarchical name and share)."""
    out: dict[str, list[dict[str, Any]]] = {"placer": [], "router": []}
    section = None
    header: list[str] = []
    for line in text.splitlines():
        low = line.lower()
        if re.match(r"^\d+\. placer final", low):
            section = "placer"
        elif re.match(r"^\d+\. router initial", low):
            section = "router"
        elif re.match(r"^\d+\. ", low):
            section = None
        if section is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Direction":
            header = [c.lower() for c in cells]
            continue
        if not header or len(cells) != len(header) or cells[0].lower() not in DIRECTIONS:
            continue
        row = dict(zip(header, cells, strict=True))
        names = row.get("cell names", "")
        top = [(m.group(1), float(m.group(2)))
               for m in re.finditer(r"([^,()]+)\((\d+(?:\.\d+)?)%\)", names)]
        out[section].append({
            "direction": row["direction"].lower(), "type": row.get("type", "").lower(),
            "level": _num(row.get("level", "")), "window": row.get("window"),
            "lut_pct": _num(row.get("lut", "")), "lutram_pct": _num(row.get("lutram", "")),
            "ff_pct": _num(row.get("flop", "")), "srl_pct": _num(row.get("srl", "")),
            "carry_pct": _num(row.get("carry", "")), "dsp_pct": _num(row.get("dsp", "")),
            "cells": top})
    return out


# ── fit_phys.tcl outputs ─────────────────────────────────────────────────────────────────


def _tsv(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    return [ln.split("\t") for ln in path.read_text(errors="replace").splitlines()
            if ln and not ln.startswith("#")]


def regions(path: Path) -> dict[str, dict[str, Any]]:
    """``phys_regions.tsv`` -> clock region -> ``{"slr", "scope": {class: n},
    "other": {class: n}, "sites": {SLICEL: n, ...}}``."""
    out: dict[str, dict[str, Any]] = {}
    for row in _tsv(path):
        if len(row) != 5:
            continue
        cr, slr, who, cls, n = row
        r = out.setdefault(cr, {"slr": slr, "scope": {}, "other": {}, "sites": {}})
        r[who if who in ("scope", "other") else "sites"][cls] = int(n)
    return out


def other_sites(path: Path) -> dict[str, dict[str, Any]]:
    """``phys_other_sites.tsv`` -> site -> ``{"region", class: n}``."""
    out: dict[str, dict[str, Any]] = {}
    for row in _tsv(path):
        if len(row) == 4:
            site, cr, cls, n = row
            out.setdefault(site, {"region": cr})[cls] = int(n)
    return out


def fanout(path: Path) -> list[dict[str, Any]]:
    """``phys_fanout.tsv``: the scope's widest nets, largest first."""
    out = []
    for row in _tsv(path):
        if len(row) == 5:
            out.append({"fanout": int(row[0]), "regions": int(row[1]), "slrs": int(row[2]),
                        "driver": row[3], "net": row[4]})
    return out


def unrouted(path: Path, scope: str = "") -> dict[str, Any]:
    """``phys_unrouted.txt``: nets whose route is incomplete, counted by status and by the
    module (two levels below ``scope``) that holds them."""
    by_status: dict[str, int] = defaultdict(int)
    by_group: dict[str, int] = defaultdict(int)
    for row in _tsv(path):
        if len(row) != 3:
            continue
        status, _, net = row
        by_status[status] += 1
        by_group[group_of(net, scope)] += 1
    return {"total": sum(by_status.values()), "by_status": dict(by_status),
            "by_group": dict(sorted(by_group.items(), key=lambda kv: -kv[1]))}


def group_of(name: str, scope: str = "", depth: int = 2) -> str:
    """The instance ``depth`` levels below ``scope`` that holds cell or net ``name``
    (``(other)`` outside the scope), generate indices folded."""
    if scope:
        if not name.startswith(scope + "/"):
            return "(other)"
        name = name[len(scope) + 1:]
    parts = name.split("/")[:-1][:depth] or ["(top)"]
    return re.sub(r"\[\d+\]", "[*]", "/".join(parts))


def _f(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


def failing(path: Path, scope: str = "", depth: int = 4, share: float = 0.1
            ) -> dict[str, Any]:
    """``phys_failing.tsv`` (``fit_phys.tcl``'s ``asp_failing``): the failing setup
    endpoints grouped by the instance that holds them, up to ``depth`` levels below
    ``scope``. Each row: ``endpoints``, ``worst_ns``, ``slr_crossing`` (paths whose start
    and end cells sit in different SLRs), ``net_share`` (net delay over data-path delay,
    summed), ``levels_max``. Rows are a tree in depth-first order: an instance's children
    follow it while it holds ``share`` of all failing endpoints; a chain of single children
    holding all of a node's endpoints is folded into one name (``u_core/u_spa``). Endpoints
    outside the scope are grouped as ``outside:<their first four levels>``; generate
    indices fold (``gen[*]``)."""
    rows = _tsv(path)
    read = limit = None
    if path.is_file():
        m = re.search(r"^#read (\d+) limit (\d+)", path.read_text(errors="replace"), re.M)
        if m:
            read, limit = int(m.group(1)), int(m.group(2))
    paths = []
    for r in rows:
        if len(r) != 8:
            continue
        slack, logic, net = _f(r[0]), _f(r[3]), _f(r[4])
        if slack is None:
            continue
        ep = r[7]
        cell = ep.rsplit("/", 1)[0] if "/" in ep else ep
        if scope and cell.startswith(scope + "/"):
            parts = cell[len(scope) + 1:].split("/")[:-1] or ["(top)"]
        elif scope:
            parts = ["outside:" + "/".join(cell.split("/")[:4])]
        else:
            parts = cell.split("/")[:-1] or ["(top)"]
        parts = [re.sub(r"\[\d+\]", "[*]", x) for x in parts]
        paths.append({"slack": slack, "group": r[1], "levels": int(_f(r[2]) or 0),
                      "logic": logic or 0.0, "net": net or 0.0,
                      "cross": r[5] != "-" and r[6] != "-" and r[5] != r[6],
                      "parts": parts[:depth]})
    total = len(paths)
    groups: dict[str, int] = defaultdict(int)
    for x in paths:
        groups[x["group"]] += 1

    def stats(sel: list[dict[str, Any]]) -> dict[str, Any]:
        d = sum(x["logic"] + x["net"] for x in sel)
        return {"endpoints": len(sel), "worst_ns": round(min(x["slack"] for x in sel), 3),
                "slr_crossing": sum(1 for x in sel if x["cross"]),
                "net_share": round(sum(x["net"] for x in sel) / d, 3) if d > 0 else None,
                "levels_max": max(x["levels"] for x in sel)}

    out_rows: list[dict[str, Any]] = []

    def walk(sel: list[dict[str, Any]], level: int, shown: int) -> None:
        kids: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in sel:
            if len(x["parts"]) > level:
                kids[x["parts"][level]].append(x)
        for name, sub in sorted(kids.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            names, lv = [name], level + 1
            while True:  # fold a chain of single children holding all endpoints
                nxt = {x["parts"][lv] for x in sub if len(x["parts"]) > lv}
                if len(nxt) == 1 and all(len(x["parts"]) > lv for x in sub):
                    names.append(nxt.pop())
                    lv += 1
                else:
                    break
            out_rows.append({"name": "/".join(names), "depth": shown + 1,
                             "path": "/".join(sub[0]["parts"][:lv]), **stats(sub)})
            if len(sub) >= share * total and lv < depth:
                walk(sub, lv, shown + 1)

    if paths:
        walk(paths, 0, 0)
    return {"paths": total, "read": read, "limit": limit,
            "truncated": bool(read is not None and limit is not None and read >= limit),
            "scope": scope, "depth": depth,
            "worst_ns": round(min(x["slack"] for x in paths), 3) if paths else None,
            "groups": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
            **({"all": stats(paths)} if paths else {}), "rows": out_rows}


def windows(path: Path) -> list[dict[str, Any]]:
    """``phys_windows.tsv`` -> per window: slice sites and cells by group and class."""
    out: dict[int, dict[str, Any]] = {}
    for row in _tsv(path):
        if len(row) != 4:
            continue
        w, group, cls, n = int(row[0]), row[1], row[2], int(row[3])
        win = out.setdefault(w, {"slices": 0, "groups": defaultdict(dict)})
        if group == "(sites)":
            win["slices"] = n
        else:
            win["groups"][group][cls] = n
    return [{"window": w, "slices": v["slices"], "groups": dict(v["groups"])}
            for w, v in sorted(out.items())]


def route_status(text: str) -> dict[str, Any]:
    """``report_route_status``: routable nets, fully routed, with errors."""
    def grab(label: str) -> int | None:
        m = re.search(label + r"\D+(\d+)", text)
        return int(m.group(1)) if m else None

    return {"routable_nets": grab(r"# of routable nets"),
            "fully_routed_nets": grab(r"# of fully routed nets"),
            "nets_with_routing_errors": grab(r"# of nets with routing errors"),
            "unrouted_nets": grab(r"# of unrouted nets")}


def complexity(text: str) -> list[dict[str, Any]]:
    """``report_design_analysis -complexity``: Rent exponent and average fan-out per
    module row."""
    rows = []
    header: list[str] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] in ("Instance", "Module"):
            header = [c.lower() for c in cells]
            continue
        if header and len(cells) == len(header):
            r = dict(zip(header, cells, strict=True))
            rows.append({"name": r.get("hierarchical name") or r.get("instance")
                         or r.get("module"), "module": r.get("module"),
                         "rent": _num(r.get("rent", "")),
                         "avg_fanout": _num(r.get("average fanout", "")),
                         "instances": _num(r.get("total instances", ""))})
    return rows


# ── the congestion reading of asp synth --impl ───────────────────────────────────────────


def impl_reading(workdir: str | Path) -> dict[str, Any] | None:
    """What an out-of-context place and route (``asp synth --impl``, ``vivado_ooc.tcl``)
    says about congestion: from its log the placer's and router's levels (the router's
    with the share of the device's tiles at it) and the overlaps after the first routing
    pass; from ``report_design_analysis -congestion`` (``impl_congestion.rpt``) the
    windows, each with its level and the cells in it. None when the run left no log."""
    work = Path(workdir)
    log = work / "vivado.log"
    if not log.is_file():
        return None
    r = run_log(log.read_text(errors="replace"))
    rpt = work / "impl_congestion.rpt"
    windows = congestion_report(rpt.read_text(errors="replace")) if rpt.is_file() else None
    return {"placer_level": r["max_placer_level"], "router_level": r["max_router_level"],
            "router_tiles_pct": r["router_tiles_pct"], "overlaps_first": r["overlaps_first"],
            "router_congestion": r["router_congestion"],
            "windows": windows, "report": str(rpt) if rpt.is_file() else None}


def impl_metrics(c: dict[str, Any] | None) -> dict[str, Any]:
    """The record metrics of :func:`impl_reading` (the names ``asp fit`` records)."""
    if not c:
        return {}
    m: dict[str, Any] = {}
    if c.get("router_level") is not None:
        m["router_congestion_level"] = (c["router_level"], "1")
        if c.get("router_tiles_pct") is not None:
            m["router_congested_tiles_pct"] = (c["router_tiles_pct"], "1")
    if c.get("placer_level") is not None:
        m["placer_congestion_level"] = (c["placer_level"], "1")
    if c.get("overlaps_first") is not None:
        m["route_overlaps_first"] = (c["overlaps_first"], "count")
    return m


def impl_note(c: dict[str, Any] | None, limit: int = 3) -> str:
    """One line: the levels, the overlaps, the worst windows and the cells in them."""
    if not c:
        return ""
    parts = []
    if c.get("router_level") is not None:
        parts.append(f"router congestion level {c['router_level']}"
                     + (f" on {c['router_tiles_pct']} % of tiles"
                        if c.get("router_tiles_pct") is not None else ""))
    else:
        parts.append("router printed no initial-congestion table (Route 35-449; every run "
                     "read so far printed one from level 4 up)")
    if c.get("placer_level") is not None:
        parts.append(f"placer level {c['placer_level']}")
    if c.get("overlaps_first") is not None:
        parts.append(f"{c['overlaps_first']:,} node overlaps after the first routing pass")
    rows = [*((c.get("windows") or {}).get("router") or []),
            *((c.get("windows") or {}).get("placer") or [])]
    rows.sort(key=lambda w: -(w.get("level") or 0))
    for w in rows[:limit]:
        cells = ", ".join(f"{n} {p:g} %" for n, p in w["cells"][:3])
        parts.append(f"window {w['direction']} {w['type']} level {w['level']} {w['window']}"
                     + (f": {cells}" if cells else ""))
    if c.get("windows") is not None and not rows:
        parts.append("report_design_analysis found no congestion window above level 5")
    return "congestion: " + "; ".join(parts)
