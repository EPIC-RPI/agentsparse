"""The platform model of a (board, Vitis shell): one JSON format, written by ``asp
floorplan calibrate`` and by ``asp fit link --write-region``, read by ``asp fit`` (one
region to confine a fit run to) and by ``asp floorplan solve`` (the capacity of every clock
region).

::

    {"format": "agentsparse-platform/1",
     "part": "xcu280-fsvh2892-2L-e", "shell": "xilinx_u280_gen3x16_xdma_1_202211_1",
     "clock_regions_from": "<the checkpoint the capacities were read from>",
     "clock_uncertainty_ns": 0.058,
     "default_region": "SLR0",            # the region asp fit confines to
     "regions": {                         # one per dynamic region (pblock) of the shell
       "SLR0": {"slr": 0, "pblock": "pblock_dynamic_SLR0", "ranges": ["CLOCKREGION_..."],
                "prohibit": [...], "free_lut": 311432, "rule": "...",     # fit link
                "from": "<the checkpoint this region was read from>"}},
     "clock_regions": {                   # calibrate
       "X0Y0": {"slr": 0, "region": "SLR0",
                "sites": {"LUT": 14880, "FF": 29760, "BRAM": 48, "URAM": 0, "DSP": 72},
                "platform": {"LUT": 0, "FF": 3806, "BRAM": 0, "URAM": 0, "DSP": 0}}},
     "memory": {"HBM": 0, "DDR[0]": 0, "DDR[1]": 1}}   # SLR of each memory port (given)

``sites`` is what the region's pblock offers in that clock region (8 LUT and 16 FF per
slice, BRAM in 18 Kb halves); ``platform`` what the platform's own logic (and any other
compute unit) holds on those sites. A file holds the facts of one (part, shell): writing
into an existing file merges region by region, so the fit's prohibited sites and the
floorplan's capacities stay in one file, and refuses another part or shell, a reading
without a shell into a file that names one, and a region whose pblock or ranges differ from
the file's (another shell's layout). Each section records the checkpoint it came from.
The earlier flat region file (one region, its keys at the top) is still read.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import FloorplanError

FORMAT = "agentsparse-platform/1"
RESOURCES = ("LUT", "FF", "BRAM", "URAM", "DSP")
REGION_PBLOCK = re.compile(r"^pblock_dynamic_SLR(\d+)$")


def region_name(pblock: str) -> str:
    """``SLR<n>`` for the shells' ``pblock_dynamic_SLR<n>``, else the pblock's name."""
    m = REGION_PBLOCK.match(pblock)
    return f"SLR{m.group(1)}" if m else pblock


def _legacy(doc: dict[str, Any]) -> dict[str, Any]:
    """The flat single-region file as a model."""
    region = {k: v for k, v in doc.items() if k not in ("part", "clock_uncertainty_ns",
                                                        "from", "measured")}
    name = region_name(doc.get("pblock", "region"))
    m = REGION_PBLOCK.match(doc.get("pblock", ""))
    if m:
        region["slr"] = int(m.group(1))
    return {"format": FORMAT, "part": doc.get("part"), "from": doc.get("from"),
            "measured": doc.get("measured"),
            "clock_uncertainty_ns": doc.get("clock_uncertainty_ns"),
            "default_region": name, "regions": {name: region}}


def load(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FloorplanError(f"no platform model at {p} (asp floorplan calibrate <routed "
                             ".dcp> or asp fit link <routed .dcp> --write-region writes one)")
    doc = json.loads(p.read_text())
    if doc.get("format") == FORMAT:
        return doc
    if "ranges" in doc and "pblock" in doc:
        return _legacy(doc)
    raise FloorplanError(f"{p}: not a platform model (format {doc.get('format')!r})")


def merge(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """``new`` written over ``old``: region by region (a region's keys merged), the clock
    regions and memory map replaced when ``new`` has them. Both must name the part, and the
    same one; a shell both name must be the same; a file that names a shell takes no reading
    without one; a file written before shells were recorded takes the reading's. A region
    both hold must have the same pblock and ranges."""
    if not old.get("part") or not new.get("part"):
        raise FloorplanError(f"a merge needs the part on both sides (the file: "
                             f"{old.get('part')!r}, the new reading: {new.get('part')!r})")
    for key in ("part", "shell"):
        if old.get(key) and new.get(key) and old[key] != new[key]:
            raise FloorplanError(f"the file holds {key} {old[key]}, the new reading is of "
                                 f"{new[key]}: one file per part and shell")
    if old.get("shell") and not new.get("shell"):
        raise FloorplanError(f"the file is of shell {old['shell']}, the new reading names "
                             "none (--shell)")
    for n, r in (new.get("regions") or {}).items():
        o = (old.get("regions") or {}).get(n)
        if o and (o.get("pblock") != r.get("pblock")
                  or (o.get("ranges") and r.get("ranges") and o["ranges"] != r["ranges"])):
            raise FloorplanError(f"region {n}: the file's pblock {o.get('pblock')} "
                                 f"{o.get('ranges')} differs from the new reading's "
                                 f"{r.get('pblock')} {r.get('ranges')}: another shell's "
                                 "layout; write a new file")
    out = dict(old)
    for k, v in new.items():
        if k == "regions":
            regs = {n: dict(r) for n, r in (old.get("regions") or {}).items()}
            for n, r in v.items():
                regs[n] = {**regs.get(n, {}), **r}
            out["regions"] = regs
        elif k == "memory":
            out["memory"] = {**(old.get("memory") or {}), **v}
        elif v is not None or k not in out:
            out[k] = v
    # a file written before shells were recorded takes the reading's (asp fit link's
    # region_shell warns when neither names one)
    return out


def save(model: dict[str, Any], path: str | Path, *, merge_into: bool = True) -> Path:
    """Write ``model`` to ``path``, merged into the model there (``merge_into``)."""
    p = Path(path)
    if merge_into and p.is_file():
        model = merge(load(p), model)
    model = {"format": FORMAT, **{k: v for k, v in model.items() if k != "format"}}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, indent=1) + "\n")
    return p


def region(model: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """One region as ``asp fit`` reads it: ``pblock``, ``ranges``, ``prohibit``,
    ``clock_uncertainty_ns``, ``part`` (``name``: default the model's
    ``default_region``)."""
    regs = model.get("regions") or {}
    name = name or model.get("default_region") or (next(iter(regs)) if regs else None)
    if name not in regs:
        raise FloorplanError(f"no region {name!r} in the platform model (it has "
                             f"{', '.join(regs) or 'none'})")
    r = regs[name]
    if not r.get("ranges"):
        raise FloorplanError(f"region {name} has no pblock ranges")
    return {"name": name, "pblock": r.get("pblock", name), "ranges": r["ranges"],
            "prohibit": r.get("prohibit") or [],
            "clock_uncertainty_ns": model.get("clock_uncertainty_ns"),
            "part": model.get("part"), "shell": model.get("shell"),
            "from": r.get("from") or model.get("from"),
            "free_lut": r.get("free_lut"), "rule": r.get("rule")}


# ── calibrate's readings ──────────────────────────────────────────────────────────────────


def _tsv(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    return [ln.split("\t") for ln in path.read_text(errors="replace").splitlines()
            if ln and not ln.startswith("#")]


CR_COLUMNS = ("cr", "slr", "region", "slices", "ramb18", "uram", "dsp",
              "plat_lut", "plat_ff", "plat_b36", "plat_b18", "plat_uram", "plat_dsp",
              "kern_lut", "kern_ff", "kern_b36", "kern_b18", "kern_uram", "kern_dsp",
              "plat_lut_pos", "kern_lut_pos")


def parse_cr(path: str | Path) -> dict[str, dict[str, Any]]:
    """``floorplan_cr.tsv`` (``hwtools/tcl/floorplan_calibrate.tcl``) -> clock region ->
    ``{"slr", "pblock", "sites", "platform", "kernel", "platform_lut_cells"}`` in
    AutoBridge's units (LUT, FF, BRAM in 18 Kb halves, URAM, DSP). LUT is the LUT positions
    taken (the capacity's unit: 8 per slice); ``platform_lut_cells`` the LUT cells, which
    count the two halves of a fractured LUT twice."""
    out: dict[str, dict[str, Any]] = {}
    for i, row in enumerate(_tsv(Path(path)), 1):
        if len(row) != len(CR_COLUMNS):
            raise FloorplanError(f"{path}: row {i} has {len(row)} fields, not "
                                 f"{len(CR_COLUMNS)} (a truncated or foreign file)")
        d = dict(zip(CR_COLUMNS, row, strict=True))
        try:
            n = {k: int(v) for k, v in d.items() if k not in ("cr", "slr", "region")}
        except ValueError as exc:
            raise FloorplanError(f"{path}: row {i} ({d['cr']}): {exc}") from exc
        m = re.search(r"(\d+)$", d["slr"])
        out[d["cr"]] = {
            "slr": int(m.group(1)) if m else None,
            "pblock": None if d["region"] == "-" else d["region"],
            "sites": {"LUT": 8 * n["slices"], "FF": 16 * n["slices"], "BRAM": n["ramb18"],
                      "URAM": n["uram"], "DSP": n["dsp"]},
            "platform_lut_cells": n["plat_lut"],
            "platform": {"LUT": n["plat_lut_pos"], "FF": n["plat_ff"],
                         "BRAM": 2 * n["plat_b36"] + n["plat_b18"], "URAM": n["plat_uram"],
                         "DSP": n["plat_dsp"]},
            "kernel": {"LUT": n["kern_lut_pos"], "FF": n["kern_ff"],
                       "BRAM": 2 * n["kern_b36"] + n["kern_b18"], "URAM": n["kern_uram"],
                       "DSP": n["kern_dsp"]}}
    return out


def parse_pblocks(path: str | Path) -> dict[str, dict[str, Any]]:
    """``floorplan_pblocks.tsv`` -> pblock -> ``{"parent", "ranges"}``."""
    out = {}
    for row in _tsv(Path(path)):
        if len(row) >= 3:
            out[row[0]] = {"parent": row[1], "ranges": row[2].split()}
    return out


def parse_meta(path: str | Path) -> dict[str, str]:
    return {r[0]: r[1] for r in _tsv(Path(path)) if len(r) >= 2}


def parse_memory(text: str | None) -> dict[str, int]:
    """``"HBM=0,DDR[0]=0,DDR[1]=1"`` -> ``{"HBM": 0, "DDR[0]": 0, "DDR[1]": 1}``: the SLR
    of each memory a port can be bound to (``platforminfo`` of the shell says)."""
    out: dict[str, int] = {}
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"([A-Za-z]+(?:\[\d+\])?)\s*=\s*(\d+)", part)
        if not m:
            raise FloorplanError(f"memory map entry {part!r}: write MEM=SLR or MEM[i]=SLR "
                                 "(HBM=0,DDR[0]=0,DDR[1]=1)")
        out[m.group(1)] = int(m.group(2))
    return out


def from_calibration(crs: dict[str, dict[str, Any]], pblocks: dict[str, dict[str, Any]],
                     *, part: str | None, shell: str | None, source: str | None,
                     memory: dict[str, int] | None = None) -> dict[str, Any]:
    """The model a calibration reading gives: every clock region with its capacity and the
    platform's share, and a region per dynamic pblock that holds clock regions."""
    regions: dict[str, dict[str, Any]] = {}
    clock_regions = {}
    for cr, r in sorted(crs.items(), key=lambda kv: cr_xy(kv[0])):
        name = region_name(r["pblock"]) if r["pblock"] else None
        clock_regions[cr] = {"slr": r["slr"], "region": name, "sites": r["sites"],
                             "platform": r["platform"],
                             "platform_lut_cells": r.get("platform_lut_cells")}
        if name and name not in regions:
            pb = pblocks.get(r["pblock"], {})
            regions[name] = {"slr": r["slr"], "pblock": r["pblock"],
                             "ranges": pb.get("ranges") or [], "from": source}
    model: dict[str, Any] = {"format": FORMAT, "part": part, "shell": shell,
                             "clock_regions_from": source, "regions": regions,
                             "clock_regions": clock_regions}
    if regions:
        model["default_region"] = min(regions, key=lambda n: regions[n]["slr"] or 0)
    if memory:
        model["memory"] = memory
    return model


TASK_COLUMNS = ("Total LUTs", "FFs", "RAMB36", "RAMB18", "URAM", "DSP Blocks")


def parse_tasks(text: str) -> dict[str, dict[str, int]]:
    """Per instance, the routed area in a ``report_utilization -hierarchical`` table:
    ``{instance: {LUT, FF, BRAM (18 Kb halves), URAM, DSP}}``. The first row (the cell
    reported) and its reconfigurable wrapper ``inst`` are left out; an instance name met
    at several depths keeps its shallowest row (a report deeper than 2, such as asp fit
    link's, holds children that may share a task's name)."""
    out: dict[str, dict[str, int]] = {}
    depth: dict[str, int] = {}
    head = None
    first = True
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        raw = line.strip().strip("|").split("|")
        cols = [c.strip() for c in raw]
        if cols and cols[0] == "Instance":
            head = cols
            continue
        if not head or len(cols) != len(head):
            continue
        if first:  # the cell the report is of
            first = False
            continue
        d = dict(zip(head, cols, strict=True))
        name = d["Instance"]
        level = len(raw[0]) - len(raw[0].lstrip(" "))
        if name in ("inst", "(inst)") or name.startswith("(") or depth.get(name, 1 << 30) <= level:
            continue
        missing = [c for c in TASK_COLUMNS if c not in d]
        if missing:
            raise FloorplanError(f"the utilization table has no column {', '.join(missing)} "
                                 f"(it has {', '.join(head)})")
        try:
            out[name] = {"LUT": int(d["Total LUTs"]), "FF": int(d["FFs"]),
                         "BRAM": 2 * int(float(d["RAMB36"])) + int(float(d["RAMB18"])),
                         "URAM": int(d["URAM"]), "DSP": int(d["DSP Blocks"])}
        except ValueError as exc:
            raise FloorplanError(f"utilization row {name}: {exc}") from exc
        depth[name] = level
    return out


# ── capacity ──────────────────────────────────────────────────────────────────────────────


def cr_xy(cr: str) -> tuple[int, int]:
    m = re.fullmatch(r"X(\d+)Y(\d+)", cr)
    if not m:
        raise FloorplanError(f"clock region name {cr!r} is not X<n>Y<n>")
    return int(m.group(1)), int(m.group(2))


def grid(model: dict[str, Any]) -> dict[str, int]:
    """Columns, rows, SLRs and rows per SLR of the clock-region grid."""
    crs = model.get("clock_regions") or {}
    if not crs:
        raise FloorplanError("the platform model has no clock regions: asp floorplan "
                             "calibrate <routed .dcp> measures them")
    xs, ys = zip(*(cr_xy(c) for c in crs), strict=True)
    slrs = sorted({r["slr"] for r in crs.values() if r.get("slr") is not None})
    cols, rows = max(xs) + 1, max(ys) + 1
    if not slrs or rows % len(slrs):
        raise FloorplanError(f"{rows} clock-region rows do not split evenly into "
                             f"{len(slrs)} SLRs")
    return {"cols": cols, "rows": rows, "slrs": len(slrs), "rows_per_slr": rows // len(slrs)}


def cr_free(model: dict[str, Any], reserve: float = 0.0) -> dict[str, dict[str, int]]:
    """Per clock region, what the kernel may use: the region's sites less the platform's
    cells there, times ``1 - reserve`` (never below 0)."""
    out = {}
    for cr, r in (model.get("clock_regions") or {}).items():
        out[cr] = {k: max(0, round((r["sites"].get(k, 0) - r["platform"].get(k, 0))
                                   * (1.0 - reserve))) for k in RESOURCES}
    return out


def slr_free(model: dict[str, Any], reserve: float = 0.0) -> dict[int, dict[str, int]]:
    """Per SLR, the sum of :func:`cr_free`."""
    tot: dict[int, dict[str, int]] = defaultdict(lambda: dict.fromkeys(RESOURCES, 0))
    crs = model.get("clock_regions") or {}
    for cr, free in cr_free(model, reserve).items():
        slr = crs[cr]["slr"]
        for k in RESOURCES:
            tot[slr][k] += free[k]
    return dict(sorted(tot.items()))


def slr_sites(model: dict[str, Any]) -> dict[int, dict[str, int]]:
    """Per SLR, the dynamic region's sites (the denominator of a use share)."""
    tot: dict[int, dict[str, int]] = defaultdict(lambda: dict.fromkeys(RESOURCES, 0))
    for r in (model.get("clock_regions") or {}).values():
        for k in RESOURCES:
            tot[r["slr"]][k] += r["sites"].get(k, 0)
    return dict(sorted(tot.items()))


def slr_platform(model: dict[str, Any]) -> dict[int, dict[str, int]]:
    tot: dict[int, dict[str, int]] = defaultdict(lambda: dict.fromkeys(RESOURCES, 0))
    for r in (model.get("clock_regions") or {}).values():
        for k in RESOURCES:
            tot[r["slr"]][k] += r["platform"].get(k, 0)
    return dict(sorted(tot.items()))


def memory_slr(model: dict[str, Any], cat: str, pid: int) -> int:
    """The SLR a memory port is in: ``memory["CAT[pid]"]``, else ``memory["CAT"]``."""
    mem = model.get("memory") or {}
    for key in (f"{cat}[{pid}]", cat):
        if key in mem:
            return int(mem[key])
    raise FloorplanError(f"the platform model does not say which SLR {cat}[{pid}] is in: "
                         f"give asp floorplan calibrate --memory {cat}[{pid}]=<slr>,... "
                         "(platforminfo -p <platform> lists the memories by SLR)")


# ── slots: whole SLRs, or their left and right halves (2026-11-28) ─────────────────────────

SLOT_MODES = ("slr", "half")
_SLOT = re.compile(r"^SLR(\d+)([LR]?)$")


def slot_name(slr: int, half: int | None = None) -> str:
    """``SLR0`` (a whole SLR) or ``SLR0L`` / ``SLR0R`` (its left or right half: clock-region
    columns below or from the grid's middle)."""
    return f"SLR{slr}" + ("" if half is None else "LR"[half])


def parse_slot(name: str) -> tuple[int, int | None]:
    m = _SLOT.match(str(name))
    if not m:
        raise FloorplanError(f"slot {name!r}: SLR<n>, or SLR<n>L / SLR<n>R for a half")
    return int(m.group(1)), ("LR".index(m.group(2)) if m.group(2) else None)


def half_of(x: int, cols: int) -> int:
    """0 (left) for a clock-region column below the middle of ``cols``, else 1."""
    return 0 if x < cols // 2 else 1


def slot_of_cr(model: dict[str, Any], cr: str, mode: str, whole: Any = ()) -> str:
    """The slot of a clock region; with halves, an SLR in ``whole`` is one slot."""
    g = grid(model)
    x, _y = cr_xy(cr)
    slr = (model.get("clock_regions") or {})[cr]["slr"]
    return slot_name(slr, half_of(x, g["cols"]) if mode == "half" and slr not in whole
                     else None)


def slot_names(model: dict[str, Any], mode: str, whole: Any = ()) -> list[str]:
    g = grid(model)
    return [slot_name(s, h) for s in range(g["slrs"])
            for h in ((0, 1) if mode == "half" and s not in whole else (None,))]


def slot_totals(model: dict[str, Any], mode: str, what: str,
                whole: Any = ()) -> dict[str, dict[str, int]]:
    """Per slot, the sum over its clock regions of ``what``: ``sites``, ``platform`` or
    ``free`` (:func:`cr_free`)."""
    if mode not in SLOT_MODES:
        raise FloorplanError(f"slots {mode!r}: one of {', '.join(SLOT_MODES)}")
    tot = {s: dict.fromkeys(RESOURCES, 0) for s in slot_names(model, mode, whole)}
    crs = model.get("clock_regions") or {}
    free = cr_free(model) if what == "free" else None
    for cr, r in crs.items():
        vals = free[cr] if free is not None else r[what]
        s = slot_of_cr(model, cr, mode, whole)
        for k in RESOURCES:
            tot[s][k] += vals.get(k, 0)
    return tot


def slot_range(g: dict[str, int], slot: str) -> str:
    """AutoBridge's (and Vivado's) clock-region rectangle of a slot."""
    slr, half = parse_slot(slot)
    y0, y1 = slr * g["rows_per_slr"], slr * g["rows_per_slr"] + g["rows_per_slr"] - 1
    x0, x1 = ((0, g["cols"] - 1) if half is None else
              (0, g["cols"] // 2 - 1) if half == 0 else (g["cols"] // 2, g["cols"] - 1))
    return f"CLOCKREGION_X{x0}Y{y0}:CLOCKREGION_X{x1}Y{y1}"


def slot_distance(a: str, b: str) -> int:
    """Slots crossed between two slots: SLR boundaries plus one for a left-right change
    (AutoBridge's own distance, which it pipelines)."""
    (sa, ha), (sb, hb) = parse_slot(a), parse_slot(b)
    return abs(sa - sb) + (1 if ha is not None and hb is not None and ha != hb else 0)


def slot_path(a: str, b: str) -> list[str]:
    """The slots a wire from ``a`` to ``b`` enters after ``a``, in order: along the SLRs in
    ``a``'s half, then across to ``b``'s half in ``b``'s SLR."""
    (sa, ha), (sb, hb) = parse_slot(a), parse_slot(b)
    step = 1 if sb > sa else -1
    out = [slot_name(sa + step * k, ha) for k in range(1, abs(sb - sa) + 1)]
    if ha is not None and hb is not None and ha != hb:
        out.append(slot_name(sb, hb))
    return out
