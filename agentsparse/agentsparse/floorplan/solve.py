"""``asp floorplan solve``: AutoBridge (MIT, external; its own Python environment with the
open CBC solver through python-mip) assigns each task of a task graph to an SLR within the
platform model's capacity.

The work here is plain Python on both sides of the solver: :func:`autobridge_config`
writes AutoBridge's input (its ``pre-floorplan`` configuration: task and port vertices,
FIFO and AXI edges, pre-assignments), ``ab_driver.py`` runs in AutoBridge's interpreter
with a device built from the platform model in place of AutoBridge's built-in tables, and
:func:`read_result` turns its annotated configuration into ``floorplan.json``.

Two of the recipe's rules are behaviours of this step (docs/floorplan.md):

- rule 1: a DDR port bound in the connectivity is checked against its SLR's predicted use
  (:func:`ddr_check`): a controller in an SLR the kernel crowds is named, with HBM as the
  way out (a platform DDR controller's clock is not scaled by the link: a crowded SLR
  there leaves no bitstream);
- rule 2: every task with a memory port is pre-assigned to its memory's SLR (no AXI master
  crosses an SLR); with half-SLR slots, an HBM port's task to the half its channel's port
  is in (:data:`HBM_HALF_PORTS`).

Slots (``--slots``): whole SLRs (``slr``, the measured recipe), or the left and right halves
of each (``half``, AutoBridge's own eight-way partition, 2026-11-28). With halves, a slot
holding the platform's HBM or static logic is seen as such: a routed link of 2026-11-27 held
SLR0 at 73 % of its slices on average but its right half at 90 %. ``--balance`` (the default
with halves) searches the lowest predicted occupancy that every slot can be held to
(:func:`balanced_solve`), so the worst slot is minimised, not only the wires between slots.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import FloorplanError
from . import platform as pm
from .platform import RESOURCES

# Two routed U280 links of our own decode kernel (not in this repository) ground the
# constants below: link A, a whole-SLR floorplan of 32 HBM masters, met 300 MHz; link B,
# 12 masters, routed but missed 300 MHz (scaled to 189 MHz). Their per-cell LUT census and
# per-column Laguna use were read from their routed checkpoints (asp fit link, 2026-11-28).
FORMAT = "agentsparse-floorplan/1"
DRIVER = Path(__file__).resolve().parent / "ab_driver.py"
ADDR_W, RESP_W = 64, 2  # an AXI edge's width: two data, two address, a response, control
AXI_CTRL_W = 50
SLR_LEVEL = "SLR_LEVEL_FLOORPLANNING"
HALF_LEVEL = "HALF_SLR_LEVEL_FLOORPLANNING"
# Rule 2 with halves: the HBM ports of a U280 shell sit along the bottom of SLR0, ports
# 0-15 under its left half and 16-31 under its right (AutoBridge's own U280 table, which
# pre-assigns them so); v++ connects HBM[n] through port n unless told otherwise. Another
# part's memories, and DDR, keep the whole SLR (the solver picks the half).
HBM_HALF_PORTS = {"xcu280": 16}
# SLR crossings with halves: a wire between SLRs goes through the Laguna columns of its
# half only. AutoBridge's own model: two Laguna columns of 1440 wires per clock-region
# column, the U280's right half less 1.5 columns (the static region, the platform's
# crossings). Its SLR-level limit on one boundary's FIFO wires (15000 of 8 columns' 23040)
# is about 65 %; a half above :data:`SLL_HALF_WARN` of its own is warned of: a link of
# 2026-09 with half-SLR pblocks, its wide streams crossing in a few right-hand columns,
# did not route (local SLL demand above 120 %).
LAGUNA_WIRES_PER_CR = 2880
LAGUNA_RESERVED_CR = {"xcu280": 1.5}
# The Laguna columns (1,440 SLL wires each) the kernel can use at an SLR boundary, per half
# (links A and B): clock-region columns X1-X4 in
# practice. X5-X7 carry the static shell (its blp and the HBM subsystem at 100-215 % in
# both links), X0 went unused in both. So 6 Laguna columns under a left half (X1-X3) and
# about 3 under a right one (X4 and the part of X5 the shell leaves), not AutoBridge's 8
# and 5.
LAGUNA_USABLE = {"xcu280": {"L": 6, "R": 3}}
LAGUNA_WIRES_PER_COLUMN = 1440
SLL_HALF_WARN = 0.55
# Link A's level (2026-11-28): it met 300 MHz with 52 % of the usable SLR0|1 Laguna in FIFO
# wires; a half above SLL_HALF_WARN of its usable columns is warned of. Two links only: the
# link B failed at a similar total (53 %), so the bundle at one task is the other check.
# Rule 1: an SLR holding a DDR controller above this share of its slices (CLB occupancy,
# kernel and platform together) is called crowded; a link was seen to write no bitstream
# above 85 to 90 % CLB use in the controller's SLR. Slices fill faster than LUT positions
# (control sets, SRLs, pinned relay stages): a routed link of 2026-11-27 held 68.4 % of
# SLR0's LUT positions in 94.6 % of its slices, and the DDR[0] controller's clock failed.
# The occupancy is estimated from the solver's LUT share by a factor measured on a routed
# link against the floorplan it was built from (--occupancy-from with
# --calibration-floorplan, :func:`occupancy_calibration`).
DDR_CROWD = 0.85
MIN_CAL_SHARE = 0.2  # an SLR predicted below this share uses the pooled factor
# The recipe's area bounds (AutoBridge's own defaults are 0.70 and 0.50).
MAX_AREA, MIN_AREA = 0.55, 0.40


def autobridge_python() -> str | None:
    """The interpreter of AutoBridge's environment: ``$ASP_AUTOBRIDGE_PYTHON``, else the
    site file's ``autobridge_python`` (docs/site-setup.md), else None."""
    from agentsparse.hwtools.site import load_site

    path = os.environ.get("ASP_AUTOBRIDGE_PYTHON") or load_site().get("autobridge_python")
    return str(Path(str(path)).expanduser()) if path else None


def find_autobridge(given: str | None = None) -> str:
    """The interpreter to run, checked to import ``autobridge`` and ``mip``; the error
    names what to install and where to say it is."""
    exe = given or autobridge_python()
    if not exe:
        raise FloorplanError(
            "AutoBridge not found: install it (MIT, github.com/Licheng-Guo/AutoBridge, "
            "with python-mip for the open CBC solver) in an environment of its own and name "
            "that environment's python in the site file (\"autobridge_python\": "
            "\"<env>/bin/python\"), in $ASP_AUTOBRIDGE_PYTHON, or with --autobridge")
    if not Path(exe).is_file():
        raise FloorplanError(f"AutoBridge's python {exe} does not exist")
    from agentsparse.hwtools import launch

    r = launch.python(["-I", "-c", "import autobridge.main, mip"], exe=exe, timeout=120)
    if not r.ok:
        raise FloorplanError(f"{exe} cannot import autobridge and mip: "
                             f"{r.why()}: {r.output.strip().splitlines()[-1:]}")
    return exe


def device_model(model: dict[str, Any]) -> dict[str, Any]:
    """What ``ab_driver.py`` builds AutoBridge's device from: the grid and each clock
    region's free capacity (:func:`platform.cr_free`). AutoBridge's four-way partition
    wants a power-of-two SLR count: a three-SLR part gets an empty fourth, as AutoBridge's
    own U280 table does."""
    g = pm.grid(model)
    free = pm.cr_free(model)
    n = g["slrs"]
    return {"part": model.get("part"), "cols": g["cols"], "rows": g["rows"],
            "rows_per_slr": g["rows_per_slr"], "slrs": n,
            "autobridge_slr_num": 4 if n in (3, 4) else n,
            "cr_area": {f"{x},{y}": free[cr] for cr in free for x, y in [pm.cr_xy(cr)]}}


def slr_range(g: dict[str, int], slr: int) -> str:
    """AutoBridge's name of a whole SLR: its clock-region rectangle."""
    y0 = slr * g["rows_per_slr"]
    return (f"CLOCKREGION_X0Y{y0}:CLOCKREGION_X{g['cols'] - 1}Y"
            f"{y0 + g['rows_per_slr'] - 1}")


def port_slot(model: dict[str, Any], cat: str, pid: int, slots: str = "slr",
              whole: Any = ()) -> str:
    """The slot a memory port (and, rule 2, its task) is pre-assigned to: its SLR, or with
    halves an HBM port's half (:data:`HBM_HALF_PORTS`), else the whole SLR."""
    s = pm.memory_slr(model, cat, pid)
    per = next((n for k, n in HBM_HALF_PORTS.items()
                if str(model.get("part") or "").startswith(k)), None)
    if slots == "half" and cat == "HBM" and per and s not in whole:
        return pm.slot_name(s, 0 if pid < per else 1)
    return pm.slot_name(s)


def port_region(model: dict[str, Any], g: dict[str, int], cat: str, pid: int,
                slots: str = "slr", whole: Any = ()) -> str:
    """The clock-region rectangle of :func:`port_slot`."""
    return pm.slot_range(g, port_slot(model, cat, pid, slots, whole))


def autobridge_config(graph: dict[str, Any], model: dict[str, Any],
                      connectivity: dict[str, tuple[str, int]], *,
                      max_area: float = MAX_AREA, min_area: float = MIN_AREA,
                      search_s: int = 300, groups: list[list[str]] | None = None,
                      work_dir: str = ".", slots: str = "slr",
                      nontask: dict[str, int] | None = None,
                      pins: list[dict[str, Any]] | None = None,
                      whole: Any = ()) -> dict[str, Any]:
    """AutoBridge's input for ``graph`` on ``model``. A port vertex has no area (the
    platform's memory subsystem is already out of the capacities); every task with a
    memory port is pre-assigned to its memory's SLR (rule 2).
    ``groups``: sets of tasks AutoBridge keeps in one region (a unit and the memory task
    it sends requests to, whose round trip the wire count alone does not price)."""
    g = pm.grid(model)
    vertices: dict[str, Any] = {}
    edges: dict[str, Any] = {}
    pinned: dict[str, set[str]] = defaultdict(set)  # task -> the slots of its ports
    for inst, t in graph["tasks"].items():
        # "module" is AutoBridge's key for a vertex's area (main.get_area_section maps
        # module -> area): one per instance, or every instance of a module takes the last
        # one's area (2026-11-28: lanes zeroed in one copy of the areas made all 22 free to
        # the solver, which packed them into a half it then reported at 100 %)
        area = {k: int(t["area"][k]) for k in RESOURCES}
        if nontask:  # half mode: the design's own FIFOs and adapters, with their consumer
            area["LUT"] += int(nontask.get(inst, 0))
        vertices[f"TASK_VERTEX_{inst}"] = {"module": inst, "task_module": t["module"],
                                          "instance": inst, "area": area,
                                          "category": "TASK_VERTEX"}
        for p in t.get("ports") or []:
            name = p["name"]
            if name not in connectivity:
                raise FloorplanError(f"port {name} of task {inst}: no sp= line binds it in "
                                     "the connectivity file")
            cat, pid = connectivity[name]
            pv = f"PORT_VERTEX_{name}_external_controller"
            vertices[pv] = {"module": f"external_{cat}_controller", "top_arg_name": name,
                            "area": dict.fromkeys(RESOURCES, 0), "category": "PORT_VERTEX",
                            "port_cat": cat, "port_id": pid}
            w = int(p.get("width") or 0)
            edges[f"AXI_EDGE_axi_edge_from_{name}_to_{inst}"] = {
                "produced_by": pv, "consumed_by": f"TASK_VERTEX_{inst}",
                "width": 2 * w + 2 * ADDR_W + RESP_W + AXI_CTRL_W, "depth": 0,
                "category": "AXI_EDGE", "port_name": name}
            pinned[inst].add(port_slot(model, cat, pid, slots, whole))
    for name, f in graph["fifos"].items():
        edges[f"FIFO_EDGE_{name}"] = {"produced_by": f"TASK_VERTEX_{f['from']}",
                                      "consumed_by": f"TASK_VERTEX_{f['to']}",
                                      "width": int(f["width"]),
                                      "depth": 0 if nontask else int(f["depth"]),
                                      "instance": name, "category": "FIFO_EDGE"}
    pre_assign: dict[str, list[str]] = defaultdict(list)
    for vn, v in vertices.items():
        if v["category"] == "PORT_VERTEX":
            pre_assign[port_region(model, g, v["port_cat"], v["port_id"], slots,
                                   whole)].append(vn)
    # --pin: one slot is AutoBridge's own pre-assignment; a set of slots is a constraint our
    # driver adds (asp_allowed_slots: the vertex in none of the other slots)
    allowed: dict[str, list[list[int]]] = {}
    pin_pre: list[tuple[str, str]] = []
    for pin in pins or []:
        for inst in pin["tasks"]:
            if inst in pinned:
                raise FloorplanError(f"--pin {pin['name']}: {inst} has a memory port, which "
                                     f"pins it to {', '.join(sorted(pinned[inst]))} (rule 2)")
            if len(pin["slots"]) == 1:
                pin_pre.append((pm.slot_range(g, pin["slots"][0]), f"TASK_VERTEX_{inst}"))
            else:
                allowed[f"TASK_VERTEX_{inst}"] = [
                    [pm.parse_slot(x)[0], -1 if pm.parse_slot(x)[1] is None
                     else pm.parse_slot(x)[1]] for x in pin["slots"]]
    for inst, where in sorted(pinned.items()):
        slrs = {pm.parse_slot(x)[0] for x in where}
        if len(slrs) > 1:
            raise FloorplanError(f"task {inst} has memory ports in two SLRs "
                                 f"({', '.join(sorted(where))}): it cannot be pinned")
        # ports in both halves of one SLR: the whole SLR (the solver picks the half)
        one = next(iter(where)) if len(where) == 1 else pm.slot_name(slrs.pop())
        pre_assign[pm.slot_range(g, one)].append(f"TASK_VERTEX_{inst}")
    for region, vn in pin_pre:
        pre_assign[region].append(vn)
    grouping = []
    for grp in groups or []:
        bad = [i for i in grp if i not in graph["tasks"]]
        if bad or len(grp) < 2:
            raise FloorplanError(f"group {','.join(grp)}: "
                                 + (f"no task {', '.join(bad)}" if bad else "name two tasks"))
        grouping.append([f"TASK_VERTEX_{i}" for i in grp])
    return {"work_dir": work_dir, "part_num": model.get("part") or "unknown",
            "edges": edges, "vertices": vertices,
            "floorplan_pre_assignments": dict(pre_assign), "grouping_constraints": grouping,
            "floorplan_strategy": HALF_LEVEL if slots == "half" else SLR_LEVEL,
            "asp_allowed_slots": allowed,
            "max_area_limit": max_area, "min_area_limit": min_area,
            "max_search_time": int(search_s)}


def run_autobridge(config: dict[str, Any], device: dict[str, Any], out: Path, *,
                   exe: str, timeout: float = 3600) -> dict[str, Any]:
    """Run ``ab_driver.py`` in AutoBridge's interpreter; its annotated configuration."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg, dev, res = (out / "autobridge-config.json", out / "autobridge-device.json",
                     out / "autobridge-result.json")
    cfg.write_text(json.dumps(config, indent=1) + "\n")
    dev.write_text(json.dumps(device, indent=1) + "\n")
    res.unlink(missing_ok=True)
    from agentsparse.hwtools import launch

    r = launch.python(["-I", str(DRIVER), str(dev), str(cfg), str(res)], exe=exe, cwd=out,
                      timeout=timeout)
    (out / "autobridge.log").write_text(r.output)
    if not res.is_file():  # a FAILED floorplan still writes its result (read_result)
        tail = r.output.splitlines()[-12:]
        raise FloorplanError(f"AutoBridge failed ({r.why() or 'no result'}; "
                             f"{out / 'autobridge.log'}):\n  " + "\n  ".join(tail))
    return json.loads(res.read_text())


def _slot_of(v: dict[str, Any], g: dict[str, int], slots: str) -> str:
    """The slot of a vertex in AutoBridge's result (``floorplan_region``:
    ``CR_X0Y0_To_CR_X3Y3``)."""
    m = re.search(r"CR_X(\d+)Y(\d+)_To_CR_X(\d+)Y(\d+)", v.get("floorplan_region", ""))
    if not m:
        if slots == "slr" and isinstance(v.get("SLR"), int):
            return pm.slot_name(v["SLR"])
        raise FloorplanError(f"AutoBridge gave vertex {v.get('instance')} no region")
    x0, y0, x1, _y1 = map(int, m.groups())
    slr = y0 // g["rows_per_slr"]
    if slots == "slr":
        return pm.slot_name(slr)
    h0, h1 = pm.half_of(x0, g["cols"]), pm.half_of(x1, g["cols"])
    if h0 != h1:
        raise FloorplanError(f"AutoBridge placed {v.get('instance')} in a whole SLR "
                             f"({v['floorplan_region']}), not a half: its eight-way partition "
                             "failed and it fell back to SLR level; solve with --slots slr, or "
                             "loosen --max-area")
    return pm.slot_name(slr, h0)


def read_result(result: dict[str, Any], graph: dict[str, Any],
                model: dict[str, Any], cal: dict[str, Any] | None = None,
                slots: str = "slr", rw: frozenset[str] = frozenset(),
                whole: Any = ()) -> dict[str, Any]:
    """``floorplan.json``: each task's SLR and slot, each FIFO's SLR distance, slot distance
    (``hops``) and AutoBridge's pipeline path length, the predicted use of each SLR and
    each slot. With halves, an SLR in ``whole`` is one slot: its tasks' half is AutoBridge's
    internal split, dropped (Vivado places them anywhere in the SLR)."""
    if result.get("floorplan_status") != "SUCCEED":
        raise FloorplanError("AutoBridge found no floorplan (status "
                             f"{result.get('floorplan_status')}): loosen --max-area, or "
                             "check the task areas against the platform's capacity")
    g = pm.grid(model)
    slot: dict[str, str] = {}
    for v in result["vertices"].values():
        if v["category"] == "TASK_VERTEX":
            slot[v["instance"]] = _slot_of(v, g, slots)
    slot = {i: pm.slot_name(pm.parse_slot(x)[0]) if pm.parse_slot(x)[0] in whole else x
            for i, x in slot.items()}
    slr = {i: pm.parse_slot(x)[0] for i, x in slot.items()}
    missing = sorted(set(graph["tasks"]) - set(slr))
    if missing:
        raise FloorplanError(f"AutoBridge placed no SLR for {', '.join(missing)}")
    fifos = {}
    for e in result["edges"].values():
        if e["category"] == "FIFO_EDGE":
            f = graph["fifos"][e["instance"]]
            fifos[e["instance"]] = {"from": f["from"], "to": f["to"],
                                    "dist": abs(slr[f["from"]] - slr[f["to"]]),
                                    "hops": pm.slot_distance(slot[f["from"]], slot[f["to"]]),
                                    "path": len(e.get("path") or [])}
    out = {"format": FORMAT, "top": graph.get("top"), "strategy":
           result.get("floorplan_strategy"), "slots": slots, "slr": dict(sorted(slr.items())),
           "fifos": dict(sorted(fifos.items())), "round_trips": round_trips(graph, slr),
           "boundary_wires": boundary_wires(graph, slr),
           "use": predicted_use(graph, model, slr, cal),
           "slot_use": slot_use(graph, model, slot, cal, slots, rw, whole)}
    out["grid"] = g
    out["bundles"] = {k: v[:8] for k, v in bundles(graph, slr, slot if slots == "half"
                                                    else None).items()}
    if slots == "half":
        out["slot"] = dict(sorted(slot.items()))
        out["whole_slrs"] = sorted(whole)
        out["half_boundary_wires"] = half_boundary_wires(graph, slot)
        out["whole_arrivals"] = whole_arrivals(graph, slot)
        out["half_boundary_capacity"] = half_boundary_capacity(model, g)
        for s, u in out["use"].items():  # an SLR's occupancy: its halves', by their sites
            if int(s) in whole:
                u["occupancy"] = out["slot_use"][pm.slot_name(int(s))]["occupancy"]
                continue
            halves = [out["slot_use"][pm.slot_name(int(s), h)] for h in (0, 1)]
            if all(h["occupancy"] is not None for h in halves):
                tot = sum(h["sites_lut"] for h in halves)
                u["occupancy"] = round(sum(h["occupancy"] * h["sites_lut"] for h in halves)
                                       / tot, 4) if tot else None
    return out


def boundary_wires(graph: dict[str, Any], slr: dict[str, int]) -> dict[str, int]:
    """Per SLR boundary (``"0-1"``: between SLR0 and SLR1), the FIFO data wires crossing it:
    each FIFO's width on every boundary between its producer's and consumer's SLR."""
    out: dict[str, int] = {}
    for f in graph["fifos"].values():
        a, b = sorted((slr[f["from"]], slr[f["to"]]))
        for s in range(a, b):
            out[f"{s}-{s + 1}"] = out.get(f"{s}-{s + 1}", 0) + int(f["width"])
    return dict(sorted(out.items()))


# The crossing at one task end (since 2026-11-28): the aggregate share did not separate
# link A (met; its widest bundle at one task 462 wires, both directions) from link B
# (failed; 1,321 at d_qkv, 1,287 at p_wr, 1,161 at K_demux, 772 at d_swiglu and d_had),
# against 2,880 SLL wires a clock-region column. Provisional, two links: warn above
# BUNDLE_WARN at one task.
BUNDLE_WARN = 600


def crossing_keys(a: str, b: str) -> list[str]:
    """The SLR boundaries a FIFO from slot ``a`` to slot ``b`` crosses, each keyed by the
    half whose Laguna columns it uses (``"0-1L"``), as apply pins its relay stages
    (``apply.slot_relay_pins``): along the producer's half; from a whole-SLR producer, the
    last boundary in the consumer's half (the relay's last stage is pinned there) and any
    earlier one unkeyed (``"0-1"``: Vivado places the stages between). 2026-11-28 (a
    review): every crossing from a whole slot was unkeyed, so 16 weight streams ending in
    one half showed in neither half's share. A relay through a whole SLR (a half producer
    across it, ``--whole-slr 1``) still counts on the producer's half at both boundaries,
    although its middle stage is free in that SLR: it may over-count that half, the safe
    side."""
    (sa, ha), (sb, hb) = pm.parse_slot(a), pm.parse_slot(b)
    last = sb - 1 if sb > sa else sb
    out = []
    for s in range(min(sa, sb), max(sa, sb)):
        h = ha if ha is not None else (hb if s == last else None)
        out.append(f"{s}-{s + 1}" + ("" if h is None else "LR"[h]))
    return out


def bundles(graph: dict[str, Any], slr: dict[str, int], slot: dict[str, str] | None = None
            ) -> dict[str, list[list[Any]]]:
    """Per SLR boundary (with halves, and half: ``0-1L``, :func:`crossing_keys`), each
    task's crossing bundle: the FIFO wires crossing that boundary with one end at the task
    (as producer or consumer), widest first. A task in a whole-SLR slot counts its end
    under the boundary (``0-1``): its streams into several halves all leave from it."""
    out: dict[str, dict[str, int]] = {}
    for f in graph["fifos"].values():
        a, b = slr[f["from"]], slr[f["to"]]
        keys = (crossing_keys(slot[f["from"]], slot[f["to"]]) if slot else
                [f"{s_}-{s_ + 1}" for s_ in range(min(a, b), max(a, b))])
        for key in keys:
            for t in (f["from"], f["to"]):
                k = key.rstrip("LR") if slot and pm.parse_slot(slot[t])[1] is None else key
                out.setdefault(k, {})[t] = out.setdefault(k, {}).get(t, 0) + int(f["width"])
    return {k: sorted(([t, n] for t, n in v.items()), key=lambda x: -x[1])
            for k, v in sorted(out.items())}


def bundle_warnings(fp: dict[str, Any], pins: list[dict[str, Any]] | None = None) -> list[str]:
    """A task whose crossing bundle passes :data:`BUNDLE_WARN`, and (halves) a pin group's
    tasks crossing one boundary with more than :data:`SLL_HALF_WARN` of the Laguna columns
    their half has."""
    out = []
    for b, rows in (fp.get("bundles") or {}).items():
        wide = [(t, n) for t, n in rows if n > BUNDLE_WARN]
        if wide:
            out.append(f"SLR boundary {b}: " + ", ".join(f"{t} {n:,}" for t, n in wide[:5])
                       + f" FIFO wires cross at one task (provisional limit {BUNDLE_WARN}: one "
                       "routed U280 link met 300 MHz with at most 462, one that missed it had "
                       "772 to 1,321); a task's bundle uses the Laguna next to it")
    caps = fp.get("half_boundary_capacity") or {}
    for pin in pins or []:
        members = set(pin["tasks"])
        for b, rows in (fp.get("bundles") or {}).items():
            if not caps.get(b):
                continue
            n = sum(w for t, w in rows if t in members)
            if n > SLL_HALF_WARN * caps[b]:
                out.append(f"--pin {pin['name']}: {n:,} FIFO wires of its tasks cross SLR boundary "
                           f"{b[:-1]} in the {'left' if b[-1] == 'L' else 'right'} half, "
                           f"{100 * n / caps[b]:.0f} % of the {caps[b]:,} its usable Laguna "
                           "columns carry")
    return out


def half_boundary_wires(graph: dict[str, Any], slot: dict[str, str]) -> dict[str, int]:
    """Per SLR boundary and half (``"0-1L"``), the FIFO data wires crossing it
    (:func:`crossing_keys`): each FIFO crosses the SLRs in its producer's half and changes
    half in the consumer's SLR; from a whole-SLR producer, the boundary next to the consumer
    counts in the consumer's half, any other under the boundary (``"0-1"``)."""
    out: dict[str, int] = {}
    for f in graph["fifos"].values():
        for key in crossing_keys(slot[f["from"]], slot[f["to"]]):
            out[key] = out.get(key, 0) + int(f["width"])
    return dict(sorted(out.items()))


def whole_arrivals(graph: dict[str, Any], slot: dict[str, str]) -> dict[str, int]:
    """Per boundary half (``"0-1L"``), the FIFO wires a whole-SLR slot sends into that half
    (part of :func:`half_boundary_wires` there): the crossings whose producer side Vivado
    places freely and whose consumer side is pinned in the half."""
    out: dict[str, int] = {}
    for f in graph["fifos"].values():
        if pm.parse_slot(slot[f["from"]])[1] is not None:
            continue
        for key in crossing_keys(slot[f["from"]], slot[f["to"]]):
            if key[-1] in "LR":
                out[key] = out.get(key, 0) + int(f["width"])
    return dict(sorted(out.items()))


def half_boundary_capacity(model: dict[str, Any], g: dict[str, int]) -> dict[str, int]:
    """The SLR-crossing wires a half offers on each boundary: the Laguna columns the
    kernel can use on a known part (:data:`LAGUNA_USABLE`), else AutoBridge's count."""
    usable = next((u for k, u in LAGUNA_USABLE.items()
                   if str(model.get("part") or "").startswith(k)), None)
    if usable:
        out = {f"{s}-{s + 1}{h}": usable[h] * LAGUNA_WIRES_PER_COLUMN
               for s in range(g["slrs"] - 1) for h in "LR"}
    else:
        half = g["cols"] // 2
        res = next((n for k, n in LAGUNA_RESERVED_CR.items()
                    if str(model.get("part") or "").startswith(k)), 0)
        out = {f"{s}-{s + 1}{h}": int((half - (res if h == "R" else 0)) * LAGUNA_WIRES_PER_CR)
               for s in range(g["slrs"] - 1) for h in "LR"}
    for s in range(g["slrs"] - 1):  # a whole boundary (crossings from a whole-SLR slot)
        out[f"{s}-{s + 1}"] = out[f"{s}-{s + 1}L"] + out[f"{s}-{s + 1}R"]
    return out


def sll_warnings(fp: dict[str, Any]) -> list[str]:
    """Each half (or whole boundary) whose FIFO wires pass :data:`SLL_HALF_WARN` of its
    usable crossing capacity."""
    cap = fp.get("half_boundary_capacity") or {}
    wires = fp.get("half_boundary_wires") or {}
    arr = fp.get("whole_arrivals") or {}
    out = []
    for b, n in wires.items():
        if not cap.get(b):
            continue
        tot = n if b[-1] in "LR" else sum(wires.get(b + h, 0) for h in ("", "L", "R"))
        if tot > SLL_HALF_WARN * cap[b]:
            where = (f"{'left' if b[-1] == 'L' else 'right'} half" if b[-1] in "LR"
                     else "both halves (a whole-SLR slot crosses it)")
            if arr.get(b):
                where += f" ({arr[b]:,} of its wires from a whole-SLR slot, ending here)"
            out.append(f"SLR boundary {b.rstrip('LR')}, {where}: {tot:,} FIFO wires cross it, "
                       f"{100 * tot / cap[b]:.0f} % of the {cap[b]:,} its usable Laguna columns "
                       f"carry; above {100 * SLL_HALF_WARN:.0f} % (a routed U280 link met "
                       "300 MHz with 52 % of SLR0|1's usable columns); --pin wide streams' "
                       "ends to one SLR, or rebind memory ports")
    return out


# The design's own non-task logic, from link A's routed cell census: an async_mmap
# adapter 1,107 LUT read-only or 1,979 read-write (graph.json does not say which: modules
# named in --rw-ports are read-write); a FIFO or relay station is SRL-based, about half a LUT
# a bit at real depth 16 or less and one LUT a bit a 32 entries above (this model
# over-predicts by about 11 %: Vivado trims unread bits); a relay station's real depth is
# its depth + 2 x LEVEL + 4. Counted in half mode only, once: in AutoBridge's vertex areas
# (FIFOs given depth 0 there, so it charges none of its own) and in the reported occupancy.
ADAPTER_LUT = {"ro": 1107, "rw": 1979}
FIFO_CTRL_LUT = 10


def fifo_lut(width: int, depth: int) -> int:
    real = max(int(depth), 4)
    per_bit = 0.5 if real <= 16 else -(-real // 32)
    return int(width * per_bit) + FIFO_CTRL_LUT


def relay_lut(width: int, depth: int, hops: int) -> int:
    return fifo_lut(width, int(depth) + 2 * (1 + 2 * hops) + 4) if hops else fifo_lut(width, depth)


def nontask_lut(graph: dict[str, Any], rw: frozenset[str] = frozenset()) -> dict[str, int]:
    """Per task instance, its share of the design's non-task LUT before placement: its
    inbound FIFOs (as plain FIFOs) and an adapter per async_mmap port."""
    out = {i: 0 for i in graph["tasks"]}
    for f in graph["fifos"].values():
        out[f["to"]] += fifo_lut(int(f["width"]), int(f.get("depth", 2)))
    for i, t in graph["tasks"].items():
        for p in t.get("ports") or []:
            if p.get("async"):
                out[i] += ADAPTER_LUT["rw" if t["module"] in rw else "ro"]
    return out


def round_trips(graph: dict[str, Any], slr: dict[str, int]) -> list[dict[str, Any]]:
    """Pairs of tasks with FIFOs both ways (a request and its response) placed in
    different SLRs: the SLR boundaries one round trip crosses (each a relay station's
    latency, which the solver's wire count does not see)."""
    ways: dict[tuple[str, str], list[str]] = {}
    for name, f in graph["fifos"].items():
        ways.setdefault((f["from"], f["to"]), []).append(name)
    out = []
    for (a, b), names in sorted(ways.items()):
        back = ways.get((b, a))
        if back and a < b and slr[a] != slr[b]:
            out.append({"tasks": [a, b], "fifos": sorted(names + back),
                        "boundaries": 2 * abs(slr[a] - slr[b])})
    return out


UNBALANCED = "Failed to balance reconvergent paths"


def log_warnings(log: str) -> list[str]:
    """What AutoBridge's log says that a reader should see: no latency balancing done."""
    if UNBALANCED in log:
        return ["AutoBridge: \"" + UNBALANCED + "\": no latency balancing of reconvergent "
                "paths was done (harmless when the FIFOs are elastic; a design that relies "
                "on equal path latencies needs FIFO depths checked by hand)"]
    return []


def _measured(path: str | Path, slots: str = "slr"
              ) -> tuple[Path, dict[Any, dict[str, int]]]:
    """Per SLR (``slots`` slr: keys 0, 1, ...) or per half-SLR slot (keys ``SLR0L``, ...),
    the slices, the slices used, and the kernel's and the rest's LUTs of a routed link
    (``asp fit link``'s ``phys_regions.tsv``; ``path`` the file or its directory). The
    halves split the file's clock-region columns at their middle. ``slices_used`` counts
    the static region's slices too, so every slice of the slot is the denominator."""
    f = Path(path)
    f = f / "phys_regions.tsv" if f.is_dir() or not f.suffix else f
    if not f.is_file():
        raise FloorplanError(f"no {f.name} at {path} (asp fit link writes it beside a "
                             "routed link: <out>/fit_link/phys_regions.tsv)")
    rows = []
    for line in f.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 5 or not cols[1].startswith("SLR"):
            continue
        m = re.match(r"X(\d+)Y(\d+)", cols[0])
        rows.append((int(m.group(1)) if m else 0, int(cols[1][3:]), cols[2], cols[3],
                     int(cols[4])))
    ncols = max((r[0] for r in rows), default=0) + 1
    acc: dict[Any, dict[str, int]] = defaultdict(
        lambda: {"sites": 0, "used": 0, "kernel_lut": 0, "other_lut": 0, "kernel_slices": 0,
                 "other_slices": 0, "kernel_lut_sites": 0})
    for x, slr, who, cls, n in rows:
        key = slr if slots == "slr" else pm.slot_name(slr, pm.half_of(x, ncols))
        if who == "sites" and cls in ("SLICEL", "SLICEM"):
            acc[key]["sites"] += n
        elif who == "sites" and cls == "slices_used":
            acc[key]["used"] += n
        elif who == "scope" and cls == "lut":
            acc[key]["kernel_lut"] += n
        elif who == "other" and cls == "lut":
            acc[key]["other_lut"] += n
        elif who == "scope" and cls == "slices":
            acc[key]["kernel_slices"] += n
        elif who == "scope" and cls == "lut_bels":  # LUT sites, SRL and LUTRAM included
            acc[key]["kernel_lut_sites"] += n
        elif who == "other" and cls == "slices":
            acc[key]["other_slices"] += n
    if not any(a["sites"] for a in acc.values()):
        raise FloorplanError(f"{f}: no slice counts by SLR (an asp fit link of an older "
                             "version?)")
    return f, dict(acc)


def occupancy_calibration(path: str | Path, floorplan: dict[str, Any] | None,
                          model: dict[str, Any] | None = None,
                          slots: str = "slr") -> dict[str, Any]:
    """The factor from a solve's predicted LUT share to a routed link's slice occupancy, in
    the solver's own units: per SLR, the slices the link used over its slices, divided by
    the LUT share the floorplan that link was built from predicted for that SLR
    (``use[s].of_sites.LUT``: its tasks' predicted LUTs and the platform model's LUTs over
    the model's sites). The one factor carries what the prediction leaves out: the
    kernel's growth (relay stations, helpers), the platform logic the model does not hold
    (the link's HBM subsystem, its DDR controllers, the static shell) and the packing.
    By construction the calibration's own floorplan predicts its link's occupancy.

    Until 2026-11-27 the first version measured the LUT share over every slice of
    the SLR (static region and the link's whole platform included) and applied it to the
    solver's dynamic-region share with the model's much smaller platform LUTs: the
    floorplan of the link that failed rule 1 at 94.6 % came out at 66 %, with no warning.
    ``floorplan`` is therefore required.

    ``slots`` half (2026-11-28): a model per half-SLR slot instead (``per_slot``,
    :func:`_half_calibration`), on the platform model ``model``."""
    if floorplan is None:
        raise FloorplanError("--occupancy-from needs --calibration-floorplan, the "
                             "floorplan.json that routed link was built from: the factor is "
                             "measured against that floorplan's own prediction (without it "
                             "the two shares are in different units)")
    inputs = (floorplan.get("inputs") or {}).get("platform") or {}
    if slots == "half":
        f, _acc = _measured(path, "half")
        return {"from": str(f), "floorplan_platform": inputs.get("capacity_sha256")
                or inputs.get("sha256"), **_half_calibration(f, floorplan, model)}
    f, acc = _measured(path)
    use = floorplan.get("use") or {}
    per: dict[str, dict[str, float]] = {}
    for slr, a in sorted(acc.items()):
        pred = ((use.get(str(slr)) or {}).get("of_sites") or {}).get("LUT")
        if not a["sites"] or not pred:
            continue
        occ = a["used"] / a["sites"]
        per[str(slr)] = {"occupancy": round(occ, 4), "predicted_share": round(pred, 4),
                         "factor": round(occ / pred, 4), "sites": a["sites"]}
    if not per:
        raise FloorplanError("the calibration floorplan predicts no LUT share in an SLR the "
                             "link measured: is it the floorplan that link was built from?")
    full = [v for v in per.values() if v["predicted_share"] >= MIN_CAL_SHARE] or list(
        per.values())
    pooled = sum(v["occupancy"] * v["sites"] for v in full) / sum(
        v["predicted_share"] * v["sites"] for v in full)
    return {"from": str(f), "factor": round(pooled, 4), "per_slr": per,
            "floorplan_platform": inputs.get("capacity_sha256") or inputs.get("sha256")}


MIN_KERNEL_LUT = 2000  # a half whose link held fewer kernel LUTs takes the pooled ratio
TASK_GROWTH = 1.0  # tasks keep their size in context (0.96 placed / OOC on link A)


def _half_calibration(f: Path, floorplan: dict[str, Any] | None,
                      model: dict[str, Any] | None) -> dict[str, Any]:
    """Per half-SLR slot, the occupancy model ``(platform + kernel_lut * slices_per_lut) /
    slices`` from a routed link (:func:`half_occupancy`), counted in LUT sites (the unit of
    the task areas):

    - ``platform`` (the floor): the slices the link used there that hold no kernel cell,
      the static region, the HBM subsystem and the platform's logic, as the link placed
      them; nothing of the kernel, so nothing of another design is reused;
    - ``slices_per_lut``: the kernel's slices per kernel LUT site there (pooled below
      :data:`MIN_KERNEL_LUT`);
    - ``kernel_lut`` of a new floorplan: its tasks' LUTs and the design's own non-task
      logic (:func:`nontask_lut`, relay stations for its crossings), counted once.

    History (2026-11-28, reviews): a ratio on the platform model's LUT share predicted a half
    with a large fixed floor far too low; a multiplier on LUT cells mixed units; a floor of
    link A's whole non-task logic reused it for every design and was charged again by
    AutoBridge's own FIFO areas. ``floorplan`` is no longer needed (its connectivity, when
    recorded, gives the calibration's HBM masters for :func:`master_check`)."""
    if model is None:
        raise FloorplanError("a calibration of half-SLR slots needs the platform model")
    _f, acc = _measured(f, "half")
    for a in acc.values():  # an older file without lut_bels: the cell count, said below
        a["kl"] = a["kernel_lut_sites"] or a["kernel_lut"]
    unit = "LUT sites" if any(a["kernel_lut_sites"] for a in acc.values()) else (
        "LUT cells (no lut_bels in this phys_regions.tsv: an older asp fit link)")
    ks = sum(a["kernel_slices"] for a in acc.values())
    kl = sum(a["kl"] for a in acc.values())
    pooled_spl = ks / kl if kl else 1 / 8
    per: dict[str, dict[str, Any]] = {}
    for slot, a in sorted(acc.items()):
        if not a["sites"]:
            continue
        own_spl = a["kl"] >= MIN_KERNEL_LUT
        per[slot] = {"occupancy": round(a["used"] / a["sites"], 4), "sites": a["sites"],
                     "floor": max(0, a["used"] - a["kernel_slices"]),
                     # slices holding kernel and platform cells both: in kernel_slices, so
                     # left out of the floor (floor_warnings)
                     "shared_slices": max(0, a["kernel_slices"] + a["other_slices"] - a["used"]),
                     "slices_per_lut": round(a["kernel_slices"] / a["kl"] if own_spl
                                             else pooled_spl, 5),
                     "growth": TASK_GROWTH, "kernel_lut": a["kl"],
                     "kernel_slices": a["kernel_slices"],
                     "how": "measured platform floor + kernel LUT sites x slices per LUT"
                            + ("" if own_spl else "; pooled slices per LUT")}
    if not per:
        raise FloorplanError("the calibration gives no half-SLR slot")
    masters = None
    conn = ((floorplan or {}).get("inputs") or {}).get("connectivity") or {}
    if conn.get("path") and Path(conn["path"]).is_file():
        from . import graph as gm

        masters = sum(1 for c, _p in gm.parse_connectivity(
            Path(conn["path"]).read_text()).values() if c == "HBM")
    return {"slots": "half", "per_slot": per, "growth": TASK_GROWTH,
            "slices_per_lut": round(pooled_spl, 5), "model": "platform", "unit": unit,
            "hbm_masters": masters}


# The HBM subsystem's LUT per master (the floor of the HBM SLR holds it): link A's average
# of the routed hmss cells over its 32 masters (2026-11-28), taken as proportional to
# the masters with no fixed part. One link corroborates it: link B (12 masters) had
# SLR0's measured floor 7.0k slices below link A's, against 20 x 1.8k LUT x 0.197 slices a
# LUT = 7.1k predicted (2026-11-28).
HBM_MASTER_LUT = 1800


def master_correction(cal: dict[str, Any] | None, conn: dict[str, tuple[str, int]],
                      model: dict[str, Any]) -> dict[str, Any] | None:
    """A calibration of halves for this design's HBM masters: when the calibration link had
    another count, the floor of the HBM SLR's halves moves by :data:`HBM_MASTER_LUT` a
    master at that SLR's kernel slices per LUT, split between the halves by their floors.
    Recorded as ``master_correction`` (2026-11-28, a review: it was only warned of)."""
    n = (cal or {}).get("hbm_masters")
    mine = sum(1 for c, _p in conn.values() if c == "HBM")
    if not cal or cal.get("model") != "platform" or n is None or n == mine or not mine:
        return cal
    slr = pm.memory_slr(model, "HBM", 0)
    per = {k: dict(v) for k, v in cal["per_slot"].items()}
    halves = [pm.slot_name(slr, h) for h in (0, 1) if pm.slot_name(slr, h) in per]
    if not halves:
        return cal
    kl = sum(per[h]["kernel_lut"] for h in halves)
    spl = sum(per[h]["kernel_slices"] for h in halves) / kl if kl else cal["slices_per_lut"]
    delta = (mine - n) * HBM_MASTER_LUT * spl
    floors = sum(per[h]["floor"] for h in halves)
    for h in halves:
        share = per[h]["floor"] / floors if floors else 1 / len(halves)
        per[h]["floor"] = max(0, round(per[h]["floor"] + delta * share))
        per[h]["how"] += f"; floor moved for {mine} HBM masters (the link had {n})"
    return {**cal, "per_slot": per, "master_correction": {
        "slr": slr, "calibration_masters": n, "design_masters": mine,
        "floor_slices": round(delta), "lut_per_master": HBM_MASTER_LUT,
        "source": "link A's routed HBM subsystem over its 32 masters; proportional, "
                  "corroborated by one link (link B, 12 masters)"}}


def master_check(cal: dict[str, Any] | None, conn: dict[str, tuple[str, int]]) -> list[str]:
    """What :func:`master_correction` did, said: the calibration link's HBM masters against
    the design's, and the floor moved."""
    mc = (cal or {}).get("master_correction")
    if not mc:
        return []
    return [f"the calibration link had {mc['calibration_masters']} HBM masters, this design "
            f"{mc['design_masters']}: SLR{mc['slr']}'s floor moved by {mc['floor_slices']:,} "
            f"slices ({mc['lut_per_master']:,} LUT a master, from one link's HBM subsystem; "
            "proportional, checked on one other link)"]


def half_occupancy(cal: dict[str, Any] | None, slot: str, kernel_lut: float) -> float | None:
    """A half's predicted slice occupancy with ``kernel_lut`` predicted kernel LUTs in it
    (:func:`_half_calibration`'s model); None without a calibration of halves."""
    m = ((cal or {}).get("per_slot") or {}).get(slot)
    if not m or "floor" not in m:
        return None
    # not clipped at 1.0: an over-full half must score as such (since 2026-11-28)
    return round((m["floor"] + kernel_lut * m["growth"] * m["slices_per_lut"]) / m["sites"], 4)


def half_budget(cal: dict[str, Any] | None, slot: str, cap: float) -> float | None:
    """The predicted kernel LUTs a half takes at occupancy ``cap`` (the inverse of
    :func:`half_occupancy`); negative when its floor alone is above the cap."""
    m = ((cal or {}).get("per_slot") or {}).get(slot)
    if not m or "floor" not in m:
        return None
    return (cap * m["sites"] - m["floor"]) / (m["growth"] * m["slices_per_lut"])


def slot_occupancy(cal: dict[str, Any] | None, slot: str, kernel_lut: float) -> float | None:
    """:func:`half_occupancy` for a half; for a whole-SLR slot, :func:`slr_occupancy`."""
    slr, half = pm.parse_slot(slot)
    return half_occupancy(cal, slot, kernel_lut) if half is not None else \
        slr_occupancy(cal, slr, kernel_lut)


def slot_budget(cal: dict[str, Any] | None, slot: str, cap: float) -> float | None:
    """The kernel LUTs a slot takes at occupancy ``cap`` (the inverse of
    :func:`slot_occupancy`)."""
    slr, half = pm.parse_slot(slot)
    if half is not None:
        return half_budget(cal, slot, cap)
    ms = [((cal or {}).get("per_slot") or {}).get(pm.slot_name(slr, h)) for h in (0, 1)]
    if not all(m and "floor" in m for m in ms):
        return None
    sites = sum(m["sites"] for m in ms)
    ks = sum(m["kernel_slices"] for m in ms)
    kl = sum(m["kernel_lut"] for m in ms)
    spl = ks / kl if kl else cal["slices_per_lut"]
    return (cap * sites - sum(m["floor"] for m in ms)) / spl


def slr_occupancy(cal: dict[str, Any] | None, slr: int, kernel_lut: float) -> float | None:
    """An SLR's predicted occupancy from a calibration of halves (both halves together)."""
    ms = [((cal or {}).get("per_slot") or {}).get(pm.slot_name(slr, h)) for h in (0, 1)]
    if not all(m and "floor" in m for m in ms):
        return None
    sites = sum(m["sites"] for m in ms)
    ks = sum(m["kernel_slices"] for m in ms)
    kl = sum(m["kernel_lut"] for m in ms)
    spl = ks / kl if kl else cal["slices_per_lut"]
    return round((sum(m["floor"] for m in ms) + kernel_lut * spl) / sites, 4)


def factor(cal: dict[str, Any] | None, slr: int, slot: str | None = None) -> float | None:
    """The calibration's factor for ``slr`` (or a half-SLR ``slot``): its own where the
    calibration's floorplan put at least :data:`MIN_CAL_SHARE` of its LUT positions there
    (a nearly empty region's ratio is noise), else the pooled one."""
    if not cal:
        return None
    if cal.get("model") in ("floor", "platform"):
        return None  # halves: the floor model (half_occupancy), not a ratio
    own = (cal.get("per_slr") or {}).get(str(slr))
    if own and own["predicted_share"] >= MIN_CAL_SHARE:
        return float(own["factor"])
    return float(cal["factor"])


def occupancy(lut_share: float | None, cal: dict[str, Any] | None, slr: int,
              slot: str | None = None) -> float | None:
    """The predicted slice occupancy of ``slr`` (or ``slot``) at ``lut_share`` of its LUT
    positions (the solver's units)."""
    f = factor(cal, slr, slot)
    if lut_share is None or f is None:
        return None
    # not clipped at 1.0, as the half model: an over-full SLR is refused (over_full)
    return round(f * lut_share, 4)


# AutoBridge raises its own area limit, without failing, when the tasks fill more of the
# device than the limit allows ("The specified max_area_limit is less than the actual
# usage of the design ... Adjust max_area_limit"): with capacities lowered by caps, a capped
# slot then took more than its cap (seen 2026-11-28: a cap of 46 % gave a slot at 60 %).
RAISED = "Adjust max_area_limit"
# With halves, AutoBridge falls back to a four-way partition and splits each SLR afterwards
# when its eight-way partition fails; the split does not hold each half to its capacity
# (seen 2026-11-28: a half capped at 53 % predicted at 63 %).
FELL_BACK = "eight-way partition failed"


def autobridge_log(where: str | Path) -> str:
    """AutoBridge's output (``autobridge.log``) and its own detailed log, whose path the
    output names ("Running details logged to ..."): its area-limit adjustments and its
    fallbacks are in the latter."""
    out = Path(where) / "autobridge.log"
    text = out.read_text(errors="replace") if out.is_file() else ""
    m = re.search(r"Running details logged to (\S+)", text)
    if m and Path(m.group(1)).is_file():
        text += "\n" + Path(m.group(1)).read_text(errors="replace")
    return text


def cap_breaches(log: str, slots: str) -> str | None:
    """Why a capped solve's floorplan does not hold the caps, from AutoBridge's logs."""
    if RAISED in log:
        return "AutoBridge had to raise its area limit"
    if slots == "half" and FELL_BACK in log:
        return ("AutoBridge's eight-way partition failed and its fallback (whole SLRs, then "
                "split) does not hold each half to its capacity")
    return None


def scaled_device(device: dict[str, Any], max_area: float) -> dict[str, Any]:
    """``device`` with every capacity times ``max_area``: the area limit in the device
    itself, so AutoBridge runs at a limit of 1.0 and a capped slot's capacity is a bound
    (:func:`capped_device`'s arithmetic is the same on either)."""
    return {**device, "cr_area": {k: {r: int(n * max_area) for r, n in v.items()}
                                  for k, v in device["cr_area"].items()}}


def slot_caps(caps: dict[Any, float] | None, model: dict[str, Any], slots: str,
              whole: Any = ()) -> dict[str, float]:
    """``caps`` keyed by slot name: an SLR number caps each of its slots (the lower cap
    wins). Until 2026-11-28 the balance looked caps up by slot name, so ``0=0.8``
    held in its first solve only."""
    names = pm.slot_names(model, slots, whole)
    per: dict[str, float] = {}
    for key, cap in (caps or {}).items():
        if isinstance(key, int) or str(key).isdigit():
            hit = [n for n in names if pm.parse_slot(n)[0] == int(key)]
        else:
            hit = [str(key)] if str(key) in names else []
        if not hit:
            raise FloorplanError(f"--max-occupancy {key}: no such slot (slots: "
                                 f"{', '.join(names)})")
        for n in hit:
            per[n] = min(cap, per.get(n, cap))
    return per


def capped_device(device: dict[str, Any], model: dict[str, Any], caps: dict[Any, float],
                  cal: dict[str, Any] | None, max_area: float, slots: str = "slr", *,
                  floor_ok: bool = False, whole: Any = ()) -> dict[str, Any]:
    """``device`` with each capped slot's LUT capacity lowered so that AutoBridge's
    ``max_area`` share of it keeps the slot's predicted occupancy at or below its cap
    (``caps``: a slot name, or an SLR number for each of its slots -> occupancy; without a
    calibration the LUT share is the occupancy, its lower bound). A cap below what the
    platform alone holds is refused, naming it; with ``floor_ok`` (the balance search) the
    slot then takes no task."""
    if not caps:
        return device
    per = slot_caps(caps, model, slots, whole)
    sites = pm.slot_totals(model, slots, "sites", whole)
    plat = pm.slot_totals(model, slots, "platform", whole)
    free = pm.slot_totals(model, slots, "free", whole)
    area = {k: dict(v) for k, v in device["cr_area"].items()}
    crs = model.get("clock_regions") or {}
    for slot, cap in per.items():
        slr, _h = pm.parse_slot(slot)
        hb = slot_budget(cal, slot, cap) if slots == "half" else None
        f = factor(cal, slr, slot) or 1.0
        # kernel LUT allowed: the floor model of a calibrated half, else the ratio
        budget = hb if hb is not None else cap / f * sites[slot]["LUT"] - plat[slot]["LUT"]
        if budget <= 0 and not floor_ok:
            floor = (slot_occupancy(cal, slot, 0) if hb is not None else
                     min(1.0, f * plat[slot]["LUT"] / sites[slot]["LUT"]))
            what = f"SLR{slr}" if slots == "slr" else slot
            raise FloorplanError(f"--max-occupancy {slot if slots == 'half' else slr}={cap}: "
                                 f"the platform alone puts {what} at a predicted "
                                 f"{100 * floor:.0f} % of its slices, so no task fits under the "
                                 "cap (raise it, or bind its memory elsewhere)")
        fac = max(0.0, budget) / (max_area * free[slot]["LUT"]) if free[slot]["LUT"] else 0
        if fac >= 1:
            continue
        for cr in crs:
            if pm.slot_of_cr(model, cr, slots, whole) == slot:
                x, y = pm.cr_xy(cr)
                area[f"{x},{y}"]["LUT"] = int(area[f"{x},{y}"]["LUT"] * fac)
    return {**device, "cr_area": area}


def slot_use(graph: dict[str, Any], model: dict[str, Any], slot: dict[str, str],
             cal: dict[str, Any] | None = None, slots: str = "slr",
             rw: frozenset[str] = frozenset(), whole: Any = ()) -> dict[str, Any]:
    """Per slot: its tasks' area, their share of what the platform leaves, kernel plus
    platform over its sites, and (with a calibration) the predicted slice occupancy. With
    halves, also the design's own non-task LUT there (``nontask_lut``: inbound FIFOs, the
    relay stations of FIFOs crossing into it, adapters), which the occupancy counts."""
    nont: dict[str, int] = {}
    if slots == "half":
        per_task = nontask_lut(graph, rw)
        for inst, where in slot.items():
            nont[where] = nont.get(where, 0) + per_task[inst]
        for f in graph["fifos"].values():  # a crossing FIFO is a relay: its extra depth
            hops = pm.slot_distance(slot[f["from"]], slot[f["to"]])
            if hops:
                w, d = int(f["width"]), int(f.get("depth", 2))
                nont[slot[f["to"]]] = nont.get(slot[f["to"]], 0) + relay_lut(w, d, hops) \
                    - fifo_lut(w, d)
    free = pm.slot_totals(model, slots, "free", whole)
    sites = pm.slot_totals(model, slots, "sites", whole)
    plat = pm.slot_totals(model, slots, "platform", whole)
    out: dict[str, Any] = {}
    for n in free:
        area = dict.fromkeys(RESOURCES, 0)
        k = 0
        for inst, where in slot.items():
            if where == n:
                k += 1
                for r in RESOURCES:
                    area[r] += graph["tasks"][inst]["area"][r]
        share = round((area["LUT"] + plat[n]["LUT"]) / sites[n]["LUT"], 4) \
            if sites[n]["LUT"] else None
        out[n] = {"tasks": k, "area": area,
                  "of_free": {r: round(area[r] / free[n][r], 4) if free[n][r] else None
                              for r in RESOURCES},
                  "of_sites": {r: round((area[r] + plat[n][r]) / sites[n][r], 4)
                               if sites[n][r] else None for r in RESOURCES},
                  "platform_lut": plat[n]["LUT"], "sites_lut": sites[n]["LUT"]}
        if slots == "half":
            out[n]["nontask_lut"] = nont.get(n, 0)
        ho = slot_occupancy(cal, n, area["LUT"] + nont.get(n, 0)) if slots == "half" else None
        out[n]["occupancy"] = ho if ho is not None else occupancy(share, cal,
                                                                  pm.parse_slot(n)[0], n)
    return out


def whole_split_check(result: dict[str, Any], graph: dict[str, Any], device: dict[str, Any],
                      model: dict[str, Any], whole: Any,
                      nontask: dict[str, int] | None) -> list[str]:
    """AutoBridge still splits a whole-SLR slot into its two halves inside its ILP: a half
    it filled to its capacity there may have pushed a task out of the SLR. Named, so a
    floorplan shaped by that split is not taken for one of the whole SLR."""
    if not whole:
        return []
    g = pm.grid(model)
    cap: dict[str, float] = {}
    for key, v in device["cr_area"].items():
        x, y = map(int, key.split(","))
        slr = y // g["rows_per_slr"]
        if slr in whole:
            n = pm.slot_name(slr, pm.half_of(x, g["cols"]))
            cap[n] = cap.get(n, 0) + v["LUT"]
    use: dict[str, float] = {}
    for v in result["vertices"].values():
        if v["category"] != "TASK_VERTEX":
            continue
        m = re.search(r"CR_X(\d+)Y(\d+)_To", v.get("floorplan_region", ""))
        if not m:
            continue
        slr = int(m.group(2)) // g["rows_per_slr"]
        if slr in whole:
            n = pm.slot_name(slr, pm.half_of(int(m.group(1)), g["cols"]))
            inst = v["instance"]
            use[n] = (use.get(n, 0) + graph["tasks"][inst]["area"]["LUT"]
                      + (nontask or {}).get(inst, 0))
    return [f"{n}: AutoBridge's internal split of whole SLR{pm.parse_slot(n)[0]} filled this half "
            f"to {100 * u / cap[n]:.0f} % of its capacity there: the split, not the SLR, may "
            "have bound the floorplan" for n, u in sorted(use.items())
            if cap.get(n) and u > 0.95 * cap[n]]


def worst_slot(fp: dict[str, Any]) -> tuple[str, float, str] | None:
    """The slot of the highest predicted occupancy (or, uncalibrated, LUT share)."""
    best = None
    for n, u in (fp.get("slot_use") or {}).items():
        occ = u.get("occupancy")
        val, what = (occ, "occupancy") if occ is not None else (
            (u.get("of_sites") or {}).get("LUT"), "LUT share")
        if val is not None and (best is None or val > best[1]):
            best = (n, val, what)
    return best


def sll_share(fp: dict[str, Any]) -> float:
    """The highest FIFO-wire share of usable SLR-crossing capacity: per half, of the
    crossings charged to that half; for a boundary a whole-SLR slot crosses, of everything
    crossing it over both halves' capacity."""
    cap = fp.get("half_boundary_capacity") or {}
    wires = fp.get("half_boundary_wires") or {}
    out = 0.0
    for b, n in wires.items():
        if not cap.get(b):
            continue
        if b[-1] in "LR":
            out = max(out, n / cap[b])
        else:  # whole: all the boundary's crossings over both halves
            out = max(out, sum(wires.get(b + h, 0) for h in ("", "L", "R")) / cap[b])
    return out


# The score (2026-11-28, after the floorplans the crossing term drove to SLR0 at 97-99 %):
# occupancy first, as a hard line, then the crossings. A slot over OCC_HARD loses to any
# floorplan without one; among the rest the lower worst crossing share wins, then the lower
# worst slot. Crossings are warned of at link A's level: it met 300 MHz with 52 % of the
# usable SLR0|1 Laguna in FIFO wires (6,729 of 12,960) and router demand averaging 57-60 %
# per half; link B failed at 53 % with its left half at 77 %.
OCC_TARGET = 0.80  # the worst slot's predicted occupancy the balance bisects toward
OCC_HARD = 0.85


def balance_score(fp: dict[str, Any]) -> tuple[int, float, float]:
    """``(slot over OCC_HARD, worst crossing share, worst slot)``: lower is better."""
    w = worst_slot(fp)
    worst = w[1] if w else 0.0
    return (int(worst > OCC_HARD), round(sll_share(fp), 4), round(worst, 4))


def over_full(fp: dict[str, Any]) -> bool:
    """A slot predicted above 100 % of its slices: no floorplan at all."""
    w = worst_slot(fp)
    return bool(w and w[2] == "occupancy" and w[1] > 1.0)


def occupancy_warnings(fp: dict[str, Any]) -> list[str]:
    """Each slot predicted above :data:`OCC_HARD` of its slices, in every mode (2026-11-28,
    a review: only the balance looked, and a link's solve is --no-balance with caps on some
    slots; an uncapped one was held by AutoBridge's area limit alone). Over 100 % the solve
    is refused (:func:`over_full`)."""
    out = []
    for n, u in (fp.get("slot_use") or {}).items():
        occ = u.get("occupancy")
        if occ is None or occ <= OCC_HARD:
            continue
        out.append(f"{n}: predicted at {100 * occ:.0f} % of its slices, "
                   + ("over 100 %: it cannot hold what the floorplan puts there" if occ > 1.0
                      else f"above {100 * OCC_HARD:.0f} % (read a prediction as +-10 points)")
                   + "; cap it (--max-occupancy) or pin tasks away")
    return out


FLOOR_WARN = 0.02  # a floor error (shared slices) worth naming, in occupancy points


def floor_warnings(fp: dict[str, Any], cal: dict[str, Any] | None) -> list[str]:
    """Where the calibration's floor may be off: ``floor = used - kernel_slices`` leaves out
    the link's slices holding kernel and platform cells both (``shared_slices``; on link A
    SLR0R 4,006, 14.6 % of the half). The model is exact at the link's kernel size; taking
    the shared slices as proportional to the kernel, with ``K`` kernel LUT against the link's
    ``K_cal`` it predicts ``shared x (1 - K / K_cal) / sites`` too low (too high above
    ``K_cal``). Named when that passes :data:`FLOOR_WARN` (since 2026-11-28)."""
    per = (cal or {}).get("per_slot") or {}
    out = []
    for n, u in (fp.get("slot_use") or {}).items():
        slr, half = pm.parse_slot(n)
        ms = [per.get(n)] if half is not None else [per.get(pm.slot_name(slr, h)) for h in (0, 1)]
        if not all(m and "shared_slices" in m for m in ms):
            continue
        shared = sum(m["shared_slices"] for m in ms)
        kcal = sum(m["kernel_lut"] for m in ms)
        sites = sum(m["sites"] for m in ms)
        k = u["area"]["LUT"] + u.get("nontask_lut", 0)
        if not shared or not kcal or not sites:
            continue
        err = shared * (1 - k / kcal) / sites
        if abs(err) >= FLOOR_WARN:
            out.append(f"{n}: the calibration link's kernel shared {shared:,} slices with the "
                       f"platform there (left out of the floor); with {k:,.0f} kernel LUT "
                       f"against the link's {kcal:,} the prediction may be about "
                       f"{100 * abs(err):.0f} points too {'low' if err > 0 else 'high'}")
    return out


def _better(a: dict[str, Any], b: dict[str, Any] | None) -> bool:
    """Whether floorplan ``a`` beats ``b``: not over 100 %, then :func:`balance_score`."""
    if b is None:
        return True
    if over_full(a) != over_full(b):
        return not over_full(a)
    return balance_score(a) < balance_score(b)


def balanced_solve(run, device: dict[str, Any], model: dict[str, Any],
                   cal: dict[str, Any] | None, max_area: float, slots: str, *,
                   caps: dict[Any, float] | None = None, step: float = 0.01,
                   max_runs: int = 8, whole: Any = ()
                   ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The floorplan whose worst slot's predicted occupancy is lowest: AutoBridge first
    with the caps given, then with one cap on every slot, bisected between the best
    floorplan's worst slot and the mean occupancy (no floorplan does better than an even
    spread) until ``step`` or ``max_runs`` solves. ``run(device) -> floorplan`` solves
    once (a :class:`FloorplanError` is a failed solve; a failed first solve bisects from
    1.0). Kept: the best by :func:`_better` (:func:`balance_score`: the worst slot and the
    half-SLR crossings, each against its target). Returns the floorplan and the runs (cap,
    status, worst slot, SLL share)."""
    runs: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    user = slot_caps(caps, model, slots, whole)
    # the first solve too has every slot capped at 100 % under the calibration's model: the
    # platform model alone sized SLR0's left half at AutoBridge's 0.55 of what it leaves
    # and the first solve filled it to 104 % (2026-11-28)
    full = {n: min(1.0, user.get(n, 1.0)) for n in pm.slot_names(model, slots, whole)} \
        if cal and cal.get("per_slot") else user
    try:
        first = run(capped_device(device, model, full, cal, max_area, slots, floor_ok=True,
                                  whole=whole))
    except FloorplanError as exc:  # no first floorplan: bisect from 1.0 (row b, 2026-11-28)
        runs.append({"cap": None, "status": "FAILED", "why": str(exc)[:200]})
        first = None
    if first is not None:
        best = first
        w = worst_slot(first)
        runs.append({"cap": None, "status": "SUCCEED", "worst": list(w) if w else None,
                     "sll": round(sll_share(first), 3)})
        if w is None:
            return first, runs
    ref = best or {"slot_use": {}}
    sites = pm.slot_totals(model, slots, "sites", whole)
    total = sum(v["LUT"] for v in sites.values())
    mean = sum((u.get("occupancy") if u.get("occupancy") is not None else
                (u.get("of_sites") or {}).get("LUT") or 0) * sites[n]["LUT"]
               for n, u in ref["slot_use"].items()) / total if total else 0
    lo, hi = mean, (worst_slot(best)[1] if best else 1.0)
    while hi - lo > step and len(runs) < max_runs:
        mid = round((lo + hi) / 2, 4)
        allc = {n: min(mid, user.get(n, 1.0)) for n in pm.slot_names(model, slots, whole)}
        try:
            fp = run(capped_device(device, model, allc, cal, max_area, slots, floor_ok=True,
                                   whole=whole))
        except FloorplanError as exc:
            runs.append({"cap": mid, "status": "FAILED", "why": str(exc)[:200]})
            lo = mid
            continue
        wf = worst_slot(fp)
        runs.append({"cap": mid, "status": "SUCCEED", "worst": list(wf) if wf else None,
                     "sll": round(sll_share(fp), 3)})
        if _better(fp, best):
            best = fp
        hi = min(mid, wf[1]) if wf else mid
    if best is None:
        raise FloorplanError("no floorplan: AutoBridge failed at every cap tried ("
                             + "; ".join(f"{r['cap']}: {r.get('why', '')[:80]}" for r in runs)
                             + ")")
    return best, runs


def predicted_use(graph: dict[str, Any], model: dict[str, Any],
                  slr: dict[str, int], cal: dict[str, Any] | None = None) -> dict[str, Any]:
    """Per SLR: the tasks' area, their share of what the platform leaves, kernel plus
    platform over the region's sites, and (with a calibration) the predicted slice
    occupancy."""
    free = pm.slr_free(model)
    sites = pm.slr_sites(model)
    plat = pm.slr_platform(model)
    out: dict[str, Any] = {}
    for s in sorted(free):
        area = dict.fromkeys(RESOURCES, 0)
        n = 0
        for inst, where in slr.items():
            if where == s:
                n += 1
                for k in RESOURCES:
                    area[k] += graph["tasks"][inst]["area"][k]
        out[str(s)] = {"tasks": n, "area": area,
                       "of_free": {k: round(area[k] / free[s][k], 4) if free[s][k] else None
                                   for k in RESOURCES},
                       "of_sites": {k: round((area[k] + plat[s][k]) / sites[s][k], 4)
                                    if sites[s][k] else None for k in RESOURCES}}
        out[str(s)]["occupancy"] = occupancy(out[str(s)]["of_sites"]["LUT"], cal, s)
    return out


def ddr_check(floorplan: dict[str, Any], model: dict[str, Any],
              connectivity: dict[str, tuple[str, int]],
              crowd: float = DDR_CROWD, caps: dict[int, float] | None = None) -> list[str]:
    """Rule 1: each DDR memory the connectivity binds whose SLR the floorplan fills above
    ``crowd`` of its slices (the predicted occupancy, kernel and platform together); with
    no occupancy calibration, the check says it read the LUT share only. Also: an SLR
    above its ``caps`` occupancy."""
    out = []
    use = floorplan.get("use") or {}
    seen: set[int] = set()
    for name, (cat, pid) in sorted(connectivity.items()):
        if cat != "DDR":
            continue
        s = pm.memory_slr(model, cat, pid)
        u = use.get(str(s)) or {}
        lut = (u.get("of_sites") or {}).get("LUT")
        occ = u.get("occupancy")
        if lut is None:
            continue
        # slices fill at least as fast as LUT positions: without a calibration the LUT
        # share is the occupancy's lower bound
        low = occ if occ is not None else lut
        if low > crowd:
            what = (f"a predicted {100 * occ:.0f} % of its slices ({100 * lut:.0f} % of its "
                    "LUT positions" if occ is not None else
                    f"{100 * lut:.0f} % of its LUT positions, so at least that share of its "
                    "slices (no occupancy calibration")
            out.append(f"rule 1: port {name} is bound to DDR[{pid}], whose controller is in "
                       f"SLR{s}, and the floorplan fills SLR{s} to {what}; over "
                       f"{100 * crowd:.0f} %): the controller's clock is not scaled by the "
                       "link, so a crowded SLR there can leave no bitstream; bind the port to "
                       "a free HBM channel if its size allows, or cap the SLR "
                       f"(--max-occupancy {s}=0.8)")
        elif occ is None and s not in seen:
            out.append(f"rule 1: DDR[{pid}]'s controller is in SLR{s}, filled to "
                       f"{100 * lut:.0f} % of its LUT positions; its slice occupancy, the "
                       "measure of rule 1, is not known (a routed link held 68 % of an "
                       "SLR's LUT positions in 95 % of its slices): calibrate it with "
                       "--occupancy-from <asp fit link's output of a routed link> and "
                       "--calibration-floorplan <the floorplan.json it was built from>")
        seen.add(s)
    su = floorplan.get("slot_use") or {}
    for key, cap in sorted((caps or {}).items(), key=lambda kv: str(kv[0])):
        names = ([n for n in su if pm.parse_slot(n)[0] == int(key)]
                 if isinstance(key, int) or str(key).isdigit() else [str(key)])
        for n in names:
            u = su.get(n) or {}
            occ = u.get("occupancy")
            val = occ if occ is not None else (u.get("of_sites") or {}).get("LUT")
            if val is not None and val > cap:
                out.append(f"{n}: predicted {'occupancy' if occ is not None else 'LUT share'} "
                           f"{100 * val:.0f} % over its cap {100 * cap:.0f} % "
                           "(--max-occupancy): the solver could not keep it under (tasks "
                           "pinned there by their memory ports?)")
    return out


def parse_pins(items: list[str], graph: dict[str, Any], model: dict[str, Any],
               slots: str, whole: Any = ()) -> list[dict[str, Any]]:
    """``--pin [NAME:]TASKS=SLOTS`` -> ``{"name", "tasks", "slots"}``: TASKS comma-separated
    instance names or globs (each must match), SLOTS one slot or a ``|`` set. A half of an
    SLR in ``whole`` (``--whole-slr``) is refused, alone or in a set: that SLR is one slot,
    and a half there would be held only inside AutoBridge, then dropped (2026-11-28, a
    review: refused with a wrong reason alone, silently widened in a set)."""
    import fnmatch

    out = []
    names = pm.slot_names(model, slots) + [pm.slot_name(s) for s in range(pm.grid(model)["slrs"])]
    seen: dict[str, str] = {}
    for it in items or []:
        left, sep, right = it.rpartition("=")
        if not sep or not left or not right:
            raise FloorplanError(f"--pin {it!r}: [NAME:]TASKS=SLOTS, e.g. "
                                 "lanes:lin4_lane_*,lin4_fork_0=SLR1")
        name, _c, pats = left.rpartition(":")
        name = name or pats
        tasks: list[str] = []
        for pat in pats.split(","):
            hit = sorted(i for i in graph["tasks"] if fnmatch.fnmatchcase(i, pat))
            if not hit:
                raise FloorplanError(f"--pin {name}: {pat} matches no task")
            tasks += [h for h in hit if h not in tasks]
        targets = [x.strip().upper() for x in right.split("|") if x.strip()]
        for x in targets:
            if x not in names or (slots == "slr" and pm.parse_slot(x)[1] is not None):
                raise FloorplanError(f"--pin {name}: slot {x} is not one of "
                                     f"{', '.join(sorted(set(names)))}"
                                     + (" (halves need --slots half)" if slots == "slr" else ""))
            s_, h_ = pm.parse_slot(x)
            if h_ is not None and s_ in whole:
                raise FloorplanError(
                    f"--pin {name}: {x} is a half of SLR{s_}, which --whole-slr {s_} keeps one "
                    f"slot (Vivado places its tasks anywhere in it): pin to SLR{s_}, or drop "
                    f"--whole-slr {s_} to pin a half")
        for t in tasks:
            if t in seen:
                raise FloorplanError(f"--pin {name}: {t} is pinned by {seen[t]} too")
            seen[t] = name
        out.append({"name": name, "tasks": tasks, "slots": targets})
    return out


def check_pins(pins: list[dict[str, Any]], graph: dict[str, Any], model: dict[str, Any],
               conn: dict[str, tuple[str, int]], slots: str, caps: dict[Any, float],
               cal: dict[str, Any] | None, max_area: float,
               nontask: dict[str, int] | None, whole: Any = ()) -> None:
    """Refuse pins whose fixed tasks alone (with the tasks memory ports fix, rule 2)
    overfill a slot: more LUT than AutoBridge may place there (``max_area`` of what the
    platform leaves), or, with a cap or a calibration of halves, more than the cap (100 %
    without one) admits."""
    if not pins:
        return
    fixed: dict[str, list[str]] = {}
    for inst, t in graph["tasks"].items():
        ports = {port_slot(model, *conn[p["name"]], slots, whole) for p in t.get("ports") or []
                 if p["name"] in conn}
        if len(ports) == 1:
            fixed.setdefault(next(iter(ports)), []).append(inst)
    for pin in pins:
        if len(pin["slots"]) == 1:
            fixed.setdefault(pin["slots"][0], []).extend(pin["tasks"])
    free = pm.slot_totals(model, slots, "free", whole)
    capd = slot_caps(caps, model, slots, whole)
    names = pm.slot_names(model, slots, whole)
    for target, insts in fixed.items():
        subs = [n for n in names if n == target or pm.parse_slot(n)[0] == pm.parse_slot(
            target)[0] and pm.parse_slot(target)[1] is None]
        lut = sum(graph["tasks"][i]["area"]["LUT"] + (nontask or {}).get(i, 0) for i in insts)
        room = sum(free[n]["LUT"] for n in subs) * max_area
        why = f"AutoBridge's area limit there ({room:,.0f} LUT, --max-area {max_area})"
        budgets = [slot_budget(cal, n, capd.get(n, 1.0)) if slots == "half" else None
                   for n in subs]
        if all(b is not None for b in budgets):
            room = min(room, sum(max(0.0, b) for b in budgets))
            why = (f"what {'its cap' if any(n in capd for n in subs) else '100 % of its slices'}"
                   f" admits under the calibration ({room:,.0f} LUT)")
        if lut > room:
            names_p = [p["name"] for p in pins if set(p["tasks"]) & set(insts)]
            raise FloorplanError(
                f"--pin {', '.join(names_p) or '(memory ports)'}: the tasks fixed to {target} "
                f"alone need {lut:,} LUT, more than {why}; pin fewer tasks there, or to a set "
                "of slots")


def check_shell(model: dict[str, Any], shell: str | None) -> None:
    """The platform model is of the shell the link will use."""
    if not shell:
        raise FloorplanError("which shell will the link use? give --shell <Vitis platform> "
                             "(or a platform= line in the connectivity file)")
    if not model.get("shell"):
        raise FloorplanError("the platform model names no shell: calibrate it again "
                             "(asp floorplan calibrate records the shell)")
    if model["shell"] != shell:
        raise FloorplanError(f"the platform model is of shell {model['shell']}, the link's is "
                             f"{shell}: calibrate on a checkpoint of {shell}")


def inputs(*, graph: Path, platform: Path, connectivity: Path,
           areas: Path | None) -> dict[str, Any]:
    """Path and sha256 of each file the floorplan was solved from (apply checks them)."""
    from .apply import capacity_sha256, sha256

    files = {"graph": graph, "platform": platform, "connectivity": connectivity,
             "areas": areas}
    out = {k: {"path": str(Path(v).resolve()), "sha256": sha256(v)}
           for k, v in files.items() if v is not None}
    out["platform"]["capacity_sha256"] = capacity_sha256(platform)
    return out


def area_warnings(graph: dict[str, Any], areas: dict[str, Any] | None) -> list[str]:
    """Areas that are probably mistakes: tasks on HLS estimates while routed areas were
    given, ``--areas`` entries that name no task, tasks of zero LUT and FF."""
    out = []
    hls = sorted(i for i, t in graph["tasks"].items() if t.get("area_from") == "hls")
    if hls:
        out.append(f"tasks on HLS's estimate (no routed area given): {', '.join(hls)}")
    # a calibration's tasks.json also names FIFOs, the control block and the FSM: only an
    # entry named like a task instance (<module>_<n>) that is none is reported
    unmatched = sorted(u for u in set(areas or {}) - set(graph["tasks"]) - set(graph["fifos"])
                       if re.search(r"_\d+$", u))
    if unmatched:
        out.append(f"--areas entries named like a task that match none (misspelt?): "
                   f"{', '.join(unmatched[:20])}" + (" ..." if len(unmatched) > 20 else ""))
    zero = sorted(i for i, t in graph["tasks"].items()
                  if not t["area"].get("LUT") and not t["area"].get("FF"))
    if zero:
        out.append(f"tasks of zero LUT and FF (a wrong area?): {', '.join(zero)}")
    return out

