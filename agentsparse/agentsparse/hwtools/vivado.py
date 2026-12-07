"""T2/T3 vendor plugin: Vivado out-of-context synthesis and implementation.

``ooc()`` runs ``synth_design -mode out_of_context`` on the site-configured
part with a clock constraint and returns utilization, timing, and the critical
path as a structured result; ``impl=True`` continues through
opt/place/phys_opt/route and adds post-route timing, route status, and
dynamic power. ``find_fmax()`` binary-searches the clock, because WNS at one
loose target is a lower bound on fmax, not fmax (Vivado stops optimizing once
constraints are met).

Site config keys: ``tools.vivado`` (binary) and ``part``. Reports are written
to ``workdir`` (default ``./build/vivado_ooc_<top>``) and left there for
inspection; journals go to the same place, never the repo root.

Out-of-context caveats the agent must keep in mind: no I/O timing, no
congestion from the rest of the design — OOC results are optimistic by
roughly 10–30 % relative to a full design. Device static power is not
reported: it is a property of the part, not the unit.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from . import launch
from ._probe import probe
from .site import load_site, tool_path
from .slots import vendor_slot

LOG_TAIL_LINES = 40
TCL = Path(__file__).parent / "tcl" / "vivado_ooc.tcl"

# OOC-mode chatter that carries no information about the design.
BENIGN_WARNINGS = ("HD.CLK_SRC", "HD.PARTPIN_LOCS")

# report_utilization row label -> result key (first match wins per key).
UTIL_ROWS = {
    "CLB LUTs": "lut",
    "CLB Registers": "ff",
    "CARRY8": "carry8",
    "LUT as Logic": "lut_as_logic",
    "LUT as Memory": "lut_as_memory",
    "Block RAM Tile": "bram_tiles",
    "URAM": "uram",
    "DSPs": "dsp",
}


def check() -> dict[str, Any]:
    out = probe("vivado", ["-version"], pattern=r"^vivado v")
    out["part"] = load_site().get("part")
    out["license_env"] = {
        k: os.environ.get(k) for k in ("XILINXD_LICENSE_FILE", "LM_LICENSE_FILE")
    }
    return out


# ── report parsers (pure functions; tested on captured reports) ─────────────


def _num(s: str) -> float | int | None:
    s = s.strip().lstrip("<")
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return None


def parse_timing_summary(text: str) -> dict[str, Any]:
    """WNS/TNS/WHS row under 'Design Timing Summary'. ``timed``: True when the row holds
    numbers, False when it was found holding ``NA`` (Vivado timed no path), None when no
    such row was found (the report did not parse)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| Design Timing Summary"):
            for j in range(i, min(i + 12, len(lines))):
                if lines[j].strip().startswith("WNS(ns)"):
                    vals = lines[j + 2].split()
                    if len(vals) >= 8:
                        return {
                            "wns_ns": _num(vals[0]),
                            "tns_ns": _num(vals[1]),
                            "failing_endpoints": _num(vals[2]),
                            "total_endpoints": _num(vals[3]),
                            "whs_ns": _num(vals[4]),
                            "ths_ns": _num(vals[5]),
                            "timed": _num(vals[0]) is not None,
                        }
    return {"wns_ns": None, "tns_ns": None, "failing_endpoints": None,
            "total_endpoints": None, "whs_ns": None, "ths_ns": None, "timed": None}


#: exit codes of a Vivado the kernel killed (SIGKILL: through its shell wrapper 128 + 9, or
#: the signal itself), on this host the out-of-memory killer
KILLED_CODES = (137, -9)


def killed_note(returncode: int | None, mem_gb: float | None = None) -> str:
    """What to say of a Vivado that exited ``returncode`` when it was killed (``""``
    otherwise): most likely out of memory, the memory its job declared, how to declare
    more."""
    if returncode not in KILLED_CODES:
        return ""
    return (f"vivado was killed (exit {returncode}, SIGKILL), most likely out of memory (the "
            "host's out-of-memory killer)"
            + (f"; the job declared {mem_gb:g} GB" if mem_gb else "")
            + "; ASP_SLOT_MEM_GB=<GB> declares more, and the slot then waits until the host "
            "has it")


# ── clock coverage (hwtools/tcl/asp_clocks.tcl) ──────────────────────────────────────


def parse_clock_facts(text: str) -> dict[str, Any]:
    """``<stage>_clocks.txt`` (``asp_clock_facts``): ``clocks`` (name, period, source
    pins), ``register_clock_pins``, ``unclocked_clock_pins``, ``unclocked_pins`` (pin and
    the startpoints of its clock net), ``errors``. Counts are None when not written."""
    out: dict[str, Any] = {"clocks": [], "register_clock_pins": None,
                           "unclocked_clock_pins": None, "tied_clock_pins": None,
                           "unclocked_pins": [], "errors": [], "caveats": []}
    for line in text.splitlines():
        parts = line.split("\t")
        key = parts[0].strip()
        if key == "clock" and len(parts) >= 3:
            out["clocks"].append({"name": parts[1], "period_ns": _num(parts[2]),
                                  "source": [x for x in (parts[3] if len(parts) > 3
                                                         else "").split(",") if x]})
        elif key in ("register_clock_pins", "unclocked_clock_pins", "tied_clock_pins") \
                and len(parts) >= 2:
            out[key] = _num(parts[1])
        elif key == "unclocked_pin" and len(parts) >= 2:
            out["unclocked_pins"].append({"pin": parts[1], "from": [
                x for x in (parts[2] if len(parts) > 2 else "").split(",") if x]})
        elif key == "error":
            out["errors"].append("\t".join(parts[1:]))
        elif key == "tied_unmatched" and len(parts) >= 2:  # above the Tcl's name bound
            out["caveats"].append(f"{parts[1]} clock pins on constant nets not matched to "
                                  "registers (counted live: a fail may be made of them)")
        elif key == "unclocked_unnamed" and len(parts) >= 2:
            out["caveats"].append("unclocked pins not named: " + parts[1])
    return out


# "1. checking no_clock (12)" and its first line ("There are 12 register/latch pins with no
# clock driven by root clock pin: clk2 (HIGH)"), as report_timing_summary's Check Timing
# section and check_timing print them
_CHECK = re.compile(r"^\s*\d+\.\s+checking\s+(\w+)\s+\((\d+)\)", re.M)
_ROOT = re.compile(r"no clock driven by root clock pin:\s*(\S+)")


def parse_check_timing(text: str) -> dict[str, Any]:
    """The counts of Vivado's check_timing sections (``no_clock``, ``constant_clock``,
    ``unconstrained_internal_endpoints``, ``multiple_clock``, ...; a name is absent when
    the report has no such section) and ``no_clock_roots``: the root clock pins Vivado
    names for registers without a clock."""
    out: dict[str, Any] = {}
    for k, n in _CHECK.findall(text):  # listed twice (contents, then each section)
        out[k] = max(out.get(k, 0), int(n))
    out["no_clock_roots"] = sorted(set(_ROOT.findall(text)))
    return out


def clock_coverage(stage: dict[str, Any] | None) -> dict[str, Any]:
    """Whether every register of ``stage`` is timed by the one clock the flow constrains.
    ``ok``: True, False (``why`` names the unconstrained clocks or endpoints) or None (no
    reading); ``note``: what a record should say beside the verdict ("" when nothing).

    Vivado's own ``check_timing`` decides ``no_clock`` whenever its section was read (it
    is the definition of "no clock reaches this register", and its parser is the part
    checked on real reports); the Tcl clock facts (``asp_clocks.tcl``) then only name the
    pins, and decide only when no ``check_timing`` reading exists. More than one defined
    clock fails on the facts: the flow writes one ``create_clock`` and nothing between
    clocks, so a second domain is refused until multi-clock constraints exist. A facts
    ``error`` line, the two readings disagreeing, or no reading at all go into ``note``."""
    stage = stage or {}
    facts = stage.get("clock_facts") or {}
    check = stage.get("check_timing") or {}
    why: list[str] = []
    notes: list[str] = []
    clocks = [c["name"] for c in facts.get("clocks") or []]
    unclocked = facts.get("unclocked_clock_pins")
    pins = [p["pin"] for p in (facts.get("unclocked_pins") or [])[:3]]
    src = sorted({x for p in facts.get("unclocked_pins") or [] for x in p["from"]})
    named = ((f" (driven from {', '.join(src)})" if src else "")
             + (f", e.g. {', '.join(pins)}" if pins else ""))
    no_clock = check.get("no_clock")
    if no_clock is not None:
        if no_clock:
            roots = check.get("no_clock_roots") or src
            why.append(f"check_timing: {no_clock} register/latch pins with no clock"
                       + (f" (root clock pin {', '.join(roots)})" if roots else "")
                       + (f", e.g. {', '.join(pins)}" if pins else ""))
        if unclocked is not None and bool(unclocked) != bool(no_clock):
            notes.append(f"clock readings disagree: check_timing counts {no_clock} register "
                         f"pins with no clock, the clock facts {unclocked}; check_timing "
                         "decides")
    elif unclocked is not None:
        if unclocked:
            why.append(f"{unclocked} of {facts.get('register_clock_pins')} register clock "
                       f"pins are reached by no constrained clock{named} (clock facts; no "
                       "check_timing reading)")
    if why:  # registers no clock reaches: Vivado timed none of their paths
        why[-1] += ": their paths are untimed, so WNS and WHS do not cover the design"
    if len(clocks) > 1:
        why.append(f"{len(clocks)} clocks defined ({', '.join(clocks)}): more than one clock "
                   "is not supported yet (the flow constrains one clock and nothing between "
                   "clocks; multi-clock constraints are scheduled)")
    elif facts and not clocks and (facts.get("register_clock_pins") or 0) > 0:
        why.append("no clock is defined although the design holds registers: is the clock "
                   "port the one the flow constrains (clk)?")
    if facts.get("errors"):
        notes.append("clock facts incomplete: " + "; ".join(facts["errors"])[:300])
    if facts.get("caveats"):
        notes.append("clock facts: " + "; ".join(facts["caveats"])[:300])
    if stage.get("clock_tcl_errors"):
        notes.append("clock Tcl: " + "; ".join(stage["clock_tcl_errors"])[:300])
    decided = no_clock is not None or unclocked is not None
    if stage.get("clock_check_unfinished") and not why:  # the run stopped during it
        notes.append("clock check not finished (the run stopped during it): the clock "
                     "coverage is unknown")
        return {"ok": None, "why": "", "note": "; ".join(notes)}
    if not decided and stage.get("clock_reading_due"):  # the Tcl ran and nothing was read
        why.append("clock coverage could not be read (no check_timing section and no "
                   "clock-pin count" + (f"; {notes[-1]}" if notes else "") + "): a second "
                   "clock domain would go unnoticed, so the timing is not taken as met")
    elif not decided and "clock_reading_due" in stage:  # read from a run's reports
        notes.append("clock coverage not checked (no check_timing reading and no clock "
                     "facts): a second clock domain would go unnoticed")
    note = "; ".join(notes)
    if why:
        return {"ok": False, "why": "; ".join(why), "note": note}
    return {"ok": True if decided else None, "why": "", "note": note}


# The one timing rule (harness.md, "Timing verdict"): every caller asks this.
NO_TIMING_NOTE = ("timing: n/a (no register-to-register path, so nothing to time at the "
                  "target clock; to time a combinational module, place it between an input "
                  "and an output register in an out-of-context wrapper, as the replay "
                  "harness does for a cell: harness.md, \"Cell-alone cost\")")


def timing_verdict(stage: dict[str, Any] | None) -> str:
    """``"met"``, ``"failed"`` or ``"n/a"`` for one Vivado stage (``synth`` or ``impl``).

    ``"n/a"``: Vivado parsed the timing summary and timed no path (WNS ``NA``) and the
    design holds no state (no FF, BRAM or URAM), so it has no register-to-register path
    and no timing verdict; the step passes and the record says so (:data:`NO_TIMING_NOTE`).
    A design *with* registers and no timed path is ``"failed"`` (the clock port is
    probably misnamed), as is a report that did not parse, and so is a design with a
    register no constrained clock reaches (:func:`clock_coverage`: a second clock domain
    is untimed, so its WNS and WHS say nothing about it)."""
    stage = stage or {}
    if clock_coverage(stage)["ok"] is False:
        return "failed"
    wns = stage.get("wns_ns")
    whs = stage.get("whs_ns")
    if wns is not None:
        if wns < 0 or (whs is not None and whs < 0):
            return "failed"
        return "met"
    util = stage.get("utilization") or {}
    stateless = all(not (util.get(k) or 0) for k in ("ff", "bram_tiles", "uram"))
    if stage.get("timed") is False and stateless and util.get("lut") is not None:
        return "n/a"
    return "failed"


def timing_note(stage: dict[str, Any] | None) -> str:
    """The note a record of ``stage`` carries about its timing verdict ("" when there is
    a verdict, or why there is none)."""
    stage = stage or {}
    cover = clock_coverage(stage)
    if cover["ok"] is False:
        return f"timing not verified: {cover['why']}" + (
            f"; {cover['note']}" if cover["note"] else "")
    base = _verdict_note(stage)
    return "; ".join(x for x in (base, cover["note"]) if x)


def _verdict_note(stage: dict[str, Any]) -> str:
    if timing_verdict(stage) == "n/a":
        return NO_TIMING_NOTE
    if stage.get("wns_ns") is None and stage.get("timed") is False:
        return ("no timed path although the design holds registers: is the clock port "
                "the one the flow constrains (clk)?")
    if stage.get("wns_ns") is not None and stage["wns_ns"] >= 0 and (
            stage.get("whs_ns") is not None and stage["whs_ns"] < 0):
        return f"hold violated: WHS {stage['whs_ns']} ns"
    return ""


def parse_utilization(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    available: dict[str, Any] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 5:
            continue
        label = cells[0].rstrip("*")
        key = UTIL_ROWS.get(label)
        if key and key not in out:
            out[key] = _num(cells[1])
            available[key] = _num(cells[-2])
    out["available"] = available
    return out


# report_utilization -hierarchical column -> result key (the same keys as UTIL_ROWS).
HIER_COLUMNS = {
    "Total LUTs": "lut",
    "Logic LUTs": "lut_as_logic",
    "LUTRAMs": "lutram",
    "SRLs": "srl",
    "FFs": "ff",
    "RAMB36": "ramb36",
    "RAMB18": "ramb18",
    "URAM": "uram",
    "DSP Blocks": "dsp",
}
HIER_DEPTH = 2  # the top's children and one level below (deeper rows are dropped)


def _hier_row(cells: list[str], columns: list[str]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for name, cell in zip(columns[2:], cells[2:], strict=False):
        key = HIER_COLUMNS.get(name)
        if key:
            row[key] = _num(cell)
    if "lutram" in row or "srl" in row:
        row["lut_as_memory"] = (row.get("lutram") or 0) + (row.get("srl") or 0)
    if "ramb36" in row or "ramb18" in row:  # a RAMB18 is half a tile, as in UTIL_ROWS
        row["bram_tiles"] = (row.get("ramb36") or 0) + (row.get("ramb18") or 0) / 2
    return row


def hier_table(text: str) -> list[tuple[int, str, str, dict[str, str]]]:
    """Every row of a ``report_utilization -hierarchical`` table, in order: ``(depth,
    instance, module, {column header: cell text})``, ``depth`` 0 for the top (Vivado
    indents an instance two spaces per level). The ``(name)`` rows, the logic of a module
    outside its children, are kept. The one reader of that table: the OOC result
    (:func:`parse_utilization_hier`) and the per-unit costs inside a routed bitstream
    (``harness.memory_path.fpga.cost``, ``harness.stream.fpga.cost``) read it through
    this."""
    columns: list[str] | None = None
    rows: list[tuple[int, str, str, dict[str, str]]] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        raw = line.rstrip().rstrip("|").split("|")[1:]
        cells = [c.strip() for c in raw]
        if columns is None:
            if cells and cells[0] == "Instance" and "Module" in cells:
                columns = cells
            continue
        if len(cells) != len(columns):
            continue
        depth = (len(raw[0]) - len(raw[0].lstrip(" ")) - 1) // 2
        rows.append((depth, cells[0], cells[1], dict(zip(columns, cells, strict=True))))
    return rows


def parse_utilization_hier(text: str, max_depth: int = HIER_DEPTH) -> dict[str, Any] | None:
    """The table of ``report_utilization -hierarchical``: the top's totals and every
    instance down to ``max_depth`` levels below it, each with its own logic (the
    ``(name)`` rows Vivado prints for logic outside a module's children).

    Returns ``{"top", "module", "total", "own", "instances": [{"path", "instance",
    "module", "vivado_module", "depth", "parent", <resources>, "own": {...}}]}`` with
    ``path`` the instance path joined by ``/`` and ``module`` the source module (Vivado's
    ``__parameterizedN`` suffix removed); None when the table is missing.

    Out-of-context synthesis keeps the hierarchy for this report (``flatten_hierarchy``
    defaults to ``rebuilt``), but a module optimised across its boundary may be dissolved
    into its parent and then has no row: the rows are what synthesis kept."""
    table = hier_table(text)
    if not table:
        return None
    rows = [(depth, name, module, _hier_row(list(cells.values()), list(cells)))
            for depth, name, module, cells in table]
    top_depth, top_name, _, total = rows[0]
    out: dict[str, Any] = {"top": top_name, "module": top_name, "total": total, "own": None,
                           "instances": [], "max_depth": max_depth}
    stack: list[dict[str, Any]] = []  # open instances by depth
    for depth, name, module, res in rows[1:]:
        level = depth - top_depth
        while stack and stack[-1]["depth"] >= level:
            stack.pop()
        if name.startswith("(") and name.endswith(")"):  # logic of the parent itself
            if stack and stack[-1]["depth"] == level - 1:
                stack[-1]["own"] = res
            elif level == 1:
                out["own"] = res
            continue
        parent = stack[-1]["path"] if stack else None
        entry = {"path": f"{parent}/{name}" if parent else name, "instance": name,
                 "module": re.sub(r"__parameterized\d+$", "", module),
                 "vivado_module": module, "depth": level, "parent": parent, **res,
                 "own": None}
        stack.append(entry)
        if level <= max_depth:
            out["instances"].append(entry)
    return out


def parse_critical_path(text: str) -> dict[str, Any] | None:
    """First path of a report_timing: slack, endpoints, logic levels, logic/route split."""
    m = re.search(r"^Slack \((\w+)\)\s*:\s*(-?[\d.]+)ns", text, re.M)
    if not m:
        return None
    head = text[m.start():]
    src = re.search(r"^\s*Source:\s*(\S+)", head, re.M)
    dst = re.search(r"^\s*Destination:\s*(\S+)", head, re.M)
    dp = re.search(
        r"Data Path Delay:\s*([\d.]+)ns\s*\(logic\s*([\d.]+)ns.*?route\s*([\d.]+)ns", head
    )
    ll = re.search(r"Logic Levels:\s*(\d+)\s*(\(([^)]*)\))?", head)
    return {
        "slack_ns": float(m.group(2)),
        "met": m.group(1) == "MET",
        "source": src.group(1) if src else None,
        "destination": dst.group(1) if dst else None,
        "data_path_ns": float(dp.group(1)) if dp else None,
        "logic_ns": float(dp.group(2)) if dp else None,
        "route_ns": float(dp.group(3)) if dp else None,
        "logic_levels": int(ll.group(1)) if ll else None,
        "logic_cells": ll.group(3) if ll and ll.group(3) else None,
    }


def parse_paths(text: str) -> list[dict[str, Any]]:
    """Every path of a ``report_timing`` (``-max_paths N``) or of the detailed sections of
    a ``report_timing_summary``, in report order, each as :func:`parse_critical_path`
    reads one, with ``requirement_ns``, ``path_type`` (``setup``, ``hold`` or None when
    the report does not say), ``path_group``, ``clock`` (the destination's clock),
    ``max_fanout`` (the largest ``fo=`` of a net on the data path) and ``slr_crossings``
    (the ``SLR Crossing`` lines on the data path; 0 out of context)."""
    starts = [m.start() for m in re.finditer(r"^Slack \(\w+\)\s*:", text, re.M)]
    out = []
    for i, s in enumerate(starts):
        seg = text[s: starts[i + 1] if i + 1 < len(starts) else len(text)]
        p = parse_critical_path(seg)
        if p is None:
            continue
        req = re.search(r"^\s*Requirement:\s*([\d.]+)ns", seg, re.M)
        p["requirement_ns"] = float(req.group(1)) if req else None
        kind = re.search(r"^\s*Path Type:\s*(\w+)", seg, re.M)
        p["path_type"] = kind.group(1).lower() if kind else None
        group = re.search(r"^\s*Path Group:\s*(\S+)", seg, re.M)
        p["path_group"] = group.group(1) if group else None
        clk = re.search(r"^\s*Destination:.*\n\s*\(.*?clocked by (\S+)", seg, re.M)
        p["clock"] = clk.group(1) if clk else p["path_group"]
        data = _data_path(seg)
        fos = [int(f) for f in re.findall(r"\bnet \(fo=(\d+)", data)]
        p["max_fanout"] = max(fos) if fos else None
        p["slr_crossings"] = len(re.findall(r"SLR Crossing\[", data))
        out.append(p)
    return out


def _data_path(seg: str) -> str:
    """The data-path rows of one detailed path: after the source clock's rows (the second
    dashed rule of the location table) and before the destination clock's edge."""
    rules = [m.end() for m in re.finditer(r"^\s+-{20,}.*$", seg, re.M)]
    if len(rules) < 2:
        return ""
    body = seg[rules[1]:]
    end = re.search(r"^\s*\(clock \S+ \w+ edge\)", body, re.M)
    return body[:end.start()] if end else body


def parse_clock_summary(text: str) -> dict[str, dict[str, float]]:
    """The ``Clock Summary`` table of a ``report_timing_summary``: clock name ->
    ``{"period_ns", "mhz"}``."""
    out: dict[str, dict[str, float]] = {}
    m = re.search(r"^\| Clock Summary\s*$", text, re.M)
    if not m:
        return out
    lines = text[m.end():].splitlines()
    head = next((i for i, ln in enumerate(lines) if re.match(r"^Clock\s+Waveform", ln)), None)
    if head is None:
        return out
    for line in lines[head + 2:]:
        if line.startswith("---") or line.startswith("| "):
            break
        row = re.match(r"^\s*(\S+)\s+\{[\d.\s]+\}\s+([\d.]+)\s+([\d.]+)\s*$", line)
        if row:
            out[row.group(1)] = {"period_ns": float(row.group(2)), "mhz": float(row.group(3))}
    return out


# ── v++ link clocks (the clock a bitstream runs at is not the clock it was routed at) ──


def parse_xclbin_clocks(text: str) -> list[dict[str, Any]]:
    """The ``System Clocks`` of ``xclbinutil --info`` (or the ``<name>.xclbin.info`` v++
    writes): ``[{"name", "requested_mhz", "achieved_mhz"}]``; a fixed clock has no
    achieved frequency."""
    out = []
    for m in re.finditer(r"^\s*Name:\s*(\S+)\s*\n\s*Type:\s*(\w+)\s*\n(?P<body>(?:\s+\w[\w ]*"
                         r"Freq:.*\n)+)", text, re.M):
        body = m.group("body")
        req = re.search(r"Requested Freq:\s*([\d.]+)", body)
        ach = re.search(r"Achieved Freq:\s*([\d.]+)", body)
        dflt = re.search(r"Default Freq:\s*([\d.]+)", body)
        out.append({"name": m.group(1), "type": m.group(2).lower(),
                    "requested_mhz": float(req.group(1)) if req else
                    (float(dflt.group(1)) if dflt else None),
                    "achieved_mhz": float(ach.group(1)) if ach else None})
    return out


def parse_link_scaling(log: str) -> list[dict[str, Any]]:
    """v++'s automatic clock scaling in a link log (``AUTO-FREQ-SCALING-04``): the clocks
    it slowed because routed timing failed, ``[{"name", "requested_mhz",
    "achieved_mhz"}]``."""
    out = []
    for m in re.finditer(r"kernel clock (\S+) has an original frequency equal to ([\d.]+) "
                         r"MHz\. The frequency has been automatically changed to ([\d.]+) MHz",
                         log):
        out.append({"name": m.group(1).replace("/", "_"), "type": "scalable",
                    "requested_mhz": float(m.group(2)), "achieved_mhz": float(m.group(3))})
    return out


def link_clocks(start: Path, *, levels: int = 8) -> dict[str, Any]:
    """The kernel clocks of the v++ link that ``start`` (a link build directory, or any
    file or directory inside one, such as the routed checkpoint) belongs to: requested and
    achieved, from ``*.xclbin.info`` when v++ wrote it, else from the scaling message of
    the link log. ``{"clocks": [...], "source": file}``; empty clocks when neither exists
    (a link that has not finished)."""
    here = Path(start)
    here = here if here.is_dir() else here.parent
    for _ in range(levels):
        for info in sorted(here.glob("*.xclbin.info")):
            clocks = [c for c in parse_xclbin_clocks(info.read_text(errors="replace"))
                      if c["achieved_mhz"] is not None]
            if clocks:
                return {"clocks": clocks, "source": str(info)}
        log = here / "link.log"
        if log.is_file():
            clocks = parse_link_scaling(log.read_text(errors="replace"))
            if clocks:
                return {"clocks": clocks, "source": str(log)}
        if here.parent == here:
            break
        here = here.parent
    return {"clocks": [], "source": None}


def kernel_clock(clocks: list[dict[str, Any]], routed_clock: str | None = None
                 ) -> dict[str, Any] | None:
    """The data clock of the kernel among a link's clocks (``ulp_ucs_aclk_kernel_00`` on
    the Alveo shells, routed as ``clk_kernel_00_unbuffered_net``); with
    ``routed_clock`` the one whose ``kernel_NN`` index matches it."""
    want = None
    if routed_clock:
        m = re.search(r"kernel_(\d+)", routed_clock)
        want = f"kernel_{m.group(1)}" if m else None
    for c in clocks:
        if want and want in c["name"]:
            return c
    if want:
        return None
    return next((c for c in clocks if "kernel_00" in c["name"]), clocks[0] if clocks else None)


def parse_route_status(text: str) -> dict[str, Any]:
    err = re.search(r"nets with routing errors\D+(\d+)", text)
    full = re.search(r"fully routed nets\D+(\d+)", text)
    errors = int(err.group(1)) if err else None
    return {"route_ok": errors == 0 if errors is not None else None,
            "routing_errors": errors,
            "fully_routed_nets": int(full.group(1)) if full else None}


def parse_power(text: str) -> dict[str, Any]:
    dyn = re.search(r"^\|\s*Dynamic \(W\)\s*\|\s*([\d.]+)", text, re.M)
    return {"dynamic_power_w": float(dyn.group(1)) if dyn else None}


def summarize_warnings(log: str) -> dict[str, Any]:
    """Count WARNING lines, dropping OOC-mode noise, grouped by message shape."""
    counts: dict[str, int] = {}
    filtered = 0
    for line in log.splitlines():
        if not line.startswith("WARNING"):
            continue
        if any(b in line for b in BENIGN_WARNINGS):
            filtered += 1
            continue
        shape = re.sub(r'"[^"]*"', '"..."', re.sub(r"\[[^\]]*\]", "", line))
        shape = re.sub(r"\S+/\S+", "<path>", shape)
        shape = re.sub(r"\b\S*_reg\b", "<reg>", shape).strip()[:120]
        counts[shape] = counts.get(shape, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:10]
    return {"total": sum(counts.values()), "filtered_benign": filtered,
            "top": [{"message": m, "count": c} for m, c in top]}


def _log_version(log: str) -> str | None:
    # Batch-mode stdout opens with "****** Vivado v2023.2.2 (64-bit)", the -log file with
    # "# Vivado v2023.2.2 (64-bit)"; accept either banner.
    m = re.search(r"^[#*\s]*(Vivado v[\w.]+.*)$", log, re.M | re.I)
    return m.group(1).strip() if m else None


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def clock_reading(outdir: Path, prefix: str, summary: str = "", log: str | None = None
                  ) -> dict[str, Any]:
    """The clock facts (``<prefix>_clocks.txt``) and check_timing counts
    (``<prefix>_check_timing.rpt``, else the timing summary's own Check Timing section)
    a run of ``asp_clocks.tcl`` left for one stage; None parts when absent."""
    facts = outdir / f"{prefix}_clocks.txt"
    check = outdir / f"{prefix}_check_timing.rpt"
    out: dict[str, Any] = {"clock_facts": parse_clock_facts(_read(facts))
                           if facts.is_file() else None}
    ct = parse_check_timing(_read(check)) if check.is_file() else {"no_clock_roots": []}
    if "no_clock" not in ct:  # an empty or partial check_timing file: the summary's section
        ct = parse_check_timing(summary)
    out["check_timing"] = ct if "no_clock" in ct else None
    # asp_clocks.tcl ran for this stage (it writes either file): a reading is then due, and
    # none at all fails the verdict instead of passing on WNS
    out["clock_reading_due"] = facts.is_file() or check.is_file()
    if log is not None:  # the Tcl's own lines: its errors, and whether it finished
        out["clock_tcl_errors"] = re.findall(
            rf"^AGENTSPARSE_NO_(?:CLOCK_FACTS|CHECK_TIMING) {re.escape(prefix)}: (.*)$", log,
            re.M)
        out["clock_check_unfinished"] = facts.is_file() and not re.search(
            rf"^AGENTSPARSE_CLOCK_FACTS_DONE {re.escape(prefix)}\b", log, re.M) \
            and not out["clock_tcl_errors"]
    out["clock_coverage"] = clock_coverage(out)
    return out


def _stage(outdir: Path, prefix: str, log: str | None = None) -> dict[str, Any]:
    read = lambda name: (outdir / f"{prefix}_{name}.rpt").read_text()  # noqa: E731
    stage: dict[str, Any] = {}
    stage.update(parse_timing_summary(read("timing_summary")))
    stage["utilization"] = parse_utilization(read("utilization"))
    stage["critical_path"] = parse_critical_path(read("critical_paths"))
    # Per-instance cost from the same run (written by vivado_ooc.tcl; absent in reports
    # of older runs, then None).
    hier = outdir / f"{prefix}_utilization_hier.rpt"
    stage["hierarchy"] = parse_utilization_hier(hier.read_text()) if hier.exists() else None
    secs = outdir / f"{prefix}_seconds.txt"
    stage["seconds"] = int(secs.read_text().strip()) if secs.exists() else None
    stage.update(clock_reading(outdir, prefix, read("timing_summary"), log))
    if prefix == "impl":
        stage.update(parse_route_status(read("route_status")))
        stage.update(parse_power(read("power")))
    return stage


# ── run entry points ─────────────────────────────────────────────────────────


TIMEOUT_ENV = "ASP_VIVADO_TIMEOUT"
SITE_TIMEOUT = "vivado_timeout_s"
DEFAULT_TIMEOUT_S = 3600  # synthesis out of context
DEFAULT_IMPL_TIMEOUT_S = 3 * 3600  # through place and route: a loaded host is slow


def ooc_timeout(impl: bool = False, override: float | None = None) -> float:
    """The wall-clock limit of one out-of-context Vivado run, in seconds: ``override`` (a
    command's ``--timeout-min``), else ``ASP_VIVADO_TIMEOUT``, else the site key
    ``vivado_timeout_s``, else 3,600 s (synthesis) or 10,800 s (through place and route).
    The clock starts when Vivado starts: time spent waiting for a host slot never counts
    (the launch is inside the held slot)."""
    if override:
        return float(override)
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            raise ValueError(f"{TIMEOUT_ENV} must be a number of seconds, got {raw!r}") \
                from None
    site = load_site().get(SITE_TIMEOUT)
    if isinstance(site, int | float) and not isinstance(site, bool) and site > 0:
        return float(site)
    return float(DEFAULT_IMPL_TIMEOUT_S if impl else DEFAULT_TIMEOUT_S)


def ooc(
    sources: list[str | Path],
    top: str,
    clk_port: str,
    clk_mhz: float,
    *,
    impl: bool = False,
    include_dirs: list[str | Path] | None = None,
    defines: list[str] | None = None,
    part: str | None = None,
    workdir: str | Path | None = None,
    timeout: float | None = None,
    io_delay_ns: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Out-of-context Vivado synthesis (and implementation if ``impl``) of ``top``.

    Returns a JSON-serializable result; ``ok`` means the flow completed and
    reports were parsed, ``timing_met`` is the verdict at ``clk_mhz``.
    ``io_delay_ns``: ``(input, output)`` delays relative to the clock on every port but
    the clock (``set_input_delay`` / ``set_output_delay``: the time the logic around the
    unit takes, so paths through the ports are timed); None leaves the ports unconstrained
    (no path through them is timed). ``timeout``: :func:`ooc_timeout` (None: its
    default).
    """
    timeout = ooc_timeout(impl, timeout)
    sources = [Path(s).resolve() for s in sources]
    missing = [str(s) for s in sources if not s.exists()]
    if missing:
        return {"ok": False, "error": f"missing sources: {missing}"}
    from agentsparse.results import pkgsrc  # records name the package files a run used

    pkgsrc.use(sources)
    vivado = tool_path("vivado")
    if vivado is None:
        return {"ok": False, "error": "vivado not found (PATH or site config)"}
    part = part or load_site().get("part")
    if not part:
        return {"ok": False, "error": "no FPGA part: pass part= or set 'part' in the site config"}

    period = round(1000.0 / clk_mhz, 3)
    # Resolve before use: Vivado runs with cwd=outdir, so a relative path handed to it as
    # well would land the reports in outdir/outdir and the parse would fail.
    outdir = (Path(workdir) if workdir else Path.cwd() / "build" / f"vivado_ooc_{top}").resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    incs = ",".join(str(Path(d).resolve()) for d in include_dirs or []) or "-"
    defs = ",".join(defines or []) or "-"
    io_xdc = outdir / "io.xdc"  # read by vivado_ooc.tcl when present
    io_xdc.unlink(missing_ok=True)
    for stale in (*outdir.glob("*_clocks.txt"), *outdir.glob("*_check_timing.rpt")):
        stale.unlink()  # never an earlier run's clock facts
    if io_delay_ns is not None:
        io_xdc.write_text(io_constraints(clk_port, *io_delay_ns))
    tclargs = [str(outdir), top, clk_port, f"{period:.3f}", part, "1" if impl else "0", incs,
               defs, *map(str, sources)]
    with vendor_slot("vivado", kind="impl" if impl else "synth"):  # host-wide limit
        started = time.monotonic()
        proc = launch.vivado(TCL, tclargs, log=outdir / "vivado.log", exe=vivado, cwd=outdir,
                             timeout=timeout)
    if proc.timed_out:
        return {"ok": False, "workdir": str(outdir),
                "error": f"vivado timed out after {timeout:.0f} s of its own run (slot wait "
                f"not counted; {TIMEOUT_ENV}, site key {SITE_TIMEOUT} or --timeout-min "
                "raise it)"}
    log = proc.output if proc.ran else proc.why()
    log_tail = "\n".join(log.splitlines()[-LOG_TAIL_LINES:])
    result: dict[str, Any] = {
        "ok": False,
        "tool": "vivado",
        "vivado_version": _log_version(log) or _log_version(_read(outdir / "vivado.log")),
        "part": part,
        "top": top,
        "clk_mhz": clk_mhz,
        "period_ns": period,
        "io_delay_ns": list(io_delay_ns) if io_delay_ns is not None else None,
        "workdir": str(outdir),
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    if "AGENTSPARSE_SYNTH_DONE" not in log or proc.returncode != 0:
        errors = [ln for ln in log.splitlines() if ln.startswith("ERROR")][:10]
        result.update({"returncode": proc.returncode, "errors": errors, "log_tail": log_tail})
        if killed_note(proc.returncode):
            result["error"] = killed_note(proc.returncode)
        return result
    try:
        result["synth"] = _stage(outdir, "synth", log)
        result["impl"] = _stage(outdir, "impl", log) if impl else None
    except (OSError, ValueError, IndexError) as exc:
        result.update({"error": f"report parse failed: {exc}", "log_tail": log_tail})
        return result
    verdict = result["impl"] or result["synth"]
    result["timing"] = timing_verdict(verdict)
    # "n/a" (no register-to-register path) is no timing failure; callers that need a
    # number (the clock search) look at result["timing"]
    result["timing_met"] = result["timing"] in ("met", "n/a")
    if impl:
        result["timing_met"] = result["timing_met"] and bool(verdict.get("route_ok"))
    result["warnings"] = summarize_warnings(log)
    result["ok"] = True
    return result


def io_constraints(clk_port: str, input_ns: float, output_ns: float) -> str:
    """The XDC that times paths through the ports of an out-of-context top as a shell
    around it would: inputs arriving ``input_ns`` after the edge of ``clk``, outputs
    needed ``output_ns`` before the next one."""
    return (f"set_input_delay -clock clk {input_ns:g} "
            f"[get_ports -filter {{DIRECTION == IN && NAME != {clk_port}}}]\n"
            f"set_output_delay -clock clk {output_ns:g} [get_ports -filter {{DIRECTION == OUT}}]\n")


# Files vivado_ooc.tcl writes into its outdir; the clock search copies the best probe's
# set up into the search's own workdir (and clears stale ones first).
_REPORT_GLOBS = ("synth_*.rpt", "impl_*.rpt", "synth_seconds.txt", "impl_seconds.txt",
                 "synth_clocks.txt", "impl_clocks.txt", "vivado.log", "clk.xdc", "io.xdc")


def _probe_dir(base: Path, mhz: float) -> Path:
    return base / "probes" / f"{float(mhz):g}MHz"


def find_fmax(
    sources: list[str | Path],
    top: str,
    clk_port: str,
    start_mhz: float,
    *,
    max_runs: int = 6,
    tolerance_mhz: float = 10.0,
    workdir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Binary-search the highest passing OOC clock, starting from ``start_mhz``.

    Each probe is a full ``ooc()`` run (synthesis only unless ``impl=True`` is
    passed through) in its own directory, ``<workdir>/probes/<MHz>MHz``, so a later
    failing probe never overwrites the reports of the best one; when the search ends the
    best probe's reports are copied into ``workdir`` itself (where a single ``ooc()``
    would have put them) and ``best["workdir"]`` names that copy. A probe that did not
    complete (Vivado crashed, timed out or its reports did not parse: ``ok`` false) is
    not a timing bound: the search stops and returns ``ok: False`` with
    ``crashed_mhz``, the runs so far, the crashed run as ``last`` and the best passing run
    so far as ``best_so_far`` (never as ``best``: callers that fall back from ``best`` to
    ``last`` then report the crash, not a number). Returns the best
    passing run plus the search trace; the result is still out-of-context and therefore
    optimistic.
    """
    base = (Path(workdir) if workdir else Path.cwd() / "build" / f"vivado_ooc_{top}").resolve()
    base.mkdir(parents=True, exist_ok=True)
    for pattern in _REPORT_GLOBS:  # nothing in base may outlive this search unannounced
        for stale in base.glob(pattern):
            if stale.is_file():
                stale.unlink()
    runs: list[dict[str, Any]] = []

    class _Crash(Exception):
        pass

    def attempt(mhz: float) -> bool:
        r = ooc(sources, top, clk_port, mhz, workdir=_probe_dir(base, mhz), **kwargs)
        runs.append({"clk_mhz": mhz, "ok": r.get("ok"), "timing_met": r.get("timing_met"),
                     "wns_ns": (r.get("impl") or r.get("synth") or {}).get("wns_ns"),
                     "workdir": r.get("workdir")})
        attempt.last = r  # type: ignore[attr-defined]
        if not r.get("ok"):
            raise _Crash(mhz)
        return bool(r.get("timing_met"))

    def publish(best: dict[str, Any] | None) -> dict[str, Any] | None:
        """Copy the best probe's reports into ``base``; ``best`` then points there."""
        if not best or not best.get("workdir"):
            return best
        src = Path(best["workdir"])
        for pattern in _REPORT_GLOBS:
            for f in src.glob(pattern):
                if f.is_file():
                    shutil.copy2(f, base / f.name)
        return {**best, "workdir": str(base), "probe_workdir": str(src)}

    best: dict[str, Any] | None = None
    lo: float | None = None
    try:
        first = attempt(start_mhz)
        if attempt.last.get("timing") == "n/a":  # type: ignore[attr-defined]
            return {"ok": False, "error": "no register-to-register path: fmax is undefined "
                    f"({NO_TIMING_NOTE})", "timing": "n/a", "runs": runs,
                    "last": attempt.last}  # type: ignore[attr-defined]
        last = attempt.last  # type: ignore[attr-defined]
        cover = clock_coverage(last.get("impl") or last.get("synth"))
        if cover["ok"] is False:  # no clock makes it pass: say why, not "does not pass"
            return {"ok": False, "error": f"timing not verified: {cover['why']}",
                    "runs": runs, "last": last}
        if not first:
            return {"ok": False, "error": f"start clock {start_mhz} MHz does not pass",
                    "runs": runs, "last": attempt.last}  # type: ignore[attr-defined]
        lo, best = start_mhz, attempt.last  # type: ignore[attr-defined]
        hi: float | None = start_mhz * 2
        while len(runs) < max_runs:
            if hi is not None and attempt(hi):
                lo, best = hi, attempt.last  # type: ignore[attr-defined]
                hi = hi * 2
                continue
            break
        hi = runs[-1]["clk_mhz"] if not runs[-1]["timing_met"] else None
        while hi is not None and len(runs) < max_runs and hi - lo > tolerance_mhz:
            mid = round((lo + hi) / 2)
            if attempt(mid):
                lo, best = mid, attempt.last  # type: ignore[attr-defined]
            else:
                hi = mid
    except _Crash as crash:
        mhz = crash.args[0]
        last = attempt.last  # type: ignore[attr-defined]
        why = last.get("error") or "; ".join(last.get("errors") or []) or "no detail"
        return {"ok": False, "crashed_mhz": mhz,
                "error": f"the probe at {mhz} MHz did not complete ({why}): a crash is not "
                "a timing bound, so no fmax is reported; best passing clock so far "
                f"{lo} MHz", "runs": runs, "best_so_far": publish(best), "last": last}
    # hi is None when every run passed and the budget ran out: fmax is >= lo, unbracketed.
    # A bracket is a passing lo and a failing hi; it has converged when it is within the
    # tolerance. A bracket wider than the tolerance (run budget spent mid-bisection) is
    # still a bracket: fmax lies in [lo, hi).
    return {
        "ok": True,
        "fmax_mhz": lo,
        "bracket_mhz": [lo, hi],
        "bracketed": hi is not None,
        "converged": hi is not None and hi - lo <= tolerance_mhz,
        "tolerance_mhz": tolerance_mhz,
        "runs": runs,
        "best": publish(best),
    }
