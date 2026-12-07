"""Parsers for what the flows print: the post-route analysis lines, DRC and antenna
reports, and the route log. Pure functions over text, tested on committed fixtures."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

ASP_LINE = re.compile(r"^ASP (\w+) (\S+)\s*$", re.M)


def parse_asp(text: str) -> dict[str, float]:
    """``ASP <key> <value>`` lines printed by ``tcl/post_route.tcl``, as floats."""
    out: dict[str, float] = {}
    for key, value in ASP_LINE.findall(text):
        try:
            out[key] = float(value)
        except ValueError:
            continue
    return out


def reports_block(text: str) -> str:
    m = re.search(r"ASP_REPORTS_BEGIN\n(.*?)ASP_REPORTS_END", text, re.S)
    return m.group(1) if m else ""


def critical_path(text: str) -> dict[str, str | None]:
    """Start and end point of the first (setup) path in a report_checks block."""
    start = re.search(r"^Startpoint:\s*(\S+)", text, re.M)
    end = re.search(r"^Endpoint:\s*(\S+)", text, re.M)
    return {"startpoint": start.group(1) if start else None,
            "endpoint": end.group(1) if end else None}


def drc_violations(rpt: Path | str) -> int | None:
    """Violations listed in TritonRoute's ``5_route_drc.rpt`` (an empty file means 0)."""
    path = Path(rpt)
    if not path.is_file():
        return None
    return len(re.findall(r"^\s*violation type:", path.read_text(errors="replace"), re.M))


def route_violations(log_text: str) -> int | None:
    """The last ``Number of violations = N`` of a detailed-route log."""
    found = re.findall(r"Number of violations = (\d+)", log_text)
    return int(found[-1]) if found else None


def antenna(text: str) -> dict[str, int | None]:
    nets = re.findall(r"Number of nets violated:\s*(\d+)", text)
    pins = re.findall(r"Number of pins violated:\s*(\d+)", text)
    return {"antenna_nets": int(nets[-1]) if nets else None,
            "antenna_pins": int(pins[-1]) if pins else None}


def hold_repair(cts_log: str) -> dict[str, Any]:
    """Whether CTS ran hold repair and how many hold buffers it inserted."""
    ran = "Repair hold violations" in cts_log
    none = "No hold violations found" in cts_log
    inserted = re.findall(r"Inserted (\d+) hold buffers", cts_log)
    return {"hold_repair_ran": ran,
            "hold_buffers": int(inserted[-1]) if inserted else (0 if none else None)}


def fmax_mhz(period_ps: float | None, wns_ps: float | None) -> float | None:
    """Slack-implied maximum clock: the period minus the worst setup slack, or None when
    untimed or non-positive."""
    if period_ps is None or wns_ps is None:
        return None
    eff = period_ps - wns_ps
    if eff <= 0:
        return None
    return round(1e6 / eff, 1)


def path_groups(text: str) -> dict[str, dict[str, Any]]:
    """Worst path of each endpoint group (reg2reg, in2reg, reg2out, in2out) from the
    ``ASP_GROUP_*`` blocks of ``tcl/signoff.tcl``: start, end, slack, cell count, the
    most frequent cell types on it, and the next endpoints by slack."""
    out: dict[str, dict[str, Any]] = {}
    for m in re.finditer(r"ASP_GROUP_BEGIN (\w+)\n(.*?)ASP_GROUP_TOP \1\n(.*?)ASP_GROUP_END \1",
                         text, re.S):
        group, full, top = m.group(1), m.group(2), m.group(3)
        if "No paths found" in full or "Startpoint" not in full:
            continue
        path = critical_path(full)
        slack = re.search(r"^\s*(-?[\d.]+)\s+slack", full, re.M)
        # one line per cell output on the data path: "<inst>/<pin> (<cell>)"
        data = full.split("data arrival time")[0]
        cells = [c for pin, c in re.findall(
            r"\s(\S+/\S+) \((\w+?)(?:x[\dp]+)?_ASAP7_75t_\w+\)", data)
            if not pin.endswith("/CLK")]
        counts: dict[str, int] = {}
        for c in cells:
            counts[c] = counts.get(c, 0) + 1
        ends = re.findall(r"^(\S+) \(\S+\)\s+-?[\d.]+\s+-?[\d.]+\s+(-?[\d.]+) \(",
                          top, re.M)
        out[group] = {
            **path, "slack_ps": float(slack.group(1)) if slack else None,
            "cells": sum(counts.values()),
            "cell_types": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:4]),
            "next_endpoints": [{"endpoint": e, "slack_ps": float(v)} for e, v in ends[:5]],
        }
    return out


DATAPATH_GROUPS = ("in2reg", "reg2reg")  # into a register: the unit's datapath
PORT_GROUPS = ("reg2out", "in2out")  # to an output port: often a ready/valid handshake


def group_timing(groups: dict[str, dict[str, Any]], period_ps: float | None,
                 io_delay_pct: float | None = None) -> tuple[dict[str, Any], str]:
    """``(metrics, warning)`` of the endpoint groups (2026-11-29, a fresh-user study: the
    worst path was a combinational handshake, ``out_ready -> in_ready``, in both the unit
    and its baseline, so ``wns_ps`` and ``fmax_mhz`` compared handshakes, not datapaths).
    Metrics: each group's slack (``slack_<group>_ps``), the datapath's (in2reg, reg2reg)
    worst slack and its fmax (``datapath_slack_ps``, ``fmax_datapath_mhz``), and
    ``worst_is_datapath``. The warning names a worst path that runs to an output port.

    ``datapath_slack_ps`` is the primary quantity: the slack at the target clock.
    ``fmax_datapath_mhz`` is implied from it at that clock, like ``fmax_mhz``, and an
    in2reg path starts after the input delay, a share of the period (``io_delay_pct``), so
    it moves with the target clock (one design: 806.8 MHz at 300 MHz, 1,416.2 MHz at
    1500 MHz): compare it only between runs at one clock, never as a clock-independent
    fmax."""
    slack = {g: p["slack_ps"] for g, p in groups.items() if p.get("slack_ps") is not None}
    if not slack:
        return {}, ""
    out: dict[str, Any] = {f"slack_{g}_ps": round(v, 2) for g, v in sorted(slack.items())}
    worst = min(slack, key=lambda g: slack[g])
    data = [slack[g] for g in DATAPATH_GROUPS if g in slack]
    out["worst_is_datapath"] = worst in DATAPATH_GROUPS
    if data:
        out["datapath_slack_ps"] = round(min(data), 2)
        f = fmax_mhz(period_ps, min(data))
        if f is not None:
            out["fmax_datapath_mhz"] = f
    if worst in DATAPATH_GROUPS:
        return out, ""
    p = groups[worst]
    warn = (f"WORST PATH IS NOT THE DATAPATH: {worst} {p.get('startpoint')} -> "
            f"{p.get('endpoint')} ({slack[worst]} ps) runs to an output port, so wns_ps and "
            "fmax_mhz measure it")
    if data:
        io = (f", input delay {io_delay_pct:g} of the period" if io_delay_pct is not None
              else "")
        warn += (f"; the datapath's worst slack is {round(min(data), 2)} ps at this clock "
                 f"(fmax_datapath_mhz {out.get('fmax_datapath_mhz')}, implied at this "
                 f"clock{io}: it moves with the clock)")
    return out, warn


def path_summary(groups: dict[str, dict[str, Any]]) -> str:
    """One clause per group for a record note."""
    parts = []
    for g in ("reg2reg", "in2reg", "reg2out", "in2out"):
        p = groups.get(g)
        if not p:
            continue
        kinds = ", ".join(f"{n} {k}" for k, n in p["cell_types"].items())
        parts.append(f"{g} {p['slack_ps']} ps {p['startpoint']} -> {p['endpoint']} "
                     f"({p['cells']} cells: {kinds})")
    return "worst paths: " + "; ".join(parts) if parts else ""
