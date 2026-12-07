"""Records in the form of docs/contracts/results.md, built in this one place and
validated and appended by ``agentsparse.results``."""

from __future__ import annotations

import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from .design import Design, source_info

UNITS = {
    "area_um2": "um2", "area_logic_um2": "um2", "area_macro_um2": "um2",
    "area_flop_mem_um2": "um2", "core_area_um2": "um2", "cells": "count",
    "seq_cells": "count", "macros": "count", "wns_ps": "ps", "whs_ps": "ps", "tns_ps": "ps",
    "ths_ps": "ps", "period_ps": "ps", "fmax_mhz": "MHz", "fmax_implied_mhz": "MHz",
    "power_dyn_w": "W", "power_leak_w": "W", "power_total_w": "W", "power_internal_w": "W",
    "power_switching_w": "W", "power_dyn_default_w": "W", "power_macro_dyn_w": "W",
    "power_macro_leak_w": "W", "utilization": "fraction",
    "drc_violations": "count", "antenna_nets": "count", "hold_buffers": "count",
    "activity_matched": "count", "activity_unmatched": "count", "seconds": "s",
    "activity_coverage": "fraction", "activity_cycles": "cycles",
    "activity_inputs_annotated": "count", "activity_inputs_total": "count",
    "activity_regs_annotated": "count", "activity_regs_total": "count",
    "activity_macro_pins_annotated": "count", "activity_macro_pins_total": "count",
    "activity_named_nets_annotated": "count", "activity_nets_annotated": "count",
    "activity_nets_total": "count", "gate_bit_exact": "bool",
    "gate_mismatched_cycles": "cycles", "async_flops": "count", "recovery_ps": "ps",
    "removal_ps": "ps", "area_blackbox_stub_um2": "um2", "area_ram_stub_um2": "um2",
    # each endpoint group's worst slack and the datapath's (reports.group_timing)
    "slack_reg2reg_ps": "ps", "slack_in2reg_ps": "ps", "slack_reg2out_ps": "ps",
    "slack_in2out_ps": "ps", "datapath_slack_ps": "ps", "fmax_datapath_mhz": "MHz",
    "worst_is_datapath": "bool",
}


def metric(name: str, value: Any) -> dict[str, Any]:
    return {"value": value, "unit": UNITS.get(name, "")}


def make(design: Design, *, tier: str, metrics: dict[str, Any], tools: dict[str, Any],
         params: dict[str, Any], estimated: bool, ok: bool = True, link: str = "cost",
         artifacts: list[str] | None = None, note: str = "",
         workload: str = "") -> dict[str, Any]:
    now = datetime.now().astimezone()
    rec: dict[str, Any] = {
        "schema": 1,
        "id": f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}",
        "ts": now.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "study": design.study_name,
        "visibility": design.visibility,
        "unit": design.unit,
        "role": design.role,
        "params": params,
        "harness": design.harness,
        "link": link,
        "tier": tier,
        "estimated": estimated,
        "ok": ok,
        "metrics": {k: metric(k, v) for k, v in metrics.items() if v is not None},
        "tools": tools,
        "source": source_info(design.root or (design.sources[0] if design.sources else None)),
        "artifacts": artifacts or [],
        "note": "; ".join(t for t in (note, design.record_note) if t),
    }
    if design.variant:
        rec["variant"] = design.variant
    if workload:
        rec["workload"] = workload
    return rec


def source_of(design: Design) -> dict[str, Any]:
    """The design's checkout as a run begins (``make`` reads it again per record)."""
    return source_info(design.root or (design.sources[0] if design.sources else None))


def settle(records: list[dict[str, Any]], start: dict[str, Any]) -> None:
    """Give each record the source of the whole run (``results.records.during``): dirty
    when the tree was modified as the run began, or changed before it recorded."""
    from ..results.records import during

    for rec in records:
        rec["source"] = during(start, rec["source"])


def dirty_warning(records: list[dict[str, Any]], design: Design) -> str:
    """The warning to print when any of ``records`` carries ``source.dirty: true``."""
    if not any((r.get("source") or {}).get("dirty") for r in records):
        return ""
    from ..results.records import dirty_warning as warning

    where = design.root or (design.sources[0].parent if design.sources else None)
    return warning(where) or ("WARNING: the tree changed while the run was going; its "
                              "records carry source.dirty=true")


def append(records: list[dict[str, Any]], design: Design, path: str | Path | None) -> Path | None:
    """Validate and append through ``agentsparse.results`` to ``path`` (a ``.jsonl`` file)
    or, without one, to the design's study. Returns the file, or None when the design has
    no study and no path was given."""
    target: Path | None = Path(path) if path is not None else design.root
    if target is None:
        return None
    from .. import results

    out = None
    for rec in records:
        out = results.append(target, rec)
    return out
