"""Tier ordering and plain-language names (contract ``results.md``, "Tiers").

The order is "how close to the real thing": a later tier is better evidence for the same
quantity. Used to pick the best record of a design point and to order tables.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

TIER_ORDER: tuple[str, ...] = (
    "model",
    "est_fpga",
    "est_hls",
    "sim_c",
    "sim_rtl",
    "cosim",
    "synth_fpga",
    "route_fpga",
    "sim_gate",
    "formal",
    "synth_asic",
    "route_asic",
    "fpga",
    "eval",
    "projection",
)

# The order a study climbs the tiers in, which a brief's stop tier is a rung of (the
# evidence-ladder skill; `asp regress` runs the RTL simulation before the synthesis step
# that writes the yosys estimate): TIER_ORDER with the open-tool FPGA estimate moved from
# below the simulations to just below the Vivado synthesis it stands in for. TIER_ORDER
# ranks evidence for one quantity (an estimate is the weakest cost evidence) and compares
# tiers of one kind the same way; across kinds it would put a function question at
# `sim_rtl` above a cost stop at `est_fpga`.
LADDER: tuple[str, ...] = tuple(
    t for x in TIER_ORDER if x != "est_fpga"
    for t in (("est_fpga", x) if x == "synth_fpga" else (x,)))

TIER_NAMES: dict[str, str] = {
    "model": "golden model or analytical estimate",
    "est_fpga": "open-tool FPGA estimate (yosys)",
    "est_hls": "HLS synthesis estimate (Vitis csynth), not Vivado",
    "sim_c": "HLS C simulation",
    "sim_rtl": "RTL simulation",
    "cosim": "HLS RTL co-simulation",
    "synth_fpga": "Vivado synthesis, out of context",
    "route_fpga": "Vivado place and route, out of context",
    "sim_gate": "gate-level simulation of the netlist",
    "formal": "formal proof of the module's properties (SymbiYosys)",
    "synth_asic": "ASAP7 synthesis, pre-layout",
    "route_asic": "ASAP7 post-route (OpenROAD)",
    "fpga": "on the FPGA card",
    "eval": "model evaluation through the injector",
    "projection": "projection model",
}


def rank(tier: str) -> int:
    """Position of ``tier`` in :data:`TIER_ORDER` (unknown tiers sort first)."""
    try:
        return TIER_ORDER.index(tier)
    except ValueError:
        return -1


def ladder_rank(tier: str) -> int:
    """Position of ``tier`` in :data:`LADDER` (unknown tiers sort first): how far up the
    ladder a stop tier lets a study climb."""
    try:
        return LADDER.index(tier)
    except ValueError:
        return -1


def when(rec: dict[str, Any]) -> datetime:
    """The record's timestamp (contract format ``%Y-%m-%dT%H:%M:%S%z``)."""
    ts = rec.get("ts", "")
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S%z")
    except ValueError:
        try:
            return datetime.fromisoformat(ts)
        except ValueError:
            return datetime(1970, 1, 1, tzinfo=UTC)


def evidence_key(rec: dict[str, Any]) -> tuple[bool, int, datetime]:
    """Sort key for "best evidence first" when reversed: measured before estimated, then
    the higher tier, then the later record."""
    return (not rec.get("estimated", False), rank(rec.get("tier", "")), when(rec))
