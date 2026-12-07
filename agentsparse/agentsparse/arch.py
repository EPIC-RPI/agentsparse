"""Architecture manifest: the seam a pluggable core must fit (roadmap A10).

A dataflow accelerator is a set of dedicated stages joined by FIFOs, with each stage
owning memory ports and a share of the device. ``arch.json`` records that seam so a core
can be iterated in isolation and still be known to fit when reinserted::

    {
      "name": "u280-decode-attention-4cu",
      "platform": {"part": "xcu280-fsvh2892-2L-e", "clk_mhz": 300,
                   "hbm_channel_gbps": 14.4, "device": {"lut": 1303680, "ff": 2607360,
                   "bram_tiles": 2016, "uram": 960, "dsp": 9024}},
      "slots": {
        "attention_cu": {
          "count": 4,
          "interface": {"control": "s_axilite", "memory": ["m_axi"], "beat_bits": 512},
          "channels": {"K": [16, 17], "KT": [18, 19], "V": [20, 21]},
          "budget": {"lut": 60000, "ff": 80000, "bram_tiles": 128, "dsp": 400},
          "throughput": {"beats_per_cycle": 1.0}
        }
      }
    }

A slot may carry its own ``clk_mhz`` (default: the platform's) and, under ``interface``,
the port names an rtl unit must expose (``"rtl": {"clock": "clk", "reset": "rst_n"}``) and
the HBM channels an HLS wrapper may bundle onto (``"hbm_channels": [0, 1, 2]``).

``check(result, arch, slot)`` compares a synthesis result (``vivado_ooc``, ``yosys_xilinx``,
or an HLS ``hls_result.json``) against a slot's budget and clock, and returns a structured
verdict. Estimates are compared too, but the verdict says they are estimates: only
post-route or silicon numbers settle a budget. ``check_interface()`` checks the port names
(rtl) or interface pragmas (hls) of the unit's sources against the slot.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REQUIRED_TOP = ("name", "platform", "slots")
REQUIRED_PLATFORM = ("part", "clk_mhz")
BUDGET_KEYS = ("lut", "lut_as_memory", "ff", "bram_tiles", "uram", "dsp")


def load(path: str | Path) -> dict[str, Any]:
    arch = json.loads(Path(path).read_text())
    problems = validate(arch)
    if problems:
        raise ValueError("invalid arch manifest: " + "; ".join(problems))
    return arch


def validate(arch: dict[str, Any]) -> list[str]:
    problems = [f"missing top-level key {k!r}" for k in REQUIRED_TOP if k not in arch]
    plat = arch.get("platform", {})
    problems += [f"platform missing {k!r}" for k in REQUIRED_PLATFORM if k not in plat]
    for name, slot in arch.get("slots", {}).items():
        if "budget" not in slot:
            problems.append(f"slot {name!r} has no budget")
        else:
            bad = [k for k in slot["budget"] if k not in BUDGET_KEYS]
            if bad:
                problems.append(f"slot {name!r} budget has unknown keys {bad}")
        if slot.get("count", 1) < 1:
            problems.append(f"slot {name!r} count must be >= 1")
    return problems


def _utilization(result: dict[str, Any]) -> tuple[dict[str, Any], str, bool]:
    """Pull a utilization block out of any synthesis result shape.

    Returns (utilization, stage_label, estimated)."""
    if result.get("impl"):
        return result["impl"]["utilization"], "post-route (OOC)", False
    if result.get("synth"):
        return result["synth"]["utilization"], "post-synthesis (OOC)", False
    if "utilization" in result:  # yosys_xilinx
        return result["utilization"], "yosys estimate", True
    if "resources" in result:  # hls_result.json (csynth)
        r = result["resources"]
        util = {
            "lut": r.get("LUT"),
            "ff": r.get("FF"),
            "dsp": r.get("DSP"),
            "uram": r.get("URAM"),
            "bram_tiles": (r.get("BRAM_18K") or 0) / 2 if r.get("BRAM_18K") is not None else None,
        }
        return util, "csynth estimate", True
    raise ValueError("result carries no utilization block")


def _timing(result: dict[str, Any]) -> tuple[float | None, str | None]:
    """(achieved_clock_mhz, basis) from whatever timing the result has."""
    stage = result.get("impl") or result.get("synth")
    if stage and stage.get("wns_ns") is not None and result.get("period_ns"):
        return round(
            1000.0 / (result["period_ns"] - stage["wns_ns"]), 1
        ), "WNS at target (lower bound on fmax)"
    if result.get("estimated_clock_ns"):
        return round(1000.0 / result["estimated_clock_ns"], 1), "csynth estimated clock"
    return None, None


def check(result: dict[str, Any], arch: dict[str, Any], slot: str) -> dict[str, Any]:
    """Does ``result`` fit ``arch['slots'][slot]``? Structured verdict, never an exception
    for a mere budget miss."""
    if slot not in arch.get("slots", {}):
        return {
            "ok": False,
            "error": f"unknown slot {slot!r}; slots: {list(arch.get('slots', {}))}",
        }
    s = arch["slots"][slot]
    util, basis, estimated = _utilization(result)
    budget = s.get("budget", {})
    per_resource: dict[str, Any] = {}
    fits = True
    for k, limit in budget.items():
        used = util.get(k)
        if used is None:
            per_resource[k] = {"used": None, "budget": limit, "ok": None}
            continue
        ok = used <= limit
        fits = fits and ok
        per_resource[k] = {
            "used": used,
            "budget": limit,
            "ok": ok,
            # a zero budget forbids the resource: no fraction of it exists
            "fraction": round(used / limit, 3) if limit else None,
        }
    clk_target = s.get("clk_mhz", arch["platform"]["clk_mhz"])
    achieved, tbasis = _timing(result)
    clk_ok = None if achieved is None else achieved >= clk_target
    fits = fits and (clk_ok is not False)
    count = s.get("count", 1)
    device = arch["platform"].get("device", {})
    device_fraction = {
        k: round(v["used"] * count / device[k], 4)
        for k, v in per_resource.items()
        if v["used"] is not None and device.get(k)
    }
    return {
        "ok": fits,
        "slot": slot,
        "count": count,
        "basis": basis,
        "estimated": estimated,
        "resources": per_resource,
        "clock": {
            "target_mhz": clk_target,
            "achieved_mhz": achieved,
            "basis": tbasis,
            "ok": clk_ok,
        },
        "device_fraction_all_instances": device_fraction,
        "note": NOTES[basis],
    }


NOTES = {
    "post-route (OOC)": "out-of-context post-route numbers: optimistic (no I/O timing, no "
    "congestion from the rest of the design); a budget is settled on the full design",
    "post-synthesis (OOC)": "out-of-context post-synthesis numbers: optimistic, and routing "
    "is not yet accounted for",
    "yosys estimate": "estimate only: a budget is settled by post-route or silicon numbers",
    "csynth estimate": "estimate only: a budget is settled by post-route or silicon numbers",
}


def check_interface(
    arch: dict[str, Any], slot: str, flavor: str, sources: list[str | Path]
) -> dict[str, Any]:
    """Do the unit's sources expose the slot's interface?

    rtl: the slot's clock and reset port names (``interface.rtl``) are ports of the
    sources. hls: control is ``s_axilite`` including ``port=return``, and the ``m_axi``
    bundles do not outnumber ``interface.hbm_channels``. A slot that declares neither is
    reported as not checked (``ok`` None)."""
    iface = arch.get("slots", {}).get(slot, {}).get("interface", {})
    text = "\n".join(Path(f).read_text() for f in sources)
    if flavor == "rtl":
        names = iface.get("rtl")
        if not names:
            return {"check": "interface", "ok": None, "detail": "slot declares no rtl ports"}
        ports = set(re.findall(r"\b(?:input|output|inout)\b[^;,)]*?\b(\w+)\s*(?=[,)]|$)",
                               text, re.M))
        want = [names.get("clock", "clk"), names.get("reset", "rst_n")]
        missing = [p for p in want if p not in ports]
        return {"check": "interface", "ok": not missing,
                "detail": f"ports {'/'.join(want)} present" if not missing
                else f"ports missing: {missing}"}
    channels = iface.get("hbm_channels")
    pragmas = re.findall(r"#pragma\s+HLS\s+INTERFACE\s+(\w+)\s+([^\n]*)", text, re.I)
    bundles = sorted({m.group(1) for mode, rest in pragmas if mode.lower() == "m_axi"
                      for m in [re.search(r"bundle=(\w+)", rest)] if m})
    control = any(mode.lower() == "s_axilite" and "port=return" in rest for mode, rest in pragmas)
    ok = control and (channels is None or len(bundles) <= len(channels))
    return {"check": "interface", "ok": ok,
            "detail": f"{len(bundles)} m_axi bundle(s) {bundles} for "
            f"{'any' if channels is None else len(channels)} HBM channel(s); s_axilite "
            f"control {'present' if control else 'MISSING'}"}
