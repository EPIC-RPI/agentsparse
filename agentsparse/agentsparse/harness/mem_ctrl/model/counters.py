"""Golden model of ``rtl/mc_counters.sv`` and the coefficients derived from the counters."""

from __future__ import annotations

from typing import Any

from .config import COUNTERS


def counters_trace(inputs: list[dict[str, int]], p: dict[str, Any]) -> list[list[int]]:
    """Counter values in each cycle (before its edge) for per-cycle inputs: ``clear``,
    ``cmd_ev`` (bits ``EV_*``), ``col_first``, ``row_first``, ``occ``, ``req_valid``,
    ``req_ready``, ``rsp_valid``, ``rsp_ready``."""
    mask = (1 << p["CNT_W"]) - 1
    c = dict.fromkeys(COUNTERS, 0)
    out = []
    for x in inputs:
        out.append([c[k] for k in COUNTERS])
        if x["clear"]:
            c = dict.fromkeys(COUNTERS, 0)
            continue

        def ev(name: str, bits: int = x["cmd_ev"]) -> bool:
            return bool(bits >> p[name] & 1)

        events = {"row_hits": ev("EV_RD") and x["col_first"],
                  "row_misses": ev("EV_ACT") and x["row_first"],
                  "row_conflicts": ev("EV_PRE") and x["row_first"],
                  "cmd_act": ev("EV_ACT"), "cmd_pre": ev("EV_PRE"), "cmd_prea": ev("EV_PREA"),
                  "cmd_ref": ev("EV_REF"), "cmd_rd": ev("EV_RD"),
                  "ref_busy_cycles": ev("EV_BUSY"),
                  "req_stall_cycles": x["req_valid"] and not x["req_ready"],
                  "rsp_stall_cycles": x["rsp_valid"] and not x["rsp_ready"],
                  "rsp_beats": x["rsp_valid"] and x["rsp_ready"],
                  "sched_drops": ev("EV_DROP"), "row_yields": ev("EV_YIELD")}
        for k, v in events.items():
            c[k] = (c[k] + int(bool(v))) & mask
        c["occ_sum"] = (c["occ_sum"] + x["occ"]) & mask
        c["occ_max"] = max(c["occ_max"], x["occ"])
    return out


def derived(cnt: dict[str, int], cycles: int, p: dict[str, Any], tck_ps: int
            ) -> dict[str, float]:
    """Coefficients of one run: row-buffer outcome fractions, bandwidth (GB/s and as a
    fraction of the device peak), mean occupancy and refresh blocking."""
    served = cnt["row_hits"] + cnt["row_misses"] + cnt["row_conflicts"]
    seconds = cycles * tck_ps * 1e-12
    peak = p["BEAT_BYTES"] / (p["T_BL"] * tck_ps * 1e-3)  # GB/s
    gbps = cnt["cmd_rd"] * p["BEAT_BYTES"] / seconds / 1e9 if seconds else 0.0
    return {
        "row_hit_rate": cnt["row_hits"] / served if served else 0.0,
        "row_miss_rate": cnt["row_misses"] / served if served else 0.0,
        "row_conflict_rate": cnt["row_conflicts"] / served if served else 0.0,
        "dram_gbps": gbps,
        "peak_fraction": gbps / peak if peak else 0.0,
        "occ_mean": cnt["occ_sum"] / cycles if cycles else 0.0,
        "ref_busy_fraction": cnt["ref_busy_cycles"] / cycles if cycles else 0.0,
    }
