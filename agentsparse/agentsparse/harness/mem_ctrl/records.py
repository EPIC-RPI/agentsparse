"""Runs of the model controller as evidence records (contract ``results.md``): link
``behaviour`` at tier ``sim_rtl``, harness ``mem-ctrl``; and the controller's ``cost``
records.

Every record's note says what this is: a model controller of ours, not the vendor
controller of the site card, with the timing set it ran and that set's status. A unit and
its baseline carry the same ``params``, so ``results.vs_baseline`` pairs them: a slot unit
(``mc_rd_mask``) against the slot's pass-through at the same point, or a memory-path unit
against ``mp_passthrough``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentsparse import results

from .model import timing

HARNESS = "mem-ctrl"
CONTROLLER_KEYS = ("TIMING", "ADDR_MAP", "SCHED", "QUEUE_DEPTH", "RETURN_DEPTH", "REFRESH",
                   "MAX_BURST", "TAG_W", "PORT_LIMIT", "PORT_DELAY")
PIPELINED = "pipelined"  # the variant of the pipelined controller's records (the single-
# cycle controller of the first version recorded without a variant and without RETURN_DEPTH)


def model_note(p: dict[str, Any]) -> str:
    ts = timing.load(str(p["TIMING"]))
    what = ("U280 clock, geometry and refresh as deployed; core timings are simulator "
            "values" if ts.status == "u280" else "provisional timing set")
    return (f"model controller (mem-ctrl, ours: not the vendor controller); timing set "
            f"{ts.name} ({what}); trends, not absolute agreement, are the claim")


def run_params(res: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    """A run's params: the unit's point knobs, the controller configuration, the port
    model and the slot configuration (never the slot module: that is the record's unit)."""
    out = {k: v for k, v in res["point"].items() if not isinstance(v, list | dict)}
    out.update({k: p[k] for k in CONTROLLER_KEYS})
    out["RETURN_DEPTH"] = p["RET_DEPTH"]  # resolved (0 means "= QUEUE_DEPTH")
    out["port"] = res.get("port") or "full"
    if res.get("slot_cfg"):
        out["slot_cfg"] = res["slot_cfg"]
    return out


def run_metrics(res: dict[str, Any], p: dict[str, Any]) -> dict[str, Any]:
    c, d, lat = res["counters"], res["derived"], res["latency"]
    tck_ns = p["TCK_PS"] * 1e-3
    m: dict[str, Any] = {
        "bit_exact": bool(res["bit_exact"]),
        "cycles": res["cycles"],
        "port_efficiency": res["port_efficiency"],
        "requests": res["requests"],
        "gbps": (res["beats"] * p["BEAT_BYTES"] / (res["cycles"] * tck_ns) if res["cycles"]
                 else 0.0, "GB/s"),
        "peak_fraction": (d["peak_fraction"], "fraction"),
        "row_hit_rate": (d["row_hit_rate"], "fraction"),
        "row_miss_rate": (d["row_miss_rate"], "fraction"),
        "row_conflict_rate": (d["row_conflict_rate"], "fraction"),
        "occ_mean": (d["occ_mean"], "requests"),
        "occ_max": (c["occ_max"], "requests"),
        "ref_busy_fraction": (d["ref_busy_fraction"], "fraction"),
        "lat_mean": (lat["mean"], "cycles"),
        "lat_p50": (lat["p50"], "cycles"),
        "lat_p95": (lat["p95"], "cycles"),
        "lat_max": (lat["max"], "cycles"),
        "lat_mean_ns": (lat["mean"] * tck_ns, "ns"),
        "sched_drops": (c.get("sched_drops", 0), "count"),
        "row_yields": (c.get("row_yields", 0), "count"),
    }
    for k in ("row_hits", "row_misses", "row_conflicts", "cmd_act", "cmd_pre", "cmd_prea",
              "cmd_ref", "cmd_rd"):
        m[k] = (c[k], "count")
    if res.get("port") == "u280":
        m["port_efficiency_card"] = (res["port_efficiency_card"], "fraction")
    return m


def record_run(study_dir: str | Path, res: dict[str, Any], p: dict[str, Any], *,
               role: str, unit: str, tools: dict[str, str], variant: str | None = None,
               params: dict[str, Any] | None = None, artifacts: list[str] | None = None,
               note: str = "") -> dict[str, Any]:
    extra = "" if res["bit_exact"] else f"NOT bit-exact: {res.get('mismatch')}; "
    rec = results.record(
        study_dir, link="behaviour", tier="sim_rtl", role=role, unit=unit, variant=variant,
        params=params or run_params(res, p), metrics=run_metrics(res, p), tools=tools,
        ok=bool(res["bit_exact"]), harness=HARNESS, artifacts=artifacts,
        note=(extra + (note + "; " if note else "") + model_note(p)))
    results.append(study_dir, rec)
    return rec


def record_cost(study_dir: str | Path, *, tier: str, metrics: dict[str, Any],
                tools: dict[str, str], params: dict[str, Any], unit: str, role: str,
                variant: str | None, estimated: bool = False, ok: bool = True,
                artifacts: list[str] | None = None, note: str = "") -> dict[str, Any]:
    rec = results.record(study_dir, link="cost", tier=tier, role=role, params=params,
                         metrics=metrics, tools=tools, unit=unit, variant=variant,
                         harness=HARNESS, estimated=estimated, ok=ok, artifacts=artifacts,
                         note=note or None)
    results.append(study_dir, rec)
    return rec
