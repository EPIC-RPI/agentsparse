"""The per-cell summary table of a replay run, built from records only.

One row per cell at each parameter point (``params`` other than the scope's own keys, e.g.
``K=4``; the baseline once): exhaustive error metrics (``function``/``model``),
twin-against-RTL agreement (``function``/``sim_rtl``), LUT and slack of the cell alone, the
datapath and the core (``cost``/``synth_fpga``, ``route_fpga``), ASAP7 area (``synth_asic``,
``route_asic``) and the ratio of each cost to the exact baseline of the same operation at
the same point, through ``results.vs_baseline``. Columns without any value are left out.

Each cell shows the LATEST record of its kind at that point, whatever its outcome, read
by the one pass rule (``results.query.passed``): a newer failing twin-against-RTL or core
check shows ``FAIL`` in place of an older pass, and a cost whose latest run failed (timing
or DRC missed) shows its value marked ``FAIL``. A table that kept only passing records
would hide a regression behind the last good run.
"""

from __future__ import annotations

import json
from typing import Any

from agentsparse import results
from agentsparse.results.query import passed

# Keys of ``params`` that say where a number was taken, not which cell point it is.
CONTEXT_KEYS = frozenset({"SCOPE", "OP", "W", "LANES", "ACC_W", "N", "M", "SAMPLES", "ACT_AW",
                          "WT_AW", "RES_AW", "CLK_MHZ", "clk_mhz", "corner", "LAYERS"})
COSTS = (  # column stem, tier, metric
    ("lut", "synth_fpga", "lut"), ("lut_route", "route_fpga", "lut"),
    ("wns_ns", "synth_fpga", "wns_ns"), ("wns_route_ns", "route_fpga", "wns_ns"),
    ("um2", "synth_asic", "area_um2"), ("um2_route", "route_asic", "area_um2"),
)


def point(rec: dict[str, Any]) -> dict[str, Any]:
    """The cell parameter point of a record (its params without :data:`CONTEXT_KEYS`)."""
    return {k: v for k, v in rec.get("params", {}).items() if k not in CONTEXT_KEYS}


def _latest(rows: list[dict[str, Any]], pt: dict[str, Any] | None, **sel: Any
            ) -> dict[str, Any] | None:
    """The newest record matching ``sel`` at ``pt``, passing or not."""
    found = [r for r in results.select(rows, **sel) if pt is None or point(r) == pt]
    return max(found, key=lambda r: r["ts"]) if found else None


def _check(rec: dict[str, Any] | None, shown: str) -> str | None:
    """``shown`` for a passing check record, ``FAIL`` for a failing one, ``None`` without."""
    if rec is None:
        return None
    return shown if passed(rec) and _v(rec, "bit_exact") else "FAIL"


def _cost(rec: dict[str, Any] | None, metric: str) -> Any:
    """A cost value; marked ``FAIL`` when its record does not pass (timing, DRC)."""
    v = _v(rec, metric)
    if rec is None or v is None or passed(rec):
        return v
    return f"{_fmt(v)} FAIL"


def _v(rec: dict[str, Any] | None, metric: str) -> Any:
    return None if rec is None else results.value(rec, metric)


def _ratio(pairs: dict[tuple[str, str], list[dict[str, Any]]], variant: str,
           pt: dict[str, Any], metric: str, tier: str, scope: str) -> float | None:
    for r in pairs.get((metric, tier), []):
        if r["variant"] == variant and r["params"].get("SCOPE") == scope \
                and point(r) == pt:
            return r["ratio"]
    return None


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One dict per cell variant and parameter point found in ``rows`` (a baseline that
    was recorded once per candidate point appears once)."""
    keys: dict[tuple[str, str], tuple[str, dict[str, Any] | None]] = {}
    for r in rows:
        v = r.get("variant")
        if not v or r.get("link") not in ("function", "cost"):
            continue
        pt = None if r.get("role") == "baseline" else point(r)
        keys.setdefault((v, json.dumps(pt, sort_keys=True)), (v, pt))
    order = sorted(keys, key=lambda k: (not k[0].startswith("mul"), k[0], k[1]))
    pairs = {(m, t): results.vs_baseline(rows, m, tier=t) for _, t, m in COSTS}
    out = []
    for key in order:
        v, pt = keys[key]
        ch = _latest(rows, pt, variant=v, tier="model", link="function", SCOPE="cell")
        rtl = _latest(rows, pt, variant=v, tier="sim_rtl", link="function", SCOPE="cell")
        core = _latest(rows, pt, variant=v, tier="sim_rtl", link="function", SCOPE="core")
        dot = _latest(rows, pt, variant=v, tier="model", link="function", SCOPE="core")
        row: dict[str, Any] = {
            "cell": v,
            "params": "" if not pt else ",".join(f"{k}={x}" for k, x in pt.items()),
            "role": (ch or rtl or {}).get("role", "baseline" if pt is None else ""),
            "error_rate": _v(ch, "error_rate"), "med": _v(ch, "med"), "mred": _v(ch, "mred"),
            "wce": _v(ch, "wce"), "bias": _v(ch, "bias"),
            "twin_rtl": _check(rtl, f"{_v(rtl, 'vectors')}/{_v(rtl, 'vectors')}"),
            "core_bit_exact": _check(core, f"{_v(core, 'vectors')} dots"),
            "core_cycles": _v(core, "cycles"),
            "dot_rel_err": _v(dot, "dot_rel_err"), "dot_sqnr_db": _v(dot, "dot_sqnr_db"),
        }
        for scope in ("cell", "datapath", "core"):
            for stem, tier, metric in COSTS:
                rec = _latest(rows, pt, variant=v, tier=tier, link="cost", SCOPE=scope)
                row[f"{stem}_{scope}"] = _cost(rec, metric)
                if not stem.startswith("wns"):
                    # a cost whose latest run failed draws no ratio from an older pair
                    stale = rec is not None and not passed(rec)
                    row[f"{stem}_{scope}_ratio"] = (
                        None if pt is None or stale
                        else _ratio(pairs, v, pt, metric, tier, scope))
        out.append(row)
    return out


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def table(rows: list[dict[str, Any]]) -> str:
    """Markdown table of :func:`summary`."""
    summ = summary(rows)
    if not summ:
        return "(no replay records)"
    cols = [c for c in summ[0] if c in ("cell", "params", "role")
            or any(r[c] not in (None, "") for r in summ)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(s[c]) for c in cols) + " |" for s in summ]
    return "\n".join(lines)
