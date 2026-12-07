"""The pre-1.0 readers, frozen for the gate of ``migrate_records_v1.py`` (results.md,
"Migration").

The gate checks that the readers' view of a file before migration equals the plain view
of the migrated file. The readers carried the legacy readings until a change of
2026-11-21 deleted them; this file keeps a copy of them as they were just before it
(``results.records.legacy_memory``, ``results.query.clock_of``, ``kind_of``,
``projection_key`` and ``module_of``, ``dossier.evidence.normalise``, ``superseded`` and
the helpers they call), so the gate does not test the migration's rules against
themselves. Do not change them: they are what the readers did, not what they should do.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable
from typing import Any

Row = dict[str, Any]

# ── results.records (before the deletion) ─────────────────────────────────────────────────────────

LEGACY_MEMORY = "hbm_u280"
LEGACY_PRESETS = ("hbm_u280_banks2", "hbm_u280_banks")
MEMORY_PARAM = "memory"
MEMORY_HARNESSES = ("memory-path", "stream", "operator")


def on_memory_model(rec: Row) -> bool:
    if rec.get("harness") not in MEMORY_HARNESSES or rec.get("link") != "behaviour":
        return False
    if rec.get("tier") == "sim_rtl":
        return True
    return rec.get("tier") == "model" and str(
        (rec.get("tools") or {}).get("estimator", "")).startswith("hbm_pricing")


def legacy_memory(rec: Row) -> Row:
    if not on_memory_model(rec) or MEMORY_PARAM in (rec.get("params") or {}):
        return rec
    preset, variant = LEGACY_MEMORY, rec.get("variant")
    for name in LEGACY_PRESETS:
        if variant == name or (variant or "").endswith("+" + name):
            preset = name
            variant = variant[: -len(name) - 1] if variant != name else None
            break
    out = {**rec, "params": {**(rec.get("params") or {}), MEMORY_PARAM: preset}}
    if variant:
        out["variant"] = variant
    else:
        out.pop("variant", None)
    return out


# ── results.retracts (before the deletion) ────────────────────────────────────────────────────────


def _retracted_by(rec: Row) -> list[str]:
    return [a[len("retracts:"):] for a in rec.get("artifacts", []) or []
            if isinstance(a, str) and a.startswith("retracts:")]


def active(rows: Iterable[Row]) -> list[Row]:
    rows = list(rows)
    gone = {t for r in rows for t in _retracted_by(r)}
    return [r for r in rows if r.get("id") not in gone and not _retracted_by(r)
            and not any(isinstance(a, str) and a.startswith("migrates:")
                        for a in r.get("artifacts", []) or [])]


# ── results.query (before the deletion) ───────────────────────────────────────────────────────────

_NOTE_CLOCK_TIERS = ("est_fpga", "synth_fpga", "route_fpga", "synth_asic", "route_asic")
_NOTE_CLOCK = re.compile(r"\bat (\d+(?:\.\d+)?) MHz\b")
CLOCK_PARAMS = ("clk_mhz", "CLK_MHZ")


def projection_key(rec: Row) -> tuple:
    if rec.get("link") != "projection":
        return ()
    tools = rec.get("tools", {})
    label = tools.get("projection_label")
    if label is None:
        assumed = sorted((k, json.dumps(m.get("value"))) for k, m in
                         rec.get("metrics", {}).items() if k.startswith("assumed_"))
        label = json.dumps([assumed, tools.get("projection_settings", "")])
    return (tools.get("projection", ""), tools.get("projection_of", ""), label)


def kind_of(rec: Row) -> str:
    metrics = rec.get("metrics") or {}
    if any(str(a).startswith("migrates:") for a in rec.get("artifacts") or []):
        return "migration"
    if "mutants_total" in metrics:
        return "mutation"
    if any(str(a).startswith("retracts:") for a in rec.get("artifacts") or []):
        return "retraction"
    params = rec.get("params") or {}
    note = str(rec.get("note") or "")
    if ("clock_search" in (rec.get("tools") or {}) or params.get("SEARCH") == "fmax"
            or (rec.get("link") == "cost" and (set(metrics) == {"fmax_mhz"}
                                               or note.startswith("clock search")))):
        return "clock_search"
    return "measurement"


def clock_of(rec: Row) -> float | None:
    params = rec.get("params") or {}
    for k in CLOCK_PARAMS:
        v = params.get(k)
        if isinstance(v, int | float) and not isinstance(v, bool):
            return float(v)
    if kind_of(rec) != "measurement":
        return None
    if rec.get("link") == "cost" and rec.get("tier") in _NOTE_CLOCK_TIERS:
        m = _NOTE_CLOCK.search(str(rec.get("note") or ""))
        if m:
            return float(m.group(1))
    return None


_REPLAY_SCOPE_MODULE = {"core": "replay_core", "datapath": "replay_datapath",
                        "capture": "replay_core"}


def module_of(rec: Row, cell_names: Collection[str] | None = None) -> str:
    unit = str(rec.get("unit", ""))
    if rec.get("harness") != "replay":
        return unit
    scope = (rec.get("params") or {}).get("SCOPE")
    if scope in _REPLAY_SCOPE_MODULE:
        return _REPLAY_SCOPE_MODULE[scope]
    variant = rec.get("variant")
    if scope in ("cell", "model") and variant and variant != unit and (
            cell_names is None or variant in cell_names):
        return str(variant)
    return unit


# ── dossier.evidence (before the deletion) ────────────────────────────────────────────────────────


def is_legacy_estimate(rec: Row) -> bool:
    tools = " ".join(rec.get("tools", {})).lower()
    return (rec.get("tier") == "synth_fpga" and rec.get("estimated") is True
            and "yosys" in tools and "vivado" not in tools)


def at_baseline_point(rec: Row, baseline: dict[str, Any]) -> bool:
    params = rec.get("params", {})
    for k, v in baseline.items():
        if isinstance(v, str) and v.startswith("@"):
            if v[1:] not in params:
                return False
            v = params[v[1:]]
        if k not in params or params[k] != v:
            return False
    return bool(baseline)


def normalise(rows: Iterable[Row], baseline: dict[str, Any] | None = None,
              cells: set[str] | None = None) -> list[Row]:
    out = []
    for r in rows:
        if is_legacy_estimate(r):
            r = {**r, "tier": "est_fpga"}
        clock = clock_of(r)
        if clock is not None and not any(k in r.get("params", {}) for k in CLOCK_PARAMS):
            r = {**r, "params": {**r.get("params", {}), "clk_mhz": clock}}
        module = module_of(r, cells if cells is not None else set())
        if "unit" in r and module != r["unit"]:
            r = {**r, "unit": module}
        if baseline and r.get("role") == "candidate" and r.get("link") != "projection" \
                and at_baseline_point(r, baseline):
            r = {**r, "role": "baseline"}
        out.append(r)
    return out


def measurement_key(rec: Row) -> tuple:
    return (rec["link"], rec["tier"], rec["unit"], rec["role"], rec["harness"],
            rec.get("workload", ""), json.dumps(rec.get("params", {}), sort_keys=True),
            projection_key(rec), kind_of(rec))


def _values(rec: Row) -> dict[str, Any]:
    return {k: (m.get("value") if isinstance(m, dict) else m)
            for k, m in rec.get("metrics", {}).items()}


def _same_values(a: Row, b: Row) -> bool:
    va, vb = _values(a), _values(b)
    common = set(va) & set(vb)
    return bool(common) and all(va[k] == vb[k] for k in common)


def superseded(rows: Iterable[Row]) -> dict[str, str]:
    labelled: dict[tuple, list[tuple[int, Row]]] = {}
    rows = list(rows)
    for i, r in enumerate(rows):
        if r.get("variant"):
            labelled.setdefault(measurement_key(r), []).append((i, r))
    out: dict[str, str] = {}
    for i, r in enumerate(rows):
        if r.get("variant"):
            continue
        later = [x for j, x in labelled.get(measurement_key(r), [])
                 if j > i and _same_values(r, x)]
        if later:
            out[r["id"]] = later[0]["id"]
    return out


def view(rows: list[Row], baseline: dict[str, Any] | None, cells: set[str]) -> list[Row]:
    """The records as the pre-1.0 readers showed them: load's memory reading, active, the
    dossier's normalisation and superseded filter."""
    norm = normalise(active([legacy_memory(r) for r in rows]), baseline or None, cells)
    sup = superseded(norm)
    return [r for r in norm if r["id"] not in sup]
