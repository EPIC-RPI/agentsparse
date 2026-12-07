"""Run a projection model on records: bind inputs, call the model, write projection records.

Binding, per design point:

1. Candidates are the ``ok`` records of the model's links that carry the model's key metric
   (its first record-bound candidate input). Each is paired with its baseline by
   :func:`agentsparse.results.vs_baseline` (same study, harness, workload, tier, params);
   pairing is never re-implemented here.
2. A design point is (unit, variant, harness, workload, params, and the projection model
   for projection records). Where a point was measured at several tiers or several times,
   the best evidence is used: measured before estimated, then the higher tier, then the
   later record.
3. Each input takes, in order: a stated value (``--set``), the metric from the candidate or
   baseline record, the model default. A required input left without a value skips the
   point, with the reason.

Every point yields a ``link: projection``, ``tier: projection``, ``estimated: true``
candidate record and, when the model produces one, a baseline record with the same
params, so ``vs_baseline`` pairs projections like any other evidence. A record carries its
outputs as metrics, the inputs it consumed as ``in_<name>`` metrics, stated or default
inputs as ``assumed_<name>`` metrics, the consumed record ids as ``record:<id>`` entries in
``artifacts``, and the model name in ``tools.projection``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import __version__, results
from agentsparse import study as study_mod
from agentsparse.results.query import MODEL_PARAMS

from . import registry
from .tiers import evidence_key

Row = dict[str, Any]
CITE = "record:"
# tools entries a landing-spot projection carries (landing.tools_entries) and passes on
SPOT_TOOLS = ("spot", "spot_ref", "spot_status", "projection_fidelity")


class ProjectionError(ValueError):
    """The model cannot run as asked (missing inputs, bad values, privacy)."""


@dataclass
class Point:
    candidate: Row | None
    baseline: Row | None


@dataclass
class Projection:
    model: str
    params: dict[str, Any]
    values: dict[str, Any]
    origins: dict[str, str]  # input -> record id, "stated" or "default"
    result: dict[str, Any]
    consumed: list[str]
    records: list[Row] = field(default_factory=list)
    label: str = ""


def parse_settings(pairs: list[str] | None) -> dict[str, Any]:
    """``["channel_gbps=19.2", "channels=8", "profile=x"]`` -> numbers where they parse."""
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ProjectionError(f"--set expects NAME=VALUE, got {pair!r}")
        key, text = pair.split("=", 1)
        value: Any = text
        for conv in (int, float):
            try:
                value = conv(text)
                break
            except ValueError:
                continue
        out[key.strip()] = value
    return out


def _point_key(rec: Row) -> tuple:
    """The design point; params naming the model a tier ran on (``params.memory``,
    results.md) are not part of it, so a simulated and a card record of one point
    compete as tiers of the same point."""
    params = {k: v for k, v in (rec.get("params") or {}).items() if k not in MODEL_PARAMS}
    return (
        rec["unit"],
        rec.get("variant", ""),
        rec["harness"],
        rec.get("workload", ""),
        json.dumps(params, sort_keys=True),
        results.projection_key(rec),
    )


def label_of(model: registry.Model, values: dict[str, Any], origins: dict[str, str],
             upstream: Row | None, label: str | None = None) -> str:
    """The identity of a projection beyond its design point: ``label`` when given, else
    the stated inputs (``share=0.262``) and the text inputs set away from their default;
    a projection of a projection appends its upstream's label (``... <- fixed_from=x``).
    Two runs at one point with different stated inputs are two projections, not re-runs."""
    if label is None:
        bits = []
        for inp in model.inputs:
            if inp.name not in values:
                continue
            v = values[inp.name]
            if origins.get(inp.name) == "stated" or (inp.text and v != inp.default):
                bits.append(f"{inp.name}={v:g}" if isinstance(v, float) else
                            f"{inp.name}={v}")
        label = ", ".join(bits)
    up = (upstream or {}).get("tools", {}).get("projection_label", "") if (
        upstream or {}).get("link") == "projection" else ""
    return f"{label} <- {up}" if up else label


def points(model: registry.Model, rows: list[Row], settings: dict[str, Any], *,
           tier: str | None = None, variant: str | None = None, unit: str | None = None,
           where: dict[str, Any] | list[str] | None = None) -> list[Point]:
    """The design points ``model`` can run on, each with its best candidate record and the
    baseline ``vs_baseline`` pairs it with. ``where``: ``K=V`` conditions read by the one
    ``--where`` parser of ``asp results`` (``results.where``), or a dict of params."""
    key = model.key_metric(settings)
    if key is None:
        return [Point(None, None)]
    if isinstance(where, list):
        usable = results.where(results.select(rows, link=model.links, ok=True, tier=tier),
                               where)
    else:
        usable = results.select(rows, link=model.links, ok=True, tier=tier, **(where or {}))
    if variant is not None:
        usable = [r for r in usable if r.get("variant", "") == variant or r["role"] == "baseline"]
    by_id = {r["id"]: r for r in usable}
    best: dict[tuple, Point] = {}
    for t in sorted({r["tier"] for r in usable}):
        for pair in results.vs_baseline(usable, key, tier=t):
            cand = by_id[pair["candidate_id"]]
            if unit is not None and cand["unit"] != unit:
                continue
            base = by_id.get(pair["baseline_id"]) if pair["baseline_id"] else None
            k = _point_key(cand)
            if k not in best or (base is not None, *evidence_key(cand)) > (
                    best[k].baseline is not None, *evidence_key(best[k].candidate or {})):
                best[k] = Point(cand, base)
    return [best[k] for k in sorted(best, key=str)]


# Record metric -> the model-side name a producer may have used instead. ``activations``
# (every bank's row openings, hwtools.sim) is deliberately absent: it is not the busiest
# bank's count that ``bank_activations`` prices.
_METRIC_FALLBACKS: dict[str, str] = {
    "row_hits": "local_requests",
    "bank_busy_cycles": "bank_busy",
}


def _record_value(rec: Row, metric: str) -> float | int | None:
    v = results.value(rec, metric)
    if isinstance(v, bool):
        v = None
    if v is None and metric in _METRIC_FALLBACKS:
        v = results.value(rec, _METRIC_FALLBACKS[metric])
        if isinstance(v, bool):
            v = None
    if v is None and metric == "out_bytes":
        ob = results.value(rec, "out_beats")
        if ob is not None and not isinstance(ob, bool):
            p = rec.get("params") or {}
            if "OUT_W" in p:
                out_bb = int(p["OUT_W"]) // 8
            else:
                bb = int(p.get("BEAT_W", 256)) // 8
                out_bb = int(p.get("OUT_BEATS", 1)) * bb
            v = float(ob) * out_bb
    return v


def _resolve(model: registry.Model, pt: Point, settings: dict[str, Any]
             ) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    values: dict[str, Any] = {}
    origins: dict[str, str] = {}
    missing: list[str] = []
    for inp in model.inputs:
        v: Any = None
        if inp.name in settings:
            v, origin = settings[inp.name], "stated"
            if not inp.text and not isinstance(v, int | float):
                raise ProjectionError(f"--set {inp.name}={v!r}: a number is expected")
        else:
            origin = ""
            rec = pt.candidate if inp.side == "candidate" else pt.baseline
            metric = model.metric_of(inp, settings)
            if metric and rec is not None:
                v = _record_value(rec, metric)
                if v is not None:
                    origin = rec["id"]
            if v is None and inp.default is not None:
                v, origin = inp.default, "default"
        if v is None:
            if inp.required:
                missing.append(inp.name)
            continue
        values[inp.name] = v
        origins[inp.name] = origin
    return values, origins, missing


def _metric_unit(rec: Row | None, metric: str | None, fallback: str) -> str:
    if rec is not None and metric:
        m = rec.get("metrics", {}).get(metric)
        if m:
            return m["unit"]
    return fallback


FOLLOWS_METRIC = "metric's unit"


def _stated_unit(model: registry.Model, inp: registry.Input, pt: Point,
                 settings: dict[str, Any]) -> str:
    """The unit of a stated input; ``"metric's unit"`` takes the unit of the metric chosen
    by the model's ``$name`` binding, as recorded on the candidate."""
    if inp.unit != FOLLOWS_METRIC:
        return inp.unit
    for other in model.inputs:
        if other.metric and other.metric.startswith("$"):
            metric = model.metric_of(other, settings)
            return _metric_unit(pt.candidate, metric,
                                results.DEFAULT_UNITS.get(metric or "", "1"))
    return "1"


def _input_metrics(model: registry.Model, pt: Point, settings: dict[str, Any],
                   values: dict[str, Any], origins: dict[str, str], side: str
                   ) -> dict[str, Any]:
    """``in_*`` (from records) and ``assumed_*`` (stated or default) metrics for ``side``:
    the inputs read from that side's record, plus every stated input."""
    out: dict[str, Any] = {}
    for inp in model.inputs:
        if inp.name not in values or inp.text:
            continue
        origin = origins[inp.name]
        if origin in ("stated", "default"):
            out[f"assumed_{inp.name}"] = (values[inp.name], _stated_unit(model, inp, pt,
                                                                          settings))
        elif inp.side == side:
            rec = pt.candidate if side == "candidate" else pt.baseline
            name = inp.name[5:] if inp.name.startswith("base_") else inp.name
            unit = _metric_unit(rec, model.metric_of(inp, settings), inp.unit)
            out[f"in_{name}"] = (values[inp.name], unit)
    return out


def _destination(dest: str | Path | None) -> tuple[Path, study_mod.Study | None]:
    if dest is None:
        st = study_mod.load()
        return st.root, st
    path = Path(dest)
    try:
        st = study_mod.load(path if path.is_dir() else path.parent)
    except study_mod.StudyError:
        st = None
    return path, st


def run(name: str, rows: list[Row], *, settings: dict[str, Any] | None = None,
        dest: str | Path | None = None, record: bool = True, tier: str | None = None,
        variant: str | None = None, unit: str | None = None,
        where: dict[str, Any] | list[str] | None = None,
        label: str | None = None) -> tuple[list[Projection], list[str]]:
    """Run model ``name`` over ``rows``. Returns the projections and the reasons points were
    skipped. With ``record`` the records are appended to ``dest`` (a study directory or a
    records file; default: the study at the working directory). ``label`` names this run
    (``tools.projection_label``); without it the label is derived from the stated inputs
    (:func:`label_of`), so runs with different stated inputs stay apart."""
    model = registry.get(name)
    settings = dict(settings or {})
    unknown = sorted(set(settings) - {i.name for i in model.inputs})
    if unknown:
        raise ProjectionError(f"{name} has no input(s) {unknown}; see `asp project {name} "
                              f"--describe`")
    target, st = _destination(dest)
    projections: list[Projection] = []
    skipped: list[str] = []
    found = points(model, rows, settings, tier=tier, variant=variant, unit=unit, where=where)
    if not found:
        key = model.key_metric(settings)
        skipped.append(f"no ok record of link {'/'.join(model.links)} carries `{key}`")
    for pt in found:
        values, origins, missing = _resolve(model, pt, settings)
        where_txt = pt.candidate["id"] if pt.candidate else "stated inputs"
        if missing:
            skipped.append(f"{where_txt}: no value for {', '.join(missing)} (state it with "
                           f"--set or record the metric)")
            continue
        try:
            result = model.fn(values)
        except (ValueError, KeyError) as exc:
            skipped.append(f"{where_txt}: {exc}")
            continue
        consumed = sorted({o for o in origins.values() if o not in ("stated", "default")})
        proj = Projection(model.name, dict(pt.candidate["params"]) if pt.candidate else {},
                          values, origins, result, consumed)
        proj.label = label_of(model, values, origins, pt.candidate, label)
        proj.records = _records(model, pt, settings, proj, target, st)
        projections.append(proj)
    if record:
        consumed_rows = [r for r in rows if r["id"] in {i for p in projections
                                                         for i in p.consumed}]
        if st is not None and st.visibility == "open" and any(
                r["visibility"] == "private" for r in consumed_rows):
            raise ProjectionError("refusing to write projections of private records into "
                                  f"open study {st.name!r}")
        for proj in projections:
            for rec in proj.records:
                results.append(target, rec)
    return projections, skipped


def _records(model: registry.Model, pt: Point, settings: dict[str, Any], proj: Projection,
             target: Path, st: study_mod.Study | None) -> list[Row]:
    cand = pt.candidate
    text = {i.name: proj.values[i.name] for i in model.inputs if i.text and i.name in proj.values}
    tools = {"projection": model.name, "agentsparse": __version__,
             "projection_label": proj.label}
    if text:
        tools["projection_settings"] = json.dumps(text, sort_keys=True)
    if cand is not None and cand.get("link") == "projection":
        # a projection of a projection: which model's output it consumed is part of its
        # identity (two source models at one design point are two results)
        tools["projection_of"] = cand.get("tools", {}).get("projection", "")
        # a result derived from a landing-spot projection stays at that spot (and as
        # provisional as it was)
        for k in SPOT_TOOLS:
            if k in cand.get("tools", {}):
                tools[k] = cand["tools"][k]
    tools.update(proj.result.get("tools") or {})
    units = {o.name: o.unit for o in model.outputs}
    stated = ", ".join(f"{k}={proj.values[k]}" for k, o in proj.origins.items()
                       if o in ("stated", "default"))
    note = f"projection {model.name}"
    if proj.result.get("note"):
        note += f"; {proj.result['note']}"
    if stated:
        note += f"; assumed {stated}"
    study_dir = target if target.is_dir() else (st.root if st else None)
    common: dict[str, Any] = {"link": "projection", "tier": "projection", "estimated": True,
                              "tools": tools, "params": proj.params, "note": note}
    if cand is not None:
        common.update(variant=cand.get("variant"), workload=cand.get("workload"),
                      harness=cand["harness"])
    if st is None:
        src = cand or {}
        common.update(study=src.get("study", "projection"),
                      visibility=src.get("visibility", "open"))
    out: list[Row] = []
    sides = [("candidate", proj.result["candidate"], cand)]
    if proj.result.get("baseline"):
        sides.append(("baseline", proj.result["baseline"], pt.baseline))
    for role, outputs, src_rec in sides:
        metrics: dict[str, Any] = {
            k: (v if isinstance(v, bool) else float(v), units.get(k, "1"))
            for k, v in outputs.items()}
        metrics.update(_input_metrics(model, pt, settings, proj.values, proj.origins, role))
        # coefficients the model stated itself (a landing spot's): the stated-inputs rule
        metrics.update(proj.result.get("assumed") or {})
        cited = [CITE + i for i in proj.consumed
                 if role == "candidate" or (pt.baseline and i == pt.baseline["id"])]
        unit_name = (src_rec or {}).get("unit")
        if unit_name is None:
            unit_name = (cand or {}).get("unit") if role == "candidate" else (
                str(st.harness.get("baseline", "baseline")) if st else "baseline")
        if unit_name is None:
            unit_name = st.top if st else "unit"
        fields = dict(common)
        if role == "baseline":
            # the baseline's own label, never the candidate's (results.md); params stay
            # the candidate's so the pair still pairs
            fields["variant"] = baseline_variant(st, pt.baseline)
        rec = results.record(study_dir, role=role, metrics=metrics, artifacts=cited,
                             unit=unit_name, **{k: v for k, v in fields.items()
                                                if v is not None})
        out.append(rec)
    return out


def baseline_variant(st: study_mod.Study | None, base: Row | None) -> str | None:
    """The variant a projection's baseline side carries: the study's ``[baseline]
    variant`` when declared, else the variant of the baseline record consumed, else
    none."""
    declared = (st.baseline.get("variant") if st is not None else None) or None
    return str(declared) if declared else ((base or {}).get("variant") or None)


def cited_ids(rec: Row) -> list[str]:
    """The record ids a projection record says it consumed."""
    return [a[len(CITE):] for a in rec.get("artifacts", []) if a.startswith(CITE)]
