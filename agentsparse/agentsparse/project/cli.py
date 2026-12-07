"""``asp project``: run a landing-spot projection model on measured records.

    asp project list
    asp project <model> --describe
    asp project <model> [--from RECORDS] [--set NAME=V ...] [--where K=V ...] [--tier T]
                        [--variant V] [--unit U] [--label L] [--to RECORDS] [--no-record]
                        [--json]
    asp project compare --metric M [--metric ...] --measured TIER [--model NAME]
                        [--from RECORDS] [--json]
    asp project spots [--spot NAME] [--markdown]
    asp project request_pricing --spot NAME[coef=value,...] ...
    asp project request_pricing --requests FILE [--requests FILE ...] [--param K=V ...]
                        [--set profile=P] [--role R] [--variant V] [--workload W]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agentsparse import results
from agentsparse import study as study_mod

from . import landing, registry
from .compare import compare_tiers
from .runner import ProjectionError, parse_settings, points, run


def register(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    p = sub.add_parser(
        "project",
        help="run a landing-spot projection model on measured coefficients",
        description="Run a landing-spot projection model on measured records and append "
        "link=projection, estimated records citing the records consumed. "
        "`asp project list` names the models; `asp project <model> --describe` gives a "
        "model's inputs, assumptions and outputs; `asp project compare` reports the gap "
        "between projections and measurements at the same design points.",
    )
    p.add_argument("model", help="model name, `list`, `compare` or `spots`")
    p.add_argument("--spot", metavar="NAME", help="re-price at a landing spot (the "
                   "provisional spots are EXPERIMENTAL: docs/archived.md) (request_pricing; "
                   "`asp project spots` lists them); NAME[coef=value,...] pins coefficients "
                   "to measured values")
    p.add_argument("--markdown", action="store_true", help="spots: print the spot's page "
                   "(coefficients and harness-difference checklist)")
    p.add_argument("--from", dest="source", metavar="RECORDS",
                   help="records file or study directory to read (default: this study)")
    p.add_argument("--to", dest="dest", metavar="RECORDS",
                   help="where to append the projection records (default: this study, "
                   "else the --from file)")
    p.add_argument("--set", action="append", metavar="NAME=VALUE",
                   help="state an input (wins over a recorded value; recorded as assumed_*)")
    p.add_argument("--where", action="append", default=[], metavar="K=V",
                   help="only design points whose field K equals V (the --where of asp "
                   "results: K=8 is params.K, params./tools./metrics./source. name a field)")
    p.add_argument("--tier", help="only consume records of this tier")
    p.add_argument("--variant", help="only this candidate variant")
    p.add_argument("--unit", help="only this candidate unit")
    p.add_argument("--label", help="name this run (default: derived from the stated inputs); "
                   "runs of one model at one point with different labels are kept apart")
    p.add_argument("--requests", action="append", default=[], metavar="FILE",
                   help="request_pricing: price a stated request list (JSON list of "
                   "[address, beats]) before any unit exists; repeat for several draws of "
                   "one job (their mean). Recorded as behaviour at tier model")
    p.add_argument("--param", action="append", default=[], metavar="K=V",
                   help="with --requests, or stated requests and no record: the design "
                   "point's params of the model-tier record")
    p.add_argument("--role", choices=("candidate", "baseline"), default="candidate",
                   help="with --requests or stated inputs: the record's role")
    p.add_argument("--workload", help="with --requests or stated inputs: the record's "
                   "workload")
    p.add_argument("--describe", action="store_true", help="print the model's inputs, "
                   "assumptions and outputs")
    p.add_argument("--no-record", action="store_true", help="compute and print only")
    p.add_argument("--json", action="store_true", help="print the structured result")
    p.add_argument("--metric", action="append", default=[], help="compare: metric(s)")
    p.add_argument("--measured", metavar="TIER", help="compare: the measured tier")
    p.add_argument("--predicted", metavar="TIER", default="projection",
                   help="compare: the predicting tier (default projection)")
    p.add_argument("--model", dest="only_model", metavar="NAME",
                   help="compare: only projections of this model")
    p.set_defaults(func=handler)


def _source(arg: str | None) -> Path:
    if arg:
        return results.records_path(arg)
    return results.records_path(study_mod.find_root())


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def handler(args: argparse.Namespace) -> int:
    try:
        return _handle(args)
    except (ProjectionError, results.RecordError, study_mod.StudyError, KeyError,
            landing.SpotError, ValueError) as exc:
        print(f"asp project: {exc}", file=sys.stderr)
        return 2


def _handle(args: argparse.Namespace) -> int:
    if args.model == "list":
        for name in registry.available():
            print(f"{name}: {registry.get(name).summary}")
        return 0
    if args.model == "compare":
        return _compare(args)
    if args.model == "spots":
        return _spots(args)
    model = registry.get(args.model)
    if args.describe:
        print(model.describe())
        return 0
    settings = parse_settings(args.set)
    if args.spot:
        if not any(i.name == "spot" for i in model.inputs):
            raise ProjectionError(f"{model.name} does not price at a landing spot; use "
                                  "request_pricing --spot (end_to_end_share carries the "
                                  "band of a spot projection it consumes)")
        landing.get(args.spot)  # fail early on a bad name or override
        settings["spot"] = args.spot
    if args.requests and model.name != "request_pricing":
        raise ProjectionError("--requests prices a request list: request_pricing only")
    dest: Path | None = Path(args.dest) if args.dest else None
    if args.requests:
        return _stated(args, model, settings, dest)
    source = _source(args.source)
    rows = results.load(source)
    if dest is None:
        try:
            dest = study_mod.find_root()
        except study_mod.StudyError:
            dest = source
    if model.name == "request_pricing" and "requests" in settings and not points(
            model, rows, settings, tier=args.tier, variant=args.variant, unit=args.unit,
            where=list(args.where)) and not args.spot:
        # nothing measured carries the request count: the stated inputs are priced as an
        # analytical estimate (tier model), not projected from a record
        return _stated(args, model, settings, dest)
    projs, skipped = run(model.name, rows, settings=settings, dest=dest,
                         record=not args.no_record, tier=args.tier, variant=args.variant,
                         unit=args.unit, where=list(args.where),
                         label=args.label)
    if args.json:
        print(json.dumps({"projections": [p.records for p in projs], "skipped": skipped},
                         indent=1))
        return 0 if projs else 1
    for proj in projs:
        cand = proj.records[0]
        base = proj.records[1] if len(proj.records) > 1 else None
        outs = ", ".join(
            f"{k} {_fmt(m['value'])}" + (f" (baseline {_fmt(base['metrics'][k]['value'])})"
                                         if base and k in base["metrics"] else "")
            for k, m in cand["metrics"].items() if not k.startswith(("in_", "assumed_")))
        params = " ".join(f"{k}={v}" for k, v in proj.params.items()) or "(stated inputs)"
        cites = ", ".join(proj.consumed) or "none"
        print(f"{params}: {outs}  [from {cites}]")
        for metric in landing.RATIO_METRICS:
            b = landing.band(cand, metric)
            if b is not None and b.low != b.high:
                print(f"  {metric}: {b.text()}"
                      + ("" if b.verdict == "inconclusive" else f" ({b.verdict} across the "
                                                               "band)"))
        if cand["tools"].get("spot"):
            print(f"  {cand['note']}")
    for reason in skipped:
        print(f"skipped: {reason}")
    action = "recorded" if not args.no_record else "computed (not recorded)"
    n = sum(len(p.records) for p in projs)
    print(f"{model.name}: {len(projs)} point(s), {n} record(s) {action}; every value is an "
          f"estimate")
    spot = projs[0].records[0]["tools"].get("spot_ref") if projs else None
    if spot and landing.get(spot).provisional:
        print(f"landing spot {spot} is PROVISIONAL: state its harness differences beside "
              f"these numbers (asp project spots --spot {landing.parse_ref(spot)[0]})")
    return 0 if projs else 1


def _stated(args: argparse.Namespace, model: registry.Model, settings: dict[str, Any],
            dest: Path | None) -> int:
    """request_pricing on a stated request list or stated counts: one behaviour record
    at tier model (agentsparse.project.stated)."""
    from . import stated

    if dest is None:
        dest = study_mod.find_root()
    params = study_mod.parse_sets(args.param)
    unknown = sorted(set(settings) - {i.name for i in model.inputs})
    if unknown:
        raise ProjectionError(f"{model.name} has no input(s) {unknown}")
    try:
        if args.requests:
            extra = sorted(set(settings) - {"profile"})
            if extra:
                raise ProjectionError(f"--requests prices the list itself; --set {extra} "
                                      "would not be used (only profile=...)")
            recs = [stated.record_lists(dest, args.requests,
                                        profile=str(settings.get("profile", "axi3_hbm_pc_256")),
                                        params=params, role=args.role, variant=args.variant,
                                        workload=args.workload)]
        else:
            if "beats_per_request" not in settings:
                raise ProjectionError("stated requests need beats_per_request too (--set "
                                      "beats_per_request=B), or a request list (--requests)")
            values, origins = {}, {}
            for inp in model.inputs:
                if inp.name in settings:
                    values[inp.name], origins[inp.name] = settings[inp.name], "stated"
                elif inp.default is not None:
                    values[inp.name], origins[inp.name] = inp.default, "default"
            recs = stated.record_stated(dest, values, origins, params=params,
                                        role=args.role, variant=args.variant,
                                        workload=args.workload)
    except stated.StatedError as exc:
        raise ProjectionError(str(exc)) from None
    if not args.no_record:
        for rec in recs:
            results.append(dest, rec)
    if args.json:
        print(json.dumps({"records": recs}, indent=1))
        return 0
    for rec in recs:
        outs = ", ".join(f"{k} {_fmt(m['value'])}" for k, m in rec["metrics"].items())
        where = " ".join(f"{k}={v}" for k, v in rec["params"].items()) or "(no params)"
        print(f"{rec['role']} {where}: {outs}")
    action = "recorded" if not args.no_record else "computed (not recorded)"
    print(f"{model.name}: {len(recs)} record(s) {action} as behaviour at tier model "
          f"(estimated; profile {recs[0]['tools']['profile']})")
    return 0


def _spots(args: argparse.Namespace) -> int:
    if not args.spot:
        for s in landing.all_spots():
            ranged = len(s.ranged())
            print(f"{s.name} [{s.status}]: {s.title} ({len(s.coefficients)} coefficients, "
                  f"{ranged} ranged, {len(s.differences)} harness differences)")
        return 0
    spot = landing.get(args.spot)
    if args.markdown:
        print(landing.page_markdown(spot))
        return 0
    print(f"{spot.name} [{spot.status}]: {spot.title}")
    print(f"  {spot.what}")
    print(f"  scope: {spot.scope}; nearest harness: {spot.harness}; profile: {spot.profile}")
    print("coefficients:")
    for c in spot.coefficients.values():
        print(f"  {c.name} = {c.text()} [{c.status}]  {c.source}")
        if c.ranged:
            print(f"      range: {c.range}")
    print(landing.checklist_markdown(spot))
    return 0


def _compare(args: argparse.Namespace) -> int:
    if not args.metric or not args.measured:
        raise ProjectionError("compare needs --metric and --measured TIER")
    rows = results.load(_source(args.source))
    out = []
    for metric in args.metric:
        out += compare_tiers(rows, metric, args.measured, predicted_tier=args.predicted,
                             model=args.only_model)
    if args.json:
        print(json.dumps(out, indent=1))
        return 0
    if not out:
        print("(no design point has both a prediction and a measurement)")
        return 1
    print(results.table(out, ["metric", "unit", "params", "predicted", "measured", "ratio",
                              "gap", "predicted_id", "measured_id"]))
    return 0
