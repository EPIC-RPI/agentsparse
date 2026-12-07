"""``asp results ...``: query, validate and export a study's records."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentsparse import study as _study

from . import conventions, query, retracts
from .records import load as load_records
from .records import records_path, torn_message
from .validate import RecordError, problems

WHERE_HELP = ("every active record whose field K equals V: params.<name> (a bare name that "
              "is not a field below is a parameter: K=8), tools.<name> "
              "(tools.bitstream_build=opk3), metrics.<name>, source.commit (a prefix of 7 "
              "characters or more matches), source.dirty, or link, tier, unit, role, "
              "variant, workload, harness, study, ok, estimated (repeatable; all must hold; "
              "a key given twice, or one no record has, is refused)")


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "results",
        help="query, validate and export evidence records",
        description="Query, validate and export the records of a study (results/records.jsonl).",
    )
    sub = parser.add_subparsers(dest="results_command", metavar="<subcommand>")
    parser.set_defaults(func=lambda args: (parser.print_help(), 2)[1])

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--records",
            metavar="PATH",
            help="a records .jsonl file or study directory (default: this study)",
        )
        p.add_argument("--json", action="store_true", help="print JSON instead of a table")
        include(p)

    def include(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--include-retracted",
            action="store_true",
            help="also use retracted records and the retraction records (asp results retract)",
        )
        p.add_argument(
            "--include-superseded",
            action="store_true",
            help="also use records superseded by a later design revision (asp results "
            "supersede); they are left out by default and counted",
        )

    p = sub.add_parser("table", help="records as a markdown table")
    common(p)
    for field in ("link", "tier", "role", "variant", "unit", "workload"):
        p.add_argument(f"--{field}", action="append", help=f"keep records with this {field}")
    p.add_argument(
        "--where",
        action="append",
        metavar="K=V",
        default=[],
        help=WHERE_HELP + "; the parser of retract and supersede --where",
    )
    p.add_argument("--columns", help="comma-separated columns (fields, metrics, params, a.b)")
    p.add_argument("--group-by", action="append", default=[], metavar="PARAM",
                   help="one row per design point over the replicates of PARAM (seed): each "
                   "metric as its --agg over them, with their count n (repeatable)")
    p.add_argument("--agg", default="mean,min,max", metavar="A,B",
                   help="with --group-by: aggregates per metric, of mean, min, max "
                   "(default mean,min,max)")
    p.set_defaults(func=_table)

    p = sub.add_parser("vs-baseline", help="candidate / baseline at matching params and tier")
    common(p)
    p.add_argument("--metric", required=True)
    p.add_argument("--tier")
    p.add_argument("--columns")
    p.set_defaults(func=_vs_baseline)

    p = sub.add_parser("fidelity", help="ratio of one metric at a lower and a higher tier")
    common(p)
    p.add_argument("--metric", required=True)
    p.add_argument("--low", required=True, metavar="TIER")
    p.add_argument("--high", required=True, metavar="TIER")
    p.add_argument(
        "--across",
        action="append",
        default=[],
        metavar="DIR",
        help="also read this study's records (repeatable); private studies are "
        "skipped unless --allow-private",
    )
    p.add_argument("--allow-private", action="store_true")
    p.add_argument("--param", action="append", default=[], metavar="K=V",
                   help="keep only pairs whose params have K=V (repeatable), e.g. "
                   "memory=hbm_u280_banks2 for one simulated memory preset; the summary "
                   "is over the pairs kept")
    p.add_argument("--columns")
    p.set_defaults(func=_fidelity)

    p = sub.add_parser("validate", help="check every record against the schema and record "
                       "conventions (docs/contracts/results.md)")
    p.add_argument("--records", metavar="PATH")
    p.add_argument("--quiet-conventions", action="store_true",
                   help="count convention warnings without printing each")
    p.set_defaults(func=_validate)

    p = sub.add_parser(
        "export", help="write the active records, as stored, to FILE (refuses private "
        "records; scrubs host paths and other studies' names)",
        description="Write the active records of a study to FILE, one stored line each (not "
        "the read view: a csynth record stays at the tier it was written at). An export is "
        "NOT a copy of the records file: retracted and superseded records and the "
        "bookkeeping records are left out (--include-retracted keeps every line, "
        "--include-superseded the superseded records with their supersession records), and "
        "host paths and the names of other studies are scrubbed (results.md, Export). "
        "FILE is never the study's records file or a records file of any study; an "
        "existing FILE is replaced only with --overwrite.")
    p.add_argument("--records", metavar="PATH")
    p.add_argument("--out", required=True, metavar="FILE")
    p.add_argument("--overwrite", action="store_true",
                   help="replace FILE when it exists (never a records file)")
    include(p)
    p.add_argument(
        "--allow-private",
        action="store_true",
        help="export even records whose visibility is private, and keep host paths and "
        "other studies' names as they are",
    )
    p.set_defaults(func=_export)

    p = sub.add_parser(
        "retract",
        help="withdraw records by appending a retraction record for each (file stays "
        "append-only)",
        description="Retract records: append one retraction record per ID (ok false, "
        "artifacts retracts:<id>, note = the reason). Queries, exports and the dossier skip "
        "retracted records and the retractions unless --include-retracted. An ID is a full "
        "record id or its unique hex suffix; --where K=V adds every active record it "
        "selects (source.commit=8da58e8, tools.bitstream_build=opk3, ...), --dry-run "
        "lists them (making every check the real run makes). Retracting a retracted record does "
        "nothing; a retraction is final (no undo: re-run the measurement). A retraction is for a "
        "BROKEN run; a failed run that is a negative result stays on record (cite it in "
        "decisions.md): --where takes failed records (ok: false) only with "
        "--include-failed, and lists each record it retracted after its one write (--dry-run: "
        "what it would retract, writing nothing).",
    )
    p.add_argument("ids", nargs="*", metavar="ID", help="record id or unique hex suffix")
    p.add_argument("--where", action="append", default=[], metavar="K=V", help=WHERE_HELP)
    p.add_argument("--include-failed", action="store_true",
                   help="let --where retract failed records (ok: false) too: only when "
                   "every one of them is a broken run, not a negative result")
    p.add_argument("--reason", required=True, metavar="TEXT", help="why (kept as the note)")
    p.add_argument("--dry-run", action="store_true",
                   help="make every check the real run makes, list what it would retract "
                   "and append nothing (refused where the real run is refused)")
    p.add_argument("--records", metavar="PATH")
    p.add_argument("--json", action="store_true", help="print the outcome as JSON")
    p.set_defaults(func=_retract)

    p = sub.add_parser(
        "supersede",
        help="mark records as superseded by a later design revision (kept, not retracted)",
        description="Mark records measured on an earlier design revision as superseded: not "
        "wrong and not retracted, kept for comparison. One supersession record per ID (a "
        "retraction record naming the revision in tools.superseded_by). Tables, exports, "
        "pairing and the dossier leave superseded records out and say how many; "
        "--include-superseded shows them. A later `asp results retract` of the same record "
        "still retracts it.",
    )
    p.add_argument("ids", nargs="*", metavar="ID", help="record id or unique hex suffix")
    p.add_argument("--where", action="append", default=[], metavar="K=V", help=WHERE_HELP)
    p.add_argument("--by", required=True, metavar="REVISION",
                   help="the later design revision: a commit or tag of the study's "
                   "repository that descends from each record's commit (stored as the "
                   "commit it names)")
    p.add_argument("--reason", required=True, metavar="TEXT",
                   help="what changed and why the record is kept (the note)")
    p.add_argument("--force", action="store_true",
                   help="supersede even a failed record (a negative result: ok false, or "
                   "timing missed or a proof without a verdict under ok true) or with a "
                   "--by that is not a later commit of the record")
    p.add_argument("--dry-run", action="store_true",
                   help="make every check the real run makes, list what it would supersede "
                   "and append nothing (refused where the real run is refused)")
    p.add_argument("--records", metavar="PATH")
    p.add_argument("--json", action="store_true", help="print the outcome as JSON")
    p.set_defaults(func=_supersede)

    # import: injector result documents' record blocks (agentsparse.bridge.evidence)
    p = sub.add_parser(
        "import", help="append the record blocks of injector result documents",
        description="Append the record blocks of injector result documents (tmi eval) to "
        "this study's records. A directory imports every *.json under it that has a record "
        "block. Importing again appends nothing new. A document outside the study is copied "
        "to results/imported/ and cited there; the injector's commit and dirty flag "
        "(_run_meta) go in tools.injector_commit / tools.injector_dirty.")
    p.add_argument("files", nargs="+", metavar="FILE|DIR",
                   help="tmi eval result documents, or directories of them")
    p.add_argument("--pair-on", choices=("workload",), default=None,
                   help="record a baseline document without params once per candidate point "
                   "of the same link, tier and workload, with that point's params, so "
                   "vs-baseline pairs it (an accuracy baseline such as the dense model)")
    p.add_argument("--dry-run", action="store_true", help="show what would be appended")
    p.add_argument("--json", action="store_true", help="print the records as JSON")
    p.set_defaults(func=_import)

    p = sub.add_parser(
        "audit-pack",
        help="compact Page-1 record, boundary, module and adversarial checklist bundle",
        description="Emit a compact ground-truth bundle (Markdown or --json) for sceptical "
        "review: active Page-1/verdict records with raw metrics, commits and dirty/stale "
        "flags, unpaired and retracted summaries, module count and line counts, and an "
        "adversarial re-derivation checklist.",
    )
    p.add_argument("--records", metavar="PATH",
                   help="a study directory or records .jsonl file (default: this study)")
    p.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    p.add_argument("--out", metavar="FILE", help="write bundle to FILE instead of stdout "
                   "(never a records file; an existing FILE only with --overwrite)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing --out FILE")
    p.add_argument("--allow-private", action="store_true",
                   help="bundle a private study or private records (refused otherwise, as "
                   "by `asp results export`)")
    p.set_defaults(func=_audit_pack)

    p = sub.add_parser(
        "repair", help="move torn lines (not records) of a records file to a side file",
        description="A write cut short (a crash, a full disk) leaves a torn last line, and no "
        "reader loads a file with a line that is not a record. `repair` keeps a copy of the "
        "whole file (results/<name>.pre-repair-<time>.jsonl), moves every such line (not "
        "JSON, or JSON that is not a valid record), with its line number, to "
        "results/<name>.torn-<time>.txt, and appends a record naming both with their sha256 "
        "(migrates: artifacts; `validate` checks them); every other line stays as it is, "
        "the file rewritten in place under the lock. A torn line may have been a retraction "
        "or supersession: the record it withdrew reads as active again. Repair names every "
        "such record it can (REINSTATED) and refuses unless every torn line can be shown to "
        "be a measurement, or --accept-reinstated. The fragments are not records: re-run "
        "what they measured. --dry-run lists, writes nothing and exits as the real run.")
    p.add_argument("--records", metavar="PATH")
    p.add_argument("--reason", default="", metavar="TEXT", help="kept in the note")
    p.add_argument("--accept-reinstated", action="store_true",
                   help="repair even when a torn line may have been a retraction or "
                   "supersession (the record it withdrew then reads as active: retract it "
                   "again if it should stay withdrawn)")
    p.add_argument("--dry-run", action="store_true",
                   help="list the torn lines and what they may reinstate, write nothing")
    p.add_argument("--restore", action="store_true",
                   help="after an interrupted rewrite (repair or migration killed while "
                   "rewriting the file; every reader then refuses): put the copy the marker "
                   "names back over the file, after checking its size and sha256, and "
                   "remove the marker and the files the interrupted run made")
    p.set_defaults(func=_repair)


class _Usage(Exception):
    pass


def _source(arg: str | None) -> Path:
    """The records file ``--records`` names (refused when it does not exist: a mistyped
    path is not an empty study), else the study's own (which may not exist yet)."""
    if arg:
        path = records_path(arg)
        if not path.is_file():
            raise _Usage(f"--records {arg}: no records file at {path}")
        return path
    try:
        return records_path(_study.find_root())
    except _study.StudyError as exc:
        raise _Usage(f"{exc}; run inside a study, use -C DIR or --records PATH") from exc


def _enum_check(field: str, values: Any) -> None:
    """Refuse a ``--tier`` / ``--link`` value the schema does not know (a typo)."""
    from .validate import enum

    allowed = enum(field)
    for v in [values] if isinstance(values, str) else (values or []):
        if v not in allowed:
            raise _Usage(f"--{field} {v!r} is not a {field} of the records contract (one of "
                         f"{', '.join(allowed)})")


def _conditions(every: list[dict[str, Any]], conds: list[str], path: Path) -> None:
    """Refuse ``--where`` conditions that cannot be parsed or name a field no record of
    the file has (``retracts.parse_where``, ``unknown_keys``)."""
    try:
        missing = retracts.unknown_keys(every, conds)
    except ValueError as exc:
        raise _Usage(str(exc)) from exc
    if missing:
        raise _Usage(f"--where {', '.join(missing)}: no record of {path} has this field "
                     "(a typo?)")


def _visibility(path: Path, rows: list[dict[str, Any]]) -> str:
    """The study's visibility if a study.toml encloses ``path``, else private when any
    record says so."""
    try:
        return _study.load(_study.find_root(path.parent)).visibility
    except _study.StudyError:
        return "private" if any(r.get("visibility") == "private" for r in rows) else "open"


def _emit(args: argparse.Namespace, rows: list[dict[str, Any]], extra: Any = None) -> None:
    if args.json:
        print(json.dumps(rows if extra is None else {"rows": rows, **extra}, indent=1))
        return
    cols = args.columns.split(",") if getattr(args, "columns", None) else None
    print(query.table(rows, cols) if rows else "(no matching records)")
    if extra:
        print("\n" + " ".join(f"{k}={query.cell(v)}" for k, v in extra.items()))


Handler = Callable[[argparse.Namespace], int]


def _guard(func: Handler) -> Handler:
    def run(args: argparse.Namespace) -> int:
        try:
            return func(args)
        except _Usage as exc:
            print(f"asp results: {exc}", file=sys.stderr)
            return 2
        except (RecordError, _study.StudyError, ValueError) as exc:
            print(f"asp results: {exc}", file=sys.stderr)
            return 1

    return run


@_guard
def _table(args: argparse.Namespace) -> int:
    path = _source(args.records)
    every = load_records(path)
    fields = {f: getattr(args, f) for f in ("link", "tier", "role", "variant", "unit", "workload")}
    _enum_check("link", args.link)
    _enum_check("tier", args.tier)
    _conditions(every, args.where, path)  # one parser: retract's and supersede's
    rows = retracts.where(query.select(every, **fields, include_retracted=args.include_retracted,
                                       include_superseded=args.include_superseded), args.where)
    old = 0 if args.include_superseded or args.include_retracted else len(retracts.where(
        query.select(every, **fields, include_superseded=True), args.where)) - len(rows)
    if args.group_by:
        from . import table_groups as grouped

        by = [k for arg in args.group_by for k in arg.split(",") if k]
        agg = [a for a in args.agg.split(",") if a]
        groups = grouped.group(rows, by, agg)
        if args.json:
            print(json.dumps(groups, indent=1))
            return 0
        if not groups:
            print("(no matching records)")
            return 1
        else:
            wanted = args.columns.split(",") if args.columns else None
            cols = grouped.columns(groups, by, agg, wanted)
            lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            lines += ["| " + " | ".join(query.cell(grouped.lookup(g, c)) for c in cols) + " |"
                      for g in groups]
            print("\n".join(lines))
    else:
        _emit(args, rows)
    if old and not args.json:
        print(_superseded_note(old))
    return 0 if rows else 1  # nothing matched: exit 1, so a check cannot pass on a typo


def _superseded_note(n: int) -> str:
    return (f"({n} record(s) superseded by a later design revision left out; "
            "--include-superseded shows them)")


#: rows whose baselines differ that ``vs-baseline`` lists one by one before it counts
AMBIGUOUS_SHOWN = 20


@_guard
def _vs_baseline(args: argparse.Namespace) -> int:
    path = _source(args.records)
    every = load_records(path)
    if args.tier is not None:
        _enum_check("tier", args.tier)
    if not any(query.value(r, args.metric) is not None for r in every):
        raise _Usage(f"--metric {args.metric}: no record of {path} has this metric (a typo?)")
    checkers: list[Any] = []
    try:
        rev = _revisions(path, every, checkers)  # the design revision, as fidelity pairs
        rows = query.vs_baseline(every, args.metric, tier=args.tier,
                                 include_retracted=args.include_retracted,
                                 include_superseded=args.include_superseded,
                                 revision=rev)
    finally:
        for c in checkers:
            c.close()
    if not args.json and not args.columns:
        args.columns = ("unit,variant,tier,params,workload,candidate,baseline,ratio,"
                        "baseline_unit,baseline_variant,baseline_id,baseline_n,baseline_rule")
        if any(r["unpaired"] for r in rows):
            args.columns += ",unpaired"  # why a row has no baseline
        if any(r.get("dsp_differs") for r in rows):
            args.columns += ",dsp_differs"  # a fabric ratio across unlike DSP mappings
        if any(r["tools_differ"] for r in rows):
            args.columns += ",tools_differ"  # candidate and baseline ran other tools
        if any(r["cross_revision"] for r in rows):
            args.columns += ",cross_revision"  # the baseline ran on another revision
    _emit(args, rows)
    # several baselines at one point that differ (variant, tool versions): say which was
    # taken and list the others, never pick one silently
    stream = sys.stderr if args.json else sys.stdout
    ambiguous = [r for r in rows if r["baselines_differ"]]
    for r in ambiguous[:AMBIGUOUS_SHOWN]:
        print(f"AMBIGUOUS: candidate {r['candidate_id']} at {query.cell(r['params'])}: "
              f"{r['baseline_n']} baselines at its point differ "
              f"({r['baselines_differ']}); {r['baseline_id']} is shown (rule: "
              f"{r['baseline_rule']}); "
              "the others: " + ", ".join(b for b in r["baseline_ids"]
                                         if b != r["baseline_id"]), file=stream)
    if len(ambiguous) > AMBIGUOUS_SHOWN:
        print(f"AMBIGUOUS: {len(ambiguous) - AMBIGUOUS_SHOWN} more row(s) of {len(rows)} whose "
              "baselines differ (--json: baselines_differ, baseline_ids)", file=stream)
    _left_out(args, every, lambda r: query.value(r, args.metric) is not None
              and (args.tier is None or r.get("tier") == args.tier))
    return 0 if rows else 1


def _left_out(args: argparse.Namespace, every: list[dict[str, Any]],
              relevant: Callable[[dict[str, Any]], bool]) -> None:
    """Say how many superseded records the query left out (stdout after a table; stderr
    with --json, whose shape stays a list)."""
    if args.include_superseded or args.include_retracted:
        return
    by_id = {r["id"]: r for r in every}
    n = sum(1 for rid in retracts.superseded(every)
            if rid in by_id and relevant(by_id[rid]))
    if n:
        print(_superseded_note(n), file=sys.stderr if args.json else sys.stdout)


def _revisions(path: Path, every: list[dict[str, Any]], checkers: list[Any]
               ) -> Callable[[dict[str, Any]], str] | None:
    """Which design revision each record of the records file ``path`` measured
    (``dossier.staleness.revisions``), when the file is ``results/records.jsonl`` of a
    study that is the root of a git repository; else ``None`` (records pair as before)."""
    from agentsparse.dossier import staleness
    from agentsparse.hwtools import launch

    root = path.resolve().parent.parent
    if path.name != "records.jsonl" or path.parent.name != "results" or \
            not (root / "study.toml").is_file():
        return None
    top = launch.git(["-C", str(root), "rev-parse", "--show-toplevel"], timeout=30)
    if not top.ran or top.returncode != 0 or \
            Path((top.stdout or "").strip()).resolve() != root:
        return None
    sup = {rid: str((by[-1].get("tools") or {}).get(retracts.SUPERSEDED_BY, "?"))
           for rid, by in retracts.superseded(every).items()}
    check = staleness.Checker(root, every, set(retracts.withdrawn(every)), sup)
    checkers.append(check)
    return staleness.revisions(check)


@_guard
def _fidelity(args: argparse.Namespace) -> int:
    paths: list[Path] = []
    if args.records or not args.across:
        paths.append(_source(args.records))
    else:  # with --across, the current study takes part only when there is one
        with contextlib.suppress(_study.StudyError):
            paths.append(records_path(_study.find_root()))
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    revs: dict[str, Callable[[dict[str, Any]], str]] = {}  # record id -> its revision
    first: list[dict[str, Any]] | None = None
    checkers: list[Any] = []
    for i, path in enumerate([*paths, *(records_path(d) for d in args.across)]):
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        # retractions apply within their own study's file, before the files are merged
        every = load_records(path)
        if i == 0:
            first = every  # the current study's records, for the superseded note below
        found = retracts.active(every, include_retracted=args.include_retracted,
                                include_superseded=args.include_superseded)
        rev = _revisions(path, every, checkers)
        if rev is not None:
            revs.update((r["id"], rev) for r in found)
        across = i >= len(paths)
        if across and not args.allow_private:
            if _visibility(path, found) == "private":
                print(f"skipped private study at {path}", file=sys.stderr)
                continue
            found = [r for r in found if r["visibility"] == "open"]
        rows.extend(found)
    left: list[dict[str, Any]] = []  # points at both tiers whose records are two revisions
    try:
        pairs = query.fidelity(rows, args.metric, args.low, args.high,
                               revision=(lambda r: revs[r["id"]](r) if r["id"] in revs
                                         else None) if revs else None, apart=left)
    finally:
        for c in checkers:
            c.close()
    apart = len(left)
    for item in args.param:
        key, sep, want = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--param {item!r}: expected K=V")
        pairs = [p for p in pairs if key in p["params"]
                 and query.matches(p["params"][key], want)]
    for tier in (args.low, args.high):
        _enum_check("tier", tier)
    if not args.json and not args.columns:
        args.columns = "study,unit,variant,params,workload,low_value,high_value,ratio"
    _emit(args, pairs, query.fidelity_summary(pairs))
    if apart:
        print(f"({apart} design point(s) measured at both tiers not paired: their two "
              "records measured different revisions of the design)",
              file=sys.stderr if args.json else sys.stdout)
    if paths:
        _left_out(args, first if first is not None else load_records(paths[0]),
                  lambda r: query.value(r, args.metric) is not None
                  and r.get("tier") in (args.low, args.high))
    return 0 if pairs else 1


@_guard
def _validate(args: argparse.Namespace) -> int:
    path = _source(args.records)
    from .records import interrupted

    stop = interrupted(path)
    if stop:  # the file may be empty or short: it is not judged
        print(f"{path}: {stop}")
        return 1
    if not path.is_file():
        print(f"{path}: no records")
        return 0
    try:
        visibility = _study.load(_study.find_root(path.parent)).visibility
    except _study.StudyError:
        visibility = None
    bad = total = warned = 0
    ids: dict[str, int] = {}
    targets: list[tuple[int, str]] = []
    migrated: list[tuple[int, str, str]] = []
    for n, text in enumerate(path.read_text().splitlines(), 1):
        if not text.strip():
            continue
        total += 1
        try:
            rec = json.loads(text)
        except json.JSONDecodeError as exc:
            bad += 1
            print(f"{path}:{n}: {torn_message(exc.msg)}")
            continue
        found = problems(rec)
        rec_vis = rec.get("visibility") if isinstance(rec, dict) else None
        if visibility and rec_vis and rec_vis != visibility:
            found.append(f"visibility {rec_vis!r} differs from study.toml ({visibility!r})")
        if not found and rec["id"] in ids:
            found.append(f"id {rec['id']} is also the record of line {ids[rec['id']]}: a "
                         "record is appended once (readers take one of them; a retraction "
                         "of it applies to both)")
        misread: list[str] = []
        if not found:
            ids.setdefault(rec["id"], n)
            targets += [(n, t) for t in retracts.retracted_by(rec)]
            migrated += [(n, f, h) for f, h in retracts.migrated_from(rec)]
            kinds = conventions.kind_problems(rec)
            misread = [t for m, t in kinds if m]
            # conventions (results.md): reported across the file as warnings
            notes = conventions.problems(rec) + [t for m, t in kinds if not m]
            if notes:
                warned += 1
                if not args.quiet_conventions:
                    print(f"{path}:{n}: warning: " + "; ".join(notes))
        if found or misread:
            bad += 1
            print(f"{path}:{n}: " + "; ".join(found + [
                f"{t}: every reader takes it as passed (results.md, Retractions: re-run, "
                "or retract it as a broken run)" for t in misread]))
    for n, t in targets:  # a retraction must name a record of the same file
        if t not in ids:
            bad += 1
            print(f"{path}:{n}: retracts {t!r}, which is not a record of this file")
    for n, name, digest in migrated:  # the preserved original, beside the file, unchanged
        original = path.parent / name
        if not original.is_file():  # not shipped, or a copy elsewhere: an explanation
            # (2026-11-28: the package's records no longer ship their pre-migration files;
            # a missing one is said, not counted as a warning)
            print(f"{path}:{n}: note: migrates {name!r}: the file as it was before the v1 "
                  "migration is not beside this one (not shipped, or kept elsewhere), so the "
                  "sha256 the migration recorded is not checked here")
        elif hashlib.sha256(original.read_bytes()).hexdigest() != digest:
            bad += 1
            print(f"{path}:{n}: migrates {name!r}: the preserved original's sha256 differs "
                  "from the one recorded")
    print(f"{total - bad}/{total} records valid in {path}"
          + (f"; {warned} with convention warnings (results.md)" if warned else ""))
    if not bad:  # the framework commits the active records ran on (study.md, "Framework")
        from agentsparse.flow import framework

        spread = framework.spread_text(framework.spread(retracts.active(load_records(path))))
        if spread:
            print(f"note: the active records {spread}")
    return 1 if bad else 0


#: what an ``--out`` file may never be: a study's records file or a preserved original
_RECORDS_NAMES = ("records.jsonl",)
_PRESERVED = (".pre-v1.jsonl",)


def _is_stream(out: Path) -> bool:
    """``--out -``, or a character device such as ``/dev/stdout``: written directly."""
    if str(out) == "-":
        return True
    try:
        import stat

        return stat.S_ISCHR(out.stat().st_mode) or stat.S_ISFIFO(out.stat().st_mode)
    except OSError:
        return False


def _out_file(out: Path, source: Path | None, overwrite: bool) -> None:
    """Refuse an ``--out`` that is a records file (the study's own, any study's
    ``results/*.jsonl``, the file ``--records`` named, a preserved original), even with
    ``--overwrite``, judged on the path as given and as resolved (through links); refuse a
    directory; refuse an existing file without ``--overwrite``. ``-`` and a device
    (``/dev/stdout``) are written directly."""
    if _is_stream(out):
        return
    for p in dict.fromkeys((out, out.resolve())):
        if (source is not None and p.resolve() == source.resolve()) or \
                p.name in _RECORDS_NAMES or p.name.endswith(_PRESERVED) or (
                    p.suffix == ".jsonl" and p.parent.name == "results"
                    and (p.parent.parent / "study.toml").is_file()):
            raise _Usage(f"--out {out}: that is a records file; an export or a pack never "
                         "replaces one (the retractions in it would be lost). Name another "
                         "file")
    if out.is_dir():
        raise _Usage(f"--out {out} is a directory; name a file")
    if out.exists() and not overwrite:
        raise _Usage(f"--out {out} exists; --overwrite to replace it")


def _write_out(out: Path, data: str) -> None:
    """``data`` to ``out`` through a file beside it renamed over it (never half-written);
    ``-`` or a device directly."""
    if _is_stream(out):
        if str(out) == "-":
            sys.stdout.write(data)
            sys.stdout.flush()
        else:
            with out.open("w") as fh:
                fh.write(data)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(data)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def _stored(path: Path) -> dict[str, str]:
    """Record id -> its stored line (as written, not the read view of ``records.load``)."""
    out: dict[str, str] = {}
    for text in path.read_text().splitlines() if path.is_file() else []:
        if text.strip():
            out.setdefault(str(json.loads(text).get("id")), text)
    return out


@_guard
def _export(args: argparse.Namespace) -> int:
    path = _source(args.records)
    out = Path(args.out)
    _out_file(out, path, args.overwrite)
    every = load_records(path)
    rows = retracts.active(every, include_retracted=args.include_retracted,
                           include_superseded=args.include_superseded)
    private = [r["id"] for r in rows if r["visibility"] == "private"]
    if not args.allow_private and (private or _visibility(path, rows) == "private"):
        print(
            f"asp results: refusing to export {len(private) or len(rows)} private record(s)"
            f" from {path}; pass --allow-private if that is intended",
            file=sys.stderr,
        )
        return 1
    marks = 0
    if args.include_superseded and not args.include_retracted:
        # their supersession records too, so the exported file reads them as superseded
        sup = retracts.superseded(every)
        keep = {r["id"] for r in rows} | {x["id"] for rid, by in sup.items() for x in by}
        marks = len(keep) - len(rows)
        rows = [r for r in every if r["id"] in keep]
    stored = _stored(path)
    texts = [stored[r["id"]] for r in rows]
    changed = 0
    if not args.allow_private:
        from .scrub import scrubber

        root = None
        with contextlib.suppress(_study.StudyError):
            root = _study.find_root(path.parent)
        own = [r.get("study") for r in every[:1]] + ([root.name] if root else [])
        clean = scrubber([json.loads(t) for t in texts], root, own)
        for i, t in enumerate(texts):
            rec = json.loads(t)
            new = clean(rec)
            if new != rec:
                texts[i] = json.dumps(new, separators=(",", ":"), allow_nan=False)
                changed += 1
    _write_out(out, "".join(t + "\n" for t in texts))
    left = len(every) - len(rows)
    old = 0 if args.include_retracted or args.include_superseded else len(retracts.superseded(
        every))
    skipped = "" if not left else (
        f" ({left} retracted or retraction record(s) left out)" if not old else
        f" ({left} retracted, superseded or retraction record(s) left out, {old} of them "
        "superseded by a later design revision: --include-superseded)")
    print(f"exported {len(rows)} record(s) to {out}{skipped}"
          + (f", {marks} of them the supersession records of the superseded ones" if marks
             else "")
          + ". Not a copy of the records file: the lines as stored, of the records chosen"
          + ("" if args.allow_private else
             f"; {changed} with host paths or other studies' names scrubbed "
             "(--allow-private keeps them)"), file=sys.stderr if _is_stream(out) else sys.stdout)
    return 0


def _line(r: dict[str, Any], rid: str) -> str:
    """One record as a listing of ``--dry-run`` or a bulk retraction shows it."""
    why = query.failure(r) if r.get("ok") is not False else None
    failed = ("  FAILED (ok: false)" if r.get("ok") is False else
              f"  FAILED ({'' if why.startswith('formal') else 'timing missed: '}{why}; "
              "stamped ok: true)" if why else "")
    return (f"{r.get('id', rid)} {r.get('link', '?')}/{r.get('tier', '?')} "
            f"{r.get('role', '')} {r.get('workload', '')} "
            f"(commit {(r.get('source') or {}).get('commit')}){failed}")


def _selected(every: list[dict[str, Any]], args: argparse.Namespace, verb: str) -> list[str]:
    """The ids ``args`` name (``ids`` and every active record ``--where`` selects).
    ``retract --where`` refuses failed records (``query.passed``: ok false, or timing
    missed or a proof without a verdict under ok true) without ``--include-failed``; a
    dry run is refused alike (it makes every check the real run makes)."""
    ids = list(args.ids)
    if args.where:
        try:
            hits = retracts.where(retracts.active(every), args.where)
        except ValueError as exc:
            raise _Usage(str(exc)) from exc
        if not hits:
            raise _Usage(f"--where {' '.join(args.where)}: no active record matches")
        named = set(ids)
        ids += [r["id"] for r in hits if r["id"] not in named]
        # a retraction withdraws a broken run; a failed run is usually a negative result,
        # which stays on record (study rules): not withdrawn in bulk without saying so
        failed = [r for r in hits if not query.passed(r) and r["id"] not in named]
        if verb == "retract" and failed and not getattr(args, "include_failed", False):
            raise _Usage(
                f"--where {' '.join(args.where)} selects {len(failed)} failed record(s) "
                "(ok: false), or failed as every reader reads them (timing missed, a proof "
                f"without a verdict): {', '.join(r['id'] for r in failed)}. A "
                "failed run that is a negative result stays on record (cite it in "
                "decisions.md); a retraction is for a broken run. Retract them in bulk only "
                "if every one is a broken run: --include-failed (or name them one by one); "
                "nothing appended")
    if not ids:
        raise _Usage("name the records: IDs, --where K=V, or both")
    return ids


def _report(args: argparse.Namespace, path: Path, every: list[dict[str, Any]],
            done: list[dict[str, Any]], verb: str, past: str, kind: str) -> int:
    """What a retraction or supersession did, or (``--dry-run``) would do: one line per
    record, from the same plan."""
    if args.json:
        print(json.dumps(done, indent=1))
        return 0
    rows = {r["id"]: r for r in every} if (args.where or args.dry_run) else {}
    for d in done:
        if d["status"] == "retracted":
            what = _line(rows[d["id"]], d["id"]) if d["id"] in rows else d["id"]
            by = (f" by {args.by}" + (f" (commit {d['record']['tools']['superseded_by']})"
                                     if d["record"]["tools"]["superseded_by"] != args.by
                                     else "")) if verb == "supersede" else ""
            print(f"would {verb} {what}{by}" if args.dry_run else
                  f"{past} {what}{by} ({kind} {d['record']['id']})")
        else:
            print(f"already {'retracted' if verb == 'retract' else 'retracted or superseded'} "
                  f"{d['id']} (by {', '.join(d['by']) or 'this call'})")
    n = sum(d["status"] == "retracted" for d in done)
    print(f"{len(done)} record(s); nothing appended (--dry-run; the real run would append "
          f"{n} {kind} record(s))" if args.dry_run else
          f"appended {n} {kind} record(s) to {path}")
    return 0


@_guard
def _retract(args: argparse.Namespace) -> int:
    path = _source(args.records)
    every = load_records(path)  # once: a study's file can hold tens of thousands of lines
    ids = _selected(every, args, "retract")
    done = retracts.retract(path, ids, args.reason, dry_run=args.dry_run, rows=every)
    return _report(args, path, every, done, "retract", "retracted", "retraction")


@_guard
def _supersede(args: argparse.Namespace) -> int:
    path = _source(args.records)
    every = load_records(path)
    ids = _selected(every, args, "supersede")
    done = retracts.supersede(path, ids, args.by, args.reason, force=args.force,
                              dry_run=args.dry_run, rows=every)
    return _report(args, path, every, done, "supersede", "superseded", "supersession")


_RETRACTS_ID = re.compile(rb"retracts:([0-9]{8}T[0-9]{6}-[0-9a-f]{4,})")


def _a_measurement(fragment: bytes) -> bool:
    """Whether a torn line can be shown to have been a measurement, not a retraction,
    supersession or migration record: those have no metrics (``"metrics":{}``), so a
    fragment that reached a metric was a measurement."""
    return b'"metrics":{"' in fragment and not any(
        t in fragment for t in (b"retracts:", b"migrates:", b"superseded_by"))


@_guard
def _repair(args: argparse.Namespace) -> int:
    """``asp results repair``: the torn lines of a records file to a side file (results.md,
    "Torn lines"), every other line kept as it is, a record naming the side file. A torn
    line may have been a retraction or supersession: the records it withdrew read as active
    again, which is said, and refused without ``--accept-reinstated`` unless every torn
    line can be shown to have been a measurement."""
    from datetime import datetime

    from .records import interrupted, locked, record, restore, rewrite, writable
    from .validate import problems as schema_problems

    path = _source(args.records)
    if args.restore:  # an interrupted rewrite: the copy back, checked (results.md)
        print(restore(path))
        return 0
    stop = interrupted(path)
    if stop:
        raise RecordError([stop], str(path))
    if not path.is_file():
        raise _Usage(f"{path}: no records file")
    why = writable(path) or writable(path.parent / ".repair")  # the copy and the side file
    if why:
        raise RecordError([why], str(path))
    with locked(path) as fd:
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()  # the newline that ends the last line
        torn: list[tuple[int, bytes]] = []
        parsed: list[dict[str, Any]] = []  # every line that is JSON (the lenient reading)
        kept: list[dict[str, Any]] = []
        for n, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                parsed.append(row)
            if not isinstance(row, dict) or schema_problems(row):  # JSON, but not a record
                torn.append((n, line))
            else:
                kept.append(row)
        if not torn:
            print(f"{path}: no torn line; nothing to repair")
            return 0
        for n, line in torn:
            print(f"{path}:{n}: torn ({len(line)} bytes): {line[:120]!r}")
        before = {r.get("id") for r in retracts.active(parsed)}
        after = {r["id"] for r in retracts.active(kept)}
        named = sorted({m.decode() for _, line in torn for m in _RETRACTS_ID.findall(line)})
        back = sorted((after - before) | (set(named) & after))
        unknown = [n for n, line in torn if not _a_measurement(line)]
        if back:
            print(f"WARNING: REINSTATED: {len(back)} record(s) read as active after repair "
                  f"because a line that withdrew them is torn: {', '.join(back)}")
        if unknown:
            print(f"WARNING: torn line(s) {', '.join(map(str, unknown))} cannot be shown to "
                  "be measurements: each may have been a retraction or supersession, and the "
                  "record it withdrew (not named in the fragment) reads as active again. "
                  "Nothing is written until you repair; read the fragments above (the "
                  "repair keeps a copy of the whole file first) before trusting the file")
        refused = bool(unknown) and not args.accept_reinstated
        if refused:
            print("refused: --accept-reinstated to repair anyway (then retract again what "
                  "should stay withdrawn); nothing written")
            return 1
        if args.dry_run:
            print(f"{len(torn)} torn line(s); nothing written (--dry-run)")
            return 0
        now = datetime.now().astimezone()
        stamp = f"{now:%Y%m%dT%H%M%S}"
        copy = path.with_name(f"{path.stem}.pre-repair-{stamp}.jsonl")
        side = path.with_name(f"{path.stem}.torn-{stamp}.txt")
        for target, data in ((copy, raw), (side, None)):
            if data is None:
                head = {"moved_from": path.name, "file_sha256": hashlib.sha256(raw).hexdigest(),
                        "moved_at": now.isoformat(timespec="seconds"),
                        "lines": [n for n, _ in torn], "reason": args.reason or "torn lines",
                        "reinstated": back, "unknown_kind": unknown}
                data = (json.dumps(head) + "\n").encode() + b"".join(
                    f"--- line {n} ({len(b)} bytes) ---\n".encode() + b + b"\n" for n, b in torn)
            out = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                os.write(out, data)
                os.fsync(out)
            finally:
                os.close(out)
        body = side.read_bytes()
        gone = {n for n, _ in torn}
        first = next((r for r in kept if "study" in r), {})
        note = (f"asp results repair: {len(torn)} torn line(s) (line(s) "
                f"{', '.join(str(n) for n in sorted(gone))}) moved to {side.name}; the whole "
                f"file before it is {copy.name}; not records: re-run what they measured"
                + (f"; REINSTATED (a torn line withdrew them): {', '.join(back)}" if back
                   else "")
                + (f"; line(s) {', '.join(map(str, unknown))} of unknown kind (each may have "
                   "withdrawn a record now active again), accepted with --accept-reinstated"
                   if unknown else "")
                + (f"; {args.reason}" if args.reason else ""))
        rec = record(path.parent, link="function", tier="model", metrics={}, ok=True,
                     estimated=True, tools={"repair": "torn"}, note=note,
                     artifacts=[f"{retracts.MIGRATES}{side.name}:"
                                f"{hashlib.sha256(body).hexdigest()}",
                                f"{retracts.MIGRATES}{copy.name}:"
                                f"{hashlib.sha256(raw).hexdigest()}"],
                     **({} if _study_of(path) else {
                         "study": first.get("study", "records"),
                         "visibility": first.get("visibility", "open"),
                         "unit": first.get("unit", "records"),
                         "harness": first.get("harness", "none")}))
        data = b"".join(x + b"\n" for i, x in enumerate(lines, 1) if i not in gone) + (
            json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n").encode()
        again = " ".join(["asp results repair"]
                         + ([f"--records {args.records}"] if args.records else [])
                         + (["--accept-reinstated"] if args.accept_reinstated else []))
        rewrite(fd, data, copy, path, made=(copy, side), command=again)  # behind a marker
    print(f"moved {len(torn)} torn line(s) to {side} (the whole file before: {copy}) and "
          f"appended record {rec['id']} naming them; {path} holds every other line as it was")
    return 0


def _study_of(path: Path) -> bool:
    try:
        _study.find_root(path.parent)
    except _study.StudyError:
        return False
    return True


@_guard
def _import(args: argparse.Namespace) -> int:
    from agentsparse.bridge.evidence import import_documents

    try:
        root = _study.find_root()
    except _study.StudyError as exc:
        raise _Usage(f"{exc}; records are imported into a study (run inside it or use -C)") from exc
    done = import_documents(root, args.files, dry_run=args.dry_run, pair_on=args.pair_on)
    if args.json:
        print(json.dumps(done, indent=1))
    else:
        skipped = [d for d in done if d["status"] == "skipped"]
        for d in done:
            if d["status"] == "skipped":
                continue
            rec = d.get("record") or {}
            m = rec.get("metrics", {})
            head = ", ".join(f"{k}={query.cell(m[k]['value'])}" for k in (
                "ppl", "accuracy", "density", "vectors", "mismatches", "cycles_per_frame",
                "bytes_read_per_frame") if k in m)
            kind = "" if rec.get("tier") in (None, "eval") else (
                f"{rec.get('link')}/{rec.get('tier')} {rec.get('role')} ")
            what = d.get("error") or f"{d['path']}: {kind}{rec.get('variant', '-')} {head}"
            if d.get("warning"):
                what += f"; WARNING: {d['warning']}"
            if d.get("matches"):
                ids = ", ".join(d["matches"])
                what += (f"; already recorded as {ids} (same variant, workload, params, "
                         "metric values and document); to replace it, `asp results retract "
                         f"{d['matches'][0]} --reason ...` and import again")
            print(f"{d['status']:<9} {what}")
        n = sum(d["status"] == "imported" for d in done)
        dup = sum(d["status"] == "duplicate" for d in done)
        verb = "would append" if args.dry_run else "appended"
        print(f"{verb} {n} record(s) to {records_path(root)}"
              + (f"; {dup} already recorded" if dup else "")
              + (f"; {len(skipped)} file(s) without a record block skipped (first: "
                 f"{skipped[0]['path']})" if skipped else ""))
    return 1 if any(d["status"] == "refused" for d in done) else 0


AUDIT_CHECKLIST: tuple[str, ...] = (
    "Re-derive every Page-1 ratio (`candidate ÷ baseline` or `%` change) from the raw "
    "`metrics` values above; confirm matching `workload`, `clk_mhz`, `memory` preset, and "
    "tool versions (or verify `≠` unlike-baseline marks).",
    "Confirm no retracted, `ok: false` (unless cited negative `✗`), dirty (`source.dirty`), "
    "or stale record backs a headline claim unflagged.",
    "Check closed cost & byte-traffic boundaries: verify upstream/external SRAM buffers, "
    "multi-pass reads, host scaling/softmax, setup/re-layout writes, and slice width "
    "(`N_OUT`, `G`) vs full-layer geometry are stated.",
    "Compare synthesised `ff` / `seq_cells` and `bram_tiles` against analytical state bits "
    "(flag >2× flop-RAM blowups where `asp_ram_sdp` / `asp_fifo` should be used).",
    "Check verification coverage: distinguish full `words_checked` from sampled "
    "`frames_checked`, verify mid-activity `rst_n` recovery, and check `asp mutate` "
    "survivors.",
    "Cross-check every number and comparison in `verdict.md` against the record IDs above "
    "and `audit.md` section 9 (`What was not done`).",
)


def _fmt_golden(g: Any, structural: bool) -> str:
    if isinstance(g, dict) and "file" in g and "function" in g:
        return f"{g['file']}::{g['function']}"
    if g:
        return str(g)
    return "none (structural)" if structural else ""


def _boundary_summary(b: Any) -> dict[str, Any] | None:
    """The contract's optional "Boundary and state" section with its state questions
    (record ids as their short form), or None when the contract has no such section."""
    if b.boundary is None:
        return None
    out = b.boundary.to_dict()
    chk = b.state_check
    out["state_questions"] = [re.sub(r"\{rec:[^}]*?([0-9a-f]{6})\}", r"\1", pt.question)
                              for pt in (chk.questions if chk else [])]
    out["state_problems"] = list(chk.problems) if chk else []
    return out


def _hardware_summary(st: _study.Study) -> dict[str, Any]:
    from agentsparse import lint
    from agentsparse.lint import sv as lint_sv

    mods: list[dict[str, Any]] = []
    notes: list[str] = []
    if st.flavor == "rtl":
        rtl_dir = st.root / "hw" / "rtl"
        paths = (sorted(p for p in rtl_dir.rglob("*.sv")
                        if "gen" not in p.relative_to(rtl_dir).parts[:-1])
                 if rtl_dir.is_dir() else [])
        ctx = lint_sv.Ctx(notes=notes)
        for p in paths:
            rel = p.resolve().relative_to(st.root.resolve()).as_posix()
            f = lint_sv.load(p, rel, [rtl_dir / "gen"])
            lint_sv.check_cohesion(f, ctx)
            if f.modules:
                m = f.modules[0]
                loc = len([ln for ln in f.lexed.code_lines if m.line <= ln <= m.end_line])
                is_struct = bool(f.header.structural() or lint_sv.is_structural(m))
                mods.append({
                    "module": m.name,
                    "file": rel,
                    "loc": loc,
                    "structural": is_struct,
                    "golden": _fmt_golden(f.header.golden(), is_struct),
                })
    else:
        for name, h in sorted(lint.headers(st).items()):
            fpath = st.root / str(h.get("file", ""))
            loc = len([ln for ln in fpath.read_text(errors="replace").splitlines()
                       if ln.strip() and not ln.strip().startswith("//")]) if fpath.is_file() else 0
            is_struct = bool(h.get("structural"))
            mods.append({
                "module": name,
                "file": h.get("file", ""),
                "loc": loc,
                "structural": is_struct,
                "golden": _fmt_golden(h.get("golden"), is_struct),
            })
    return {
        "module_count": len(mods),
        "total_loc": sum(m["loc"] for m in mods),
        "modules": mods,
        "cohesion_notes": notes,
    }


def _unpaired_candidates(active_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    ok_rows = [r for r in active_rows if query.passed(r) and query.kind_of(r) == "measurement"]
    for r in ok_rows:
        if r.get("role") != "candidate" or r.get("link") not in ("cost", "behaviour",
                                                                 "accuracy"):
            continue
        metrics = [m for m, v in (r.get("metrics") or {}).items()
                   if isinstance(v, dict) and isinstance(v.get("value"), int | float)
                   and not isinstance(v.get("value"), bool)]
        if not metrics:
            continue
        paired_any = False
        for m in metrics:
            # a baseline that missed timing at the point pairs as a negative result
            for pr in query.vs_baseline(active_rows, m, tier=r["tier"]):
                if pr["candidate_id"] == r["id"] and (pr["baseline_id"]
                                                      or pr["baseline_missed"]):
                    paired_any = True
                    break
            if paired_any:
                break
        if not paired_any:
            out.append({
                "id": r["id"],
                "unit": r["unit"],
                "link": r["link"],
                "tier": r["tier"],
                "workload": r.get("workload", ""),
                "params": r.get("params", {}),
            })
    return out


def _build_audit_pack(path: Path) -> dict[str, Any]:
    from agentsparse.dossier.evidence import is_dirty

    every = load_records(path) if path.is_file() else []
    active_rows = retracts.active(every)
    retracted_map = retracts.withdrawn(every)  # retractions proper (superseded: below)
    superseded_map = retracts.superseded(every)
    st: _study.Study | None = None
    with contextlib.suppress(_study.StudyError):
        st = _study.load(_study.find_root(path.parent if path.suffix == ".jsonl" else path))

    if st is not None:
        from agentsparse.dossier import docs as d_docs
        from agentsparse.dossier.report import Builder

        b = Builder(st.root, lint=False)
        b.header()
        b.verdict()
        b.tradeoff_table()
        b._staleness()
        b.close()
        p1_ids = list(dict.fromkeys([
            *(b.tradeoff.ids() if b.tradeoff is not None else []),
            *(r["id"] for ans in b.plan_answers.values() for r in ans.records),
        ]))
        page1 = []
        for rid in p1_ids:
            r = b.by_id.get(rid)
            if r is None:
                continue
            raw_rec = next((x for x in active_rows if x["id"] == rid), r)
            page1.append({
                "id": rid,
                "short_id": b.doc.short.get(rid, rid[-6:]),
                "role": r["role"],
                "unit": r["unit"],
                "variant": r.get("variant", ""),
                "link": r["link"],
                "tier": r["tier"],
                "estimated": bool(r.get("estimated")),
                "ok": query.passed({"ok": True, **raw_rec}),  # timing missed: failed
                "cited_negative": rid in b.negative,
                "stale": rid in b.stale_ids,
                "dirty": is_dirty(r),
                "commit": (r.get("source") or {}).get("commit"),
                "package": (r.get("source") or {}).get("package"),
                "workload": r.get("workload", ""),
                "params": r.get("params", {}),
                "metrics": {k: v.get("value") if isinstance(v, dict) else v
                            for k, v in (r.get("metrics") or {}).items()},
                "tools": r.get("tools", {}),
                "note": r.get("note", ""),
            })
        hw = _hardware_summary(st)
        cs = d_docs.contract_state(b.contract).state if b.contract.exists else "missing"
        failed = [
            {"id": r["id"], "tier": r["tier"], "link": r["link"],
             "cited_negative": r["id"] in b.negative, "note": r.get("note", "")}
            for r in b.rows if not r["ok"]
        ]
        meta: dict[str, Any] = {
            "name": st.name,
            "visibility": st.visibility,
            "top": st.top,
            "units": b.study_units,
            "harness": st.harness.get("name", "none"),
            "baseline": st.baseline_params or st.harness.get("baseline", "none"),
            "clk_mhz": st.target.get("clk_mhz"),
            "head": b.head,
            "contract_status": cs,
            "boundary": _boundary_summary(b),
        }
    else:
        latest_by_pt: dict[tuple, dict[str, Any]] = {}
        for r in active_rows:
            if query.passed(r):
                latest_by_pt[(r["link"], r["tier"], query.point_key(r))] = r
        page1 = [
            {
                "id": r["id"],
                "short_id": r["id"].rsplit("-", 1)[-1],
                "role": r["role"],
                "unit": r["unit"],
                "variant": r.get("variant", ""),
                "link": r["link"],
                "tier": r["tier"],
                "estimated": bool(r.get("estimated")),
                "ok": query.passed({"ok": True, **r}),
                "cited_negative": False,
                "stale": False,
                "dirty": is_dirty(r),
                "commit": (r.get("source") or {}).get("commit"),
                "package": (r.get("source") or {}).get("package"),
                "workload": r.get("workload", ""),
                "params": r.get("params", {}),
                "metrics": {k: v.get("value") if isinstance(v, dict) else v
                            for k, v in (r.get("metrics") or {}).items()},
                "tools": r.get("tools", {}),
                "note": r.get("note", ""),
            }
            for r in latest_by_pt.values()
        ]
        hw = {"module_count": 0, "total_loc": 0, "modules": [], "cohesion_notes": []}
        failed = [{"id": r["id"], "tier": r["tier"], "link": r["link"],
                   "cited_negative": False, "note": r.get("note", "")}
                  for r in active_rows if not query.passed(r)]
        meta = {"name": path.stem, "visibility": _visibility(path, active_rows)}

    retracted_list = [
        {
            "id": rid,
            "tier": r.get("tier", ""),
            "link": r.get("link", ""),
            "reason": " | ".join(dict.fromkeys(x.get("note", "") for x in by)),
        }
        for r in every if (rid := r["id"]) in retracted_map
        and (by := retracted_map[rid])
    ]
    unpaired = _unpaired_candidates(active_rows)
    return {
        "study": meta,
        "counts": {
            "total_lines": len(every),
            "active_records": len(active_rows),
            "ok_active_records": sum(1 for r in active_rows if query.passed(r)),
            "page1_records": len(page1),
            "unpaired_candidates": len(unpaired),
            "failed_active": len(failed),
            "retracted": len(retracted_list),
            "superseded": len(superseded_map),
            "dirty_active": sum(1 for r in active_rows if is_dirty(r)),
        },
        "page1_records": page1,
        "unpaired_candidates": unpaired,
        "failed_records": failed,
        "retracted_records": retracted_list,
        "hardware": hw,
        "checklist": list(AUDIT_CHECKLIST),
    }


def _render_audit_pack_md(pack: dict[str, Any]) -> str:
    st = pack["study"]
    cnt = pack["counts"]
    hw = pack["hardware"]
    lines = [f"# Audit pack: {st.get('name', 'records')}", ""]
    if st.get("visibility") == "private":
        lines += ["> **PRIVATE: unpublished work. Do not distribute.**", ""]
    lines.append(
        f"- **Study:** `{st.get('name')}` · top `{st.get('top', '-')}` · "
        f"commit `{st.get('head') or 'n/a'}` · contract `{st.get('contract_status', 'n/a')}`"
    )
    lines.append(
        f"- **Records:** {cnt['active_records']} active ({cnt['ok_active_records']} ok, "
        f"{cnt['failed_active']} failed, {cnt['dirty_active']} dirty), "
        f"{cnt['retracted']} retracted, {cnt.get('superseded', 0)} superseded by a later "
        f"design revision (left out), {cnt['unpaired_candidates']} unpaired candidate(s)"
    )
    lines.append(
        f"- **Hardware:** {hw['module_count']} module(s), {hw['total_loc']} code lines"
    )
    bnd = st.get("boundary")
    if bnd:
        for label, key in (("Inside the unit", "inside"), ("Outside it", "outside"),
                           ("Slice", "slice")):
            if bnd.get(key):
                lines.append(f"- **{label} (contract):** {bnd[key]}")
        if bnd.get("state"):
            lines.append("- **State inventory (contract):** " + "; ".join(
                f"{s['name']} `{s['formula']}` ({s['in']})" for s in bnd["state"]))
        for q in bnd.get("state_questions") or []:
            lines.append(f"- **State question:** {q}")
        for e in bnd.get("expectations") or []:
            lines.append(f"- **Expected (contract):** {e['text']}")
    for n in hw.get("cohesion_notes") or []:
        lines.append(f"- **Cohesion note:** {n}")
    lines.append("")

    lines += ["## 1. Active Page-1 & verdict records", ""]
    p1 = pack["page1_records"]
    if p1:
        lines.append(
            "| ref | role | unit | link | tier | params | workload | metrics | commit | flags |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in p1:
            flags = [f for f, cond in (("est", r["estimated"]), ("dirty", r["dirty"]),
                                       ("stale", r["stale"]), ("FAILED", not r["ok"])) if cond]
            p_txt = " ".join(f"{k}={query.cell(v)}" for k, v in r["params"].items())
            m_txt = ", ".join(f"{k}={query.cell(v)}" for k, v in r["metrics"].items())
            lines.append(
                f"| `{r['short_id']}` | {r['role']} | `{r['unit']}` | {r['link']} | "
                f"`{r['tier']}` | {p_txt} | {r['workload']} | {m_txt} | "
                f"`{r['commit'] or '-'}` | {','.join(flags) or 'clean'} |"
            )
    else:
        lines.append("*(no Page-1 or verdict records yet)*")
    lines.append("")

    lines += ["## 2. Unpaired, failed & retracted summary", ""]
    if pack["unpaired_candidates"]:
        lines.append("- **Unpaired candidates:** " + ", ".join(
            f"`{u['id'][-6:]}` ({u['unit']} {u['link']} `{u['tier']}`)"
            for u in pack["unpaired_candidates"][:12]
        ))
    else:
        lines.append("- **Unpaired candidates:** none")
    if pack["failed_records"]:
        lines.append("- **Failed active records:** " + ", ".join(
            f"`{f['id'][-6:]}` ({f['link']} `{f['tier']}`"
            + (", cited" if f["cited_negative"] else "") + ")"
            for f in pack["failed_records"][:12]
        ))
    else:
        lines.append("- **Failed active records:** none")
    if pack["retracted_records"]:
        lines.append("- **Retracted records:** " + "; ".join(
            f"`{x['id'][-6:]}` ({x['tier']}: {x['reason']})"
            for x in pack["retracted_records"][:12]
        ))
    else:
        lines.append("- **Retracted records:** none")
    lines.append("")

    if hw["modules"]:
        lines += ["## 3. Hardware modules & line counts", ""]
        lines.append("| module | loc | structural | golden | file |")
        lines.append("|---|---:|---|---|---|")
        for m in hw["modules"]:
            lines.append(f"| `{m['module']}` | {m['loc']} | "
                         f"{'yes' if m['structural'] else 'no'} | `{m['golden']}` | "
                         f"`{m['file']}` |")
        lines.append("")

    lines += ["## 4. Adversarial re-derivation checklist", ""]
    for idx, item in enumerate(pack["checklist"], 1):
        lines.append(f"{idx}. [ ] {item}")
    return "\n".join(lines) + "\n"


_HOME_PATH = re.compile(r"(?:/home|/Users)/[^/\s\"'`]+")


def _scrub(obj: Any, root: Path | None) -> Any:
    """``obj`` with absolute host paths taken out of every string: the study root's own
    prefix removed (paths become study-relative), then any home directory shown as ``~``
    (a pack goes to an outside reviewer; record notes carry the host's paths)."""
    if isinstance(obj, dict):
        return {k: _scrub(v, root) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_scrub(v, root) for v in obj]
    if not isinstance(obj, str):
        return obj
    out = obj
    if root is not None:
        for r in dict.fromkeys((str(root), str(root.resolve()))):
            out = out.replace(r + "/", "").replace(r, ".")
    home = str(Path.home())
    if home not in ("", "/"):
        out = out.replace(home, "~")
    from .records import without_host_names

    return without_host_names(_HOME_PATH.sub("~", out))


@_guard
def _audit_pack(args: argparse.Namespace) -> int:
    path = records_path(args.records) if args.records else _source(None)
    root: Path | None = None
    with contextlib.suppress(_study.StudyError):
        root = _study.find_root(path.parent)
    if not path.is_file() and root is None:
        raise _Usage(f"no records file at {path} and no study around it")
    rows = load_records(path) if path.is_file() else []
    private = [r["id"] for r in rows if r.get("visibility") == "private"]
    if not args.allow_private and (private or _visibility(path, rows) == "private"):
        print(
            f"asp results: refusing to bundle {len(private) or len(rows)} private record(s)"
            f" from {path}; pass --allow-private if that is intended",
            file=sys.stderr,
        )
        return 1
    if args.out:
        _out_file(Path(args.out), path, args.overwrite)
    pack = _scrub(_build_audit_pack(path), root)
    if not args.allow_private:  # and the names of other studies (results.md, "Export")
        from .scrub import scrubber

        pack = scrubber(rows, root, [str(pack["study"].get("name") or ""),
                                     root.name if root else ""])(pack)
    text = json.dumps(pack, indent=2) + "\n" if args.json else _render_audit_pack_md(pack)
    if args.out:
        out = Path(args.out)
        _write_out(out, text)
        print(f"wrote audit pack to {out}", file=sys.stderr if _is_stream(out) else sys.stdout)
    else:
        sys.stdout.write(text)
    return 0
