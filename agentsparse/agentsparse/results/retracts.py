"""Retracting records without editing the file (contract results.md, "Retractions").

The records file stays append-only. Retracting record X appends a **retraction record**:
a copy of X's identity (study, visibility, unit, variant, role, params, harness, workload,
link, tier, estimated) with ``ok: false``, no metrics, ``artifacts: ["retracts:<X id>"]``
and the reason as ``note``. No new top-level field: a record is a retraction exactly when
one of its artifacts starts with ``retracts:``.

:func:`active` is the one filter: it drops the records that some retraction in the same
rows retracts, and the retraction records themselves. ``select`` (and so ``vs_baseline``
and ``fidelity``, which select first) applies it by default; ``load`` does not, because
code that appends, deduplicates or looks ids up must see every line. ``active`` also
drops **migration records** (``migrates:`` artifacts): the head line of a records file a
one-time contract migration rewrote, which states where the original file is kept.

**Superseded records** (since 2026-11-23): a record measured on an earlier design revision
is not wrong and not retracted, but no longer describes the design; it is kept as a
comparison. :func:`supersede` marks it with a retraction record that also names the later
revision in ``tools.superseded_by`` (a *supersession record*), so every reader that skips
retractions skips it too; :func:`active` leaves superseded records out unless
``include_superseded``, and :func:`superseded` lists them, so a table can say how many it
left out. A record both retracted and superseded counts as retracted.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from agentsparse import __version__

from .records import RECORDED_TIER, _new_id, append_all, check, load, record, records_path
from .validate import RecordError, validate

Row = dict[str, Any]

RETRACTS = "retracts:"
#: ``tools`` key of a supersession record: the later design revision (a commit, a tag, a
#: short description) that superseded the record it retracts
SUPERSEDED_BY = "superseded_by"
# A migration record (results.md 1.0) heads a records file rewritten once by a contract
# migration: ``migrates:<preserved file>:<sha256>``, the preserved file named relative to
# the directory of the records file. It is provenance, not evidence.
MIGRATES = "migrates:"
ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}-[0-9a-f]{4,}$")


def retracted_by(rec: Row) -> list[str]:
    """The ids ``rec`` retracts (empty unless it is a retraction record)."""
    return [a[len(RETRACTS):] for a in rec.get("artifacts", []) or []
            if isinstance(a, str) and a.startswith(RETRACTS)]


def is_retraction(rec: Row) -> bool:
    return bool(retracted_by(rec))


def is_supersession(rec: Row) -> bool:
    """``rec`` marks a record as superseded by a later design revision (a retraction record
    carrying ``tools.superseded_by``)."""
    return is_retraction(rec) and SUPERSEDED_BY in (rec.get("tools") or {})


def migrated_from(rec: Row) -> list[tuple[str, str]]:
    """``(preserved file, sha256)`` of every ``migrates:`` artifact of ``rec`` (empty
    unless it is a migration record)."""
    out = []
    for a in rec.get("artifacts", []) or []:
        if isinstance(a, str) and a.startswith(MIGRATES):
            path, _, digest = a[len(MIGRATES):].rpartition(":")
            out.append((path, digest))
    return out


def is_migration(rec: Row) -> bool:
    return any(isinstance(a, str) and a.startswith(MIGRATES)
               for a in rec.get("artifacts", []) or [])


def retractions(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """Retracted id -> the retraction records that retract it (file order)."""
    out: dict[str, list[Row]] = {}
    for r in rows:
        for rid in retracted_by(r):
            out.setdefault(rid, []).append(r)
    return out


def withdrawn(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """Retracted id -> the retraction records proper that retract it (supersession records
    left out): the records that are wrong, not only out of date."""
    out: dict[str, list[Row]] = {}
    for rid, by in retractions(rows).items():
        proper = [r for r in by if not is_supersession(r)]
        if proper:
            out[rid] = proper
    return out


def superseded(rows: Iterable[Row]) -> dict[str, list[Row]]:
    """Superseded id -> its supersession records, for the records superseded and not
    retracted within ``rows``."""
    rows = list(rows)
    gone = withdrawn(rows)
    out: dict[str, list[Row]] = {}
    for r in rows:
        if is_supersession(r):
            for rid in retracted_by(r):
                if rid not in gone:
                    out.setdefault(rid, []).append(r)
    return out


def active(rows: Iterable[Row], *, include_retracted: bool = False,
           include_superseded: bool = False) -> list[Row]:
    """``rows`` without the records retracted within them, without the records superseded
    by a later design revision (unless ``include_superseded``), without the retraction and
    supersession records and without migration records (``include_retracted`` returns
    every row). Only retractions present in ``rows`` count: filter the whole file, not a
    subset that may have lost them."""
    rows = list(rows)
    if include_retracted:
        return rows
    gone = withdrawn(rows)
    old = set() if include_superseded else set(superseded(rows))
    return [r for r in rows
            if r.get("id") not in gone and r.get("id") not in old
            and not is_retraction(r) and not is_migration(r)]


def resolve(rows: Iterable[Row], ref: str) -> str:
    """The full id ``ref`` names in ``rows``: a full id, or the hex suffix after the dash
    (as the dossier prints it) when exactly one record has it. Raises ``KeyError`` with
    the reason otherwise."""
    return resolver(rows)(ref)


def resolver(rows: Iterable[Row]) -> Callable[[str], str]:
    """:func:`resolve` over ``rows`` with the ids indexed once (a bulk call resolves
    thousands of refs)."""
    ids: set[str] = set()
    by_suffix: dict[str, list[str]] = {}
    for r in rows:
        rid = str(r.get("id"))
        if rid not in ids:
            ids.add(rid)
            by_suffix.setdefault(rid.rsplit("-", 1)[-1], []).append(rid)

    def find(ref: str) -> str:
        ref = ref.strip().strip("`")
        if ref in ids:
            return ref
        if ID_RE.match(ref):
            raise KeyError(f"no record {ref!r}")
        hits = by_suffix.get(ref.lower(), [])
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise KeyError(f"{ref!r} is the suffix of {len(hits)} records; give the full id")
        raise KeyError(f"no record {ref!r}")

    return find


_IDENTITY = ("variant", "workload")


def stored_tier(rec: Row) -> str:
    """The tier ``rec`` is stored at: a csynth record read as ``est_hls``
    (``records.legacy_view``) is stored at ``tools.recorded_tier``."""
    return str((rec.get("tools") or {}).get(RECORDED_TIER) or rec["tier"])


def retraction(original: Row, reason: str, where: str | Path | None = None, *,
               superseded_by: str | None = None, like: Row | None = None) -> Row:
    """The retraction record of ``original`` (validated, not yet appended); ``where`` (the
    records file's directory) gives its ``source`` provenance. With ``superseded_by`` (the
    later design revision) it is a supersession record instead. It copies the tier the
    original is stored at (a csynth record read as ``est_hls`` is stored at
    ``synth_fpga``). ``like``: a retraction made by the same call, whose ``ts``, ``tools``
    and ``source`` this one shares (a bulk call reads git once, not once a record)."""
    if not reason.strip():
        raise RecordError(["a retraction needs a reason"])
    tools = {"agentsparse": __version__}
    if superseded_by is not None:
        if not str(superseded_by).strip():
            raise RecordError(["a supersession names the revision that superseded the "
                               "record"])
        tools[SUPERSEDED_BY] = str(superseded_by).strip()
    extra = {k: original[k] for k in _IDENTITY if k in original}
    if like is not None:  # record()'s fields in record()'s order, provenance shared
        rec: Row = {"schema": 1, "id": _new_id(datetime.now().astimezone()), "ts": like["ts"],
                    "study": original["study"], "visibility": original["visibility"],
                    "unit": original["unit"]}
        if "variant" in extra:
            rec["variant"] = extra["variant"]
        rec.update(role=original["role"], params=dict(original.get("params", {})),
                   harness=original["harness"])
        if "workload" in extra:
            rec["workload"] = extra["workload"]
        rec.update(link=original["link"], tier=stored_tier(original),
                   estimated=bool(original["estimated"]), ok=False, metrics={},
                   tools=dict(like["tools"]), source=dict(like["source"]),
                   artifacts=[RETRACTS + original["id"]], note=reason.strip())
        return validate(rec)
    return record(
        where,
        link=original["link"],
        tier=stored_tier(original),
        metrics={},
        tools=tools,
        params=dict(original.get("params", {})),
        role=original["role"],
        estimated=bool(original["estimated"]),
        ok=False,
        artifacts=[RETRACTS + original["id"]],
        note=reason.strip(),
        study=original["study"],
        visibility=original["visibility"],
        unit=original["unit"],
        harness=original["harness"],
        **extra,
    )


def _plan(path: Path, rows: list[Row], refs: list[str], reason: str, *,
          superseded_by: str | None) -> list[dict[str, Any]]:
    """What :func:`retract` does with ``refs`` (nothing written): one entry per ref,
    ``status`` ``retracted`` with the record it appends or ``already`` with ``by``.
    Raises ``RecordError`` (all refs reported) for an unknown or ambiguous ref, a
    retraction record or a migration record."""
    find = resolver(rows)
    by_id = {r["id"]: r for r in rows}
    # a superseded record may still be retracted; a retracted one is not superseded
    gone = withdrawn(rows) if superseded_by is None else retractions(rows)
    bad: list[str] = []
    plan: list[tuple[str, str]] = []
    for ref in refs:
        try:
            rid = find(ref)
        except KeyError as exc:
            bad.append(str(exc.args[0]))
            continue
        if is_retraction(by_id[rid]):
            bad.append(f"{ref!r} is a retraction record; retractions are not retracted (a "
                       "retraction is final: results.md, Retractions)")
            continue
        if is_migration(by_id[rid]):
            bad.append(f"{ref!r} is a migration record (provenance, not evidence); it is "
                       "not retracted")
            continue
        plan.append((ref, rid))
    if bad:
        raise RecordError(bad, str(path))
    taken = set(by_id)
    out: list[dict[str, Any]] = []
    done: set[str] = set()
    first: Row | None = None
    for ref, rid in plan:
        if rid in gone or rid in done:
            by = [r["id"] for r in gone.get(rid, [])]
            out.append({"ref": ref, "id": rid, "status": "already", "by": by})
            continue
        rec = retraction(by_id[rid], reason, path.parent, superseded_by=superseded_by,
                         like=first)
        while rec["id"] in taken:  # six random hex digits a second: a bulk call can collide
            rec = {**rec, "id": _new_id(datetime.now().astimezone())}
        taken.add(rec["id"])
        first = first or rec
        done.add(rid)
        out.append({"ref": ref, "id": rid, "status": "retracted", "record": rec})
    return out


def retract(target: str | Path, refs: Iterable[str], reason: str, *,
            superseded_by: str | None = None, dry_run: bool = False,
            rows: list[Row] | None = None) -> list[dict[str, Any]]:
    """Retract every record ``refs`` names in the records of ``target`` (a study directory
    or a ``.jsonl`` file): one retraction record each, all appended in ONE write under ONE
    hold of the file's lock (:func:`records.append_all`), so an interrupted call appends all
    or nothing. All refs are resolved first: an unknown or ambiguous ref, or a ref to a
    retraction record, raises ``RecordError`` and nothing is appended. A record already
    retracted is left alone (``status: "already"``), also when another process retracted
    it after this call read the file (checked again under the lock). Returns one entry per
    ref: ``{"ref", "id", "status": "retracted"|"already", "record"|"by"}``. With
    ``superseded_by`` the records are marked superseded instead (:func:`supersede`).
    ``dry_run``: every check made and the same entries returned, nothing appended (the
    records it would append are checked as ``append`` checks them). ``rows``: the file as
    the caller just loaded it (read again under the lock all the same)."""
    refs = list(refs)
    path = records_path(target)
    rows = load(path) if rows is None else rows
    out = _plan(path, rows, refs, reason, superseded_by=superseded_by)
    new = [e["record"] for e in out if e["status"] == "retracted"]
    if dry_run:
        for rec in new:
            check(path, rec)
        return out

    def keep(now: list[Row], recs: list[Row]) -> list[Row]:
        # under the lock: another process may have retracted some meanwhile
        later = (withdrawn(now) if superseded_by is None else retractions(now))
        kept = []
        for e in out:
            if e["status"] != "retracted":
                continue
            rid = e["id"]
            if rid in later:
                e.update(status="already", by=[r["id"] for r in later[rid]])
                e.pop("record", None)
            else:
                kept.append(e["record"])
        return kept

    if new:
        append_all(path, new, keep=keep)
    return out


def _git(where: Path, *args: str) -> tuple[int, str]:
    from agentsparse.hwtools import launch

    p = launch.git(["-C", str(where), *args], timeout=30)
    return (p.returncode if p.ran else 127), (p.stdout or "").strip()


def _is_declared_control(path: Path, rec: Row) -> bool:
    """``rec`` is a record of a negative control the study around ``path`` declares
    (study.toml ``[[negative_control]]``, results.controls)."""
    import tomllib

    from . import controls

    toml = Path(path).parent.parent / "study.toml"
    try:
        raw = tomllib.loads(toml.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return False
    return controls.is_control(rec, controls.declared_quiet(raw))


def supersede(target: str | Path, refs: Iterable[str], by: str, reason: str, *,
              force: bool = False, dry_run: bool = False,
              rows: list[Row] | None = None) -> list[dict[str, Any]]:
    """Mark the records ``refs`` names as superseded by the later design revision ``by``
    (not wrong, not retracted: kept for comparison), one supersession record each, as
    :func:`retract` appends retractions. Tables and the dossier leave them out by default
    and say how many; ``include_superseded`` shows them. A record already retracted or
    superseded is left alone (``status: "already"``).

    Checked first, nothing appended when one fails (``force`` skips both): ``by`` is a
    commit or tag of the repository that holds the records and descends from each
    record's ``source.commit`` (a later revision of what the record measured); a failed
    record (other than one of a declared negative control, whose failure is evidence
    about the checks) is a negative result and is not superseded: failed as every reader reads it
    (``query.passed``: ``ok: false``, and also timing or DRC missed or a proof without a
    verdict under ``ok: true``). ``tools.superseded_by`` stores the commit ``by`` names
    (its short hash; a branch, tag or ``HEAD`` moves), the name as given in the note; with
    ``force`` a ``by`` that names no commit is stored as given. ``dry_run`` and ``rows`` as
    :func:`retract`."""
    from .query import failure, passed

    refs = list(refs)  # read twice (checked here, planned by retract): a generator once
    path = records_path(target)
    rows = load(path) if rows is None else rows
    code, full = _git(path.parent, "rev-parse", "--verify", "--quiet", f"{by}^{{commit}}")
    full = full if code == 0 else ""
    if not force:
        if not full:
            raise RecordError([f"--by {by!r} is not a commit or tag of the study's repository "
                               "(--force to record it anyway)"], str(path))
        find = resolver(rows)
        by_id = {r["id"]: r for r in rows}
        later: dict[str, bool] = {}  # commit -> whether ``full`` descends from it
        bad: list[str] = []
        for ref in refs:
            try:
                rec = by_id[find(ref)]
            except KeyError:
                continue  # retract() reports it
            if is_retraction(rec) or is_migration(rec):
                continue  # retract() reports it
            if not passed(rec) and not _is_declared_control(path, rec):
                # a declared negative control's failure is evidence about the checks, not a
                # negative result of the design: superseded like any other (2026-11-27)
                why = "ok: false" if rec.get("ok") is False else \
                    f"{failure(rec)}, stamped ok: true"
                bad.append(f"{ref!r} failed ({why}): a negative result is not superseded "
                           "(cite it in decisions.md; --force to supersede it anyway)")
                continue
            commit = (rec.get("source") or {}).get("commit")
            if not commit:
                continue
            if commit not in later:
                later[commit] = not (_git(path.parent, "merge-base", "--is-ancestor", commit,
                                          full)[0] != 0 or \
                    full.startswith(str(commit)))
            if not later[commit]:
                bad.append(f"{ref!r} ran at {commit}, which {by!r} does not descend from: "
                           "not a later revision of it (--force to record it anyway)")
        if bad:
            raise RecordError(bad, str(path))
    stored = by
    if full:
        short = _git(path.parent, "rev-parse", "--short", full)
        stored = short[1] if short[0] == 0 and short[1] else full[:12]
        if stored != by.strip():
            reason = f"{reason.strip()} (--by {by.strip()})"
    return retract(path, refs, reason, superseded_by=stored, dry_run=dry_run, rows=rows)


#: the record sections a ``--where`` key may name as ``<section>.<name>``
WHERE_SECTIONS = ("params", "tools", "metrics", "source")
#: keys whose values are git commits: a prefix of at least this many characters matches
#: (``source.commit=8da58e8`` and the full hash alike)
COMMIT_PREFIX = 7


def _is_commit_key(key: str) -> bool:
    return key == "source.commit" or key.endswith("_commit")


#: top-level fields a bare ``--where`` key names; any other bare key is ``params.<key>``
WHERE_FIELDS = ("id", "study", "visibility", "unit", "variant", "role", "harness",
                "workload", "link", "tier", "estimated", "ok")


def parse_where(conditions: Iterable[str]) -> list[tuple[str, str]]:
    """``(key, value)`` of every ``K=V`` (the one parser of ``asp results table``,
    ``retract`` and ``supersede``): a dotted key names a section (``params``, ``tools``,
    ``metrics``, ``source``); a bare key is a top-level field of :data:`WHERE_FIELDS`,
    else a parameter (``K=8`` is ``params.K=8``). Raises ``ValueError`` on a condition
    without ``=``, an unknown section, or a key given twice (all conditions must hold, so
    two values of one key select nothing: refused rather than empty)."""
    conds: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    for c in conditions:
        key, sep, want = str(c).partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--where {c!r}: expected K=V")
        head, dot, rest = key.partition(".")
        if dot and (head not in WHERE_SECTIONS or not rest):
            raise ValueError(f"--where {c!r}: a dotted key is one of "
                             f"{', '.join(s + '.<name>' for s in WHERE_SECTIONS)}")
        if not dot and key not in WHERE_FIELDS:
            key = f"params.{key}"
        if key in seen:
            raise ValueError(f"--where {key} given twice ({seen[key]!r} and {want.strip()!r}): "
                             "every condition must hold, so name one value")
        seen[key] = want.strip()
        conds.append((key, want.strip()))
    return conds


def _get(r: Row, key: str) -> Any:
    head, _, rest = key.partition(".")
    if rest and head in WHERE_SECTIONS:
        v = (r.get(head) or {}).get(rest)
        return v.get("value") if isinstance(v, dict) and head == "metrics" else v
    return r.get(key)


def unknown_keys(rows: Iterable[Row], conditions: Iterable[str]) -> list[str]:
    """The keys of ``conditions`` that no record of ``rows`` has (a typo, or a field of
    another study)."""
    keys = [k for k, _ in parse_where(conditions)]
    rows = list(rows)
    return [k for k in keys if not any(_get(r, k) is not None for r in rows)]


def where(rows: Iterable[Row], conditions: Iterable[str]) -> list[Row]:
    """The records every ``K=V`` of ``conditions`` holds for (:func:`parse_where`):
    ``params.<name>`` (or a bare parameter name), ``tools.<name>``, ``metrics.<name>``
    (its value), ``source.<name>`` (``source.commit``, ``source.dirty``) or a top-level
    field (:data:`WHERE_FIELDS`); values compared as text, a bool case-insensitively, a
    number with the decimal number it equals (``clk_mhz=300`` matches 300.0). A
    commit (``source.commit``, ``tools.*_commit``) matches when one of the two is a prefix
    of the other, :data:`COMMIT_PREFIX` characters at least. A record without the field
    never matches."""
    conds = parse_where(conditions)

    def text(v: Any) -> str:
        return v if isinstance(v, str) else repr(v) if isinstance(v, float) else str(v)

    def holds(r: Row, key: str, want: str) -> bool:
        v = _get(r, key)
        if v is None:
            return False
        if isinstance(v, bool):
            return want.lower() == str(v).lower()
        if _is_commit_key(key) and isinstance(v, str) and min(len(v), len(want)) >= \
                COMMIT_PREFIX:
            return v.startswith(want) or want.startswith(v)
        if isinstance(v, int | float) and _DECIMAL.match(want):
            return float(v) == float(want)  # clk_mhz=300 is 300.0; 0x10 is not 16
        return text(v) == want or str(v) == want

    return [r for r in rows if all(holds(r, k, want) for k, want in conds)]


_DECIMAL = re.compile(r"^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$")
